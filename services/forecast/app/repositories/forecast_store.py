"""Where batch forecasts are stored: the `forecasts` table of contracts/tables.sql.

    forecasts(feeder_id, target_ts, predicted_kw, model_version, created_at)
    PRIMARY KEY (feeder_id, target_ts, model_version)

The batch job only uses the ForecastStore interface. Today FileForecastStore keeps the rows
in one CSV file under data/processed/forecast/forecasts/ (the database is not ready yet).
A PostgreSQL version implements the same `upsert` with:

    INSERT INTO forecasts (feeder_id, target_ts, predicted_kw, model_version, created_at)
    VALUES (...)
    ON CONFLICT (feeder_id, target_ts, model_version)
    DO UPDATE SET predicted_kw = EXCLUDED.predicted_kw, created_at = EXCLUDED.created_at
    WHERE forecasts.predicted_kw IS DISTINCT FROM EXCLUDED.predicted_kw;

so running the job twice never creates two rows for the same feeder, hour and model version.
"""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

KEY = ["feeder_id", "target_ts", "model_version"]
COLUMNS = ["feeder_id", "target_ts", "predicted_kw", "model_version", "created_at"]
TOLERANCE_KW = 1e-9            # a value this close to the stored one counts as unchanged
UTC_SECONDS = "datetime64[s, UTC]"


@dataclass(frozen=True)
class UpsertResult:
    inserted: int    # new (feeder, hour, model version)
    replaced: int    # key existed with a different value: value and created_at updated
    unchanged: int   # key existed with the same value: left alone (created_at kept)

    @property
    def written(self) -> int:
        return self.inserted + self.replaced


class ForecastStore(Protocol):
    def upsert(self, rows: pd.DataFrame) -> UpsertResult:
        """Insert or replace rows (columns: COLUMNS, target_ts and created_at in UTC),
        keyed on feeder_id + target_ts + model_version. Never creates duplicates."""

    def read(self) -> pd.DataFrame:
        """All stored rows (columns: COLUMNS, times as UTC timestamps)."""


def _to_utc(series: pd.Series) -> pd.Series:
    """UTC, whole seconds: one time precision everywhere, so keys always compare equal."""
    return pd.to_datetime(series, utc=True).dt.floor("s").astype(UTC_SECONDS)


def _empty() -> pd.DataFrame:
    return pd.DataFrame({"feeder_id": pd.Series(dtype=str), "target_ts": pd.Series(dtype=UTC_SECONDS),
                         "predicted_kw": pd.Series(dtype=float), "model_version": pd.Series(dtype=str),
                         "created_at": pd.Series(dtype=UTC_SECONDS)})


class FileForecastStore:
    """The forecasts table as one CSV file (UTC ISO 8601 times). Rewritten atomically."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def read(self) -> pd.DataFrame:
        if not self.path.exists():
            return _empty()
        table = pd.read_csv(self.path, dtype={"feeder_id": str, "model_version": str})
        table["target_ts"] = _to_utc(table["target_ts"])
        table["created_at"] = _to_utc(table["created_at"])
        return table[COLUMNS]

    def upsert(self, rows: pd.DataFrame) -> UpsertResult:
        new = rows[COLUMNS].copy()
        new["target_ts"] = _to_utc(new["target_ts"])
        new["created_at"] = _to_utc(new["created_at"])
        new["predicted_kw"] = new["predicted_kw"].astype(float)
        if new.duplicated(KEY).any():
            raise ValueError("rows to upsert contain the same feeder, hour and model version twice")

        old = self.read()
        found = new.merge(old[KEY + ["predicted_kw"]], on=KEY, how="left", suffixes=("", "_old"))
        exists = found["predicted_kw_old"].notna().to_numpy()
        same = exists & np.isclose(found["predicted_kw"], found["predicted_kw_old"], rtol=0, atol=TOLERANCE_KW)
        changed = new[~same]                                  # new keys, or a different value

        if len(changed):
            stale = old.merge(changed[KEY], on=KEY, how="left", indicator=True)["_merge"] == "both"
            table = pd.concat([old[~stale.to_numpy()], changed], ignore_index=True)
            self._write(table.sort_values(KEY).reset_index(drop=True))
        return UpsertResult(inserted=int((~exists).sum()), replaced=int((exists & ~same).sum()),
                            unchanged=int(same.sum()))

    def _write(self, table: pd.DataFrame) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        out = table.copy()
        for c in ["target_ts", "created_at"]:
            out[c] = out[c].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        out.to_csv(tmp, index=False, float_format="%.17g")   # full precision: values read back exactly
        os.replace(tmp, self.path)                            # all or nothing: never half a file
