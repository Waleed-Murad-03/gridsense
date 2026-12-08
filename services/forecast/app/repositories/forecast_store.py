"""Where batch forecasts are stored: the `forecasts` table of contracts/tables.sql.

    forecasts(feeder_id, target_ts, predicted_kw, model_version, created_at)
    PRIMARY KEY (feeder_id, target_ts, model_version)

The batch job only uses the ForecastStore interface; FORECAST_STORE picks the store:
  - file (default): FileForecastStore keeps the rows in one CSV file under data/processed/forecast/forecasts/
  - postgres: PostgresForecastStore writes the shared `forecasts` table (DATABASE_URL); it only
    reads and writes that table, and never creates or changes tables.

Both follow the same rules (classify() decides for both):
  - key = feeder + target hour + model version, so running the job twice never creates two rows
  - same key, same value (within TOLERANCE_KW): left alone, created_at kept -> "unchanged"
  - same key, another value: value and created_at replaced                  -> "replaced"
  - new key: inserted                                                       -> "inserted"
  - all or nothing: the file is swapped in one step; the database uses one transaction per run

The PostgreSQL write, sent only for inserted and replaced rows:

    INSERT INTO forecasts (feeder_id, target_ts, predicted_kw, model_version, created_at)
    VALUES (...)
    ON CONFLICT (feeder_id, target_ts, model_version)
    DO UPDATE SET predicted_kw = EXCLUDED.predicted_kw, created_at = EXCLUDED.created_at;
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


def _prepare(rows: pd.DataFrame) -> pd.DataFrame:
    new = rows[COLUMNS].copy()
    new["target_ts"] = _to_utc(new["target_ts"])
    new["created_at"] = _to_utc(new["created_at"])
    new["predicted_kw"] = new["predicted_kw"].astype(float)
    if new.duplicated(KEY).any():
        raise ValueError("rows to upsert contain the same feeder, hour and model version twice")
    return new


def classify(new: pd.DataFrame, old: pd.DataFrame) -> tuple[pd.DataFrame, UpsertResult]:
    """Compare the rows to write with the stored ones (same key). Returns the rows that must be
    written (new keys or a different value) and the counts. Used by both stores."""
    found = new.merge(old[KEY + ["predicted_kw"]], on=KEY, how="left", suffixes=("", "_old"))
    exists = found["predicted_kw_old"].notna().to_numpy()
    same = exists & np.isclose(found["predicted_kw"], found["predicted_kw_old"], rtol=0, atol=TOLERANCE_KW)
    return new[~same], UpsertResult(inserted=int((~exists).sum()), replaced=int((exists & ~same).sum()),
                                    unchanged=int(same.sum()))


def _empty() -> pd.DataFrame:
    return pd.DataFrame({"feeder_id": pd.Series(dtype=str), "target_ts": pd.Series(dtype=UTC_SECONDS),
                         "predicted_kw": pd.Series(dtype=float), "model_version": pd.Series(dtype=str),
                         "created_at": pd.Series(dtype=UTC_SECONDS)})


class FileForecastStore:
    """The forecasts table as one CSV file (UTC ISO 8601 times). Rewritten atomically."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def describe(self) -> str:
        return f"file {self.path}"

    def read(self) -> pd.DataFrame:
        if not self.path.exists():
            return _empty()
        table = pd.read_csv(self.path, dtype={"feeder_id": str, "model_version": str})
        table["target_ts"] = _to_utc(table["target_ts"])
        table["created_at"] = _to_utc(table["created_at"])
        return table[COLUMNS]

    def upsert(self, rows: pd.DataFrame) -> UpsertResult:
        new = _prepare(rows)
        old = self.read()
        changed, result = classify(new, old)                 # new keys, or a different value

        if len(changed):
            stale = old.merge(changed[KEY], on=KEY, how="left", indicator=True)["_merge"] == "both"
            table = pd.concat([old[~stale.to_numpy()], changed], ignore_index=True)
            self._write(table.sort_values(KEY).reset_index(drop=True))
        return result

    def _write(self, table: pd.DataFrame) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        out = table.copy()
        for c in ["target_ts", "created_at"]:
            out[c] = out[c].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        out.to_csv(tmp, index=False, float_format="%.17g")   # full precision: values read back exactly
        os.replace(tmp, self.path)                            # all or nothing: never half a file


class PostgresForecastStore:
    """The shared PostgreSQL `forecasts` table (contracts/tables.sql). Only this table is read
    or written. One transaction per upsert: a crash or an error leaves nothing half-written."""

    TABLE = "forecasts"

    def __init__(self, database_url: str, connect_timeout: int = 5):
        if not database_url:
            raise ValueError("DATABASE_URL is not set (needed for FORECAST_STORE=postgres)")
        self._url, self._timeout = database_url, connect_timeout

    def _connect(self):
        import psycopg                       # only needed for this store
        return psycopg.connect(self._url, connect_timeout=self._timeout)

    def describe(self) -> str:
        """Where it writes, without the user name or password."""
        from psycopg.conninfo import conninfo_to_dict
        c = conninfo_to_dict(self._url)
        return f"postgres table {self.TABLE} on {c.get('host', '?')}:{c.get('port', 5432)}/{c.get('dbname', '?')}"

    def check(self) -> None:
        """Connect once and make sure the table is there (raises if not). Changes nothing."""
        with self._connect() as conn:
            conn.execute(f"SELECT 1 FROM {self.TABLE} LIMIT 0")

    def read(self, model_version: str | None = None) -> pd.DataFrame:
        sql = f"SELECT {', '.join(COLUMNS)} FROM {self.TABLE}"
        params = ()
        if model_version is not None:
            sql, params = sql + " WHERE model_version = %s", (model_version,)
        with self._connect() as conn:
            found = conn.execute(sql + " ORDER BY feeder_id, target_ts, model_version", params).fetchall()
        return self._frame(found, COLUMNS)

    @staticmethod
    def _frame(found, columns) -> pd.DataFrame:
        if not found:
            return _empty()[columns]
        table = pd.DataFrame(found, columns=columns)
        for c in ("target_ts", "created_at"):
            if c in table:
                table[c] = _to_utc(table[c])
        table["predicted_kw"] = table["predicted_kw"].astype(float)
        return table

    def upsert(self, rows: pd.DataFrame) -> UpsertResult:
        new = _prepare(rows)
        keys = (new["feeder_id"].tolist(), [t.to_pydatetime() for t in new["target_ts"]],
                new["model_version"].tolist())
        with self._connect() as conn, conn.transaction():
            # the stored rows with these keys, locked until the end of this run
            found = conn.execute(
                f"SELECT feeder_id, target_ts, model_version, predicted_kw FROM {self.TABLE} "
                "WHERE (feeder_id, target_ts, model_version) IN "
                "(SELECT * FROM unnest(%s::text[], %s::timestamptz[], %s::text[])) FOR UPDATE", keys).fetchall()
            old = self._frame(found, KEY + ["predicted_kw"])
            changed, result = classify(new, old)
            if len(changed):
                with conn.cursor() as cur:
                    cur.executemany(
                        f"INSERT INTO {self.TABLE} (feeder_id, target_ts, predicted_kw, model_version, created_at) "
                        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (feeder_id, target_ts, model_version) "
                        "DO UPDATE SET predicted_kw = EXCLUDED.predicted_kw, created_at = EXCLUDED.created_at",
                        [(r.feeder_id, r.target_ts.to_pydatetime(), float(r.predicted_kw), r.model_version,
                          r.created_at.to_pydatetime()) for r in changed.itertuples(index=False)])
        return result
