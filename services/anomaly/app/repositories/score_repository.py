"""Data access interfaces and score repository implementations."""

from __future__ import annotations

import logging
import math
from datetime import date, datetime
from pathlib import Path
from threading import Lock
from typing import Any, Protocol
from uuid import uuid4

import pandas as pd

from app.services.exceptions import (
    FeedbackConflictError,
    ScoreTimestampUnavailableError,
)
from app.stub.fixtures import MODEL_VERSION, SCORE_BY_METER, get_score_records

LOGGER = logging.getLogger(__name__)


class ScoreRepositoryLoadError(RuntimeError):
    """Raised when required score inputs cannot be validated."""


class ScoreRepository(Protocol):
    @property
    def model_version(self) -> str: ...

    @property
    def is_stub(self) -> bool: ...

    def list_scores(
        self,
        feeder_id: str | None,
        top_k: int,
        since: datetime | None,
    ) -> list[dict[str, Any]]: ...

    def get_detail(self, meter_id: str) -> dict[str, Any] | None: ...

    def has_meter(self, meter_id: str) -> bool: ...

    def record_feedback(
        self,
        meter_id: str,
        inspected_on: date,
        inspector: str,
        outcome: str,
        notes: str | None,
    ) -> tuple[dict[str, Any], bool]: ...


class StubScoreRepository:
    """Serve fixed scores and keep feedback in memory for this process only."""

    def __init__(self) -> None:
        self._scores = get_score_records()
        self._feedback: dict[tuple[str, date, str], dict[str, Any]] = {}
        self._lock = Lock()

    @property
    def model_version(self) -> str:
        return MODEL_VERSION

    @property
    def is_stub(self) -> bool:
        return True

    def list_scores(
        self,
        feeder_id: str | None,
        top_k: int,
        since: datetime | None,
    ) -> list[dict[str, Any]]:
        rows = list(self._scores)
        if feeder_id is not None:
            rows = [row for row in rows if row["feeder_id"] == feeder_id]
        if since is not None:
            cutoff = since
            if cutoff.tzinfo is None:
                cutoff = cutoff.replace(tzinfo=self._scores[0]["scored_at"].tzinfo)
            rows = [row for row in rows if row["scored_at"] >= cutoff]
        return rows[:top_k]

    def get_detail(self, meter_id: str) -> dict[str, Any] | None:
        for row in self._scores:
            if row["meter_id"] == meter_id:
                return row
        return None

    def has_meter(self, meter_id: str) -> bool:
        return meter_id in SCORE_BY_METER

    def record_feedback(
        self,
        meter_id: str,
        inspected_on: date,
        inspector: str,
        outcome: str,
        notes: str | None,
    ) -> tuple[dict[str, Any], bool]:
        key = (meter_id, inspected_on, inspector)
        with self._lock:
            existing = self._feedback.get(key)
            if existing is not None:
                if existing["outcome"] != outcome:
                    raise FeedbackConflictError(
                        "this inspection key already has a different outcome"
                    )
                retry = dict(existing)
                retry["created"] = False
                return retry, False

            label_id = str(uuid4())
            created = {
                "inspection_id": label_id,
                "label_id": label_id,
                "status": "recorded",
                "created": True,
                "used_for_training": outcome != "access_denied",
                "meter_id": meter_id,
                "inspected_on": inspected_on,
                "inspector": inspector,
                "outcome": outcome,
                "notes": notes,
                "model_version": MODEL_VERSION,
            }
            self._feedback[key] = created
            return dict(created), True


class CsvScoreRepository:
    """Load validated pipeline scores and related meter data once at startup."""

    SCORE_COLUMNS = {
        "meter_id",
        "run_id",
        "score",
        "rank",
        "reasons",
        "model_version",
    }
    METER_COLUMNS = {"meter_id", "feeder_id", "category", "sanctioned_kw"}
    FLAG_COLUMNS = {"meter_id", "no_consumption", "zero_share", "silent_days"}

    def __init__(
        self,
        score_csv_path: Path | str,
        meter_csv_path: Path | str,
        flags_csv_path: Path | str | None = None,
    ) -> None:
        self._score_csv_path = Path(score_csv_path)
        self._meter_csv_path = Path(meter_csv_path)
        self._flags_csv_path = (
            Path(flags_csv_path)
            if flags_csv_path is not None
            else self._score_csv_path.parent / "no_consumption_flags.csv"
        )
        self._feedback: dict[tuple[str, date, str], dict[str, Any]] = {}
        self._lock = Lock()

        scores = self._read_csv(self._score_csv_path, "score")
        meters = self._read_csv(self._meter_csv_path, "meter metadata")
        score_rows = self._validate_scores(scores)
        meter_rows = self._validate_meters(meters)
        flag_rows = self._load_flags()

        missing_metadata = set(score_rows) - set(meter_rows)
        if missing_metadata:
            sample = ", ".join(sorted(missing_metadata)[:5])
            raise ScoreRepositoryLoadError(
                f"score CSV contains meter IDs missing from meter metadata: {sample}"
            )
        unknown_flags = set(flag_rows) - set(score_rows)
        if unknown_flags:
            sample = ", ".join(sorted(unknown_flags)[:5])
            raise ScoreRepositoryLoadError(
                f"feature flags CSV contains unknown meter IDs: {sample}"
            )

        self._scores: list[dict[str, Any]] = []
        self._by_meter: dict[str, dict[str, Any]] = {}
        for score in score_rows.values():
            meter_id = score["meter_id"]
            meter = meter_rows[meter_id]
            row = {
                **score,
                "feeder_id": meter["feeder_id"],
                "category": meter["category"],
                "sanctioned_kw": meter["sanctioned_kw"],
            }
            if meter_id in flag_rows:
                flags = flag_rows[meter_id]
                flag_category = flags.pop("_category", None)
                if flag_category is not None and flag_category != meter["category"]:
                    raise ScoreRepositoryLoadError(
                        f"feature flags category does not match meter metadata "
                        f"for {meter_id}"
                    )
                if flags:
                    row["features"] = flags
            self._scores.append(row)
            self._by_meter[meter_id] = row

        self._scores.sort(key=lambda row: row["rank"])
        self._model_version = next(iter(score_rows.values()))["model_version"]
        self._run_id = next(iter(score_rows.values()))["run_id"]

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def is_stub(self) -> bool:
        return False

    @property
    def run_id(self) -> str:
        return self._run_id

    def list_scores(
        self,
        feeder_id: str | None,
        top_k: int,
        since: datetime | None,
    ) -> list[dict[str, Any]]:
        rows = self._scores
        if since is not None and any(
            row.get("scored_at") is None for row in self._scores
        ):
            raise ScoreTimestampUnavailableError(
                "the score CSV has no scored_at column; regenerate pipeline "
                "scores with timestamps before using the since filter"
            )
        if feeder_id is not None:
            rows = [row for row in rows if row["feeder_id"] == feeder_id]
        if since is not None:
            cutoff = since
            if cutoff.tzinfo is None:
                cutoff = cutoff.replace(tzinfo=self._scores[0]["scored_at"].tzinfo)
            rows = [row for row in rows if row["scored_at"] >= cutoff]
        return rows[:top_k]

    def get_detail(self, meter_id: str) -> dict[str, Any] | None:
        return self._by_meter.get(meter_id)

    def has_meter(self, meter_id: str) -> bool:
        return meter_id in self._by_meter

    def record_feedback(
        self,
        meter_id: str,
        inspected_on: date,
        inspector: str,
        outcome: str,
        notes: str | None,
    ) -> tuple[dict[str, Any], bool]:
        key = (meter_id, inspected_on, inspector)
        with self._lock:
            existing = self._feedback.get(key)
            if existing is not None:
                if existing["outcome"] != outcome:
                    raise FeedbackConflictError(
                        "this inspection key already has a different outcome"
                    )
                retry = dict(existing)
                retry["created"] = False
                return retry, False

            label_id = str(uuid4())
            created = {
                "inspection_id": label_id,
                "label_id": label_id,
                "status": "recorded",
                "created": True,
                "used_for_training": outcome != "access_denied",
                "meter_id": meter_id,
                "inspected_on": inspected_on,
                "inspector": inspector,
                "outcome": outcome,
                "notes": notes,
                "model_version": self.model_version,
            }
            self._feedback[key] = created
            return dict(created), True

    @staticmethod
    def _read_csv(path: Path, label: str) -> pd.DataFrame:
        if not path.is_file():
            raise ScoreRepositoryLoadError(
                f"required {label} CSV was not found: {path}"
            )
        try:
            frame = pd.read_csv(path, dtype={"meter_id": "string"})
        except pd.errors.EmptyDataError as exc:
            raise ScoreRepositoryLoadError(
                f"{label} CSV is empty: {path}"
            ) from exc
        except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
            raise ScoreRepositoryLoadError(
                f"could not read {label} CSV at {path}: {exc}"
            ) from exc
        if frame.empty:
            raise ScoreRepositoryLoadError(
                f"{label} CSV has a header but no data rows: {path}"
            )
        return frame

    def _validate_scores(
        self, frame: pd.DataFrame
    ) -> dict[str, dict[str, Any]]:
        self._require_columns(frame, self.SCORE_COLUMNS, "score")
        frame = frame.copy()
        frame["meter_id"] = self._required_strings(frame, "meter_id", "score")
        frame["run_id"] = self._required_strings(frame, "run_id", "score")
        frame["model_version"] = self._required_strings(
            frame, "model_version", "score"
        )
        if frame["meter_id"].duplicated().any():
            duplicates = frame.loc[
                frame["meter_id"].duplicated(keep=False), "meter_id"
            ].tolist()
            raise ScoreRepositoryLoadError(
                f"score CSV contains duplicate meter IDs: {duplicates[:5]}"
            )
        if frame["run_id"].nunique() != 1:
            raise ScoreRepositoryLoadError(
                "score CSV must contain exactly one run_id"
            )
        if frame["model_version"].nunique() != 1:
            raise ScoreRepositoryLoadError(
                "score CSV must contain exactly one model_version"
            )

        scores = pd.to_numeric(frame["score"], errors="coerce")
        if scores.isna().any() or not scores.map(math.isfinite).all():
            raise ScoreRepositoryLoadError(
                "score CSV contains a missing or non-finite score"
            )
        if ((scores < 0) | (scores > 1)).any():
            raise ScoreRepositoryLoadError(
                "score CSV scores must be between 0 and 1"
            )

        ranks = pd.to_numeric(frame["rank"], errors="coerce")
        if ranks.isna().any() or not ranks.map(math.isfinite).all():
            raise ScoreRepositoryLoadError(
                "score CSV contains a missing or non-finite rank"
            )
        if (ranks % 1 != 0).any() or (ranks < 1).any():
            raise ScoreRepositoryLoadError(
                "score CSV ranks must be positive integers"
            )
        frame["score"] = scores.astype(float)
        frame["rank"] = ranks.astype(int)
        if frame["rank"].duplicated().any() or set(frame["rank"]) != set(
            range(1, len(frame) + 1)
        ):
            raise ScoreRepositoryLoadError(
                "score CSV ranks must be unique and contiguous from 1"
            )
        ordered = frame.sort_values("rank")
        if not ordered["score"].is_monotonic_decreasing:
            raise ScoreRepositoryLoadError(
                "score CSV rank order must match descending anomaly scores"
            )

        scored_at: dict[str, datetime] = {}
        if "scored_at" in frame.columns:
            timestamps = pd.to_datetime(frame["scored_at"], utc=True, errors="coerce")
            if timestamps.isna().any():
                raise ScoreRepositoryLoadError(
                    "score CSV scored_at values must all be valid datetimes"
                )
            scored_at = {
                meter_id: timestamp.to_pydatetime()
                for meter_id, timestamp in zip(frame["meter_id"], timestamps)
            }

        rows: dict[str, dict[str, Any]] = {}
        for record in frame.to_dict(orient="records"):
            meter_id = record["meter_id"]
            reason_value = record["reasons"]
            reasons = self._parse_reasons(reason_value)
            row = {
                "meter_id": meter_id,
                "run_id": record["run_id"],
                "score": float(record["score"]),
                "rank": int(record["rank"]),
                "reasons": reasons,
                "model_version": record["model_version"],
            }
            if meter_id in scored_at:
                row["scored_at"] = scored_at[meter_id]
            rows[meter_id] = row
        return rows

    def _validate_meters(self, frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
        self._require_columns(frame, self.METER_COLUMNS, "meter metadata")
        frame = frame.copy()
        for column in ("meter_id", "feeder_id", "category"):
            frame[column] = self._required_strings(
                frame, column, "meter metadata"
            )
        if frame["meter_id"].duplicated().any():
            raise ScoreRepositoryLoadError(
                "meter metadata contains duplicate meter IDs"
            )
        if not frame["feeder_id"].str.fullmatch(r"F(?:0[1-9]|1[0-2])").all():
            raise ScoreRepositoryLoadError(
                "meter metadata contains an invalid feeder_id"
            )
        sanctioned = pd.to_numeric(frame["sanctioned_kw"], errors="coerce")
        if (
            (frame["sanctioned_kw"].notna() & sanctioned.isna()).any()
            or (sanctioned.dropna() < 0).any()
            or not sanctioned.dropna().map(math.isfinite).all()
        ):
            raise ScoreRepositoryLoadError(
                "meter metadata contains an invalid sanctioned_kw"
            )
        frame["sanctioned_kw"] = sanctioned
        return {
            record["meter_id"]: {
                "feeder_id": record["feeder_id"],
                "category": record["category"],
                "sanctioned_kw": (
                    float(record["sanctioned_kw"])
                    if not pd.isna(record["sanctioned_kw"])
                    else None
                ),
            }
            for record in frame.to_dict(orient="records")
        }

    def _load_flags(self) -> dict[str, dict[str, Any]]:
        if not self._flags_csv_path.is_file():
            LOGGER.warning(
                "Feature flags CSV was not found at %s; detail responses will "
                "omit feature values",
                self._flags_csv_path,
            )
            return {}
        frame = self._read_csv(self._flags_csv_path, "feature flags")
        self._require_columns(frame, self.FLAG_COLUMNS, "feature flags")
        frame = frame.copy()
        frame["meter_id"] = self._required_strings(
            frame, "meter_id", "feature flags"
        )
        if frame["meter_id"].duplicated().any():
            raise ScoreRepositoryLoadError(
                "feature flags CSV contains duplicate meter IDs"
            )
        if "category" in frame.columns:
            frame["category"] = frame["category"].astype("string").str.strip()
            if frame["category"].isna().any() or frame["category"].eq("").any():
                raise ScoreRepositoryLoadError(
                    "feature flags CSV contains a missing category"
                )

        numeric_flags: dict[str, pd.Series] = {}
        for column in ("zero_share", "silent_days"):
            values = pd.to_numeric(frame[column], errors="coerce")
            if (frame[column].notna() & values.isna()).any():
                raise ScoreRepositoryLoadError(
                    f"feature flags CSV contains an invalid {column}"
                )
            if not values.dropna().map(math.isfinite).all():
                raise ScoreRepositoryLoadError(
                    f"feature flags CSV contains a non-finite {column}"
                )
            numeric_flags[column] = values
        if (
            (numeric_flags["zero_share"].dropna() < 0).any()
            or (numeric_flags["zero_share"].dropna() > 1).any()
        ):
            raise ScoreRepositoryLoadError(
                "feature flags zero_share values must be between 0 and 1"
            )
        if (numeric_flags["silent_days"].dropna() < 0).any():
            raise ScoreRepositoryLoadError(
                "feature flags silent_days values cannot be negative"
            )

        boolean_values = frame["no_consumption"]
        if boolean_values.isna().any() or not pd.api.types.is_bool_dtype(
            boolean_values
        ):
            raise ScoreRepositoryLoadError(
                "feature flags no_consumption values must be booleans"
            )

        features = {}
        for record in frame.assign(
            zero_share=numeric_flags["zero_share"],
            silent_days=numeric_flags["silent_days"],
        ).to_dict(orient="records"):
            values = {
                key: value
                for key, value in {
                    "no_consumption": record["no_consumption"],
                    "zero_share": record["zero_share"],
                    "silent_days": record["silent_days"],
                }.items()
                if not pd.isna(value)
            }
            if "category" in record:
                values["_category"] = record["category"]
            features[record["meter_id"]] = values
        return features

    @staticmethod
    def _require_columns(
        frame: pd.DataFrame, required: set[str], label: str
    ) -> None:
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ScoreRepositoryLoadError(
                f"{label} CSV is missing required columns: {', '.join(missing)}"
            )

    @staticmethod
    def _required_strings(
        frame: pd.DataFrame, column: str, label: str
    ) -> pd.Series:
        values = frame[column].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ScoreRepositoryLoadError(
                f"{label} CSV contains a missing {column}"
            )
        return values

    @staticmethod
    def _parse_reasons(value: Any) -> list[str] | None:
        if pd.isna(value):
            return None
        names = []
        for reason in str(value).split(";"):
            name = reason.split(":", 1)[0].strip()
            if name:
                names.append(name)
        return list(dict.fromkeys(names))
