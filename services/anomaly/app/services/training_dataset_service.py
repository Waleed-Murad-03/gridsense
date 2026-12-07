"""Export inspection feedback as supervised labels without fitting a model."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from uuid import uuid4

import pandas as pd

from app.core.settings import REPO_ROOT, Settings
from app.repositories.feedback_repository import (
    FeedbackRepository,
    SQLiteFeedbackRepository,
)

OUTCOME_LABELS = {
    "confirmed": 1,
    "false_positive": 0,
    "no_issue": 0,
}
ALL_OUTCOMES = {*OUTCOME_LABELS, "access_denied"}
TRAINING_COLUMNS = [
    "inspection_id",
    "meter_id",
    "label",
    "inspected_on",
    "status",
    "outcome",
    "inspector",
    "notes",
    "created_at",
    "updated_at",
    "submitted_by",
    "model_version",
    "source",
]
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "data" / "processed" / "anomaly" / "training"
)


class TrainingDatasetSourceError(RuntimeError):
    """Raised when a configured feedback source cannot be read safely."""


@dataclass(frozen=True)
class TrainingDatasetResult:
    records: list[dict[str, Any]]
    report: dict[str, Any]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class FeatureAlignmentResult:
    records: pd.DataFrame
    excluded: list[dict[str, str]]
    report: dict[str, int]


class TrainingDatasetService:
    """Read persisted API feedback and legacy labels without mutating either."""

    def __init__(
        self,
        feedback_repository: FeedbackRepository,
        legacy_csv_path: Path | str | None = None,
    ) -> None:
        self._feedback_repository = feedback_repository
        self._legacy_csv_path = (
            Path(legacy_csv_path) if legacy_csv_path is not None else None
        )

    def generate(self, *, recorded_before: datetime | None = None) -> TrainingDatasetResult:
        persisted = self._feedback_repository.list_feedback()
        if recorded_before is not None:
            available = []
            for record in persisted:
                timestamp = _parse_datetime(record.get("created_at"))
                if timestamp is not None and datetime.fromisoformat(timestamp) < recorded_before:
                    available.append(record)
            persisted = available
        legacy: list[dict[str, Any]] = []
        legacy_available = False
        if self._legacy_csv_path is not None and self._legacy_csv_path.is_file():
            legacy = self._read_legacy_csv(self._legacy_csv_path)
            legacy_available = True

        result = build_training_dataset(
            [*legacy, *persisted],
            stored_inspections=len(persisted),
            legacy_inspections=len(legacy),
            legacy_source_available=legacy_available,
        )
        return result

    @staticmethod
    def _read_legacy_csv(path: Path) -> list[dict[str, Any]]:
        try:
            frame = pd.read_csv(
                path,
                dtype={
                    "inspection_id": "string",
                    "meter_id": "string",
                    "outcome": "string",
                    "inspector": "string",
                    "inspected_on": "string",
                },
            )
        except pd.errors.EmptyDataError as exc:
            raise TrainingDatasetSourceError(
                f"legacy inspection CSV is empty: {path}"
            ) from exc
        except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
            raise TrainingDatasetSourceError(
                f"could not read legacy inspection CSV at {path}: {exc}"
            ) from exc
        required = {"inspection_id", "meter_id", "outcome", "inspector", "inspected_on"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise TrainingDatasetSourceError(
                f"legacy inspection CSV is missing columns: {', '.join(missing)}"
            )
        records = []
        for record in frame.to_dict(orient="records"):
            record["created_at"] = None
            record["updated_at"] = None
            record["submitted_by"] = None
            record["source"] = "legacy_csv"
            records.append(record)
        return records


def build_training_dataset(
    source_records: Iterable[Mapping[str, Any]],
    *,
    stored_inspections: int | None = None,
    legacy_inspections: int = 0,
    legacy_source_available: bool = False,
) -> TrainingDatasetResult:
    """Validate, deduplicate and label records; never creates uninspected negatives."""
    raw_records = list(source_records)
    status_counts = Counter(
        _outcome_value(record)
        for record in raw_records
        if _outcome_value(record) in ALL_OUTCOMES
    )
    invalid_indices: set[int] = set()
    invalid_reasons: Counter[str] = Counter()
    valid_records: list[tuple[int, dict[str, Any]]] = []

    for index, record in enumerate(raw_records):
        normalized, errors = _normalize_record(record)
        if errors:
            invalid_indices.add(index)
            invalid_reasons.update(errors)
        else:
            valid_records.append((index, normalized))

    duplicate_indices: set[int] = set()
    conflict_indices: set[int] = set()
    parent = list(range(len(valid_records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    def union_matching(
        key_builder: Callable[[dict[str, Any]], tuple[Any, ...]]
    ) -> None:
        first_by_key: dict[tuple[Any, ...], int] = {}
        for valid_index, (_, record) in enumerate(valid_records):
            key = key_builder(record)
            if key in first_by_key:
                union(first_by_key[key], valid_index)
            else:
                first_by_key[key] = valid_index

    union_matching(lambda record: (record["inspection_id"],))
    union_matching(
        lambda record: (
            record["meter_id"],
            record["inspected_on"],
            record["inspector"],
        )
    )
    components: dict[int, list[int]] = {}
    for index in range(len(valid_records)):
        components.setdefault(find(index), []).append(index)

    for component in components.values():
        if len(component) < 2:
            continue
        fingerprints = {
            _feedback_fingerprint(valid_records[index][1])
            for index in component
        }
        source_indices = [valid_records[index][0] for index in component]
        if len(fingerprints) > 1:
            conflict_indices.update(source_indices)
        else:
            duplicate_indices.update(source_indices[1:])

    records: list[dict[str, Any]] = []
    denied_indices: set[int] = set()
    for source_index, record in valid_records:
        if source_index in conflict_indices or source_index in duplicate_indices:
            continue
        if record["outcome"] == "access_denied":
            denied_indices.add(source_index)
            continue
        records.append(
            {
                "inspection_id": record["inspection_id"],
                "meter_id": record["meter_id"],
                "label": OUTCOME_LABELS[record["outcome"]],
                "inspected_on": record["inspected_on"].isoformat(),
                "status": record["outcome"],
                "outcome": record["outcome"],
                "inspector": record["inspector"],
                "notes": record["notes"],
                "created_at": record["created_at"],
                "updated_at": record["updated_at"],
                "submitted_by": record["submitted_by"],
                "model_version": record["model_version"],
                "source": record["source"],
            }
        )

    excluded = (
        invalid_indices
        | duplicate_indices
        | conflict_indices
        | denied_indices
    )
    positive = sum(record["label"] == 1 for record in records)
    negative = sum(record["label"] == 0 for record in records)
    dataset_id = str(uuid4())
    generated_at = _utc_now()
    report = {
        "dataset_id": dataset_id,
        "generated_at": generated_at,
        "total_stored_inspections": (
            len(raw_records) - legacy_inspections
            if stored_inspections is None
            else stored_inspections
        ),
        "legacy_csv_inspections": legacy_inspections,
        "total_records_examined": len(raw_records),
        "confirmed_records": status_counts["confirmed"],
        "false_positive_records": status_counts["false_positive"],
        "no_issue_records": status_counts["no_issue"],
        "access_denied_records": status_counts["access_denied"],
        "eligible_positive_labels": positive,
        "eligible_negative_labels": negative,
        "excluded_records": len(excluded),
        "duplicate_records_detected": len(duplicate_indices),
        "conflicting_records_detected": len(conflict_indices),
        "missing_or_invalid_records": len(invalid_indices),
        "included_records": len(records),
        "excluded_reason_counts": {
            **dict(sorted(invalid_reasons.items())),
            **(
                {"duplicate_records": len(duplicate_indices)}
                if duplicate_indices
                else {}
            ),
            **(
                {"conflicting_records": len(conflict_indices)}
                if conflict_indices
                else {}
            ),
            **(
                {"access_denied": len(denied_indices)}
                if denied_indices
                else {}
            ),
        },
        "legacy_source_available": legacy_source_available,
        "uninspected_meters_used_as_negative": 0,
    }
    metadata = {
        "dataset_id": dataset_id,
        "dataset_version": "inspection-labels-v1",
        "generated_at": generated_at,
        "included_inspection_ids": [
            record["inspection_id"] for record in records
        ],
        "positive_labels": positive,
        "negative_labels": negative,
        "excluded_records": len(excluded),
    }
    return TrainingDatasetResult(records, report, metadata)


def align_feature_snapshots(
    training_records: Iterable[Mapping[str, Any]],
    feature_snapshots: pd.DataFrame,
) -> FeatureAlignmentResult:
    """Attach the latest feature snapshot strictly before each inspection date."""
    snapshots = feature_snapshots.copy()
    required = {"meter_id", "feature_as_of"}
    missing = required - set(snapshots.columns)
    if missing:
        raise ValueError(
            f"feature snapshots are missing columns: {', '.join(sorted(missing))}"
        )
    label_rows = list(training_records)
    if snapshots.empty:
        excluded = [
            {
                "inspection_id": str(record.get("inspection_id", "")),
                "reason": "missing_feature_snapshot",
            }
            for record in label_rows
        ]
        return FeatureAlignmentResult(
            pd.DataFrame(),
            excluded,
            {
                "eligible_labels": len(label_rows),
                "aligned_records": 0,
                "excluded_records": len(excluded),
                "invalid_snapshot_dates": 0,
            },
        )

    snapshots["meter_id"] = snapshots["meter_id"].astype("string").str.strip()
    snapshots["_feature_day"] = pd.to_datetime(
        snapshots["feature_as_of"], errors="coerce"
    ).dt.date
    invalid_snapshot_dates = int(snapshots["_feature_day"].isna().sum())
    snapshots = snapshots.loc[
        snapshots["meter_id"].notna() & snapshots["_feature_day"].notna()
    ].copy()
    if snapshots.duplicated(["meter_id", "_feature_day"]).any():
        raise ValueError(
            "feature snapshots contain duplicate meter_id/feature_as_of rows"
        )

    snapshot_columns = [
        column
        for column in snapshots.columns
        if column not in {"meter_id", "feature_as_of", "_feature_day"}
    ]
    collisions = set(snapshot_columns) & set(TRAINING_COLUMNS)
    if collisions:
        raise ValueError(
            "feature snapshot columns collide with label fields: "
            + ", ".join(sorted(collisions))
        )
    aligned: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    for record in label_rows:
        inspection_day = _parse_date(record.get("inspected_on"))
        inspection_id = str(record.get("inspection_id", ""))
        meter_id = str(record.get("meter_id", "")).strip()
        if inspection_day is None or not meter_id:
            excluded.append(
                {
                    "inspection_id": inspection_id,
                    "reason": "invalid_inspection_date_or_meter_id",
                }
            )
            continue
        meter_snapshots = snapshots.loc[snapshots["meter_id"].eq(meter_id)]
        eligible = meter_snapshots.loc[
            meter_snapshots["_feature_day"].lt(inspection_day)
        ]
        if eligible.empty:
            reason = (
                "post_inspection_snapshots_only"
                if not meter_snapshots.empty
                else "missing_feature_snapshot"
            )
            excluded.append({"inspection_id": inspection_id, "reason": reason})
            continue
        selected = eligible.sort_values("_feature_day").iloc[-1]
        aligned_record = dict(record)
        aligned_record["feature_as_of"] = selected["_feature_day"].isoformat()
        aligned_record.update(
            {column: selected[column] for column in snapshot_columns}
        )
        aligned.append(aligned_record)

    return FeatureAlignmentResult(
        pd.DataFrame(aligned),
        excluded,
        {
            "eligible_labels": len(label_rows),
            "aligned_records": len(aligned),
            "excluded_records": len(excluded),
            "invalid_snapshot_dates": invalid_snapshot_dates,
        },
    )


def write_training_artifacts(
    result: TrainingDatasetResult,
    output_dir: Path | str,
) -> dict[str, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"inspection-training-{result.metadata['dataset_id']}"
    dataset_path = directory / f"{stem}.csv"
    report_path = directory / f"{stem}.json"
    dataset_tmp = dataset_path.with_suffix(".csv.tmp")
    report_tmp = report_path.with_suffix(".json.tmp")

    pd.DataFrame(result.records, columns=TRAINING_COLUMNS).to_csv(
        dataset_tmp, index=False
    )
    report_tmp.write_text(
        json.dumps(
            {"metadata": result.metadata, "report": result.report},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    os.replace(dataset_tmp, dataset_path)
    os.replace(report_tmp, report_path)
    return {"dataset": dataset_path, "report": report_path}


def _normalize_record(
    record: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    if not isinstance(record, Mapping):
        return None, ["invalid_record"]

    inspection_id = _required_text(record.get("inspection_id"))
    meter_id = _required_text(record.get("meter_id"))
    inspector = _required_text(record.get("inspector"))
    outcome = _outcome_value(record)
    inspected_on = _parse_date(record.get("inspected_on"))
    if inspection_id is None:
        errors.append("missing_inspection_id")
    if meter_id is None:
        errors.append("missing_meter_id")
    if inspector is None:
        errors.append("missing_inspector")
    if outcome not in ALL_OUTCOMES:
        errors.append("invalid_outcome")
    if inspected_on is None:
        errors.append("invalid_inspected_on")

    notes = record.get("notes")
    if _is_missing(notes):
        notes = None
    elif not isinstance(notes, str):
        errors.append("invalid_notes")
    created_at_value = record.get("created_at")
    created_at = _parse_datetime(created_at_value)
    if not _is_missing(created_at_value) and created_at is None:
        errors.append("invalid_created_at")
    updated_at_value = record.get("updated_at")
    updated_at = _parse_datetime(updated_at_value)
    if not _is_missing(updated_at_value) and updated_at is None:
        errors.append("invalid_updated_at")
    submitted_by = record.get("submitted_by")
    if _is_missing(submitted_by):
        submitted_by = None
    elif not isinstance(submitted_by, str):
        errors.append("invalid_submitted_by")
    model_version = record.get("model_version")
    if _is_missing(model_version):
        model_version = None
    elif not isinstance(model_version, str):
        errors.append("invalid_model_version")
    source = record.get("source", "persisted_feedback")
    if not isinstance(source, str) or not source:
        errors.append("invalid_source")

    if errors:
        return None, errors
    return (
        {
            "inspection_id": inspection_id,
            "meter_id": meter_id,
            "inspector": inspector,
            "outcome": outcome,
            "inspected_on": inspected_on,
            "notes": notes,
            "created_at": created_at,
            "updated_at": updated_at,
            "submitted_by": submitted_by,
            "model_version": model_version,
            "source": source,
        },
        [],
    )


def _feedback_fingerprint(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        record["meter_id"],
        record["inspected_on"],
        record["inspector"],
        record["outcome"],
        record["notes"],
    )


def _outcome_value(record: Mapping[str, Any]) -> Any:
    if not isinstance(record, Mapping):
        return None
    return record.get("outcome", record.get("status"))


def _required_text(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _parse_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == value else None


def _parse_datetime(value: Any) -> str | None:
    if _is_missing(value):
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        return None
    return (
        parsed.astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export inspection feedback as a supervised label dataset."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    settings = Settings.from_env()
    feedback_repository = SQLiteFeedbackRepository(settings.feedback_db_path)
    result = TrainingDatasetService(
        feedback_repository, settings.legacy_inspections_csv_path
    ).generate()
    artifacts = write_training_artifacts(result, args.output_dir)
    print(
        json.dumps(
            {
                "metadata": result.metadata,
                "report": result.report,
                "artifacts": {name: str(path) for name, path in artifacts.items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
