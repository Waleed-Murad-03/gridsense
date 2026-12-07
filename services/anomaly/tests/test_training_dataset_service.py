from copy import deepcopy

import pandas as pd
import pytest

from app.services.training_dataset_service import (
    TrainingDatasetService,
    align_feature_snapshots,
    build_training_dataset,
    write_training_artifacts,
)
from app.repositories.feedback_repository import SQLiteFeedbackRepository


def feedback(
    inspection_id,
    meter_id="M000001",
    outcome="confirmed",
    inspected_on="2024-06-15",
    inspector="inspector-1",
    notes=None,
    **extra,
):
    return {
        "inspection_id": inspection_id,
        "meter_id": meter_id,
        "outcome": outcome,
        "inspected_on": inspected_on,
        "inspector": inspector,
        "notes": notes,
        **extra,
    }


def test_training_labels_include_only_inspected_eligible_outcomes():
    source = [
        feedback("I1", outcome="confirmed"),
        feedback("I2", "M000002", "false_positive"),
        feedback("I3", "M000003", "no_issue"),
        feedback("I4", "M000004", "access_denied"),
    ]
    result = build_training_dataset(source)

    assert [(row["inspection_id"], row["label"]) for row in result.records] == [
        ("I1", 1),
        ("I2", 0),
        ("I3", 0),
    ]
    assert result.report["confirmed_records"] == 1
    assert result.report["false_positive_records"] == 1
    assert result.report["no_issue_records"] == 1
    assert result.report["access_denied_records"] == 1
    assert result.report["eligible_positive_labels"] == 1
    assert result.report["eligible_negative_labels"] == 2
    assert result.report["excluded_records"] == 1
    assert result.report["uninspected_meters_used_as_negative"] == 0


def test_training_dataset_reports_duplicates_and_conflicts():
    source = [
        feedback("D1", "M000001", notes="same"),
        feedback("D2", "M000001", notes="same"),
        feedback("C1", "M000002", "confirmed"),
        feedback("C2", "M000002", "no_issue"),
    ]
    result = build_training_dataset(source)

    assert [row["inspection_id"] for row in result.records] == ["D1"]
    assert result.report["duplicate_records_detected"] == 1
    assert result.report["conflicting_records_detected"] == 2
    assert result.report["excluded_records"] == 3


def test_training_dataset_excludes_missing_and_invalid_records():
    source = [
        feedback("I1", meter_id=""),
        feedback("I2", outcome="unknown"),
        feedback("I3", inspected_on="2024-02-31"),
        {"inspection_id": "I4", "outcome": "confirmed"},
        None,
    ]
    result = build_training_dataset(source)

    assert result.records == []
    assert result.report["missing_or_invalid_records"] == 5
    assert result.report["excluded_records"] == 5
    assert result.report["eligible_positive_labels"] == 0


def test_dataset_generation_reads_legacy_and_persistent_sources_without_mutation(
    tmp_path,
):
    legacy_csv = tmp_path / "inspection_labels.csv"
    pd.DataFrame(
        [
            {
                "inspection_id": "LEG-1",
                "meter_id": "M000001",
                "outcome": "confirmed",
                "inspector": "INS01",
                "inspected_on": "2024-04-17",
                "ts": "2024-04-16T18:30:00Z",
            }
        ]
    ).to_csv(legacy_csv, index=False)
    repository = SQLiteFeedbackRepository(tmp_path / "feedback.sqlite3")
    repository.record_feedback(
        meter_id="M000002",
        inspected_on=pd.Timestamp("2024-08-01").date(),
        inspector="inspector-2",
        outcome="no_issue",
        notes=None,
        submitted_by="operator-1",
        model_version="stub-0.1.0",
    )
    persisted = repository.list_feedback()
    original = deepcopy(persisted)

    result = TrainingDatasetService(repository, legacy_csv).generate()

    assert len(result.records) == 2
    legacy = next(row for row in result.records if row["source"] == "legacy_csv")
    api_row = next(row for row in result.records if row["source"] == "api_feedback")
    assert legacy["created_at"] is None
    assert legacy["label"] == 1
    assert api_row["created_at"].endswith("Z")
    assert result.report["total_stored_inspections"] == 1
    assert result.report["legacy_csv_inspections"] == 1
    assert result.report["included_records"] == 2
    assert result.metadata["included_inspection_ids"] == [
        "LEG-1",
        api_row["inspection_id"],
    ]
    assert persisted == original


def test_empty_feature_snapshots_report_all_labels_as_excluded():
    labels = [feedback("I1"), feedback("I2", "M000002")]

    result = align_feature_snapshots(labels, pd.DataFrame(columns=["meter_id", "feature_as_of"]))

    assert result.records.empty
    assert len(result.excluded) == 2
    assert result.report["eligible_labels"] == 2
    assert result.report["excluded_records"] == 2


def test_training_artifacts_include_dataset_traceability(tmp_path):
    result = build_training_dataset(
        [feedback("I1", created_at="2024-06-15T10:00:00Z")]
    )

    paths = write_training_artifacts(result, tmp_path)
    exported = pd.read_csv(paths["dataset"])
    report = pd.read_json(paths["report"], typ="series")

    assert exported.loc[0, "inspection_id"] == "I1"
    assert exported.loc[0, "label"] == 1
    assert result.metadata["dataset_id"] in paths["dataset"].name
    assert report["metadata"]["included_inspection_ids"] == ["I1"]


def test_feature_alignment_uses_only_snapshots_before_inspection_date():
    dataset = build_training_dataset(
        [
            feedback("I1", "M000001", "confirmed", "2024-06-15"),
            feedback("I2", "M000002", "no_issue", "2024-06-15"),
            feedback("I3", "M000003", "confirmed", "2024-06-15"),
        ]
    )
    snapshots = pd.DataFrame(
        [
            {"meter_id": "M000001", "feature_as_of": "2024-06-14", "mean_kwh": 2.0},
            {"meter_id": "M000001", "feature_as_of": "2024-06-15", "mean_kwh": 9.0},
            {"meter_id": "M000001", "feature_as_of": "2024-06-20", "mean_kwh": 99.0},
            {"meter_id": "M000002", "feature_as_of": "2024-06-16", "mean_kwh": 5.0},
        ]
    )

    result = align_feature_snapshots(dataset.records, snapshots)

    assert result.records["inspection_id"].tolist() == ["I1"]
    assert result.records.loc[0, "feature_as_of"] == "2024-06-14"
    assert result.records.loc[0, "mean_kwh"] == 2.0
    assert result.records.loc[0, "label"] == 1
    assert {row["reason"] for row in result.excluded} == {
        "post_inspection_snapshots_only",
        "missing_feature_snapshot",
    }
    assert result.report["aligned_records"] == 1
    assert result.report["excluded_records"] == 2


def test_feature_alignment_rejects_duplicate_meter_day_snapshots():
    with pytest.raises(ValueError, match="duplicate meter_id/feature_as_of"):
        align_feature_snapshots(
            [feedback("I1")],
            pd.DataFrame(
                [
                    {
                        "meter_id": "M000001",
                        "feature_as_of": "2024-06-14",
                        "mean_kwh": 2.0,
                    },
                    {
                        "meter_id": "M000001",
                        "feature_as_of": "2024-06-14",
                        "mean_kwh": 3.0,
                    },
                ]
            ),
        )
