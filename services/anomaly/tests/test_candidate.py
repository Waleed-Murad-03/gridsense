from datetime import date

import pandas as pd
from fastapi.testclient import TestClient

from app.core.auth import create_token
from app.core.settings import Settings
from app.main import create_app
from app.repositories.feedback_repository import SQLiteFeedbackRepository
from app.repositories.score_repository import StubScoreRepository
from app.services.training_dataset_service import TrainingDatasetService
from candidate import evaluate_rankings, inspection_cohorts, point_in_time_rows, prepare_observed_hours
from config import SUPERVISED_FEATURES
from models import fit_inspection_models, fit_supervised_models


def test_feedback_reaches_preinspection_training_rows(tmp_path, monkeypatch):
    settings = Settings.from_env({
        "ANOMALY_FEEDBACK_DB": str(tmp_path / "feedback.sqlite3"),
        "ANOMALY_HISTORY_CSV": str(tmp_path / "missing.csv.gz"),
    })
    repository = SQLiteFeedbackRepository(settings.feedback_db_path)
    monkeypatch.setattr(
        SQLiteFeedbackRepository, "_utc_now", staticmethod(lambda: "2024-10-07T10:00:00+00:00")
    )
    app = create_app(
        settings=settings, score_repository=StubScoreRepository(), feedback_repository=repository,
    )
    token = create_token("operator-1", "operator", settings.jwt_secret)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/anomalies/M000346/feedback",
            headers={"Authorization": f"Bearer {token}"},
            json={"outcome": "confirmed", "inspector": "inspector-1", "inspected_on": "2024-10-07"},
        )
        assert response.status_code == 201
        metrics = client.get("/metrics").text
        assert '/anomalies/{meter_id}/feedback",status="201"} 1' in metrics
        assert 'anomaly_model_info{version="stub-0.1.0"} 1' in metrics
        assert "M000346" not in metrics

    records = TrainingDatasetService(repository).generate().records
    before = pd.Timestamp("2024-10-07", tz="Asia/Kolkata").to_pydatetime()
    after = pd.Timestamp("2024-10-08", tz="Asia/Kolkata").to_pydatetime()
    assert TrainingDatasetService(repository).generate(recorded_before=before).records == []
    assert TrainingDatasetService(repository).generate(recorded_before=after).records == records
    labels_early, _, _ = inspection_cohorts(records, date(2024, 10, 6), date(2024, 10, 5))
    assert labels_early.empty
    labels, timed_train, holdout = inspection_cohorts(
        records, date(2024, 10, 31), date(2024, 10, 6)
    )
    assert timed_train.empty
    assert holdout["meter_id"].tolist() == ["M000346"]
    calls = []

    def snapshot(day, meters):
        calls.append((day, meters))
        return pd.DataFrame({"meter_id": ["M000346"], "mean_kwh": [12.0]})

    training = point_in_time_rows(labels, snapshot, date(2024, 10, 1))
    assert calls == [(date(2024, 10, 6), ("M000346",))]
    assert training.iloc[0]["inspection_id"] == response.json()["inspection_id"]
    assert training.iloc[0]["label"] == 1
    assert training.iloc[0]["feature_as_of"] == "2024-10-06"


def test_holdout_excludes_repeated_meters_and_feedback_recorded_after_cutoff():
    def record(meter, day, *, created=None):
        return {
            "inspection_id": f"{meter}/{day}", "meter_id": meter, "label": 1,
            "inspected_on": day, "created_at": created,
            "source": "persisted_feedback" if created else "legacy_csv",
        }

    labels = [
        record("M1", "2024-10-04"), record("M1", "2024-10-07"),
        record("M2", "2024-10-04", created="2024-10-06T19:00:00Z"),
        record("M3", "2024-10-04", created="2024-10-06T18:00:00Z"),
        record("M4", "2024-11-05"),
        record("M5", "2024-10-04", created="2024-10-31T18:30:00Z"),
    ]
    candidate, train, holdout = inspection_cohorts(labels, date(2024, 10, 31), date(2024, 10, 6))
    assert set(candidate["meter_id"]) == {"M1", "M2", "M3"}
    assert candidate["meter_id"].tolist().count("M1") == 2
    assert train["meter_id"].tolist() == ["M3"]
    assert holdout["meter_id"].tolist() == ["M1"]
    following_day, _, _ = inspection_cohorts(labels, date(2024, 11, 1), date(2024, 10, 6))
    assert "M5" in following_day["meter_id"].values


def test_full_queue_precision_is_observed_lower_bound():
    meters = [f"M{i:02d}" for i in range(20)]
    scores = pd.DataFrame({"meter_id": meters, "baseline": range(20)})
    labels = pd.DataFrame({"meter_id": [meters[-1], meters[0]], "label": [1, 0]})
    result = evaluate_rankings(scores, labels, set())
    assert result["metrics"]["baseline"]["average_precision"] == 1
    top_k = result["metrics"]["baseline"]["top_k"][20]
    assert top_k == {
        "confirmed_hits": 1,
        "verified_false_positives": 1,
        "unverified_alerts": 18,
        "precision_among_inspected": 0.5,
        "inspected_queue_coverage": 0.1,
        "observed_precision_lower_bound": 0.05,
        "recall_of_confirmed_holdout": 1.0,
        "recall_of_confirmed_holdout_ci95": top_k["recall_of_confirmed_holdout_ci95"],
        "lift_among_inspected": 1.0,
        "full_roster_lift": None,
    }
    assert top_k["recall_of_confirmed_holdout_ci95"][0] < 0.25
    assert result["metrics"]["baseline"]["average_precision_ci95"] == [1.0, 1.0]


def test_supervised_fit_consumes_separate_feedback_features():
    meters = [f"M{i:02d}" for i in range(10)]
    labels = pd.DataFrame({"meter_id": meters, "label": [0] * 5 + [1] * 5})
    training = labels.assign(category="household")
    for feature in SUPERVISED_FEATURES:
        training[feature] = training["label"] * 10
    scoring = training.assign(meter_id=[f"new-{meter}" for meter in meters])
    scores, _ = fit_supervised_models(scoring, labels, training_features=training, forest_estimators=2)
    assert scores["meter_id"].tolist() == scoring["meter_id"].tolist()
    assert scores.iloc[-1]["logistic_probability"] > scores.iloc[0]["logistic_probability"]


def test_standard_alignment_prefers_observed_hour_timestamp():
    readings = pd.DataFrame({
        "meter_id": ["M1", "M1"],
        "ts_start": ["2024-10-01T00:00:00+05:30", "2024-10-01T00:15:00+05:30"],
        "kwh": [1.2, 3.4],
    })
    result = prepare_observed_hours(readings)
    assert result["kwh"].tolist() == [1.2]
    assert result.iloc[0]["ts_start"].isoformat() == "2024-09-30T18:30:00+00:00"


def test_repeat_inspections_are_grouped_in_supervised_tuning():
    meters = [f"M{i:02d}" for i in range(16)]
    scoring = pd.DataFrame({"meter_id": meters, "category": "household"})
    for feature in SUPERVISED_FEATURES:
        scoring[feature] = list(range(16))
    inspections = scoring.assign(label=[0] * 8 + [1] * 8)
    inspections = pd.concat([inspections, inspections], ignore_index=True)
    results, models = fit_inspection_models(scoring, inspections, fit_forest=False)
    assert len(results) == len(meters)
    for train, test in models["logistic"].cv:
        assert set(inspections.iloc[train]["meter_id"]).isdisjoint(inspections.iloc[test]["meter_id"])
