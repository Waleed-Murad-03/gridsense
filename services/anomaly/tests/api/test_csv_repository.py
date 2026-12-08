import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.auth import User, current_user
from app.core.settings import Settings
from app.main import create_app
from app.repositories.feedback_repository import SQLiteFeedbackRepository
from app.repositories.score_repository import (
    CsvScoreRepository,
    ScoreRepositoryLoadError,
)


def write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def write_inputs(directory: Path, score_rows: list[dict] | None = None) -> tuple[Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    scores_path = directory / "final_scores.csv"
    meters_path = directory / "meters.csv"
    flags_path = directory / "no_consumption_flags.csv"
    write_csv(
        scores_path,
        score_rows
        or [
            {
                "meter_id": "M000002",
                "run_id": "run-1",
                "score": 0.7,
                "rank": 2,
                "reasons": "peer_z:+5.4σ",
                "model_version": "0.1.0",
            },
            {
                "meter_id": "M000001",
                "run_id": "run-1",
                "score": 0.9,
                "rank": 1,
                "reasons": "zero_share:+10.0σ; zero_streak_max:+10.0σ",
                "model_version": "0.1.0",
            },
        ],
    )
    write_csv(
        meters_path,
        [
            {
                "meter_id": "M000001",
                "feeder_id": "F01",
                "category": "household",
                "sanctioned_kw": 1.5,
            },
            {
                "meter_id": "M000002",
                "feeder_id": "F02",
                "category": "industrial",
                "sanctioned_kw": 9.0,
            },
        ],
    )
    write_csv(
        flags_path,
        [
            {
                "meter_id": "M000001",
                "category": "household",
                "no_consumption": True,
                "zero_share": 0.95,
                "silent_days": 0,
            },
            {
                "meter_id": "M000002",
                "category": "industrial",
                "no_consumption": False,
                "zero_share": 0.02,
                "silent_days": 1,
            },
        ],
    )
    return scores_path, meters_path, flags_path


def test_csv_repository_maps_scores_and_metadata_and_filters(tmp_path):
    scores_path, meters_path, flags_path = write_inputs(tmp_path)
    repository = CsvScoreRepository(scores_path, meters_path, flags_path)

    top = repository.list_scores(None, 1, None)
    assert len(top) == 1
    assert top[0]["meter_id"] == "M000001"
    assert top[0]["score"] == 0.9
    assert top[0]["rank"] == 1
    assert top[0]["reasons"] == ["zero_share", "zero_streak_max"]
    assert top[0]["model_version"] == "0.1.0"
    assert top[0]["feeder_id"] == "F01"
    assert top[0]["category"] == "household"

    detail = repository.get_detail("M000001")
    assert detail is not None
    assert detail["sanctioned_kw"] == 1.5
    assert detail["features"] == {
        "no_consumption": True,
        "zero_share": 0.95,
        "silent_days": 0,
    }
    assert "history_daily" not in detail
    assert repository.list_scores("F02", 10, None)[0]["meter_id"] == "M000002"
    assert repository.model_version == "0.1.0"
    assert repository.is_stub is False


def test_csv_repository_rejects_since_without_score_timestamps(tmp_path):
    scores_path, meters_path, flags_path = write_inputs(tmp_path)
    repository = CsvScoreRepository(scores_path, meters_path, flags_path)

    with pytest.raises(ValueError, match="no scored_at column"):
        repository.list_scores(
            None, 10, datetime(2024, 9, 1, tzinfo=timezone.utc)
        )


def test_csv_repository_filters_by_since_and_returns_scored_at(tmp_path):
    scores_path, meters_path, flags_path = write_inputs(
        tmp_path,
        score_rows=[
            {
                "meter_id": "M000002",
                "run_id": "run-1",
                "score": 0.7,
                "rank": 2,
                "reasons": "peer_z:+5.4σ",
                "model_version": "0.1.0",
                "scored_at": "2024-08-31T12:00:00Z",
            },
            {
                "meter_id": "M000001",
                "run_id": "run-1",
                "score": 0.9,
                "rank": 1,
                "reasons": "zero_share:+10.0σ",
                "model_version": "0.1.0",
                "scored_at": "2024-08-31T19:00:00Z",
            },
        ],
    )
    repository = CsvScoreRepository(scores_path, meters_path, flags_path)

    results = repository.list_scores(
        None, 10, datetime.fromisoformat("2024-09-01T00:00:00+05:30")
    )

    assert [row["meter_id"] for row in results] == ["M000001"]
    assert results[0]["scored_at"] == datetime(
        2024, 8, 31, 19, tzinfo=timezone.utc
    )


def test_csv_repository_rejects_missing_score_file(tmp_path):
    _, meters_path, flags_path = write_inputs(tmp_path)
    with pytest.raises(ScoreRepositoryLoadError, match="score CSV was not found"):
        CsvScoreRepository(tmp_path / "missing.csv", meters_path, flags_path)


def test_csv_repository_rejects_empty_score_file(tmp_path):
    _, meters_path, flags_path = write_inputs(tmp_path)
    scores_path = tmp_path / "empty.csv"
    scores_path.write_text("", encoding="utf-8")

    with pytest.raises(ScoreRepositoryLoadError, match="CSV is empty"):
        CsvScoreRepository(scores_path, meters_path, flags_path)


def test_csv_repository_rejects_missing_score_columns(tmp_path):
    _, meters_path, flags_path = write_inputs(tmp_path)
    scores_path = tmp_path / "bad-columns.csv"
    write_csv(scores_path, [{"meter_id": "M000001", "score": 0.5}])

    with pytest.raises(ScoreRepositoryLoadError, match="missing required columns"):
        CsvScoreRepository(scores_path, meters_path, flags_path)


def test_csv_repository_rejects_duplicate_meter_records(tmp_path):
    scores_path, meters_path, flags_path = write_inputs(
        tmp_path,
        [
            {
                "meter_id": "M000001",
                "run_id": "run-1",
                "score": 0.9,
                "rank": 1,
                "reasons": "peer_z:+1.0σ",
                "model_version": "0.1.0",
            },
            {
                "meter_id": "M000001",
                "run_id": "run-1",
                "score": 0.8,
                "rank": 2,
                "reasons": "peer_z:+0.5σ",
                "model_version": "0.1.0",
            },
        ],
    )

    with pytest.raises(ScoreRepositoryLoadError, match="duplicate meter IDs"):
        CsvScoreRepository(scores_path, meters_path, flags_path)


@pytest.mark.parametrize("invalid_score", ["not-a-score", ""])
def test_csv_repository_rejects_invalid_or_missing_scores(tmp_path, invalid_score):
    scores_path, meters_path, flags_path = write_inputs(
        tmp_path,
        [
            {
                "meter_id": "M000001",
                "run_id": "run-1",
                "score": invalid_score,
                "rank": 1,
                "reasons": "peer_z:+1.0σ",
                "model_version": "0.1.0",
            }
        ],
    )

    with pytest.raises(ScoreRepositoryLoadError, match="missing or non-finite score"):
        CsvScoreRepository(scores_path, meters_path, flags_path)


def test_api_serves_csv_data_and_omits_unavailable_history(tmp_path):
    scores_path, meters_path, flags_path = write_inputs(tmp_path)
    repository = CsvScoreRepository(scores_path, meters_path, flags_path)
    app = create_app(
        score_repository=repository,
        feedback_repository=SQLiteFeedbackRepository(
            tmp_path / "feedback.sqlite3"
        ),
    )
    app.dependency_overrides[current_user] = lambda: User(
        username="csv-test-operator", role="operator"
    )

    with TestClient(app) as client:
        listing = client.get("/api/v1/anomalies?top_k=1")
        detail = client.get("/api/v1/anomalies/M000001")
        since = client.get(
            "/api/v1/anomalies?since=2024-09-01T00:00:00Z"
        )

    assert listing.status_code == 200
    item = listing.json()["items"][0]
    assert item["meter_id"] == "M000001"
    assert item["score"] == 0.9
    assert item["rank"] == 1
    assert "scored_at" not in item
    assert listing.json()["model_version"] == "0.1.0"

    assert detail.status_code == 200
    assert detail.json()["feeder_id"] == "F01"
    assert detail.json()["category"] == "household"
    assert detail.json()["features"]["zero_share"] == 0.95
    assert "history_daily" not in detail.json()

    assert since.status_code == 422
    assert since.json()["code"] == "validation_error"
    assert since.headers["X-Request-ID"] == since.json()["request_id"]


def test_api_filters_scores_since_and_returns_scored_at(tmp_path):
    scores_path, meters_path, flags_path = write_inputs(
        tmp_path,
        score_rows=[
            {
                "meter_id": "M000002",
                "run_id": "run-1",
                "score": 0.7,
                "rank": 2,
                "reasons": "peer_z:+5.4σ",
                "model_version": "0.1.0",
                "scored_at": "2024-08-31T12:00:00Z",
            },
            {
                "meter_id": "M000001",
                "run_id": "run-1",
                "score": 0.9,
                "rank": 1,
                "reasons": "zero_share:+10.0σ",
                "model_version": "0.1.0",
                "scored_at": "2024-08-31T19:00:00Z",
            },
        ],
    )
    app = create_app(
        score_repository=CsvScoreRepository(scores_path, meters_path, flags_path),
        feedback_repository=SQLiteFeedbackRepository(
            tmp_path / "feedback.sqlite3"
        ),
    )
    app.dependency_overrides[current_user] = lambda: User(
        username="csv-test-operator", role="operator"
    )

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/anomalies",
            params={"since": "2024-09-01T00:00:00+05:30"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert [item["meter_id"] for item in payload["items"]] == ["M000001"]
    assert payload["items"][0]["scored_at"] == "2024-08-31T19:00:00Z"


def test_default_app_loads_csv_once_at_startup(tmp_path):
    scores_path, meters_path, flags_path = write_inputs(tmp_path)
    settings = Settings.from_env(
        {
            "ANOMALY_SCORE_CSV": str(scores_path),
            "ANOMALY_METER_METADATA_CSV": str(meters_path),
            "ANOMALY_FLAGS_CSV": str(flags_path),
            "ANOMALY_FEEDBACK_DB": str(tmp_path / "feedback.sqlite3"),
        }
    )
    app = create_app(settings=settings)
    app.dependency_overrides[current_user] = lambda: User(
        username="startup-test-operator", role="operator"
    )
    report = scores_path.with_name("report.json")
    report.write_text(json.dumps({"run_id": "run-1", "scoring_as_of": "2024-09-30"}), encoding="utf-8")

    with TestClient(app) as client:
        assert client.get("/ready").json() == {"status": "ready"}
        info = client.get("/model-info")
        assert info.status_code == 200
        assert info.json()["model_version"] == "0.1.0"
        assert info.json()["stub"] is False
        first_repository = app.state.score_repository
        before = client.get("/api/v1/anomalies?top_k=1")
        scores_path.write_text("invalid after startup", encoding="utf-8")
        report.write_text(json.dumps({"run_id": "run-2", "scoring_as_of": "2024-12-31"}), encoding="utf-8")
        after = client.get("/api/v1/anomalies?top_k=1")
        assert app.state.score_repository is first_repository
        assert before.json()["items"][0]["score"] == after.json()["items"][0]["score"]
        assert before.json()["readings_through"] == after.json()["readings_through"] == "2024-09-30"


def test_csv_does_not_use_cutoff_from_another_run(tmp_path):
    scores_path, meters_path, flags_path = write_inputs(tmp_path)
    scores_path.with_name("report.json").write_text(
        json.dumps({"run_id": "run-2", "scoring_as_of": "2024-12-31"}),
        encoding="utf-8",
    )
    repository = CsvScoreRepository(scores_path, meters_path, flags_path)
    assert repository.readings_through is None
    assert len(repository.list_scores(None, 2, None)) == 2


def test_startup_data_error_uses_shared_error_envelope(tmp_path):
    _, meters_path, flags_path = write_inputs(tmp_path)
    settings = Settings.from_env(
        {
            "ANOMALY_SCORE_CSV": str(tmp_path / "missing-scores.csv"),
            "ANOMALY_METER_METADATA_CSV": str(meters_path),
            "ANOMALY_FLAGS_CSV": str(flags_path),
            "ANOMALY_FEEDBACK_DB": str(tmp_path / "feedback.sqlite3"),
        }
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/ready")
        unauthenticated = client.get("/api/v1/anomalies")

    assert response.status_code == 503
    assert set(response.json()) == {"code", "message", "request_id"}
    assert "missing-scores.csv" in response.json()["message"]
    assert response.headers["X-Request-ID"] == response.json()["request_id"]
    assert unauthenticated.status_code == 401
