import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.auth import create_token
from app.core.settings import Settings
from app.main import create_app
from app.repositories.feedback_repository import (
    FeedbackRepositoryError,
    SQLiteFeedbackRepository,
    feedback_repository_for,
    training_record,
)
from app.repositories.score_repository import StubScoreRepository
from app.services.training_dataset_service import TrainingDatasetService

ROOT = Path(__file__).resolve().parents[4]


def test_feedback_fallback_and_no_silent_postgres_fallback(tmp_path):
    path = tmp_path / "fallback.sqlite3"
    settings = Settings.from_env({"ANOMALY_FEEDBACK_DB": str(path)})
    assert isinstance(feedback_repository_for(settings), SQLiteFeedbackRepository)
    failed_path = tmp_path / "must-not-be-created.sqlite3"
    settings = Settings.from_env({
        "DATABASE_URL": "postgresql://localhost:1/gridsense",
        "ANOMALY_FEEDBACK_DB": str(failed_path),
        "ANOMALY_HISTORY_CSV": str(tmp_path / "missing-history.gz"),
    })
    with TestClient(create_app(settings=settings, score_repository=StubScoreRepository())) as client:
        assert client.get("/ready").status_code == 503
        token = create_token("operator1", "operator", settings.jwt_secret)
        status = client.get(
            "/api/v1/anomalies/feedback-status?meter_ids=M000346",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert status.status_code == 503
        assert status.json()["code"] == "feedback_storage_unavailable"
        response = client.post(
            "/api/v1/anomalies/M000346/feedback",
            headers={"Authorization": f"Bearer {token}"},
            json={"inspected_on": "2024-09-28", "outcome": "confirmed", "inspector": "field-team"},
        )
        assert response.status_code == 503
        assert response.json()["code"] == "feedback_storage_unavailable"
    assert not failed_path.exists()


def test_postgres_values_normalize_without_inventing_old_metadata():
    row = dict(
        inspection_id="legacy", meter_id="M000346", outcome="confirmed", inspector="team",
        inspected_on=date(2024, 9, 28), notes=None, submitted_by=None, model_version=None,
        created_at=None, updated_at=datetime(2024, 9, 28, 12, tzinfo=timezone(timedelta(hours=5, minutes=30))),
    )
    record = training_record(row)
    assert record["inspected_on"] == "2024-09-28"
    assert record["created_at"] is None
    assert record["updated_at"] == "2024-09-28T06:30:00.000000Z"


@pytest.fixture
def isolated_postgres():
    url = os.environ.get("ANOMALY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("ANOMALY_TEST_DATABASE_URL is required for the isolated PostgreSQL test")
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    schema = f"anomaly_feedback_test_{uuid4().hex}"
    with psycopg.connect(url, autocommit=True) as setup:
        setup.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            isolated = make_conninfo(url, options=f"-c search_path={schema}")
            contract = (ROOT / "contracts/tables.sql").read_text(encoding="utf-8")
            feedback_table = "CREATE TABLE inspection_labels" + contract.split("CREATE TABLE inspection_labels", 1)[1].split(";", 1)[0]
            with psycopg.connect(isolated, autocommit=True) as bootstrap:
                bootstrap.execute(feedback_table)
                bootstrap.execute(
                    "INSERT INTO inspection_labels (inspection_id, meter_id, inspected_on, outcome, inspector)"
                    " VALUES ('legacy', 'M000346', DATE '2024-09-01', 'no_issue', 'team')"
                )
                settings = Settings.from_env({"DATABASE_URL": isolated})
                with pytest.raises(FeedbackRepositoryError, match="migration is missing"):
                    feedback_repository_for(settings)
                migration = ROOT / "services/anomaly/migrations/001_inspection_feedback.sql"
                bootstrap.execute(migration.read_text(encoding="utf-8"))
                bootstrap.execute(migration.read_text(encoding="utf-8"))
            yield isolated
        finally:
            setup.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_postgres_feedback_persists_across_startups_and_is_exported(isolated_postgres, tmp_path):
    settings = Settings.from_env({
        "DATABASE_URL": isolated_postgres,
        "ANOMALY_FEEDBACK_DB": str(tmp_path / "unused.sqlite3"),
        "ANOMALY_HISTORY_CSV": str(tmp_path / "missing-history.gz"),
    })
    auth = {"Authorization": f"Bearer {create_token('operator1', 'operator', settings.jwt_secret)}"}
    path = "/api/v1/anomalies/M000346/feedback"
    payload = {"inspected_on": "2024-09-28", "outcome": "confirmed", "inspector": "field-team", "notes": "Seal checked"}

    with TestClient(create_app(settings=settings, score_repository=StubScoreRepository())) as client:
        assert client.get("/ready").status_code == 200
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = tuple(pool.map(lambda _: client.post(path, headers=auth, json=payload), range(2)))
        assert sorted(response.status_code for response in results) == [200, 201]
        inspection_id = results[0].json()["inspection_id"]
        assert results[1].json()["inspection_id"] == inspection_id

    with TestClient(create_app(settings=settings, score_repository=StubScoreRepository())) as restarted:
        status = restarted.get(
            "/api/v1/anomalies/feedback-status",
            params=[("meter_ids", "M000346"), ("meter_ids", "M000359")],
            headers=auth,
        )
        assert status.status_code == 200
        assert status.json() == {"items": [{
            "meter_id": "M000346", "outcome": "confirmed", "inspected_on": "2024-09-28",
        }]}
        assert restarted.post(path, headers=auth, json=payload).json()["inspection_id"] == inspection_id
        changed = restarted.post(path, headers=auth, json={**payload, "notes": "Changed"})
        assert changed.status_code == 409

    stored = feedback_repository_for(settings)
    legacy, live = stored.list_feedback()
    assert legacy["created_at"] is None
    assert live["inspection_id"] == inspection_id
    assert live["created_at"].endswith("Z") and live["submitted_by"] == "operator1"
    assert live["model_version"] == StubScoreRepository().model_version
    exported = TrainingDatasetService(stored).generate(recorded_before=datetime.now(timezone.utc))
    assert [row["inspection_id"] for row in exported.records] == [inspection_id]
    assert not settings.feedback_db_path.exists()
