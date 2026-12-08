from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.core.auth import User, current_user
from app.main import create_app
from app.repositories.feedback_repository import SQLiteFeedbackRepository
from app.repositories.score_repository import StubScoreRepository

BASE = "/api/v1/anomalies/M000346/feedback"
STATUS = "/api/v1/anomalies/feedback-status"


def build_app(db_path):
    app = create_app(
        score_repository=StubScoreRepository(),
        feedback_repository=SQLiteFeedbackRepository(db_path),
    )
    app.dependency_overrides[current_user] = lambda: User(
        username="authenticated-inspector", role="operator"
    )
    return app


def payload(outcome="confirmed", notes="inspection note"):
    return {
        "outcome": outcome,
        "inspector": "inspector-17",
        "inspected_on": "2024-09-28",
        "notes": notes,
    }


@pytest.mark.parametrize(
    ("outcome", "used_for_training"),
    [
        ("confirmed", True),
        ("false_positive", True),
        ("no_issue", True),
        ("access_denied", False),
    ],
)
def test_feedback_persists_all_statuses_and_submitter(
    tmp_path, outcome, used_for_training
):
    database = tmp_path / "feedback.sqlite3"
    with TestClient(build_app(database)) as client:
        response = client.post(BASE, json=payload(outcome))

    assert response.status_code == 201
    body = response.json()
    assert body["created"] is True
    assert body["used_for_training"] is used_for_training

    records = SQLiteFeedbackRepository(database).list_feedback()
    assert len(records) == 1
    assert records[0]["outcome"] == outcome
    assert records[0]["inspected_on"] == "2024-09-28"
    assert records[0]["submitted_by"] == "authenticated-inspector"
    assert records[0]["created_at"]
    assert records[0]["updated_at"] == records[0]["created_at"]


def test_feedback_is_idempotent_across_repository_restart(tmp_path):
    database = tmp_path / "feedback.sqlite3"
    with TestClient(build_app(database)) as first_client:
        first = first_client.post(BASE, json=payload())
    with TestClient(build_app(database)) as restarted_client:
        retry = restarted_client.post(BASE, json=payload())

    assert first.status_code == 201
    assert retry.status_code == 200
    assert retry.json()["created"] is False
    assert retry.json()["label_id"] == first.json()["label_id"]
    assert len(SQLiteFeedbackRepository(database).list_feedback()) == 1


def test_bulk_status_reads_saved_outcomes_after_restart(tmp_path):
    database = tmp_path / "feedback.sqlite3"
    meters = [("meter_ids", meter_id) for meter_id in ("M000346", "M000359", "M000346")]
    with TestClient(build_app(database)) as client:
        assert client.get(STATUS, params=meters).json() == {"items": []}
        for entry in (
            payload("confirmed"),
            {**payload("false_positive"), "inspector": "second-inspector"},
            {**payload("access_denied"), "inspected_on": "2024-09-27"},
        ):
            assert client.post(BASE, json=entry).status_code == 201
        assert client.post(BASE.replace("M000346", "M000409"), json=payload()).status_code == 201

    with TestClient(build_app(database)) as client:
        response = client.get(STATUS, params=meters)
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        assert response.json() == {"items": [{
            "meter_id": "M000346", "outcome": "false_positive", "inspected_on": "2024-09-28",
        }]}
        assert client.get(STATUS).status_code == 422
        assert client.get(STATUS, params={"meter_ids": "meter"}).status_code == 422
        assert client.get(STATUS, params=[meters[0]] * 201).status_code == 422


@pytest.mark.parametrize(
    "changed",
    [
        {"outcome": "no_issue"},
        {"notes": "different inspection details"},
    ],
)
def test_same_idempotency_key_with_different_data_conflicts(
    tmp_path, changed
):
    database = tmp_path / "feedback.sqlite3"
    with TestClient(build_app(database)) as client:
        assert client.post(BASE, json=payload()).status_code == 201
        conflict = client.post(BASE, json=payload(**changed))

    assert conflict.status_code == 409
    assert conflict.json()["code"] == "feedback_conflict"
    assert conflict.headers["X-Request-ID"] == conflict.json()["request_id"]


def test_feedback_rejects_missing_or_invalid_inspected_date(tmp_path):
    with TestClient(build_app(tmp_path / "feedback.sqlite3")) as client:
        missing = client.post(
            BASE,
            json={"outcome": "confirmed", "inspector": "inspector-17"},
        )
        invalid = client.post(
            BASE,
            json={**payload(), "inspected_on": "not-a-date"},
        )

    assert missing.status_code == 422
    assert invalid.status_code == 422


def test_persistent_store_rejects_unknown_outcome_and_keeps_denied_record(
    tmp_path,
):
    repository = SQLiteFeedbackRepository(tmp_path / "feedback.sqlite3")
    with pytest.raises(ValueError, match="outcome must be one of"):
        repository.record_feedback(
            "M000346",
            date(2024, 9, 28),
            "inspector-17",
            "unknown",
            None,
            "authenticated-inspector",
            "0.1.0",
        )

    repository.record_feedback(
        "M000346",
        date(2024, 9, 28),
        "inspector-17",
        "access_denied",
        None,
        "authenticated-inspector",
        "0.1.0",
    )
    records = repository.list_feedback()
    assert len(records) == 1
    assert records[0]["outcome"] == "access_denied"
