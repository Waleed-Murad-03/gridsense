import gzip

import pytest
from fastapi.testclient import TestClient

from app.core.auth import User, current_user
from app.core.settings import Settings
from app.main import create_app
from app.repositories.feedback_repository import SQLiteFeedbackRepository
from app.repositories.score_repository import StubScoreRepository

HISTORY_URL = "/api/v1/anomalies/M000346/history"
HEADER = "meter_id,day,consumption_kwh,valid_hours,peer_lower_kwh,peer_upper_kwh,peer_count\n"
HISTORY_CSV = HEADER + (
    "M000346,2024-01-03,18.25,24,4,13,5\n"
    "M000346,2024-01-01,0,24,3,15,6\n"
    "M000346,2024-01-02,,23,,,4\n"
)


def history_app(tmp_path, content):
    path = tmp_path / "history.csv.gz"
    if content is not None:
        with gzip.open(path, "wt", encoding="utf-8") as output:
            output.write(content)
    app = create_app(
        settings=Settings.from_env({"ANOMALY_HISTORY_CSV": str(path)}),
        score_repository=StubScoreRepository(),
        feedback_repository=SQLiteFeedbackRepository(tmp_path / "feedback.sqlite3"),
    )
    app.dependency_overrides[current_user] = lambda: User(
        username="test-operator", role="operator"
    )
    return app


def test_history_returns_sorted_daily_totals_gaps_and_peer_counts(tmp_path):
    with TestClient(history_app(tmp_path, HISTORY_CSV)) as client:
        response = client.get(HISTORY_URL)

    assert response.status_code == 200
    assert response.json() == {
        "meter_id": "M000346",
        "days": [
            {"day": "2024-01-01", "consumption_kwh": 0, "peer_lower_kwh": 3,
             "peer_upper_kwh": 15, "peer_count": 6},
            {"day": "2024-01-02", "consumption_kwh": None, "peer_lower_kwh": None,
             "peer_upper_kwh": None, "peer_count": 4},
            {"day": "2024-01-03", "consumption_kwh": 18.25, "peer_lower_kwh": 4,
             "peer_upper_kwh": 13, "peer_count": 5},
        ],
    }


@pytest.mark.parametrize(("query", "dates"), [
    ("start_date=2024-01-02", ["2024-01-02", "2024-01-03"]),
    ("end_date=2024-01-01", ["2024-01-01"]),
    ("start_date=2024-01-02&end_date=2024-01-02", ["2024-01-02"]),
    ("start_date=2024-10-01", []),
])
def test_history_date_ranges_are_inclusive(tmp_path, query, dates):
    with TestClient(history_app(tmp_path, HISTORY_CSV)) as client:
        response = client.get(f"{HISTORY_URL}?{query}")
    assert response.status_code == 200
    assert [day["day"] for day in response.json()["days"]] == dates


def test_history_rejects_invalid_dates_and_unknown_meters(tmp_path):
    with TestClient(history_app(tmp_path, HISTORY_CSV)) as client:
        assert client.get(HISTORY_URL + "?end_date=2024-02-30").status_code == 422
        response = client.get(HISTORY_URL + "?start_date=2024-01-03&end_date=2024-01-01")
        assert response.status_code == 422
        assert response.json()["code"] == "validation_error"
        response = client.get(HISTORY_URL.replace("M000346", "M999999"))
        assert response.status_code == 404


def test_history_requires_operator(tmp_path):
    app = history_app(tmp_path, HISTORY_CSV)
    app.dependency_overrides.clear()
    with TestClient(app) as client:
        assert client.get(HISTORY_URL).status_code == 401
        app.dependency_overrides[current_user] = lambda: User(username="planner", role="planner")
        assert client.get(HISTORY_URL).status_code == 403


@pytest.mark.parametrize("content", [
    None,
    "meter_id,day\nM000346,2024-01-01\n",
    HISTORY_CSV + "M000346,2024-01-01,0,24,3,15,6\n",
])
def test_unavailable_history_does_not_change_meter_detail(tmp_path, content):
    with TestClient(history_app(tmp_path, content)) as client:
        response = client.get(HISTORY_URL)
        assert response.status_code == 503
        assert response.json()["code"] == "history_data_unavailable"
        detail = client.get(HISTORY_URL.removesuffix("/history"))
        assert detail.status_code == 200
        assert detail.json()["history_daily"]
