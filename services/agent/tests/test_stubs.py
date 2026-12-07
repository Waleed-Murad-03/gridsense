import pytest
from fastapi.testclient import TestClient

from stubs.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_forecast_has_24_points_by_default(client):
    response = client.get("/api/v1/forecast/F03")
    assert response.status_code == 200
    body = response.json()
    assert body["feeder_id"] == "F03"
    assert body["model_version"]
    assert len(body["points"]) == 24


def test_forecast_unknown_feeder_uses_error_envelope(client):
    response = client.get("/api/v1/forecast/F99")
    assert response.status_code == 404
    assert set(response.json()) == {"code", "message", "request_id"}


def test_forecast_horizon_is_validated(client):
    response = client.get("/api/v1/forecast/F03?horizon=0")
    assert response.status_code == 422


def test_anomalies_have_contract_fields(client):
    response = client.get("/api/v1/anomalies?feeder_id=F03&top_k=1")
    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) == 1
    assert {"meter_id", "score", "rank", "reasons", "model_version"} <= set(items[0])


def test_ask_returns_a_cited_answer(client):
    response = client.post("/api/v1/ask", json={"question": "What does SOP-01 say?"})
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["citations"][0]["document"].startswith("SOP-01")
