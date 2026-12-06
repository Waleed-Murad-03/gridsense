import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client():
    with TestClient(create_app()) as test_client:
        yield test_client


def test_health_is_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_info_comes_from_lifespan(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "platform"
    assert body["model_version"] is None


def test_request_id_is_generated(client):
    response = client.get("/health")
    assert response.headers["X-Request-ID"]


def test_request_id_is_echoed(client):
    response = client.get("/health", headers={"X-Request-ID": "test-123"})
    assert response.headers["X-Request-ID"] == "test-123"


def test_unknown_route_uses_error_envelope(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404
    body = response.json()
    assert set(body) == {"code", "message", "request_id"}
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_pipeline_status_has_contract_shape(client):
    response = client.get("/api/v1/platform/pipeline-status")
    assert response.status_code == 200
    run = response.json()["runs"][0]
    assert {"run_id", "status", "started", "rows_in", "rows_quarantined"} <= set(run)
