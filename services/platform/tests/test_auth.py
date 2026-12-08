from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient

from app.main import create_app

SECRET = "test-secret-that-is-at-least-32-characters-long"
PASSWORD = "test-password"


@pytest.fixture
def client(monkeypatch):
    # Fake settings for tests only. Real values live in .env.
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.setenv("DEMO_PASSWORD", PASSWORD)
    with TestClient(create_app()) as test_client:
        yield test_client


def login(client, username="operator1", password=PASSWORD):
    return client.post(
        "/api/v1/auth/login", json={"username": username, "password": password}
    )


def test_login_gives_a_token_with_the_right_role(client):
    response = login(client)
    assert response.status_code == 200
    body = response.json()
    claims = jwt.decode(body["access_token"], SECRET, algorithms=["HS256"])
    assert claims["sub"] == "operator1"
    assert claims["role"] == "operator"
    assert body["role"] == "operator"


def test_wrong_password_is_401(client):
    response = login(client, password="wrong")
    assert response.status_code == 401
    assert response.json()["code"] == "http_401"


def test_unknown_user_is_401(client):
    assert login(client, username="nobody").status_code == 401


def test_empty_username_is_422(client):
    assert login(client, username="").status_code == 422


def test_me_returns_the_logged_in_user(client):
    token = login(client, username="admin1").json()["access_token"]
    response = client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200
    assert response.json() == {"username": "admin1", "role": "admin"}


def test_me_without_token_is_401(client):
    assert client.get("/api/v1/auth/me").status_code == 401


def test_me_with_garbage_token_is_401(client):
    response = client.get(
        "/api/v1/auth/me", headers={"Authorization": "Bearer not-a-token"}
    )
    assert response.status_code == 401


def test_expired_token_is_401(client):
    old = datetime.now(timezone.utc) - timedelta(minutes=1)
    token = jwt.encode(
        {"sub": "operator1", "role": "operator", "exp": old}, SECRET, algorithm="HS256"
    )
    response = client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 401


def test_no_demo_password_means_nobody_can_log_in(client, monkeypatch):
    monkeypatch.setenv("DEMO_PASSWORD", "")
    assert login(client, password="").status_code == 422
    assert login(client, password="anything").status_code == 401


def test_short_secret_is_503(client, monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "too-short")
    assert login(client).status_code == 503


def auth(client, username):
    token = login(client, username=username).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_pipeline_status_admin_sees_contract_shape(client):
    response = client.get(
        "/api/v1/platform/pipeline-status", headers=auth(client, "admin1")
    )
    assert response.status_code == 200
    run = response.json()["runs"][0]
    assert {"run_id", "status", "started", "rows_in", "rows_quarantined"} <= set(run)


def test_pipeline_status_operator_is_403(client):
    response = client.get(
        "/api/v1/platform/pipeline-status", headers=auth(client, "operator1")
    )
    assert response.status_code == 403


def test_pipeline_status_without_token_is_401(client):
    assert client.get("/api/v1/platform/pipeline-status").status_code == 401
