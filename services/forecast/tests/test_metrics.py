"""/metrics tests. Run from services/forecast:  pytest tests/test_metrics.py

Needs the saved models (not in git): python src/package_models.py --v1 --full
"""
import re

import pytest
from fastapi.testclient import TestClient

from app.core.auth import create_token
from app.core.settings import Settings
from app.main import create_app

SECRET = "pytest-only-secret-0123456789"
FEEDERS = [f"F{i:02d}" for i in range(1, 13)]
FORECAST_ROUTE = "/api/v1/forecast/{feeder_id}"


@pytest.fixture
def client():
    """A fresh app per test, so every count starts at zero."""
    s = Settings.from_env({"FORECAST_JWT_SECRET": SECRET, "FORECAST_ENV": "test"})
    if not (s.model_dir / s.model_version / "model.pt").exists():
        pytest.skip("saved models missing: run python src/package_models.py --v1 --full")
    with TestClient(create_app(s)) as c:
        yield c


def token(role="operator"):
    return create_token("metrics-tester", role, SECRET, 5)


def value(text: str, name: str, **labels) -> float:
    """The value of one metric line (0 when the line is not there yet)."""
    want = ",".join(f'{k}="{v}"' for k, v in labels.items())
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        key, _, number = line.rpartition(" ")
        if key == (f"{name}{{{want}}}" if want else name):
            return float(number)
    return 0.0


def requests_count(text, route, status, method="GET"):
    return value(text, "forecast_http_requests_total", method=method, route=route, status=status)


def test_metrics_needs_no_token_and_is_plain_text(client):
    r = client.get("/metrics")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert "# TYPE forecast_http_requests_total counter" in r.text
    assert value(r.text, "forecast_model_loaded", model_version="lstm-v1-full") == 1


def test_counts_go_up_after_requests(client):
    before = client.get("/metrics").text
    auth = {"Authorization": f"Bearer {token()}"}
    assert client.get("/api/v1/forecast/F06", headers=auth).status_code == 200
    assert client.get("/api/v1/forecast/F01", headers=auth).status_code == 200
    assert client.get("/api/v1/forecast/F06").status_code == 401                     # an error is counted too
    after = client.get("/metrics").text

    assert requests_count(after, FORECAST_ROUTE, 200) == requests_count(before, FORECAST_ROUTE, 200) + 2
    assert requests_count(after, FORECAST_ROUTE, 401) == requests_count(before, FORECAST_ROUTE, 401) + 1
    assert requests_count(after, "/metrics", 200) == requests_count(before, "/metrics", 200) + 1
    assert value(after, "forecast_http_request_duration_seconds_count", route=FORECAST_ROUTE) == 3
    assert value(after, "forecast_compute_seconds_count") == value(before, "forecast_compute_seconds_count") + 2
    assert value(after, "forecast_compute_seconds_sum") > 0


def test_summary_counts_one_forecast_per_feeder(client):
    r = client.get("/api/v1/forecast/summary", headers={"Authorization": f"Bearer {token()}"})
    assert r.status_code == 200
    text = client.get("/metrics").text
    assert value(text, "forecast_compute_seconds_count") == 12
    assert value(text, "forecast_compute_seconds_bucket", le="+Inf") == 12


def test_nothing_sensitive_is_shown(client):
    jwt = token()
    client.get("/api/v1/forecast/F03?horizon=6", headers={"Authorization": f"Bearer {jwt}",
                                                           "X-Request-ID": "trace-id-should-not-appear"})
    client.get("/api/v1/forecast/F04/actuals", headers={"Authorization": "Bearer not-a-real-token"})
    client.get("/private-path-should-not-appear/F05?api_key=abc123")                  # unknown path: 404
    text = client.get("/metrics").text

    for secret in [jwt, "not-a-real-token", SECRET, "Bearer", "trace-id-should-not-appear",
                   "private-path-should-not-appear", "api_key", "abc123", "horizon", "metrics-tester"]:
        assert secret not in text, secret
    assert not re.search(r"\bF(0[1-9]|1[0-2])\b", text), "a feeder ID appears in /metrics"
    assert requests_count(text, "unmatched", 404) == 1                                 # counted, path not shown
    labels = set(re.findall(r'route="([^"]*)"', text))
    assert labels <= {FORECAST_ROUTE, "/api/v1/forecast/{feeder_id}/actuals", "/metrics", "unmatched"}, labels


def test_a_new_app_starts_at_zero_and_shows_when_no_model_is_loaded():
    s = Settings.from_env({"FORECAST_JWT_SECRET": SECRET, "FORECAST_ENV": "test",
                           "FORECAST_MODEL_DIR": "no-models-here"})
    with TestClient(create_app(s)) as c:                                               # model fails to load
        text = c.get("/metrics").text
    assert "forecast_model_loaded 0" in text
    assert value(text, "forecast_http_requests_total", method="GET", route="/metrics", status="200") == 0
