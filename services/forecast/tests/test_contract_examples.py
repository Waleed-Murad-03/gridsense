"""The examples in contracts/api/forecast.yaml must match what the service returns.

For each forecast route: build the request from the parameter examples, call the service and
check the response has the same fields, with the same types, as the response example.
(Values are not compared exactly, so a retrained model does not break this test.)

Run from services/forecast:  pytest tests/test_contract_examples.py
Needs the saved models (not in git): python src/package_models.py --v1 --full
"""
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from app.core.auth import create_token
from app.core.settings import Settings
from app.main import create_app

SECRET = "pytest-only-secret-0123456789"
CONTRACT = Path(__file__).resolve().parents[3] / "contracts" / "api" / "forecast.yaml"
ROUTES = [p for p in yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))["paths"] if p.startswith("/api/v1/forecast")]


@pytest.fixture(scope="module")
def client():
    s = Settings.from_env({"FORECAST_JWT_SECRET": SECRET, "FORECAST_ENV": "test"})
    if not (s.model_dir / s.model_version / "model.pt").exists():
        pytest.skip("saved models missing: run python src/package_models.py --v1 --full")
    with TestClient(create_app(s)) as c:
        yield c


def shape(value):
    """Field names and value types, all the way down (lists: the shape of their first item)."""
    if isinstance(value, dict):
        return {k: shape(v) for k, v in value.items()}
    if isinstance(value, list):
        return [shape(value[0])] if value else []
    if isinstance(value, bool) or value is None:
        return type(value).__name__
    return "number" if isinstance(value, (int, float)) else type(value).__name__


def test_every_forecast_route_has_examples():
    assert set(ROUTES) == {"/api/v1/forecast/{feeder_id}", "/api/v1/forecast/summary",
                           "/api/v1/forecast/{feeder_id}/accuracy", "/api/v1/forecast/{feeder_id}/actuals"}
    doc = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    for route in ROUTES:
        get = doc["paths"][route]["get"]
        assert "example" in get["responses"]["200"]["content"]["application/json"], route
        assert all("example" in p for p in get.get("parameters", [])), route
        assert "Example request: GET /api/v1/forecast/" in get["description"], route


@pytest.mark.parametrize("route", ROUTES)
def test_example_matches_a_real_response(client, route):
    get = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))["paths"][route]["get"]
    params = get.get("parameters", [])
    url = route
    for p in params:
        if p["in"] == "path":
            url = url.replace("{%s}" % p["name"], str(p["example"]))
    query = {p["name"]: p["example"] for p in params if p["in"] == "query"}
    token = create_token("contract-tester", "operator", SECRET, 5)

    r = client.get(url, params=query, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200, r.text
    example = get["responses"]["200"]["content"]["application/json"]["example"]
    assert shape(r.json()) == shape(example)
    if "points" in example:
        assert len(r.json()["points"]) == len(example["points"]) == query["horizon"]
    if "feeder_id" in example:
        assert r.json()["feeder_id"] == example["feeder_id"]
