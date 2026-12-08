"""Forecast scenario (owner: Diya).

Brief 9.1: "a data load that surfaces in the forecast panel". The forecast service reads the
loaded data and returns what the Forecast Explorer panel draws: 24 hourly points for a feeder,
with the model version (contracts/api/forecast.yaml). Over HTTP only, against the running system.
"""

import math
from datetime import datetime, timedelta

import httpx

from conftest import URLS

FEEDER = "F06"
FORECAST = f"{URLS['forecast']}/api/v1/forecast"


def utc(text: str) -> datetime:
    assert text.endswith("Z"), f"not UTC: {text}"
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def test_data_load_surfaces_in_forecast(operator):
    response = operator.get(f"{FORECAST}/{FEEDER}", params={"horizon": 24})
    assert response.status_code == 200, response.text
    body = response.json()

    # The fields the panel reads, named as in the contract example.
    assert {"feeder_id", "model_version", "points"} <= body.keys()
    assert body["feeder_id"] == FEEDER
    assert isinstance(body["model_version"], str) and body["model_version"]

    points = body["points"]
    assert len(points) == 24
    hours = [utc(p["target_ts"]) for p in points]
    assert all(b - a == timedelta(hours=1) for a, b in zip(hours, hours[1:]))  # in order, one hour apart
    for p in points:
        assert set(p) == {"target_ts", "predicted_kw"}
        kw = p["predicted_kw"]
        assert isinstance(kw, (int, float)) and math.isfinite(kw) and kw >= 0


def test_forecast_without_a_token_is_refused():
    response = httpx.get(f"{FORECAST}/{FEEDER}", timeout=10)
    assert response.status_code == 401
    assert {"code", "message", "request_id"} <= response.json().keys()  # the error envelope


def test_summary_agrees_with_the_panel(operator):
    points = operator.get(f"{FORECAST}/{FEEDER}", params={"horizon": 24}).json()["points"]
    summary = operator.get(f"{FORECAST}/summary")
    assert summary.status_code == 200, summary.text
    items = {item["feeder_id"]: item for item in summary.json()["items"]}
    assert sorted(items) == [f"F{i:02d}" for i in range(1, 13)]
    assert abs(items[FEEDER]["peak_kw"] - max(p["predicted_kw"] for p in points)) <= 0.01
