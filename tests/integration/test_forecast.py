"""Forecast scenario (owner: Diya).

Brief 9.1: "a data load that surfaces in the forecast panel". The forecast service reads the
loaded data and returns what the Forecast Explorer panel draws: 24 hourly points for a feeder,
with the model version (contracts/api/forecast.yaml). Over HTTP only, against the running system.
"""

import math
from datetime import datetime, timedelta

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
