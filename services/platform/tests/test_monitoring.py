import csv
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.drift import forecast_drift, psi, status_for
from app.services.models import list_models

SECRET = "test-secret-that-is-at-least-32-characters-long"


@pytest.fixture
def admin(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.setenv("DEMO_PASSWORD", "pw")
    with TestClient(create_app()) as client:
        body = {"username": "admin1", "password": "pw"}
        token = client.post("/api/v1/auth/login", json=body).json()["access_token"]
        client.headers["Authorization"] = f"Bearer {token}"
        yield client


def test_psi_is_zero_for_the_same_data():
    values = [float(v) for v in range(100)]
    assert psi(values, values) == 0


def test_psi_is_large_when_data_moves():
    reference = [float(v) for v in range(100)]
    shifted = [v + 80 for v in reference]
    assert status_for(psi(reference, shifted)) == "drift"


def test_status_bands():
    assert status_for(0.05) == "stable"
    assert status_for(0.2) == "watch"
    assert status_for(0.3) == "drift"


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def test_forecast_drift_compares_with_a_year_before(tmp_path):
    end = datetime(2024, 9, 30, tzinfo=timezone.utc)
    load, weather = [], []
    for hours in range(0, 24 * 400, 6):
        ts = end - timedelta(hours=hours)
        load.append(["F01", ts.isoformat(), 10 + hours % 50, False, False, False])
        weather.append(["Z1", ts.isoformat(), 25 + hours % 7, 60 + hours % 11, False])
    # One outage hour with a crazy value: must be ignored.
    load.append(["F01", end.isoformat(), 99999, False, True, False])
    write_csv(
        tmp_path / "forecast" / "clean_load.csv",
        [
            "feeder_id",
            "ts_start",
            "load_kw",
            "is_estimated",
            "is_outage",
            "is_planned_outage",
        ],
        load,
    )
    write_csv(
        tmp_path / "forecast" / "clean_weather.csv",
        ["zone", "ts_start", "temp_c", "humidity_pct", "is_estimated"],
        weather,
    )
    items = forecast_drift(tmp_path)
    assert [item.feature for item in items] == ["load_kw", "temp_c", "humidity_pct"]
    assert all(item.status == "stable" for item in items)


def test_drift_without_data_is_503(admin, monkeypatch, tmp_path):
    monkeypatch.setenv("PROCESSED_DIR", str(tmp_path))
    response = admin.get("/api/v1/platform/drift")
    assert response.status_code == 503
    assert response.json()["code"] == "http_503"


def test_models_lists_each_service_and_marks_unreachable_ones():
    def fake_fetch(url, headers):
        assert headers["Authorization"] == "Bearer tok"
        if "anomaly" in url:
            raise ConnectionError("down")
        return {"model_version": "v1"}

    entries = {entry.name: entry for entry in list_models("tok", fetch=fake_fetch)}
    assert entries["forecast"].champion == "v1"
    assert entries["anomaly"].status == "unreachable"
    assert entries["anomaly"].champion is None


def test_models_route_works_when_every_service_is_down(admin):
    # In tests no other service runs: the page still answers (degraded).
    response = admin.get("/api/v1/platform/models")
    assert response.status_code == 200
    assert {m["status"] for m in response.json()["models"]} == {"unreachable"}


def test_login_reports_expires_in(admin):
    body = {"username": "operator1", "password": "pw"}
    response = admin.post("/api/v1/auth/login", json=body)
    assert response.json()["expires_in"] == 3600
