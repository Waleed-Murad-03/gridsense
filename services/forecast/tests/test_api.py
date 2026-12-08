"""API tests (FastAPI TestClient). Run from services/forecast:  pytest tests/test_api.py

Needs the saved models (not in git): python src/package_models.py --v1 --full, and the
rolling-origin predictions in models/rolling/ (python src/rolling_origin.py ...).
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.auth import create_token
from app.core.settings import Settings, SettingsError
from app.main import create_app
from predict import predict_next_24h

SECRET = "pytest-only-secret-0123456789"
FEEDERS = [f"F{i:02d}" for i in range(1, 13)]
FORECAST = "/api/v1/forecast/F06"


def _settings(**extra):
    return Settings.from_env({"JWT_SECRET": SECRET, "FORECAST_ENV": "test", **extra})


@pytest.fixture(scope="module")
def client():
    s = _settings()
    if not (s.model_dir / s.model_version / "model.pt").exists():
        pytest.skip("saved models missing: run python src/package_models.py --v1 --full")
    with TestClient(create_app(s)) as c:
        yield c


def auth(role="operator", secret=SECRET, minutes=5):
    return {"Authorization": f"Bearer {create_token('tester', role, secret, minutes)}"}


def assert_error(r, status, code):
    assert r.status_code == status, r.text
    body = r.json()
    assert set(body) >= {"code", "message", "request_id"} and body["code"] == code, body
    assert r.headers["X-Request-ID"] == body["request_id"]


# ---------- authentication and roles ----------

def test_health_needs_no_token(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_missing_token_is_refused(client):
    for path in [FORECAST, "/api/v1/forecast/summary", f"{FORECAST}/accuracy", "/ready", "/model-info"]:
        r = client.get(path)
        assert_error(r, 401, "missing_token")
        assert r.headers["WWW-Authenticate"] == "Bearer"


def test_invalid_tokens_are_refused(client):
    good = create_token("tester", "operator", SECRET)
    h, p, s = good.split(".")
    tampered = create_token("tester", "admin", SECRET).split(".")[1]
    for token, code in [(create_token("tester", "operator", "another-secret-0123456789"), "invalid_token"),
                        (create_token("tester", "operator", SECRET, minutes=-1), "token_expired"),
                        (f"{h}.{tampered}.{s}", "invalid_token"),
                        ("not-a-token", "invalid_token")]:
        assert_error(client.get(FORECAST, headers={"Authorization": f"Bearer {token}"}), 401, code)


def test_valid_token_works(client):
    assert client.get(FORECAST, headers=auth("operator")).status_code == 200


def test_roles_follow_the_contract(client):
    assert_error(client.get(FORECAST, headers=auth("planner")), 403, "forbidden")
    assert_error(client.get("/api/v1/forecast/summary", headers=auth("admin")), 403, "forbidden")
    assert_error(client.get(f"{FORECAST}/accuracy", headers=auth("engineer")), 403, "forbidden")
    for role in ["operator", "planner"]:
        assert client.get(f"{FORECAST}/accuracy", headers=auth(role)).status_code == 200


# ---------- validation ----------

def test_bad_horizon_is_refused(client):
    for h in [0, 25, -3, "abc"]:
        assert_error(client.get(f"{FORECAST}?horizon={h}", headers=auth()), 422, "validation_error")


def test_horizon_limits_the_points(client):
    r = client.get(f"{FORECAST}?horizon=6", headers=auth())
    assert r.status_code == 200 and len(r.json()["points"]) == 6


def test_unknown_feeder_gives_404(client):
    for path in ["/api/v1/forecast/F99", "/api/v1/forecast/f06", "/api/v1/forecast/F99/accuracy"]:
        assert_error(client.get(path, headers=auth()), 404, "feeder_not_found")


def test_bad_window_is_refused(client):
    assert_error(client.get(f"{FORECAST}/accuracy?window=7d", headers=auth()), 422, "validation_error")


def test_request_id_is_returned(client):
    r = client.get("/health", headers={"X-Request-ID": "req-42"})
    assert r.headers["X-Request-ID"] == "req-42"
    assert len(client.get("/health").headers["X-Request-ID"]) == 32      # generated when absent


# ---------- system routes ----------

def test_ready(client):
    r = client.get("/ready", headers=auth("admin"))
    assert r.status_code == 200 and r.json()["status"] == "ready"
    assert set(r.json()["checks"].values()) == {"ok"}


def test_model_info_shows_the_version(client):
    r = client.get("/model-info", headers=auth("engineer"))
    info = r.json()
    assert r.status_code == 200
    assert info["model_version"] == "lstm-v1-full" and info["accuracy_model_version"] == "lstm-v1"
    assert info["trained_on_ist"] == ["2023-01-02", "2024-09-29"]
    assert abs(info["reported_accuracy"]["test_wape"] - 3.3916) < 1e-3


# ---------- forecasts ----------

def test_forecast_has_24_hourly_rows_in_contract_format(client):
    body = client.get(FORECAST, headers=auth()).json()
    assert set(body) == {"feeder_id", "model_version", "points", "as_of"}
    assert body["feeder_id"] == "F06" and body["model_version"] == "lstm-v1-full"
    assert len(body["points"]) == 24
    assert all(set(p) == {"target_ts", "predicted_kw"} for p in body["points"])
    ts = [datetime.fromisoformat(p["target_ts"].replace("Z", "+00:00")) for p in body["points"]]
    assert all(p["target_ts"].endswith("Z") for p in body["points"])                    # UTC
    assert ts[0] == datetime.fromisoformat(body["as_of"].replace("Z", "+00:00"))
    assert all(b - a == timedelta(hours=1) for a, b in zip(ts, ts[1:]))
    assert all(isinstance(p["predicted_kw"], float) and p["predicted_kw"] >= 0 for p in body["points"])


def test_forecast_matches_the_predict_function(client):
    as_of = client.app.state.as_of
    for feeder in ["F01", "F06", "F10"]:
        body = client.get(f"/api/v1/forecast/{feeder}", headers=auth()).json()
        expected = predict_next_24h(feeder, as_of.isoformat(), model_version="lstm-v1-full")
        assert [p["predicted_kw"] for p in body["points"]] == pytest.approx(expected["predicted_kw"].tolist(), abs=1e-3)
        got_ts = pd.to_datetime([p["target_ts"] for p in body["points"]], utc=True)
        assert (got_ts == pd.DatetimeIndex(expected["target_ts"])).all()


def test_summary_covers_all_12_feeders(client):
    body = client.get("/api/v1/forecast/summary", headers=auth()).json()
    assert sorted(i["feeder_id"] for i in body["items"]) == FEEDERS and body["unavailable"] == []
    assert body["model_version"] == "lstm-v1-full" and body["forecast_date_ist"] == "2024-09-30"
    f06 = next(i for i in body["items"] if i["feeder_id"] == "F06")
    points = client.get(FORECAST, headers=auth()).json()["points"]
    kw = [p["predicted_kw"] for p in points]
    assert f06["peak_kw"] == pytest.approx(max(kw), abs=1e-3)
    assert f06["peak_ts"] == points[int(np.argmax(kw))]["target_ts"]
    assert f06["energy_kwh"] == pytest.approx(sum(kw), abs=0.01)


# ---------- accuracy ----------

def test_accuracy_reproduces_the_reported_test_scores(client):
    body = client.get(f"{FORECAST}/accuracy?window=test", headers=auth("planner")).json()
    reported = pd.read_csv("reports/results/by_feeder.csv").query("split == 'test' and feeder_id == 'F06'")
    expected = reported.set_index("model")["wape"]
    assert body["model_version"] == "lstm-v1"
    assert body["wape"] == pytest.approx(expected["lstm_final"], abs=1e-3)
    assert body["baselines"]["ridge"]["wape"] == pytest.approx(expected["baseline_ridge"], abs=1e-3)
    assert body["baselines"]["same_hour_last_week"]["wape"] == pytest.approx(expected["baseline_last_week"], abs=1e-3)
    assert body["period_start"] == "2024-07-01" and body["period_end"] == "2024-09-29"
    overall = client.app.state.accuracy.results["test"]["lstm"]["ALL"]["wape"]
    assert overall == pytest.approx(3.3916, abs=1e-3)


def test_rolling_accuracy_window(client):
    body = client.get(f"{FORECAST}/accuracy?window=rolling", headers=auth()).json()
    assert body["window"] == "rolling" and set(body["baselines"]) == {"same_hour_yesterday", "same_hour_last_week", "ridge"}
    assert client.app.state.accuracy.results["rolling"]["lstm"]["ALL"]["hours"] == 48340


# ---------- missing data and readiness ----------

def test_missing_data_gives_a_clear_error_never_a_guess(client):
    repo = client.app.state.repository
    original = repo.model_input

    def with_gap(feeder_id, forecast_time, lookback, horizon):
        rows = original(feeder_id, forecast_time, lookback, horizon)
        if feeder_id == "F06":
            rows.loc[100, "load_kw"] = np.nan                      # one empty hour in the look-back week
        return rows

    repo.model_input = with_gap
    try:
        r = client.get(FORECAST, headers=auth())
        assert_error(r, 503, "insufficient_data")
        assert "look-back" in r.json()["message"]
        summary = client.get("/api/v1/forecast/summary", headers=auth()).json()
        assert [u["feeder_id"] for u in summary["unavailable"]] == ["F06"]
        assert "F06" not in [i["feeder_id"] for i in summary["items"]] and len(summary["items"]) == 11
    finally:
        repo.model_input = original


def test_ready_fails_clearly_without_the_model():
    with TestClient(create_app(_settings(FORECAST_MODEL_DIR="C:/no/such/folder"))) as c:
        assert c.get("/health").status_code == 200                 # alive, but...
        r = c.get("/ready", headers=auth())
        assert_error(r, 503, "not_ready")
        assert r.json()["checks"]["forecaster"].startswith("failed: FileNotFoundError")
        assert_error(c.get(FORECAST, headers=auth()), 503, "not_ready")


def test_ready_says_model_not_loaded_without_the_model():
    with TestClient(create_app(_settings(FORECAST_MODEL_DIR="C:/no/such/folder"))) as c:
        r = c.get("/ready", headers=auth())
        assert r.status_code == 503 and r.json()["message"].startswith("model not loaded")


def test_ready_fails_clearly_without_the_data():
    with TestClient(create_app(_settings(FORECAST_DATA_DIR="C:/no/such/folder"))) as c:
        assert c.get("/health").status_code == 200                 # alive, but...
        r = c.get("/ready", headers=auth())
        assert_error(r, 503, "not_ready")
        assert r.json()["checks"]["repository"].startswith("failed: FileNotFoundError")
        assert_error(c.get(FORECAST, headers=auth()), 503, "not_ready")


def test_production_needs_a_real_secret():
    with pytest.raises(SettingsError):
        Settings.from_env({"FORECAST_ENV": "production"})


def test_secret_comes_from_the_shared_jwt_secret_name():
    assert Settings.from_env({"JWT_SECRET": SECRET, "FORECAST_ENV": "production"}).jwt_secret == SECRET
    with pytest.raises(SettingsError, match="JWT_SECRET must be set"):           # the old name is not read
        Settings.from_env({"FORECAST_JWT_SECRET": SECRET, "FORECAST_ENV": "production"})


def test_database_url_is_optional():
    assert Settings.from_env({}).database_url is None
    url = "postgresql://user:placeholder@db:5432/gridsense"
    assert Settings.from_env({"DATABASE_URL": url}).database_url == url


# ---------- actuals (measured load for the forecast hours) ----------

ACTUALS = f"{FORECAST}/actuals"
PROCESSED = "../../data/processed/forecast/forecast_table.csv.gz"


@pytest.fixture(scope="module")
def processed():
    """The processed table read independently of the service, to check values against."""
    t = pd.read_csv(PROCESSED, usecols=["feeder_id", "ts_start", "load_kw", "is_outage", "load_is_estimated"])
    t["ts_start"] = pd.to_datetime(t["ts_start"], utc=True)
    return t


@pytest.fixture
def as_of(client):
    """Temporarily move the forecast time (the whole module shares one app)."""
    original = client.app.state.as_of

    def move(ts):
        client.app.state.as_of = pd.Timestamp(ts)
    yield move
    client.app.state.as_of = original


def test_actuals_need_a_token_and_the_operator_role(client):
    assert_error(client.get(ACTUALS), 401, "missing_token")
    for role in ["planner", "engineer", "admin"]:
        assert_error(client.get(ACTUALS, headers=auth(role)), 403, "forbidden")
    assert client.get(ACTUALS, headers=auth("operator")).status_code == 200


def test_actuals_unknown_feeder_gives_404(client):
    for path in ["/api/v1/forecast/F99/actuals", "/api/v1/forecast/f06/actuals"]:
        assert_error(client.get(path, headers=auth()), 404, "feeder_not_found")


def test_actuals_bad_horizon_is_refused(client):
    for h in [0, 25, -3, "abc"]:
        assert_error(client.get(f"{ACTUALS}?horizon={h}", headers=auth()), 422, "validation_error")
    assert len(client.get(f"{ACTUALS}?horizon=6", headers=auth()).json()["points"]) == 6


def test_actuals_have_24_hourly_points_lined_up_with_the_forecast(client):
    body = client.get(ACTUALS, headers=auth()).json()
    assert set(body) == {"feeder_id", "as_of", "points", "note"} and body["feeder_id"] == "F06"
    assert len(body["points"]) == 24
    assert all(set(p) == {"target_ts", "actual_kw", "is_outage", "is_estimated"} for p in body["points"])
    assert all(p["target_ts"].endswith("Z") for p in body["points"])                    # UTC
    forecast = client.get(FORECAST, headers=auth()).json()
    assert body["as_of"] == forecast["as_of"] == "2024-09-29T18:30:00Z"                 # 30 Sep 00:00 IST
    assert [p["target_ts"] for p in body["points"]] == [p["target_ts"] for p in forecast["points"]]
    assert "data/processed/forecast" in body["note"]


def test_actuals_match_the_processed_data_exactly(client, processed):
    start = client.app.state.as_of
    for feeder in ["F02", "F04", "F06"]:
        body = client.get(f"/api/v1/forecast/{feeder}/actuals", headers=auth()).json()
        want = processed[(processed.feeder_id == feeder) & (processed.ts_start >= start)
                         & (processed.ts_start < start + pd.Timedelta(hours=24))].sort_values("ts_start")
        assert len(want) == 24
        assert pd.to_datetime([p["target_ts"] for p in body["points"]], utc=True).equals(pd.DatetimeIndex(want.ts_start))
        for p, (_, row) in zip(body["points"], want.iterrows()):
            assert p["actual_kw"] == (None if pd.isna(row.load_kw) else row.load_kw)       # no rounding, no filling
            assert p["is_outage"] == bool(row.is_outage) and p["is_estimated"] == bool(row.load_is_estimated)
    f04 = client.get("/api/v1/forecast/F04/actuals", headers=auth()).json()["points"]
    assert sum(p["is_estimated"] for p in f04) == 1                                     # estimated hour is flagged


def test_actuals_missing_hour_is_null_never_zero(client):
    points = client.get("/api/v1/forecast/F02/actuals", headers=auth()).json()["points"]
    last = points[-1]
    assert last["target_ts"] == "2024-09-30T17:30:00Z"                                  # 23:00 IST on 30 Sep
    assert last["actual_kw"] is None and last["is_outage"] is False
    assert all(p["actual_kw"] is not None for p in points[:-1])


def test_actuals_flag_outage_hours(client, as_of):
    as_of("2023-07-21T18:30:00Z")                                                       # 22 Jul 2023 00:00 IST
    points = {p["target_ts"]: p for p in client.get("/api/v1/forecast/F01/actuals", headers=auth()).json()["points"]}
    outage = [ts for ts, p in points.items() if p["is_outage"]]
    assert outage == ["2023-07-22T11:30:00Z", "2023-07-22T12:30:00Z", "2023-07-22T13:30:00Z"]
    assert points["2023-07-22T11:30:00Z"]["actual_kw"] == 0.0                           # real zero, kept and flagged


def test_actuals_hours_without_data_are_null(client, as_of):
    as_of("2024-09-30T06:30:00Z")                                                       # window runs past the data
    points = client.get(ACTUALS, headers=auth()).json()["points"]
    assert all(p["actual_kw"] is not None for p in points[:12])
    assert all(p["actual_kw"] is None and p["is_outage"] is None and p["is_estimated"] is None for p in points[12:])


def test_actuals_unreadable_data_gives_503(client):
    repo = client.app.state.repository
    original = repo.measured_load

    def broken(*args, **kwargs):
        raise OSError("database is down")

    repo.measured_load = broken
    try:
        r = client.get(ACTUALS, headers=auth())
        assert_error(r, 503, "actuals_unavailable")
        assert "F06" in r.json()["message"] and "database is down" not in r.json()["message"]   # no internals
    finally:
        repo.measured_load = original
