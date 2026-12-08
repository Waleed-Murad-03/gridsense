import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from secrets import token_hex

import pandas as pd
from fastapi.testclient import TestClient

from app.core.auth import create_token
from app.core.settings import Settings
from app.main import create_app
from app.repositories.feedback_repository import SQLiteFeedbackRepository

SERVICE = Path(__file__).resolve().parents[1]
SOURCE = SERVICE / "src"
BASE = "/api/v1/anomalies"


def write_review_inputs(raw: Path) -> list[str]:
    """Build a small, isolated December fixture for the original raw formats."""
    (raw / "meter_readings").mkdir(parents=True)
    meter_ids = [f"M{number:06d}" for number in range(1, 26)]
    meter_dim = pd.DataFrame({
        "meter_id": meter_ids, "feeder_id": "F01",
        "category": "household", "sanctioned_kw": 4,
    })
    meter_dim.loc[12, "sanctioned_kw"] = 20
    meter_dim.to_csv(raw / "meters.csv", index=False)
    pd.DataFrame([{"feeder_id": "F01", "zone": "Z1", "rated_kw": 150}]).to_csv(
        raw / "feeders.csv", index=False
    )
    times = pd.date_range(
        "2024-12-01", "2025-01-01", inclusive="left", freq="h", tz="Asia/Kolkata"
    )
    time_text = [timestamp.isoformat() for timestamp in times]
    readings = pd.concat([
        pd.DataFrame({
            "meter_id": meter_id, "reading_ts": time_text,
            "value": (index + 1) / 10 + (times.hour / 100),
            "unit": "kWh", "quality": "",
        })
        for index, meter_id in enumerate(meter_ids)
    ], ignore_index=True)
    # Preserve one estimated reading to exercise the chart's missing-day policy.
    readings.loc[12 * len(times), "quality"] = "E"
    # Below the standardized sanctioned-load cap and above the prepared spike cutoff.
    readings.loc[12 * len(times) + 2 * 24, "value"] = 20.0
    readings.to_csv(raw / "meter_readings" / "meter_readings_raw_2024-12.csv.gz", index=False)
    pd.DataFrame({
        "feeder_id": "F01", "timestamp": time_text, "load_kw": 80 + times.hour / 10, "unit": "kW",
    }).to_csv(raw / "feeder_load_raw.csv", index=False)
    pd.DataFrame({
        "zone": "Z1", "timestamp": time_text, "temp": 24 + times.hour / 10,
        "humidity_pct": 55, "unit": "C",
    }).to_csv(raw / "weather_raw.csv", index=False)
    pd.DataFrame([
        {
            "inspection_id": f"legacy-{index}", "meter_id": meter_id,
            "inspected_on": "2024-12-14" if index < 10 else "2024-12-28",
            "outcome": "confirmed" if index < 5 or index == 10 else "false_positive",
            "inspector": "review-fixture",
        }
        for index, meter_id in enumerate(meter_ids[:12])
    ]).to_csv(raw / "inspections.csv", index=False)
    pd.DataFrame([{"date": "2024-12-02", "name": "Test holiday"}]).to_csv(
        raw / "approved-holidays.csv", index=False
    )
    return meter_ids


def run_python(workdir: Path, *args: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(SOURCE), str(SERVICE)))
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    result = subprocess.run(
        [sys.executable, "-X", "utf8", *args], cwd=workdir, env=env,
        capture_output=True, encoding="utf-8", timeout=120,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


def test_later_period_feedback_training_and_candidate_api(tmp_path, monkeypatch):
    raw, standard, prepared, output = (tmp_path / name for name in ("raw", "std", "prep", "candidates"))
    meters = write_review_inputs(raw)
    run_python(tmp_path, str(SOURCE / "02_std_cleaning.py"), "--raw-dir", str(raw), "--output-dir", str(standard))
    run_python(
        tmp_path, str(SOURCE / "03_anomaly_prep.py"), "--raw-dir", str(raw),
        "--std-dir", str(standard), "--output-dir", str(prepared),
        "--holiday-calendar", str(raw / "approved-holidays.csv"),
    )
    assert pd.read_csv(prepared / "holidays.csv")["date"].tolist() == ["2024-12-02"]
    assert "spike_vs_own_median" in pd.read_csv(prepared / "quarantine.csv")["reason"].values
    partitions = tmp_path / "monthly"
    run_python(
        tmp_path, str(SOURCE / "02_std_cleaning.py"), "--raw-dir", str(raw),
        "--output-dir", str(partitions), "--month", "2024-12",
        "--meter-file", str(raw / "meter_readings" / "meter_readings_raw_2024-12.csv.gz"),
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(standard / "clean_meter_readings.csv.gz"),
        pd.read_csv(partitions / "2024-12.csv.gz"),
    )

    baseline = tmp_path / "published.csv"
    pd.DataFrame({
        "meter_id": meters, "rank": list(range(1, len(meters) + 1)),
        "score": [1 - index / len(meters) for index in range(len(meters))],
        "run_id": "existing-run", "reasons": "peer_z", "model_version": "existing-model",
    }).to_csv(baseline, index=False)
    original = hashlib.sha256(baseline.read_bytes()).hexdigest()
    env = {
        "ANOMALY_JWT_SECRET": token_hex(24),
        "ANOMALY_METER_METADATA_CSV": str(raw / "meters.csv"),
        "ANOMALY_SCORE_CSV": str(baseline),
        "ANOMALY_HISTORY_CSV": str(tmp_path / "not-yet-generated.csv.gz"),
        "ANOMALY_FEEDBACK_DB": str(tmp_path / "feedback.sqlite3"),
    }
    settings = Settings.from_env(env)
    token = create_token("operator-review", "operator", settings.jwt_secret)
    auth = {"Authorization": f"Bearer {token}"}
    monkeypatch.setattr(
        SQLiteFeedbackRepository, "_utc_now", staticmethod(lambda: "2024-12-25T10:00:00+00:00")
    )
    feedback_meter = meters[12]
    with TestClient(create_app(settings=settings)) as client:
        assert client.get(BASE).status_code == 401
        assert client.get(BASE, headers=auth).raise_for_status().json()["items"][0]["meter_id"] == meters[0]
        payload = {"outcome": "confirmed", "inspector": "review-operator", "inspected_on": "2024-12-24"}
        feedback_url = f"{BASE}/{feedback_meter}/feedback"
        first = client.post(feedback_url, json=payload, headers=auth)
        retry = client.post(feedback_url, json=payload, headers=auth)
        assert first.status_code == 201 and retry.status_code == 200
        inspection_id = first.json()["inspection_id"]
        assert retry.json()["inspection_id"] == inspection_id
        monkeypatch.setattr(
            SQLiteFeedbackRepository, "_utc_now", staticmethod(lambda: "2025-01-02T10:00:00+00:00")
        )
        late = client.post(
            f"{BASE}/{meters[13]}/feedback", json={**payload, "inspected_on": "2024-12-08"}, headers=auth,
        ).raise_for_status().json()

    # Exercise real feature engineering, fitting and MLflow with smaller test ensembles.
    monkeypatch.setenv("ANOMALY_FEEDBACK_DB", env["ANOMALY_FEEDBACK_DB"])
    run_python(
        tmp_path, "-c",
        "from functools import partial; import candidate; "
        "candidate.fit_unsupervised_models = partial(candidate.fit_unsupervised_models, iforest_seeds=(42,), iforest_estimators=8); "
        "candidate.fit_inspection_models = partial(candidate.fit_inspection_models, forest_estimators=5); "
        "candidate.main()",
        "--as-of", "2024-12-31", "--cutoff", "2024-12-20",
        "--scheduled",
        "--inspection-capacity", "17",
        "--standard-readings", str(partitions),
        "--prep-dir", str(prepared), "--metadata-dir", str(raw),
        "--legacy-labels", str(prepared / "inspection_labels.csv"),
        "--tracking-uri", f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}",
        "--output-dir", str(output), "--build-history",
    )
    [report_path] = list(output.glob("*/report.json"))
    bundle = report_path.parent
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "candidate_ready"
    assert report["quarterly_check"] == "2024-Q4"
    assert report["triggers"] == ["quarter_end"]
    assert len(pd.read_csv(bundle / "meter_features.csv")) == len(meters)
    assert report["scoring_as_of"] == "2024-12-31"
    assert report["inspection_capacity"] == 17
    for selection in ("blend_selection", "forward_holdout_blend_selection"):
        assert report[selection]["inspection_capacity"] == 17
        assert "17" in report[selection]["trials"][0]["confirmed_hits"]
    assert report["supervised_trained"] and report["evaluation"]["supervised_evaluated"]
    assert len(report["training_inspection_ids"]) == 10 and inspection_id not in report["training_inspection_ids"]
    assert late["inspection_id"] not in report["training_inspection_ids"]
    assert report["new_labels"] == 1
    run_python(
        tmp_path, "-c",
        "import mlflow, sys; client = mlflow.MlflowClient(tracking_uri=sys.argv[1], registry_uri=sys.argv[1]); "
        "candidate = client.get_model_version_by_alias('gridsense-anomaly', 'challenger'); "
        "assert candidate.tags['training_run_id'] == sys.argv[2]",
        f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}", report["run_id"],
    )
    assert report["evaluation"]["training_meters"] == 10
    assert report["evaluation"]["inspected_meters"] == 3
    assert report["promotion_evidence"]["candidate"]["sufficient_holdout"] is False
    assert not report["offline_gate"]["passed"]
    assert report["offline_gate"]["reasons"][0].startswith("Quarterly evidence")
    review = pd.read_csv(bundle / "holdout_queue.csv")
    assert review["review_status"].value_counts().to_dict() == {
        "unverified_alert": 22, "confirmed_anomaly": 2, "verified_false_positive": 1,
    }
    assert hashlib.sha256(baseline.read_bytes()).hexdigest() == original

    # Load the candidate in a separate API instance while the baseline stays intact.
    candidate_env = {
        **env,
        "ANOMALY_SCORE_CSV": str(bundle / "candidate_scores.csv"),
        "ANOMALY_HISTORY_CSV": str(bundle / "daily_meter_history.csv.gz"),
    }
    with TestClient(create_app(settings=Settings.from_env(candidate_env))) as client:
        assert client.get("/ready").raise_for_status().json()["status"] == "ready"
        ranked = client.get(BASE, params={"top_k": 25}, headers=auth).raise_for_status().json()
        assert len(ranked["items"]) == 25
        assert ranked["readings_through"] == "2024-12-31"
        assert {item["run_id"] for item in ranked["items"]} == {report["run_id"]}
        days = client.get(f"{BASE}/{feedback_meter}/history", headers=auth).raise_for_status().json()["days"]
        assert len(days) == 31 and days[-1]["day"] == "2024-12-31"
        assert days[0]["consumption_kwh"] is None
        assert days[1]["consumption_kwh"] is not None
        assert days[2]["consumption_kwh"] is None
        assert days[0]["peer_count"] == 24
        peer_days = client.get(f"{BASE}/{meters[13]}/history", headers=auth).raise_for_status().json()["days"]
        assert peer_days[2]["peer_count"] == 23

    unavailable = {**env, "ANOMALY_SCORE_CSV": str(tmp_path / "missing-scores.csv")}
    with TestClient(create_app(settings=Settings.from_env(unavailable))) as client:
        response = client.get(BASE, headers=auth)
        assert response.status_code == 503
        assert response.json()["code"] == "score_data_unavailable"
        assert response.json()["request_id"] == response.headers["X-Request-ID"]
