import json
from datetime import date

import mlflow
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.settings import Settings
from app.main import create_app
from candidate import _promotion_evidence, evaluate_rankings
from src.gate import passes_gate
from src.registry import CHALLENGER, CHAMPION, MODEL, alias, connect, promote, register_challenger, rollback


def metrics(ap):
    return {
        "average_precision": ap, "eval_split": "frozen", "data_version": "data",
        "paired_ap_se": 0.01, "n_rows": 600, "n_null_scores": 0,
        "score_min": 0.0, "score_max": 1.0, "rank_unique": True,
        "category_recall": {"household": 0.8},
    }


@pytest.mark.parametrize("change", [
    {"average_precision": 0.61}, {"paired_ap_se": 0.3}, {"n_null_scores": 1},
    {"eval_split": "other"}, {"data_version": "other"}, {"category_recall": {"household": 0.6}},
])
def test_gate_refuses_invalid_or_unconvincing_candidates(change):
    assert passes_gate(metrics(0.8), metrics(0.6), metrics(0.5)) == (True, [])
    ok, reasons = passes_gate({**metrics(0.8), **change}, metrics(0.6), metrics(0.5))
    assert not ok and reasons
    assert not passes_gate(metrics(0.8), None, metrics(0.8))[0]


def test_comparison_uses_one_frozen_cohort_for_both_rankings():
    names = [f"M{i:06d}" for i in range(10)]
    ranking = pd.DataFrame({
        "meter_id": names, "blend": list(range(10)), "baseline_rank": list(range(9, -1, -1)),
        "prior_champion": list(range(9, -1, -1)),
    })
    holdout = pd.DataFrame({
        "meter_id": names, "label": [0] * 5 + [1] * 5, "category": "household",
        "inspected_on": date(2024, 10, 13),
    })
    scores = pd.DataFrame({"score": ranking["blend"] / 9, "rank": range(1, 11)})
    evidence = _promotion_evidence(
        ranking, holdout, scores, evaluate_rankings(ranking, holdout, set(), (5,)),
        date(2024, 10, 12), 5, "1", {"input_sha256": {"readings": "stable"}},
    )
    assert evidence["candidate"]["eval_split"] == evidence["champion"]["eval_split"]
    assert evidence["candidate"]["data_version"] == evidence["champion"]["data_version"]
    assert evidence["candidate"]["category_recall"] == {"household": 1.0}
    assert evidence["champion"]["category_recall"] == {"household": 0.0}
    assert evidence["candidate"]["paired_ap_se"] >= 0


def test_local_registry_register_promote_refuse_and_rollback(tmp_path, monkeypatch):
    client = connect(f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}")
    experiment = client.create_experiment("isolated", artifact_location=(tmp_path / "artifacts").as_uri())

    def register(ap, reference=None, *, activate=True):
        with mlflow.start_run(experiment_id=experiment) as run:
            bundle = tmp_path / run.info.run_id
            bundle.mkdir()
            (bundle / "report.json").write_text(json.dumps({
                "run_id": run.info.run_id,
                "promotion_evidence": {
                    "candidate": metrics(ap), "champion": metrics(0.6) if reference else None,
                    "compared_champion_version": reference, "baseline": metrics(0.5),
                },
            }), encoding="utf-8")
            (bundle / "candidate_models.joblib").write_bytes(b"fixture")
            (bundle / "candidate_scores.csv").write_text(
                "meter_id,score,rank,run_id,model_version,reasons\n"
                f"M000001,0.8,1,{run.info.run_id},candidate,peer_z\n"
                f"M000002,0.2,2,{run.info.run_id},candidate,peer_z\n", encoding="utf-8",
            )
            mlflow.log_artifacts(str(bundle))
        version = str(register_challenger(client, run.info.run_id, activate=activate))
        assert str(register_challenger(client, run.info.run_id, activate=activate)) == version
        return version

    first = register(0.6)
    assert str(alias(client, CHALLENGER).version) == first
    no_champion = Settings.from_env({
        "ANOMALY_MODEL_SOURCE": "registry", "MLFLOW_TRACKING_URI": client.tracking_uri,
        "ANOMALY_FEEDBACK_DB": str(tmp_path / "initial.sqlite3"),
        "ANOMALY_HISTORY_CSV": str(tmp_path / "missing.csv.gz"),
    })
    with TestClient(create_app(settings=no_champion)) as api:
        assert api.get("/ready").status_code == 503
    assert str(promote(client)) == first
    metadata = tmp_path / "meters.csv"
    metadata.write_text(
        "meter_id,feeder_id,category,sanctioned_kw\nM000001,F01,household,5\nM000002,F01,household,5\n",
        encoding="utf-8",
    )
    settings = Settings.from_env({
        "ANOMALY_MODEL_SOURCE": "registry", "MLFLOW_TRACKING_URI": client.tracking_uri,
        "ANOMALY_FEEDBACK_DB": str(tmp_path / "feedback.sqlite3"),
        "ANOMALY_METER_METADATA_CSV": str(metadata),
        "ANOMALY_HISTORY_CSV": str(tmp_path / "missing.csv.gz"),
    })
    with TestClient(create_app(settings=settings)) as api:
        assert api.get("/ready").status_code == 200
        info = api.get("/model-info").json()
        assert info["model_version"] == f"{MODEL}/{first}" and info["stub"] is False
        assert info["run_id"] == client.get_model_version(MODEL, first).tags["training_run_id"]
    register(0.61, first)
    with pytest.raises(ValueError, match="AP gain"):
        promote(client)
    assert str(alias(client, CHAMPION).version) == first
    better = register(0.8, first)
    staged = register(0.82, first, activate=False)
    assert staged != better
    assert str(alias(client, CHALLENGER).version) == better
    client.set_model_version_tag(MODEL, better, "shadow_required", "true")
    with pytest.raises(ValueError, match="90-day"):
        promote(client)
    from src import shadow

    monkeypatch.setenv("ANOMALY_FEEDBACK_DB", str(tmp_path / "feedback.sqlite3"))
    monkeypatch.setattr(shadow, "period", lambda *_: {"champion": first, "challenger": better})
    monkeypatch.setattr(shadow, "evaluate", lambda *_: {"status": "inconclusive", "reasons": ["too few inspections"]})
    with pytest.raises(ValueError, match="too few inspections"):
        promote(client, shadow_db=tmp_path / "shadow.sqlite3")
    assert str(alias(client, CHAMPION).version) == first
    monkeypatch.setattr(shadow, "evaluate", lambda *_: {"status": "pass", "reasons": []})
    assert str(promote(client, shadow_db=tmp_path / "shadow.sqlite3")) == better
    loaded = mlflow.pyfunc.load_model(f"models:/{MODEL}@{CHAMPION}")
    assert loaded.predict(pd.DataFrame({"meter_id": ["M000002"]}))["score"].tolist() == [0.2]
    assert str(rollback(client)) == first
    assert str(alias(client, CHAMPION).version) == first
    rolled_back = client.get_model_version(MODEL, better)
    assert rolled_back.tags["rolled_back_at"]
    register_challenger(client, rolled_back.tags["training_run_id"])
    assert alias(client, CHALLENGER) is None
