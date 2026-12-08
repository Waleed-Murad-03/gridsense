import json
from datetime import date

import mlflow
import pandas as pd
import pytest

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


def test_local_registry_register_promote_refuse_and_rollback(tmp_path):
    client = connect(f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}")
    experiment = client.create_experiment("isolated", artifact_location=(tmp_path / "artifacts").as_uri())

    def register(ap, reference=None):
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
                "meter_id,score,rank\nM000001,0.8,1\nM000002,0.2,2\n", encoding="utf-8",
            )
            mlflow.log_artifacts(str(bundle))
        return str(register_challenger(client, run.info.run_id))

    first = register(0.6)
    assert str(alias(client, CHALLENGER).version) == first
    assert str(promote(client)) == first
    register(0.61, first)
    with pytest.raises(ValueError, match="AP gain"):
        promote(client)
    assert str(alias(client, CHAMPION).version) == first
    better = register(0.8, first)
    assert str(promote(client)) == better
    loaded = mlflow.pyfunc.load_model(f"models:/{MODEL}@{CHAMPION}")
    assert loaded.predict(pd.DataFrame({"meter_id": ["M000002"]}))["score"].tolist() == [0.2]
    assert str(rollback(client)) == first
    assert str(alias(client, CHAMPION).version) == first
