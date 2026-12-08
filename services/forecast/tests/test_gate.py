"""Model gate tests: it passes and fails for the right reasons. Run:  pytest tests/test_gate.py

Pure tests: no MLflow, no model files.
"""
from dataclasses import replace

import numpy as np
import pytest

from app.registry.gate import Evidence, GateConfig, check_gate

CFG = GateConfig.load()


def good(**change) -> Evidence:
    """A challenger that passes every check."""
    e = Evidence(holdout_version=CFG.holdout_version, holdout_wape=3.30, ridge_wape=4.50, champion_wape=3.35,
                 predictions_kw=np.full((336, 24), 40.0), inference_ms=4.0, model_bytes=175_392,
                 training_run_id="run123", data_version="sha256:abc", git_commit="deadbeef")
    return replace(e, **change)


def failed(result) -> set[str]:
    return {c.name for c in result.checks if not c.ok}


def test_the_config_file_holds_the_chosen_numbers():
    assert CFG.registered_model == "gridsense-forecast"
    assert (CFG.holdout_first_day_ist, CFG.holdout_last_day_ist) == ("2024-09-02", "2024-09-29")
    assert CFG.max_points_worse_than_champion == 0.10 and CFG.must_beat_ridge
    assert CFG.max_inference_ms == 50.0 and CFG.max_model_mb == 5.0


def test_a_good_challenger_passes_with_no_reasons():
    r = check_gate(good(), CFG)
    assert r.passed and r.reasons == []
    assert {c.name for c in r.checks} == {"holdout", "beats_ridge", "vs_champion", "forecast_shape",
                                          "no_missing_values", "no_negative_values", "speed_budget",
                                          "size_budget", "recorded_in_mlflow"}
    assert r.report().startswith("GATE PASS")


def test_slightly_worse_than_the_champion_is_allowed_within_the_margin():
    assert check_gate(good(holdout_wape=3.45, champion_wape=3.35), CFG).passed        # exactly +0.10


@pytest.mark.parametrize("change, reason", [
    (dict(holdout_wape=3.46, champion_wape=3.35), "vs_champion"),                    # +0.11 points
    (dict(champion_wape=None), "vs_champion"),                                       # no reference
    (dict(holdout_wape=4.60, ridge_wape=4.50, champion_wape=4.60), "beats_ridge"),   # loses to Ridge
    (dict(holdout_wape=4.50, ridge_wape=4.50, champion_wape=4.50), "beats_ridge"),   # a tie is not a win
    (dict(holdout_version="holdout-2024-08"), "holdout"),                            # wrong holdout
    (dict(predictions_kw=np.full((336, 23), 40.0)), "forecast_shape"),              # 23 hours
    (dict(predictions_kw=np.empty((0, 24))), "forecast_shape"),                      # nothing
    (dict(inference_ms=50.1), "speed_budget"),
    (dict(model_bytes=5_000_001), "size_budget"),
    (dict(model_bytes=0), "size_budget"),
    (dict(training_run_id=None), "recorded_in_mlflow"),
    (dict(data_version=""), "recorded_in_mlflow"),
    (dict(git_commit=None), "recorded_in_mlflow"),
])
def test_each_problem_fails_with_its_own_reason(change, reason):
    r = check_gate(good(**change), CFG)
    assert not r.passed
    assert failed(r) == {reason}, r.report()
    assert any(x.startswith(reason) for x in r.reasons)


def test_missing_and_negative_forecast_values_fail():
    p = np.full((336, 24), 40.0)
    p[3, 5], p[7, 1], p[9, 9] = np.nan, -0.5, -2.0
    r = check_gate(good(predictions_kw=p), CFG)
    assert failed(r) == {"no_missing_values", "no_negative_values"}
    assert "1 missing" in r.report() and "2 negative" in r.report()


def test_several_problems_are_all_reported():
    r = check_gate(good(holdout_wape=5.0, inference_ms=80.0, git_commit=None), CFG)
    assert failed(r) == {"beats_ridge", "vs_champion", "speed_budget", "recorded_in_mlflow"}
    assert len(r.reasons) == 4 and r.report().startswith("GATE FAIL")
