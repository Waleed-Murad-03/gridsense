"""Model gate tests: it passes and fails for the right reasons. Run:  pytest tests/test_gate.py

Pure tests: no MLflow, no model files. The rule is the brief's (section 8.1):
WAPE_new <= (1 - delta) * WAPE_champion, plus the extra "beats Ridge" rule.
"""
from dataclasses import replace

import numpy as np
import pytest

from app.registry.gate import Evidence, GateConfig, check_gate, holdout_id
from app.registry.registry import DATA_FILE

CFG = GateConfig.load()
CHAMPION = 3.372                                     # lstm-v1's WAPE on the holdout (the first champion's reference)
LIMIT = (1 - CFG.delta) * CHAMPION                   # 3.30456: the most a challenger may score


def edge_predictions(**change):
    p = {c.name: np.full((1 if c.feeders else 12, 24), 30.0) for c in CFG.edge_cases}
    p.update(change)
    return p


def good(**change) -> Evidence:
    """A challenger that passes every check: 3.25% against a limit of 3.305%."""
    e = Evidence(holdout_version=CFG.holdout_version, holdout_id=f"{CFG.holdout_version}@abc123", holdout_wape=3.25,
                 ridge_wape=4.67, champion_wape=CHAMPION, predictions_kw=np.full((336, 24), 40.0),
                 inference_ms=7.0, model_bytes=175_392, training_run_id="run123", data_version="sha256:abc",
                 git_commit="deadbeef", edge_case_predictions_kw=edge_predictions())
    return replace(e, **change)


def failed(result) -> set[str]:
    return {c.name for c in result.checks if not c.ok}


# ---------- the configuration ----------

def test_the_config_file_holds_the_chosen_numbers():
    assert CFG.registered_model == "gridsense-forecast"
    assert (CFG.holdout_first_day_ist, CFG.holdout_last_day_ist) == ("2024-09-02", "2024-09-29")
    assert CFG.delta == 0.02 and CFG.must_beat_ridge
    assert CFG.max_inference_ms == 50.0 and CFG.max_model_mb == 5.0
    assert [(c.name, c.day_ist, c.feeders) for c in CFG.edge_cases] == [
        ("first_window_after_gap", "2023-11-22", ("F10",)),
        ("holiday_diwali", "2023-11-12", ()),
        ("hottest_day", "2024-05-20", ())]


def test_the_holdout_id_changes_with_the_dates_or_the_data(tmp_path):
    hid = holdout_id(CFG, DATA_FILE)
    assert hid.startswith(CFG.holdout_version + "@") and hid == holdout_id(CFG, DATA_FILE)     # repeatable
    assert holdout_id(replace(CFG, holdout_last_day_ist="2024-09-22"), DATA_FILE) != hid        # other dates
    changed = tmp_path / "forecast_table.csv.gz"
    changed.write_bytes(DATA_FILE.read_bytes() + b"x")
    assert holdout_id(CFG, changed) != hid                                                       # other data


# ---------- WAPE_new <= (1 - delta) * WAPE_champion ----------

def test_passes_when_better_by_at_least_delta():
    r = check_gate(good(), CFG)
    assert r.passed and r.reasons == [] and r.report().startswith("GATE PASS")
    assert check_gate(good(holdout_wape=LIMIT), CFG).passed                 # exactly delta better


def test_fails_when_equal_to_the_champion():
    r = check_gate(good(holdout_wape=CHAMPION), CFG)
    assert failed(r) == {"vs_champion"} and "needs <=" in r.reasons[0]


def test_fails_when_better_by_less_than_delta():
    assert failed(check_gate(good(holdout_wape=LIMIT + 0.001), CFG)) == {"vs_champion"}    # 1.97% better
    assert failed(check_gate(good(holdout_wape=CHAMPION * 0.99), CFG)) == {"vs_champion"}  # 1% better


def test_fails_when_worse_than_the_champion():
    assert failed(check_gate(good(holdout_wape=3.50), CFG)) == {"vs_champion"}


def test_fails_without_a_champion_reference():
    assert failed(check_gate(good(champion_wape=None), CFG)) == {"vs_champion"}


# ---------- the extra Ridge rule and the holdout ----------

@pytest.mark.parametrize("change", [dict(ridge_wape=3.25), dict(ridge_wape=3.0)])
def test_fails_when_not_better_than_ridge(change):
    assert failed(check_gate(good(**change), CFG)) == {"beats_ridge"}       # a tie is not a win


@pytest.mark.parametrize("change", [dict(holdout_version="holdout-2024-08"), dict(holdout_id=None)])
def test_fails_on_another_or_an_unversioned_holdout(change):
    assert failed(check_gate(good(**change), CFG)) == {"holdout"}


# ---------- sanity ----------

def test_fails_on_a_missing_value():
    p = np.full((336, 24), 40.0)
    p[3, 5] = np.nan
    r = check_gate(good(predictions_kw=p), CFG)
    assert failed(r) == {"no_missing_values"} and "1 missing" in r.report()


def test_fails_on_a_negative_value():
    p = np.full((336, 24), 40.0)
    p[7, 1] = -0.5
    r = check_gate(good(predictions_kw=p), CFG)
    assert failed(r) == {"no_negative_values"} and "1 negative" in r.report()


@pytest.mark.parametrize("p", [np.full((336, 23), 40.0), np.empty((0, 24)), np.full(24, 40.0)])
def test_fails_on_the_wrong_shape(p):
    assert "forecast_shape" in failed(check_gate(good(predictions_kw=p), CFG))


@pytest.mark.parametrize("bad", [np.full((1, 24), np.inf), np.full((1, 24), -1.0), np.full((1, 12), 30.0)])
def test_fails_when_an_edge_case_forecast_breaks(bad):
    r = check_gate(good(edge_case_predictions_kw=edge_predictions(first_window_after_gap=bad)), CFG)
    assert failed(r) == {"edge_cases"} and "first_window_after_gap" in r.reasons[0]


def test_fails_when_an_edge_case_was_not_evaluated():
    preds = edge_predictions()
    del preds["hottest_day"]
    r = check_gate(good(edge_case_predictions_kw=preds), CFG)
    assert failed(r) == {"edge_cases"} and "hottest_day: not evaluated" in r.reasons[0]


# ---------- budgets ----------

def test_fails_on_the_speed_budget():
    assert failed(check_gate(good(inference_ms=50.1), CFG)) == {"speed_budget"}


@pytest.mark.parametrize("size", [5_000_001, 0])
def test_fails_on_the_size_budget(size):
    assert failed(check_gate(good(model_bytes=size), CFG)) == {"size_budget"}


# ---------- recorded in MLflow ----------

@pytest.mark.parametrize("field_name, label", [("training_run_id", "training run"), ("data_version", "data version"),
                                               ("git_commit", "code commit")])
def test_fails_when_run_data_or_commit_is_not_recorded(field_name, label):
    r = check_gate(good(**{field_name: ""}), CFG)
    assert failed(r) == {"recorded_in_mlflow"} and label in r.reasons[0]


def test_several_problems_are_all_reported():
    r = check_gate(good(holdout_wape=5.0, inference_ms=80.0, git_commit=None), CFG)
    assert failed(r) == {"vs_champion", "beats_ridge", "speed_budget", "recorded_in_mlflow"}
    assert len(r.reasons) == 4 and r.report().startswith("GATE FAIL")
