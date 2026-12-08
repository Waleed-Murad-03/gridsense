"""Model registry tests: setup, gate results, promote and rollback move the aliases, and the service
loads the champion when FORECAST_MODEL_SOURCE=registry (and the folder when it is not set).
Run from services/forecast:  pytest tests/test_registry.py

Every test uses its own temporary MLflow store; the real services/forecast/mlflow.db is never touched.
Needs the saved models (not in git): python src/package_models.py --v1 --full
"""
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.auth import create_token
from app.core.settings import SERVICE_DIR, Settings
from app.main import create_app
from app.registry import registry as R
from app.registry.__main__ import main as cli
from app.registry.gate import Evidence, GateConfig, check_gate, holdout_id

SECRET = "pytest-only-secret-0123456789"
CFG = GateConfig.load()
MODELS = SERVICE_DIR / "models"
NAME = CFG.registered_model
pytestmark = pytest.mark.skipif(not (MODELS / "lstm-v1-full" / "model.pt").exists(),
                                reason="saved models missing: run python src/package_models.py --v1 --full")


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A temporary MLflow store with runs named like the real ones (model files under `model/`)."""
    import mlflow
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    c = R.client(uri)
    mlflow.create_experiment(R.EXPERIMENT, artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(R.EXPERIMENT)
    runs = {}
    for version in ["lstm-v1", "lstm-v1-full"]:
        with mlflow.start_run(run_name=version) as run:
            mlflow.set_tags({"model_version": version, "mlflow.source.git.commit": "0123456789abcdef" * 2 + "01234567"})
            mlflow.log_artifacts(str(MODELS / version), artifact_path="model")
        runs[version] = run.info.run_id
    return c, uri, runs


def _setup(c, runs, reference=3.372):
    return R.setup_first_champion(c, CFG, runs["lstm-v1"], runs["lstm-v1-full"], reference)


def _aliases(c, version):
    return set(c.get_model_version(NAME, str(version)).aliases)


def _gate(c, version, passed=True):
    """Record a gate result on a version (the evidence itself is tested in test_gate.py).
    3.30% passes against the first champion's 3.372%: the limit is (1 - 0.02) x 3.372 = 3.305%."""
    e = Evidence(holdout_version=CFG.holdout_version, holdout_id=holdout_id(CFG, R.DATA_FILE),
                 holdout_wape=3.30 if passed else 9.0, ridge_wape=4.67,
                 champion_wape=3.372, predictions_kw=np.full((336, 24), 40.0), inference_ms=5.0,
                 model_bytes=175_000, training_run_id="r", data_version="d", git_commit="g",
                 edge_case_predictions_kw={k.name: np.full((1, 24), 30.0) for k in CFG.edge_cases})
    result = check_gate(e, CFG)
    assert result.passed is passed
    R.record_gate(c, CFG, str(version), e, result)


# ---------- one-time setup ----------

def test_setup_registers_both_versions_and_makes_lstm_v1_full_the_first_champion(store):
    c, _, runs = store
    scored, full = _setup(c, runs)
    assert (scored.tags["model_version"], full.tags["model_version"]) == ("lstm-v1", "lstm-v1-full")
    assert _aliases(c, full.version) == {R.CHAMPION} and _aliases(c, scored.version) == set()
    for v, run in [(scored, runs["lstm-v1"]), (full, runs["lstm-v1-full"])]:
        tags = c.get_model_version(NAME, str(v.version)).tags
        assert tags["training_run_id"] == run
        assert tags["git_commit"] and tags["data_version"].startswith("forecast_table.csv.gz@sha256:")
    tags = full.tags
    assert tags["champion_reason"].startswith("ONE-TIME SETUP, not gated")
    assert tags["champion_reference_wape"] == "3.3720" and tags["champion_reference_holdout"] == CFG.holdout_version
    assert R.champion_reference_wape(c, CFG) == pytest.approx(3.372)


def test_setup_runs_only_once_and_registering_a_run_twice_gives_the_same_version(store):
    c, _, runs = store
    _, full = _setup(c, runs)
    with pytest.raises(R.RegistryError, match="already done"):
        _setup(c, runs)
    assert str(R.register_run(c, CFG, runs["lstm-v1-full"]).version) == str(full.version)
    assert len(c.search_model_versions(f"name = '{NAME}'")) == 2


# ---------- promote and rollback ----------

def test_promote_needs_a_passed_gate(store):
    c, _, runs = store
    scored, full = _setup(c, runs)
    with pytest.raises(R.RegistryError, match="has not passed the gate"):
        R.promote(c, CFG, str(scored.version))
    _gate(c, scored.version, passed=False)
    assert _aliases(c, scored.version) == {R.CHALLENGER}                   # gated: it is the challenger
    with pytest.raises(R.RegistryError, match="gate result: fail"):
        R.promote(c, CFG, str(scored.version))
    assert _aliases(c, full.version) == {R.CHAMPION}                       # champion unchanged


def test_promote_moves_champion_and_rollback_moves_it_back(store):
    c, _, runs = store
    scored, full = _setup(c, runs)
    _gate(c, scored.version)
    old, new = R.promote(c, CFG, str(scored.version))
    assert str(old.version) == str(full.version) and str(new.version) == str(scored.version)
    assert _aliases(c, scored.version) == {R.CHAMPION}                     # challenger label removed
    assert _aliases(c, full.version) == set()
    assert new.tags["previous_champion"] == str(full.version)
    with pytest.raises(R.RegistryError, match="already the champion"):
        R.promote(c, CFG, str(scored.version))

    was, now = R.rollback(c, CFG)
    assert str(was.version) == str(scored.version) and str(now.version) == str(full.version)
    assert _aliases(c, full.version) == {R.CHAMPION} and _aliases(c, scored.version) == set()
    with pytest.raises(R.RegistryError, match="first champion"):          # nothing before the first one
        R.rollback(c, CFG)


def test_a_gate_on_an_old_holdout_cannot_be_promoted(store):
    c, _, runs = store
    scored, _ = _setup(c, runs)
    _gate(c, scored.version)
    c.set_model_version_tag(NAME, str(scored.version), "gate.holdout_version", "holdout-2024-08")
    with pytest.raises(R.RegistryError, match="run the gate again"):
        R.promote(c, CFG, str(scored.version))


def test_a_gate_on_data_that_has_since_changed_cannot_be_promoted(store, tmp_path):
    c, _, runs = store
    scored, _ = _setup(c, runs)
    _gate(c, scored.version)
    changed = tmp_path / "forecast_table.csv.gz"
    changed.write_bytes(R.DATA_FILE.read_bytes() + b"x")                  # same dates, other data
    with pytest.raises(R.RegistryError, match="holdout id"):
        R.promote(c, CFG, str(scored.version), data_file=changed)


def test_every_gate_result_records_the_versioned_holdout(store):
    c, _, runs = store
    scored, _ = _setup(c, runs)
    _gate(c, scored.version)
    tags = c.get_model_version(NAME, str(scored.version)).tags
    assert tags["gate.holdout_first_day_ist"] == "2024-09-02" and tags["gate.holdout_last_day_ist"] == "2024-09-29"
    assert tags["gate.holdout_version"] == CFG.holdout_version
    assert tags["gate.holdout_id"] == holdout_id(CFG, R.DATA_FILE) and tags["gate.delta"] == "0.02"
    assert tags["gate.report"].startswith("GATE PASS") and "edge_cases" in tags["gate.report"]


def test_rollback_is_one_alias_move(store):
    c, _, runs = store
    scored, full = _setup(c, runs)
    _gate(c, scored.version)
    R.promote(c, CFG, str(scored.version))
    versions_before = {str(v.version) for v in c.search_model_versions(f"name = '{NAME}'")}
    R.rollback(c, CFG)
    assert _aliases(c, full.version) == {R.CHAMPION}
    assert {str(v.version) for v in c.search_model_versions(f"name = '{NAME}'")} == versions_before   # nothing deleted


# ---------- the commands, end to end on real data ----------

def test_commands_setup_gate_promote_rollback(store, capsys):
    c, _, runs = store
    assert cli(["promote", "--version", "1"]) == 2                         # nothing registered yet
    assert cli(["setup"]) == 0
    out = capsys.readouterr().out
    assert "ONE-TIME SETUP" in out and "champion -> v2" in out
    assert cli(["setup"]) == 1                                             # refused the second time
    assert cli(["rollback"]) == 1                                          # first champion: refused
    # lstm-v1 never saw the holdout, so it can stand in for its own hold-back copy. It scores the same
    # as the champion's reference (lstm-v1's own 3.372%), so it is NOT better by delta: the gate fails.
    assert cli(["gate", "--version", "1", "--holdback", str(MODELS / "lstm-v1")]) == 1
    out = capsys.readouterr().out
    assert "GATE FAIL" in out and "[FAIL] vs_champion" in out
    for ok in ["beats_ridge", "edge_cases", "speed_budget", "size_budget", "recorded_in_mlflow"]:
        assert f"[ok] {ok}" in out, ok
    assert c.get_model_version(NAME, "1").tags["gate.result"] == "fail"
    assert cli(["promote", "--version", "1"]) == 1                         # refused: the gate failed
    _gate(c, 1)                                                            # a passing result, to try promote
    assert cli(["promote", "--version", "1"]) == 0 and _aliases(c, 1) == {R.CHAMPION}
    assert cli(["rollback"]) == 0 and _aliases(c, 2) == {R.CHAMPION}
    assert cli(["status"]) == 0


def test_the_gate_refuses_a_holdback_copy_that_saw_the_holdout(store):
    c, _, runs = store
    _setup(c, runs)
    assert cli(["gate", "--version", "1", "--holdback", str(MODELS / "lstm-v1-full")]) == 2


# ---------- the service ----------

def _app(uri, **env):
    s = Settings.from_env({"JWT_SECRET": SECRET, "FORECAST_ENV": "test", "MLFLOW_TRACKING_URI": uri, **env})
    return TestClient(create_app(s))


def _model_info(client):
    r = client.get("/model-info", headers={"Authorization": f"Bearer {create_token('t', 'operator', SECRET, 5)}"})
    assert r.status_code == 200, r.text
    return r.json()


def test_service_loads_the_champion_when_the_setting_is_on(store):
    c, uri, runs = store
    scored, full = _setup(c, runs)
    with _app(uri, FORECAST_MODEL_SOURCE="registry") as client:
        info = _model_info(client)
        assert info["model_source"] == "registry" and info["registered_model"] == NAME
        assert info["registry_alias"] == "champion" and info["registry_version"] == str(full.version)
        assert info["model_version"] == "lstm-v1-full"
        r = client.get("/api/v1/forecast/F06", headers={"Authorization": f"Bearer {create_token('t', 'operator', SECRET, 5)}"})
        assert r.status_code == 200 and r.json()["model_version"] == "lstm-v1-full"

    _gate(c, scored.version)
    R.promote(c, CFG, str(scored.version))
    with _app(uri, FORECAST_MODEL_SOURCE="registry") as client:            # restart: loads the new champion
        info = _model_info(client)
        assert info["registry_version"] == str(scored.version) and info["model_version"] == "lstm-v1"


def test_service_loads_the_folder_by_default(store):
    c, uri, runs = store
    _setup(c, runs)
    with _app(uri) as client:                                              # FORECAST_MODEL_SOURCE not set
        info = _model_info(client)
        assert info["model_source"] == "folder" and info["registry_version"] is None
        assert info["model_version"] == "lstm-v1-full"


def test_registry_on_without_a_champion_is_not_ready(store):
    _, uri, _ = store                                                      # nothing registered
    with _app(uri, FORECAST_MODEL_SOURCE="registry") as client:
        r = client.get("/ready", headers={"Authorization": f"Bearer {create_token('t', 'operator', SECRET, 5)}"})
        assert r.status_code == 503 and r.json()["checks"]["forecaster"].startswith("failed")
