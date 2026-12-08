"""MLflow model registry for the forecast model: one registered model, `gridsense-forecast`,
whose versions are the trained models, and two aliases:

    champion     the version the service uses (when FORECAST_MODEL_SOURCE=registry)
    challenger   a new version that is being checked by the gate

(Aliases, not the old "Staging/Production" stages, which MLflow has deprecated.)

Every version records where it came from, as version tags:
    model_version     our label, e.g. lstm-v1-full
    training_run_id   the MLflow run that trained and logged it
    git_commit        the code commit of that run (MLflow records it automatically)
    data_version      sha256 of data/processed/forecast/forecast_table.csv.gz at registration
    data_commit       the last git commit that changed that file

The release path: register -> gate -> promote (moves champion) -> restart the service -> check /ready.
Rollback moves champion back to the version it replaced. Nothing here deletes a version.
"""
import hashlib
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from app.core.settings import REPO_DIR
from app.registry.gate import Evidence, GateConfig, GateResult, holdout_id

CHAMPION, CHALLENGER = "champion", "challenger"
EXPERIMENT = "gridsense-forecast"
DATA_FILE = REPO_DIR / "data" / "processed" / "forecast" / "forecast_table.csv.gz"
FIRST_CHAMPION_NOTE = ("ONE-TIME SETUP, not gated: lstm-v1-full was trained on all data, so no unseen data is "
                       "left to score it on. Its reference WAPE on the holdout is lstm-v1's (same settings, "
                       "trained only up to 31 Mar 2024, so it never saw the holdout).")


class RegistryError(RuntimeError):
    """A registry action that must not happen (shown to the user as a clear message)."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def client(tracking_uri: str):
    import mlflow
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    return mlflow.MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)


def data_version(path: Path = DATA_FILE) -> str:
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    return f"{Path(path).name}@sha256:{h}"


def data_commit(path: Path = DATA_FILE) -> str:
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(path)], cwd=REPO_DIR,
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def find_run(c, run_name: str, experiment: str = EXPERIMENT):
    exp = c.get_experiment_by_name(experiment)
    if exp is None:
        raise RegistryError(f"MLflow experiment {experiment!r} not found")
    runs = c.search_runs([exp.experiment_id], f"attributes.run_name = '{run_name}'",
                         order_by=["attributes.start_time DESC"], max_results=1)
    if not runs:
        raise RegistryError(f"no MLflow run named {run_name!r} in {experiment!r}")
    return runs[0]


def _ensure_registered_model(c, name: str) -> None:
    from mlflow.exceptions import MlflowException
    try:
        c.get_registered_model(name)
    except MlflowException:
        c.create_registered_model(name, description="Day-ahead feeder load forecast (LSTM), GridSense. "
                                                    "Aliases: champion (in use), challenger (being gated).")


def by_alias(c, name: str, alias: str):
    """The version behind an alias, or None."""
    from mlflow.exceptions import MlflowException
    try:
        return c.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def register_run(c, cfg: GateConfig, run_id: str, role: str = ""):
    """Register the model logged by `run_id` (artifact folder `model/`) as a new version.
    Registering the same run twice returns the existing version (safe to retry)."""
    name = cfg.registered_model
    run = c.get_run(run_id)
    _ensure_registered_model(c, name)
    for mv in c.search_model_versions(f"name = '{name}'"):
        if mv.tags.get("training_run_id") == run_id:
            return mv
    label = run.data.tags.get("model_version") or run.data.tags.get("mlflow.runName") or run_id
    tags = {"model_version": label, "training_run_id": run_id,
            "git_commit": run.data.tags.get("mlflow.source.git.commit", ""),
            "data_version": data_version(), "data_commit": data_commit(), "registered_at": _now()}
    if role:
        tags["role"] = role
    return c.create_model_version(name, f"runs:/{run_id}/model", run_id=run_id, tags=tags,
                                  description=f"{label} (MLflow run {run_id})")


def setup_first_champion(c, cfg: GateConfig, scored_run_id: str, full_run_id: str, reference_wape: float):
    """ONE-TIME SETUP: register lstm-v1 (scored) and lstm-v1-full (production) and make lstm-v1-full
    the first champion WITHOUT the gate, because it cannot be scored (see FIRST_CHAMPION_NOTE).
    `reference_wape` is lstm-v1's WAPE on the gate's holdout: later challengers are compared to it."""
    current = by_alias(c, cfg.registered_model, CHAMPION)
    if current is not None:
        raise RegistryError(f"setup was already done: champion is version {current.version} "
                            f"({current.tags.get('model_version')}). Use promote or rollback instead.")
    scored = register_run(c, cfg, scored_run_id, role="scored: all reported accuracy comes from this version")
    full = register_run(c, cfg, full_run_id, role="production: trained on all data, cannot be scored")
    name = cfg.registered_model
    c.set_registered_model_alias(name, CHAMPION, str(full.version))
    for k, v in {"champion_reason": FIRST_CHAMPION_NOTE, "champion_reference_wape": f"{reference_wape:.4f}",
                 "champion_reference_holdout": cfg.holdout_version,
                 "champion_reference_from": f"version {scored.version} ({scored.tags.get('model_version')})",
                 "previous_champion": "", "promoted_at": _now()}.items():
        c.set_model_version_tag(name, str(full.version), k, v)
    return scored, c.get_model_version(name, str(full.version))


def champion_reference_wape(c, cfg: GateConfig, data_file: Path = DATA_FILE) -> float | None:
    """The champion's WAPE on the gate's holdout, or None when it has none for this holdout.
    A champion promoted by the gate also stores the holdout id; it must still match (same dates, same data).
    The first champion (one-time setup) predates holdout ids and is matched by the holdout label."""
    champ = by_alias(c, cfg.registered_model, CHAMPION)
    if champ is None or champ.tags.get("champion_reference_holdout") != cfg.holdout_version:
        return None
    stored_id = champ.tags.get("champion_reference_holdout_id")
    if stored_id and stored_id != holdout_id(cfg, data_file):
        return None
    try:
        return float(champ.tags["champion_reference_wape"])
    except (KeyError, ValueError):
        return None


def record_gate(c, cfg: GateConfig, version: str, evidence: Evidence, result: GateResult) -> None:
    """Store the gate result on the version and point the challenger alias at it."""
    name = cfg.registered_model
    tags = {"gate.result": "pass" if result.passed else "fail",
            "gate.reasons": "; ".join(result.reasons)[:4900] or "none",
            "gate.holdout_version": str(evidence.holdout_version),
            "gate.holdout_id": str(evidence.holdout_id or ""),
            "gate.holdout_first_day_ist": cfg.holdout_first_day_ist,
            "gate.holdout_last_day_ist": cfg.holdout_last_day_ist,
            "gate.delta": f"{cfg.delta:g}",
            "gate.holdout_wape": f"{evidence.holdout_wape:.4f}" if evidence.holdout_wape is not None else "",
            "gate.ridge_wape": f"{evidence.ridge_wape:.4f}" if evidence.ridge_wape is not None else "",
            "gate.champion_wape": f"{evidence.champion_wape:.4f}" if evidence.champion_wape is not None else "",
            "gate.inference_ms": f"{evidence.inference_ms:.2f}", "gate.model_bytes": str(evidence.model_bytes),
            "gate.checked_at": _now(),
            "gate.report": result.report()[:4900]}         # every check and its detail, to replay the decision
    for k, v in tags.items():
        c.set_model_version_tag(name, str(version), k, v)
    c.set_registered_model_alias(name, CHALLENGER, str(version))


def promote(c, cfg: GateConfig, version: str, data_file: Path = DATA_FILE):
    """Move champion to `version`. Only a version that passed the gate on the current holdout
    (same label, same dates and same data: the holdout id must match). One alias move.
    Returns (previous champion or None, new champion)."""
    name, version = cfg.registered_model, str(version)
    mv = c.get_model_version(name, version)
    if mv.tags.get("gate.result") != "pass":
        raise RegistryError(f"version {version} has not passed the gate "
                            f"(gate result: {mv.tags.get('gate.result', 'not run')}); run the gate first")
    if mv.tags.get("gate.holdout_version") != cfg.holdout_version:
        raise RegistryError(f"version {version} was gated on {mv.tags.get('gate.holdout_version')!r}, "
                            f"but gate.toml now uses {cfg.holdout_version!r}; run the gate again")
    current_id = holdout_id(cfg, data_file)
    if mv.tags.get("gate.holdout_id") != current_id:
        raise RegistryError(f"version {version} was gated on holdout id {mv.tags.get('gate.holdout_id')!r}, "
                            f"but the holdout dates or data now give {current_id!r}; run the gate again")
    old = by_alias(c, name, CHAMPION)
    if old is not None and str(old.version) == version:
        raise RegistryError(f"version {version} is already the champion")
    c.set_registered_model_alias(name, CHAMPION, version)
    for k, v in {"previous_champion": str(old.version) if old else "", "promoted_at": _now(),
                 "champion_reason": "passed the gate",
                 "champion_reference_wape": mv.tags.get("gate.holdout_wape", ""),
                 "champion_reference_holdout": cfg.holdout_version,
                 "champion_reference_holdout_id": current_id}.items():
        c.set_model_version_tag(name, version, k, v)
    challenger = by_alias(c, name, CHALLENGER)
    if challenger is not None and str(challenger.version) == version:
        c.delete_registered_model_alias(name, CHALLENGER)
    return old, c.get_model_version(name, version)


def rollback(c, cfg: GateConfig):
    """One step: move the champion alias back to the version the current champion replaced.
    Nothing is retrained or deleted. Returns (from, to)."""
    name = cfg.registered_model
    current = by_alias(c, name, CHAMPION)
    if current is None:
        raise RegistryError("there is no champion to roll back")
    previous = current.tags.get("previous_champion", "")
    if not previous:
        raise RegistryError(f"version {current.version} ({current.tags.get('model_version')}) was the first "
                            "champion; there is no earlier version to roll back to")
    c.set_registered_model_alias(name, CHAMPION, previous)
    c.set_model_version_tag(name, str(current.version), "rolled_back_at", _now())
    return current, c.get_model_version(name, previous)


def download(c, cfg: GateConfig, version: str | None = None, alias: str | None = None,
             dst: Path | None = None) -> tuple[Path, object]:
    """Download a version's model folder (model.pt, config.json, scaler.json). Returns (folder, version)."""
    import mlflow
    name = cfg.registered_model
    mv = by_alias(c, name, alias) if alias else c.get_model_version(name, str(version))
    if mv is None:
        raise RegistryError(f"{name} has no version with alias {alias!r}")
    dst = Path(dst or tempfile.mkdtemp(prefix=f"{name}-v{mv.version}-"))
    # client() set the tracking and registry URI, so "models:/" resolves in the same store
    folder = Path(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{mv.version}", dst_path=str(dst)))
    if not (folder / "model.pt").exists():
        raise RegistryError(f"version {mv.version} has no model.pt in its artifacts")
    return folder, mv


def load_champion(settings, cfg: GateConfig | None = None):
    """For the service: the champion's model, settings, scaler and where it came from."""
    from predict import load_model                                  # src/
    cfg = cfg or GateConfig.load()
    c = client(settings.mlflow_tracking_uri)
    folder, mv = download(c, cfg, alias=CHAMPION)
    model, model_cfg, scaler = load_model(folder.name, folder.parent)
    info = {"model_source": "registry", "registered_model": cfg.registered_model,
            "registry_version": str(mv.version), "registry_alias": CHAMPION}
    return model, model_cfg, scaler, info
