"""Model registry commands. Run from services/forecast with the venv active:

    python -m app.registry status                                  # versions, aliases, gate results
    python -m app.registry setup                                   # ONE-TIME: register lstm-v1 + lstm-v1-full,
                                                                   #   lstm-v1-full becomes the first champion
    python -m app.registry register --run-name <mlflow run>        # a new challenger version
    python -m app.registry train-holdback --version N --out DIR    # hold-back copy for the gate (~20 min)
    python -m app.registry gate --version N --holdback DIR         # pass/fail with reasons
    python -m app.registry promote --version N                     # champion -> N (only if the gate passed)
    python -m app.registry rollback                                # champion -> the version it replaced

MLflow store: MLFLOW_TRACKING_URI (default: services/forecast/mlflow.db). Gate numbers: gate.toml.
Exit status: 0 = done (gate: passed), 1 = refused or gate failed, 2 = could not run.
"""
import argparse
import sys
from pathlib import Path

from app.core.settings import Settings
from app.registry import registry as R
from app.registry.gate import GateConfig, check_gate


def _settings() -> Settings:
    from dotenv import load_dotenv
    if Path(".env").exists():
        load_dotenv(".env")                    # the same file uvicorn reads; values are never printed
    return Settings.from_env()


def cmd_status(c, cfg, a):
    name = cfg.registered_model
    versions = sorted(c.search_model_versions(f"name = '{name}'"), key=lambda v: int(v.version))
    if not versions:
        print(f"{name}: no versions yet (run: python -m app.registry setup)")
        return 0
    print(f"{name} @ {a.tracking_uri_shown}")
    for v in versions:
        aliases = ",".join(c.get_model_version(name, v.version).aliases) or "-"
        t = v.tags
        print(f"  v{v.version:<3} {t.get('model_version', '?'):<16} aliases={aliases:<20} "
              f"gate={t.get('gate.result', '-'):<5} run={t.get('training_run_id', '')[:8]} "
              f"commit={t.get('git_commit', '')[:8]} data={t.get('data_version', '')[-16:]}")
        if "champion" in aliases and t.get("champion_reason"):
            print(f"       champion because: {t['champion_reason']}")
    return 0


def cmd_setup(c, cfg, a):
    from predict import load_model
    from app.registry.evaluate import score_on_holdout
    scored, full = R.find_run(c, "lstm-v1"), R.find_run(c, "lstm-v1-full")
    if R.by_alias(c, cfg.registered_model, R.CHAMPION) is not None:
        raise R.RegistryError("setup was already done; use status, promote or rollback")
    # Register lstm-v1 first (safe to repeat), then score exactly that registered version.
    v1 = R.register_run(c, cfg, scored.info.run_id, role="scored: all reported accuracy comes from this version")
    folder, _ = R.download(c, cfg, version=v1.version)
    print(f"scoring v{v1.version} (lstm-v1) on {cfg.holdout_version}: the reference for the first champion ...",
          flush=True)
    model, _, _ = load_model(folder.name, folder.parent)
    reference = score_on_holdout(model, cfg)
    v1, vfull = R.setup_first_champion(c, cfg, scored.info.run_id, full.info.run_id, reference)
    print(f"registered v{v1.version} = lstm-v1 (scored) and v{vfull.version} = lstm-v1-full")
    print(f"champion -> v{vfull.version} (ONE-TIME SETUP, not gated: it cannot be scored)")
    print(f"reference WAPE on {cfg.holdout_version}: {reference:.3f}% (lstm-v1)")
    return 0


def cmd_register(c, cfg, a):
    run = c.get_run(a.run_id) if a.run_id else R.find_run(c, a.run_name)
    mv = R.register_run(c, cfg, run.info.run_id, role="challenger")
    print(f"registered v{mv.version} ({mv.tags.get('model_version')}) from run {run.info.run_id}")
    print(f"next: python -m app.registry train-holdback --version {mv.version} --out models/holdback-v{mv.version}")
    return 0


def cmd_train_holdback(c, cfg, a):
    import json
    from app.registry.evaluate import train_holdback
    folder, mv = R.download(c, cfg, version=a.version)
    ch_cfg = json.loads((folder / "config.json").read_text())
    print(f"training the hold-back copy of v{mv.version} ({ch_cfg['model_version']}) on data up to the day "
          f"before {cfg.holdout_first_day_ist} (about 15-20 min) ...", flush=True)
    out = train_holdback(ch_cfg, cfg, Path(a.out))
    print(f"saved to {out}\nnext: python -m app.registry gate --version {mv.version} --holdback {out}")
    return 0


def cmd_gate(c, cfg, a):
    from app.registry.evaluate import collect_evidence
    folder, mv = R.download(c, cfg, version=a.version)
    evidence = collect_evidence(folder, Path(a.holdback), mv.tags, R.champion_reference_wape(c, cfg), cfg)
    result = check_gate(evidence, cfg)
    R.record_gate(c, cfg, mv.version, evidence, result)
    print(f"v{mv.version} ({mv.tags.get('model_version')}) on {cfg.holdout_first_day_ist} to "
          f"{cfg.holdout_last_day_ist} (holdout id {evidence.holdout_id}), delta {cfg.delta:g}")
    print(result.report())
    print(f"challenger -> v{mv.version}; gate result saved on the version")
    return 0 if result.passed else 1


def cmd_promote(c, cfg, a):
    old, new = R.promote(c, cfg, a.version)
    print(f"champion: v{old.version if old else '-'} -> v{new.version} ({new.tags.get('model_version')})")
    print("next: restart the service (FORECAST_MODEL_SOURCE=registry) and check /ready and /model-info")
    return 0


def cmd_rollback(c, cfg, a):
    old, new = R.rollback(c, cfg)
    print(f"champion rolled back: v{old.version} ({old.tags.get('model_version')}) -> "
          f"v{new.version} ({new.tags.get('model_version')})")
    print("next: restart the service and check /ready and /model-info")
    return 0


COMMANDS = {"status": cmd_status, "setup": cmd_setup, "register": cmd_register,
            "train-holdback": cmd_train_holdback, "gate": cmd_gate, "promote": cmd_promote, "rollback": cmd_rollback}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.registry", description="Forecast model registry.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("setup", help="ONE-TIME: register lstm-v1 and lstm-v1-full; lstm-v1-full becomes champion")
    r = sub.add_parser("register")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-name")
    g.add_argument("--run-id")
    t = sub.add_parser("train-holdback")
    t.add_argument("--version", required=True)
    t.add_argument("--out", required=True)
    gt = sub.add_parser("gate")
    gt.add_argument("--version", required=True)
    gt.add_argument("--holdback", required=True)
    pr = sub.add_parser("promote")
    pr.add_argument("--version", required=True)
    sub.add_parser("rollback")
    a = p.parse_args(argv)
    try:
        settings, cfg = _settings(), GateConfig.load()
        a.tracking_uri_shown = settings.mlflow_tracking_uri.split("://")[0] + "://..."
        c = R.client(settings.mlflow_tracking_uri)
        return COMMANDS[a.command](c, cfg, a)
    except R.RegistryError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 - report and stop with status 2
        print(f"could not run: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
