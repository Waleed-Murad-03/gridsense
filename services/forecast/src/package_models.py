"""Package the two versions of the chosen LSTM, with clear labels.

  lstm-v1       The model scored in all reports. A copy of the chosen run
                lstm_h64_l1_stride6 (trained on 2 Jan 2023 - 31 Mar 2024, best epoch 36
                by early stopping on validation). ALL reported accuracy comes from this one.
  lstm-v1-full  The production model. Same settings, no tuning, trained on ALL data
                (targets 2 Jan 2023 - 29 Sep 2024) for the same fixed 36 epochs used in the
                rolling-origin evaluation. It has seen every day we have, so there is NO
                unseen data left to score it on.

Both keep the scaler fitted on the training period (2 Jan 2023 - 31 Mar 2024), so the
inputs mean exactly the same thing for both versions. Refitting it would be a change
we have not evaluated.

Usage (from services/forecast, with the venv active):
    python src/package_models.py --v1      # seconds: copy + label + MLflow
    python src/package_models.py --full    # about 20-25 min on this laptop (CPU)

Saved outside git in services/forecast/models/<version>/: model.pt, config.json,
scaler.json (and history.csv for the full model). Both are logged to MLflow as runs
named after the version.
"""
import argparse
import json
import shutil
import time

import pandas as pd
import torch

from evaluation import EXPERIMENT, MLFLOW_ARTIFACTS, MLFLOW_DB, RESULTS
from prepare_windows import LOOKBACK, HORIZON, load_scaled_table, make_windows
from rolling_origin import CHOSEN, FIXED_EPOCHS, train_lstm
from split_config import SPLITS

from train import MODELS

V1, V1_FULL = "lstm-v1", "lstm-v1-full"
FULL_FIRST, FULL_LAST = SPLITS["train"][0], SPLITS["test"][1]      # 2023-01-02 .. 2024-09-29 (IST)
SETTINGS = ["cell", "hidden", "layers", "dropout", "emb", "lr", "batch", "clip", "stride", "seed"]


def _mlflow():
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=MLFLOW_ARTIFACTS.as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def _reported_scores():
    t = pd.read_csv(RESULTS / "overall.csv")
    t = t[t.model == "lstm_final"].set_index("split")
    return {f"{s}_{m}": float(t.loc[s, m]) for s in ["validation", "test"] for m in ["wape", "mae_kw", "rmse_kw"]}


def package_v1():
    src, out = MODELS / CHOSEN, MODELS / V1
    base = json.loads((src / "config.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "model.pt", out / "model.pt")
    shutil.copy(src / "scaler.json", out / "scaler.json")
    shutil.copy(src / "history.csv", out / "history.csv")
    scores = _reported_scores()
    cfg = {"model_version": V1, "based_on_run": CHOSEN, **{k: base[k] for k in SETTINGS},
           "n_parameters": base["n_parameters"], "train_windows": base["train_windows"],
           "trained_on_ist": list(SPLITS["train"]), "epochs": "early stopping on validation, best epoch 36",
           "lookback_hours": LOOKBACK, "horizon_hours": HORIZON,
           "forecast_origins_ist": [0, 6, 12, 18],
           "scored": "yes: validation and test (reports/lstm_results.md, reports/rolling_origin.md)",
           "scores": scores}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    mlflow = _mlflow()
    with mlflow.start_run(run_name=V1):
        mlflow.set_tags({"model_version": V1, "model_family": "deep", "role": "reported accuracy"})
        mlflow.log_params({k: v for k, v in cfg.items() if k not in ("scores", "forecast_origins_ist")})
        mlflow.log_metrics(scores)
        mlflow.log_artifacts(str(out), artifact_path="model")
    print(f"[{V1}] saved to {out}  (test WAPE {scores['test_wape']:.2f}%)")


def train_full():
    t_all = time.time()
    df, scaler = load_scaled_table()
    base = json.loads((MODELS / CHOSEN / "config.json").read_text())
    w = make_windows(df, scaler, FULL_FIRST, FULL_LAST, base["stride"])
    first, last = pd.to_datetime(w["target_start"], utc=True).min(), pd.to_datetime(w["target_start"], utc=True).max()
    print(f"[{V1_FULL}] {len(w['y']):,} training windows (every {base['stride']} h), first target "
          f"{first.tz_convert('Asia/Kolkata')}, last window start {last.tz_convert('Asia/Kolkata')} IST; "
          f"training {FIXED_EPOCHS} epochs ...", flush=True)
    last_target = last + pd.Timedelta(hours=HORIZON - 1)
    assert last_target.tz_convert("Asia/Kolkata").strftime("%Y-%m-%d") <= FULL_LAST

    t0 = time.time()
    model, losses = train_lstm(w, base)
    minutes = (time.time() - t0) / 60

    out = MODELS / V1_FULL
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "scaler.json").write_text(json.dumps(scaler, indent=2))
    pd.DataFrame({"epoch": range(1, len(losses) + 1), "train_loss": losses}).to_csv(out / "history.csv", index=False)
    cfg = {"model_version": V1_FULL, "based_on_run": CHOSEN, **{k: base[k] for k in SETTINGS},
           "n_parameters": sum(p.numel() for p in model.parameters()), "train_windows": len(w["y"]),
           "trained_on_ist": [FULL_FIRST, FULL_LAST], "epochs": FIXED_EPOCHS,
           "lookback_hours": LOOKBACK, "horizon_hours": HORIZON,
           "forecast_origins_ist": [0, 6, 12, 18],
           "scored": "no: trained on all data, so no unseen data is left. Reported accuracy is lstm-v1's.",
           "train_minutes": round(minutes, 1)}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    mlflow = _mlflow()
    with mlflow.start_run(run_name=V1_FULL):
        mlflow.set_tags({"model_version": V1_FULL, "model_family": "deep", "role": "production",
                         "scored_on": "none (no unseen data); see lstm-v1 for accuracy"})
        mlflow.log_params({k: v for k, v in cfg.items() if k != "forecast_origins_ist"})
        for i, l in enumerate(losses, 1):
            mlflow.log_metric("train_loss", l, step=i)
        mlflow.log_metrics({"train_minutes": minutes, "final_train_loss": losses[-1]})
        mlflow.log_artifacts(str(out), artifact_path="model")
    print(f"[{V1_FULL}] saved to {out}  train {minutes:.1f} min (total {(time.time() - t_all) / 60:.1f} min), "
          f"final train loss {losses[-1]:.5f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--v1", action="store_true")
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    if a.v1:
        package_v1()
    if a.full:
        train_full()
