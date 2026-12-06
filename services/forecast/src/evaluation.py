"""Shared scoring for every forecast model (baselines now, the LSTM later).

Every model is scored the same way, so results are comparable:
  - the same windows (data/processed/forecast/windows/*.npz)
  - predictions and actuals converted to kW (scaled load x rated_kw)
  - outage target hours excluded with y_mask; estimated hours kept
  - WAPE (headline), MAE and RMSE in kW, pooled over all feeders and hours
  - breakdowns: WAPE per feeder, per hour of day (IST), holiday vs non-holiday days

Results are logged to MLflow (local, in services/forecast/mlflow.db, not committed)
and saved as tables in services/forecast/reports/results/.
"""
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
WINDOWS = REPO / "data" / "processed" / "forecast" / "windows"
SERVICE = Path(__file__).resolve().parents[1]
RESULTS = SERVICE / "reports" / "results"
MLFLOW_DB = SERVICE / "mlflow.db"
MLFLOW_ARTIFACTS = SERVICE / "mlruns"
EXPERIMENT = "gridsense-forecast"
FEEDERS = [f"F{i:02d}" for i in range(1, 13)]
SPLITS = ["validation", "test"]


def load_windows(split):
    """Load one split's windows as a dict of arrays (no pickle)."""
    with np.load(WINDOWS / f"{split}.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _long_table(w, pred_scaled):
    """One row per (window, target hour) with actual and predicted kW."""
    n, h = w["y"].shape
    hol_idx = list(w["future_features"]).index("is_holiday")
    return pd.DataFrame({
        "feeder_id": np.repeat(np.array(FEEDERS)[w["feeder_idx"]], h),
        "hour_ist": np.tile(np.arange(h), n),          # windows start at 00:00 IST
        "is_holiday": w["X_future"][:, :, hol_idx].reshape(-1) > 0,
        "actual_kw": (w["y"] * w["rated_kw"][:, None]).reshape(-1),
        "pred_kw": (pred_scaled * w["rated_kw"][:, None]).reshape(-1),
        "use": w["y_mask"].reshape(-1),
    })


def _metrics(t):
    err = t["pred_kw"] - t["actual_kw"]
    return {"wape": float(err.abs().sum() / t["actual_kw"].abs().sum() * 100),
            "mae_kw": float(err.abs().mean()),
            "rmse_kw": float(np.sqrt((err ** 2).mean())),
            "hours": int(len(t))}


def score(w, pred_scaled):
    """Score predictions (same shape as y, in scaled units) on one split's windows."""
    assert pred_scaled.shape == w["y"].shape, "prediction shape must match y"
    t = _long_table(w, pred_scaled)
    t = t[t["use"]]                                     # drop outage target hours
    assert t["pred_kw"].notna().all(), "predictions contain empty values"
    overall = _metrics(t)
    overall["masked_outage_hours"] = int((~w["y_mask"]).sum())
    wape = lambda g: g["pred_kw"].sub(g["actual_kw"]).abs().sum() / g["actual_kw"].abs().sum() * 100
    by_feeder = t.groupby("feeder_id").apply(wape, include_groups=False).rename("wape")
    by_hour = t.groupby("hour_ist").apply(wape, include_groups=False).rename("wape")
    by_holiday = t.groupby("is_holiday").apply(wape, include_groups=False).rename("wape")
    by_holiday.index = by_holiday.index.map({True: "holiday", False: "non_holiday"})
    holiday_days = int(t.loc[t["is_holiday"]].shape[0] // 24 // 12) if t["is_holiday"].any() else 0
    return {"overall": overall, "by_feeder": by_feeder, "by_hour": by_hour,
            "by_holiday": by_holiday, "holiday_days": holiday_days}


def save_results(model, results):
    """Replace this model's rows in the shared result tables (one table per breakdown)."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    tables = {
        "overall": pd.DataFrame([{"model": model, "split": s, **r["overall"]} for s, r in results.items()]),
        "by_feeder": pd.concat([r["by_feeder"].rename_axis("feeder_id").reset_index().assign(model=model, split=s)
                                for s, r in results.items()]),
        "by_hour": pd.concat([r["by_hour"].rename_axis("hour_ist").reset_index().assign(model=model, split=s)
                              for s, r in results.items()]),
        "by_holiday": pd.concat([r["by_holiday"].rename_axis("day_type").reset_index().assign(model=model, split=s)
                                 for s, r in results.items()]),
    }
    for name, new in tables.items():
        path = RESULTS / f"{name}.csv"
        cols = ["model", "split"] + [c for c in new.columns if c not in ("model", "split")]
        table = new[cols]
        if path.exists():
            old = pd.read_csv(path)
            table = pd.concat([old[old["model"] != model], table], ignore_index=True)
        table.round(4).to_csv(path, index=False)


def log_mlflow(model, params, results, artifacts=None):
    """Log settings and scores of one run to the local MLflow store."""
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=MLFLOW_ARTIFACTS.as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=model):
        mlflow.set_tag("model_family", "baseline" if model.startswith("baseline") else "model")
        mlflow.log_params({"model": model, **params})
        for split, r in results.items():
            for k, v in r["overall"].items():
                mlflow.log_metric(f"{split}_{k}", v)
            for f, v in r["by_feeder"].items():
                mlflow.log_metric(f"{split}_wape_{f}", float(v))
            for d, v in r["by_holiday"].items():
                mlflow.log_metric(f"{split}_wape_{d}", float(v))
        for path in artifacts or []:
            mlflow.log_artifact(str(path))


def report(model, params, preds):
    """Score a model on validation and test, save tables, log to MLflow, print a summary.

    preds: {"validation": array, "test": array}, each shaped like that split's y.
    """
    results = {s: score(load_windows(s), preds[s]) for s in SPLITS}
    save_results(model, results)
    log_mlflow(model, params, results)
    for s, r in results.items():
        o = r["overall"]
        print(f"{model:<22} {s:<10} WAPE {o['wape']:6.2f}%  MAE {o['mae_kw']:6.2f} kW  "
              f"RMSE {o['rmse_kw']:6.2f} kW  (holiday WAPE {r['by_holiday'].get('holiday', np.nan):.2f}%)")
    return results
