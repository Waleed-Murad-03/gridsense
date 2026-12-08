"""Collect the gate's evidence for a challenger, with the same windows, scoring and Ridge as the reports.

The holdout (gate.toml) is the last 4 full weeks. A challenger is usually trained on ALL data,
holdout included, so it cannot be scored there. Instead a HOLD-BACK copy is trained with the
challenger's exact settings on data that stops the day before the holdout, and that copy is scored
(MODEL_CARD.md section 12). Ridge is trained on the same data and scored on the same holdout.

The sanity checks (24 values, none missing or negative, also on the edge-case days in gate.toml),
speed and size are measured on the challenger itself, because that is the model that would be served.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app.registry.gate import Evidence, GateConfig, holdout_id

SETTINGS = ["cell", "hidden", "layers", "dropout", "emb", "lr", "batch", "clip", "stride", "seed"]


def holdout_windows(cfg: GateConfig, stride: int = 24) -> dict:
    """Training windows strictly before the holdout and the holdout's own windows (00:00 India time)."""
    from prepare_windows import load_scaled_table, make_windows      # src/
    from split_config import SPLITS
    first, last = cfg.holdout_first_day_ist, cfg.holdout_last_day_ist
    last_train_day = (pd.Timestamp(first) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    df, scaler = load_scaled_table()
    train = make_windows(df, scaler, SPLITS["train"][0], last_train_day, stride)
    train_daily = train if stride == 24 else make_windows(df, scaler, SPLITS["train"][0], last_train_day, 24)
    holdout = make_windows(df, scaler, first, last, 24)
    # No leak: every training target hour ends before 00:00 India time of the holdout's first day.
    cut = pd.Timestamp(first, tz="Asia/Kolkata").tz_convert("UTC")
    for w in (train, train_daily):
        assert pd.to_datetime(w["target_start"], utc=True).max() + pd.Timedelta(hours=23) < cut
    assert pd.to_datetime(holdout["target_start"], utc=True).min() == cut
    return {"train": train, "train_daily": train_daily, "holdout": holdout, "scaler": scaler, "table": df,
            "last_train_day": last_train_day}


def edge_case_windows(cfg: GateConfig, data: dict) -> dict:
    """The real windows of each edge case in gate.toml (only feeders with a complete window that day)."""
    from prepare_windows import FEEDERS, make_windows
    out = {}
    for case in cfg.edge_cases:
        w = make_windows(data["table"], data["scaler"], case.day_ist, case.day_ist, 24)
        if case.feeders:
            keep = np.isin(np.array(FEEDERS)[w["feeder_idx"]], case.feeders)
            n = len(w["y"])
            w = {k: (v[keep] if hasattr(v, "__len__") and len(v) == n else v) for k, v in w.items()}
        out[case.name] = w
    return out


def edge_case_predictions_kw(model, cfg: GateConfig, data: dict) -> dict[str, np.ndarray]:
    """The model's forecasts in kW on each edge case (empty array when the day has no window)."""
    out = {}
    for name, w in edge_case_windows(cfg, data).items():
        out[name] = (predictions(model, w) * w["rated_kw"][:, None]) if len(w["y"]) else np.empty((0, 24))
    return out


def predictions(model, w) -> np.ndarray:
    from train import predict, to_tensors
    return predict(model, to_tensors(w)).numpy()


def wape(w, pred_scaled) -> float:
    from evaluation import score
    return float(score(w, pred_scaled)["overall"]["wape"])


def ridge_wape(data: dict) -> float:
    from baselines import ridge_features
    from rolling_origin import fit_ridge
    ridge = fit_ridge(data["train_daily"])
    return wape(data["holdout"], ridge.predict(ridge_features(data["holdout"])[0]).reshape(-1, 24))


def inference_ms(model, w, repeats: int = 50) -> float:
    """Median model-only time for one forecast of all 12 feeders x 24 h (as reports/rolling_origin.md e)."""
    from train import to_tensors
    first_day = w["target_start"] == w["target_start"][0]
    one = to_tensors({k: v[first_day] for k, v in w.items() if len(v) == len(first_day)})
    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(5):
            model(one[0], one[1], one[2])                               # warm-up
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(one[0], one[1], one[2])
            times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000)


def score_on_holdout(model, cfg: GateConfig, data: dict | None = None) -> float:
    """WAPE of a model that never saw the holdout (e.g. lstm-v1 for the one-time setup)."""
    data = data or holdout_windows(cfg)
    return wape(data["holdout"], predictions(model, data["holdout"]))


def train_holdback(challenger_cfg: dict, cfg: GateConfig, out: Path) -> Path:
    """Train the hold-back copy: the challenger's settings, data up to the day before the holdout,
    the same fixed 36 epochs as lstm-v1-full. About 15-20 min on a laptop CPU."""
    from rolling_origin import FIXED_EPOCHS, train_lstm
    data = holdout_windows(cfg, stride=int(challenger_cfg["stride"]))
    model, losses = train_lstm(data["train"], challenger_cfg)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "scaler.json").write_text(json.dumps(data["scaler"], indent=2))
    hb = {**{k: challenger_cfg[k] for k in SETTINGS}, "model_version": f"{challenger_cfg['model_version']}-holdback",
          "holdback_for": challenger_cfg["model_version"], "holdout_version": cfg.holdout_version,
          "trained_on_ist": [challenger_cfg.get("trained_on_ist", ["2023-01-02"])[0], data["last_train_day"]],
          "epochs": FIXED_EPOCHS, "train_windows": len(data["train"]["y"]), "final_train_loss": losses[-1],
          "lookback_hours": challenger_cfg["lookback_hours"], "horizon_hours": challenger_cfg["horizon_hours"],
          "forecast_origins_ist": challenger_cfg["forecast_origins_ist"], "n_parameters": challenger_cfg["n_parameters"],
          "based_on_run": challenger_cfg.get("based_on_run", "")}
    (out / "config.json").write_text(json.dumps(hb, indent=2))
    return out


def collect_evidence(challenger_dir: Path, holdback_dir: Path, version_tags: dict, champion_wape: float | None,
                     cfg: GateConfig, data_file: Path | None = None) -> Evidence:
    """Score the hold-back copy and Ridge on the holdout; check, time and size the challenger."""
    from predict import load_model
    challenger_dir, holdback_dir = Path(challenger_dir), Path(holdback_dir)
    challenger, ch_cfg, _ = load_model(challenger_dir.name, challenger_dir.parent)
    holdback, hb_cfg, _ = load_model(holdback_dir.name, holdback_dir.parent)
    different = [k for k in SETTINGS if hb_cfg.get(k) != ch_cfg.get(k)]
    if different:
        raise ValueError(f"the hold-back copy has different settings from the challenger: {different}")
    if hb_cfg.get("trained_on_ist", [None, "9999"])[1] >= cfg.holdout_first_day_ist:
        raise ValueError(f"the hold-back copy was trained up to {hb_cfg.get('trained_on_ist')}, "
                         f"which reaches the holdout ({cfg.holdout_first_day_ist}); it would be scored on seen data")
    from app.registry.registry import DATA_FILE
    data = holdout_windows(cfg)
    ev = data["holdout"]
    return Evidence(holdout_version=cfg.holdout_version,
                    holdout_id=holdout_id(cfg, data_file or DATA_FILE),
                    holdout_wape=wape(ev, predictions(holdback, ev)),
                    ridge_wape=ridge_wape(data),
                    champion_wape=champion_wape,
                    predictions_kw=predictions(challenger, ev) * ev["rated_kw"][:, None],
                    inference_ms=inference_ms(challenger, ev),
                    model_bytes=(challenger_dir / "model.pt").stat().st_size,
                    training_run_id=version_tags.get("training_run_id"),
                    data_version=version_tags.get("data_version"),
                    git_commit=version_tags.get("git_commit"),
                    edge_case_predictions_kw=edge_case_predictions_kw(challenger, cfg, data))
