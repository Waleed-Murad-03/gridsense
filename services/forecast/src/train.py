"""Train one LSTM/GRU experiment. Scores VALIDATION only (test is scored once, later,
for the chosen model, by src/evaluate_model.py).

Usage (from services/forecast, with the venv active):
    python src/train.py --name lstm_h64 --cell lstm --hidden 64 --layers 1 --dropout 0.1 --lr 1e-3

Training discipline: fixed seeds, gradient clipping, early stopping on validation
loss (the best epoch's weights are kept). Loss = mean absolute error on scaled load,
weighted by rated_kw (so it matches WAPE in kW), with outage target hours masked out.

--stride N builds extra TRAINING windows starting every N hours (default 24 = the
saved midnight windows). Validation always uses the saved midnight windows.

The model is saved outside git in services/forecast/models/<name>/ and logged to MLflow.
"""
import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation import EXPERIMENT, MLFLOW_ARTIFACTS, MLFLOW_DB, RESULTS, load_windows, score
from model import Seq2SeqForecaster

SERVICE = Path(__file__).resolve().parents[1]
MODELS = SERVICE / "models"
SCALER = Path(__file__).resolve().parents[3] / "data" / "processed" / "forecast" / "scaler.json"
torch.set_num_threads(4)


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def stride_train_windows(stride):
    """Training windows starting every `stride` hours (targets inside the train period)."""
    from prepare_windows import (DATA_START, FEEDERS, FUTURE_FEATURES, HORIZON, LOOKBACK,
                                 PAST_FEATURES, TABLE, apply_scaler)
    from split_config import SPLITS
    scaler = json.loads(SCALER.read_text())
    df = apply_scaler(pd.read_csv(TABLE, parse_dates=["ts_start"]), scaler)
    first = (pd.Timestamp(SPLITS["train"][0]) - DATA_START).days * 24       # 00:00 of 2 Jan 2023
    end = (pd.Timestamp(SPLITS["train"][1]) - DATA_START).days * 24 + 24    # after 23:00 of 31 Mar 2024
    out = {k: [] for k in ["X_past", "X_future", "feeder_idx", "y", "y_mask", "rated_kw"]}
    for f in FEEDERS:
        g = df[df.feeder_id == f].sort_values("ts_start")
        past, fut = g[PAST_FEATURES].to_numpy(np.float32), g[FUTURE_FEATURES].to_numpy(np.float32)
        load, outage = g["load_scaled"].to_numpy(np.float32), g["is_outage"].to_numpy() > 0
        for pos in range(first, end - HORIZON + 1, stride):
            if pos < LOOKBACK or np.isnan(load[pos - LOOKBACK:pos + HORIZON]).any():
                continue
            out["X_past"].append(past[pos - LOOKBACK:pos])
            out["X_future"].append(fut[pos:pos + HORIZON])
            out["feeder_idx"].append(scaler["feeder_index"][f])
            out["y"].append(load[pos:pos + HORIZON])
            out["y_mask"].append(~outage[pos:pos + HORIZON])
            out["rated_kw"].append(scaler["load"]["rated_kw"][f])
    return {k: np.stack(v) if k in ("X_past", "X_future", "y", "y_mask") else np.array(v)
            for k, v in out.items()}


def to_tensors(w):
    return (torch.tensor(w["X_past"], dtype=torch.float32),
            torch.tensor(w["X_future"], dtype=torch.float32),
            torch.tensor(w["feeder_idx"], dtype=torch.long),
            torch.tensor(w["y"], dtype=torch.float32),
            torch.tensor(w["y_mask"], dtype=torch.float32),
            torch.tensor(w["rated_kw"], dtype=torch.float32))


def masked_weighted_l1(pred, y, mask, rated, mean_rated):
    """Mean absolute error in rated_kw-weighted scaled units, outage hours left out."""
    w = mask * (rated / mean_rated)[:, None]
    return (w * (pred - y).abs()).sum() / w.sum()


def predict(model, t, batch=512):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(t[0][i:i + batch], t[1][i:i + batch], t[2][i:i + batch])
                          for i in range(0, len(t[0]), batch)])


def save_curve(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(h.epoch, h.train_loss, color="#257de0", lw=2, label="train loss")
    ax.plot(h.epoch, h.val_loss, color="#f47230", lw=2, label="validation loss")
    best = h.loc[h.val_loss.idxmin()]
    ax.plot([best.epoch], [best.val_loss], "o", ms=8, color="#f47230", mec="white", mew=2)
    ax.annotate(f"best epoch {int(best.epoch)}", (best.epoch, best.val_loss), xytext=(6, 8),
                textcoords="offset points", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#e7e7e7", lw=0.6)
    ax.set_xlabel("epoch")
    ax.set_ylabel("weighted MAE (share of rated_kw)")
    ax.legend(frameon=False)
    ax.set_title(path.parent.name, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--cell", choices=["lstm", "gru"], default="lstm")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--emb", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--stride", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    params = vars(a).copy()

    set_seeds(a.seed)
    tr_w = load_windows("train") if a.stride == 24 else stride_train_windows(a.stride)
    val_w = load_windows("validation")
    tr, va = to_tensors(tr_w), to_tensors(val_w)
    mean_rated = tr[5].mean()
    print(f"[{a.name}] train windows {len(tr[0]):,} (stride {a.stride} h), validation windows {len(va[0]):,}")

    model = Seq2SeqForecaster(cell=a.cell, hidden=a.hidden, layers=a.layers, dropout=a.dropout, emb_dim=a.emb)
    params["n_parameters"] = sum(q.numel() for q in model.parameters())
    params["train_windows"] = len(tr[0])
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    gen = torch.Generator().manual_seed(a.seed)

    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=MLFLOW_ARTIFACTS.as_uri())
    mlflow.set_experiment(EXPERIMENT)

    out_dir = MODELS / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    history, best, best_state, bad = [], float("inf"), None, 0
    t0 = time.time()
    with mlflow.start_run(run_name=a.name):
        mlflow.set_tag("model_family", "deep")
        mlflow.set_tag("scored_on", "validation only")
        mlflow.log_params(params)
        for epoch in range(1, a.epochs + 1):
            model.train()
            order = torch.randperm(len(tr[0]), generator=gen)
            total, n = 0.0, 0
            for i in range(0, len(order), a.batch):
                idx = order[i:i + a.batch]
                pred = model(tr[0][idx], tr[1][idx], tr[2][idx])
                loss = masked_weighted_l1(pred, tr[3][idx], tr[4][idx], tr[5][idx], mean_rated)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
                opt.step()
                total += loss.item() * len(idx)
                n += len(idx)
            val_loss = masked_weighted_l1(predict(model, va), va[3], va[4], va[5], mean_rated).item()
            history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss})
            mlflow.log_metrics({"train_loss": total / n, "val_loss": val_loss}, step=epoch)
            flag = ""
            if val_loss < best - 1e-6:
                best, bad, flag = val_loss, 0, " *"
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            print(f"  epoch {epoch:3d}  train {total / n:.5f}  val {val_loss:.5f}  "
                  f"({time.time() - t0:5.0f}s){flag}", flush=True)
            if bad >= a.patience:
                print(f"  early stop: no validation improvement for {a.patience} epochs")
                break
        minutes = (time.time() - t0) / 60
        model.load_state_dict(best_state)
        best_epoch = int(pd.DataFrame(history).val_loss.idxmin()) + 1

        val_scores = score(val_w, predict(model, va).numpy())
        o = val_scores["overall"]
        mlflow.log_metrics({"validation_wape": o["wape"], "validation_mae_kw": o["mae_kw"],
                            "validation_rmse_kw": o["rmse_kw"], "best_epoch": best_epoch,
                            "epochs_run": len(history), "train_minutes": minutes,
                            "validation_wape_holiday": float(val_scores["by_holiday"].get("holiday", np.nan)),
                            "validation_wape_F06": float(val_scores["by_feeder"]["F06"])})

        torch.save(best_state, out_dir / "model.pt")
        (out_dir / "config.json").write_text(json.dumps(params, indent=2))
        shutil.copy(SCALER, out_dir / "scaler.json")
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        save_curve(history, out_dir / "training_curve.png")
        mlflow.log_artifacts(str(out_dir), artifact_path="model")

    row = {"name": a.name, "cell": a.cell, "hidden": a.hidden, "layers": a.layers, "dropout": a.dropout,
           "lr": a.lr, "stride_h": a.stride, "train_windows": len(tr[0]), "n_parameters": params["n_parameters"],
           "epochs_run": len(history), "best_epoch": best_epoch, "best_val_loss": round(best, 6),
           "validation_wape": round(o["wape"], 4), "validation_mae_kw": round(o["mae_kw"], 4),
           "validation_rmse_kw": round(o["rmse_kw"], 4),
           "validation_wape_holiday": round(float(val_scores["by_holiday"].get("holiday", np.nan)), 2),
           "validation_wape_F06": round(float(val_scores["by_feeder"]["F06"]), 2),
           "train_minutes": round(minutes, 1)}
    path = RESULTS / "lstm_experiments.csv"
    table = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        table = pd.concat([old[old["name"] != a.name], table], ignore_index=True)
    table.to_csv(path, index=False)
    print(f"[{a.name}] best epoch {best_epoch}/{len(history)}  validation WAPE {o['wape']:.3f}%  "
          f"MAE {o['mae_kw']:.2f} kW  RMSE {o['rmse_kw']:.2f} kW  holiday {row['validation_wape_holiday']}%  "
          f"F06 {row['validation_wape_F06']}%  time {minutes:.1f} min")


if __name__ == "__main__":
    main()
