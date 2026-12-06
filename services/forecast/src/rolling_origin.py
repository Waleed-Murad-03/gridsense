"""Rolling-origin evaluation: at several cut-off dates, train on all data strictly
before the cut-off and forecast the next 4 full weeks (midnight forecasts, 12 feeders).

Usage (from services/forecast, with the venv active):
    python src/rolling_origin.py --cutoff 2024-04-01     # one cut-off (all 4 models)
    python src/rolling_origin.py --summary               # tables across cut-offs + skill scores
    python src/rolling_origin.py --speed                 # inference and retrain timing

Same settings at every cut-off (no re-tuning):
  LSTM   the chosen run lstm_h64_l1_stride6, trained for a fixed 36 epochs (its best
         epoch; there is no future validation data to early-stop on), seed 42
  Ridge  alpha = 30, same features (src/baselines.py)
  copy   same hour yesterday / same hour last week
The scaler stays the one fitted on 2 Jan 2023 - 31 Mar 2024, which is before every cut-off.
Each cut-off's scores are appended to reports/results/rolling_origin.csv as soon as it
finishes; its LSTM is saved (outside git) in models/rolling/<cutoff>/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation import EXPERIMENT, MLFLOW_ARTIFACTS, MLFLOW_DB, RESULTS, score
from model import Seq2SeqForecaster
from prepare_windows import load_scaled_table, make_windows
from split_config import SPLITS
from train import MODELS, masked_weighted_l1, predict, set_seeds, to_tensors, train_one_epoch

CUTOFFS = ["2024-04-01", "2024-04-29", "2024-05-27",    # validation period
           "2024-07-01", "2024-07-29", "2024-08-26"]    # test period
WEEKS = 4
CHOSEN = "lstm_h64_l1_stride6"
FIXED_EPOCHS = 36
RIDGE_ALPHA = 30.0
TABLE_PATH = RESULTS / "rolling_origin.csv"


def period_of_cutoff(cutoff):
    return "validation" if cutoff <= SPLITS["validation"][1] else "test"


def windows_for(df, scaler, cutoff):
    last_train_day = (pd.Timestamp(cutoff) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    end = (pd.Timestamp(cutoff) + pd.Timedelta(days=7 * WEEKS - 1)).strftime("%Y-%m-%d")
    lstm_cfg = json.loads((MODELS / CHOSEN / "config.json").read_text())
    tr_lstm = make_windows(df, scaler, SPLITS["train"][0], last_train_day, lstm_cfg["stride"])
    tr_daily = make_windows(df, scaler, SPLITS["train"][0], last_train_day, 24)
    ev = make_windows(df, scaler, cutoff, end, 24)
    # Training data strictly before the cut-off: every training target hour < 00:00 IST of the cut-off.
    cut_utc = pd.Timestamp(cutoff, tz="Asia/Kolkata").tz_convert("UTC")
    for w in (tr_lstm, tr_daily):
        last_target = pd.to_datetime(w["target_start"], utc=True).max() + pd.Timedelta(hours=23)
        assert last_target < cut_utc, f"training target {last_target} is not before cut-off {cut_utc}"
    assert pd.to_datetime(ev["target_start"], utc=True).min() == cut_utc
    return tr_lstm, tr_daily, ev, lstm_cfg, end


def train_lstm(tr_w, cfg):
    set_seeds(cfg["seed"])
    tr = to_tensors(tr_w)
    model = Seq2SeqForecaster(cell=cfg["cell"], hidden=cfg["hidden"], layers=cfg["layers"],
                              dropout=cfg["dropout"], emb_dim=cfg["emb"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    mean_rated = tr[5].mean()
    losses = []
    for epoch in range(1, FIXED_EPOCHS + 1):
        losses.append(train_one_epoch(model, opt, tr, cfg["batch"], gen, cfg["clip"], mean_rated))
    return model, losses


def fit_ridge(tr_w):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from baselines import ridge_features
    X, y, m = ridge_features(tr_w)
    return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA)).fit(X[m], y[m])


def run_cutoff(cutoff):
    t_start = time.time()
    df, scaler = load_scaled_table()
    tr_lstm, tr_daily, ev, cfg, end = windows_for(df, scaler, cutoff)
    from baselines import ridge_features

    t0 = time.time()
    model, losses = train_lstm(tr_lstm, cfg)
    lstm_minutes = (time.time() - t0) / 60
    t0 = time.time()
    ridge = fit_ridge(tr_daily)
    ridge_seconds = time.time() - t0

    preds = {
        "baseline_yesterday": ev["X_past"][:, 144:168, 0],
        "baseline_last_week": ev["X_past"][:, 0:24, 0],
        "baseline_ridge": ridge.predict(ridge_features(ev)[0]).reshape(-1, 24),
        "lstm": predict(model, to_tensors(ev)).numpy(),
    }
    rows = []
    for name, p in preds.items():
        o = score(ev, p)["overall"]
        rows.append({"cutoff": cutoff, "period": period_of_cutoff(cutoff), "forecast_end": end,
                     "model": name, "wape": round(o["wape"], 4), "mae_kw": round(o["mae_kw"], 4),
                     "rmse_kw": round(o["rmse_kw"], 4), "hours_scored": o["hours"],
                     "lstm_train_windows": len(tr_lstm["y"]), "ridge_train_windows": len(tr_daily["y"]),
                     "lstm_train_minutes": round(lstm_minutes, 2), "ridge_train_seconds": round(ridge_seconds, 2)})

    # Save at once (so a crash later does not lose this cut-off).
    table = pd.DataFrame(rows)
    if TABLE_PATH.exists():
        old = pd.read_csv(TABLE_PATH)
        table = pd.concat([old[old["cutoff"] != cutoff], table], ignore_index=True)
    table.sort_values(["cutoff", "model"]).to_csv(TABLE_PATH, index=False)
    out = MODELS / "rolling" / cutoff
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    np.savez_compressed(out / "predictions.npz", target_start=ev["target_start"],
                        feeder_idx=ev["feeder_idx"], **{k: v for k, v in preds.items()})

    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=MLFLOW_ARTIFACTS.as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"rolling_{cutoff}"):
        mlflow.set_tags({"model_family": "rolling_origin", "period": period_of_cutoff(cutoff)})
        mlflow.log_params({"cutoff": cutoff, "forecast_end": end, "weeks": WEEKS, "lstm_config": CHOSEN,
                           "lstm_epochs": FIXED_EPOCHS, "ridge_alpha": RIDGE_ALPHA,
                           "lstm_train_windows": len(tr_lstm["y"]), "ridge_train_windows": len(tr_daily["y"])})
        for r in rows:
            mlflow.log_metrics({f"{r['model']}_wape": r["wape"], f"{r['model']}_mae_kw": r["mae_kw"],
                                f"{r['model']}_rmse_kw": r["rmse_kw"]})
        mlflow.log_metrics({"lstm_train_minutes": lstm_minutes, "ridge_train_seconds": ridge_seconds})
        for i, l in enumerate(losses, 1):
            mlflow.log_metric("lstm_train_loss", l, step=i)

    w = {r["model"]: r["wape"] for r in rows}
    print(f"[cut-off {cutoff} ({period_of_cutoff(cutoff)})] WAPE  LSTM {w['lstm']:.2f}%  "
          f"Ridge {w['baseline_ridge']:.2f}%  last week {w['baseline_last_week']:.2f}%  "
          f"yesterday {w['baseline_yesterday']:.2f}%  | LSTM trained on {len(tr_lstm['y']):,} windows in "
          f"{lstm_minutes:.1f} min, total {(time.time() - t_start) / 60:.1f} min", flush=True)


def summary():
    t = pd.read_csv(TABLE_PATH)
    assert t["cutoff"].nunique() == len(CUTOFFS), f"only {t['cutoff'].nunique()} of {len(CUTOFFS)} cut-offs done"
    wide = {m: t.pivot(index="cutoff", columns="model", values=m) for m in ["wape", "mae_kw"]}
    spread = []
    for metric, w in wide.items():
        for model in w.columns:
            v = w[model]
            spread.append({"metric": metric, "model": model, "mean": v.mean(), "min": v.min(),
                           "max": v.max(), "std": v.std(ddof=1)})
    spread = pd.DataFrame(spread).round(4)
    spread.to_csv(RESULTS / "rolling_origin_summary.csv", index=False)

    mae = wide["mae_kw"]
    skill = pd.DataFrame({
        "period": t.drop_duplicates("cutoff").set_index("cutoff")["period"],
        "lstm_beats_ridge": wide["wape"]["lstm"] < wide["wape"]["baseline_ridge"],
        "skill_vs_ridge": 1 - mae["lstm"] / mae["baseline_ridge"],
        "skill_vs_last_week": 1 - mae["lstm"] / mae["baseline_last_week"],
    }).round(4)
    skill.to_csv(RESULTS / "rolling_origin_skill.csv")
    mean_skill = {"skill_vs_ridge_mean_of_cutoffs": float(skill["skill_vs_ridge"].mean()),
                  "skill_vs_last_week_mean_of_cutoffs": float(skill["skill_vs_last_week"].mean()),
                  "skill_vs_ridge_pooled": float(1 - t[t.model == "lstm"].mae_kw.mul(t[t.model == "lstm"].hours_scored).sum()
                                                 / t[t.model == "baseline_ridge"].mae_kw.mul(t[t.model == "baseline_ridge"].hours_scored).sum()),
                  "skill_vs_last_week_pooled": float(1 - t[t.model == "lstm"].mae_kw.mul(t[t.model == "lstm"].hours_scored).sum()
                                                     / t[t.model == "baseline_last_week"].mae_kw.mul(t[t.model == "baseline_last_week"].hours_scored).sum()),
                  "lstm_beats_ridge_cutoffs": int(skill["lstm_beats_ridge"].sum())}
    pd.set_option("display.width", 200)
    print(wide["wape"].round(2).to_string()); print(); print(spread.to_string(index=False)); print()
    print(skill.to_string()); print(); print({k: round(v, 4) for k, v in mean_skill.items()})

    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="rolling_summary"):
        mlflow.set_tag("model_family", "rolling_origin")
        mlflow.log_params({"cutoffs": ",".join(CUTOFFS), "weeks": WEEKS})
        for r in spread.itertuples():
            for stat in ["mean", "min", "max", "std"]:
                mlflow.log_metric(f"{r.model}_{r.metric}_{stat}", float(getattr(r, stat)))
        mlflow.log_metrics(mean_skill)
        for p in ["rolling_origin.csv", "rolling_origin_summary.csv", "rolling_origin_skill.csv"]:
            mlflow.log_artifact(str(RESULTS / p))


def speed():
    """Inference time for one forecast (12 feeders x 24 h) and full retrain time."""
    from evaluate_model import load_model
    from evaluation import load_windows
    model, cfg = load_model(CHOSEN)
    w = load_windows("test")
    first_day = w["target_start"] == w["target_start"][0]
    one = to_tensors({k: v[first_day] for k, v in w.items() if len(v) == len(first_day)})
    assert len(one[0]) == 12
    with torch.no_grad():
        for _ in range(5):
            model(one[0], one[1], one[2])             # warm-up
        times = []
        for _ in range(200):
            t0 = time.perf_counter()
            model(one[0], one[1], one[2])
            times.append(time.perf_counter() - t0)
    t_all = time.perf_counter()
    df, scaler = load_scaled_table()
    ev = make_windows(df, scaler, w["target_start"][0][:10], w["target_start"][0][:10])
    with torch.no_grad():
        model(*[torch.tensor(ev[k]) for k in ["X_past", "X_future", "feeder_idx"]])
    end_to_end = time.perf_counter() - t_all
    t = pd.read_csv(TABLE_PATH).drop_duplicates("cutoff")
    res = {"inference_ms_12_feeders_median": float(np.median(times) * 1000),
           "inference_ms_12_feeders_p95": float(np.percentile(times, 95) * 1000),
           "end_to_end_seconds_incl_loading_table": end_to_end,
           "retrain_minutes_min": float(t["lstm_train_minutes"].min()),
           "retrain_minutes_max": float(t["lstm_train_minutes"].max()),
           "ridge_retrain_seconds_max": float(t["ridge_train_seconds"].max())}
    pd.Series(res).round(3).to_csv(RESULTS / "speed.csv", header=["value"])
    print({k: round(v, 3) for k, v in res.items()})
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="speed"):
        mlflow.set_tag("model_family", "speed")
        mlflow.log_metrics(res)


def chart():
    """WAPE per cut-off for each model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = pd.read_csv(TABLE_PATH)
    wide = t.pivot(index="cutoff", columns="model", values="wape").loc[CUTOFFS]
    style = {"baseline_yesterday": ("#f2a600", "same hour yesterday"),
             "baseline_last_week": ("#00b894", "same hour last week"),
             "baseline_ridge": ("#257de0", "Ridge"), "lstm": ("#f47230", "LSTM")}
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(CUTOFFS))
    ax.axvspan(-0.5, 2.5, color="#f4f4f4", zorder=0)
    ax.text(1, 16.6, "validation period (settings were tuned here)", ha="center", fontsize=9, color="#666666")
    ax.text(4, 16.6, "test period", ha="center", fontsize=9, color="#666666")
    for m, (color, name) in style.items():
        ax.plot(x, wide[m], color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=name)
        ax.annotate(name, (x[-1], wide[m].iloc[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#191919")
    ax.set_xticks(x, [f"{c}\n+4 weeks" for c in CUTOFFS])
    ax.set_xlim(-0.5, len(CUTOFFS) + 0.6)
    ax.set_ylim(0, 17.5)
    ax.set_ylabel("WAPE, % (outage hours excluded)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#c2c2c2"); ax.spines["bottom"].set_color("#c2c2c2")
    ax.grid(axis="y", color="#e7e7e7", lw=0.6)
    ax.legend(loc="upper right", frameon=False, ncol=4, fontsize=9, bbox_to_anchor=(1, 0.93))
    ax.set_title("Rolling-origin evaluation: 6 cut-offs, each retrained and forecasting 4 weeks",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    path = Path(__file__).resolve().parents[1] / "reports" / "figures" / "11_rolling_origin.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chart", action="store_true")
    p.add_argument("--cutoff")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--speed", action="store_true")
    a = p.parse_args()
    if a.cutoff:
        assert a.cutoff in CUTOFFS, f"cut-off must be one of {CUTOFFS}"
        run_cutoff(a.cutoff)
    if a.summary:
        summary()
    if a.speed:
        speed()
    if a.chart:
        chart()
