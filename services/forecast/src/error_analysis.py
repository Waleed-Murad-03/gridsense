"""Error analysis of the chosen LSTM on the TEST period.

Usage (from services/forecast, with the venv active):
    python src/error_analysis.py

Writes tables to reports/results/error_*.csv, charts to reports/figures/08-10_*.png,
and logs an MLflow run named error_analysis.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluate_model import load_model
from evaluation import EXPERIMENT, MLFLOW_ARTIFACTS, MLFLOW_DB, RESULTS, load_windows, score
from prepare_windows import TABLE
from split_config import LOCAL_TZ, period_of
from train import predict, to_tensors

CHOSEN = "lstm_h64_l1_stride6"
SERVICE = Path(__file__).resolve().parents[1]
FIG = SERVICE / "reports" / "figures"
SCALER = json.loads((Path(__file__).resolve().parents[3] / "data" / "processed" / "forecast" / "scaler.json").read_text())
FEEDERS = [f"F{i:02d}" for i in range(1, 13)]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
})
NOISE_SIGMAS = [0.0, 1.0, 2.0]
NOISE_REPEATS = 10


def wape(g):
    return g["pred_kw"].sub(g["actual_kw"]).abs().sum() / g["actual_kw"].abs().sum() * 100


def long_table(w, pred):
    n = len(w["y"])
    start = pd.to_datetime(np.repeat(w["target_start"], 24), utc=True)
    t = pd.DataFrame({
        "window": np.repeat(np.arange(n), 24),
        "feeder_id": np.repeat(np.array(FEEDERS)[w["feeder_idx"]], 24),
        "ts_start": start + pd.to_timedelta(np.tile(np.arange(24), n), unit="h"),
        "hour_ist": np.tile(np.arange(24), n),
        "actual_kw": (w["y"] * w["rated_kw"][:, None]).reshape(-1),
        "pred_kw": (pred * w["rated_kw"][:, None]).reshape(-1),
        "use": w["y_mask"].reshape(-1),
    })
    tab = pd.read_csv(TABLE, parse_dates=["ts_start"],
                      usecols=["feeder_id", "ts_start", "date_ist", "temp_c", "is_outage", "load_is_estimated",
                               "is_holiday", "holiday_name", "dow_ist"])
    t = t.merge(tab, on=["feeder_id", "ts_start"], how="left", validate="one_to_one")
    assert t["temp_c"].notna().all()
    return t


def temp_bands():
    tab = pd.read_csv(TABLE, usecols=["date_ist", "temp_c"])
    train = tab[period_of(tab["date_ist"]) == "train"]["temp_c"]
    return float(train.quantile(1 / 3)), float(train.quantile(2 / 3))


def outage_neighbourhood(t):
    """Label each scored hour: 1-3 h before an outage, 1-3 h after one, or neither."""
    t = t.sort_values(["feeder_id", "ts_start"]).copy()
    t["near"] = "not near an outage"
    for f, g in t.groupby("feeder_id"):
        out_ts = g.loc[g["is_outage"], "ts_start"]
        if out_ts.empty:
            continue
        for k in (1, 2, 3):
            before = g["ts_start"].isin(out_ts - pd.Timedelta(hours=k)) & ~g["is_outage"]
            after = g["ts_start"].isin(out_ts + pd.Timedelta(hours=k)) & ~g["is_outage"]
            t.loc[before[before].index, "near"] = "1-3 h before an outage"
            t.loc[after[after].index, "near"] = "1-3 h after an outage"
    return t


def ridge_model():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from baselines import ridge_features
    X, y, m = ridge_features(load_windows("train"))
    return make_pipeline(StandardScaler(), Ridge(alpha=30.0)).fit(X[m], y[m])


def weather_sensitivity(w, model, ridge):
    from baselines import ridge_features
    ti = list(w["future_features"]).index("temp_z")
    std = SCALER["temp_c"]["std"]
    rows = []
    for kind in ["per_hour", "whole_day"]:
        for sigma in NOISE_SIGMAS:
            for rep in range(NOISE_REPEATS if sigma > 0 else 1):
                rng = np.random.default_rng(1000 + rep)
                noisy = {k: v.copy() for k, v in w.items()}
                if sigma > 0:
                    shape = (len(w["y"]), 24) if kind == "per_hour" else (len(w["y"]), 1)
                    noisy["X_future"][:, :, ti] += (rng.normal(0, sigma, shape) / std).astype(np.float32)
                p_lstm = predict(model, to_tensors(noisy)).numpy()
                p_ridge = ridge.predict(ridge_features(noisy)[0]).reshape(-1, 24)
                rows.append({"noise": kind, "sigma_c": sigma, "repeat": rep,
                             "lstm_wape": score(noisy, p_lstm)["overall"]["wape"],
                             "ridge_wape": score(noisy, p_ridge)["overall"]["wape"]})
    raw = pd.DataFrame(rows)
    agg = raw.groupby(["noise", "sigma_c"]).agg(lstm_wape=("lstm_wape", "mean"), lstm_std=("lstm_wape", "std"),
                                                ridge_wape=("ridge_wape", "mean"), ridge_std=("ridge_wape", "std")).reset_index()
    base = agg[agg.sigma_c == 0].iloc[0]
    agg["lstm_rise"] = agg["lstm_wape"] - base["lstm_wape"]
    agg["ridge_rise"] = agg["ridge_wape"] - base["ridge_wape"]
    agg = agg[~((agg.noise == "whole_day") & (agg.sigma_c == 0))]
    return agg.round(3)


def worst_days(t, w, n=10):
    pi = list(w["past_features"])
    s = t[t["use"]].groupby("window").apply(
        lambda g: pd.Series({"wape": wape(g), "bias_kw": (g.pred_kw - g.actual_kw).mean(),
                             "actual_kwh": g.actual_kw.sum(), "pred_kwh": g.pred_kw.sum()}), include_groups=False)
    meta = t.groupby("window").agg(feeder_id=("feeder_id", "first"), date_ist=("date_ist", "first"),
                                   dow=("dow_ist", "first"), holiday=("holiday_name", "first"),
                                   temp_mean=("temp_c", "mean"), outage_hours_today=("is_outage", "sum"),
                                   estimated_hours_today=("load_is_estimated", "sum"))
    d = meta.join(s).sort_values("wape", ascending=False)
    top = d.head(n).copy()
    idx = top.index.to_numpy()
    xp = w["X_past"][idx]
    top["outage_hours_in_lookback"] = (xp[:, :, pi.index("is_outage")] > 0).sum(axis=1)
    top["estimated_hours_in_lookback"] = (xp[:, :, pi.index("load_is_estimated")] > 0).sum(axis=1)
    top["yesterday_holiday"] = (xp[:, 144:, pi.index("is_holiday")] > 0).any(axis=1)
    top["last_week_holiday"] = (xp[:, :24, pi.index("is_holiday")] > 0).any(axis=1)
    temp_week = xp[:, :, pi.index("temp_z")].mean(axis=1) * SCALER["temp_c"]["std"] + SCALER["temp_c"]["mean"]
    top["temp_vs_last_week_c"] = top["temp_mean"] - temp_week
    top["load_vs_same_day_last_week"] = top["actual_kwh"] / (xp[:, :24, pi.index("load_scaled")].sum(axis=1)
                                                             * w["rated_kw"][idx])
    top["dow"] = top["dow"].map(dict(enumerate(DAYS)))
    return top, d


def chart_breakdowns(by, bands):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    ax = axes[0, 0]
    ax.plot(by["hour"].index, by["hour"].values, color=BLUE, marker="o", ms=4)
    ax.set_title("By hour of day (IST)", loc="left"); ax.set_xticks(range(0, 24, 3)); ax.set_ylim(0)
    ax.set_ylabel("Test WAPE, %")
    ax = axes[0, 1]
    ax.bar(DAYS, by["weekday"].values, color=BLUE, width=0.65, edgecolor="white", linewidth=2)
    for i, v in enumerate(by["weekday"].values):
        ax.text(i, v + 0.05, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_title("By weekday", loc="left"); ax.grid(axis="x", visible=False)
    ax = axes[1, 0]
    ax.bar(by["feeder"].index, by["feeder"].values, color=BLUE, width=0.65, edgecolor="white", linewidth=2)
    ax.bar(["F06"], [by["feeder"]["F06"]], color=ORANGE, width=0.65, edgecolor="white", linewidth=2)
    for i, v in enumerate(by["feeder"].values):
        ax.text(i, v + 0.05, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_title("By feeder (F06 highlighted)", loc="left"); ax.set_ylabel("Test WAPE, %"); ax.grid(axis="x", visible=False)
    ax = axes[1, 1]
    labels = [f"cool\n< {bands[0]:.1f} °C", f"mild\n{bands[0]:.1f}–{bands[1]:.1f} °C", f"hot\n> {bands[1]:.1f} °C"]
    vals = [by["temp_band"].get(k, np.nan) for k in ["cool", "mild", "hot"]]
    ax.bar(labels, vals, color=BLUE, width=0.55, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.05, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_title("By temperature band (target hour)", loc="left"); ax.grid(axis="x", visible=False)
    fig.suptitle("Where the LSTM's errors are (test period, outage hours excluded)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "08_lstm_error_breakdowns.png")
    plt.close(fig)


def chart_worst_days(top, t):
    fig, axes = plt.subplots(2, 5, figsize=(15, 6), sharex=True)
    for ax, (win, r) in zip(axes.flat, top.iterrows()):
        g = t[t.window == win]
        ax.plot(g.hour_ist, g.actual_kw, color=INK, lw=1.8, label="actual")
        ax.plot(g.hour_ist, g.pred_kw, color=ORANGE, lw=1.8, label="LSTM")
        out = g[g.is_outage]
        if len(out):
            ax.axvspan(out.hour_ist.min() - 0.5, out.hour_ist.max() + 0.5, color="#e7e7e7", zorder=0)
        tag = f" · {r.holiday}" if isinstance(r.holiday, str) else ""
        ax.set_title(f"{r.feeder_id} {r.date_ist} {r.dow}{tag}\nWAPE {r.wape:.1f}%", loc="left", fontsize=9)
        ax.set_ylim(0)
        ax.set_xticks([0, 6, 12, 18, 23])
    axes[0, 0].legend(loc="upper left", fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Hour (IST)")
    for ax in axes[:, 0]:
        ax.set_ylabel("kW")
    fig.suptitle("The 10 worst forecast days (test period) · grey = outage hours, excluded from the score",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "09_lstm_worst_days.png")
    plt.close(fig)


def chart_weather(agg):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    base = agg[agg.sigma_c == 0].iloc[0]
    for ax, kind, title in zip(axes, ["per_hour", "whole_day"],
                               ["Random error each hour", "Same error for the whole day"]):
        a = pd.concat([agg[agg.sigma_c == 0], agg[agg.noise == kind]]).sort_values("sigma_c")
        for col, color, name in [("lstm_wape", ORANGE, "LSTM"), ("ridge_wape", BLUE, "Ridge")]:
            ax.plot(a.sigma_c, a[col], color=color, marker="o", ms=7, mec="white", mew=1.5, label=name)
            ax.annotate(f"{a[col].iloc[-1]:.2f}%", (a.sigma_c.iloc[-1], a[col].iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9)
        ax.set_title(title, loc="left")
        ax.set_xticks(NOISE_SIGMAS, [f"{s:.0f} °C" for s in NOISE_SIGMAS])
        ax.set_xlabel("Temperature forecast error (standard deviation)")
        ax.set_xlim(-0.2, 2.6)
    axes[0].set_ylabel("Test WAPE, %")
    axes[0].set_ylim(0, max(agg.ridge_wape.max(), agg.lstm_wape.max()) * 1.2)
    axes[0].legend(loc="lower left")
    fig.suptitle("How much worse with imperfect weather forecasts (test period, 10 repeats)", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "10_weather_sensitivity.png")
    plt.close(fig)


def main():
    w = load_windows("test")
    model, cfg = load_model(CHOSEN)
    pred = predict(model, to_tensors(w)).numpy()
    overall = score(w, pred)["overall"]
    print(f"test WAPE (check, should be 3.39%): {overall['wape']:.3f}%")
    t = long_table(w, pred)
    s = t[t["use"]]
    lo, hi = temp_bands()
    s = s.assign(temp_band=pd.cut(s.temp_c, [-np.inf, lo, hi, np.inf], labels=["cool", "mild", "hot"]))
    by = {
        "hour": s.groupby("hour_ist").apply(wape, include_groups=False),
        "weekday": s.groupby("dow_ist").apply(wape, include_groups=False),
        "holiday": s.groupby("is_holiday").apply(wape, include_groups=False).rename({True: "holiday", False: "normal"}),
        "feeder": s.groupby("feeder_id").apply(wape, include_groups=False),
        "temp_band": s.groupby("temp_band", observed=True).apply(wape, include_groups=False),
    }
    hours = {"holiday": s.groupby("is_holiday").size().rename({True: "holiday", False: "normal"}),
             "temp_band": s.groupby("temp_band", observed=True).size()}
    rows = []
    for dim, ser in by.items():
        for k, v in ser.items():
            rows.append({"dimension": dim, "group": DAYS[k] if dim == "weekday" else k, "wape": round(float(v), 3),
                         "hours": int(hours[dim][k]) if dim in hours else None})
    pd.DataFrame(rows).to_csv(RESULTS / "error_breakdowns.csv", index=False)
    print("temperature bands (training tertiles):", round(lo, 2), round(hi, 2))
    for dim in by:
        print(dim, by[dim].round(2).to_dict())

    near = outage_neighbourhood(t)
    near_s = near[near["use"]]
    pi = list(w["past_features"])
    lb_out = (w["X_past"][:, :, pi.index("is_outage")] > 0).any(axis=1)
    near_s = near_s.assign(lookback_outage=lb_out[near_s.window.to_numpy()])
    out_rows = [{"group": k, "wape": round(float(wape(g)), 3), "hours": len(g)} for k, g in near_s.groupby("near")]
    out_rows += [{"group": "window has an outage in its look-back" if k else "no outage in look-back",
                  "wape": round(float(wape(g)), 3), "hours": len(g)} for k, g in near_s.groupby("lookback_outage")]
    pd.DataFrame(out_rows).to_csv(RESULTS / "error_near_outages.csv", index=False)
    print(pd.DataFrame(out_rows).to_string(index=False))

    top, all_days = worst_days(t, w)
    top.round(3).to_csv(RESULTS / "error_worst_days.csv")
    print(top.round(2).to_string())
    print("daily WAPE distribution:", all_days.wape.describe(percentiles=[.5, .9, .99]).round(2).to_dict())

    ridge = ridge_model()
    agg = weather_sensitivity(w, model, ridge)
    agg.to_csv(RESULTS / "error_weather_sensitivity.csv", index=False)
    print(agg.to_string(index=False))

    FIG.mkdir(parents=True, exist_ok=True)
    chart_breakdowns(by, (lo, hi))
    chart_worst_days(top, t)
    chart_weather(agg)

    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=MLFLOW_ARTIFACTS.as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="error_analysis"):
        mlflow.set_tags({"model_family": "analysis", "model": CHOSEN, "split": "test"})
        mlflow.log_params({"temp_band_cool_below": round(lo, 2), "temp_band_hot_above": round(hi, 2),
                           "noise_sigmas_c": str(NOISE_SIGMAS), "noise_repeats": NOISE_REPEATS})
        mlflow.log_metric("test_wape", overall["wape"])
        for dim, ser in by.items():
            for k, v in ser.items():
                mlflow.log_metric(f"wape_{dim}_{DAYS[k] if dim == 'weekday' else k}", float(v))
        for r in agg.itertuples():
            if r.sigma_c > 0:
                mlflow.log_metrics({f"lstm_wape_noise_{r.noise}_{r.sigma_c:.0f}c": r.lstm_wape,
                                    f"ridge_wape_noise_{r.noise}_{r.sigma_c:.0f}c": r.ridge_wape})
        for p in ["error_breakdowns.csv", "error_near_outages.csv", "error_worst_days.csv",
                  "error_weather_sensitivity.csv"]:
            mlflow.log_artifact(str(RESULTS / p))
        for f in ["08_lstm_error_breakdowns.png", "09_lstm_worst_days.png", "10_weather_sensitivity.png"]:
            mlflow.log_artifact(str(FIG / f))


if __name__ == "__main__":
    main()
