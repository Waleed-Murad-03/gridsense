"""Baseline forecasts, scored with the shared evaluation (src/evaluation.py).

Usage (from services/forecast, with the venv active, after prepare_windows.py):
    python src/baselines.py yesterday
    python src/baselines.py all

Windows: the look-back X_past covers the 168 hours before 00:00 IST of the target
day, so for target hour h (0-23):
    same hour yesterday = X_past[:, 144 + h]   (24 hours earlier)
    same hour last week = X_past[:, h]         (168 hours earlier)
"""
import sys

import numpy as np
import pandas as pd

from evaluation import RESULTS, SPLITS, load_windows, report, score

LOAD = 0  # column of load_scaled in X_past


def baseline_yesterday():
    """Baseline 1: each target hour copies the load 24 hours earlier."""
    preds = {s: load_windows(s)["X_past"][:, 144:168, LOAD] for s in SPLITS}
    return report("baseline_yesterday", {"rule": "copy load 24 h earlier", "lag_hours": 24}, preds)


def baseline_last_week():
    """Baseline 2: each target hour copies the load 168 hours (one week) earlier."""
    preds = {s: load_windows(s)["X_past"][:, 0:24, LOAD] for s in SPLITS}
    return report("baseline_last_week", {"rule": "copy load 168 h earlier", "lag_hours": 168}, preds)


RIDGE_ALPHAS = [0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
ALPHA_TOLERANCE = 0.001  # WAPE points: among near-ties, take the strongest regularisation


def ridge_features(w):
    """One row per (window, target hour h). Returns X (n*24, k), y (n*24,), mask (n*24,)."""
    past, fut = w["X_past"], w["X_future"]
    pf, ff = list(w["past_features"]), list(w["future_features"])
    n = len(past)
    h = np.tile(np.arange(24), n)
    win = np.repeat(np.arange(n), 24)
    load = past[:, :, pf.index("load_scaled")]

    lag24 = load[win, 144 + h]                       # same hour yesterday
    lag168 = load[win, h]                            # same hour last week
    lag24_out = past[win, 144 + h, pf.index("is_outage")]
    lag168_out = past[win, h, pf.index("is_outage")]
    yday_weekend = past[win, 144 + h, pf.index("is_weekend")]
    yday_holiday = past[win, 144 + h, pf.index("is_holiday")]
    lweek_holiday = past[win, h, pf.index("is_holiday")]
    last_hour = load[win, 167]
    mean24 = load[:, 144:].mean(axis=1)[win]
    mean168 = load.mean(axis=1)[win]

    temp = fut[win, h, ff.index("temp_z")]
    weekend = fut[win, h, ff.index("is_weekend")]
    holiday = fut[win, h, ff.index("is_holiday")]
    dow = pd.to_datetime(w["target_start"], utc=True).tz_convert("Asia/Kolkata").day_of_week.to_numpy()[win]

    onehot = lambda v, k: np.eye(k)[v]
    cols = [
        np.column_stack([lag24, lag168, last_hour, mean24, mean168, temp, temp ** 2,
                         weekend, holiday, yday_weekend, yday_holiday, lweek_holiday,
                         lag24_out, lag168_out,
                         holiday * lag24, holiday * lag168, weekend * lag24,
                         yday_weekend * lag24, yday_holiday * lag24, lweek_holiday * lag168,
                         lag24_out * lag24, lag168_out * lag168]),
        onehot(h, 24),                                # hour of day (IST)
        onehot(h, 24) * holiday[:, None],             # holiday daily shape
        onehot(dow, 7),                               # weekday
        onehot(w["feeder_idx"][win], 12),             # feeder
    ]
    return np.hstack(cols), w["y"].reshape(-1), w["y_mask"].reshape(-1)


def baseline_ridge():
    """Baseline 3: Ridge regression on lag, recent-load, weather and calendar features.

    Fitted on training windows only (outage target hours left out of the fit).
    The regularisation strength alpha is chosen by validation WAPE only.
    """
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    tr = load_windows("train")
    Xtr, ytr, mtr = ridge_features(tr)
    val = load_windows("validation")
    Xval, _, _ = ridge_features(val)

    search = []
    for alpha in RIDGE_ALPHAS:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(Xtr[mtr], ytr[mtr])
        pred = model.predict(Xval).reshape(-1, 24)
        search.append({"alpha": alpha, "validation_wape": score(val, pred)["overall"]["wape"]})
        print(f"   alpha {alpha:>8}: validation WAPE {search[-1]['validation_wape']:.3f}%")
    search = pd.DataFrame(search)
    RESULTS.mkdir(parents=True, exist_ok=True)
    search.round(4).to_csv(RESULTS / "ridge_alpha_search.csv", index=False)
    near_best = search["validation_wape"] <= search["validation_wape"].min() + ALPHA_TOLERANCE
    best = float(search.loc[near_best, "alpha"].max())
    print(f"   chosen alpha = {best} (strongest alpha within {ALPHA_TOLERANCE} WAPE points of the best)")

    model = make_pipeline(StandardScaler(), Ridge(alpha=best)).fit(Xtr[mtr], ytr[mtr])
    preds = {s: model.predict(ridge_features(load_windows(s))[0]).reshape(-1, 24) for s in SPLITS}
    params = {"alpha": best, "alpha_grid": str(RIDGE_ALPHAS), "alpha_chosen_by": f"largest alpha within {ALPHA_TOLERANCE} of best validation WAPE",
              "n_features": Xtr.shape[1], "train_rows": int(mtr.sum()),
              "features": "lag24, lag168, last hour, mean 24h/168h, temp, temp^2, weekend, holiday, "
                          "yesterday/last-week day type, outage flags of copied hours, interactions, "
                          "hour one-hot, holiday x hour, weekday one-hot, feeder one-hot"}
    return report("baseline_ridge", params, preds)


BASELINES = {"yesterday": baseline_yesterday, "last_week": baseline_last_week, "ridge": baseline_ridge}

if __name__ == "__main__":
    names = list(BASELINES) if sys.argv[1:] == ["all"] else sys.argv[1:]
    for name in names:
        BASELINES[name]()
