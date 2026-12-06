"""Scale the data and build training windows for the forecast model.

Usage (from services/forecast, with the venv active, after build_dataset.py):
    python src/prepare_windows.py

One window = one feeder, one forecast made at 00:00 Indian time:
  question (past)   the last L = 168 hours: load, temperature, calendar, outage and estimate flags
  question (future) the 24 target hours: temperature and calendar (known in advance*)
  feeder id         an integer 0-11, for a feeder embedding
  answer            the 24 hours of load of that Indian day
  mask              1 = use this target hour in the loss and scores, 0 = outage hour (excluded)

* Actual weather is used for the target hours for now. In real use this would be a
  weather FORECAST, which is less accurate, so real errors will be somewhat higher.

Scaling (fitted on the TRAINING period only, saved to data/processed/forecast/scaler.json):
  load    divided by the feeder's rated_kw (a fixed feeder property, nothing is fitted)
  temp_c  (temp_c - train mean) / train std
Humidity is left out: the EDA showed it adds nothing once temperature is known.

Writes data/processed/forecast/windows/{train,validation,test}.npz (about 4 MB in total;
load with np.load(path), no pickle needed) and data/processed/forecast/scaler.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from split_config import LOCAL_TZ, LOOKBACK_ONLY, SPLITS, period_of

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data" / "processed" / "forecast"
TABLE = OUT / "forecast_table.csv.gz"
WINDOWS = OUT / "windows"

LOOKBACK = 168   # hours (one week)
HORIZON = 24     # hours (one Indian day)
FEEDERS = [f"F{i:02d}" for i in range(1, 13)]
DATA_START = pd.Timestamp(LOOKBACK_ONLY[0])  # first IST day in the table

PAST_FEATURES = ["load_scaled", "temp_z", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
                 "is_weekend", "is_holiday", "is_outage", "load_is_estimated"]
FUTURE_FEATURES = ["temp_z", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday"]


def fit_scaler(df):
    """Fit on training-period rows only."""
    train = df[period_of(df["date_ist"]) == "train"]
    assert train["date_ist"].min() >= SPLITS["train"][0] and train["date_ist"].max() <= SPLITS["train"][1]
    return {
        "fitted_on": {"period": "train", "first_date_ist": train["date_ist"].min(),
                      "last_date_ist": train["date_ist"].max(), "rows": int(len(train))},
        "load": {"method": "load_kw / rated_kw (per feeder, nothing fitted)",
                 "rated_kw": {f: float(v) for f, v in
                              df.drop_duplicates("feeder_id").set_index("feeder_id")["rated_kw"].items()}},
        "temp_c": {"method": "standard", "mean": float(train["temp_c"].mean()),
                   "std": float(train["temp_c"].std())},
        "feeder_index": {f: i for i, f in enumerate(FEEDERS)},
        "past_features": PAST_FEATURES, "future_features": FUTURE_FEATURES,
        "lookback_hours": LOOKBACK, "horizon_hours": HORIZON,
        "left_out": {"humidity_pct": "adds nothing beyond temperature (reports/eda_notes.md)"},
    }


def apply_scaler(df, scaler):
    df = df.copy()
    df["load_scaled"] = df["load_kw"] / df["feeder_id"].map(scaler["load"]["rated_kw"])
    df["temp_z"] = (df["temp_c"] - scaler["temp_c"]["mean"]) / scaler["temp_c"]["std"]
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_ist"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_ist"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow_ist"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow_ist"] / 7)
    for c in ["is_weekend", "is_holiday", "is_outage", "load_is_estimated"]:
        df[c] = df[c].astype(float)
    return df


def build_windows(df, period, scaler):
    """One window per feeder per target day in the period; returns arrays + skip counts."""
    start, end = SPLITS[period]
    days = pd.date_range(start, end, freq="D")
    out = {k: [] for k in ["X_past", "X_future", "feeder_idx", "y", "y_mask", "rated_kw", "target_start"]}
    skipped = {}

    for f in FEEDERS:
        g = df[df["feeder_id"] == f].sort_values("ts_start")
        assert len(g) == 15_336 and g["date_ist"].iloc[0] == LOOKBACK_ONLY[0]
        past = g[PAST_FEATURES].to_numpy(np.float32)
        fut = g[FUTURE_FEATURES].to_numpy(np.float32)
        load = g["load_scaled"].to_numpy(np.float32)
        outage = g["is_outage"].to_numpy() > 0
        ts = g["ts_start"].to_numpy()
        for day in days:
            pos = (day - DATA_START).days * 24          # index of 00:00 IST of the target day
            if pos - LOOKBACK < 0:
                skipped[(f, "not enough history before 1 Jan 2023")] = skipped.get(
                    (f, "not enough history before 1 Jan 2023"), 0) + 1
                continue
            lb, tg = slice(pos - LOOKBACK, pos), slice(pos, pos + HORIZON)
            if np.isnan(load[tg]).any():
                skipped[(f, "target hours have no load value")] = skipped.get(
                    (f, "target hours have no load value"), 0) + 1
                continue
            if np.isnan(load[lb]).any():
                skipped[(f, "look-back hours have no load value")] = skipped.get(
                    (f, "look-back hours have no load value"), 0) + 1
                continue
            out["X_past"].append(past[lb])
            out["X_future"].append(fut[tg])
            out["feeder_idx"].append(scaler["feeder_index"][f])
            out["y"].append(load[tg])
            out["y_mask"].append(~outage[tg])
            out["rated_kw"].append(scaler["load"]["rated_kw"][f])
            out["target_start"].append(str(pd.Timestamp(ts[pos])))

    arrays = {
        "X_past": np.stack(out["X_past"]), "X_future": np.stack(out["X_future"]),
        "feeder_idx": np.array(out["feeder_idx"], np.int64), "y": np.stack(out["y"]),
        "y_mask": np.stack(out["y_mask"]), "rated_kw": np.array(out["rated_kw"], np.float32),
        "target_start": np.array(out["target_start"]),
        "past_features": np.array(PAST_FEATURES), "future_features": np.array(FUTURE_FEATURES),
    }
    return arrays, skipped


def make_windows(df, scaler, first_target_date, last_target_date, stride=24):
    """Windows whose 24 target hours lie between two IST dates (inclusive), one every
    `stride` hours starting at 00:00 IST of first_target_date. `df` must already be
    scaled (apply_scaler). Windows with any empty load in look-back or targets are skipped.

    Every input comes from rows strictly before the forecast time `pos`
    (X_past = rows pos-168 .. pos-1) except X_future, which holds only the
    known-in-advance features of the target hours (temperature and calendar).
    """
    first = (pd.Timestamp(first_target_date) - DATA_START).days * 24
    end = (pd.Timestamp(last_target_date) - DATA_START).days * 24 + 24   # one past the last target hour
    out = {k: [] for k in ["X_past", "X_future", "feeder_idx", "y", "y_mask", "rated_kw", "target_start"]}
    for f in FEEDERS:
        g = df[df["feeder_id"] == f].sort_values("ts_start")
        past, fut = g[PAST_FEATURES].to_numpy(np.float32), g[FUTURE_FEATURES].to_numpy(np.float32)
        load, outage = g["load_scaled"].to_numpy(np.float32), g["is_outage"].to_numpy() > 0
        ts = g["ts_start"].to_numpy()
        for pos in range(first, end - HORIZON + 1, stride):
            if pos < LOOKBACK or np.isnan(load[pos - LOOKBACK:pos + HORIZON]).any():
                continue
            out["X_past"].append(past[pos - LOOKBACK:pos])
            out["X_future"].append(fut[pos:pos + HORIZON])
            out["feeder_idx"].append(scaler["feeder_index"][f])
            out["y"].append(load[pos:pos + HORIZON])
            out["y_mask"].append(~outage[pos:pos + HORIZON])
            out["rated_kw"].append(scaler["load"]["rated_kw"][f])
            out["target_start"].append(str(pd.Timestamp(ts[pos])))
    return {
        "X_past": np.stack(out["X_past"]), "X_future": np.stack(out["X_future"]),
        "feeder_idx": np.array(out["feeder_idx"], np.int64), "y": np.stack(out["y"]),
        "y_mask": np.stack(out["y_mask"]), "rated_kw": np.array(out["rated_kw"], np.float32),
        "target_start": np.array(out["target_start"]),
        "past_features": np.array(PAST_FEATURES), "future_features": np.array(FUTURE_FEATURES),
    }


def load_scaled_table(scaler=None):
    """The forecast table with the saved (train-fitted) scaler applied."""
    scaler = scaler or json.loads((OUT / "scaler.json").read_text())
    return apply_scaler(pd.read_csv(TABLE, parse_dates=["ts_start"]), scaler), scaler


def check_windows(arrays, period):
    """Targets inside the period, start at 00:00 IST, no empty values."""
    t0 = pd.to_datetime(arrays["target_start"], utc=True).tz_convert(LOCAL_TZ)
    t_last = t0 + pd.Timedelta(hours=HORIZON - 1)
    start, end = SPLITS[period]
    assert (t0.strftime("%Y-%m-%d") >= start).all() and (t_last.strftime("%Y-%m-%d") <= end).all()
    assert (t0.hour == 0).all()
    for k in ["X_past", "X_future", "y"]:
        assert not np.isnan(arrays[k]).any(), f"{period}: empty values in {k}"


def main():
    df = pd.read_csv(TABLE, parse_dates=["ts_start"])
    scaler = fit_scaler(df)
    df = apply_scaler(df, scaler)

    WINDOWS.mkdir(parents=True, exist_ok=True)
    (OUT / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")

    summary = []
    for period in SPLITS:
        arrays, skipped = build_windows(df, period, scaler)
        check_windows(arrays, period)
        np.savez_compressed(WINDOWS / f"{period}.npz", **arrays)
        n_mask = int((~arrays["y_mask"]).sum())
        summary.append((period, len(arrays["y"]), sum(skipped.values()), n_mask))
        print(f"\n== {period}: {len(arrays['y']):,} windows "
              f"({len(pd.date_range(*SPLITS[period]))} days x 12 feeders = "
              f"{len(pd.date_range(*SPLITS[period])) * 12:,} possible)")
        for k in ["X_past", "X_future", "feeder_idx", "y", "y_mask"]:
            print(f"   {k:<11} shape {arrays[k].shape}  dtype {arrays[k].dtype}")
        print(f"   target hours masked (outage): {n_mask}")
        lb_out = int((arrays["X_past"][:, :, PAST_FEATURES.index("is_outage")] > 0).any(axis=1).sum())
        print(f"   windows with an outage in the look-back (kept): {lb_out}")
        for (f, reason), n in sorted(skipped.items()):
            print(f"   skipped {n:>3} {f}: {reason}")
        if period != "train":
            first_lb = pd.Timestamp(arrays["target_start"][0]) - pd.Timedelta(hours=LOOKBACK)
            print(f"   first look-back starts {first_lb.tz_convert(LOCAL_TZ)} IST "
                  f"(before the period: allowed); targets all inside the period: OK")
        print(f"   file: {(WINDOWS / f'{period}.npz').stat().st_size / 1e6:.1f} MB")

    # Leakage check: scaler statistics come from training rows only.
    per = period_of(df["date_ist"])
    print("\n== scaler check")
    print("   fitted on:", scaler["fitted_on"])
    for p in SPLITS:
        print(f"   temp_c mean in {p:<10}: {df.loc[per == p, 'temp_c'].mean():.3f}")
    assert abs(df.loc[per == "train", "temp_c"].mean() - scaler["temp_c"]["mean"]) < 1e-9
    print(f"   scaler mean {scaler['temp_c']['mean']:.3f} equals the TRAIN mean only: OK")
    return summary


if __name__ == "__main__":
    main()
