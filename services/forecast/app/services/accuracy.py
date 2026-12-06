"""Accuracy per feeder against actuals and the baselines, computed once at startup.

Only scores on data the model had NOT seen are offered, so they come from the scored model
lstm-v1 (the production model lstm-v1-full has seen every day we have):

  window "test"     1 Jul - 29 Sep 2024: lstm-v1 predictions on the saved test windows
                    (data/processed/forecast/windows/test.npz). Ridge (alpha 30) is refitted on
                    the saved train windows, exactly as in src/baselines.py.
  window "rolling"  the 6 rolling-origin cut-offs (24 weeks in total), pooled: the saved
                    predictions in models/rolling/<cut-off>/predictions.npz, scored against
                    windows rebuilt from the processed table.

Scoring = src/evaluation.py: kW = scaled x rated_kw, outage hours excluded, estimated kept.
WAPE is in percent, RMSE in kW.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

WINDOWS = ("test", "rolling")
BASELINES = {"same_hour_yesterday": "baseline_yesterday", "same_hour_last_week": "baseline_last_week",
             "ridge": "baseline_ridge"}


def _load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _scores(actual_kw, pred_kw, mask, feeder_ids) -> dict:
    """{feeder_id: {"wape": %, "rmse": kW, "hours": n}} plus "ALL"."""
    out = {}
    feeders = sorted(set(feeder_ids))
    for f in feeders + ["ALL"]:
        rows = mask & ((feeder_ids == f)[:, None] if f != "ALL" else True)
        a, e = actual_kw[rows], pred_kw[rows] - actual_kw[rows]
        out[f] = {"wape": float(np.abs(e).sum() / a.sum() * 100), "rmse": float(np.sqrt(np.mean(e ** 2))),
                  "hours": int(rows.sum())}
    return out


@dataclass
class AccuracyService:
    model_version: str
    results: dict = field(default_factory=dict)      # window -> model -> feeder -> scores
    periods: dict = field(default_factory=dict)      # window -> (first IST date, last IST date)
    unavailable: dict = field(default_factory=dict)  # window -> reason

    @classmethod
    def build(cls, settings) -> "AccuracyService":
        svc = cls(model_version=settings.scored_model_version)
        for window, builder in (("test", svc._build_test), ("rolling", svc._build_rolling)):
            try:
                builder(settings)
            except Exception as exc:  # noqa: BLE001 - reported per window, the other may still work
                svc.unavailable[window] = f"{type(exc).__name__}: {exc}"
        if not svc.results:
            raise RuntimeError(f"no accuracy window could be built: {svc.unavailable}")
        return svc

    def _feeder_names(self, feeder_idx, scaler):
        names = np.array(list(scaler["feeder_index"]))
        return names[feeder_idx]

    def _add(self, window, w, preds, scaler, period):
        rated = w["rated_kw"][:, None]
        actual, mask = w["y"] * rated, w["y_mask"].astype(bool)
        feeders = self._feeder_names(w["feeder_idx"], scaler)
        self.results[window] = {name: _scores(actual, p * rated, mask, feeders) for name, p in preds.items()}
        self.periods[window] = period

    def _build_test(self, settings):
        from predict import load_model
        from rolling_origin import fit_ridge
        from baselines import ridge_features
        from train import predict, to_tensors
        model, _, scaler = load_model(settings.scored_model_version, settings.model_dir)
        w = _load_npz(settings.data_dir / "windows" / "test.npz")
        ridge = fit_ridge(_load_npz(settings.data_dir / "windows" / "train.npz"))
        preds = {"lstm": predict(model, to_tensors(w)).numpy(),
                 "baseline_yesterday": w["X_past"][:, 144:168, 0],
                 "baseline_last_week": w["X_past"][:, 0:24, 0],
                 "baseline_ridge": ridge.predict(ridge_features(w)[0]).reshape(-1, 24)}
        days = pd.to_datetime(w["target_start"], utc=True).tz_convert("Asia/Kolkata")
        self._add("test", w, preds, scaler, (days.min().date(), days.max().date()))

    def _build_rolling(self, settings):
        from prepare_windows import apply_scaler, make_windows
        from rolling_origin import CUTOFFS, WEEKS
        scaler = json.loads((settings.data_dir / "scaler.json").read_text())
        table = apply_scaler(pd.read_csv(settings.data_dir / "forecast_table.csv.gz", parse_dates=["ts_start"]), scaler)
        parts = []
        for cutoff in CUTOFFS:
            path = settings.model_dir / "rolling" / cutoff / "predictions.npz"
            if not path.exists():
                raise FileNotFoundError(f"rolling-origin predictions missing: {path} (run src/rolling_origin.py)")
            saved = _load_npz(path)
            end = (pd.Timestamp(cutoff) + pd.Timedelta(days=7 * WEEKS - 1)).strftime("%Y-%m-%d")
            ev = make_windows(table, scaler, cutoff, end, 24)
            if not (np.array_equal(saved["target_start"], ev["target_start"])
                    and np.array_equal(saved["feeder_idx"], ev["feeder_idx"])):
                raise ValueError(f"saved rolling predictions for {cutoff} do not match the processed data")
            parts.append((ev, saved))
        w = {k: np.concatenate([ev[k] for ev, _ in parts]) for k in ["y", "y_mask", "rated_kw", "feeder_idx"]}
        preds = {name: np.concatenate([s[name] for _, s in parts])
                 for name in ["lstm", "baseline_yesterday", "baseline_last_week", "baseline_ridge"]}
        last = (pd.Timestamp(CUTOFFS[-1]) + pd.Timedelta(days=7 * WEEKS - 1)).date()
        self._add("rolling", w, preds, scaler, (pd.Timestamp(CUTOFFS[0]).date(), last))

    def feeder(self, window: str, feeder_id: str) -> dict:
        r = self.results[window]
        return {"lstm": r["lstm"][feeder_id],
                "baselines": {public: r[name][feeder_id] for public, name in BASELINES.items()}}
