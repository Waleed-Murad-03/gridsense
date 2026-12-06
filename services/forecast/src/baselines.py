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

from evaluation import SPLITS, load_windows, report

LOAD = 0  # column of load_scaled in X_past


def baseline_yesterday():
    """Baseline 1: each target hour copies the load 24 hours earlier."""
    preds = {s: load_windows(s)["X_past"][:, 144:168, LOAD] for s in SPLITS}
    return report("baseline_yesterday", {"rule": "copy load 24 h earlier", "lag_hours": 24}, preds)


def baseline_last_week():
    """Baseline 2: each target hour copies the load 168 hours (one week) earlier."""
    preds = {s: load_windows(s)["X_past"][:, 0:24, LOAD] for s in SPLITS}
    return report("baseline_last_week", {"rule": "copy load 168 h earlier", "lag_hours": 168}, preds)


BASELINES = {"yesterday": baseline_yesterday, "last_week": baseline_last_week}

if __name__ == "__main__":
    names = list(BASELINES) if sys.argv[1:] == ["all"] else sys.argv[1:]
    for name in names:
        BASELINES[name]()
