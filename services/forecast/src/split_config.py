"""Approved time-based split (Diya, 2026-12-06). See reports/split_note.md.

All dates are Indian local dates (Asia/Kolkata) and inclusive. Periods run
Monday to Sunday, oldest to newest, with no shuffling.
"""
import pandas as pd

LOCAL_TZ = "Asia/Kolkata"

LOOKBACK_ONLY = ("2023-01-01", "2023-01-01")  # Sun: history for the first windows, never a target
SPLITS = {
    "train":      ("2023-01-02", "2024-03-31"),  # Mon -> Sun, 65 weeks
    "validation": ("2024-04-01", "2024-06-30"),  # Mon -> Sun, 13 weeks
    "test":       ("2024-07-01", "2024-09-29"),  # Mon -> Sun, 13 weeks
}
UNUSED = ("2024-09-30", "2024-09-30")  # Mon after the last full week


def period_of(date_ist):
    """Label each IST date (string 'YYYY-MM-DD' or datetime) with its period."""
    d = pd.to_datetime(pd.Series(date_ist)).dt.strftime("%Y-%m-%d")
    out = pd.Series("outside", index=d.index)
    for name, (start, end) in {"lookback_only": LOOKBACK_ONLY, **SPLITS, "unused": UNUSED}.items():
        out[(d >= start) & (d <= end)] = name
    return out.values
