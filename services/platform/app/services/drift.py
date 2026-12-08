"""Data drift for the forecast model's inputs, measured with PSI.

PSI (population stability index) compares two distributions of one input:
the same 30 days one year earlier (so normal seasons do not count as drift),
and the most recent 30 days.
We cut the reference into 10 equal-count bins and count how the recent
data falls into the same bins.

    PSI = sum over bins of (current% - reference%) * ln(current% / reference%)

Usual reading: below 0.1 stable, 0.1 to 0.25 watch, above 0.25 drift.
"""

import csv
import math
from datetime import datetime, timedelta
from pathlib import Path

from app.schemas.platform import DriftItem

BINS = 10
CURRENT_DAYS = 30
SMALL = 1e-4  # avoids log(0) when a bin is empty


def psi(reference: list[float], current: list[float]) -> float:
    if not reference or not current:
        raise ValueError("both periods need data")
    ordered = sorted(reference)
    edges = [ordered[int(len(ordered) * i / BINS)] for i in range(1, BINS)]

    def shares(values: list[float]) -> list[float]:
        counts = [0] * BINS
        for value in values:
            counts[sum(value > edge for edge in edges)] += 1
        return [max(count / len(values), SMALL) for count in counts]

    ref, cur = shares(reference), shares(current)
    return round(sum((c - r) * math.log(c / r) for r, c in zip(ref, cur)), 4)


def status_for(value: float) -> str:
    if value < 0.1:
        return "stable"
    if value < 0.25:
        return "watch"
    return "drift"


def _read(path: Path, column: str) -> list[tuple[datetime, float]]:
    rows = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            value = row.get(column, "")
            if value in ("", "nan"):
                continue  # a gap is not a zero: skip missing values
            if row.get("is_outage") == "True":
                continue  # outage hours are not normal load
            rows.append((datetime.fromisoformat(row["ts_start"]), float(value)))
    return rows


def forecast_drift(processed: Path) -> list[DriftItem]:
    """PSI for load, temperature and humidity: latest 30 days versus a year before."""
    inputs = [
        ("clean_load.csv", "load_kw"),
        ("clean_weather.csv", "temp_c"),
        ("clean_weather.csv", "humidity_pct"),
    ]
    items = []
    for file_name, column in inputs:
        rows = _read(processed / "forecast" / file_name, column)
        latest = max(ts for ts, _ in rows)
        start = latest - timedelta(days=CURRENT_DAYS)
        year = timedelta(days=365)
        reference = [v for ts, v in rows if start - year < ts <= latest - year]
        current = [v for ts, v in rows if ts > start]
        value = psi(reference, current)
        items.append(
            DriftItem(
                model="forecast",
                feature=column,
                psi=value,
                status=status_for(value),
                reference=f"{(start - year).date()} to {(latest - year).date()}",
                current=f"{start.date()} to {latest.date()}",
            )
        )
    return items
