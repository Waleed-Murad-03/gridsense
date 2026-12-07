"""Load and index the precomputed history once per API process."""

import csv
import gzip
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import date
from operator import attrgetter
from pathlib import Path

from app.schemas.anomaly import MeterHistoryDay


class MeterHistoryRepository:
    def __init__(self, path: Path) -> None:
        by_meter: dict[str, list[MeterHistoryDay]] = defaultdict(list)
        columns = set(MeterHistoryDay.model_fields) | {"meter_id"}
        with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
            rows = csv.DictReader(source)
            if not columns.issubset(rows.fieldnames or []):
                raise ValueError("daily history is missing required CSV columns")
            for row in rows:
                meter_id = row["meter_id"]
                if not meter_id or any(row[key] is None for key in columns):
                    raise ValueError("daily history contains an incomplete CSV row")
                point = {key: row[key] or None for key in MeterHistoryDay.model_fields}
                day = MeterHistoryDay.model_validate(point)
                lower, upper = day.peer_lower_kwh, day.peer_upper_kwh
                if (lower is None) != (upper is None) or (
                    lower is not None and upper is not None and lower > upper
                ):
                    raise ValueError("daily history contains invalid peer bounds")
                by_meter[meter_id].append(day)

        self._by_meter = {
            meter_id: sorted(days, key=attrgetter("day"))
            for meter_id, days in by_meter.items()
        }
        for days in self._by_meter.values():
            if any(a.day == b.day for a, b in zip(days, days[1:])):
                raise ValueError("daily history contains duplicate meter dates")

    def get_days(
        self, meter_id: str, start_date: date | None, end_date: date | None
    ) -> list[MeterHistoryDay]:
        days = self._by_meter.get(meter_id, [])
        first = bisect_left(days, start_date, key=attrgetter("day")) if start_date else 0
        last = bisect_right(days, end_date, key=attrgetter("day")) if end_date else len(days)
        return days[first:last]
