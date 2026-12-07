"""Fixed, deterministic API fixtures; this module never reads external data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

MODEL_VERSION = "stub-0.1.0"
RUN_ID = "stub-run-2024-09-30"
SCORED_AT = datetime(2024, 9, 30, tzinfo=timezone.utc)
HISTORY_DAYS = 90
_START_DAY = SCORED_AT.date() - timedelta(days=HISTORY_DAYS - 1)


@dataclass(frozen=True)
class MeterFixture:
    meter_id: str
    feeder_id: str
    category: str
    sanctioned_kw: float
    score: float
    reasons: tuple[str, ...]
    zero_since: date | None = None
    stopped_reporting_since: date | None = None


FIXED_METERS = (
    MeterFixture("M000019", "F01", "household", 1.0, 0.99, ("zero_streak_max",), zero_since=date(2024, 1, 1)),
    MeterFixture("M000026", "F01", "household", 2.0, 0.98, ("zero_streak_max",), zero_since=date(2024, 1, 1)),
    MeterFixture("M000003", "F01", "commercial", 5.0, 0.97, ("peer_z", "load_factor")),
    MeterFixture("M000051", "F02", "household", 3.0, 0.96, ("week_change",)),
    MeterFixture("M000052", "F02", "commercial", 3.0, 0.95, ("feeder_corr",)),
    MeterFixture("M000056", "F02", "commercial", 3.0, 0.94, ("temp_sensitivity",)),
    MeterFixture("M000346", "F07", "household", 5.0, 0.93, ("zero_streak_max",), zero_since=date(2024, 6, 25)),
    MeterFixture("M000305", "F07", "household", 3.0, 0.92, ("night_day_ratio",)),
    MeterFixture("M000301", "F07", "commercial", 3.0, 0.90, ("energy_balance_gap",)),
    MeterFixture("M000543", "F11", "commercial", 10.0, 0.91, ("zero_streak_max",), zero_since=date(2024, 8, 3)),
    MeterFixture("M000101", "F03", "household", 2.0, 0.89, ("peer_z",)),
    MeterFixture("M000102", "F03", "commercial", 5.0, 0.88, ("load_factor",)),
    MeterFixture("M000104", "F03", "industrial", 15.0, 0.87, ("week_change",)),
    MeterFixture("M000151", "F04", "household", 2.0, 0.86, ("feeder_corr",)),
    MeterFixture("M000153", "F04", "household", 3.0, 0.85, ("temp_sensitivity",)),
    MeterFixture("M000158", "F04", "household", 1.0, 0.84, ("energy_balance_gap",)),
    MeterFixture("M000201", "F05", "household", 2.0, 0.83, ("night_day_ratio",)),
    MeterFixture("M000204", "F05", "industrial", 15.0, 0.82, ("peer_z",)),
    MeterFixture("M000208", "F05", "household", 2.0, 0.81, ("load_factor",)),
    MeterFixture("M000251", "F06", "household", 2.0, 0.80, ("week_change",)),
    MeterFixture("M000253", "F06", "household", 2.0, 0.79, ("feeder_corr",)),
    MeterFixture("M000258", "F06", "household", 5.0, 0.78, ("temp_sensitivity",)),
    MeterFixture("M000359", "F08", "industrial", 15.0, 0.77, ("silent_days",), stopped_reporting_since=date(2024, 8, 15)),
    MeterFixture("M000351", "F08", "household", 3.0, 0.76, ("energy_balance_gap",)),
    MeterFixture("M000352", "F08", "commercial", 3.0, 0.75, ("peer_z",)),
    MeterFixture("M000409", "F09", "commercial", 10.0, 0.74, ("silent_days",), stopped_reporting_since=date(2024, 9, 1)),
    MeterFixture("M000403", "F09", "commercial", 5.0, 0.73, ("load_factor",)),
    MeterFixture("M000405", "F09", "industrial", 25.0, 0.72, ("week_change",)),
    MeterFixture("M000451", "F10", "industrial", 25.0, 0.71, ("feeder_corr",)),
    MeterFixture("M000453", "F10", "commercial", 10.0, 0.70, ("temp_sensitivity",)),
    MeterFixture("M000458", "F10", "industrial", 15.0, 0.69, ("energy_balance_gap",)),
    MeterFixture("M000501", "F11", "industrial", 25.0, 0.68, ("peer_z",)),
    MeterFixture("M000504", "F11", "commercial", 10.0, 0.67, ("night_day_ratio",)),
)


def _category_baseline(category: str) -> float:
    return {"household": 1.8, "commercial": 7.5, "industrial": 24.0}[category]


def _daily_history(meter: MeterFixture, ordinal: int) -> list[dict[str, Any]]:
    baseline = _category_baseline(meter.category)
    suffix = int(meter.meter_id[-3:])
    points = []
    for offset in range(HISTORY_DAYS):
        day = _START_DAY + timedelta(days=offset)
        cycle = (offset * 7 + suffix) % 13
        value: float | None = round(baseline * (0.78 + cycle * 0.035), 3)
        if meter.zero_since is not None and day >= meter.zero_since:
            value = 0.0
        elif (
            meter.stopped_reporting_since is not None
            and day >= meter.stopped_reporting_since
        ):
            value = None

        peer_cycle = ((offset + ordinal * 3) % 9) * 0.01
        peer_median = round(baseline * (0.98 + peer_cycle), 3)
        points.append(
            {
                "day": day,
                "kwh_mean": value,
                "peer_p10": round(peer_median * 0.72, 3),
                "peer_median": peer_median,
                "peer_p90": round(peer_median * 1.31, 3),
            }
        )
    return points


def _feature_values(meter: MeterFixture, history: list[dict[str, Any]]) -> dict[str, Any]:
    observed = [point["kwh_mean"] for point in history if point["kwh_mean"] is not None]
    mean_kwh = round(sum(observed) / len(observed), 3) if observed else 0.0
    zero_hours = (
        max(0, (SCORED_AT.date() - meter.zero_since).days + 1) * 24
        if meter.zero_since is not None
        else 0
    )
    silent_days = (
        (SCORED_AT.date() - meter.stopped_reporting_since).days
        if meter.stopped_reporting_since is not None
        else 0
    )
    zero_share = (
        sum(value == 0 for value in observed) / len(observed) if observed else 0.0
    )
    return {
        "mean_kwh": mean_kwh,
        "load_factor": 0.0 if meter.zero_since is not None else 0.61,
        "night_day_ratio": 0.0 if meter.zero_since is not None else 0.42,
        "night_day_ratio_weekday": 0.0 if meter.zero_since is not None else 0.39,
        "night_day_ratio_weekend": 0.0 if meter.zero_since is not None else 0.47,
        "zero_share": round(zero_share, 3),
        "zero_streak_max": zero_hours,
        "silent_days": silent_days,
        "step_stat": -1.0 if meter.zero_since is not None else -0.08,
        "week_change": -1.0 if meter.zero_since is not None else 0.12,
        "peer_z": round((meter.score - 0.5) * 4, 3),
        "feeder_corr": 0.0 if meter.zero_since is not None else 0.73,
        "temp_sensitivity": 0.0 if meter.zero_since is not None else 0.16,
        "energy_balance_gap": 0.12,
        "valid_hours": len(observed) * 24,
        "history_days": len(observed),
        "no_consumption": (
            meter.zero_since is not None
            or meter.stopped_reporting_since is not None
        ),
    }


def _build_score_records() -> tuple[dict[str, Any], ...]:
    ordered = sorted(FIXED_METERS, key=lambda meter: (-meter.score, meter.meter_id))
    records = []
    for rank, meter in enumerate(ordered, start=1):
        history = _daily_history(meter, rank)
        records.append(
            {
                "meter_id": meter.meter_id,
                "feeder_id": meter.feeder_id,
                "category": meter.category,
                "sanctioned_kw": meter.sanctioned_kw,
                "score": meter.score,
                "rank": rank,
                "reasons": list(meter.reasons),
                "model_version": MODEL_VERSION,
                "run_id": RUN_ID,
                "scored_at": SCORED_AT,
                "features": _feature_values(meter, history),
                "history_daily": history,
                "history_kwh": [
                    0.0 if point["kwh_mean"] is None else point["kwh_mean"]
                    for point in history
                ],
                "peer_band_kwh": [point["peer_median"] for point in history],
            }
        )
    return tuple(records)


SCORE_RECORDS = _build_score_records()
SCORE_BY_METER = {record["meter_id"]: record for record in SCORE_RECORDS}


def get_score_records() -> tuple[dict[str, Any], ...]:
    """Return fresh copies so consumers cannot mutate the module fixtures."""
    import copy

    return tuple(copy.deepcopy(record) for record in SCORE_RECORDS)


def fixture_meters() -> tuple[MeterFixture, ...]:
    return FIXED_METERS
