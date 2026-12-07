import math
from dataclasses import dataclass

# Weights. The reason for each one is written in docs/priority.md.
W_CUSTOMERS = 1.0
W_CRITICAL_FACILITY = 3.0
W_SAFETY_HAZARD = 20.0
W_OUTAGE_HOUR = 0.5

# Caps keep the safety rule true: no outage without a hazard can outrank a hazard.
MAX_CUSTOMERS = 1000
MAX_OUTAGE_HOURS = 6.0

# Score thresholds for the priority bands.
P2_MIN_SCORE = 5.0
P3_MIN_SCORE = 2.0


@dataclass(frozen=True)
class PriorityResult:
    score: float
    band: str
    breakdown: dict[str, float]


def compute_priority(
    affected_customers: int,
    critical_facility: bool,
    safety_hazard: bool,
    outage_hours: float,
) -> PriorityResult:
    if affected_customers < 0:
        raise ValueError("affected_customers cannot be negative")
    if outage_hours < 0:
        raise ValueError("outage_hours cannot be negative")

    customers = min(affected_customers, MAX_CUSTOMERS)
    hours = min(outage_hours, MAX_OUTAGE_HOURS)

    breakdown = {
        "customers": round(W_CUSTOMERS * math.log1p(customers), 2),
        "critical_facility": W_CRITICAL_FACILITY if critical_facility else 0.0,
        "safety_hazard": W_SAFETY_HAZARD if safety_hazard else 0.0,
        "outage_hours": round(W_OUTAGE_HOUR * hours, 2),
    }
    score = round(sum(breakdown.values()), 2)
    return PriorityResult(score=score, band=_band(score), breakdown=breakdown)


def _band(score: float) -> str:
    if score >= W_SAFETY_HAZARD:
        return "P1"
    if score >= P2_MIN_SCORE:
        return "P2"
    if score >= P3_MIN_SCORE:
        return "P3"
    return "P4"
