from datetime import datetime

from app.schemas.complaint import ComplaintExtraction
from app.schemas.triage import TriageDraft, TriagePlan
from app.services.priority import compute_priority
from app.services.tools import ToolCallRecord

# Categories that never need a crew, and where they go instead.
NO_CREW_ROUTES = {
    "billing": "route_to_billing",
    "service_request": "route_to_customer_service",
    "acknowledgement": "no_action",
}


def _last_result(trace: list[ToolCallRecord], tool: str) -> dict | None:
    for record in reversed(trace):
        if record.tool == tool and record.ok:
            return record.result
    return None


def _verified_crews(trace: list[ToolCallRecord]) -> set[str]:
    return {
        crew["crew_id"]
        for record in trace
        if record.tool == "get_crew_availability" and record.ok
        for crew in record.result.get("crews", [])
    }


def decide(
    extraction: ComplaintExtraction,
    draft: TriageDraft | None,
    trace: list[ToolCallRecord],
    feeder_id: str | None,
    zone: str | None,
    received: datetime,
    feeder_customers: int | None = None,
) -> TriagePlan:
    """The AI proposes; this code decides. Every rule that changed the plan is recorded."""
    rules: list[str] = []
    feeder_status = _last_result(trace, "get_feeder_status") or {}
    nearby = _last_result(trace, "get_nearby_complaints") or {}
    planned = feeder_status.get("state") == "planned_outage"
    hazard = extraction.hazard or (
        draft is not None and draft.recommended_action == "escalate_hazard"
    )

    action = draft.recommended_action if draft else "manual_triage"
    crew_id = draft.suggested_crew_id if draft else None
    if draft is None:
        rules.append("no valid draft from the agent: manual triage")

    # Rule order matters: safety first.
    if hazard:
        if action != "escalate_hazard":
            rules.append("SOP-03: hazard always escalates to a human")
        action = "escalate_hazard"
    elif planned:
        if action != "link_to_planned_outage":
            rules.append(
                "SOP-06: complaint during a planned outage is linked, not dispatched"
            )
        action, crew_id = "link_to_planned_outage", None
    elif extraction.category in NO_CREW_ROUTES:
        route = NO_CREW_ROUTES[extraction.category]
        if action != route or crew_id:
            rules.append(f"category {extraction.category} never needs a crew")
        action, crew_id = route, None
    elif action == "link_to_planned_outage":
        rules.append("agent claimed a planned outage without evidence: manual triage")
        action, crew_id = "manual_triage", None
    elif feeder_id is None and action == "dispatch_crew":
        rules.append("feeder unknown: manual triage")
        action, crew_id = "manual_triage", None

    # A crew must come from the crew tool, never from the model's imagination.
    if crew_id and crew_id not in _verified_crews(trace):
        rules.append(f"crew {crew_id} not returned by get_crew_availability: removed")
        crew_id = None

    # Priority is computed by code from tool evidence. In a feeder outage the whole
    # feeder is affected, not only the customers who complained.
    customers = max(int(nearby.get("distinct_customers", 1)), 1)
    feeder_down = feeder_status.get("state") == "outage" or nearby.get(
        "probable_feeder_outage"
    )
    if feeder_down and feeder_customers:
        customers = max(customers, feeder_customers)
    outage_hours = 0.0
    if feeder_status.get("state") == "outage" and feeder_status.get("started"):
        started = datetime.fromisoformat(feeder_status["started"])
        outage_hours = max((received - started).total_seconds() / 3600, 0.0)
    priority = compute_priority(customers, False, hazard, outage_hours)

    return TriagePlan(
        action=action,
        feeder_id=feeder_id,
        zone=zone,
        crew_id=crew_id,
        priority_score=priority.score,
        priority_band=priority.band,
        priority_breakdown=priority.breakdown,
        situation=draft.situation if draft else extraction.summary,
        evidence=draft.evidence if draft else [],
        gaps=draft.gaps if draft else [],
        rules_applied=rules,
    )
