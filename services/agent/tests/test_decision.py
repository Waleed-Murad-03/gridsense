from datetime import datetime

from app.schemas.complaint import ComplaintExtraction
from app.schemas.triage import TriageDraft
from app.services.decision import decide
from app.services.operations import IST
from app.services.tools import ToolCallRecord

RECEIVED = datetime(2023, 1, 21, 18, 6, 28, tzinfo=IST)


def extraction(category="outage_feeder", hazard=False):
    return ComplaintExtraction(
        category=category, hazard=hazard, language="english", summary="s"
    )


def draft(action="dispatch_crew", crew="C06"):
    return TriageDraft(situation="s", recommended_action=action, suggested_crew_id=crew)


def record(tool, result, ok=True):
    return ToolCallRecord(tool=tool, arguments={}, ok=ok, result=result, duration_ms=1)


CREWS_C06 = record("get_crew_availability", {"crews": [{"crew_id": "C06"}]})
OUTAGE_SINCE_18 = record(
    "get_feeder_status", {"state": "outage", "started": "2023-01-21T18:00:00+05:30"}
)
PLANNED = record("get_feeder_status", {"state": "planned_outage"})
FIVE_CUSTOMERS = record("get_nearby_complaints", {"distinct_customers": 5})


def test_good_dispatch_is_kept():
    plan = decide(
        extraction(),
        draft(),
        [OUTAGE_SINCE_18, FIVE_CUSTOMERS, CREWS_C06],
        "F03",
        "Z1",
        RECEIVED,
    )
    assert plan.action == "dispatch_crew"
    assert plan.crew_id == "C06"
    assert plan.rules_applied == []
    assert plan.status == "pending_approval"


def test_hazard_overrides_the_agent():
    plan = decide(
        extraction("hazard", hazard=True),
        draft("dispatch_crew"),
        [CREWS_C06],
        "F11",
        "Z4",
        RECEIVED,
    )
    assert plan.action == "escalate_hazard"
    assert plan.priority_band == "P1"
    assert any("SOP-03" in rule for rule in plan.rules_applied)


def test_planned_outage_is_never_dispatched():
    plan = decide(
        extraction(),
        draft("dispatch_crew"),
        [PLANNED, CREWS_C06],
        "F04",
        "Z2",
        RECEIVED,
    )
    assert plan.action == "link_to_planned_outage"
    assert plan.crew_id is None
    assert any("SOP-06" in rule for rule in plan.rules_applied)


def test_hazard_beats_planned_outage():
    plan = decide(
        extraction("hazard", hazard=True),
        draft("link_to_planned_outage", None),
        [PLANNED],
        "F04",
        "Z2",
        RECEIVED,
    )
    assert plan.action == "escalate_hazard"


def test_billing_never_gets_a_crew():
    plan = decide(
        extraction("billing"),
        draft("dispatch_crew"),
        [CREWS_C06],
        "F03",
        "Z1",
        RECEIVED,
    )
    assert plan.action == "route_to_billing"
    assert plan.crew_id is None


def test_invented_crew_is_removed():
    plan = decide(
        extraction(),
        draft(crew="C99"),
        [OUTAGE_SINCE_18, CREWS_C06],
        "F03",
        "Z1",
        RECEIVED,
    )
    assert plan.crew_id is None
    assert any("C99" in rule for rule in plan.rules_applied)


def test_failed_crew_call_does_not_verify_a_crew():
    failed = record("get_crew_availability", {"crews": [{"crew_id": "C06"}]}, ok=False)
    plan = decide(extraction(), draft(), [failed], "F03", "Z1", RECEIVED)
    assert plan.crew_id is None


def test_missing_draft_goes_to_manual_triage():
    plan = decide(extraction(), None, [], "F03", "Z1", RECEIVED)
    assert plan.action == "manual_triage"
    assert plan.status == "pending_approval"


def test_planned_claim_without_evidence_goes_to_manual_triage():
    plan = decide(
        extraction(),
        draft("link_to_planned_outage", None),
        [OUTAGE_SINCE_18],
        "F03",
        "Z1",
        RECEIVED,
    )
    assert plan.action == "manual_triage"


def test_priority_uses_complaint_count_when_feeder_is_normal():
    normal = record("get_feeder_status", {"state": "normal"})
    plan = decide(
        extraction(),
        draft(),
        [normal, FIVE_CUSTOMERS, CREWS_C06],
        "F03",
        "Z1",
        RECEIVED,
        50,
    )
    # 5 customers who complained: ln(6) = 1.79.
    assert plan.priority_breakdown["customers"] == 1.79


def test_feeder_outage_counts_the_whole_feeder():
    plan = decide(
        extraction(),
        draft(),
        [OUTAGE_SINCE_18, FIVE_CUSTOMERS, CREWS_C06],
        "F03",
        "Z1",
        RECEIVED,
        50,
    )
    # Whole feeder of 50 customers: ln(51) = 3.93; outage for 6.5 minutes: 0.05.
    assert plan.priority_breakdown["customers"] == 3.93
    assert plan.priority_breakdown["outage_hours"] == 0.05
    assert plan.priority_band == "P3"
