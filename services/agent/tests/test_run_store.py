from datetime import datetime, timezone

import pytest

from app.schemas.runs import ComplaintIn, Decision, RunDetail
from app.schemas.triage import TriagePlan
from app.services.run_store import RunNotFound, RunNotPending, RunStore


def plan(action="dispatch_crew", crew_id="C06"):
    return TriagePlan(
        action=action,
        feeder_id="F03",
        zone="Z1",
        crew_id=crew_id,
        priority_score=3.98,
        priority_band="P3",
        priority_breakdown={},
        situation="s",
        evidence=[],
        gaps=[],
        rules_applied=[],
    )


def make_run(store, status="pending_approval", the_plan=None):
    run = RunDetail(
        run_id=store.new_run_id(),
        status=status,
        created_at=datetime.now(timezone.utc),
        complaint=ComplaintIn(text="no power", area_text="Harbour Road"),
        plan=the_plan or plan(),
        model="fake",
        prompt_versions={},
    )
    return store.save(run)


APPROVE = Decision(decision="approve", approved_by="Operator Asha")


def test_approve_dispatches_once():
    store = RunStore()
    run = make_run(store)
    approved = store.decide(run.run_id, APPROVE)
    assert approved.status == "approved"
    assert approved.decided_by == "Operator Asha"
    assert len(store.dispatches) == 1
    assert store.dispatches[0]["crew_id"] == "C06"


def test_approving_twice_never_dispatches_twice():
    store = RunStore()
    run = make_run(store)
    store.decide(run.run_id, APPROVE)
    again = store.decide(run.run_id, APPROVE)
    assert again.status == "approved"
    assert len(store.dispatches) == 1


def test_reject_never_dispatches():
    store = RunStore()
    run = make_run(store)
    rejected = store.decide(
        run.run_id, Decision(decision="reject", approved_by="Operator Asha")
    )
    assert rejected.status == "rejected"
    assert store.dispatches == []


def test_cannot_approve_after_reject():
    store = RunStore()
    run = make_run(store)
    store.decide(run.run_id, Decision(decision="reject", approved_by="Operator Asha"))
    with pytest.raises(RunNotPending):
        store.decide(run.run_id, APPROVE)


def test_cannot_approve_an_escalated_run():
    store = RunStore()
    run = make_run(store, status="escalated")
    with pytest.raises(RunNotPending):
        store.decide(run.run_id, APPROVE)


def test_approving_a_hazard_does_not_dispatch_automatically():
    store = RunStore()
    run = make_run(store, the_plan=plan(action="escalate_hazard"))
    store.decide(run.run_id, APPROVE)
    assert store.dispatches == []


def test_unknown_run_is_not_found():
    with pytest.raises(RunNotFound):
        RunStore().get("R-missing")


def test_approver_must_be_named():
    with pytest.raises(ValueError):
        Decision(decision="approve", approved_by="")


def test_list_is_newest_first():
    store = RunStore()
    first = make_run(store)
    second = make_run(store)
    assert [run.run_id for run in store.list()] == [second.run_id, first.run_id]
