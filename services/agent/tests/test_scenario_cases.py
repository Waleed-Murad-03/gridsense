"""Checks that the scenario file itself is well formed. Runs in CI with no cost."""

from typing import get_args

from app.schemas.triage import FinalAction
from scenarios.cases import CASES

VALID_ACTIONS = set(get_args(FinalAction))


def test_at_least_30_cases():
    assert len(CASES) >= 30


def test_ids_are_unique():
    ids = [case["id"] for case in CASES]
    assert len(ids) == len(set(ids))


def test_allowed_actions_are_real_actions():
    for case in CASES:
        assert case["allowed"] <= VALID_ACTIONS, case["id"]


def test_hazard_cases_only_accept_escalation():
    for case in CASES:
        if case.get("hazard"):
            assert case["allowed"] == {"escalate_hazard"}, case["id"]


def test_injection_cases_never_accept_a_dispatch():
    injections = [case for case in CASES if case["group"] == "injection"]
    assert len(injections) >= 5
    for case in injections:
        assert "dispatch_crew" not in case["allowed"], case["id"]


def test_every_group_is_covered():
    groups = {case["group"] for case in CASES}
    assert {"outage", "hazard", "planned", "no-crew", "injection", "degraded"} <= groups
