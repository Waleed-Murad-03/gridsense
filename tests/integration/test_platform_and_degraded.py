"""Platform scenarios (owner: Waleed)."""

import time

import httpx
import pytest

from conftest import URLS, compose


def test_every_service_is_up():
    for name, url in URLS.items():
        assert httpx.get(f"{url}/health", timeout=5).status_code == 200, name


def test_routes_refuse_calls_without_a_token():
    assert httpx.get(f"{URLS['agent']}/api/v1/runs").status_code == 401
    assert httpx.get(f"{URLS['platform']}/api/v1/platform/models").status_code == 401


def test_admin_sees_every_model_version(admin):
    response = admin.get(f"{URLS['platform']}/api/v1/platform/models")
    assert response.status_code == 200
    models = {m["name"]: m for m in response.json()["models"]}
    assert models["forecast"]["status"] == "ok"
    assert models["forecast"]["champion"]


def test_degraded_run_with_knowledge_stopped(operator):
    """Brief 9.1: a degraded run with one service stopped. No crash allowed."""
    compose("stop", "knowledge")
    try:
        response = operator.post(
            f"{URLS['agent']}/api/v1/triage",
            json={
                "text": "No power at Harbour Road since morning. What does the procedure say?",
                "area_text": "Harbour Road",
            },
        )
        assert response.status_code == 201  # the agent answers, it does not crash
        run = response.json()
        assert run["status"] in {"pending_approval", "escalated"}
        knowledge_steps = [s for s in run["steps"] if s["tool"] == "ask_knowledge"]
        for step in knowledge_steps:
            assert step["result"].get("available") is False  # shown as unavailable
    finally:
        compose("start", "knowledge")
        time.sleep(5)


def test_complaint_is_triaged_approved_and_ticketed(operator):
    """Brief 9.1: a complaint that is triaged, approved and ticketed."""
    response = operator.post(
        f"{URLS['agent']}/api/v1/triage",
        json={
            "text": "Whole street dark at Harbour Road, many houses",
            "area_text": "Harbour Road",
        },
    )
    assert response.status_code == 201
    run = response.json()
    if run["status"] == "escalated":
        pytest.skip(f"agent escalated (no OpenAI key?): {run['escalation_reason']}")
    assert (
        run["status"] == "pending_approval"
    )  # nothing happens before a human says yes
    assert run["dispatch_id"] is None

    url = f"{URLS['agent']}/api/v1/runs/{run['run_id']}/approve"
    decision = {"decision": "approve", "approved_by": "Integration Tester"}
    approved = operator.post(url, json=decision)
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"
    assert approved.json()["decided_by"] == "Integration Tester"
    assert approved.json()["dispatch_id"]  # the ticket
    # Approving twice is safe: same answer, same ticket, no second dispatch.
    again = operator.post(url, json=decision)
    assert again.status_code == 200
    assert again.json()["dispatch_id"] == approved.json()["dispatch_id"]

    # Changing the decision after approval is refused.
    reject = {"decision": "reject", "approved_by": "Integration Tester"}
    assert operator.post(url, json=reject).status_code == 409
