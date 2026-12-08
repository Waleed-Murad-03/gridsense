"""The agent's web routes, end to end, with a fake language model. No cost."""

from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from app.core.config import DATA_DIR
from app.main import create_app
from app.schemas.complaint import ComplaintExtraction
from app.services.complaints import ComplaintLog
from app.services.feeder_lookup import FeederLookup
from app.services.operations import OperationsData
from app.services.run_store import RunStore
from app.services.service_clients import ServiceClients
from app.services.triage import TriageService
from stubs.main import app as stub_app


class FakeExtractor:
    def __init__(self, answer):
        self.answer = answer

    def invoke(self, messages):
        return self.answer


class FakeToolModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, call_id):
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


OUTAGE = ComplaintExtraction(
    category="outage_feeder",
    hazard=False,
    area_mentioned="Harbour Road",
    language="english",
    summary="Everything is off at Harbour Road.",
)
AGENT_STEPS = [
    call("get_feeder_status", {"feeder_id": "F03"}, "1"),
    call("get_crew_availability", {"zone": "Z1", "skill": "line"}, "2"),
    call(
        "TriageDraft",
        {
            "situation": "F03 outage.",
            "recommended_action": "dispatch_crew",
            "suggested_crew_id": "C06",
        },
        "3",
    ),
]
COMPLAINT = {
    "text": "Is there a shutdown at Harbour Road? everything is off",
    "area_text": "Harbour Road",
    "received_ts": "2023-01-21T18:06:28+05:30",
}


SECRET = "test-secret-that-is-at-least-32-characters-long"


def token_for(role):
    expires = datetime.now(timezone.utc) + timedelta(minutes=5)
    claims = {"sub": f"test-{role}", "role": role, "exp": expires}
    return jwt.encode(claims, SECRET, algorithm="HS256")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", SECRET)
    app = create_app()
    with TestClient(app) as api, TestClient(stub_app) as stubs:
        lookup = FeederLookup.from_csv(DATA_DIR / "feeders.csv")
        url = "http://testserver"
        app.state.triage = TriageService(
            lookup=lookup,
            ops=OperationsData.from_csv(DATA_DIR),
            complaints=ComplaintLog.from_csv(DATA_DIR, lookup),
            services=ServiceClients(url, url, url, http=stubs),
            extractor=FakeExtractor(OUTAGE),
            llm=FakeToolModel(responses=AGENT_STEPS),
            store=RunStore(),
            model_name="fake-model",
        )
        # Every request in these tests is sent as a logged-in operator.
        api.headers["Authorization"] = f"Bearer {token_for('operator')}"
        yield api


def test_triage_creates_a_pending_run(client):
    response = client.post("/api/v1/triage", json=COMPLAINT)
    assert response.status_code == 201
    run = response.json()
    assert run["status"] == "pending_approval"
    assert run["plan"]["action"] == "dispatch_crew"
    assert run["plan"]["crew_id"] == "C06"
    assert [step["tool"] for step in run["steps"]] == [
        "get_feeder_status",
        "get_crew_availability",
    ]
    assert run["prompt_versions"]["extract"] == "extract-v2"


def test_run_can_be_listed_and_read(client):
    run_id = client.post("/api/v1/triage", json=COMPLAINT).json()["run_id"]
    assert client.get("/api/v1/runs").json()["items"][0]["run_id"] == run_id
    assert client.get(f"/api/v1/runs/{run_id}").json()["run_id"] == run_id


def test_approve_twice_dispatches_once(client):
    run_id = client.post("/api/v1/triage", json=COMPLAINT).json()["run_id"]
    decision = {"decision": "approve", "approved_by": "Operator Asha"}
    first = client.post(f"/api/v1/runs/{run_id}/approve", json=decision)
    second = client.post(f"/api/v1/runs/{run_id}/approve", json=decision)
    assert first.json()["status"] == "approved"
    assert second.json()["dispatch_id"] == first.json()["dispatch_id"]
    assert len(client.app.state.triage.store.dispatches) == 1


def test_approve_without_a_name_is_rejected(client):
    run_id = client.post("/api/v1/triage", json=COMPLAINT).json()["run_id"]
    response = client.post(
        f"/api/v1/runs/{run_id}/approve",
        json={"decision": "approve", "approved_by": ""},
    )
    assert response.status_code == 422


def test_reject_then_approve_is_a_conflict(client):
    run_id = client.post("/api/v1/triage", json=COMPLAINT).json()["run_id"]
    client.post(
        f"/api/v1/runs/{run_id}/approve",
        json={"decision": "reject", "approved_by": "Operator Asha"},
    )
    response = client.post(
        f"/api/v1/runs/{run_id}/approve",
        json={"decision": "approve", "approved_by": "Operator Asha"},
    )
    assert response.status_code == 409
    assert set(response.json()) == {"code", "message", "request_id"}


def test_unknown_run_is_404(client):
    assert client.get("/api/v1/runs/R-missing").status_code == 404


def test_language_model_down_escalates(client):
    client.app.state.triage.extractor = None
    run = client.post("/api/v1/triage", json=COMPLAINT).json()
    assert run["status"] == "escalated"
    assert "unavailable" in run["escalation_reason"]


def test_briefing_lists_waiting_runs(client):
    run_id = client.post("/api/v1/triage", json=COMPLAINT).json()["run_id"]
    briefing = client.post("/api/v1/briefing").json()
    assert "1 waiting for approval" in briefing["text"]
    assert briefing["sources"] == [run_id]


def test_no_token_is_401(client):
    client.headers.pop("Authorization")
    response = client.get("/api/v1/runs")
    assert response.status_code == 401
    assert set(response.json()) == {"code", "message", "request_id"}


def test_wrong_role_is_403(client):
    client.headers["Authorization"] = f"Bearer {token_for('planner')}"
    assert client.post("/api/v1/triage", json=COMPLAINT).status_code == 403


def test_health_needs_no_token(client):
    client.headers.pop("Authorization")
    assert client.get("/health").status_code == 200
