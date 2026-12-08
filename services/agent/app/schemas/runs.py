from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.triage import TriagePlan

RunStatus = Literal[
    "running", "pending_approval", "approved", "rejected", "escalated", "failed"
]


class ComplaintIn(BaseModel):
    """POST /api/v1/triage body (contracts/api/agent.yaml, plus optional received_ts)."""

    text: str = Field(min_length=1, max_length=1000)
    area_text: str | None = Field(default=None, max_length=100)
    consumer_ref: str | None = Field(default=None, max_length=20)
    channel: str | None = Field(default=None, max_length=20)
    received_ts: datetime | None = None


class Step(BaseModel):
    step_no: int
    tool: str
    args: dict
    ok: bool
    result: dict
    duration_ms: int
    ts: datetime


class Run(BaseModel):
    run_id: str
    status: RunStatus
    created_at: datetime
    priority_score: float | None = None
    priority_band: str | None = None
    action: str | None = None


class RunDetail(Run):
    complaint: ComplaintIn
    extraction: dict | None = None
    plan: TriagePlan | None = None
    priority_breakdown: dict[str, float] | None = None
    steps: list[Step] = []
    escalation_reason: str | None = None
    model: str
    prompt_versions: dict[str, str]
    decided_by: str | None = None
    decided_at: datetime | None = None
    decision_notes: str | None = None
    dispatch_id: str | None = None


class Decision(BaseModel):
    decision: Literal["approve", "reject"]
    approved_by: str = Field(min_length=2, max_length=100)
    notes: str | None = Field(default=None, max_length=500)


class RunList(BaseModel):
    items: list[Run]
