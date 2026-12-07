from typing import Literal

from pydantic import BaseModel, Field

Action = Literal[
    "dispatch_crew",
    "link_to_planned_outage",
    "escalate_hazard",
    "route_to_billing",
    "route_to_customer_service",
    "no_action",
]


class TriageDraft(BaseModel):
    """The agent's final answer: a DRAFT plan for a human operator to review."""

    situation: str = Field(min_length=1, max_length=400)
    recommended_action: Action
    suggested_crew_id: str | None = Field(default=None, pattern=r"^C\d{2}$")
    evidence: list[str] = Field(default_factory=list, max_length=8)
    procedure_reference: str | None = Field(default=None, max_length=200)
    gaps: list[str] = Field(default_factory=list, max_length=6)
