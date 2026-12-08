import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from langchain_core.tools import tool

from app.services.complaints import ComplaintLog
from app.services.operations import OperationsData
from app.services.service_clients import ServiceClients

# Step budget: most complaints need about 4 tool calls (docs/tools.md).
MAX_TOOL_CALLS = 8


@dataclass
class ToolCallRecord:
    tool: str
    arguments: dict
    ok: bool
    result: dict
    duration_ms: int
    ts: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class ToolContext:
    """Everything the tools need for ONE complaint, plus the record of every call."""

    ops: OperationsData
    complaints: ComplaintLog
    services: ServiceClients
    complaint_time: datetime
    trace: list[ToolCallRecord] = field(default_factory=list)


def build_tools(ctx: ToolContext) -> list:
    """Create the allow-listed tools for one complaint. There is no dispatch tool."""

    def run(name: str, arguments: dict, action: Callable[[], dict]) -> dict:
        start = time.perf_counter()
        if len(ctx.trace) >= MAX_TOOL_CALLS:
            ok, result = False, {
                "error": "step budget used up; stop and give your answer"
            }
        else:
            try:
                ok, result = True, action()
            except ValueError as error:  # bad arguments from the model
                ok, result = False, {"error": str(error)}
        duration_ms = round((time.perf_counter() - start) * 1000)
        ctx.trace.append(ToolCallRecord(name, arguments, ok, result, duration_ms))
        return result

    @tool
    def get_feeder_status(feeder_id: str) -> dict:
        """Check whether a feeder (F01 to F12) was in an outage at the time of the
        complaint, and whether that outage was planned maintenance."""
        return run(
            "get_feeder_status",
            {"feeder_id": feeder_id},
            lambda: ctx.ops.feeder_status(feeder_id, ctx.complaint_time).model_dump(
                mode="json"
            ),
        )

    @tool
    def get_nearby_complaints(feeder_id: str) -> dict:
        """Count different customers on this feeder who complained in the 20 minutes
        before this complaint. 5 or more means a probable feeder outage (SOP-01)."""
        return run(
            "get_nearby_complaints",
            {"feeder_id": feeder_id},
            lambda: ctx.complaints.nearby(feeder_id, ctx.complaint_time).model_dump(
                mode="json"
            ),
        )

    @tool
    def get_crew_availability(zone: str, skill: str | None = None) -> dict:
        """List available crews in a zone (Z1 to Z4). Skill is optional:
        line, transformer or meter."""
        return run(
            "get_crew_availability",
            {"zone": zone, "skill": skill},
            lambda: {
                "crews": [
                    crew.model_dump() for crew in ctx.ops.available_crews(zone, skill)
                ]
            },
        )

    @tool
    def get_forecast(feeder_id: str) -> dict:
        """Get the next 24 hours of forecast load for a feeder."""
        return run(
            "get_forecast",
            {"feeder_id": feeder_id},
            lambda: ctx.services.forecast(feeder_id).model_dump(),
        )

    @tool
    def get_anomaly_flags(feeder_id: str) -> dict:
        """Get meters on this feeder that the anomaly model ranks as suspicious."""
        return run(
            "get_anomaly_flags",
            {"feeder_id": feeder_id},
            lambda: ctx.services.anomaly_flags(feeder_id).model_dump(),
        )

    @tool
    def ask_knowledge(question: str) -> dict:
        """Ask the procedure documents (SOPs) a question. Answers include citations."""
        return run(
            "ask_knowledge",
            {"question": question},
            lambda: ctx.services.ask_knowledge(question).model_dump(),
        )

    return [
        get_feeder_status,
        get_nearby_complaints,
        get_crew_availability,
        get_forecast,
        get_anomaly_flags,
        ask_knowledge,
    ]
