from datetime import datetime, timezone

from app.schemas.runs import ComplaintIn, RunDetail, Step
from app.services.agent import (
    AGENT_PROMPT_VERSION,
    build_agent,
    describe_case,
    run_agent,
)
from app.services.complaints import ComplaintLog, ComplaintRecord
from app.services.decision import decide
from app.services.extractor import PROMPT_VERSION, safe_extract
from app.services.feeder_lookup import FeederLookup
from app.services.operations import IST, OperationsData
from app.services.run_store import RunStore
from app.services.service_clients import ServiceClients
from app.services.tools import ToolContext, build_tools


class TriageService:
    """One complaint in, one saved run out: read, gather evidence, decide, wait for a human."""

    def __init__(
        self,
        lookup: FeederLookup,
        ops: OperationsData,
        complaints: ComplaintLog,
        services: ServiceClients,
        extractor,
        llm,
        store: RunStore,
        model_name: str,
    ):
        self.lookup = lookup
        self.ops = ops
        self.complaints = complaints
        self.services = services
        self.extractor = extractor
        self.llm = llm
        self.store = store
        self.model_name = model_name

    def triage(self, complaint: ComplaintIn) -> RunDetail:
        received = complaint.received_ts or datetime.now(IST)
        if received.tzinfo is None:
            received = received.replace(tzinfo=IST)

        run = RunDetail(
            run_id=self.store.new_run_id(),
            status="running",
            created_at=datetime.now(timezone.utc),
            complaint=complaint,
            model=self.model_name,
            prompt_versions={"extract": PROMPT_VERSION, "agent": AGENT_PROMPT_VERSION},
        )

        # 1. Read the complaint (language model, checked by Pydantic).
        outcome = safe_extract(self.extractor, complaint.text, complaint.area_text)
        if outcome.escalate:
            run.status = "escalated"
            run.escalation_reason = outcome.reason
            return self.store.save(run)
        run.extraction = outcome.result.model_dump()

        # 2. Find the feeder by code, and remember this complaint for SOP-01.
        match = self.lookup.find(complaint.area_text or outcome.result.area_mentioned)
        feeder_id = match.feeder_id if match else None
        consumer_ref = (complaint.consumer_ref or "").strip().upper() or None
        self.complaints.add(
            ComplaintRecord(run.run_id, received, consumer_ref, feeder_id)
        )

        # 3. Gather evidence (agent loop). If the agent fails, code sends it to manual triage.
        ctx = ToolContext(self.ops, self.complaints, self.services, received)
        try:
            agent = build_agent(self.llm, build_tools(ctx))
            case = describe_case(
                complaint.text,
                received,
                outcome.result,
                feeder_id,
                match.zone if match else None,
            )
            draft = run_agent(agent, case)
        except Exception:
            draft = None

        # 4. Code decides; a human must approve.
        plan = decide(
            outcome.result,
            draft,
            ctx.trace,
            feeder_id,
            match.zone if match else None,
            received,
            match.customers if match else None,
        )
        run.plan = plan
        run.steps = [
            Step(
                step_no=number,
                tool=record.tool,
                args=record.arguments,
                ok=record.ok,
                result=record.result,
                duration_ms=record.duration_ms,
                ts=record.ts,
            )
            for number, record in enumerate(ctx.trace, start=1)
        ]
        run.status = "pending_approval"
        run.action = plan.action
        run.priority_score = plan.priority_score
        run.priority_band = plan.priority_band
        return self.store.save(run)

    def briefing(self) -> dict:
        """A short shift summary, built by code from saved runs (no language model)."""
        runs = self.store.list(limit=1000)
        pending = [run for run in runs if run.status == "pending_approval"]
        pending.sort(key=lambda run: run.priority_score or 0, reverse=True)
        counts = {
            status: sum(run.status == status for run in runs)
            for status in ["pending_approval", "approved", "rejected", "escalated"]
        }
        lines = [
            f"{len(runs)} runs: {counts['pending_approval']} waiting for approval, "
            f"{counts['approved']} approved, {counts['rejected']} rejected, "
            f"{counts['escalated']} escalated to manual triage."
        ]
        for run in pending[:5]:
            plan = run.plan
            run.priority_breakdown = plan.priority_breakdown
            lines.append(
                f"{run.priority_band} {run.run_id}: {plan.action} on {plan.feeder_id or 'unknown feeder'}"
                f" - {plan.situation[:120]}"
            )
        return {
            "text": "\n".join(lines),
            "sources": [run.run_id for run in pending[:5]],
        }
