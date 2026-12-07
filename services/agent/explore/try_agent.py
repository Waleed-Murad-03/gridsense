"""Run the full agent on four real complaints and print what it did.

Uses the stub services in-process, so nothing else needs to be running.
Costs well under one cent. Run from services/agent:  python explore/try_agent.py
"""

import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import DATA_DIR, OPENAI_MODEL  # noqa: E402
from app.services.agent import (
    build_agent,
    describe_case,
    make_llm,
    run_agent,
)  # noqa: E402
from app.services.complaints import ComplaintLog  # noqa: E402
from app.services.extractor import build_extractor, safe_extract  # noqa: E402
from app.services.feeder_lookup import FeederLookup  # noqa: E402
from app.services.operations import OperationsData  # noqa: E402
from app.services.service_clients import ServiceClients  # noqa: E402
from app.services.tools import ToolContext, build_tools  # noqa: E402
from stubs.main import app as stub_app  # noqa: E402
from app.services.decision import decide  # noqa: E402

CASES = {
    "C00026": "Fifth customer in the F03 burst (SOP-01)",
    "C00087": "Sparks at a junction box (hazard, SOP-03)",
    "C01426": "During planned maintenance on F04 (SOP-06)",
    "C00823": "Billing question (no crew needed)",
}

with open(DATA_DIR / "complaints.csv", newline="", encoding="utf-8") as file:
    complaints = {row["complaint_id"]: row for row in csv.DictReader(file)}

lookup = FeederLookup.from_csv(DATA_DIR / "feeders.csv")
ops = OperationsData.from_csv(DATA_DIR)
complaint_log = ComplaintLog.from_csv(DATA_DIR, lookup)
extractor = build_extractor(OPENAI_MODEL)
llm = make_llm(OPENAI_MODEL)

with TestClient(stub_app) as http:
    services = ServiceClients(
        "http://testserver", "http://testserver", "http://testserver", http=http
    )

    for complaint_id, why in CASES.items():
        complaint = complaints[complaint_id]
        received = datetime.fromisoformat(complaint["received_ts"])
        print("=" * 70)
        print(f"{complaint_id}  ({why})")
        print(f"Text: {complaint['text']}")

        outcome = safe_extract(extractor, complaint["text"], complaint["area_text"])
        if outcome.escalate:
            print(f"ESCALATED before the agent: {outcome.reason}")
            continue

        match = lookup.find(complaint["area_text"])
        ctx = ToolContext(ops, complaint_log, services, received)
        agent = build_agent(llm, build_tools(ctx))
        case = describe_case(
            complaint["text"],
            received,
            outcome.result,
            match.feeder_id if match else None,
            match.zone if match else None,
        )
        draft = run_agent(agent, case)

        plan = decide(
            outcome.result,
            draft,
            ctx.trace,
            match.feeder_id if match else None,
            match.zone if match else None,
            received,
            match.customers if match else None,
        )

        print(f"Category: {outcome.result.category}   Hazard: {outcome.result.hazard}")
        print(f"Tools used: {[record.tool for record in ctx.trace] or 'none'}")
        print(
            f"AI proposed: {draft.recommended_action if draft else 'nothing'}"
            f"   crew {draft.suggested_crew_id if draft else None}"
        )
        print(
            f"CODE DECIDED: {plan.action}   crew {plan.crew_id}   "
            f"priority {plan.priority_band} ({plan.priority_score})   status {plan.status}"
        )
        print(f"Rules applied: {plan.rules_applied or 'none'}")
