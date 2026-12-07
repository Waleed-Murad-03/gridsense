from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app.core.config import DATA_DIR
from app.services.complaints import ComplaintLog
from app.services.feeder_lookup import FeederLookup
from app.services.operations import IST, OperationsData
from app.services.service_clients import ServiceClients
from app.services.tools import MAX_TOOL_CALLS, ToolContext, build_tools
from stubs.main import app as stub_app

ALLOWED = {
    "get_feeder_status",
    "get_nearby_complaints",
    "get_crew_availability",
    "get_forecast",
    "get_anomaly_flags",
    "ask_knowledge",
}


@pytest.fixture(scope="module")
def data():
    lookup = FeederLookup.from_csv(DATA_DIR / "feeders.csv")
    return OperationsData.from_csv(DATA_DIR), ComplaintLog.from_csv(DATA_DIR, lookup)


@pytest.fixture
def ctx(data):
    ops, complaints = data
    with TestClient(stub_app) as http:
        url = "http://testserver"
        services = ServiceClients(url, url, url, http=http)
        yield ToolContext(
            ops=ops,
            complaints=complaints,
            services=services,
            # During the real F03 burst on 21 January 2023.
            complaint_time=datetime(2023, 1, 21, 18, 6, 28, tzinfo=IST),
        )


def tools_by_name(ctx):
    return {t.name: t for t in build_tools(ctx)}


def test_only_allow_listed_tools_exist(ctx):
    names = set(tools_by_name(ctx))
    assert names == ALLOWED
    assert not any("dispatch" in name for name in names)


def test_nearby_complaints_tool_uses_the_complaint_time(ctx):
    result = tools_by_name(ctx)["get_nearby_complaints"].invoke({"feeder_id": "F03"})
    assert result["probable_feeder_outage"] is True


def test_every_call_is_recorded(ctx):
    tools = tools_by_name(ctx)
    tools["get_feeder_status"].invoke({"feeder_id": "F03"})
    tools["get_crew_availability"].invoke({"zone": "Z1", "skill": "line"})
    assert [record.tool for record in ctx.trace] == [
        "get_feeder_status",
        "get_crew_availability",
    ]
    assert all(record.ok for record in ctx.trace)


def test_bad_argument_returns_error_instead_of_crashing(ctx):
    result = tools_by_name(ctx)["get_forecast"].invoke({"feeder_id": "F99"})
    assert "error" in result
    assert ctx.trace[-1].ok is False


def test_step_budget_is_enforced(ctx):
    tool = tools_by_name(ctx)["get_feeder_status"]
    for _ in range(MAX_TOOL_CALLS):
        tool.invoke({"feeder_id": "F03"})
    result = tool.invoke({"feeder_id": "F03"})
    assert "budget" in result["error"]
