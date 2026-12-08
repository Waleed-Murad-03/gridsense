import httpx
import pytest
from fastapi.testclient import TestClient

from app.services.service_clients import TOOL_TIMEOUT_SECONDS, ServiceClients
from stubs.main import app as stub_app


def clients_with(http: httpx.Client) -> ServiceClients:
    url = "http://testserver"
    return ServiceClients(
        forecast_url=url, anomaly_url=url, knowledge_url=url, http=http
    )


@pytest.fixture
def clients():
    # The real client code, talking to the stub services.
    with TestClient(stub_app) as http:
        yield clients_with(http)


def down_transport(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def broken_transport(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, json={"code": "internal_error"})


def test_forecast_from_stub(clients):
    answer = clients.forecast("F03")
    assert answer.available is True
    assert len(answer.data["points"]) == 24


def test_anomaly_flags_from_stub(clients):
    answer = clients.anomaly_flags("F03", top_k=1)
    assert answer.available is True
    assert len(answer.data["items"]) == 1


def test_knowledge_from_stub(clients):
    answer = clients.ask_knowledge("What does SOP-01 say about complaint clusters?")
    assert answer.available is True
    assert answer.data["citations"]


def test_service_down_gives_degraded_answer():
    clients = clients_with(httpx.Client(transport=httpx.MockTransport(down_transport)))
    answer = clients.forecast("F03")
    assert answer.available is False
    assert "unavailable" in answer.note
    assert "not estimated" in answer.note


def test_server_error_gives_degraded_answer():
    clients = clients_with(
        httpx.Client(transport=httpx.MockTransport(broken_transport))
    )
    answer = clients.ask_knowledge("What does SOP-03 say?")
    assert answer.available is False
    assert "500" in answer.note
    assert "manual lookup" in answer.note


def test_invalid_feeder_is_rejected_before_calling(clients):
    with pytest.raises(ValueError):
        clients.forecast("F99")


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_bad_question_is_rejected(clients, question):
    with pytest.raises(ValueError):
        clients.ask_knowledge(question)


def test_default_client_has_a_timeout():
    clients = ServiceClients("http://a", "http://b", "http://c")
    assert clients._http.timeout.read == TOOL_TIMEOUT_SECONDS


def test_calls_send_the_service_token():
    seen = {}

    def capture(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("Authorization")
        return httpx.Response(200, json={"items": []})

    clients = ServiceClients(
        "http://f",
        "http://a",
        "http://k",
        http=httpx.Client(transport=httpx.MockTransport(capture)),
        token=lambda: "tok-1",
    )
    clients.anomaly_flags("F03")
    assert seen["auth"] == "Bearer tok-1"


def test_rejected_token_gives_degraded_answer():
    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"code": "http_401"})

    clients = clients_with(httpx.Client(transport=httpx.MockTransport(refuse)))
    answer = clients.forecast("F03")
    assert answer.available is False
    assert "401" in answer.note


def test_service_token_is_an_operator_token(monkeypatch):
    import jwt

    from app.services.service_clients import service_token

    secret = "test-secret-that-is-at-least-32-characters-long"
    monkeypatch.setenv("JWT_SECRET", secret)
    claims = jwt.decode(service_token(), secret, algorithms=["HS256"])
    assert claims["sub"] == "agent-service"
    assert claims["role"] == "operator"
    monkeypatch.setenv("JWT_SECRET", "")
    assert service_token() is None
