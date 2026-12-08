import os
from datetime import datetime, timedelta, timezone
from typing import Callable

import httpx
import jwt
from pydantic import BaseModel

from app.services.operations import check_feeder_id

# One slow service must not hang the agent (docs/tools.md).
TOOL_TIMEOUT_SECONDS = 5.0
MAX_QUESTION_LENGTH = 500


def service_token() -> str | None:
    """A 5-minute token so the agent may call the other services as an operator.

    Signed with the shared JWT_SECRET, like the Platform's login tokens.
    Without a secret (for example the stubs in tests) no token is sent.
    """
    secret = os.getenv("JWT_SECRET", "")
    if len(secret) < 32:
        return None
    expires = datetime.now(timezone.utc) + timedelta(minutes=5)
    claims = {"sub": "agent-service", "role": "operator", "exp": expires}
    return jwt.encode(claims, secret, algorithm="HS256")


class ServiceAnswer(BaseModel):
    service: str
    available: bool
    data: dict | None = None
    note: str | None = None


class ServiceClients:
    """Calls the Forecast, Anomaly and Knowledge APIs. Never crashes the agent."""

    def __init__(
        self,
        forecast_url: str,
        anomaly_url: str,
        knowledge_url: str,
        http: httpx.Client | None = None,
        token: Callable[[], str | None] = service_token,
    ):
        self._forecast_url = forecast_url.rstrip("/")
        self._anomaly_url = anomaly_url.rstrip("/")
        self._knowledge_url = knowledge_url.rstrip("/")
        self._http = http or httpx.Client(timeout=TOOL_TIMEOUT_SECONDS)
        self._token = token

    def _call(
        self, service: str, if_down: str, method: str, url: str, **options
    ) -> ServiceAnswer:
        token = self._token()
        if token:
            options["headers"] = {"Authorization": f"Bearer {token}"}
        try:
            response = self._http.request(method, url, **options)
            response.raise_for_status()
            return ServiceAnswer(service=service, available=True, data=response.json())
        except httpx.HTTPStatusError as error:
            problem = f"{service} returned status {error.response.status_code}"
        except httpx.HTTPError as error:  # cannot connect, timeout
            problem = f"{service} unavailable ({type(error).__name__})"
        return ServiceAnswer(
            service=service, available=False, note=f"{problem}. {if_down}"
        )

    def forecast(self, feeder_id: str) -> ServiceAnswer:
        feeder_id = check_feeder_id(feeder_id)
        return self._call(
            "forecast",
            "No forecast available; demand is not estimated.",
            "GET",
            f"{self._forecast_url}/api/v1/forecast/{feeder_id}",
            params={"horizon": 24},
        )

    def anomaly_flags(self, feeder_id: str, top_k: int = 5) -> ServiceAnswer:
        feeder_id = check_feeder_id(feeder_id)
        return self._call(
            "anomaly",
            "Anomaly context left out.",
            "GET",
            f"{self._anomaly_url}/api/v1/anomalies",
            params={"feeder_id": feeder_id, "top_k": top_k},
        )

    def ask_knowledge(self, question: str) -> ServiceAnswer:
        question = question.strip()
        if not question or len(question) > MAX_QUESTION_LENGTH:
            raise ValueError("question must be 1 to 500 characters")
        return self._call(
            "knowledge",
            "Procedure unverified; manual lookup recommended.",
            "POST",
            f"{self._knowledge_url}/api/v1/ask",
            json={"question": question},
        )
