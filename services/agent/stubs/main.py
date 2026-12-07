"""Stub versions of the Forecast, Anomaly and Knowledge APIs.

They return fixed, plausible data in the exact shape of the contracts in
contracts/api/. The agent is built against them until the real services
are ready. Replacing a stub with the real service must need no change in
the agent, only a different base URL.

Run (from services/agent):  uvicorn stubs.main:app --port 8090
"""

from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from app.core.errors import register_error_handlers
from app.core.request_id import add_request_id

FEEDERS = {f"F{number:02d}" for number in range(1, 13)}
STUB_VERSION = "stub-0.1"
FORECAST_START = datetime(2024, 10, 1, tzinfo=timezone.utc)


# ---------- Shapes, copied from contracts/api/*.yaml ----------


class Point(BaseModel):
    target_ts: datetime
    predicted_kw: float


class Forecast(BaseModel):
    feeder_id: str
    model_version: str
    points: list[Point]


class Anomaly(BaseModel):
    meter_id: str
    score: float
    rank: int
    reasons: list[str]
    model_version: str
    run_id: str
    scored_at: datetime


class AnomalyList(BaseModel):
    items: list[Anomaly]
    model_version: str


class Question(BaseModel):
    question: str
    filters: dict = {}


class Citation(BaseModel):
    document: str
    section: str
    page: int
    score: float
    snippet: str


class Answer(BaseModel):
    answer: str
    refused: bool
    reason: str
    citations: list[Citation]
    index_version: str


# ---------- The stub app ----------

app = FastAPI(
    title="GridSense stubs (Forecast, Anomaly, Knowledge)", version=STUB_VERSION
)
add_request_id(app)
register_error_handlers(app)


def _check_feeder(feeder_id: str) -> None:
    if feeder_id not in FEEDERS:
        raise HTTPException(status_code=404, detail=f"unknown feeder {feeder_id}")


@app.get("/api/v1/forecast/{feeder_id}", response_model=Forecast, tags=["forecast"])
def get_forecast(
    feeder_id: str, horizon: int = Query(default=24, ge=1, le=168)
) -> Forecast:
    _check_feeder(feeder_id)
    points = [
        Point(
            target_ts=FORECAST_START + timedelta(hours=hour),
            predicted_kw=100.0 + 20.0 * (1 if 18 <= hour % 24 <= 22 else 0),
        )
        for hour in range(horizon)
    ]
    return Forecast(feeder_id=feeder_id, model_version=STUB_VERSION, points=points)


@app.get("/api/v1/anomalies", response_model=AnomalyList, tags=["anomaly"])
def get_anomalies(
    feeder_id: str | None = None, top_k: int = Query(default=10, ge=1, le=100)
) -> AnomalyList:
    if feeder_id is not None:
        _check_feeder(feeder_id)
    items = [
        Anomaly(
            meter_id="M000101",
            score=0.91,
            rank=1,
            reasons=["night_day_ratio far below peers", "zero_streak_max 18 hours"],
            model_version=STUB_VERSION,
            run_id="stub-run-1",
            scored_at=FORECAST_START,
        ),
        Anomaly(
            meter_id="M000102",
            score=0.74,
            rank=2,
            reasons=["week_change -0.45"],
            model_version=STUB_VERSION,
            run_id="stub-run-1",
            scored_at=FORECAST_START,
        ),
    ]
    return AnomalyList(items=items[:top_k], model_version=STUB_VERSION)


@app.post("/api/v1/ask", response_model=Answer, tags=["knowledge"])
def ask(question: Question) -> Answer:
    return Answer(
        answer="[STUB] Five or more complaints from one feeder area within 20 minutes "
        "indicate a probable feeder outage.",
        refused=False,
        reason="",
        citations=[
            Citation(
                document="SOP-01_outage_complaint_handling_v1.0.pdf",
                section="stub section",
                page=1,
                score=0.9,
                snippet="[STUB] placeholder text, not taken from the real document",
            )
        ],
        index_version=STUB_VERSION,
    )
