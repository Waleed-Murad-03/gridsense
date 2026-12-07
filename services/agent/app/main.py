from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.health import router as health_router
from app.api.v1 import router as v1_router
from app.core.config import (
    ANOMALY_URL,
    DATA_DIR,
    FORECAST_URL,
    KNOWLEDGE_URL,
    OPENAI_MODEL,
    SERVICE_VERSION,
)
from app.core.errors import register_error_handlers
from app.core.request_id import add_request_id
from app.services.agent import AGENT_PROMPT_VERSION, make_llm
from app.services.complaints import ComplaintLog
from app.services.extractor import PROMPT_VERSION, build_extractor
from app.services.feeder_lookup import FeederLookup
from app.services.operations import OperationsData
from app.services.run_store import RunStore
from app.services.service_clients import ServiceClients
from app.services.triage import TriageService


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: load data and connect to the language model.
    lookup = FeederLookup.from_csv(DATA_DIR / "feeders.csv")
    try:
        extractor, llm = build_extractor(OPENAI_MODEL), make_llm(OPENAI_MODEL)
    except Exception:
        # No key or provider problem: every complaint escalates to manual triage.
        extractor, llm = None, None
    app.state.triage = TriageService(
        lookup=lookup,
        ops=OperationsData.from_csv(DATA_DIR),
        complaints=ComplaintLog.from_csv(DATA_DIR, lookup),
        services=ServiceClients(FORECAST_URL, ANOMALY_URL, KNOWLEDGE_URL),
        extractor=extractor,
        llm=llm,
        store=RunStore(),
        model_name=OPENAI_MODEL,
    )
    app.state.model = None
    app.state.model_version = (
        f"{OPENAI_MODEL} ({PROMPT_VERSION}, {AGENT_PROMPT_VERSION})"
    )
    yield
    app.state.model = None


def create_app() -> FastAPI:
    app = FastAPI(
        title="GridSense Operations Agent",
        version=SERVICE_VERSION,
        lifespan=lifespan,
    )
    add_request_id(app)
    register_error_handlers(app)
    app.include_router(health_router)
    app.include_router(v1_router, prefix="/api/v1")
    return app


app = create_app()
