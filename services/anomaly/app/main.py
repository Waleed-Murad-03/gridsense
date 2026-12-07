from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.health import router as health_router
from app.api.v1 import router as v1_router
from app.core.config import MODEL_VERSION, SERVICE_VERSION
from app.core.errors import register_error_handlers
from app.core.request_id import add_request_id
from app.core.settings import Settings
from app.repositories.score_repository import ScoreRepository, StubScoreRepository


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.model_version = MODEL_VERSION
    yield
    app.state.model = None


def create_app(
    settings: Settings | None = None,
    score_repository: ScoreRepository | None = None,
) -> FastAPI:
    app = FastAPI(
        title="GridSense Anomaly API",
        version=SERVICE_VERSION,
        description=(
            "Deterministic anomaly API stub. Contract: "
            "contracts/api/anomaly.yaml."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings or Settings.from_env()
    app.state.score_repository = score_repository or StubScoreRepository()
    add_request_id(app)
    register_error_handlers(app)
    app.include_router(health_router)
    app.include_router(v1_router, prefix="/api/v1")
    return app


app = create_app()
