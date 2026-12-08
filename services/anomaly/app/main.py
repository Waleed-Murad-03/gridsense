import csv
import logging
import zlib
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.health import router as health_router
from app.api.v1 import router as v1_router
from app.core.config import SERVICE_VERSION
from app.core.errors import register_error_handlers
from app.core.request_id import add_request_id
from app.core.settings import Settings
from app.repositories.feedback_repository import (
    FeedbackRepository,
    FeedbackRepositoryError,
    SQLiteFeedbackRepository,
)
from app.repositories.history_repository import MeterHistoryRepository
from app.repositories.score_repository import (
    CsvScoreRepository,
    ScoreRepository,
    ScoreRepositoryLoadError,
)

LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.registry_run_id = None
    history_path = app.state.settings.history_csv_path
    app.state.score_load_error = None
    app.state.feedback_load_error = None
    if app.state.score_repository is None:
        settings = app.state.settings
        try:
            if settings.model_source == "registry":
                from app.core.model_store import load_champion

                model, repository, run_id, history_path = load_champion(settings)
                app.state.model = model
                app.state.score_repository = repository
                app.state.registry_run_id = run_id
            else:
                app.state.score_repository = CsvScoreRepository(
                    score_csv_path=settings.score_csv_path,
                    meter_csv_path=settings.meter_csv_path,
                    flags_csv_path=settings.flags_csv_path,
                )
        except ScoreRepositoryLoadError as exc:
            app.state.score_load_error = str(exc)
            LOGGER.error("Anomaly score data could not be loaded: %s", exc)
    if app.state.feedback_repository is None:
        try:
            app.state.feedback_repository = SQLiteFeedbackRepository(
                app.state.settings.feedback_db_path
            )
        except FeedbackRepositoryError as exc:
            app.state.feedback_load_error = str(exc)
            LOGGER.error("Anomaly feedback storage could not be initialized: %s", exc)
    app.state.history_repository = None
    try:
        app.state.history_repository = MeterHistoryRepository(
            history_path
        )
    except (OSError, ValueError, EOFError, csv.Error, zlib.error) as exc:
        LOGGER.warning("Daily meter history could not be loaded: %s", exc)
    yield
    app.state.model = None


def create_app(
    settings: Settings | None = None,
    score_repository: ScoreRepository | None = None,
    feedback_repository: FeedbackRepository | None = None,
) -> FastAPI:
    app = FastAPI(
        title="GridSense Anomaly API",
        version=SERVICE_VERSION,
        description=(
            "Anomaly rankings from validated pipeline CSV outputs. Contract: "
            "contracts/api/anomaly.yaml."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings or Settings.from_env()
    app.state.score_repository = score_repository
    app.state.feedback_repository = feedback_repository
    app.state.score_load_error = None
    app.state.feedback_load_error = None
    add_request_id(app)
    register_error_handlers(app)
    app.include_router(health_router)
    app.include_router(v1_router, prefix="/api/v1")
    return app


app = create_app()
