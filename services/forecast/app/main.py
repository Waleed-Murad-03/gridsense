"""GridSense forecast service.

Run (from services/forecast, with the venv active):
    uvicorn app.main:app --port 8001
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core import errors
from app.core.settings import Settings
from app.repositories.forecast_data import ProcessedFileRepository
from app.services.inference import ForecastService, resolve_as_of

log = logging.getLogger("forecast.api")


def _load(app: FastAPI, name: str, loader):
    """Load one dependency; on failure keep the service alive and report it in /ready."""
    try:
        setattr(app.state, name, loader())
        log.info("loaded %s", name)
    except Exception as exc:  # noqa: BLE001 - any failure must show up in /ready, not crash /health
        setattr(app.state, name, None)
        app.state.load_errors[name] = f"{type(exc).__name__}: {exc}"
        log.error("could not load %s: %s", name, exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    app.state.load_errors = {}
    if settings.uses_dev_secret:
        log.warning("using the development JWT secret: local use only (set FORECAST_JWT_SECRET)")
    _load(app, "forecaster", lambda: ForecastService.load(settings))
    _load(app, "repository", lambda: ProcessedFileRepository(settings.data_dir))
    app.state.as_of = None
    if app.state.forecaster and app.state.repository:
        _load(app, "as_of", lambda: resolve_as_of(settings.as_of, app.state.repository, app.state.forecaster))
    if app.state.as_of is not None:
        log.info("forecast time (as of) = %s UTC = %s India time", app.state.as_of,
                 app.state.as_of.tz_convert("Asia/Kolkata"))
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="GridSense Forecast API", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.load_errors = {}
    errors.install(app)

    @app.get("/health", summary="Liveness")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
