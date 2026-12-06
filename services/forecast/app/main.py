"""GridSense forecast service.

Run (from services/forecast, with the venv active; see README.md):
    uvicorn app.main:app --port 8001 --env-file .env
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import system
from app.api.v1 import forecast
from app.core import errors, metrics
from app.core.settings import Settings
from app.repositories.forecast_data import ProcessedFileRepository
from app.services.accuracy import AccuracyService
from app.services.inference import ForecastService, resolve_as_of

log = logging.getLogger("forecast.api")
if not log.handlers:                      # show request IDs and startup messages next to uvicorn's own log
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s:     [forecast] %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False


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
    """Runs once at startup: the model and data are loaded here, never per request."""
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
    _load(app, "accuracy", lambda: AccuracyService.build(settings))
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="GridSense Forecast API", version="1.0.0", lifespan=lifespan,
                  description="Day-ahead feeder load forecasts (LSTM). Contract: contracts/api/forecast.yaml")
    app.state.settings = settings
    app.state.load_errors = {}
    for name in ("forecaster", "repository", "as_of", "accuracy"):
        setattr(app.state, name, None)
    errors.install(app)
    metrics.install(app)                  # after errors: the outer layer, sees every final status
    app.include_router(system.router)
    app.include_router(forecast.router)
    return app


app = create_app()
