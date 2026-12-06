"""GridSense forecast service.

Run (from services/forecast, with the venv active):
    uvicorn app.main:app --port 8001
"""
from fastapi import FastAPI

from app.core import errors
from app.core.settings import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="GridSense Forecast API", version="1.0.0")
    app.state.settings = settings
    errors.install(app)

    @app.get("/health", summary="Liveness")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
