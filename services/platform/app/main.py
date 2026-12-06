from fastapi import FastAPI

from app.api.health import router as health_router
from app.core.config import SERVICE_VERSION


def create_app() -> FastAPI:
    app = FastAPI(title="GridSense Platform Service", version=SERVICE_VERSION)
    app.include_router(health_router)
    return app


app = create_app()
