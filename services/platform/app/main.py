from fastapi import FastAPI

from app.api.health import router as health_router
from app.api.v1 import router as v1_router
from app.core.config import SERVICE_VERSION
from app.core.errors import register_error_handlers
from app.core.request_id import add_request_id


def create_app() -> FastAPI:
    app = FastAPI(title="GridSense Platform Service", version=SERVICE_VERSION)
    add_request_id(app)
    register_error_handlers(app)
    app.include_router(health_router)
    app.include_router(v1_router, prefix="/api/v1")
    return app


app = create_app()
