from fastapi import FastAPI

from app.schemas.health import ModelInfoOut, StatusOut

SERVICE_NAME = "platform"
SERVICE_VERSION = "0.1.0"


def create_app() -> FastAPI:
    app = FastAPI(title="GridSense Platform Service", version=SERVICE_VERSION)

    @app.get("/health", response_model=StatusOut)
    def health() -> StatusOut:
        return StatusOut(status="ok")

    @app.get("/ready", response_model=StatusOut)
    def ready() -> StatusOut:
        return StatusOut(status="ready")

    @app.get("/model-info", response_model=ModelInfoOut)
    def model_info() -> ModelInfoOut:
        return ModelInfoOut(
            service=SERVICE_NAME,
            version=SERVICE_VERSION,
            model_version=None,
        )

    return app


app = create_app()
