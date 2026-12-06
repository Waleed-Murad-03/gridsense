from fastapi import FastAPI

SERVICE_NAME = "platform"
SERVICE_VERSION = "0.1.0"


def create_app() -> FastAPI:
    app = FastAPI(title="GridSense Platform Service", version=SERVICE_VERSION)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict[str, str]:
        return {"status": "ready"}

    @app.get("/model-info")
    def model_info() -> dict[str, str | None]:
        return {
            "service": SERVICE_NAME,
            "version": SERVICE_VERSION,
            "model_version": None,
        }

    return app


app = create_app()
