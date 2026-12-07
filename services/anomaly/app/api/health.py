from fastapi import APIRouter, Request

from app.core.config import MODEL_VERSION, SERVICE_NAME, SERVICE_VERSION
from app.schemas.anomaly import ErrorOut
from app.schemas.health import ModelInfoOut, StatusOut

router = APIRouter(tags=["health"])


@router.get("/health", response_model=StatusOut)
def health() -> StatusOut:
    return StatusOut(status="ok")


@router.get(
    "/ready",
    response_model=StatusOut,
    responses={503: {"description": "not ready", "model": ErrorOut}},
)
def ready() -> StatusOut:
    return StatusOut(status="ready")


@router.get("/model-info", response_model=ModelInfoOut)
def model_info(request: Request) -> ModelInfoOut:
    return ModelInfoOut(
        service=SERVICE_NAME,
        version=SERVICE_VERSION,
        model_version=MODEL_VERSION,
        stub=True,
    )
