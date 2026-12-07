from fastapi import APIRouter, Request

from app.core.config import SERVICE_NAME, SERVICE_VERSION
from app.core.errors import APIError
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
def ready(request: Request) -> StatusOut:
    missing = []
    if getattr(request.app.state, "score_repository", None) is None:
        missing.append(getattr(request.app.state, "score_load_error", None))
    if getattr(request.app.state, "feedback_repository", None) is None:
        missing.append(getattr(request.app.state, "feedback_load_error", None))
    missing = [message for message in missing if message]
    if (
        getattr(request.app.state, "score_repository", None) is None
        or getattr(request.app.state, "feedback_repository", None) is None
    ):
        raise APIError(
            503,
            "not_ready",
            "; ".join(missing) or "a required repository is unavailable",
        )
    return StatusOut(status="ready")


@router.get(
    "/model-info",
    response_model=ModelInfoOut,
    responses={503: {"description": "score data unavailable", "model": ErrorOut}},
)
def model_info(request: Request) -> ModelInfoOut:
    repository = getattr(request.app.state, "score_repository", None)
    if repository is None:
        message = getattr(request.app.state, "score_load_error", None)
        raise APIError(
            503,
            "score_data_unavailable",
            message or "score repository is unavailable",
        )
    return ModelInfoOut(
        service=SERVICE_NAME,
        version=SERVICE_VERSION,
        model_version=repository.model_version,
        stub=repository.is_stub,
    )
