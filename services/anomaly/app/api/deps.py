from fastapi import Depends, Request

from app.core.errors import APIError
from app.repositories.feedback_repository import FeedbackRepository
from app.repositories.history_repository import MeterHistoryRepository
from app.repositories.score_repository import ScoreRepository
from app.services.anomaly_service import AnomalyService
from app.services.feedback_service import FeedbackService


def get_score_repository(request: Request) -> ScoreRepository:
    repository = getattr(request.app.state, "score_repository", None)
    if repository is None:
        message = getattr(request.app.state, "score_load_error", None)
        if not message:
            message = "score repository is unavailable"
        raise APIError(503, "score_data_unavailable", message)
    return repository


def get_anomaly_service(
    repository: ScoreRepository = Depends(get_score_repository),
) -> AnomalyService:
    return AnomalyService(repository)


def get_history_repository(request: Request) -> MeterHistoryRepository:
    repository = request.app.state.history_repository
    if repository is None:
        raise APIError(
            503, "history_data_unavailable",
            "Daily meter history could not be loaded. Check the generated history file.",
        )
    return repository


def get_feedback_repository(request: Request) -> FeedbackRepository:
    repository = getattr(request.app.state, "feedback_repository", None)
    if repository is None:
        message = getattr(request.app.state, "feedback_load_error", None)
        if not message:
            message = "feedback repository is unavailable"
        raise APIError(503, "feedback_storage_unavailable", message)
    return repository


def get_feedback_service(
    score_repository: ScoreRepository = Depends(get_score_repository),
    feedback_repository: FeedbackRepository = Depends(get_feedback_repository),
) -> FeedbackService:
    return FeedbackService(score_repository, feedback_repository)
