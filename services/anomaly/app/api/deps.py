from fastapi import Depends, Request

from app.core.errors import APIError
from app.repositories.score_repository import ScoreRepository
from app.services.anomaly_service import AnomalyService


def get_score_repository(request: Request) -> ScoreRepository:
    repository = getattr(request.app.state, "score_repository", None)
    if repository is None:
        raise APIError(503, "not_ready", "score repository is unavailable")
    return repository


def get_anomaly_service(
    repository: ScoreRepository = Depends(get_score_repository),
) -> AnomalyService:
    return AnomalyService(repository)
