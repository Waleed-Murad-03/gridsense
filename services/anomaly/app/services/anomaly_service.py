"""Anomaly use cases; deliberately independent of FastAPI."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.repositories.score_repository import ScoreRepository
from app.services.exceptions import MeterNotFoundError, ScoreTimestampUnavailableError


class AnomalyService:
    def __init__(self, repository: ScoreRepository) -> None:
        self._repository = repository

    def list_anomalies(
        self,
        feeder_id: str | None,
        top_k: int,
        since: datetime | None,
    ) -> dict[str, Any]:
        items = self._repository.list_scores(feeder_id, top_k, since)
        return {"items": items, "model_version": self._repository.model_version}

    def get_anomaly(self, meter_id: str) -> dict[str, Any]:
        detail = self._repository.get_detail(meter_id)
        if detail is None:
            raise MeterNotFoundError(meter_id)
        return detail

__all__ = ["AnomalyService", "MeterNotFoundError"]
