"""Anomaly use cases; deliberately independent of FastAPI."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from app.repositories.score_repository import ScoreRepository
from app.services.exceptions import FeedbackConflictError, MeterNotFoundError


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
        version = items[0]["model_version"] if items else "stub-0.1.0"
        return {"items": items, "model_version": version}

    def get_anomaly(self, meter_id: str) -> dict[str, Any]:
        detail = self._repository.get_detail(meter_id)
        if detail is None:
            raise MeterNotFoundError(meter_id)
        return detail

    def record_feedback(
        self,
        meter_id: str,
        inspected_on: date,
        inspector: str,
        outcome: str,
        notes: str | None,
    ) -> tuple[dict[str, Any], bool]:
        if not self._repository.has_meter(meter_id):
            raise ValueError("feedback meter_id is not present in the stub fixtures")
        return self._repository.record_feedback(
            meter_id, inspected_on, inspector, outcome, notes
        )


__all__ = ["AnomalyService", "FeedbackConflictError", "MeterNotFoundError"]
