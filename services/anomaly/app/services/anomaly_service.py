"""Anomaly use cases; deliberately independent of FastAPI."""

from __future__ import annotations

from datetime import datetime
from random import Random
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
        *,
        inspection_queue: bool = False,
    ) -> dict[str, Any]:
        items = self._repository.list_scores(
            feeder_id, None if inspection_queue else top_k, since
        )
        if inspection_queue and items:
            capacity = min(top_k, len(items))
            audit_count = min(5, capacity) if top_k >= 20 else 0
            ranked_count = capacity - audit_count
            ranked = items[:ranked_count]
            remaining = items[ranked_count:]
            seed = f"{items[0]['run_id']}:{top_k}"
            audit = Random(seed).sample(remaining, k=audit_count)
            items = [
                {**item, "selection_method": "top_ranked"} for item in ranked
            ] + [
                {**item, "selection_method": "random_exploration"}
                for item in sorted(audit, key=lambda item: item["rank"])
            ]
        result: dict[str, Any] = {"items": items, "model_version": self._repository.model_version}
        if self._repository.readings_through is not None:
            result["readings_through"] = self._repository.readings_through
        return result

    def get_anomaly(self, meter_id: str) -> dict[str, Any]:
        detail = self._repository.get_detail(meter_id)
        if detail is None:
            raise MeterNotFoundError(meter_id)
        return detail

__all__ = ["AnomalyService", "MeterNotFoundError"]
