"""Inspection-feedback use cases, separate from HTTP and storage details."""

from datetime import date
from typing import Any

from app.repositories.feedback_repository import FeedbackRepository
from app.repositories.score_repository import ScoreRepository


class FeedbackService:
    def __init__(
        self,
        score_repository: ScoreRepository,
        feedback_repository: FeedbackRepository,
    ) -> None:
        self._score_repository = score_repository
        self._feedback_repository = feedback_repository

    def record_feedback(
        self,
        meter_id: str,
        inspected_on: date,
        inspector: str,
        outcome: str,
        notes: str | None,
        submitted_by: str,
    ) -> tuple[dict[str, Any], bool]:
        if not self._score_repository.has_meter(meter_id):
            raise ValueError("feedback meter_id is not present in score data")
        return self._feedback_repository.record_feedback(
            meter_id=meter_id,
            inspected_on=inspected_on,
            inspector=inspector,
            outcome=outcome,
            notes=notes,
            submitted_by=submitted_by,
            model_version=self._score_repository.model_version,
        )
