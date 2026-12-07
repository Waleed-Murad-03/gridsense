"""Data access interface and in-memory implementation for the API stub."""

from __future__ import annotations

from datetime import date, datetime
from threading import Lock
from typing import Any, Protocol
from uuid import uuid4

from app.services.exceptions import FeedbackConflictError
from app.stub.fixtures import MODEL_VERSION, SCORE_BY_METER, get_score_records


class ScoreRepository(Protocol):
    def list_scores(
        self,
        feeder_id: str | None,
        top_k: int,
        since: datetime | None,
    ) -> list[dict[str, Any]]: ...

    def get_detail(self, meter_id: str) -> dict[str, Any] | None: ...

    def has_meter(self, meter_id: str) -> bool: ...

    def record_feedback(
        self,
        meter_id: str,
        inspected_on: date,
        inspector: str,
        outcome: str,
        notes: str | None,
    ) -> tuple[dict[str, Any], bool]: ...


class StubScoreRepository:
    """Serve fixed scores and keep feedback in memory for this process only."""

    def __init__(self) -> None:
        self._scores = get_score_records()
        self._feedback: dict[tuple[str, date, str], dict[str, Any]] = {}
        self._lock = Lock()

    def list_scores(
        self,
        feeder_id: str | None,
        top_k: int,
        since: datetime | None,
    ) -> list[dict[str, Any]]:
        rows = list(self._scores)
        if feeder_id is not None:
            rows = [row for row in rows if row["feeder_id"] == feeder_id]
        if since is not None:
            cutoff = since
            if cutoff.tzinfo is None:
                cutoff = cutoff.replace(tzinfo=self._scores[0]["scored_at"].tzinfo)
            rows = [row for row in rows if row["scored_at"] >= cutoff]
        return rows[:top_k]

    def get_detail(self, meter_id: str) -> dict[str, Any] | None:
        for row in self._scores:
            if row["meter_id"] == meter_id:
                return row
        return None

    def has_meter(self, meter_id: str) -> bool:
        return meter_id in SCORE_BY_METER

    def record_feedback(
        self,
        meter_id: str,
        inspected_on: date,
        inspector: str,
        outcome: str,
        notes: str | None,
    ) -> tuple[dict[str, Any], bool]:
        key = (meter_id, inspected_on, inspector)
        with self._lock:
            existing = self._feedback.get(key)
            if existing is not None:
                if existing["outcome"] != outcome:
                    raise FeedbackConflictError(
                        "this inspection key already has a different outcome"
                    )
                retry = dict(existing)
                retry["created"] = False
                return retry, False

            label_id = str(uuid4())
            created = {
                "inspection_id": label_id,
                "label_id": label_id,
                "status": "recorded",
                "created": True,
                "used_for_training": outcome != "access_denied",
                "meter_id": meter_id,
                "inspected_on": inspected_on,
                "inspector": inspector,
                "outcome": outcome,
                "notes": notes,
                "model_version": MODEL_VERSION,
            }
            self._feedback[key] = created
            return dict(created), True
