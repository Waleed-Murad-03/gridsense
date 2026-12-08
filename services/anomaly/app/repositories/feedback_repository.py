"""Persistent inspection-feedback repository and replaceable interface."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Protocol
from uuid import uuid4

from app.services.exceptions import FeedbackConflictError

if TYPE_CHECKING:
    from app.core.settings import Settings

OUTCOMES = {"confirmed", "false_positive", "no_issue", "access_denied"}


class FeedbackRepositoryError(RuntimeError):
    """Raised when persistent feedback storage cannot be read or written."""


class FeedbackRepository(Protocol):
    def record_feedback(
        self,
        meter_id: str,
        inspected_on: date,
        inspector: str,
        outcome: str,
        notes: str | None,
        submitted_by: str,
        model_version: str,
    ) -> tuple[dict[str, Any], bool]: ...

    def list_feedback(self) -> list[dict[str, Any]]: ...

    def latest_outcomes(self, meter_ids: list[str]) -> list[dict[str, Any]]: ...


def feedback_repository_for(settings: Settings) -> FeedbackRepository:
    if settings.database_url:
        try:
            from app.repositories.postgres_feedback import PostgresFeedbackRepository
        except ImportError:
            raise FeedbackRepositoryError("the PostgreSQL feedback driver is unavailable") from None

        return PostgresFeedbackRepository(settings.database_url)
    return SQLiteFeedbackRepository(settings.feedback_db_path)


def feedback_response(row: Mapping[str, Any], *, created: bool) -> dict[str, Any]:
    record = training_record(row)
    return {
        **{key: record[key] for key in (
            "inspection_id", "meter_id", "inspected_on", "inspector", "outcome", "notes", "model_version",
        )},
        "label_id": record["inspection_id"],
        "status": "recorded",
        "created": created,
        "used_for_training": record["outcome"] != "access_denied",
    }


def training_record(row: Mapping[str, Any]) -> dict[str, Any]:
    record = {
        key: row[key] for key in (
            "inspection_id", "meter_id", "outcome", "inspector", "inspected_on", "notes",
            "submitted_by", "model_version", "created_at", "updated_at",
        )
    }
    if isinstance(record["inspected_on"], date):
        record["inspected_on"] = record["inspected_on"].isoformat()
    for key in ("created_at", "updated_at"):
        if isinstance(record[key], datetime):
            record[key] = record[key].astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    record["source"] = "api_feedback"
    return record


class SQLiteFeedbackRepository:
    """SQLite-backed local store; writes are transactional and idempotent."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = self._connect()
            try:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS inspection_feedback (
                        inspection_id TEXT PRIMARY KEY,
                        meter_id TEXT NOT NULL,
                        outcome TEXT NOT NULL CHECK (
                            outcome IN (
                                'confirmed',
                                'false_positive',
                                'no_issue',
                                'access_denied'
                            )
                        ),
                        inspector TEXT NOT NULL,
                        inspected_on TEXT NOT NULL,
                        notes TEXT,
                        submitted_by TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE (meter_id, inspected_on, inspector)
                    )
                    """
                )
            finally:
                connection.close()
        except (OSError, sqlite3.Error) as exc:
            raise FeedbackRepositoryError(
                f"could not initialize feedback database at {self.path}: {exc}"
            ) from exc

    def record_feedback(
        self,
        meter_id: str,
        inspected_on: date,
        inspector: str,
        outcome: str,
        notes: str | None,
        submitted_by: str,
        model_version: str,
    ) -> tuple[dict[str, Any], bool]:
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {sorted(OUTCOMES)}")
        key = (meter_id, inspected_on.isoformat(), inspector)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT * FROM inspection_feedback
                WHERE meter_id = ? AND inspected_on = ? AND inspector = ?
                """,
                key,
            ).fetchone()
            if existing is not None:
                if existing["outcome"] != outcome or existing["notes"] != notes:
                    raise FeedbackConflictError(
                        "this inspection key already has different feedback data"
                    )
                result = feedback_response(dict(existing), created=False)
                connection.commit()
                return result, False

            inspection_id = str(uuid4())
            created_at = self._utc_now()
            connection.execute(
                """
                INSERT INTO inspection_feedback (
                    inspection_id, meter_id, outcome, inspector, inspected_on,
                    notes, submitted_by, model_version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inspection_id,
                    meter_id,
                    outcome,
                    inspector,
                    inspected_on.isoformat(),
                    notes,
                    submitted_by,
                    model_version,
                    created_at,
                    created_at,
                ),
            )
            record = connection.execute(
                "SELECT * FROM inspection_feedback WHERE inspection_id = ?",
                (inspection_id,),
            ).fetchone()
            connection.commit()
            return feedback_response(dict(record), created=True), True
        except FeedbackConflictError:
            connection.rollback()
            raise
        except sqlite3.Error as exc:
            connection.rollback()
            raise FeedbackRepositoryError(
                f"could not persist inspection feedback: {exc}"
            ) from exc
        finally:
            connection.close()

    def list_feedback(self) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT * FROM inspection_feedback
                ORDER BY inspected_on, created_at, inspection_id
                """
            ).fetchall()
            return [training_record(dict(row)) for row in rows]
        except sqlite3.Error as exc:
            raise FeedbackRepositoryError(
                f"could not read inspection feedback: {exc}"
            ) from exc
        finally:
            connection.close()

    def latest_outcomes(self, meter_ids: list[str]) -> list[dict[str, Any]]:
        placeholders = ", ".join("?" for _ in meter_ids)
        try:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    f"""
                    SELECT meter_id, outcome, inspected_on
                    FROM (
                        SELECT meter_id, outcome, inspected_on,
                               ROW_NUMBER() OVER (
                                   PARTITION BY meter_id
                                   ORDER BY inspected_on DESC, created_at DESC, inspection_id DESC
                               ) AS position
                        FROM inspection_feedback WHERE meter_id IN ({placeholders})
                    ) AS inspections
                    WHERE position = 1 ORDER BY meter_id
                    """,
                    meter_ids,
                ).fetchall()
            return [dict(row) for row in rows]
        except sqlite3.Error:
            raise FeedbackRepositoryError("could not read saved inspection outcomes") from None

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    @staticmethod
    def _utc_now() -> str:
        return (
            datetime.now(timezone.utc)
            .isoformat(timespec="microseconds")
            .replace("+00:00", "Z")
        )
