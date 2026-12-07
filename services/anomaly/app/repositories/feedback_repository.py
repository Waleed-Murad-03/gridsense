"""Persistent inspection-feedback repository and replaceable interface."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from app.services.exceptions import FeedbackConflictError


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


class SQLiteFeedbackRepository:
    """SQLite-backed local store; writes are transactional and idempotent."""

    _OUTCOMES = {"confirmed", "false_positive", "no_issue", "access_denied"}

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
        if outcome not in self._OUTCOMES:
            raise ValueError(f"outcome must be one of {sorted(self._OUTCOMES)}")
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
                result = self._to_response(existing, created=False)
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
            return self._to_response(record, created=True), True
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
            return [self._to_training_record(row) for row in rows]
        except sqlite3.Error as exc:
            raise FeedbackRepositoryError(
                f"could not read inspection feedback: {exc}"
            ) from exc
        finally:
            connection.close()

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

    @staticmethod
    def _to_response(row: sqlite3.Row, *, created: bool) -> dict[str, Any]:
        outcome = row["outcome"]
        return {
            "inspection_id": row["inspection_id"],
            "label_id": row["inspection_id"],
            "status": "recorded",
            "created": created,
            "used_for_training": outcome != "access_denied",
            "meter_id": row["meter_id"],
            "inspected_on": row["inspected_on"],
            "inspector": row["inspector"],
            "outcome": outcome,
            "notes": row["notes"],
            "model_version": row["model_version"],
        }

    @staticmethod
    def _to_training_record(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "inspection_id": row["inspection_id"],
            "meter_id": row["meter_id"],
            "outcome": row["outcome"],
            "inspector": row["inspector"],
            "inspected_on": row["inspected_on"],
            "notes": row["notes"],
            "submitted_by": row["submitted_by"],
            "model_version": row["model_version"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "source": "api_feedback",
        }
