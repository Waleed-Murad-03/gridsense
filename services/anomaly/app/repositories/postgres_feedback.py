"""Store feedback in the shared PostgreSQL inspection_labels table."""

from datetime import date
from typing import Any
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row

from app.repositories.feedback_repository import (
    OUTCOMES,
    FeedbackRepositoryError,
    feedback_response,
    training_record,
)
from app.services.exceptions import FeedbackConflictError


_COLUMNS = """
    inspection_id, meter_id, inspected_on, outcome, inspector, notes,
    submitted_by, model_version, created_at, updated_at
"""
_INSERT = f"""
    INSERT INTO inspection_labels ({_COLUMNS})
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, statement_timestamp(), statement_timestamp())
    ON CONFLICT (meter_id, inspected_on, inspector) DO NOTHING
"""


class PostgresFeedbackRepository:
    """Use one short transaction per operation and never change shared schema."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url
        try:
            with self._connect() as connection:
                # EXPLAIN checks the write privilege and retry index without inserting a row.
                connection.execute(
                    f"EXPLAIN {_INSERT}",
                    ("", "", date.min, "confirmed", "", None, "", ""),
                )
                connection.execute(f"SELECT {_COLUMNS} FROM inspection_labels LIMIT 0")
        except psycopg.Error:
            raise FeedbackRepositoryError(
                "PostgreSQL feedback is unavailable or the inspection_labels migration is missing"
            ) from None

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
        try:
            with self._connect() as connection:
                record = connection.execute(
                    f"{_INSERT} RETURNING {_COLUMNS}",
                    (
                        str(uuid4()), meter_id, inspected_on, outcome, inspector,
                        notes, submitted_by, model_version,
                    ),
                ).fetchone()
                if record is not None:
                    return feedback_response(record, created=True), True
                # A separate READ COMMITTED statement sees any concurrent winning insert.
                existing = connection.execute(
                    f"""SELECT {_COLUMNS} FROM inspection_labels
                        WHERE meter_id = %s AND inspected_on = %s AND inspector = %s""",
                    (meter_id, inspected_on, inspector),
                ).fetchone()
                if existing is None:
                    raise FeedbackRepositoryError("PostgreSQL feedback disappeared during a retry")
                if (existing["outcome"], existing["notes"]) != (outcome, notes):
                    raise FeedbackConflictError("this inspection key already has different feedback data")
                return feedback_response(existing, created=False), False
        except psycopg.Error:
            raise FeedbackRepositoryError("could not persist inspection feedback in PostgreSQL") from None

    def list_feedback(self) -> list[dict[str, Any]]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    f"SELECT {_COLUMNS} FROM inspection_labels ORDER BY inspected_on, created_at, inspection_id",
                ).fetchall()
                return [training_record(row) for row in rows]
        except psycopg.Error:
            raise FeedbackRepositoryError("could not read inspection feedback from PostgreSQL") from None

    def latest_outcomes(self, meter_ids: list[str]) -> list[dict[str, Any]]:
        try:
            with self._connect() as connection:
                return connection.execute(
                    """
                    SELECT DISTINCT ON (meter_id) meter_id, outcome, inspected_on
                    FROM inspection_labels WHERE meter_id = ANY(%s)
                    ORDER BY meter_id, inspected_on DESC NULLS LAST,
                             created_at DESC NULLS LAST, inspection_id DESC
                    """,
                    (meter_ids,),
                ).fetchall()
        except psycopg.Error:
            raise FeedbackRepositoryError("could not read saved inspection outcomes") from None

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        connection = psycopg.connect(
            self._database_url,
            row_factory=dict_row,
            connect_timeout=5,
        )
        try:
            connection.isolation_level = psycopg.IsolationLevel.READ_COMMITTED
            connection.execute("SET LOCAL statement_timeout = '5s'")
        except psycopg.Error:
            connection.close()
            raise
        return connection
