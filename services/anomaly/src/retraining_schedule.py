"""Run one training and evaluation job per loaded calendar quarter."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from config import SUPERVISED_FEATURES

def label_trigger(total: int, confirmed: int, minimum: int = 20, minimum_confirmed: int = 5) -> bool:
    return total >= minimum and confirmed >= minimum_confirmed


def other_triggers(evidence: dict, as_of: date, new_labels: int) -> list[str]:
    """Interpret reviewed, comparable metrics supplied by the monthly load."""
    if not evidence:
        return []
    if evidence.get("as_of") != as_of.isoformat():
        raise ValueError("trigger evidence must match the monthly scoring date")
    reasons = []
    drift = evidence.get("drift", {})
    if (
        new_labels and drift.get("reviewed") is True
        and drift.get("seasonal_or_one_off") is False
        and sum(drift.get("psi", {}).get(feature, 0) > 0.25 for feature in SUPERVISED_FEATURES) >= 2
    ):
        reasons.append("input_drift")

    performance = evidence.get("performance", {})
    windows = performance.get("windows", [])
    if performance.get("reviewed") is True and performance.get("comparable") is True and len(windows) == 2:
        first, second = windows
        for window in windows:
            start = date.fromisoformat(window["start"])
            end = date.fromisoformat(window["end"])
            if (
                start.day != 1 or (end + timedelta(days=1)).day != 1
                or (end.year - start.year) * 12 + end.month - start.month != 2
                or end > as_of
                or not 0 <= window["confirmed"] <= window["completed"]
            ):
                raise ValueError("performance windows must contain valid counts and three complete months")
        reference = performance["champion_rate"]
        if not 0 <= reference <= 1:
            raise ValueError("champion confirmed rate must be in [0, 1]")
        if (
            date.fromisoformat(first["end"]) + timedelta(days=1) == date.fromisoformat(second["start"])
            and all(w["completed"] >= 30 and w["confirmed"] / w["completed"] < reference for w in windows)
        ):
            reasons.append("performance_decay")
    if isinstance(evidence.get("process_change_id"), str) and evidence["process_change_id"].strip():
        reasons.append("process_change")
    return reasons


def is_quarter_end(day: date) -> bool:
    return day.month in (3, 6, 9, 12) and (day + timedelta(days=1)).day == 1


def run_quarterly(
    as_of: date,
    state_path: Path,
    output_dir: Path,
    build: Callable[[dict | None, str], dict],
    now: datetime | None = None,
) -> dict:
    """Serialize checks, retry failures and advance the checkpoint only on success."""
    if not is_quarter_end(as_of):
        return {"status": "skipped", "reason": "not_quarter_end", "as_of": as_of.isoformat()}
    now = now or datetime.now(timezone.utc)
    quarter = f"{as_of.year}-Q{as_of.month // 3}"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(state_path, timeout=0, isolation_level=None)) as state:
        try:
            state.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as error:
            if getattr(error, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY:
                raise
            return {"status": "in_progress", "quarter": quarter}
        state.execute("""CREATE TABLE IF NOT EXISTS quarterly_checks (
            quarter TEXT PRIMARY KEY, result TEXT NOT NULL
        )""")
        state.execute("""CREATE TABLE IF NOT EXISTS quarterly_failures (
            quarter TEXT NOT NULL, checked_at TEXT NOT NULL, error TEXT NOT NULL
        )""")
        existing = state.execute(
            "SELECT result FROM quarterly_checks WHERE quarter >= ? ORDER BY quarter LIMIT 1", (quarter,)
        ).fetchone()
        if existing:
            state.commit()
            return {"status": "already_checked", "quarter": quarter, "previous_check": json.loads(existing[0])}
        previous = state.execute(
            "SELECT result FROM quarterly_checks WHERE json_extract(result, '$.status') = 'candidate_ready' ORDER BY quarter DESC LIMIT 1"
        ).fetchone()
        last = json.loads(previous[0]) if previous else None
        # If a process died after writing its bundle but before committing state,
        # recover the completed bundle instead of running that scoring month twice.
        result = None
        try:
            for path in sorted(output_dir.glob("*/report.json")):
                if path.parent.name.endswith(".pending"):
                    continue
                report = json.loads(path.read_text(encoding="utf-8"))
                if report.get("quarterly_check") == quarter and report.get("schedule_state") == str(state_path.resolve()):
                    result = {
                        "status": "candidate_ready", "output": str(path.parent.resolve()),
                        "run_id": report["run_id"], "finished_at": report["finished_at"],
                        "triggers": report["triggers"],
                        "offline_gate": report.get("offline_gate"),
                        "completed_process_changes": report.get("completed_process_changes", []),
                    }
                    break
            if result is None:
                result = build(last, quarter)
        except Exception as error:
            state.execute("INSERT INTO quarterly_failures VALUES (?, ?, ?)", (quarter, now.isoformat(), type(error).__name__))
            state.commit()
            raise
        result = {**result, "quarter": quarter, "checked_at": now.isoformat()}
        state.execute("INSERT INTO quarterly_checks VALUES (?, ?)", (quarter, json.dumps(result)))
        state.commit()
        return result
