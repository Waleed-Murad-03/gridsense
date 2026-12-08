from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from src.shadow import active_period, cancel, evaluate, period, record, rollback_signal, start


def test_versions_and_rankings_are_frozen_and_evidence_is_prospective(tmp_path):
    db = tmp_path / "shadow.db"
    first = date(2025, 1, 1)
    pinned = start(db, "1", "2", 30, first)
    assert start(db, "1", "2", 30, first) == pinned
    with pytest.raises(ValueError, match="still pins"):
        start(db, "1", "3", 30, first + timedelta(days=1))
    assert active_period(db, first)["challenger"] == "2"
    assert period(db, pinned["start"]) == pinned
    assert active_period(db, date.fromisoformat(pinned["finish"])) is None

    captured = datetime(2025, 1, 1, 12, tzinfo=timezone.utc)
    meters = pd.DataFrame({
        "meter_id": [f"M{i:06d}" for i in range(90)],
        "champion": [1 - i / 100 for i in range(90)],
        "challenger": [1 - ((i + 60) % 90) / 100 for i in range(90)],
    })
    score_date = first - timedelta(days=1)
    assigned = record(db, pinned, score_date, meters, captured)
    assert {row["channel"] for row in assigned} == {"champion", "challenger", "random"}
    assert len(set(row["meter_id"] for row in assigned)) == len(assigned) == 30
    assert record(db, pinned, score_date, meters, captured + timedelta(hours=1)) == assigned
    with pytest.raises(ValueError, match="already frozen"):
        record(db, pinned, score_date, meters.assign(challenger=0.1), captured)

    feedback = [
        {"meter_id": case["meter_id"], "created_at": "2025-01-02T12:00:00Z",
         "inspected_on": "2025-01-02",
         "outcome": "confirmed" if case["channel"] == "challenger" else "false_positive"}
        for case in assigned
    ]
    after = captured + timedelta(days=90)
    assert evaluate(db, pinned, feedback, captured + timedelta(days=10))["status"] == "pending"
    assert evaluate(db, pinned, feedback[:2], after)["status"] == "inconclusive"
    report = evaluate(db, pinned, feedback, after)
    assert report["status"] == "pass", report
    assert report["top_k_confirmed"]["challenger"] > report["top_k_confirmed"]["champion"]
    feedback[0]["inspected_on"] = "2025-01-01"
    assert sum(evaluate(db, pinned, feedback, after)["completed"].values()) == 29


def test_rollback_signal_requires_distinct_inspected_meters():
    feedback = [
        {"meter_id": f"M{i:06d}", "model_version": "gridsense-anomaly/1",
         "outcome": "confirmed" if i < 3 else "false_positive", "inspected_on": "2025-01-02"}
        for i in range(30)
    ]
    days = (date(2025, 1, 1), date(2025, 1, 31))
    assert rollback_signal(feedback, "gridsense-anomaly/1", *days, 0.3, 0.05)["status"] == "review_rollback"
    assert rollback_signal(feedback[:-1] * 2, "gridsense-anomaly/1", *days, 0.3, 0.05)["status"] == "insufficient_data"


def test_champion_change_cancels_its_shadow_period_without_losing_history(tmp_path):
    db = tmp_path / "shadow.db"
    today = date(2025, 1, 1)
    now = datetime(2025, 1, 1, 12, tzinfo=timezone.utc)
    pinned = start(db, "1", "2", 20, today)
    cancel(db, pinned, "Champion changed.")
    assert active_period(db, today) is None
    assert evaluate(db, pinned, [], now)["status"] == "cancelled"
    assert start(db, "3", "2", 20, today + timedelta(days=1))["champion"] == "3"
