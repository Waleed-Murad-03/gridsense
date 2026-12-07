import sqlite3
from datetime import date, datetime, timezone

import pytest

from retraining_schedule import label_trigger, other_triggers, run_monthly


def _utc(day):
    return datetime.fromisoformat(day).replace(tzinfo=timezone.utc)


def test_label_growth_requires_both_thresholds():
    assert not label_trigger(19, 5)
    assert not label_trigger(20, 4)
    assert label_trigger(20, 5)


def test_monthly_completion_is_idempotent_and_late_training_enforces_cooldown(tmp_path):
    calls = []

    def build(last, month):
        calls.append((last, month))
        return {"status": "candidate_ready", "finished_at": "2025-02-15T00:00:00+00:00"}

    state = tmp_path / "checks.sqlite3"
    assert run_monthly(date(2025, 1, 31), state, tmp_path, build, _utc("2025-02-15"))["status"] == "candidate_ready"
    assert run_monthly(date(2025, 1, 31), state, tmp_path, build, _utc("2025-02-16"))["status"] == "already_checked"
    result = run_monthly(date(2025, 2, 28), state, tmp_path, build, _utc("2025-03-01"))
    assert result["reason"] == "cooldown"
    assert len(calls) == 1


def test_failed_check_can_retry_the_same_month(tmp_path):
    state = tmp_path / "checks.sqlite3"
    month = date(2025, 1, 31)

    def fail(*_):
        raise RuntimeError("temporary failure")

    with pytest.raises(RuntimeError, match="temporary"):
        run_monthly(month, state, tmp_path, fail)
    reviewed = run_monthly(month, state, tmp_path, lambda *_: {"status": "skipped", "reason": "no_trigger"})
    assert reviewed["reason"] == "no_trigger"
    assert run_monthly(month, state, tmp_path, fail)["status"] == "already_checked"


def test_second_worker_cannot_run_during_training(tmp_path):
    state = tmp_path / "checks.sqlite3"
    first = sqlite3.connect(state)
    try:
        first.execute("BEGIN IMMEDIATE")
        result = run_monthly(date(2025, 1, 31), state, tmp_path, lambda *_: pytest.fail("ran concurrently"))
        assert result["status"] == "in_progress"
    finally:
        first.close()


def test_drift_requires_review_new_labels_and_two_key_features():
    as_of = date(2025, 1, 31)
    evidence = {
        "as_of": as_of.isoformat(),
        "drift": {"reviewed": True, "seasonal_or_one_off": False, "psi": {
            "step_stat": 0.251, "zero_share": 0.26,
        }},
    }
    assert other_triggers(evidence, as_of, 3) == ["input_drift"]
    assert other_triggers(evidence, as_of, 0) == []
    evidence["drift"]["seasonal_or_one_off"] = True
    assert other_triggers(evidence, as_of, 3) == []


def test_performance_compares_consecutive_quarters_with_thirty_inspections():
    as_of = date(2025, 6, 30)
    evidence = {
        "as_of": as_of.isoformat(),
        "process_change_id": "features-v2",
        "performance": {
            "reviewed": True, "comparable": True, "champion_rate": 0.3,
            "windows": [
                {"start": "2025-01-01", "end": "2025-03-31", "completed": 30, "confirmed": 7},
                {"start": "2025-04-01", "end": "2025-06-30", "completed": 30, "confirmed": 5},
            ],
        },
    }
    assert other_triggers(evidence, as_of, 0) == ["performance_decay", "process_change"]
    evidence["performance"]["windows"][0]["completed"] = 29
    assert other_triggers(evidence, as_of, 0) == ["process_change"]
