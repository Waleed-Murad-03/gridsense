import sqlite3
from datetime import date, datetime, timezone

import pytest

from retraining_schedule import label_trigger, other_triggers, run_quarterly


def _utc(day):
    return datetime.fromisoformat(day).replace(tzinfo=timezone.utc)


def test_label_growth_requires_both_thresholds():
    assert not label_trigger(19, 5)
    assert not label_trigger(20, 4)
    assert label_trigger(20, 5)


def test_quarterly_completion_is_idempotent_and_other_months_skip(tmp_path):
    calls = []

    def build(last, quarter):
        calls.append((last, quarter))
        return {"status": "candidate_ready", "finished_at": "2025-07-15T00:00:00+00:00"}

    state = tmp_path / "checks.sqlite3"
    assert run_quarterly(date(2025, 1, 31), state, tmp_path, build)["reason"] == "not_quarter_end"
    assert run_quarterly(date(2025, 3, 30), state, tmp_path, build)["reason"] == "not_quarter_end"
    assert run_quarterly(date(2025, 3, 31), state, tmp_path, build, _utc("2025-07-15"))["status"] == "candidate_ready"
    assert run_quarterly(date(2025, 3, 31), state, tmp_path, build, _utc("2025-07-15"))["status"] == "already_checked"
    assert run_quarterly(date(2025, 6, 30), state, tmp_path, build, _utc("2025-07-16"))["status"] == "candidate_ready"
    assert [quarter for _, quarter in calls] == ["2025-Q1", "2025-Q2"]


def test_failed_check_can_retry_the_same_quarter(tmp_path):
    state = tmp_path / "checks.sqlite3"
    quarter_end = date(2025, 3, 31)

    def fail(*_):
        raise RuntimeError("temporary failure")

    with pytest.raises(RuntimeError, match="temporary"):
        run_quarterly(quarter_end, state, tmp_path, fail)
    reviewed = run_quarterly(quarter_end, state, tmp_path, lambda *_: {"status": "candidate_ready"})
    assert reviewed["status"] == "candidate_ready"
    assert run_quarterly(quarter_end, state, tmp_path, fail)["status"] == "already_checked"


def test_second_worker_cannot_run_during_training(tmp_path):
    state = tmp_path / "checks.sqlite3"
    first = sqlite3.connect(state)
    try:
        first.execute("BEGIN IMMEDIATE")
        result = run_quarterly(date(2025, 3, 31), state, tmp_path, lambda *_: pytest.fail("ran concurrently"))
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
