from datetime import datetime, timedelta

import pytest

from app.core.config import DATA_DIR
from app.services.complaints import ComplaintLog, ComplaintRecord
from app.services.feeder_lookup import FeederLookup
from app.services.operations import IST


@pytest.fixture(scope="module")
def log():
    lookup = FeederLookup.from_csv(DATA_DIR / "feeders.csv")
    return ComplaintLog.from_csv(DATA_DIR, lookup)


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=IST)


# Real burst on feeder F03, 21 January 2023, starting 18:00:44
# (Hospital Road, College Road and Harbour Road are all on F03).


def test_early_in_burst_is_not_yet_an_outage(log):
    result = log.nearby("F03", at("2023-01-21 18:03:06"))
    assert result.distinct_customers == 3
    assert result.probable_feeder_outage is False


def test_fifth_customer_triggers_sop01(log):
    result = log.nearby("F03", at("2023-01-21 18:06:28"))
    assert result.distinct_customers == 5
    assert result.probable_feeder_outage is True


def test_old_complaints_fall_out_of_the_window(log):
    result = log.nearby("F03", at("2023-01-21 18:38:55"))
    assert result.complaint_ids == ["C00029", "C00030"]
    assert result.probable_feeder_outage is False


def test_same_meter_twice_counts_as_one_customer():
    start = at("2024-01-01 10:00")
    records = [
        ComplaintRecord(f"C9000{i}", start + timedelta(minutes=i), "M000001", "F05")
        for i in range(6)
    ]
    result = ComplaintLog(records).nearby("F05", start + timedelta(minutes=10))
    assert len(result.complaint_ids) == 6
    assert result.distinct_customers == 1
    assert result.probable_feeder_outage is False


def test_other_feeders_are_ignored():
    start = at("2024-01-01 10:00")
    records = [
        ComplaintRecord(f"C9000{i}", start, f"M00000{i}", "F06") for i in range(6)
    ]
    result = ComplaintLog(records).nearby("F05", start)
    assert result.complaint_ids == []


def test_invalid_feeder_is_rejected(log):
    with pytest.raises(ValueError):
        log.nearby("F99", at("2023-01-21 18:06:28"))
