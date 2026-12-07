from datetime import datetime

import pytest

from app.core.config import DATA_DIR
from app.services.operations import IST, OperationsData


@pytest.fixture(scope="module")
def ops():
    return OperationsData.from_csv(DATA_DIR)


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=IST)


def test_feeder_in_unplanned_outage(ops):
    # E0001: F01, 2023-07-22 17:00 to 19:47, overload_trip
    status = ops.feeder_status("F01", at("2023-07-22 18:00"))
    assert status.state == "outage"
    assert status.event_id == "E0001"


def test_feeder_after_outage_is_normal(ops):
    assert ops.feeder_status("F01", at("2023-07-22 20:00")).state == "normal"


def test_planned_outage_is_marked(ops):
    # E0005: F01, 2024-08-06 15:00 to 16:15, scheduled_maintenance
    status = ops.feeder_status("F01", at("2024-08-06 15:30"))
    assert status.state == "planned_outage"


def test_utc_time_is_compared_correctly(ops):
    # 12:30 UTC is 18:00 in India, inside E0001.
    utc_time = datetime.fromisoformat("2023-07-22T12:30:00+00:00")
    assert ops.feeder_status("F01", utc_time).state == "outage"


def test_lowercase_feeder_id_is_accepted(ops):
    assert ops.feeder_status(" f01 ", at("2023-07-22 18:00")).state == "outage"


@pytest.mark.parametrize("bad_id", ["F00", "F13", "F012", "X01", ""])
def test_invalid_feeder_id_is_rejected(ops, bad_id):
    with pytest.raises(ValueError):
        ops.feeder_status(bad_id, at("2023-07-22 18:00"))


def test_time_without_zone_is_rejected(ops):
    with pytest.raises(ValueError):
        ops.feeder_status("F01", datetime(2023, 7, 22, 18, 0))


def test_available_crews_in_zone(ops):
    crews = ops.available_crews("Z1")
    assert {crew.crew_id for crew in crews} == {"C03", "C04", "C05", "C06"}


def test_available_crews_by_skill(ops):
    crews = ops.available_crews("Z1", skill="line")
    assert [crew.crew_id for crew in crews] == ["C06"]


def test_off_duty_crews_are_never_offered(ops):
    crew_ids = {
        crew.crew_id
        for zone in ["Z1", "Z2", "Z3", "Z4"]
        for crew in ops.available_crews(zone)
    }
    assert "C01" not in crew_ids
    assert len(crew_ids) == 13
