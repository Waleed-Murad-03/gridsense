import csv

import pytest

from app.core.config import DATA_DIR
from app.services.feeder_lookup import FeederLookup


@pytest.fixture(scope="module")
def lookup():
    return FeederLookup.from_csv(DATA_DIR / "feeders.csv")


def test_all_36_areas_are_loaded(lookup):
    assert len(lookup) == 36


def test_hospital_road_is_on_f03(lookup):
    match = lookup.find("Hospital Road")
    assert match.feeder_id == "F03"
    assert match.zone == "Z1"


def test_case_and_spaces_do_not_matter(lookup):
    assert lookup.find("  hospital   ROAD ").feeder_id == "F03"


def test_unknown_area_returns_none(lookup):
    assert lookup.find("Moon Base Alpha") is None


def test_empty_area_returns_none(lookup):
    assert lookup.find(None) is None
    assert lookup.find("") is None


def test_every_complaint_area_has_a_feeder(lookup):
    with open(DATA_DIR / "complaints.csv", newline="", encoding="utf-8") as file:
        areas = {row["area_text"] for row in csv.DictReader(file)}
    missing = [area for area in areas if lookup.find(area) is None]
    assert missing == []
