from pathlib import Path

import pandas as pd
import pytest

from app.stub.fixtures import fixture_meters

REPO_ROOT = Path(__file__).resolve().parents[4]
METERS_CSV = REPO_ROOT / "data" / "raw" / "meters.csv"


@pytest.mark.skipif(not METERS_CSV.is_file(), reason="raw meter table is absent")
def test_fixture_meters_match_raw_metadata():
    raw = pd.read_csv(METERS_CSV, dtype={"meter_id": str, "feeder_id": str})
    metadata = raw.set_index("meter_id")[["feeder_id", "category"]]
    for fixture in fixture_meters():
        assert fixture.meter_id in metadata.index
        assert metadata.loc[fixture.meter_id, "feeder_id"] == fixture.feeder_id
        assert metadata.loc[fixture.meter_id, "category"] == fixture.category


def test_fixture_population_has_three_meters_per_supported_feeder():
    feeders = {}
    for fixture in fixture_meters():
        feeders[fixture.feeder_id] = feeders.get(fixture.feeder_id, 0) + 1
    assert feeders == {f"F{i:02d}": 3 for i in range(1, 12)}
