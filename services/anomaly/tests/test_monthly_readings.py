from datetime import date

import pandas as pd
import pytest

from candidate import prepare_observed_hours
from monthly_readings import install_month, reading_files
from test_features import hourly_readings, make_inputs
from features import build_features


def test_partitions_reproduce_full_history_features_and_can_be_replaced(tmp_path):
    october = hourly_readings("2024-10-31 22:00", 2, 0.0)
    november = hourly_readings("2024-11-01", 3, [0.0, 0.0, 2.0])
    install_month(october, tmp_path, "2024-10")
    install_month(november.assign(ts_start=november["ts_start"].dt.tz_convert("Asia/Kolkata")), tmp_path, "2024-11")
    assert pd.read_csv(tmp_path / "2024-11.csv.gz").iloc[0]["ts_start"] == "2024-10-31T18:30:00Z"
    install_month(november, tmp_path, "2024-11")
    assert len(reading_files(tmp_path, date(2024, 10, 31))) == 1
    combined = prepare_observed_hours(pd.concat([
        pd.read_csv(path) for path in reading_files(tmp_path, date(2024, 11, 30))
    ]))
    original = pd.concat([october, november], ignore_index=True)
    _, meters, load, weather, feeders = make_inputs(original)
    expected = build_features(original, meters, load, weather, "2024-11-01", feeders=feeders)
    actual = build_features(combined, meters, load, weather, "2024-11-01", feeders=feeders)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.iloc[0]["zero_streak_max"] == 4

    install_month(november.assign(kwh=3.0), tmp_path, "2024-11")
    assert pd.read_csv(tmp_path / "2024-11.csv.gz")["kwh"].tolist() == [3, 3, 3]
    with pytest.raises(ValueError, match="IST month"):
        install_month(october, tmp_path, "2024-11")
