from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from features import build_features


def make_inputs(
    readings: pd.DataFrame,
    *,
    meter_ids: tuple[str, ...] = ("M1",),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meters = pd.DataFrame(
        {
            "meter_id": meter_ids,
            "feeder_id": ["F1"] * len(meter_ids),
            "category": ["household"] * len(meter_ids),
        }
    )
    feeders = pd.DataFrame({"feeder_id": ["F1"], "zone": ["Z1"]})
    timestamps = pd.to_datetime(readings["ts_start"], utc=True).drop_duplicates()
    feeder_load = pd.DataFrame(
        {
            "feeder_id": "F1",
            "ts_start": timestamps,
            "load_kw": np.linspace(10.0, 20.0, len(timestamps)),
            "is_estimated": False,
        }
    )
    weather = pd.DataFrame(
        {
            "zone": "Z1",
            "ts_start": timestamps,
            "temp_c": np.linspace(20.0, 30.0, len(timestamps)),
            "is_estimated": False,
        }
    )
    return readings, meters, feeder_load, weather, feeders


def hourly_readings(
    start: str, periods: int, values: float | list[float], meter_id: str = "M1"
) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=periods, freq="h", tz="Asia/Kolkata")
    data = values if isinstance(values, list) else [values] * periods
    return pd.DataFrame(
        {
            "meter_id": meter_id,
            "ts_start": timestamps.tz_convert("UTC"),
            "kwh": data,
            "is_estimated": False,
        }
    )


class BuildFeaturesTests(unittest.TestCase):
    def build(self, readings: pd.DataFrame, as_of: str) -> pd.DataFrame:
        inputs = make_inputs(readings)
        return build_features(*inputs[:4], as_of, feeders=inputs[4])

    def test_short_history_leaves_step_stat_undefined(self) -> None:
        readings = hourly_readings("2024-01-01", 10 * 24, 1.0)
        result = self.build(readings, "2024-01-10")
        self.assertTrue(np.isnan(result.loc[0, "step_stat"]))

    def test_missing_hours_break_zero_streak(self) -> None:
        readings = hourly_readings("2024-01-01", 7, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        readings = readings.drop(index=2).reset_index(drop=True)
        result = self.build(readings, "2024-01-01")
        self.assertEqual(result.loc[0, "zero_streak_max"], 3)

    def test_all_zero_meter_has_zero_share_and_no_consumption_flag(self) -> None:
        readings = hourly_readings("2024-01-01", 24, 0.0)
        result = self.build(readings, "2024-01-01")
        self.assertEqual(result.loc[0, "zero_share"], 1.0)
        self.assertEqual(result.loc[0, "load_factor"], 0.0)
        self.assertTrue(result.loc[0, "no_consumption"])
        self.assertTrue(np.isnan(result.loc[0, "night_day_ratio"]))

    def test_stopped_meter_is_silent_as_of_requested_date(self) -> None:
        readings = hourly_readings("2024-01-01", 48, 1.0)
        result = self.build(readings, "2024-01-15")
        self.assertGreaterEqual(result.loc[0, "silent_days"], 13.0)
        self.assertTrue(result.loc[0, "no_consumption"])

    def test_zero_mad_peer_group_uses_finite_epsilon_fallback(self) -> None:
        readings = pd.concat(
            [
                hourly_readings("2024-01-01", 24, 1.0, meter_id="M1"),
                hourly_readings("2024-01-01", 24, 1.0, meter_id="M2"),
            ],
            ignore_index=True,
        )
        inputs = make_inputs(readings, meter_ids=("M1", "M2"))
        result = build_features(*inputs[:4], "2024-01-01", feeders=inputs[4])
        self.assertTrue(np.isfinite(result["peer_z"]).all())
        self.assertTrue((result["peer_z"] == 0).all())

    def test_estimated_masked_and_future_rows_are_excluded(self) -> None:
        readings = hourly_readings("2024-01-01", 26, 1.0)
        readings.loc[1, "is_estimated"] = True
        readings["is_masked"] = False
        readings.loc[2, "is_masked"] = True
        result = self.build(readings, "2024-01-01")
        self.assertEqual(result.loc[0, "valid_hours"], 22)


if __name__ == "__main__":
    unittest.main()
