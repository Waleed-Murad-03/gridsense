"""Run the forecast data cleaning pipeline.

Usage (from services/forecast, with the venv active):
    python src/run_cleaning.py
"""
from pathlib import Path

import pandas as pd

from cleaning import (Log, fill_short_gaps, fix_load_units, fix_mislabelled_celsius, fix_timestamps,
                      fix_weather_units, quarantine_above_rated,
                      quarantine_impossible_load, read_raw,
                      remove_duplicates)

REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "data" / "raw"


def main():
    log = Log()

    load = read_raw(RAW / "feeder_load_raw.csv.gz", "feeder_load_raw.csv.gz")
    weather = read_raw(RAW / "weather_raw.csv.gz", "weather_raw.csv.gz")
    log.count("0 read", "load", "raw rows", len(load))
    log.count("0 read", "weather", "raw rows", len(weather))
    feeders = pd.read_csv(RAW / "feeders.csv", dtype={"feeder_id": str, "zone": str})

    load = fix_timestamps(load, log, "load")
    weather = fix_timestamps(weather, log, "weather")

    load = fix_load_units(load, log)
    weather = fix_weather_units(weather, log)
    weather = fix_mislabelled_celsius(weather, log)

    load = remove_duplicates(load, log, "feeder_id", "load_kw", "load")
    weather = remove_duplicates(weather, log, "zone", "temp_c", "weather")

    load = quarantine_impossible_load(load, log)
    load = quarantine_above_rated(load, feeders, log)

    load = fill_short_gaps(load, log, "feeder_id", ["load_kw"], "load")
    weather = fill_short_gaps(weather, log, "zone", ["temp_c", "humidity_pct"], "weather")

    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(log.counts_table().to_string(index=False))
    return load, weather, log


if __name__ == "__main__":
    main()
