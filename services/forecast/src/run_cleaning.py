"""Run the forecast data cleaning pipeline.

Usage (from services/forecast, with the venv active):
    python src/run_cleaning.py

Reads data/raw (never changes it) and writes to data/processed/forecast:
    clean_load.csv     feeder_id, ts_start, load_kw, is_estimated, is_outage, is_planned_outage
    clean_weather.csv  zone, ts_start, temp_c, humidity_pct, is_estimated
    quarantine.csv     source_file, row_number, reason, raw_row
and the per-step counts to services/forecast/reports/cleaning_counts.csv.
"""
from pathlib import Path

import pandas as pd

from cleaning import (Log, add_outage_flags, fill_short_gaps, fix_load_units,
                      fix_mislabelled_celsius, fix_timestamps, fix_weather_units,
                      quarantine_above_rated, quarantine_impossible_load, read_raw,
                      remove_duplicates)

REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "data" / "raw"
OUT = REPO / "data" / "processed" / "forecast"
REPORTS = Path(__file__).resolve().parents[1] / "reports"

LOAD_COLUMNS = ["feeder_id", "ts_start", "load_kw", "is_estimated", "is_outage", "is_planned_outage"]
WEATHER_COLUMNS = ["zone", "ts_start", "temp_c", "humidity_pct", "is_estimated"]


def main(save=True):
    log = Log()

    load = read_raw(RAW / "feeder_load_raw.csv.gz", "feeder_load_raw.csv.gz")
    weather = read_raw(RAW / "weather_raw.csv.gz", "weather_raw.csv.gz")
    log.count("0 read", "load", "raw rows", len(load))
    log.count("0 read", "weather", "raw rows", len(weather))
    feeders = pd.read_csv(RAW / "feeders.csv", dtype={"feeder_id": str, "zone": str})
    outages = pd.read_csv(RAW / "outage_events.csv", dtype=str)

    load = fix_timestamps(load, log, "load")
    weather = fix_timestamps(weather, log, "weather")

    load = fix_load_units(load, log)
    weather = fix_weather_units(weather, log)
    weather = fix_mislabelled_celsius(weather, log)

    load = remove_duplicates(load, log, "feeder_id", "load_kw", "load")
    weather = remove_duplicates(weather, log, "zone", "temp_c", "weather")

    load = quarantine_impossible_load(load, log)
    load = quarantine_above_rated(load, feeders, log)

    # Balance check: every raw row is either kept or quarantined.
    quarantine = log.quarantine_table()
    for name, df in [("load", load), ("weather", weather)]:
        n_q = (quarantine["source_file"].str.startswith(name.replace("load", "feeder_load"))).sum()
        n_raw = log.counts_table().query("step == '0 read' and dataset == @name")["rows"].iloc[0]
        log.count("check", name, "raw rows = kept + quarantined", int(len(df) + n_q == n_raw))
        assert len(df) + n_q == n_raw, f"{name}: rows went missing"

    load = fill_short_gaps(load, log, "feeder_id", ["load_kw"], "load")
    weather = fill_short_gaps(weather, log, "zone", ["temp_c", "humidity_pct"], "weather")
    load = add_outage_flags(load, outages, log)

    load = load[LOAD_COLUMNS].round({"load_kw": 4})
    weather = weather[WEATHER_COLUMNS].round({"temp_c": 4, "humidity_pct": 4})
    counts = log.counts_table()
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        load.to_csv(OUT / "clean_load.csv", index=False)
        weather.to_csv(OUT / "clean_weather.csv", index=False)
        quarantine.to_csv(OUT / "quarantine.csv", index=False)
        counts.to_csv(REPORTS / "cleaning_counts.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(counts.to_string(index=False))
    return load, weather, log


if __name__ == "__main__":
    main()
