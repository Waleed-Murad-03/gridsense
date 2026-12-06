"""Build the forecast modelling table from the cleaned data.

Usage (from services/forecast, with the venv active, after run_cleaning.py):
    python src/build_dataset.py

Reads  data/processed/forecast/clean_load.csv, clean_weather.csv,
       data/raw/feeders.csv, data/raw/holidays.csv (never changed)
Writes data/processed/forecast/forecast_table.csv.gz
       (one row per feeder per hour: 12 feeders x 15,336 hours,
        with calendar features in Indian local time)
"""
from pathlib import Path

import pandas as pd

LOCAL_TZ = "Asia/Kolkata"
REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "data" / "raw"
OUT = REPO / "data" / "processed" / "forecast"

N_FEEDERS = 12
N_HOURS = 15_336  # 2023-01-01 00:00 to 2024-09-30 23:00 IST


def read_inputs():
    load = pd.read_csv(OUT / "clean_load.csv", parse_dates=["ts_start"])
    weather = pd.read_csv(OUT / "clean_weather.csv", parse_dates=["ts_start"])
    feeders = pd.read_csv(RAW / "feeders.csv", dtype={"feeder_id": str, "zone": str})
    holidays = pd.read_csv(RAW / "holidays.csv", dtype=str)
    return load, weather, feeders, holidays


def join_tables(load, weather, feeders, holidays):
    """Step 5: one row per feeder-hour with load, feeder info, zone weather and holiday."""
    n = len(load)
    assert n == N_FEEDERS * N_HOURS, f"clean_load has {n} rows"
    assert not load.duplicated(["feeder_id", "ts_start"]).any(), "duplicate feeder-hours in load"

    load = load.rename(columns={"is_estimated": "load_is_estimated"})
    weather = weather.rename(columns={"is_estimated": "weather_is_estimated"})

    # Feeder info: zone (to find the weather) and rated_kw.
    df = load.merge(feeders[["feeder_id", "zone", "rated_kw"]], on="feeder_id",
                    how="left", validate="many_to_one")
    assert df["zone"].notna().all(), "feeder without a zone"

    # Weather of the feeder's zone, same hour.
    df = df.merge(weather, on=["zone", "ts_start"], how="left", validate="many_to_one")

    # Holidays are Indian dates, so match on the IST date of each hour.
    df["date_ist"] = df["ts_start"].dt.tz_convert(LOCAL_TZ).dt.strftime("%Y-%m-%d")
    hol = holidays.rename(columns={"date": "date_ist", "name": "holiday_name"})[["date_ist", "holiday_name"]]
    df = df.merge(hol, on="date_ist", how="left", validate="many_to_one")

    # Nothing lost or duplicated in the joins.
    assert len(df) == n, f"row count changed in join: {n} -> {len(df)}"
    assert not df.duplicated(["feeder_id", "ts_start"]).any(), "join duplicated rows"
    assert df["temp_c"].notna().all() and df["humidity_pct"].notna().all(), "hours without weather"

    columns = ["feeder_id", "zone", "rated_kw", "ts_start", "date_ist",
               "load_kw", "load_is_estimated", "is_outage", "is_planned_outage",
               "temp_c", "humidity_pct", "weather_is_estimated", "holiday_name"]
    return df[columns].sort_values(["feeder_id", "ts_start"]).reset_index(drop=True)


def add_calendar(df):
    """Step 6: calendar features in Indian local time (the daily pattern follows IST).

    hour_ist    0-23, hour of day in IST
    dow_ist     0 = Monday ... 6 = Sunday, in IST
    is_weekend  Saturday or Sunday (IST)
    is_holiday  the IST date is in holidays.csv (illustrative calendar)
    """
    local = df["ts_start"].dt.tz_convert(LOCAL_TZ)
    df["hour_ist"] = local.dt.hour
    df["dow_ist"] = local.dt.day_of_week
    df["is_weekend"] = df["dow_ist"] >= 5
    df["is_holiday"] = df["holiday_name"].notna()
    return df


def main():
    load, weather, feeders, holidays = read_inputs()
    df = join_tables(load, weather, feeders, holidays)
    df = add_calendar(df)
    df.to_csv(OUT / "forecast_table.csv.gz", index=False)

    print(f"rows: {len(df):,} (expected {N_FEEDERS} x {N_HOURS:,} = {N_FEEDERS * N_HOURS:,})")
    print("rows per feeder:", df.groupby("feeder_id").size().unique().tolist())
    print("duplicated feeder-hours:", df.duplicated(["feeder_id", "ts_start"]).sum())
    print("columns:", df.columns.tolist())
    per_feeder = df[df.feeder_id == "F01"]
    print("holiday hours per feeder:", int(per_feeder["is_holiday"].sum()),
          f"({per_feeder['is_holiday'].sum() // 24} days) | all feeders:", int(df["is_holiday"].sum()))
    print("weekend hours per feeder:", int(per_feeder["is_weekend"].sum()),
          "| holiday hours that fall on a weekend (per feeder):",
          int((per_feeder["is_holiday"] & per_feeder["is_weekend"]).sum()))
    print("empty values per column:", {c: int(v) for c, v in df.isna().sum().items() if v})
    return df


if __name__ == "__main__":
    main()
