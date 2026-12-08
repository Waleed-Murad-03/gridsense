"""Store standardized hourly readings in replaceable IST calendar-month files."""

import argparse
import os
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from features import IST


def reading_files(source: Path, through: date) -> list[Path]:
    if not source.is_dir():
        return [source]
    files = sorted(
        path for path in source.glob("????-??.csv.gz")
        if path.is_file() and path.name[:7] <= through.strftime("%Y-%m")
    )
    if not files:
        raise ValueError(f"no standardized month files through {through} in {source}")
    return files


def install_month(readings: pd.DataFrame, directory: Path, month: str) -> Path:
    if date.fromisoformat(f"{month}-01").strftime("%Y-%m") != month:
        raise ValueError("month must be YYYY-MM")
    instants = pd.to_datetime(readings["ts_start"], utc=True, format="ISO8601")
    months = instants.dt.tz_convert(IST)
    if readings.empty or not months.dt.strftime("%Y-%m").eq(month).all():
        raise ValueError(f"readings must all belong to IST month {month}")
    standardized = readings.assign(ts_start=instants)
    if standardized.duplicated(["meter_id", "ts_start"]).any():
        raise ValueError("standardized partition has duplicate meter timestamps")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{month}.csv.gz"
    with NamedTemporaryFile(dir=directory, suffix=".csv.gz", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        standardized.to_csv(
            staging, index=False, compression="gzip", float_format="%.6f",
            date_format="%Y-%m-%dT%H:%M:%SZ",
        )
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description="Bootstrap partitions from an existing standardized CSV.")
    parser.add_argument("standardized_csv", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    readings = pd.read_csv(args.standardized_csv)
    local = pd.to_datetime(readings["ts_start"], utc=True, format="ISO8601").dt.tz_convert(IST)
    for month, rows in readings.groupby(local.dt.strftime("%Y-%m"), sort=True):
        print(install_month(rows, args.directory, month))


if __name__ == "__main__":
    main()
