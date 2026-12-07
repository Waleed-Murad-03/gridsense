"""Precompute daily meter consumption and same-category peer ranges."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from daily_history import build_daily_history

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_READINGS = (
    REPO_ROOT
    / "data"
    / "processed"
    / "anomaly"
    / "prep"
    / "clean_meter_readings.csv.gz"
)
DEFAULT_METERS = REPO_ROOT / "data" / "raw" / "meters.csv"
DEFAULT_OUTAGES = (
    REPO_ROOT
    / "data"
    / "processed"
    / "anomaly"
    / "prep"
    / "feeder_outage_mask.csv"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "data"
    / "processed"
    / "anomaly"
    / "history"
    / "daily_meter_history.csv.gz"
)


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readings", default=str(DEFAULT_READINGS))
    parser.add_argument("--meters", default=str(DEFAULT_METERS))
    parser.add_argument("--outages", default=str(DEFAULT_OUTAGES))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    readings_path, meters_path, outages_path, output_path = map(
        _path, (args.readings, args.meters, args.outages, args.output)
    )
    for path in (readings_path, meters_path, outages_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required input is missing: {path}. Run the anomaly cleaning "
                "and preparation pipeline first."
            )

    readings = pd.read_csv(
        readings_path,
        dtype={"meter_id": "string"},
        usecols=lambda name: name in {
            "meter_id", "ts_start", "kwh", "is_estimated", "is_masked",
        },
    )
    meters = pd.read_csv(
        meters_path,
        dtype={"meter_id": "string", "feeder_id": "string", "category": "string"},
        usecols=["meter_id", "feeder_id", "category"],
    )
    outages = pd.read_csv(
        outages_path,
        dtype={"feeder_id": "string"},
        usecols=["feeder_id", "start_ts", "end_ts"],
    )
    daily = build_daily_history(readings, meters, outages)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        with temporary_path.open("wb") as output:
            with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as compressed:
                daily.to_csv(compressed, index=False, float_format="%.6f")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(
        f"Wrote {len(daily):,} meter-days for {daily['day'].min()} through "
        f"{daily['day'].max()} to {output_path}"
    )


if __name__ == "__main__":
    main()
