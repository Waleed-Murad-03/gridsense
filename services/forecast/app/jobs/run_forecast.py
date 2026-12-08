"""Batch forecast job (brief flow A, step 4): read recent history and write 24 hourly
forecasts per feeder, with the model version, into the `forecasts` table.

Run from services/forecast with the venv active:

    python -m app.jobs.run_forecast                       # forecast time = FORECAST_AS_OF (or the latest midnight)
    python -m app.jobs.run_forecast --as-of 2024-09-30T00:00+05:30
    python -m app.jobs.run_forecast --output somewhere/forecasts.csv
    FORECAST_STORE=postgres (+ DATABASE_URL): write the shared PostgreSQL table instead of the CSV file

Same model, data access and forecast code as the API (ForecastService -> forecast_with_model,
the function behind predict_next_24h), so the stored rows equal what the API returns.

Safe to re-run: rows are keyed on feeder + target hour + model version (contracts/tables.sql),
so a second run for the same time and model writes nothing new.

Exit status: 0 = every feeder written; 1 = at least one feeder failed (the others are still
written); 2 = the job could not start (model, data or settings unusable).
"""
import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from app.core.settings import Settings
from app.repositories.forecast_data import ForecastDataRepository, ProcessedFileRepository
from app.repositories.forecast_store import FileForecastStore, ForecastStore, PostgresForecastStore, UpsertResult
from app.services.inference import ForecastService, MissingDataError, resolve_as_of

log = logging.getLogger("forecast.batch")


@dataclass
class BatchResult:
    model_version: str
    forecast_time: pd.Timestamp
    feeders: int
    store: UpsertResult
    failed: dict[str, str] = field(default_factory=dict)      # feeder -> reason

    @property
    def ok(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        return (f"model_version={self.model_version} forecast_time={self.forecast_time.isoformat()} "
                f"(= {self.forecast_time.tz_convert('Asia/Kolkata'):%Y-%m-%d %H:%M} IST) "
                f"feeders={self.feeders - len(self.failed)}/{self.feeders} "
                f"rows_written={self.store.written} (inserted={self.store.inserted}, replaced={self.store.replaced}) "
                f"rows_skipped_unchanged={self.store.unchanged} feeders_failed={len(self.failed)}")


def default_store_path(settings: Settings) -> Path:
    return settings.data_dir / "forecasts" / "forecasts.csv"


def make_store(settings: Settings, output: Path | None = None) -> ForecastStore:
    """The store FORECAST_STORE asks for. postgres: needs DATABASE_URL and a reachable database
    with the forecasts table (checked here, so a problem stops the job before any forecast)."""
    if settings.store == "postgres":
        if output is not None:
            raise ValueError("--output is only for FORECAST_STORE=file")
        if not settings.database_url:
            raise ValueError("FORECAST_STORE=postgres needs DATABASE_URL (the shared database address), "
                             "and it is not set")
        store = PostgresForecastStore(settings.database_url)
        try:
            store.check()
        except Exception as e:  # noqa: BLE001
            raise ConnectionError(f"cannot use {store.describe()}: "
                                  f"{_without(str(e).strip(), settings.database_url)}") from None
        return store
    return FileForecastStore(output or default_store_path(settings))


def _without(text: str, database_url: str) -> str:
    """Never show the password, even if a driver message contains it."""
    from psycopg.conninfo import conninfo_to_dict
    password = conninfo_to_dict(database_url).get("password")
    return text.replace(database_url, "<DATABASE_URL>").replace(password, "***") if password else text


def run_batch(forecaster: ForecastService, repository: ForecastDataRepository, store: ForecastStore,
              forecast_time: pd.Timestamp, feeders: list[str] | None = None,
              now: pd.Timestamp | None = None) -> BatchResult:
    """Forecast every feeder at `forecast_time` and upsert the rows. A feeder whose data is
    missing is skipped and reported (never guessed or zero-filled); the others still run."""
    feeders = feeders or forecaster.feeder_ids
    created_at = (now or pd.Timestamp.now(tz="UTC")).tz_convert("UTC")
    lookback = int(forecaster.config["lookback_hours"])
    frames, failed = [], {}
    for feeder_id in feeders:
        try:
            model_input = repository.model_input(feeder_id, forecast_time, lookback, forecaster.horizon_hours)
            rows = forecaster.forecast(feeder_id, forecast_time, model_input)
        except (MissingDataError, KeyError) as e:
            reason = f"no data for feeder {feeder_id}" if isinstance(e, KeyError) else str(e)
            failed[feeder_id] = reason
            log.error("feeder %s skipped: %s", feeder_id, reason)
            continue
        frames.append(rows.assign(created_at=created_at))

    store_result = store.upsert(pd.concat(frames, ignore_index=True)) if frames else UpsertResult(0, 0, 0)
    result = BatchResult(model_version=forecaster.model_version, forecast_time=forecast_time,
                         feeders=len(feeders), store=store_result, failed=failed)
    (log.info if result.ok else log.warning)("forecast batch: %s", result.summary())
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write 24 hourly forecasts per feeder to the forecasts store.")
    parser.add_argument("--as-of", help="forecast time with a time zone, e.g. 2024-09-30T00:00+05:30 "
                                        "(default: FORECAST_AS_OF, else the latest midnight with weather)")
    parser.add_argument("--output", type=Path, help="CSV file of the store, FORECAST_STORE=file only (default: data/processed/forecast/forecasts/forecasts.csv)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [forecast.batch] %(message)s")

    try:
        settings = Settings.from_env()
        forecaster = ForecastService.load(settings)
        repository = ProcessedFileRepository(settings.data_dir)
        forecast_time = resolve_as_of(args.as_of or settings.as_of, repository, forecaster)
        store = make_store(settings, args.output)
    except Exception as e:  # noqa: BLE001 - any startup failure: report it and stop with status 2
        log.error("could not start: %s: %s", type(e).__name__, e)
        return 2

    log.info("starting: model_version=%s forecast_time=%s store=%s", forecaster.model_version,
             forecast_time.isoformat(), store.describe())
    result = run_batch(forecaster, repository, store, forecast_time)
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
