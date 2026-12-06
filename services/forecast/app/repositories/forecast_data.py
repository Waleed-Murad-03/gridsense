"""Data access for forecasting: recent load history and the temperature for the target hours.

Routes and the inference service only use the ForecastDataRepository interface below.
Today ProcessedFileRepository reads data/processed/forecast/forecast_table.csv.gz; later a
PostgreSQL version (clean_load, weather and holidays tables in contracts/tables.sql) can
implement the same methods without any change to the routes.
"""
from pathlib import Path
from typing import Protocol

import pandas as pd

LOCAL_TZ = "Asia/Kolkata"
COLUMNS = ["feeder_id", "ts_start", "load_kw", "is_outage", "load_is_estimated", "temp_c",
           "hour_ist", "dow_ist", "is_weekend", "is_holiday"]
PAST_ONLY = ["load_kw", "is_outage", "load_is_estimated"]   # only exist once an hour has happened


class ForecastDataRepository(Protocol):
    def feeder_ids(self) -> list[str]:
        """Feeders that have data."""

    def latest_forecast_time(self, horizon_hours: int) -> pd.Timestamp:
        """The last 00:00 India time (as UTC) for which every feeder has temperature and
        calendar for the next `horizon_hours` hours."""

    def model_input(self, feeder_id: str, forecast_time: pd.Timestamp,
                    lookback_hours: int, horizon_hours: int) -> pd.DataFrame:
        """Rows from forecast_time - lookback to forecast_time + horizon (UTC, hourly):
        load, outage and estimate flags BEFORE forecast_time only (empty after it), and
        temperature + calendar for all rows. Missing hours are left missing, never filled."""

    def measured_load(self, feeder_id: str, start: pd.Timestamp, hours: int) -> pd.DataFrame:
        """Measured load for `hours` hours from `start` (UTC): exactly one row per hour with
        ts_start, load_kw, is_outage and load_is_estimated. An hour with no value keeps load_kw
        missing (never zero); an hour with no row at all has every field missing (None)."""

    def source_description(self) -> str:
        """Where measured load comes from, in a few words (shown to users)."""


class ProcessedFileRepository:
    """Reads the processed forecast table once and serves slices from memory."""

    def __init__(self, data_dir: Path):
        path = Path(data_dir) / "forecast_table.csv.gz"
        if not path.exists():
            raise FileNotFoundError(f"forecast table not found: {path} (run src/build_dataset.py)")
        table = pd.read_csv(path, usecols=COLUMNS)
        table["ts_start"] = pd.to_datetime(table["ts_start"], utc=True)
        self._by_feeder = {f: g.drop_duplicates("ts_start", keep="last").set_index("ts_start").sort_index()
                           for f, g in table.groupby("feeder_id")}
        self.first_ts = table["ts_start"].min()
        self.last_ts = table["ts_start"].max()

    def feeder_ids(self) -> list[str]:
        return sorted(self._by_feeder)

    def latest_forecast_time(self, horizon_hours: int) -> pd.Timestamp:
        last_local = self.last_ts.tz_convert(LOCAL_TZ)
        day = last_local.normalize()
        for _ in range(14):                                   # look back at most two weeks
            t = day.tz_convert("UTC")
            hours = pd.date_range(t, periods=horizon_hours, freq="h")
            if all(hours.isin(g.index).all() and g.loc[hours, "temp_c"].notna().all()
                   for g in self._by_feeder.values()):
                return t
            day -= pd.Timedelta(days=1)
        raise LookupError("no midnight in the last two weeks of data has complete temperature for all feeders")

    def model_input(self, feeder_id, forecast_time, lookback_hours, horizon_hours):
        g = self._by_feeder.get(feeder_id)
        if g is None:
            raise KeyError(feeder_id)
        t = pd.Timestamp(forecast_time).tz_convert("UTC")
        rows = g.loc[t - pd.Timedelta(hours=lookback_hours): t + pd.Timedelta(hours=horizon_hours - 1)].copy()
        future = rows.index >= t
        rows["load_kw"] = rows["load_kw"].where(~future)          # the future has not happened yet
        for c in ["is_outage", "load_is_estimated"]:
            rows[c] = rows[c].astype(object).where(~future, None)
        return rows.reset_index()

    def measured_load(self, feeder_id, start, hours):
        g = self._by_feeder.get(feeder_id)
        if g is None:
            raise KeyError(feeder_id)
        index = pd.date_range(pd.Timestamp(start).tz_convert("UTC"), periods=hours, freq="h", name="ts_start")
        rows = g.reindex(index)[PAST_ONLY]                  # hours with no row come back missing
        rows["load_kw"] = rows["load_kw"].astype(float)
        for c in ["is_outage", "load_is_estimated"]:
            rows[c] = rows[c].astype(object).where(rows[c].notna(), None)
        return rows.reset_index()

    def source_description(self) -> str:
        return "cleaned meter data (data/processed/forecast/forecast_table.csv.gz)"
