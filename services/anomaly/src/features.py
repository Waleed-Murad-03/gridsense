"""Feature construction for meter-level anomaly ranking.

Feature definitions (all consumption values are in kWh unless noted):
- ``mean_kwh``: mean of valid, non-estimated meter readings.
- ``load_factor``: mean divided by the 99th percentile; zero for an all-zero
  series.
- ``night_day_ratio`` and its weekday/weekend variants: mean 00:00-05:00
  consumption divided by mean 10:00-17:00 consumption in Asia/Kolkata time.
- ``zero_share``: share of valid hours below 0.001 kWh.
- ``zero_streak_max``: longest run of consecutive valid hourly readings below
  0.001 kWh; missing, estimated, or masked hours break a run.
- ``silent_days``: elapsed days from the last valid reading to the end of
  ``as_of``.
- ``step_stat``: last-28-day mean divided by the mean in the first 56 days of
  the meter's history, minus one; each period needs at least 14 observed days.
- ``week_change``: current IST week-to-date mean divided by the prior four
  weeks' mean, minus one.
- ``peer_z``: robust z-score of ``mean_kwh`` against the meter's category.
- ``feeder_corr``: Pearson correlation with feeder load at matching valid hours.
- ``temp_sensitivity``: OLS slope of kWh against zone temperature, in kWh/°C.
- ``energy_balance_gap``: feeder median hourly (load - meter sum) / load over
  complete, valid feeder-hours.
- ``no_consumption``: true when zero share is at least 0.95 or the meter has
  been silent for at least seven days.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Final

import numpy as np
import pandas as pd

IST: Final = "Asia/Kolkata"
ZERO_EPS: Final = 0.001
PEER_EPS: Final = 1e-9
MIN_PERIOD_DAYS: Final = 14
SILENT_DAYS: Final = 7
NO_CONSUMPTION_ZERO_SHARE: Final = 0.95


def _as_utc(values: pd.Series, name: str) -> pd.Series:
    parsed = pd.to_datetime(values, utc=True, errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"{name} contains invalid timestamps")
    return parsed


def _flag(frame: pd.DataFrame, name: str, *, missing: bool) -> pd.Series:
    if name not in frame:
        return pd.Series(False, index=frame.index, dtype=bool)
    values = frame[name]
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.fillna(missing).astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    parsed = normalized.map(
        {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
    )
    invalid = values.notna() & parsed.isna()
    if invalid.any():
        raise ValueError(f"{name} contains non-boolean values")
    return parsed.fillna(missing).astype(bool)


def _as_of_end(as_of: str | date | datetime | pd.Timestamp) -> pd.Timestamp:
    value = pd.Timestamp(as_of)
    if value.tzinfo is None:
        value = value.tz_localize(IST)
    else:
        value = value.tz_convert(IST)
    return value.normalize() + pd.Timedelta(days=1)


def _holiday_dates(holidays: pd.DataFrame | None) -> set[date]:
    if holidays is None or holidays.empty or "date" not in holidays:
        return set()
    selected = _flag(holidays, "mask_for_features", missing=False)
    parsed = pd.to_datetime(holidays.loc[selected, "date"], errors="coerce")
    if parsed.isna().any():
        raise ValueError("holidays contains invalid dates")
    return set(parsed.dt.date)


def _filter_valid(
    frame: pd.DataFrame,
    *,
    timestamp_column: str,
    as_of_utc: pd.Timestamp,
    holiday_dates: set[date],
    outage_masks: pd.DataFrame | None,
) -> pd.DataFrame:
    output = frame.copy()
    output[timestamp_column] = _as_utc(output[timestamp_column], timestamp_column)
    valid = output[timestamp_column] < as_of_utc
    valid &= ~_flag(output, "is_estimated", missing=True)
    valid &= ~_flag(output, "is_masked", missing=True)
    if "use_for_features" in output:
        valid &= _flag(output, "use_for_features", missing=False)
    if holiday_dates:
        local_dates = output[timestamp_column].dt.tz_convert(IST).dt.date
        valid &= ~local_dates.isin(holiday_dates)

    if outage_masks is not None and not outage_masks.empty:
        required = {"feeder_id", "start_ts", "end_ts"}
        if not required.issubset(outage_masks.columns):
            raise ValueError(f"outage_masks must contain {sorted(required)}")
        if "feeder_id" in output:
            positions = output.groupby(output["feeder_id"].astype(str), sort=False).indices
            keep = valid.to_numpy(copy=True)
            for event in outage_masks.itertuples(index=False):
                start = pd.to_datetime(event.start_ts, utc=True, errors="coerce")
                end = pd.to_datetime(event.end_ts, utc=True, errors="coerce")
                if pd.isna(start) or pd.isna(end) or start >= end:
                    raise ValueError("outage_masks contains invalid intervals")
                rows = positions.get(str(event.feeder_id))
                if rows is not None:
                    timestamps = output[timestamp_column].iloc[rows]
                    keep[rows] &= ~timestamps.between(start, end, inclusive="left").to_numpy()
            valid = keep

    return output.loc[valid].copy()


def _ratio(numerator: pd.Series, denominator: pd.Series) -> float:
    if numerator.empty or denominator.empty:
        return float("nan")
    den = float(denominator.mean())
    return float(numerator.mean() / den) if den > 0 else float("nan")


def _max_zero_streak(group: pd.DataFrame) -> int:
    zero = group["kwh"].to_numpy(dtype=float) < ZERO_EPS
    if not zero.any():
        return 0
    one_hour_delta = group["ts_start"].diff().eq(pd.Timedelta(hours=1)).to_numpy()
    continuous_zero = np.zeros(len(group), dtype=bool)
    if len(group) > 1:
        continuous_zero[1:] = zero[1:] & zero[:-1] & one_hour_delta[1:]
    run_ids = np.cumsum(~continuous_zero)
    lengths = np.bincount(run_ids[zero])
    return int(lengths.max(initial=0))


def _step_stat(group: pd.DataFrame, as_of_end: pd.Timestamp) -> float:
    if group.empty:
        return float("nan")
    local = group["ts_start"].dt.tz_convert(IST)
    first_day = local.min().normalize()
    recent_start = as_of_end - pd.Timedelta(weeks=4)
    baseline_end = first_day + pd.Timedelta(weeks=8)
    baseline_mask = (local >= first_day) & (local < baseline_end) & (local < recent_start)
    recent_mask = (local >= recent_start) & (local < as_of_end)
    baseline = group.loc[baseline_mask]
    recent = group.loc[recent_mask]
    if (
        baseline["ts_start"].dt.tz_convert(IST).dt.date.nunique() < MIN_PERIOD_DAYS
        or recent["ts_start"].dt.tz_convert(IST).dt.date.nunique() < MIN_PERIOD_DAYS
    ):
        return float("nan")
    baseline_mean = float(baseline["kwh"].mean())
    if baseline_mean <= 0:
        return float("nan")
    return float(recent["kwh"].mean() / baseline_mean - 1)


def _week_change(group: pd.DataFrame, as_of_end: pd.Timestamp) -> float:
    if group.empty:
        return float("nan")
    as_of_day = (as_of_end - pd.Timedelta(nanoseconds=1)).normalize()
    week_start = as_of_day - pd.Timedelta(days=as_of_day.weekday())
    local = group["ts_start"].dt.tz_convert(IST)
    current = group.loc[(local >= week_start) & (local < as_of_end)]
    previous = group.loc[
        (local >= week_start - pd.Timedelta(weeks=4)) & (local < week_start)
    ]
    if current.empty or previous.empty:
        return float("nan")
    previous_mean = float(previous["kwh"].mean())
    if previous_mean <= 0:
        return float("nan")
    return float(current["kwh"].mean() / previous_mean - 1)


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.var(x) == 0:
        return float("nan")
    return float(np.cov(x, y, ddof=0)[0, 1] / np.var(x))


def build_features(
    readings: pd.DataFrame,
    meters: pd.DataFrame,
    feeder_load: pd.DataFrame,
    weather: pd.DataFrame,
    as_of: str | date | datetime | pd.Timestamp = "2024-09-30",
    *,
    feeders: pd.DataFrame | None = None,
    outage_masks: pd.DataFrame | None = None,
    holidays: pd.DataFrame | None = None,
    target_meter_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Return one feature row per meter using observations through ``as_of``.

    Timestamps are interpreted as UTC and converted to Asia/Kolkata for
    calendar/hour calculations. The date in ``as_of`` is inclusive. Rows that
    are estimated, masked, outside ``use_for_features``, empty, during a
    masked holiday, or within a feeder outage interval are excluded. Pass
    ``feeders`` when ``meters`` does not already include ``zone``; this is
    needed to join each meter to its weather series.
    For a subset, peer and feeder statistics still use the full population.
    """
    required = {
        "readings": (readings, {"meter_id", "ts_start", "kwh"}),
        "meters": (meters, {"meter_id", "feeder_id", "category"}),
        "feeder_load": (feeder_load, {"feeder_id", "ts_start", "load_kw"}),
        "weather": (weather, {"zone", "ts_start", "temp_c"}),
    }
    for name, (frame, columns) in required.items():
        missing = columns - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
    if meters["meter_id"].astype(str).duplicated().any():
        raise ValueError("meters must have one row per meter_id")

    meter_dim = meters.copy()
    meter_dim["meter_id"] = meter_dim["meter_id"].astype(str)
    meter_dim["feeder_id"] = meter_dim["feeder_id"].astype(str)
    zone_map = None
    if "zone" in meter_dim:
        zone_map = meter_dim[["feeder_id", "zone"]].drop_duplicates()
    elif feeders is not None:
        if not {"feeder_id", "zone"}.issubset(feeders.columns):
            raise ValueError("feeders must contain feeder_id and zone")
        zone_map = feeders[["feeder_id", "zone"]].copy()
        if zone_map["feeder_id"].astype(str).duplicated().any():
            raise ValueError("feeders must have one row per feeder_id")
        zone_map["feeder_id"] = zone_map["feeder_id"].astype(str)
    if zone_map is None:
        raise ValueError("pass feeders or include zone in meters for weather features")
    meter_dim = meter_dim.drop(columns=["zone"], errors="ignore").merge(
        zone_map, on="feeder_id", how="left", validate="many_to_one"
    )
    if meter_dim["zone"].isna().any():
        raise ValueError("some meter feeder_ids have no zone")

    cutoff_local = _as_of_end(as_of)
    cutoff_utc = cutoff_local.tz_convert("UTC")
    masked_dates = _holiday_dates(holidays)

    reading_frame = readings.copy()
    reading_frame["meter_id"] = reading_frame["meter_id"].astype(str)
    reading_frame["kwh"] = pd.to_numeric(reading_frame["kwh"], errors="coerce")
    reading_frame = reading_frame.merge(
        meter_dim[["meter_id", "feeder_id", "category", "zone"]],
        on="meter_id",
        how="left",
        validate="many_to_one",
    )
    if reading_frame["feeder_id"].isna().any():
        raise ValueError("readings contains meter_ids absent from meters")
    reading_frame = _filter_valid(
        reading_frame,
        timestamp_column="ts_start",
        as_of_utc=cutoff_utc,
        holiday_dates=masked_dates,
        outage_masks=outage_masks,
    )
    reading_frame = reading_frame.loc[reading_frame["kwh"].notna()].sort_values(
        ["meter_id", "ts_start"], kind="stable"
    )
    if reading_frame.duplicated(["meter_id", "ts_start"]).any():
        raise ValueError("valid readings contain duplicate meter_id/ts_start pairs")

    load_frame = feeder_load.copy()
    load_frame["feeder_id"] = load_frame["feeder_id"].astype(str)
    load_frame["load_kw"] = pd.to_numeric(load_frame["load_kw"], errors="coerce")
    load_frame = _filter_valid(
        load_frame,
        timestamp_column="ts_start",
        as_of_utc=cutoff_utc,
        holiday_dates=masked_dates,
        outage_masks=outage_masks,
    )
    load_frame = load_frame.loc[load_frame["load_kw"].notna()]
    if load_frame.duplicated(["feeder_id", "ts_start"]).any():
        raise ValueError("valid feeder_load contains duplicate feeder_id/ts_start pairs")

    weather_frame = weather.copy()
    weather_frame["zone"] = weather_frame["zone"].astype(str)
    weather_frame["temp_c"] = pd.to_numeric(weather_frame["temp_c"], errors="coerce")
    weather_frame = _filter_valid(
        weather_frame,
        timestamp_column="ts_start",
        as_of_utc=cutoff_utc,
        holiday_dates=masked_dates,
        outage_masks=None,
    )
    weather_frame = weather_frame.loc[weather_frame["temp_c"].notna()]
    if weather_frame.duplicated(["zone", "ts_start"]).any():
        raise ValueError("valid weather contains duplicate zone/ts_start pairs")

    load_columns = ["ts_start", "load_kw"]
    load_by_feeder = {
        feeder: group[load_columns]
        for feeder, group in load_frame.groupby("feeder_id", sort=False)
    }
    empty_load = load_frame.loc[:, load_columns].iloc[:0]
    weather_columns = ["zone", "ts_start", "temp_c"]
    weather_by_zone = {
        zone: group[weather_columns]
        for zone, group in weather_frame.groupby("zone", sort=False)
    }
    empty_weather = weather_frame.loc[:, weather_columns].iloc[:0]
    targets = meter_dim
    target_readings = reading_frame
    if target_meter_ids is not None:
        targets = meter_dim.loc[meter_dim["meter_id"].isin(target_meter_ids)]
        if targets.empty:
            raise ValueError("target meters must include at least one known meter")
        target_readings = reading_frame.loc[reading_frame["meter_id"].isin(target_meter_ids)]
    grouped = {key: value for key, value in target_readings.groupby("meter_id", sort=False)}
    feature_rows: list[dict[str, object]] = []
    for meter in targets.itertuples(index=False):
        meter_id = meter.meter_id
        group = grouped.get(meter_id)
        if group is None:
            group = reading_frame.iloc[0:0].copy()
        values = group["kwh"].to_numpy(dtype=float)
        local = group["ts_start"].dt.tz_convert(IST)
        hour = local.dt.hour
        weekday = local.dt.day_of_week < 5
        night = (hour <= 5)
        day = hour.between(10, 17)
        night_day_ratio = _ratio(group.loc[night, "kwh"], group.loc[day, "kwh"])
        weekday_ratio = _ratio(
            group.loc[weekday & night, "kwh"], group.loc[weekday & day, "kwh"]
        )
        weekend_ratio = _ratio(
            group.loc[~weekday & night, "kwh"], group.loc[~weekday & day, "kwh"]
        )

        mean_kwh = float(np.mean(values)) if len(values) else float("nan")
        p99 = float(np.quantile(values, 0.99)) if len(values) else float("nan")
        if len(values) and p99 <= 0:
            load_factor = 0.0 if mean_kwh == 0 else float("nan")
        else:
            load_factor = mean_kwh / p99 if len(values) else float("nan")
        zero_share = float(np.mean(values < ZERO_EPS)) if len(values) else float("nan")
        silent_days = (
            float((cutoff_utc - group["ts_start"].max()).total_seconds() / 86400)
            if len(group)
            else float("nan")
        )
        mean_row: dict[str, object] = {
            "meter_id": meter_id,
            "feeder_id": meter.feeder_id,
            "category": meter.category,
            "mean_kwh": mean_kwh,
            "load_factor": float(load_factor),
            "night_day_ratio": night_day_ratio,
            "night_day_ratio_weekday": weekday_ratio,
            "night_day_ratio_weekend": weekend_ratio,
            "zero_share": zero_share,
            "zero_streak_max": _max_zero_streak(group),
            "silent_days": silent_days,
            "step_stat": _step_stat(group, cutoff_local),
            "week_change": _week_change(group, cutoff_local),
            "valid_hours": int(len(group)),
            "history_days": (
                int(
                    (local.max().normalize() - local.min().normalize()).days + 1
                )
                if len(group)
                else 0
            ),
        }

        paired_load = group[["ts_start", "kwh"]].merge(
            load_by_feeder.get(meter.feeder_id, empty_load),
            on="ts_start",
            how="inner",
            validate="one_to_one",
        )
        mean_row["feeder_corr"] = _pearson(
            paired_load["kwh"].to_numpy(dtype=float),
            paired_load["load_kw"].to_numpy(dtype=float),
        )

        paired_weather = group[["ts_start", "kwh", "zone"]].merge(
            weather_by_zone.get(meter.zone, empty_weather),
            on=["zone", "ts_start"],
            how="inner",
            validate="one_to_one",
        )
        mean_row["temp_sensitivity"] = _slope(
            paired_weather["temp_c"].to_numpy(dtype=float),
            paired_weather["kwh"].to_numpy(dtype=float),
        )
        feature_rows.append(mean_row)

    features = pd.DataFrame(feature_rows)
    population = features
    if target_meter_ids is not None:
        means = reading_frame.groupby("meter_id")["kwh"].mean()
        population = meter_dim[["category", "meter_id"]].assign(
            mean_kwh=meter_dim["meter_id"].map(means)
        )
    category_z = pd.Series(np.nan, index=features.index, dtype=float)
    for category, indices in features.groupby("category", sort=False).groups.items():
        peer_values = population.loc[population["category"].eq(category), "mean_kwh"].dropna()
        if peer_values.empty:
            continue
        median = float(peer_values.median())
        mad = float((peer_values - median).abs().median())
        scale = 1.4826 * mad
        if scale <= PEER_EPS:
            q25, q75 = peer_values.quantile([0.25, 0.75])
            scale = float(q75 - q25) / 1.349
        scale = max(scale, PEER_EPS)
        category_z.loc[indices] = (features.loc[indices, "mean_kwh"] - median) / scale
    features["peer_z"] = category_z
    features["energy_balance_gap"] = np.nan

    expected_meters = meter_dim.groupby("feeder_id")["meter_id"].nunique()
    if not reading_frame.empty and not load_frame.empty:
        meter_hourly = (
            reading_frame.groupby(["feeder_id", "ts_start"], as_index=False)
            .agg(meter_sum_kwh=("kwh", "sum"), meter_count=("meter_id", "nunique"))
        )
        balanced = load_frame.merge(
            meter_hourly, on=["feeder_id", "ts_start"], how="inner", validate="one_to_one"
        )
        balanced["expected_meters"] = balanced["feeder_id"].map(expected_meters)
        balanced = balanced.loc[
            balanced["meter_count"].eq(balanced["expected_meters"])
            & balanced["load_kw"].gt(0)
        ].copy()
        if not balanced.empty:
            balanced["gap"] = (
                balanced["load_kw"] - balanced["meter_sum_kwh"]
            ) / balanced["load_kw"]
            gaps = balanced.groupby("feeder_id")["gap"].median()
            features["energy_balance_gap"] = features["feeder_id"].map(gaps)

    features["no_consumption"] = (
        features["zero_share"].ge(NO_CONSUMPTION_ZERO_SHARE)
        | features["silent_days"].ge(SILENT_DAYS)
        | features["valid_hours"].eq(0)
    )
    return features.sort_values("meter_id", kind="stable").reset_index(drop=True)
