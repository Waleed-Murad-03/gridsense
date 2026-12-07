"""Build complete, observed daily consumption and same-category peer bands."""

from __future__ import annotations

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
MIN_PEER_METERS = 5


def _boolean_flag(values: pd.Series, name: str, *, missing: bool) -> pd.Series:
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


def build_daily_history(
    readings: pd.DataFrame,
    meters: pd.DataFrame,
    outage_masks: pd.DataFrame,
    *,
    min_peer_meters: int = MIN_PEER_METERS,
) -> pd.DataFrame:
    """Return one row per meter/IST date; partial or estimated days stay null.

    A daily total requires 24 valid hourly readings. Peer bands are the linear
    25th and 75th percentiles of complete daily totals from other meters in the
    same category. The selected meter is excluded; bands require at least
    ``min_peer_meters`` peers.
    """
    if min_peer_meters < 1:
        raise ValueError("min_peer_meters must be at least 1")
    reading_columns = {"meter_id", "ts_start", "kwh", "is_estimated"}
    meter_columns = {"meter_id", "feeder_id", "category"}
    outage_columns = {"feeder_id", "start_ts", "end_ts"}
    if not reading_columns.issubset(readings.columns):
        raise ValueError(f"readings must contain {sorted(reading_columns)}")
    if not meter_columns.issubset(meters.columns):
        raise ValueError(f"meters must contain {sorted(meter_columns)}")
    if not outage_columns.issubset(outage_masks.columns):
        raise ValueError(f"outage_masks must contain {sorted(outage_columns)}")
    if meters.empty or readings.empty:
        raise ValueError("readings and meter metadata must not be empty")

    metadata = meters[["meter_id", "feeder_id", "category"]].copy()
    for column in ("meter_id", "feeder_id", "category"):
        metadata[column] = metadata[column].astype("string").str.strip()
        if metadata[column].isna().any() or metadata[column].eq("").any():
            raise ValueError(f"meters.{column} contains missing values")
    if metadata["meter_id"].duplicated().any():
        raise ValueError("meters contains duplicate meter_id values")

    data = readings[["meter_id", "ts_start", "kwh", "is_estimated"]].copy()
    data["meter_id"] = data["meter_id"].astype("string").str.strip()
    if data["meter_id"].isna().any() or data["meter_id"].eq("").any():
        raise ValueError("readings.meter_id contains missing values")
    unknown_meters = set(data["meter_id"]) - set(metadata["meter_id"])
    if unknown_meters:
        raise ValueError(
            "readings contains meter IDs missing from metadata: "
            + ", ".join(sorted(unknown_meters)[:5])
        )
    data["ts_start"] = pd.to_datetime(data["ts_start"], utc=True, errors="coerce")
    if data["ts_start"].isna().any():
        raise ValueError("readings.ts_start contains invalid timestamps")
    local_times = data["ts_start"].dt.tz_convert(IST)
    if local_times.ne(local_times.dt.floor("h")).any():
        raise ValueError("readings.ts_start must align to IST hour boundaries")
    if data.duplicated(["meter_id", "ts_start"]).any():
        raise ValueError("readings contains duplicate meter/timestamp rows")

    original_values = data["kwh"]
    data["kwh"] = pd.to_numeric(original_values, errors="coerce")
    if (original_values.notna() & data["kwh"].isna()).any():
        raise ValueError("readings.kwh contains non-numeric values")
    non_null_values = data.loc[data["kwh"].notna(), "kwh"].to_numpy(dtype=float)
    if not np.isfinite(non_null_values).all() or (non_null_values < 0).any():
        raise ValueError("readings.kwh contains non-finite or negative values")

    data["is_estimated"] = _boolean_flag(
        data["is_estimated"], "is_estimated", missing=True
    )
    if "is_masked" in readings:
        data["is_masked"] = _boolean_flag(
            readings["is_masked"], "is_masked", missing=True
        )
    else:
        data["is_masked"] = False

    data = data.merge(metadata, on="meter_id", how="left", validate="many_to_one")
    valid = data["kwh"].notna() & ~data["is_estimated"] & ~data["is_masked"]
    masks = outage_masks[["feeder_id", "start_ts", "end_ts"]].copy()
    if not masks.empty:
        masks["feeder_id"] = masks["feeder_id"].astype("string").str.strip()
        masks["start_ts"] = pd.to_datetime(masks["start_ts"], utc=True, errors="coerce")
        masks["end_ts"] = pd.to_datetime(masks["end_ts"], utc=True, errors="coerce")
        if (
            masks["feeder_id"].isna().any()
            or masks["start_ts"].isna().any()
            or masks["end_ts"].isna().any()
            or masks["start_ts"].ge(masks["end_ts"]).any()
        ):
            raise ValueError("outage_masks contains invalid intervals")
        for event in masks.itertuples(index=False):
            affected = (
                data["feeder_id"].eq(event.feeder_id)
                & data["ts_start"].ge(event.start_ts)
                & data["ts_start"].lt(event.end_ts)
            )
            valid &= ~affected

    data["day"] = data["ts_start"].dt.tz_convert(IST).dt.tz_localize(None).dt.normalize()
    daily = (
        data.loc[valid]
        .groupby(["meter_id", "day"], as_index=False, sort=False)
        .agg(
            consumption_kwh=("kwh", "sum"),
            valid_hours=("kwh", "size"),
        )
    )
    if daily["valid_hours"].gt(24).any():
        raise ValueError("readings contain more than 24 valid hours for a meter/day")

    days = pd.date_range(
        data["day"].min(),
        data["day"].max(),
        freq="D",
    )
    meter_ids = metadata["meter_id"].sort_values().tolist()
    result = pd.MultiIndex.from_product(
        [meter_ids, days], names=["meter_id", "day"]
    ).to_frame(index=False)
    result = result.merge(metadata, on="meter_id", how="left", validate="many_to_one")
    result = result.merge(
        daily, on=["meter_id", "day"], how="left", validate="one_to_one"
    )
    result["valid_hours"] = result["valid_hours"].fillna(0).astype("int16")
    result.loc[result["valid_hours"].ne(24), "consumption_kwh"] = np.nan

    result["peer_lower_kwh"] = np.nan
    result["peer_upper_kwh"] = np.nan
    result["peer_count"] = 0
    for _, cohort in result.groupby(["category", "day"], sort=False):
        complete = cohort["consumption_kwh"].dropna().sort_values()
        count = len(complete)
        missing = cohort.index.difference(complete.index)
        result.loc[missing, "peer_count"] = count
        result.loc[complete.index, "peer_count"] = count - 1
        bounds = ["peer_lower_kwh", "peer_upper_kwh"]
        values = complete.to_numpy()
        if len(missing) and count >= min_peer_meters:
            result.loc[missing, bounds] = np.quantile(values, [0.25, 0.75])
        if count - 1 >= min_peer_meters:
            # A percentile uses the two sorted positions around p * (n - 1).
            # Shift each position past the removed meter in the original array.
            positions = np.array([0.25, 0.75]) * (count - 2)
            left = np.floor(positions).astype(int)
            right = np.ceil(positions).astype(int)
            removed = np.arange(count)[:, None]
            lower = values[left + (left >= removed)]
            upper = values[right + (right >= removed)]
            result.loc[complete.index, bounds] = lower + (upper - lower) * (positions - left)

    result["day"] = result["day"].dt.strftime("%Y-%m-%d")
    return result[
        [
            "meter_id",
            "day",
            "consumption_kwh",
            "valid_hours",
            "peer_lower_kwh",
            "peer_upper_kwh",
            "peer_count",
        ]
    ].sort_values(["meter_id", "day"], ignore_index=True)
