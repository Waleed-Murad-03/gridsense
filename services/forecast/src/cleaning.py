"""Cleaning steps for the forecast inputs (feeder load and weather).

Each step takes a DataFrame and returns the cleaned DataFrame. Rows that are
set aside go into a shared quarantine list, and every step records how many
rows it changed in a shared counts list, so nothing is removed silently.
Rules follow docs/data-rules.md.
"""
import pandas as pd

LOCAL_TZ = "Asia/Kolkata"
QUARANTINE_COLUMNS = ["source_file", "row_number", "reason", "raw_row"]


class Log:
    """Collects quarantined rows and per-step counts."""

    def __init__(self):
        self.quarantined = []  # list of DataFrames with QUARANTINE_COLUMNS
        self.counts = []       # list of dicts: step, dataset, action, rows

    def count(self, step, dataset, action, rows):
        self.counts.append(dict(step=step, dataset=dataset, action=action, rows=int(rows)))

    def quarantine(self, df, mask, reason, step, dataset):
        """Move rows where mask is True out of df and into quarantine."""
        bad = df.loc[mask, ["source_file", "row_number", "raw_row"]].assign(reason=reason)
        self.quarantined.append(bad[QUARANTINE_COLUMNS])
        self.count(step, dataset, f"quarantined: {reason}", len(bad))
        return df.loc[~mask].copy()

    def quarantine_table(self):
        if not self.quarantined:
            return pd.DataFrame(columns=QUARANTINE_COLUMNS)
        return pd.concat(self.quarantined, ignore_index=True)

    def counts_table(self):
        return pd.DataFrame(self.counts, columns=["step", "dataset", "action", "rows"])


def read_raw(path, source_file):
    """Read a raw CSV as text, remembering where each row came from.

    row_number is the 1-based data row in the file (the header is not counted).
    raw_row is the original line, rebuilt from the text values.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    columns = list(df.columns)
    df["raw_row"] = df[columns].agg(",".join, axis=1)
    df["row_number"] = range(1, len(df) + 1)
    df["source_file"] = source_file
    return df


def to_utc(series, local_tz=LOCAL_TZ):
    """Convert a column of mixed-format timestamps to UTC (from docs/data-rules.md)."""
    s = series.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")

    iso = s.str.contains("T")          # ISO: ...+05:30 or ...Z
    out[iso] = pd.to_datetime(s[iso], utc=True, format="ISO8601", errors="coerce")

    dmy = s.str.contains("/")          # day/month/year, Indian time
    out[dmy] = (pd.to_datetime(s[dmy], format="%d/%m/%Y %H:%M", errors="coerce")
                .dt.tz_localize(local_tz).dt.tz_convert("UTC"))

    plain = ~iso & ~dmy                # "2024-01-01 05:30", Indian time
    out[plain] = (pd.to_datetime(s[plain], errors="coerce")
                  .dt.tz_localize(local_tz).dt.tz_convert("UTC"))
    return out


def fix_timestamps(df, log, dataset):
    """Step 1: add ts_start (UTC, start of the hour) from the raw timestamp column."""
    s = df["timestamp"].str.strip()
    log.count("1 timestamps", dataset, "converted from ISO with +05:30",
              s.str.contains(r"T.*\+05:30$").sum())
    log.count("1 timestamps", dataset, "kept as UTC (ISO with Z)", s.str.endswith("Z").sum())
    log.count("1 timestamps", dataset, "converted from dd/mm/yyyy (IST)", s.str.contains("/").sum())
    log.count("1 timestamps", dataset, "converted from yyyy-mm-dd HH:MM (IST)",
              (~s.str.contains("T") & ~s.str.contains("/")).sum())

    df["ts_start"] = to_utc(df["timestamp"])
    df = log.quarantine(df, df["ts_start"].isna(), "bad_timestamp", "1 timestamps", dataset)

    # Every hour should start on a whole hour in Indian time.
    off_hour = df["ts_start"].dt.tz_convert(LOCAL_TZ).dt.minute != 0
    df = log.quarantine(df, off_hour, "not_on_hour", "1 timestamps", dataset)
    return df


def fix_load_units(df, log):
    """Step 2a: load_kw as a number in kW (MW rows are multiplied by 1,000)."""
    step, dataset = "2 units", "load"
    df["load_kw"] = pd.to_numeric(df["load_kw"], errors="coerce")
    df = log.quarantine(df, df["load_kw"].isna(), "not_numeric", step, dataset)
    df = log.quarantine(df, ~df["unit"].isin(["kW", "MW"]), "unknown_unit", step, dataset)

    mw = df["unit"] == "MW"
    df.loc[mw, "load_kw"] = df.loc[mw, "load_kw"] * 1000
    log.count(step, dataset, "MW converted to kW (x 1,000)", mw.sum())
    return df


def fix_weather_units(df, log):
    """Step 2b: temp_c in degrees C (F rows: C = (F - 32) x 5 / 9) and numeric humidity."""
    step, dataset = "2 units", "weather"
    df["temp_c"] = pd.to_numeric(df["temp"], errors="coerce")
    df["humidity_pct"] = pd.to_numeric(df["humidity_pct"], errors="coerce")
    bad = df["temp_c"].isna() | df["humidity_pct"].isna()
    df = log.quarantine(df, bad, "not_numeric", step, dataset)
    df = log.quarantine(df, ~df["unit"].isin(["C", "F"]), "unknown_unit", step, dataset)

    f = df["unit"] == "F"
    df.loc[f, "temp_c"] = (df.loc[f, "temp_c"] - 32) * 5 / 9
    log.count(step, dataset, "F converted to C", f.sum())
    return df


MISLABELLED_C_THRESHOLD = 50.0  # no real air temperature here is above ~40 C


def fix_mislabelled_celsius(df, log):
    """Step 3: rows labelled C with values above 50 are really F; convert them.

    Not in docs/data-rules.md yet: found during inspection (30 rows, 53-74 "C").
    """
    wrong = (df["unit"] == "C") & (df["temp_c"] > MISLABELLED_C_THRESHOLD)
    df.loc[wrong, "temp_c"] = (df.loc[wrong, "temp_c"] - 32) * 5 / 9
    log.count("3 mislabelled C", "weather", "labelled C but really F, converted to C", wrong.sum())
    return df


def remove_duplicates(df, log, key, value, dataset):
    """Step 4: same key and same hour more than once -> keep the last row in the file.

    The earlier copies go to quarantine with reason "duplicate".
    """
    df = df.sort_values("row_number")
    earlier_copy = df.duplicated([key, "ts_start"], keep="last")
    differing = (df[df.duplicated([key, "ts_start"], keep=False)]
                 .groupby([key, "ts_start"])[value].nunique().gt(1).sum())
    log.count("4 duplicates", dataset, "duplicate groups where copies disagree", differing)
    return log.quarantine(df, earlier_copy, "duplicate", "4 duplicates", dataset)


ABOVE_LIMIT_KW = 1000.0  # docs/data-rules.md: normal feeders run at about 26 to 151 kW


def quarantine_impossible_load(df, log):
    """Step 5: negative loads (impossible) and loads above 1,000 kW (suspicious)."""
    step = "5 negative / above limit"
    df = log.quarantine(df, df["load_kw"] < 0, "negative_value", step, "load")
    df = log.quarantine(df, df["load_kw"] > ABOVE_LIMIT_KW, "above_limit", step, "load")
    return df


def quarantine_above_rated(df, feeders, log):
    """Step 6: loads above the feeder's rated_kw (but not above 1,000 kW) are spikes.

    Not in docs/data-rules.md yet: real load in this data peaks at 74% of rated_kw,
    so anything above the rating is bad data.
    """
    step = "6 above rated"
    rated = feeders.set_index("feeder_id")["rated_kw"].astype(float)
    df = log.quarantine(df, ~df["feeder_id"].isin(rated.index), "unknown_feeder", step, "load")
    over = df["load_kw"] > df["feeder_id"].map(rated)
    return log.quarantine(df, over, "above_rated", step, "load")


# Data period (docs/data-rules.md section 7), first and last hour in Indian time.
PERIOD_START = pd.Timestamp("2023-01-01 00:00", tz=LOCAL_TZ).tz_convert("UTC")
PERIOD_END = pd.Timestamp("2024-09-30 23:00", tz=LOCAL_TZ).tz_convert("UTC")
MAX_FILL_HOURS = 2


def fill_short_gaps(df, log, key, value_cols, dataset):
    """Step 7: put every key on a full hourly timeline and handle missing hours.

    A gap is an hour with no value (never in the file, or its row was quarantined).
    Gaps of 1-2 hours with real values on both sides are linearly interpolated and
    marked is_estimated = True. Longer gaps stay empty (never filled with zero).
    """
    step = "7 gaps"
    hours = pd.date_range(PERIOD_START, PERIOD_END, freq="h", name="ts_start")
    log.count(step, dataset, "rows outside the data period (dropped from timeline)",
              (~df["ts_start"].isin(hours)).sum())
    keys = sorted(df[key].unique())
    grid = pd.MultiIndex.from_product([keys, hours], names=[key, "ts_start"])
    out = df.set_index([key, "ts_start"])[value_cols].reindex(grid).reset_index()

    missing = out[value_cols[0]].isna()
    # Label each run of consecutive missing hours per key, and measure its length.
    run_id = (missing != missing.groupby(out[key]).shift()).cumsum()
    run_len = missing.groupby(run_id).transform("sum")
    filled = out.groupby(key)[value_cols].transform(
        lambda s: s.interpolate(method="linear", limit_area="inside"))
    fill = missing & (run_len <= MAX_FILL_HOURS) & filled[value_cols[0]].notna()
    out.loc[fill, value_cols] = filled.loc[fill, value_cols]
    out["is_estimated"] = fill

    log.count(step, dataset, "hours on full timeline", len(out))
    log.count(step, dataset, "missing hours before filling", missing.sum())
    log.count(step, dataset, "filled by interpolation (1-2 h gaps), is_estimated=True", fill.sum())
    log.count(step, dataset, "left empty (gap > 2 h or at the edges)", (missing & ~fill).sum())
    empty = missing & ~fill
    longest = run_len[empty].max() if empty.any() else 0
    log.count(step, dataset, "longest gap left empty (hours)", longest)
    return out


def outage_hours(outages):
    """Every (feeder_id, ts_start) hour touched by an outage, including the final
    partial hour. Outage times are IST and are converted to UTC here.

    is_planned is True if any outage covering that hour is planned maintenance.
    """
    rows = []
    for o in outages.itertuples():
        start = pd.Timestamp(o.start_ts, tz=LOCAL_TZ).floor("h")
        end = pd.Timestamp(o.end_ts, tz=LOCAL_TZ)
        for t in pd.date_range(start, end - pd.Timedelta(seconds=1), freq="h"):
            rows.append((o.feeder_id, t.tz_convert("UTC"), str(o.planned).strip() == "1"))
    hrs = pd.DataFrame(rows, columns=["feeder_id", "ts_start", "is_planned"])
    return hrs.groupby(["feeder_id", "ts_start"], as_index=False)["is_planned"].any()


def add_outage_flags(load, outages, log):
    """Step 8: mark outage hours. Load values are NOT changed (zeros in outages are real).

    is_outage          True for every hour inside any outage (incl. the final partial hour)
    is_planned_outage  True when that outage is planned maintenance
    Rule (reports/outage_rule.md): outage target hours are masked from training and scoring.
    """
    step = "8 outage flags"
    hrs = outage_hours(outages)
    n_before = len(load)
    load = load.merge(hrs, on=["feeder_id", "ts_start"], how="left")
    assert len(load) == n_before, "outage join changed the row count"
    load["is_outage"] = load["is_planned"].notna()
    load["is_planned_outage"] = load["is_planned"].fillna(False).astype(bool)
    load = load.drop(columns="is_planned")

    log.count(step, "load", "outage hours in outage_events.csv", len(hrs))
    log.count(step, "load", "hours flagged is_outage", load["is_outage"].sum())
    log.count(step, "load", "hours flagged is_planned_outage", load["is_planned_outage"].sum())
    zeros = load["load_kw"] == 0
    log.count(step, "load", "zero loads inside outages (kept as is)", (zeros & load["is_outage"]).sum())
    log.count(step, "load", "zero loads outside outages", (zeros & ~load["is_outage"]).sum())
    log.count(step, "load", "outage hours with empty load", (load["is_outage"] & load["load_kw"].isna()).sum())
    return load
