# Data rules

**Everyone reads this before cleaning any data.** Each of us cleans our own data inside our own service, as the trainers asked. These rules make sure we all clean it **the same way**, so our results fit together later.

Every rule and number below was checked against the actual files in `data/raw/`.

---

## The 6 golden rules

1. **Never edit the files in `data/raw/`.** Read them, clean a copy, and save the result somewhere else.
2. **All times in UTC.** Convert every timestamp to UTC, and use the time the hour **starts**.
3. **One unit per measurement:** power in **kW**, energy in **kWh**, temperature in **°C**.
4. **IDs in capital letters with no spaces:** `M000123`, `F01`, `C01`.
5. **A missing value is not zero.** Never fill gaps with 0. Zero means "no electricity used", and missing means "we don't know".
6. **Don't silently delete bad rows.** Set them aside with a reason (see "Bad data" below), and write down how many you removed and why.

---

## 1. Time

The raw files use **three different timestamp formats**. All of them are converted to UTC like this:

| Format in the file | Example | Meaning | How to convert |
|---|---|---|---|
| ISO with `+05:30` | `2024-01-01T05:30:00+05:30` | Indian time, clearly marked | Convert to UTC |
| ISO with `Z` | `2024-01-01T00:00:00Z` | Already UTC | Keep as is |
| Day/month/year | `01/01/2024 05:30` | **Indian time** (no zone written) | Read as **day first**, treat as Asia/Kolkata, convert to UTC |
| Date and time, no zone | `2024-01-01 05:30` | **Indian time** | Treat as Asia/Kolkata, convert to UTC |

- The day/month/year format really is **day first**: some values have a first number above 12, so it can't be month first.
- **Weather timestamps have no time zone written, but they are Indian time.** We checked: the hottest hour in the raw data is 14:00 and the coldest is 02:00, which only makes sense in local time.
- `outage_events.csv` times have no zone either, and they are Indian time (the trainers' data README says so). `complaints.csv` times have `+05:30` written in.
- **Example:** `2024-01-01T05:30:00+05:30` and `2024-01-01T00:00:00Z` are **the same moment**. Store it as `2024-01-01 00:00:00 UTC`.
- When you **show** times to a person (charts, the website), convert back to Asia/Kolkata.

## 2. Units

| File | Column | Wrong unit found | How many rows | Fix |
|---|---|---|---|---|
| meter_readings | `value` | **Wh** instead of kWh | 195,324 | divide by 1,000 |
| feeder_load_raw | `load_kw` | **MW** instead of kW | 4,315 | multiply by 1,000 |
| weather_raw | `temp` | **°F** instead of °C | 2,168 | °C = (°F − 32) × 5 ÷ 9 |
| weather_raw | `temp` | Labelled **°C but really °F** (values like 68 or 74) | 30 | If `unit` is C and the value is **above 50**, treat it as °F and convert. No real reading here comes close to 50 °C. |

Always check the `unit` column **before** using a value, and then check that the value makes sense for that unit.

## 3. Identifiers

- **Meter IDs** appear as `M000123`, `m000123` and `M000123 ` (with a trailing space). That makes 1,798 "different" meters in the readings. After removing spaces and using capitals, there are exactly **600**, and all of them exist in `meters.csv`.
  Fix: `meter_id.str.strip().str.upper()`
- **Feeder IDs** are `F01` to `F12`. (The brief's examples say `F012`; ignore that and use `F01`.)

## 4. Bad data: what to do with it

| Problem | Example | Rule |
|---|---|---|
| **Empty value** | 3,817 meter readings have an empty `value` | Missing, **not zero**. Leave it empty. |
| **Duplicate** | Same meter (or feeder, or zone) and same hour twice: 11,633 extra copies in the readings, 546 in feeder load, 180 in weather | Keep **one**: the **last** row in the file. In 3,427 meter cases the two copies have different values, so "keep last" is a rule we chose; write it down. |
| **Negative value** | 765 meter readings, 90 feeder loads | Impossible. **Set aside** with reason `negative_value`. |
| **Too big (meter)** | A reading above **1.5 × the meter's `sanctioned_kw`** in one hour (1,874 readings) | **Set aside** with reason `above_limit`. Why 1.5× and not 1.0×: 211 readings sit between 1.0× and 1.5×, mostly from three meters that routinely run at their contract limit. Those are real, not errors. (Found by Sreedevi.) |
| **Too big (feeder)** | A load above the feeder's own **`rated_kw`** in `feeders.csv` (182 rows) | **Set aside** with reason `above_limit`. Why not a flat 1,000 kW: normal load stays below 75% of rated, and every bad row is above 120%, but 90 of these spikes are under 1,000 kW on the smaller feeders. (Found by Diya and Sreedevi.) |
| **Gap** (hour missing) | About 155 missing hours per feeder; about 1,227 missing hours in weather (roughly 300 per zone) | 1 to 2 missing hours: you **may** fill them in (interpolate) and mark `is_estimated = True`. Longer gaps: **leave them missing**. |
| **Quality flag `E`** | 19,606 meter readings have `quality = E` | Probably "estimated by the meter system". Keep them, but set `is_estimated = True`. |

**"Set aside"** means: save the bad rows to a separate file with a `reason` column, for example `data/processed/<your-module>/quarantine.csv`. Don't just drop them. We'll need the counts for our data quality report.

## 5. Column names after cleaning

Use the same names as the trainers' official tables (`contracts/tables.sql`), so our data fits the shared database later:

| Data | Columns |
|---|---|
| Meter readings | `meter_id`, `ts_start`, `kwh`, `is_estimated` |
| Feeder load | `feeder_id`, `ts_start`, `load_kw`, `is_estimated` |
| Weather | `zone`, `ts_start`, `temp_c`, `humidity_pct` |
| Bad rows | `source_file`, `row_number`, `reason`, `raw_row` |

`ts_start` = the UTC time the hour starts.

## 6. Where to save

- Cleaned data: `data/processed/<your-module>/`, for example `data/processed/forecast/clean_load.csv`.
- No file over 50 MB in Git. If yours is bigger, tell Waleed before pushing.
- Don't commit trained model files. They go in MLflow later.

## 7. Date ranges (good to know)

| File | Covers (Indian time) |
|---|---|
| Meter readings | 1 Jan 2024 to 30 Sep 2024 |
| Feeder load, weather | 1 Jan 2023 to 30 Sep 2024 |
| Outages, complaints | 2023 to 2024 |

The trainers kept **Oct to Dec 2024** hidden. They'll run it through our system at the review, so build something that works on data it hasn't seen. **Never split time-series data randomly**: always train on earlier dates and test on later ones.

## 8. Copy-paste helper

This handles all the timestamp formats and was tested on every raw file:

```python
import pandas as pd

def to_utc(series, local_tz="Asia/Kolkata"):
    """Convert a column of mixed-format timestamps to UTC."""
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

# Example: feeder load
df = pd.read_csv("data/raw/feeder_load_raw.csv.gz", dtype=str)
df["ts_start"] = to_utc(df["timestamp"])
df["load_kw"] = pd.to_numeric(df["load_kw"], errors="coerce")
df.loc[df["unit"] == "MW", "load_kw"] *= 1000
```

## 9. Change log

| Date | Change | Found by |
|---|---|---|
| 6 Dec 2026 | Meter limit changed from 1.0× to **1.5× sanctioned_kw** | Sreedevi |
| 6 Dec 2026 | Feeder limit changed from a flat 1,000 kW to each feeder's **rated_kw** | Diya, Sreedevi |
| 6 Dec 2026 | Added: 30 weather rows labelled °C that are really °F | Diya |
| 6 Dec 2026 | Added: 180 weather duplicates and about 1,227 missing weather hours | Diya |

## 10. Questions we've asked the trainers

- What exactly does `quality = E` mean?
- What's the difference between `false_positive` and `no_issue` in `inspections.csv`?

Until they answer, follow the rules above. If you find a new problem in the data, tell the team and we'll add it here.
