# Raw data inspection — forecast inputs

Read-only inspection of the five files the forecast service needs, done on 2026-12-06 against `data/raw/` on `main`.
All times below are Indian time (IST) unless marked UTC.

## 1. Files at a glance

| File | Rows | Columns | Timestamp format(s) | Units |
|---|---|---|---|---|
| `feeder_load_raw.csv.gz` | 182,619 | feeder_id, timestamp, load_kw, unit | ISO `+05:30` (91,374), ISO `Z` (45,674), `dd/mm/yyyy HH:MM` (45,571) | kW 178,304 · MW 4,315 |
| `weather_raw.csv.gz` | 60,297 | zone, timestamp, temp, humidity_pct, unit | `yyyy-mm-dd HH:MM`, no zone written (it is IST) | C 58,129 · F 2,168 |
| `holidays.csv` | 19 | date, name, note | `yyyy-mm-dd` | — |
| `outage_events.csv` | 59 | event_id, feeder_id, start_ts, end_ts, cause, planned | `yyyy-mm-dd HH:MM:SS` (IST) | — |
| `feeders.csv` | 12 | feeder_id, zone, zone_name, rated_kw, areas, n_meters, area_type | — | rated_kw in kW |

- Load and weather cover **2023-01-01 00:00 to 2024-09-30 23:00 IST** (2022-12-31 18:30 to 2024-09-30 17:30 UTC).
- Because IST is UTC+5:30, every hourly `ts_start` in UTC falls on **:30**, not :00. Joins must use the same converted timestamps on both sides.
- No empty cells in any of the five files. Feeder IDs are already clean (`F01`–`F12`).

## 2. Comparison with `docs/data-rules.md`

| Check | Rules say | Found | Result |
|---|---|---|---|
| MW rows in load | 4,315 | 4,315 | match |
| Duplicate (feeder, hour) in load | 546 | 546 (all identical copies) | match |
| Negative loads | 90 | 90 | match |
| Loads above 1,000 kW | 92 | 92 (all labelled kW) | match |
| °F rows in weather | 2,168 | 2,168 | match |
| Missing hours per feeder | ~155 | ~153 on average; F10 ~275 (see 5-day gap) | roughly match |
| Hottest / coldest hour | 14:00 / 02:00 | 14:00 / 02:00 IST | match |

## 3. New problems not in `docs/data-rules.md`

1. **30 weather rows are labelled `C` but are really °F.** Values 53.3–74.3 "°C" (e.g. 68 °C at 22:00 in March). Converted as °F they become a normal 12–23 °C.
2. **90 load spikes above the feeder's `rated_kw` but below 1,000 kW.** The `above_limit` rule (> 1,000 kW) misses them. They are 1.2×–12.8× the rating and all more than 3× the feeder's usual load for that hour. Example: F01 (rated 88 kW) shows 973 kW.
3. **Weather also has duplicates and gaps.** 180 duplicate (zone, hour) rows (identical copies) and about 290–340 missing hours per zone. The rules only describe duplicates and gaps for meter readings and feeder load.

## 4. Feeders, zones and rated_kw

| Feeder | Zone | Zone name | rated_kw | Area type |
|---|---|---|---|---|
| F01 | Z1 | Coastal | 88 | semi-urban |
| F02 | Z1 | Coastal | 194 | semi-urban |
| F03 | Z1 | Coastal | 170 | semi-urban |
| F04 | Z2 | Hills | 90 | rural |
| F05 | Z2 | Hills | 65 | rural |
| F06 | Z2 | Hills | 71 | rural |
| F07 | Z3 | Urban Core | 107 | urban |
| F08 | Z3 | Urban Core | 184 | urban |
| F09 | Z3 | Urban Core | 143 | urban |
| F10 | Z4 | Industrial Belt | 308 | urban |
| F11 | Z4 | Industrial Belt | 197 | urban |
| F12 | Z4 | Industrial Belt | 339 | urban |

- 12 feeders, 4 zones, 3 feeders per zone. Weather is per zone, so load joins weather through `feeders.zone`.
- **Real load never exceeds rated_kw.** After removing spikes, every feeder peaks at exactly 74% of its rating (a sign the data is synthetic). Any value above rated_kw is bad data.

## 5. Gaps in feeder load

- 1,959 feeder-hours have no row at all: 1,803 single-hour gaps, 18 two-hour gaps, and one long gap.
- **F10 has a 120-hour (5-day) gap in November 2023.** It is longer than 2 hours, so by the rules it must stay missing (no interpolation).

## 6. Outages

- 59 outages, all 12 feeders covered (3–8 each), 39 in 2023 and 20 in 2024.
- Causes: conductor_snap 11, transformer_fault 10, scheduled_maintenance 10 (the 10 `planned = 1`), tree_on_line 10, overload_trip 9, storm_damage 9.
- Duration 1.0–8.8 h, median 2.8 h, mean 3.2 h.

| Feeder | F01 | F02 | F03 | F04 | F05 | F06 | F07 | F08 | F09 | F10 | F11 | F12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Outages | 5 | 5 | 4 | 6 | 3 | 5 | 4 | 5 | 4 | 4 | 6 | 8 |
| Outage hours | 15.8 | 16.7 | 9.3 | 15.5 | 7.8 | 18.2 | 16.4 | 14.5 | 12.9 | 12.9 | 25.8 | 21.8 |

**Outages are visible in the load data.** The outages touch 218 hourly slots:

- **159 have load exactly 0.** These are *all* the zero loads in the file; no zero appears outside an outage.
- 58 (mostly the last hour, when power returns mid-hour) have normal or slightly reduced load.
- 1 has no row in the load file.

So the zeros are real ("no power delivered"), not missing values, but they are not normal demand. How to treat them in training is still to be decided.

**What the docs say:** `data-rules.md` and `data/README.md` only say outage times are IST. `DATA_CARD.md` does not mention outages. `contracts/tables.sql` defines `outage_events (event_id, feeder_id, start_ts, end_ts, cause, planned)` with UTC timestamps. No document says how to treat load during outages.

## 7. Holidays

- 19 dates (12 in 2023, 7 in 2024), last one 2024-09-07. Every row says "illustrative calendar - verify dates before relying on them".
- No holidays are listed for Oct–Dec 2024, which is the hidden review period (Diwali falls in it).
- Holidays are local dates, so they must be matched to the **IST** date of each hour, not the UTC date.

## 8. To raise with the team

- Add the three new problems (section 3) to `docs/data-rules.md`.
- Agree how to treat load during outages.
