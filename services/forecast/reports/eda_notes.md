# EDA notes — training period only

**Data used:** training period only (Mon 2 Jan 2023 → Sun 31 Mar 2024, IST). Validation and test were not loaded. Outage hours, estimated (interpolated) hours and empty hours are left out, so they don't distort the patterns. That leaves **129,231 of 131,040** training feeder-hours.
Load is mostly shown as a **share of the feeder's rated_kw**, so feeders of different sizes can be compared.
Code: `src/eda.py`. Charts: `reports/figures/`. Exact numbers: `reports/figures/eda_numbers.txt`.

## 1. Load over time — `01_load_over_time.png`

One feeder per zone (F01, F04, F07, F12), daily average and daily peak.

- Load is very **stable over the year**: no trend, no jumps. Monthly averages only range from 39.3% of rated (Oct 2023) to 42.7% (May 2023).
- The regular downward spikes are **weekends and holidays** (deepest on holidays).
- A slight lift in hot months (Mar–May) and a dip in Sep–Nov.

**Supports:** recent load as input (the level barely drifts), calendar flags, a mild seasonal effect that temperature can carry.

## 2. Daily pattern by zone — `02_hourly_profile_by_zone.png`

- A strong daily cycle in **Indian time**: lowest at **03:00**, rising from 05:00, a small **lunch dip at 12:00**, busiest in the afternoon.
- **Peak hour differs by zone:** Urban Core and Industrial peak at **14:00**, Coastal at **16:00**, and **Hills in the evening at 19:00**.
- On weekdays the peak is 2.4×–3.5× the night low. Weekends have the same shape, just lower.

**Supports:** `hour_ist` (as sine/cosine so 23:00 and 00:00 are close), and a **feeder ID / embedding** so the model can learn each feeder's own daily shape (Hills is clearly different).

## 3. Weekday and holidays — `03_weekday_and_holiday.png`

- **Mon–Fri are almost identical** (43.4–43.6% of rated). **Saturday and Sunday are identical too** (36.7%), about 16% lower.
- **Holidays on a weekday are even lower than a Sunday:** 26.2% vs 43.5% on normal weekdays (**−40%**), with a flatter daytime curve.
- Only **14 holidays** in training (12 on weekdays), so the model sees few examples.

**Supports:** `is_weekend` (Sat + Sun, confirmed), and `is_holiday` as a **separate** flag (a holiday is not just "another Sunday"). `dow_ist` adds little beyond the weekend flag but is cheap to keep. The holiday flag is important but rare, so holiday errors need watching in validation and test.

## 4. Load against temperature — `04_load_vs_temperature.png`

Daily average temperature vs daily average load, normal weekdays only (so weekends and holidays don't blur it).

- **Hotter days use more electricity** in every zone (cooling). Correlation r = 0.72 Coastal, 0.71 Hills, **0.90 Urban Core**, 0.74 Industrial.
- **Hills** is flat below about 23 °C and only rises on warmer days.
- **No cold-day effect**: temperatures never get cold enough (lowest daily average about 18 °C).
- In a simple linear check, temperature adds R² +0.007 on top of feeder × hour + weekday + holiday (0.946 → 0.953). That sounds small because the hourly shape explains most of the variation, but temperature is what moves the **day-to-day level** up and down.

**Supports:** `temp_c` as an input, ideally for the **target hours** (weather forecast in real use).

## 5. How similar the feeders are — `05_feeder_similarity.png`

- As a **share of rated_kw, all feeders look alike**: average 36–44% of rated, 99th percentile 64–69%.
- Hourly load is highly correlated between feeders: **median r = 0.91**. Feeders in the **same zone** are more alike (0.96) than feeders in different zones (0.87).
- **F06 (Hills) is the odd one out**: a strong evening peak and low midday, correlation only 0.51–0.92 with the others.

**Supports:** scaling load **per feeder by rated_kw**, training **one shared model** for all 12 feeders (more data per pattern), plus a **feeder embedding** to handle differences like F06.

## 6. How much the load repeats — `06_weekly_repeat.png`

- Correlation with the load **24 h earlier is 0.90**, **one week (168 h) earlier is 0.94**, and two weeks earlier is also 0.94. The weekly repeat is stronger than the daily one, because "yesterday" is sometimes a different kind of day (Friday → Saturday).
- Simply **copying the same hour last week** gives a WAPE of **7.0%**. Copying yesterday gives 10.2%.

**Supports:** a look-back of **L = 168 hours** (one full week), and "same hour last week" as the **baseline to beat**.

## Summary: which features look useful

| Feature | Useful? | Why |
|---|---|---|
| Past load (168 h look-back) | **Yes, most important** | Load repeats strongly from week to week (r = 0.94) |
| `hour_ist` (sine/cosine) | **Yes** | Strong daily cycle in Indian time |
| `is_weekend` | **Yes** | Sat/Sun about 16% lower; Sat = Sun |
| `is_holiday` | **Yes, but rare** | 40% lower than normal weekdays; only 14 examples in train |
| `dow_ist` (sine/cosine) | Small | Mon–Fri are the same; keep it, it costs little |
| `temp_c` | **Yes** | Hot days raise demand (r = 0.71–0.90); drives day-to-day level |
| `humidity_pct` | **No** | Strongly tied to temperature (r = −0.73 to −0.82) and adds **nothing** once temperature is in (R² +0.0000) |
| Feeder ID embedding | **Yes** | Shapes differ by zone and F06 is unusual |
| `rated_kw` | Yes, for scaling | Puts every feeder on the same 0–0.7 scale |
| `is_outage` (look-back) | Yes, as a flag | Tells the model why some past hours are zero |

**Humidity:** it moves opposite to temperature (humid days are cooler), so it carries the same information. Once temperature is known, humidity explains nothing extra. **Recommendation: leave humidity out of the model inputs** for now (it stays in the table and can be added back later).

## Limits

- The data is synthetic (see `data/DATA_CARD.md`); the weather–demand link is simplified.
- Only one year of each season and 14 holidays in training.
- The holiday calendar is illustrative and has no dates for the hidden Oct–Dec 2024 period.
