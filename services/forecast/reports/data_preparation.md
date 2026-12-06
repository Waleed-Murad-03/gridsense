# Data preparation for training

Code: `src/prepare_windows.py`. Output: `data/processed/forecast/windows/{train,validation,test}.npz` and `data/processed/forecast/scaler.json`.

## Scaling (fitted on the training period only)

| Input | How it is scaled | Fitted on |
|---|---|---|
| Load | `load_kw / rated_kw`, **per feeder** | Nothing to fit (rated_kw is a fixed feeder property from `feeders.csv`) |
| Temperature | `(temp_c − 26.52) / 4.23` (standard scaler) | Training rows only (2 Jan 2023 – 31 Mar 2024, 131,040 rows) |
| Hour, weekday | sine and cosine, so 23:00 is next to 00:00 and Sunday next to Monday | Nothing to fit |
| Flags | 0 / 1 | Nothing to fit |

**Why load is scaled per feeder by rated_kw (not globally):** feeders range from 65 to 339 kW rated. A global scaler would make the big Industrial feeders dominate the training loss. The EDA showed that as a share of rated_kw all feeders sit in the same range (average 36–44%, peak about 74%), so one shared model can learn from all 12 at once. rated_kw needs no fitting, so it cannot leak anything from validation or test.

**Leakage check:** the temperature mean in the scaler (26.52 °C) equals the training mean; validation (27.80 °C) and test (24.15 °C) have different means and were not used.

**Humidity is left out** of the inputs: the EDA showed it adds nothing once temperature is known (`reports/eda_notes.md`). It can be added back by editing the feature lists.

## Windows

One window = one feeder, one forecast made at **00:00 Indian time** for that Indian day.

| Part | Shape per window | Contents |
|---|---|---|
| `X_past` | 168 × 10 | last 168 hours (one week): load_scaled, temp_z, hour sin/cos, weekday sin/cos, is_weekend, is_holiday, is_outage, load_is_estimated |
| `X_future` | 24 × 7 | the 24 target hours: temp_z, hour sin/cos, weekday sin/cos, is_weekend, is_holiday (known in advance) |
| `feeder_idx` | 1 | 0–11 (F01–F12), for the feeder embedding |
| `y` | 24 | load_scaled of the 24 target hours (× rated_kw gives kW) |
| `y_mask` | 24 | True = use in loss and scores; **False = outage hour, excluded** |

Also stored: `rated_kw` (to convert back to kW) and `target_start` (UTC time of the first target hour).

- **Actual weather** is used for the target hours for now. In real use this would be a **weather forecast**, which is less accurate, so real errors will be somewhat higher.
- Estimated (interpolated) target hours stay in the loss (1–2 hour gaps only, about 1.2–1.4% of hours).

## Window counts

| Period | Possible (days × 12) | Windows | Skipped | Masked target hours (outage) | Windows with an outage in the look-back (kept) |
|---|---|---|---|---|---|
| Train | 455 × 12 = 5,460 | **5,376** | 84 | 174 | 322 |
| Validation | 91 × 12 = 1,092 | **1,092** | 0 | 10 | 22 |
| Test | 91 × 12 = 1,092 | **1,092** | 0 | 34 | 66 |

Array shapes: train `X_past (5376, 168, 10)`, `X_future (5376, 24, 7)`, `y (5376, 24)`; validation and test `(1092, 168, 10)`, `(1092, 24, 7)`, `(1092, 24)`.

**Why windows were skipped (all in train):**

- **72**: the first 6 days (2–7 Jan 2023) for every feeder. A one-week look-back would need data before 1 Jan 2023.
- **12 for F10**: 5 days whose targets fall in the 5-day gap (10–14 Nov 2023), plus 7 days whose look-back week overlaps it.
- **F02's last empty hour** (30 Sep 2024, 23:00) is in the unused day, so no window needs it: 0 skipped.

**Validation and test:** the first look-back starts the week before the period (25 Mar 2024 for validation, 24 Jun 2024 for test). That is allowed; every target hour is inside its own period (checked in code).
