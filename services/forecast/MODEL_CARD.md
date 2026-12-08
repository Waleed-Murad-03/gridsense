# Model card: GridSense day-ahead feeder load forecast (LSTM)

| | |
|---|---|
| **Owner** | Diya (Demand Forecasting, deep learning), GridSense capstone |
| **Versions** | `lstm-v1`: scored; all accuracy below comes from this one. `lstm-v1-full`: production; same settings, trained on all data |
| **Code** | `services/forecast/src/` (see `README.md` to reproduce) |
| **Model files** | `services/forecast/models/lstm-v1/` and `models/lstm-v1-full/` (in git, about 0.18 MB each, so the service runs on a fresh clone; also logged in MLflow, experiment `gridsense-forecast`; `lstm-v1-full` = the registry champion) |
| **Status** | Ready for the FastAPI service; not yet deployed |

## 1. Purpose and intended use

**What it does:** forecasts the **next 24 hours of electrical load (kW)** for each of the 12 feeders (F01–F12). The forecast is made at midnight India time for the coming day.

**Intended uses**
- Day-ahead planning by grid operators: expected peak, when it happens, and energy for the day.
- Comparison against actual load to spot unusual days.
- The `/api/v1/forecast` endpoints of the forecast service.

**Not intended for**
- Forecasting outages, or load during outages.
- Feeders other than F01–F12.
- More than 24 hours ahead.
- Billing or anything that needs exact meter-level numbers.

## 2. Inputs and outputs

**Input:** one feeder at forecast time T (00:00 India time; 06:00, 12:00 and 18:00 are also accepted, because the model was trained on those too). The input has three parts:

| Part | Hours | What |
|---|---|---|
| Past | the 168 hours (1 week) before T | load, temperature, hour, weekday, weekend, holiday, outage flag, "load was estimated" flag |
| Known future | the 24 hours from T | temperature, hour, weekday, weekend, holiday |
| Feeder | – | feeder ID (F01–F12) |

**Output:** 24 rows in the contract format (`contracts/tables.sql`, table `forecasts`):

| Column | Meaning |
|---|---|
| `feeder_id` | F01–F12 |
| `target_ts` | Start of the forecast hour, **UTC** |
| `predicted_kw` | Forecast load in kW (never negative) |
| `model_version` | `lstm-v1-full` or `lstm-v1` |

**How to use:**

```python
from predict import predict_next_24h          # src/predict.py
predict_next_24h("F06", "2024-09-29T00:00+05:30")   # 24 rows, model lstm-v1-full
```

**The function refuses, with a clear message, if any of these is true:**
- The feeder is unknown.
- The time has no time zone, or is not at one of the allowed forecast hours.
- Any load hour in the past week is empty. Empty load is never filled with zero.
- Temperature or calendar data is missing for any of the 24 hours.

## 3. Data

> **The data is synthetic** (generated for the capstone), not from a real utility.

**Files used:** `feeder_load_raw.csv.gz`, `weather_raw.csv.gz`, `holidays.csv`, `outage_events.csv`, `feeders.csv` (from `data/raw`, never edited).

**Coverage:** 1 Jan 2023 – 30 Sep 2024, hourly, 12 feeders in 4 weather zones.

**Combining the files**
- Load and weather are joined through each feeder's zone in `feeders.csv`.
- Holidays are matched to India-local dates.
- All times are stored in UTC (`ts_start` = the start of the hour). The calendar features use India time.

### Cleaning rules applied (following `docs/data-rules.md`)

Full counts: `reports/cleaning_counts.csv`; details: `reports/raw_data_inspection.md`.

| Rule | Rows |
|---|---|
| Three timestamp formats converted to UTC; weather is India time, converted to UTC | all |
| MW → kW (load) | 4,315 |
| °F → °C (weather) | 2,168 |
| Labelled °C but really °F (value above 50) → converted | 30 |
| Duplicates: keep the last row; earlier copies set aside | 546 load + 180 weather |
| Negative load → set aside | 90 |
| Load above the feeder's `rated_kw` → set aside | 92 + 90 = 182 |
| 1–2 hour gaps → interpolated, `is_estimated = True` | 2,110 load hours + 1,227 weather hours |
| Longer gaps → **left empty**, never zero | 121 load hours (longest: 120 h, F10, 10–14 Nov 2023) |

**Set-aside rows** go to `data/processed/forecast/quarantine.csv`, with `source_file`, `row_number`, `reason` and `raw_row`. Nothing is silently deleted.

### Outage handling

- 218 feeder-hours (0.1%) fall inside the 59 outages in `outage_events.csv`.
- They are **kept and flagged** with `is_outage`, and also `is_planned_outage` for planned ones.
- As **targets** they are **masked**: left out of the training loss and out of every score. During an outage the load is not demand (159 of them are exactly 0 kW).
- As **past input** they stay, together with the flag, so the model learns to ignore them.
- See `reports/outage_rule.md`.

## 4. Split and window design

**Time-based split** in whole Monday–Sunday weeks (India dates), never shuffled. See `reports/split_note.md`.

| Period | Dates | Used for |
|---|---|---|
| Look-back only | 1 Jan 2023 | history for the first windows |
| Train | 2 Jan 2023 – 31 Mar 2024 (65 weeks) | fitting |
| Validation | 1 Apr – 30 Jun 2024 (13 weeks) | choosing settings, early stopping |
| Test | 1 Jul – 29 Sep 2024 (13 weeks) | scored **once**, for the chosen model |

**One window** = one feeder × one forecast time: 168 past hours in, 24 target hours out.

**Number of windows**
- Midnight windows: 5,376 train, 1,092 validation, 1,092 test.
- For training only, extra windows start every 6 hours, giving 21,465 training windows for `lstm-v1`.

**Leak check:** `tests/test_no_leakage.py` proves that no input uses data from at or after the forecast time, apart from the known-future temperature and calendar.

## 5. Scaling

- **Load** ÷ the feeder's `rated_kw` (a fixed feeder property; nothing is fitted). This puts all feeders on a similar 0–1 scale.
- **Temperature** standardised with the mean and std **of the training period only** (26.52 °C, 4.23 °C).
- **Hour and weekday** are encoded as sine/cosine pairs; flags are 0/1.
- Humidity is left out; the EDA showed it adds nothing once temperature is known.
- **Both versions use the same scaler** (`scaler.json`, saved next to each model).

## 6. Model design

One model serves all 12 feeders (42,913 weights).

- **Feeder embedding:** each feeder ID becomes a learned vector of 8 numbers, so one model can learn each feeder's own level and habits.
- **Encoder:** an LSTM (64 units, 1 layer) reads the past week and summarises it.
- **Decoder:** an LSTM (64 units) steps through the 24 target hours. At each hour it gets:
  - the known-future features
  - the load at the same hour yesterday and last week
  - the feeder embedding
- **Direct output:** all 24 hours in one pass. Its own guesses are never fed back in, so errors do not snowball.
- **Loss:** mean absolute error on scaled load, **weighted by `rated_kw`** so it matches WAPE in kW, with **outage hours masked**.

## 7. Training settings

| Setting | Value |
|---|---|
| Optimiser | Adam, learning rate 0.003 |
| Batch | 64 |
| Gradient clipping | 1.0 |
| Dropout | 0.1 |
| Seed | 42 (one seed) |
| Hardware | CPU only, 4 threads (no GPU) |
| `lstm-v1` | trained on 2 Jan 2023 – 31 Mar 2024; early stopping on validation, best epoch **36** |
| `lstm-v1-full` | trained on 2 Jan 2023 – 29 Sep 2024 (30,201 windows, first target day 8 Jan 2023); a fixed **36 epochs**, the same rule as in the rolling-origin evaluation, because there is no later data to early-stop on |

**How the settings were chosen:** 7 experiments were scored on validation only (`reports/lstm_results.md`), and the one with the lowest validation WAPE was picked. Nothing was tuned for `lstm-v1-full`.

**Why the second model:** the trainers' hidden test period (Oct–Dec 2024) comes straight after our data, so the production model should have seen the most recent months, including the summer and monsoon of 2024.

## 8. Results

> **All accuracy below comes from `lstm-v1`** (or its rolling-origin retrains), scored on data it never saw. **`lstm-v1-full` cannot be scored**: it was trained on every day we have, so there is no unseen data left. We expect it to be at least as good, but that is an expectation, not a measurement.

**Metric:** WAPE = total absolute error ÷ total actual load, in kW. Outage hours are excluded and estimated hours are kept. MAE and RMSE are in kW.

### Single split (test period 1 Jul – 29 Sep 2024)

| Model | Validation WAPE | **Test WAPE** | Test MAE | Test RMSE |
|---|---|---|---|---|
| Same hour yesterday | 11.15% | 10.64% | 7.10 kW | 13.15 kW |
| Same hour last week | 7.57% | 6.54% | 4.36 kW | 9.17 kW |
| Ridge regression (alpha 30) | 4.73% | 4.56% | 3.05 kW | 4.58 kW |
| **LSTM (`lstm-v1`)** | **3.33%** | **3.39%** | **2.26 kW** | **3.46 kW** |

- **Every feeder:** the LSTM is better than Ridge on all 12 feeders and at every hour of the day.
- **F06** is 2.6%, against Ridge's 5.7%.
- **Holidays** are 3.2%, against Ridge's 16.0%, but this rests on 2 days (see section 10).

### Rolling-origin evaluation (`reports/rolling_origin.md`)

- **Setup:** 6 cut-offs (3 in validation, 3 in test). At each one the model is retrained on everything before the cut-off, with the same settings, and forecasts the next 4 weeks.

| Model | Mean WAPE | Min | Max | Std |
|---|---|---|---|---|
| Same hour last week | 7.25% | 4.78% | 12.90% | 3.06 |
| Ridge | 4.69% | 4.25% | 5.79% | 0.59 |
| **LSTM** | **3.38%** | **3.27%** | **3.48%** | **0.08** |

- **The LSTM beats Ridge at 6 of 6 cut-offs** and is very steady.
- **Caveat:** the 3 validation-period cut-offs are slightly optimistic, because the settings were tuned there.

### Skill scores (1 − LSTM MAE ÷ baseline MAE, mean of the 6 cut-offs)

| vs | Skill |
|---|---|
| Ridge | **0.27**: the LSTM removes about a quarter of Ridge's error |
| Same hour last week | **0.48**: about half the error |

## 9. Speed (this laptop, CPU)

| What | Time |
|---|---|
| One forecast, all 12 feeders × 24 h (model only) | 3.4 ms median |
| One forecast including reading the data table and building the inputs | 0.7 s |
| Full retrain, `lstm-v1`-sized data (21k–29k windows) | 12–20 min |
| Full retrain, `lstm-v1-full` (all data, 30,201 windows) | **18.7 min** |
| Ridge retrain | ≤ 10 s |

## 10. Weather: training vs real use

- **Training and testing** used the **actual measured temperature** for the 24 target hours.
- **In real use** the temperature for tomorrow is a **weather forecast**, which has errors.
- **Sensitivity test** (`reports/error_analysis.md`): random errors were added to the target-hour temperature.

| Temperature error | LSTM test WAPE | Ridge test WAPE |
|---|---|---|
| none | 3.39% | 4.56% |
| ±1 °C | 3.46–3.48% | 4.59% |
| ±2 °C | 3.65–3.71% | 4.68% |

- **Expect about 3.5–3.7% in real use**, not 3.4%.
- The LSTM leans on temperature more than Ridge does, so it loses more, but it stays ahead even with a poor weather forecast.

## 11. Known failure modes and limits

**Failure modes** (`reports/error_analysis.md`)

1. **Whole-day level misses.** The main failure. When a feeder's whole day is 10–15% above or below the same day last week, with no temperature reason, the shape is right but the level is off, by up to 14.5% WAPE (F02, 18 Jul 2024). 7 of the 10 worst days were over-forecasts: the model is slow to believe sudden drops.
2. **Volatile feeders.** F02 (4.6%) and F04 (4.3%) are the hardest. F02's daily energy changes the most from week to week.
3. **Night hours** (00–06 India time) have the highest percentage error (3.6–3.8%), but a small error in kW.
4. **Days around holidays.** There is no "day before or after a holiday" feature. The day before Independence Day was the second-worst day.

**Limits of the evidence**

- **Holidays rest on only 2 days** each in validation (Ugadi, Eid) and test (Independence Day, Ganesh Chaturthi). That is too few to claim good holiday performance. Diwali and Holi are in training only.
- **F10 has no Diwali in training.** Its 120-hour data gap (10–14 Nov 2023) covers Diwali (12 Nov). Treat its first Diwali forecast with caution. Diwali 2024 (around 1 Nov) falls inside the trainers' hidden test period.
- **Actual weather in testing**, not forecasts (section 10).
- **One random seed (42).** The rolling-origin spread (std 0.08 points) suggests seed effects are small, but they were not measured directly.
- **Synthetic data.** Real feeders have effects this data lacks: new connections, faults, tariff changes, meter problems.
- **Empty hours:** a forecast needs a complete past week of load. Longer gaps block forecasts for that feeder until a full week is available again.
- **Outages** are not forecast. If one happens, the actual load drops and the forecast does not.

## 12. Suggested retraining rule

**Monitoring:** every day, compare yesterday's forecasts with actuals (outage hours excluded) and keep a **rolling 14-day WAPE**, overall and per feeder.

**Retrain when any of these happens:**
- **Accuracy drops:** the 14-day WAPE stays above **4.5%** overall, or above **7%** for one feeder, for 3 days in a row. (In testing, 4-week WAPE never went above 3.5%; 4.5% is about Ridge's level.)
- **New data arrives:** at least once a month, on all data up to yesterday, so recent months are always included.
- **Something changes upstream:** the cleaning rules or data contracts change, or a feeder is added or re-rated.

**How a retrain is done:**
1. Same settings, a fixed 36 epochs, the same leak test.
2. Label the new model clearly, for example `lstm-v1-full-2024-11-01`.
3. A **new `v2`** label is only for changed settings or features, and those must be evaluated again like `lstm-v1`.

**Before promoting a new model**, it must pass **the platform's quality gate**:
- tests pass (`tests/test_no_leakage.py`, `tests/test_predict.py`)
- a hold-back check: retrain without the last 4 weeks and score them; it must be better than the current model by at least delta (WAPE_new <= (1 - delta) × WAPE_champion, brief section 8.1) and also beat Ridge
- logged in MLflow

**Keep the previous version** so it can be rolled back. A WAPE threshold alone must never replace a new model without the gate.

### How this is done now (MLflow registry)

- **Registry:** both versions are registered in MLflow as `gridsense-forecast`: version 1 = `lstm-v1`, version 2 = `lstm-v1-full`. Each records its training run, git commit and data version.
- **Aliases:** `champion` (in use) and `challenger` (being checked); MLflow's old stages are not used.
- **First champion: `lstm-v1-full` (version 2), set by a one-time setup step, not by the gate.** It cannot be scored, because it was trained on all data. Its reference WAPE on the holdout is `lstm-v1`'s: **3.37%**.
- **The gate** follows the brief (section 8.1). It is a tested function (`app/registry/gate.py`), and its numbers are in `gate.toml`. A challenger is promoted only if **all** of these hold:

| Check | Rule | Why this number |
|---|---|---|
| Fixed, versioned holdout | the last 4 full weeks, 2–29 Sep 2024 (India dates); every result records the dates, the label and a holdout id (a hash of the dates and of `forecast_table.csv.gz`) | the newest data; a decision can be replayed, and a data change is caught |
| Better than the champion | `WAPE_new <= (1 - delta) × WAPE_champion`, **delta = 0.02**: today at most 3.304% against 3.372%; an equal score fails | 2% of 3.37% is about 0.07 points, about my tuning noise of 0.08, so the improvement has to be real |
| Beats Ridge (extra rule) | hold-back WAPE lower than Ridge trained on the same data | Ridge is the best baseline (4.67% on this holdout) |
| Sanity | 24 values per forecast, none missing, none negative, on the holdout | the output contract |
| Edge cases | the same, on real days where forecasts are most likely to break: F10 on 22 Nov 2023 (first window after its 120-hour gap), Diwali 12 Nov 2023, the hottest day 20 May 2024 (39.5 °C) | "stable on edge cases" |
| Speed | at most **50 ms** for 12 feeders × 24 h (model only) | measured 3.4 ms median; leaves room for slower machines |
| Size | `model.pt` at most **5 MB** | each current version is about 0.18 MB |
| Recorded | training run, data version and code commit in MLflow | every model must be traceable |

delta, the speed budget, the size budget and the holdout dates are still **to be agreed with the team** (marked `TEAM` in `gate.toml`). 3% (about 0.10 points, clearly above the noise) is the stricter option.

**Release path:**
1. register
2. gate
3. move the `champion` alias (`promote`)
4. restart or reload the service
5. verify health: `/ready` and `/model-info` show the new version

**Rollback is one step:** move the `champion` alias back (`rollback`), then restart and verify health. Nothing is retrained or deleted.

**Commands** (from `services/forecast`): `python -m app.registry status | setup | register | train-holdback | gate | promote | rollback`. See `README.md`, "Model registry".

The service loads the champion only when `FORECAST_MODEL_SOURCE=registry`. The default, `folder`, keeps working without an MLflow server.

## 13. Ideas for improvement

- **Day-before and day-after holiday features**, plus a "festival week" flag. Cheap to add, and they target a known failure.
- **Train with noisy temperature** (or with archived weather forecasts), so the model is used to imperfect weather.
- **Recent-level input:** for example the last 24 hours' average against the same day last week, to catch level shifts faster.
- **Several seeds averaged** (an ensemble): steadier forecasts, and a way to measure the seed effect.
- **Prediction intervals** (quantile loss), so operators see a range, not only a single number.
- **More holiday data**, or a holiday "type" (national, regional, festival) to share learning across holidays.
- **Feeder-specific checks** for F02 and F04, the most volatile feeders.
