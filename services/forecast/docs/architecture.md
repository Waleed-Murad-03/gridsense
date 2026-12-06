# Forecast service: how the data flows

What exists today, from the raw files to the screen. Paths are from the repository root. The reasons behind each choice are in [decisions/](decisions/README.md).

```
data/raw/  (5 files, only read, never changed)
  feeder_load_raw.csv.gz, weather_raw.csv.gz, holidays.csv, outage_events.csv, feeders.csv
    │
    │  src/run_cleaning.py   UTC times, kW and °C, duplicates and bad rows set aside,
    │                        1–2 h gaps interpolated, longer gaps left empty, outages flagged
    ▼
data/processed/forecast/clean_load.csv, clean_weather.csv, quarantine.csv
    │
    │  src/build_dataset.py  join load + weather (by zone) + holidays, calendar in India time
    ▼
data/processed/forecast/forecast_table.csv.gz   (one row per feeder per hour)
    │
    │  src/prepare_windows.py   168 h look-back → 24 h targets, outage targets masked,
    │                           scaler fitted on the training period only
    ▼
data/processed/forecast/windows/{train,validation,test}.npz + scaler.json
    │
    │  src/train.py, src/evaluate_model.py, src/rolling_origin.py   (runs logged in MLflow)
    │  src/package_models.py
    ▼
services/forecast/models/lstm-v1/, models/lstm-v1-full/   (model.pt, config.json, scaler.json; not in git)
    │
    ├──────────────────────────────────────────┐
    ▼                                          ▼
FastAPI service  (app/main.py)             Batch job  (python -m app.jobs.run_forecast)
  ForecastService loads lstm-v1-full         same model, data access and forecast code
  ProcessedFileRepository reads              12 feeders × 24 hours, upsert keyed on
    forecast_table.csv.gz                      feeder + hour + model version
  /api/v1/forecast/summary                     │
  /api/v1/forecast/{feeder_id}                 ▼
  /api/v1/forecast/{feeder_id}/actuals     Forecast store  (FileForecastStore)
  /api/v1/forecast/{feeder_id}/accuracy      data/processed/forecast/forecasts/forecasts.csv
  /health, /ready, /model-info               (the `forecasts` table of contracts/tables.sql; not in git)
  JWT token check (role), errors with request ID
    │
    │  HTTP, through the Vite proxy in development
    ▼
React screen  (frontend/src/features/forecast/)
  feeder picker, 24-hour chart: forecast (dashed) vs actual (solid), outage bands,
  forecast peak, day error card, table
```

## In short
1. **Clean:** raw files become clean hourly load and weather in UTC; bad rows go to `quarantine.csv`, nothing is deleted silently or filled with zero.
2. **Table and windows:** one row per feeder per hour, then 168-hour look-back windows with 24-hour targets for training.
3. **Model:** one LSTM for all 12 feeders; `lstm-v1` is the scored version, `lstm-v1-full` (trained on all data) is used in production.
4. **Serve:** the API forecasts on request; the batch job writes the same forecasts to the store. Both use the same code, so their numbers match.
5. **Show:** the React screen calls the API and draws forecast against actual.

The API contract is `contracts/api/forecast.yaml`; the table shape is `contracts/tables.sql`.

## Not built yet
- **Scheduler:** nothing runs the batch job automatically yet (Platform would run it daily at 00:00 India time; see `README.md`).
- **PostgreSQL:** forecasts go to a CSV file behind the `ForecastStore` interface; a PostgreSQL store is not written yet.
- **Quality-gate automation:** the retraining rule and quality gate ([0007](decisions/0007-retraining-rule.md)) are written down but not automated.
- **Real forecast weather:** the service reads measured temperature for the target hours, not a weather forecast ([0005](decisions/0005-weather-actual-vs-forecast.md)).
