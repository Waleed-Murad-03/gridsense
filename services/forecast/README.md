# Forecast service: day-ahead feeder load (LSTM)

**Owner:** Diya (Load forecasting, deep learning)

This service forecasts the next 24 hours of load (kW) for feeders F01–F12.

**Where to start**
- [`MODEL_CARD.md`](MODEL_CARD.md): what the model is, how good it is and its limits.
- `reports/`: the detailed write-ups and charts.

## Folder layout

| Path | What |
|---|---|
| `src/` | Data, training and evaluation code (the order to run it is below) |
| `app/` | The FastAPI forecast service (see "Run the forecast API" below) |
| `tests/` | `test_no_leakage.py` (leak check), `test_predict.py` (predict function), `test_api.py` (API) |
| `reports/` | Write-ups (`*.md`), `figures/` (charts), `results/` (score tables) |
| `models/` | Saved models. **Not in git** (created by training) |
| `mlflow.db`, `mlruns/` | Local MLflow tracking. **Not in git** |
| `../../data/processed/forecast/` | Cleaned data, forecast table, scaler and windows (in git, small) |

**Rules this folder follows**
- `data/raw` is only read, never changed.
- Model files, MLflow files and secrets are never committed (see `.gitignore`).

## Reproduce everything from a fresh clone

Everything runs on a CPU (no GPU needed). All commands are for **PowerShell, run from `services/forecast`**. For Git Bash, use `.venv/Scripts/python.exe` instead of `python`.

### 0. Get the code and set up the environment (Python 3.14)

```powershell
git clone https://github.com/Waleed-Murad-03/gridsense.git
cd gridsense
git checkout main
cd services/forecast
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt         # exact versions; full pinned list in requirements-lock.txt
```

### 1. Data (about 2 minutes in total)

| # | Command | What it does | Writes |
|---|---|---|---|
| 1 | `python src/run_cleaning.py` | Cleans load and weather following `docs/data-rules.md`. Bad rows go to quarantine, short gaps are interpolated, outages are flagged | `data/processed/forecast/clean_load.csv`, `clean_weather.csv`, `quarantine.csv`, `reports/cleaning_counts.csv` |
| 2 | `python src/build_dataset.py` | Joins load + weather (through the feeder's zone) + holidays (India dates), and adds the calendar | `data/processed/forecast/forecast_table.csv.gz` |
| 3 | `python src/eda.py` | Charts and numbers from the **training period only** | `reports/figures/01–06_*.png`, `reports/figures/eda_numbers.txt` |
| 4 | `python src/prepare_windows.py` | Fits the scaler on train, then builds the train, validation and test windows | `data/processed/forecast/scaler.json`, `windows/*.npz` |
| 5 | `python tests/test_no_leakage.py` | Proves no input comes from after the forecast time | prints `4/4 leak checks passed` |

### 2. Baselines (about 1 minute)

```powershell
python src/baselines.py all         # same hour yesterday, same hour last week, Ridge (alpha chosen on validation)
```

This writes the scores to `reports/results/overall.csv`, `by_feeder.csv`, `by_hour.csv`, `by_holiday.csv` and `ridge_alpha_search.csv`, and logs them in MLflow.

### 3. Train the chosen LSTM and score it once on test (about 20 min)

```powershell
python src/train.py --name lstm_h64_l1_stride6 --lr 0.003 --stride 6 --epochs 200 --patience 10
python src/evaluate_model.py --name lstm_h64_l1_stride6
```

**Other settings:** hidden 64, 1 layer, dropout 0.1, batch 64, seed 42 are the defaults. The other 6 experiments (`reports/lstm_results.md`) only change `--cell`, `--hidden`, `--layers`, `--dropout`, `--lr` or `--stride`.

**Output:** the model is saved to `models/lstm_h64_l1_stride6/`.

### 4. Evaluation depth (about 1 h 40 min)

```powershell
foreach ($c in "2024-04-01","2024-04-29","2024-05-27","2024-07-01","2024-07-29","2024-08-26") {
    python src/rolling_origin.py --cutoff $c        # 12-20 min each; saves each cut-off at once
}
python src/rolling_origin.py --summary --speed --chart
python src/error_analysis.py                         # about 2 min; needs step 3
```

**Output:** `reports/results/rolling_origin*.csv`, `speed.csv` and `error_*.csv`, plus `reports/figures/08–11_*.png`.

### 5. Package the two model versions (about 20 min)

```powershell
python src/package_models.py --v1       # seconds: labels the scored model as lstm-v1
python src/package_models.py --full     # about 19 min: lstm-v1-full, trained on all data
python tests/test_predict.py            # prints 5/5 predict checks passed
```

### 6. Make a forecast

```powershell
python src/predict.py --feeder F06 --time 2024-09-29T00:00+05:30                    # production model
python src/predict.py --feeder F06 --time 2024-09-29T00:00+05:30 --model lstm-v1    # scored model
```

From Python (this is what the FastAPI service will call):

```python
import sys; sys.path.insert(0, "src")
from predict import predict_next_24h
df = predict_next_24h("F06", "2024-09-29T00:00+05:30")
# columns: feeder_id, target_ts (UTC), predicted_kw, model_version   (24 rows)
```

**Forecast time rule:** it must have a time zone and be 00:00, 06:00, 12:00 or 18:00 India time.

**Required input:** the input table must contain the past week of load and the next 24 hours of temperature and calendar.

### See the experiments in MLflow

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db    # then open http://127.0.0.1:5000, experiment "gridsense-forecast"
```

## Run the forecast API locally

The service in `app/` serves the contract in `contracts/api/forecast.yaml`.

**What it needs:**
- the saved models from step 5 (`lstm-v1-full` and `lstm-v1`)
- the rolling-origin predictions from step 4 (`models/rolling/`)
- the processed data

### Settings (environment variables)

| Variable | Meaning | Default (local use only) |
|---|---|---|
| `FORECAST_ENV` | `local`, or anything else for a real deployment | `local` |
| `FORECAST_JWT_SECRET` | The secret used to check tokens; it must match what the Platform login signs with | A development secret; **refused unless `FORECAST_ENV=local`** |
| `FORECAST_MODEL_DIR` | The folder with `lstm-v1-full/`, `lstm-v1/` and `rolling/` | `services/forecast/models` |
| `FORECAST_MODEL_VERSION` | The model that makes the forecasts | `lstm-v1-full` |
| `FORECAST_SCORED_MODEL_VERSION` | The model whose test scores the accuracy route shows | `lstm-v1` |
| `FORECAST_DATA_DIR` | The processed data | `data/processed/forecast` |
| `FORECAST_AS_OF` | The service's "now": the forecast time, with a time zone, at 00:00, 06:00, 12:00 or 18:00 India time, e.g. `2024-09-29T00:00+05:30` | Empty = **the last midnight in the data with 24 h of weather**: 30 Sep 2024 00:00 India time |

**Why `FORECAST_AS_OF`:**
- The data ends on 30 Sep 2024, so using the real clock would mean forecasting days that have no data.
- The default picks the newest forecast the data allows. 30 Sep is also a day `lstm-v1-full` never trained on.
- Set it to any earlier allowed time to replay a past day.

**Set the variables:** copy `.env.example` to `.env`, which git ignores, and fill it in. For example:

```powershell
Copy-Item .env.example .env
python -c "import secrets; print('FORECAST_JWT_SECRET=' + secrets.token_urlsafe(32))"   # paste into .env
```

### Start the service

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8001 --env-file .env
```

**At startup** it loads the model, the data and the accuracy tables once, which takes about 12 seconds. The log shows the forecast time it uses.

**Interactive docs:** http://127.0.0.1:8001/docs. Click **Authorize** and paste a token.

### Get a test token

The Platform login (`POST /api/v1/auth/login`) is not built yet, so make a local token signed with the same secret (it reads `.env` like uvicorn does):

```powershell
$op = python -m app.core.auth --role operator      # roles: operator, engineer, planner, admin
$pl = python -m app.core.auth --role planner --minutes 120
```

**Token format:**
- a JWT signed with HS256 using `FORECAST_JWT_SECRET`
- claims `sub` (the user), `role` and `exp` (the expiry time)
- sent as `Authorization: Bearer <token>`

**Where the checking code is:** only in `app/core/auth.py`. When the Platform squad's tokens are ready, only that file changes.

### Routes and example requests

| Route | Token role | Example |
|---|---|---|
| `GET /health` | none | `curl.exe http://127.0.0.1:8001/health` |
| `GET /ready` | any | `curl.exe -H "Authorization: Bearer $op" http://127.0.0.1:8001/ready` |
| `GET /model-info` | any | `curl.exe -H "Authorization: Bearer $op" http://127.0.0.1:8001/model-info` |
| `GET /api/v1/forecast/{feeder_id}?horizon=1..24` | operator | `curl.exe -H "Authorization: Bearer $op" "http://127.0.0.1:8001/api/v1/forecast/F06?horizon=24"` |
| `GET /api/v1/forecast/summary` | operator | `curl.exe -H "Authorization: Bearer $op" http://127.0.0.1:8001/api/v1/forecast/summary` |
| `GET /api/v1/forecast/{feeder_id}/accuracy?window=test\|rolling` | operator, planner | `curl.exe -H "Authorization: Bearer $pl" "http://127.0.0.1:8001/api/v1/forecast/F06/accuracy?window=test"` |
| `GET /api/v1/forecast/{feeder_id}/actuals?horizon=1..24` | operator | `curl.exe -H "Authorization: Bearer $op" "http://127.0.0.1:8001/api/v1/forecast/F06/actuals?horizon=24"` |

In PowerShell, use `curl.exe`, not `curl`, which is an alias for a different command.

**Forecasts**
- Forecasts come from `lstm-v1-full` and always include `model_version`.
- `points` are hourly, `target_ts` is in UTC and `predicted_kw` is in kW.
- The summary is for the India-time day starting at the forecast time: each feeder's peak kW, the time of the peak, and its energy in kWh.

**Accuracy** comes from `lstm-v1`, the scored model, on days it never saw. It is computed at startup from the saved models and processed data, using the same scoring as the reports:
- `window=test` covers 1 Jul – 29 Sep 2024.
- `window=rolling` covers the 6 rolling-origin cut-offs pooled.
- WAPE is in %, RMSE in kW, and the baselines are same hour yesterday, same hour last week and Ridge.

**Actuals** (added route, documented in `contracts/api/forecast.yaml`) are the measured load for the same hours as the forecast, starting at the forecast time, so the two lines line up:
- Each point has `target_ts` (UTC), `actual_kw` (kW), `is_outage` and `is_estimated`.
- A missing hour has `actual_kw: null`; it is never filled with zero. Example: F02 at 23:00 IST on 30 Sep 2024.
- Outage hours have `is_outage: true`; their low or zero load is real.
- If an hour has no row yet (it hasn't happened), all three fields are null.
- `lstm-v1-full` never trained on 30 Sep 2024, so comparing it with these actuals is fair.

Example answer (shortened):

```json
{"feeder_id": "F02", "as_of": "2024-09-29T18:30:00Z",
 "points": [{"target_ts": "2024-09-29T18:30:00Z", "actual_kw": 58.07, "is_outage": false, "is_estimated": false},
            "...",
            {"target_ts": "2024-09-30T17:30:00Z", "actual_kw": null, "is_outage": false, "is_estimated": false}],
 "note": "Measured load from cleaned meter data (data/processed/forecast/forecast_table.csv.gz). ..."}
```

**Errors** always look like `{"code", "message", "request_id"}`:

| Status | When |
|---|---|
| 401 | No token, a bad token or an expired token |
| 403 | Your role isn't allowed on this route |
| 404 | Unknown feeder |
| 422 | Bad `horizon` or `window` |
| 503 | Not ready, not enough data, or measured load can't be read: a forecast is never guessed or filled with zero |

**Request IDs:** send `X-Request-ID` to trace a request; the service returns one either way and logs it.

### Test the service

```powershell
pytest                    # all tests: leak check, predict function and API (about 25 s)
pytest tests/test_api.py  # only the API tests
```

## Model versions

| Version | Trained on | Scored? | Use |
|---|---|---|---|
| `lstm-v1` | 2 Jan 2023 – 31 Mar 2024 | Yes: test WAPE 3.39%; rolling-origin mean 3.38% | The source of **all reported accuracy** |
| `lstm-v1-full` | 2 Jan 2023 – 29 Sep 2024 | **No**: no unseen data is left | Production (the trainers' Oct–Dec 2024 test) |

## Reproduction check (6 Dec 2026)

The commands above were tested in order in a fresh clone of this branch, with no `models/` and no MLflow files.

**Run in full, all passed:**
- **Setup:** `pip install --dry-run` reported nothing to install, so `requirements.txt` matches the venv used.
- **Steps 1 and 2** (about 1.5 min).
- **Result:** the cleaned data, quarantine file, scaler, windows and charts came out **byte-for-byte identical** to the committed ones. The forecast table and the baseline scores have identical contents; only the gzip header, row order and line endings differ.

**Run as a short smoke test only:**
- **Step 3:** `train.py` with `--epochs 1` instead of the full run, then `evaluate_model.py`.
- **Step 5:** `package_models.py --v1` and `tests/test_predict.py` (5/5 passed).
- **Step 6:** `predict.py`.

**Not re-run in the clone (too long):**
- the full 20-minute training (step 3)
- the rolling-origin evaluation and error analysis (step 4)
- `package_models.py --full` (step 5)

These were run in the original working copy: their outputs are the committed reports, and the timings are in `MODEL_CARD.md`.
