# Forecast service: day-ahead feeder load (LSTM)

**Owner:** Diya (Load forecasting, deep learning)

This service forecasts the next 24 hours of load (kW) for feeders F01–F12.

**Where to start**
- [`MODEL_CARD.md`](MODEL_CARD.md): what the model is, how good it is and its limits.
- `reports/`: the detailed write-ups and charts.
- [`docs/`](docs/): why each choice was made ([decision records](docs/decisions/README.md)) and how the data flows ([architecture](docs/architecture.md)).

## Folder layout

| Path | What |
|---|---|
| `src/` | Data, training and evaluation code (the order to run it is below) |
| `app/` | The FastAPI forecast service (see "Run the forecast API" below) and the batch job `app/jobs/run_forecast.py` |
| `tests/` | `test_no_leakage.py` (leak check), `test_predict.py` (predict function), `test_api.py` (API), `test_batch.py` (batch job) |
| `reports/` | Write-ups (`*.md`), `figures/` (charts), `results/` (score tables) |
| `models/` | Saved models. **Not in git** (created by training) |
| `mlflow.db`, `mlruns/` | Local MLflow tracking. **Not in git** |
| `../../data/processed/forecast/` | Cleaned data, forecast table, scaler and windows (in git, small) |
| `../../data/processed/forecast/forecasts/` | Output of the batch job. **Not in git** (generated) |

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
| `JWT_SECRET` | The secret used to check tokens; the same name the whole team uses (root `.env.example`), and it must match what the Platform login signs with | A development secret; **refused unless `FORECAST_ENV=local`** |
| `FORECAST_MODEL_DIR` | The folder with `lstm-v1-full/`, `lstm-v1/` and `rolling/` | `services/forecast/models` |
| `FORECAST_MODEL_VERSION` | The model that makes the forecasts | `lstm-v1-full` |
| `FORECAST_SCORED_MODEL_VERSION` | The model whose test scores the accuracy route shows | `lstm-v1` |
| `FORECAST_DATA_DIR` | The processed data | `data/processed/forecast` |
| `FORECAST_MODEL_SOURCE` | `folder`: load `FORECAST_MODEL_VERSION` from `FORECAST_MODEL_DIR`. `registry`: load the **champion** of `gridsense-forecast` from MLflow (see "Model registry") | `folder` |
| `MLFLOW_TRACKING_URI` | The MLflow store with the registry | `sqlite:///services/forecast/mlflow.db` (local, not in git) |
| `DATABASE_URL` | The team database (shared name). Needed only for `FORECAST_STORE=postgres` | empty |
| `FORECAST_STORE` | Where the batch job writes: `file` (CSV) or `postgres` (the shared `forecasts` table) | `file` |
| `FORECAST_AS_OF` | The service's "now": the forecast time, with a time zone, at 00:00, 06:00, 12:00 or 18:00 India time, e.g. `2024-09-29T00:00+05:30` | Empty = **the last midnight in the data with 24 h of weather**: 30 Sep 2024 00:00 India time |

**Why `FORECAST_AS_OF`:**
- The data ends on 30 Sep 2024, so using the real clock would mean forecasting days that have no data.
- The default picks the newest forecast the data allows. 30 Sep is also a day `lstm-v1-full` never trained on.
- Set it to any earlier allowed time to replay a past day.

**Set the variables:** copy `.env.example` to `.env`, which git ignores, and fill it in. For example:

```powershell
Copy-Item .env.example .env
python -c "import secrets; print('JWT_SECRET=' + secrets.token_urlsafe(32))"   # paste into .env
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
- a JWT signed with HS256 using `JWT_SECRET`
- claims `sub` (the user), `role` and `exp` (the expiry time)
- sent as `Authorization: Bearer <token>`

**Where the checking code is:** only in `app/core/auth.py`. When the Platform squad's tokens are ready, only that file changes.

### Routes and example requests

| Route | Token role | Example |
|---|---|---|
| `GET /health` | none | `curl.exe http://127.0.0.1:8001/health` |
| `GET /metrics` | none | `curl.exe http://127.0.0.1:8001/metrics`: request counts per route and status, request and forecast times, model version (Prometheus text format; no tokens or feeder data) |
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
pytest                      # all tests: leak check, predict function, API and batch job (about 2 min)
pytest tests/test_api.py    # only the API tests
pytest tests/test_batch.py  # only the batch job tests
```

## Running in Docker

The image works on a **fresh clone with no mounts**: `docker compose up` needs nothing that is not in git.

**What is in git and in the image (about 8 MB):**

| File (paths from the repo root) | Size | Used by |
|---|---|---|
| `services/forecast/models/lstm-v1-full/` `model.pt`, `config.json`, `scaler.json` | 0.18 MB | the production model = the MLflow **champion** (same files, checked by hash): forecasts, summary, `/model-info` |
| `services/forecast/models/lstm-v1/` `model.pt`, `config.json`, `scaler.json` | 0.18 MB | the scored model: `/model-info`, `/accuracy?window=test` |
| `services/forecast/models/rolling/<6 cut-offs>/predictions.npz` | 0.87 MB | `/accuracy?window=rolling` |
| `data/processed/forecast/forecast_table.csv.gz` | 3.26 MB | forecasts, summary, actuals, `/ready`, rolling accuracy |
| `data/processed/forecast/scaler.json` | 1 KB | rolling accuracy |
| `data/processed/forecast/windows/test.npz`, `train.npz` | 0.61 + 2.89 MB | `/accuracy?window=test` (lstm-v1 on the test windows; Ridge is refitted on the train windows) |

- Only these model files are allowed in git: see `services/forecast/models/.gitignore`. Other experiments, rolling `model.pt` files and training history stay local.
- **Not in the image:** `.env`, secrets, `mlflow.db`, `mlruns/`, raw data, tests, notebooks, other models. The ignore list `services/forecast/Dockerfile.dockerignore` lets in only the files above, the code (`app/`, `src/`, `gate.toml`) and the requirements.
- **Build from the repo root** (the image holds the processed data, which lives outside `services/forecast`): `docker build -f services/forecast/Dockerfile -t gridsense-forecast .`

**Image details:**
- Base: `python:3.14-slim`; the same Python as the local environment.
- `torch` is the CPU build, so no GPU libraries are installed.
- It runs as the non-root user `forecast`, on port **8001**.

**If the model or data are missing** (for example an empty folder mounted over them), the service still starts: `/health` returns 200 and `/ready` returns 503 with `"model not loaded; ..."` and the reason per check.

### Optional mounts: a different or newer model

A read-only mount on either path replaces what is in the image:

| On the host | In the container | Use it for |
|---|---|---|
| a folder with `<version>/model.pt, config.json, scaler.json` | `/opt/gridsense/services/forecast/models` | a newer or retrained model; set `FORECAST_MODEL_VERSION=<version>` if it is not `lstm-v1-full` |
| a processed data folder | `/opt/gridsense/data/processed/forecast` | newer processed data (same file names) |

- A mounted models folder replaces the whole folder, so it must also hold `lstm-v1/` and `rolling/` (or `/ready` reports the accuracy windows as failed).
- **To get a different model:** train and package it (steps 3–5 above; `python src/package_models.py --full` writes `models/lstm-v1-full/`), or load the champion from MLflow (below). A model only becomes champion through the gate (see "Model registry").

### Settings

| Variable | In the container |
|---|---|
| `JWT_SECRET` | **Required.** The team's shared secret, at least 16 characters. The image sets `FORECAST_ENV=production`, so the development secret is refused. |
| `DATABASE_URL` | Only for `FORECAST_STORE=postgres`. Inside Docker the database host is **`db`**, not `localhost` (see below). |
| `FORECAST_STORE` | `file` (default) or `postgres`, for the batch job. In Docker use `postgres`: the image's data folder is not writable by the service user. |
| `MLFLOW_TRACKING_URI` | Only for `FORECAST_MODEL_SOURCE=registry` (see below). |
| `FORECAST_MODEL_SOURCE` | `folder` (default) or `registry`. |
| `FORECAST_MODEL_VERSION`, `FORECAST_AS_OF` and the other `FORECAST_*` settings | Optional; the same as running it locally. |

### Health check

- `/health` is open.
- `/ready` needs a token.
- So the image's `HEALTHCHECK` makes a 1-minute `engineer` token from `JWT_SECRET` inside the container and calls `/ready`.
- The token is never printed or logged.
- Loading the model and the data takes a little while, so the check waits 60 s before the first try (`start-period`).

### Build and run it yourself

Run these from the repo root (no mounts needed):

```powershell
docker build -f services/forecast/Dockerfile -t gridsense-forecast .
$secret = python -c "import secrets; print(secrets.token_urlsafe(32))"   # a throwaway secret
docker run -d --name forecast -p 8001:8001 -e JWT_SECRET=$secret gridsense-forecast
```

Then check it:

```powershell
curl.exe http://127.0.0.1:8001/health
$op = docker exec forecast python -m app.core.auth --role operator     # a token, made inside the container
curl.exe -H "Authorization: Bearer $op" http://127.0.0.1:8001/ready
curl.exe -H "Authorization: Bearer $op" "http://127.0.0.1:8001/api/v1/forecast/F06?horizon=24"
docker ps --filter name=forecast            # STATUS shows "(healthy)" after the first checks
docker rm -f forecast                       # stop and remove it
```

To use your own model folder instead, add `-v "${PWD}/services/forecast/models:/opt/gridsense/services/forecast/models:ro"` to `docker run`.

### For Platform: the docker-compose service

Add this under `services:` in the root `docker-compose.yml`:

```yaml
  # Forecast service (Diya). Model and data are in the image; the mounts below are optional.
  forecast:
    build:
      context: .
      dockerfile: services/forecast/Dockerfile
    ports:
      - "8001:8001"
    environment:
      JWT_SECRET: ${JWT_SECRET:?Set JWT_SECRET in .env}
      DATABASE_URL: postgresql://gridsense:${DB_PASSWORD}@db:5432/gridsense
      FORECAST_STORE: postgres
      MLFLOW_TRACKING_URI: ${MLFLOW_TRACKING_URI:-}
      FORECAST_MODEL_SOURCE: ${FORECAST_MODEL_SOURCE:-folder}
    depends_on:
      db: { condition: service_healthy }
    # Optional: only to serve a different model or newer data than the ones in git.
    # volumes:
    #   - ./services/forecast/models:/opt/gridsense/services/forecast/models:ro
    #   - ./data/processed/forecast:/opt/gridsense/data/processed/forecast:ro
    healthcheck:
      test: ["CMD", "python", "-c", "import os; from urllib.request import Request, urlopen; from app.core.auth import create_token; t = create_token('healthcheck', 'engineer', os.environ['JWT_SECRET'], 1); urlopen(Request('http://localhost:8001/ready', headers={'Authorization': 'Bearer ' + t}), timeout=2).close()"]
      interval: 15s
      timeout: 3s
      start_period: 60s
      retries: 5
```

- **`build.context` is the repo root** (`.`), not `./services/forecast`: the image copies `data/processed/forecast` too.
- The `healthcheck` block repeats the image's own check, so it can be left out.
- **No mounts are needed on a fresh clone.** The commented `volumes` are only for overriding the model or data.
- **How the container gets `DATABASE_URL`:** compose builds it from `DB_PASSWORD` in the root `.env`, with the host `db` (the database's service name). The root `.env`'s own `DATABASE_URL` says `localhost`, which only works from your computer, so it is not passed in as it is.
- **Run the batch job in the container:** `docker compose exec forecast python -m app.jobs.run_forecast` (or `docker compose run --rm forecast python -m app.jobs.run_forecast`). It writes 288 rows to the `forecasts` table and prints the same summary line.

### Loading the champion from the MLflow registry in a container

The default (`folder`) needs no MLflow. Registry mode needs three things:

1. **An image with MLflow in it.** Build it with:
   `docker build -f services/forecast/Dockerfile --build-arg WITH_REGISTRY=true -t gridsense-forecast .`
   This adds `requirements-registry.txt` (`mlflow==3.18.0`), which makes the image bigger.
2. **A shared MLflow server.** Set:
   - `FORECAST_MODEL_SOURCE=registry`
   - `MLFLOW_TRACKING_URI=http://mlflow:5000` (or wherever the team's MLflow server runs)

   At startup, the service then downloads the version that has the `champion` alias and shows it in `/model-info`.
3. **Not the local `mlflow.db`.** It stores the model files as Windows paths on this laptop (`mlruns/`), which a Linux container cannot open.
   - The champion has to be registered on the shared server first: run `python -m app.registry setup` with `MLFLOW_TRACKING_URI` pointing at that server.
   - Until then, use `folder` mode. It serves the same `lstm-v1-full`.

## Batch forecast job

The job does what the brief's flow A, step 4 asks: it reads recent history and writes **24 hourly forecasts per feeder, with the model version**, into the `forecasts` table (`contracts/tables.sql`). `FORECAST_STORE` picks where: `file` (the default, a CSV file) or `postgres` (the shared PostgreSQL table).

### What it writes

One row per feeder and forecast hour: `feeder_id`, `target_ts` (start of the hour, UTC), `predicted_kw` (kW), `model_version`, `created_at` (UTC).
- 12 feeders × 24 hours = **288 rows per run**.
- The key is **feeder + target hour + model version**, the table's primary key.
- **Running twice is safe.** An existing row with the same value is left alone, including its `created_at`. If the value changed, the row is replaced. Rows are never duplicated.
- **Model versions sit side by side.** A different model version for the same hour gets its own rows.
- **Missing data:** a feeder with missing data is skipped and reported, never guessed or filled with zero. The other feeders are still written.

It uses the same model, data access and forecast code as the API, so the stored values equal what the API and `predict_next_24h` return.

### Run it

From `services/forecast`, with the venv active:

```powershell
python -m app.jobs.run_forecast                                  # time = FORECAST_AS_OF, else the latest midnight with weather
python -m app.jobs.run_forecast --as-of 2024-09-30T00:00+05:30   # a chosen forecast time
python -m app.jobs.run_forecast --output out/forecasts.csv          # another file
```

Default output: `data/processed/forecast/forecasts/forecasts.csv`. It uses the same settings as the API (`FORECAST_MODEL_VERSION`, `FORECAST_DATA_DIR`, `FORECAST_AS_OF`, ...).

The log line at the end gives the model version, forecast time, and rows written, skipped and failed:

```
forecast batch: model_version=lstm-v1-full forecast_time=2024-09-29T18:30:00+00:00 (= 2024-09-30 00:00 IST)
  feeders=12/12 rows_written=288 (inserted=288, replaced=0) rows_skipped_unchanged=0 feeders_failed=0
```

| Exit status | Meaning |
|---|---|
| 0 | Every feeder was written (or was already there, unchanged) |
| 1 | At least one feeder failed; its reason is in the log; the others were written |
| 2 | The job could not start (model, data or settings unusable); nothing was written |

### How Platform would schedule it

- **When:** once a day at **00:00 India time** (18:30 UTC the day before), because the model forecasts from midnight India time. Example cron, with the scheduler in UTC: `30 18 * * *`.
- **Command:** `python -m app.jobs.run_forecast --as-of <today 00:00+05:30>`. Pass the time explicitly, so a late or repeated run forecasts the right day.
- **Wait for data:** run it after the data pipeline has loaded the previous day's load and tomorrow's weather. Otherwise feeders fail with "look-back has empty hours", and that is intended.
- **Retries:** safe to retry (same key, no duplicates). Alert on exit status 1 or 2.

### Writing to PostgreSQL (FORECAST_STORE=postgres)

```powershell
$env:FORECAST_STORE = "postgres"
$env:DATABASE_URL = "..."            # the value from the root .env; never commit or print it
python -m app.jobs.run_forecast
```

- **Same rules as the file:** same key, unchanged rows skipped with their `created_at` kept, changed rows replaced, the same counts and exit statuses.
- **One transaction per run:** a crash or error leaves nothing half-written.
- **Only the `forecasts` table is written.** The job never creates or changes tables and never touches `feeders` or any other table.
- **Missing or unreachable database:** the job stops before any forecast with exit status 2 and a clear message (the password is never shown).
- **In Docker the database address is `db`, not `localhost`.** From your computer: `...@localhost:5432/gridsense`. From a container on the compose network: `...@db:5432/gridsense` (see "Running in Docker").
- **Tests:** `pytest tests/test_forecast_store_postgres.py` uses the real database (`DATABASE_URL` from the environment or the root `.env`). It only writes and deletes rows with `model_version = pytest-forecast-store-test`, and skips itself when no database is reachable.
- Later, the API can read forecasts from the table instead of running the model per request.


## Loading the cleaned data into PostgreSQL

`python -m app.jobs.load_clean_data` copies the cleaned files into the shared tables `clean_load` and `weather` (`contracts/tables.sql`), for Platform and the other services.

### What goes where

| File (`data/processed/forecast/`) | Table | Loaded columns | **Not loaded** (no column for them) |
|---|---|---|---|
| `clean_load.csv` (184,032 rows) | `clean_load` | `feeder_id`, `ts_start`, `load_kw`, `is_estimated` | `is_outage`, `is_planned_outage` |
| `clean_weather.csv` (61,344 rows) | `weather` | `zone`, `ts_start`, `temp_c`, `humidity_pct` | `is_estimated` |

- **Outage hours are loaded without their flag.** 159 of the 218 outage hours have `load_kw = 0` (a real zero during an outage). In `clean_load` they look like any other hour. To tell them apart, join with `outage_events` (loaded by Platform) or use `clean_load.csv`.
- **Never loaded:** `quarantine.csv` (998 set-aside rows). The shared `quarantine_rows` table has the same four columns (`source_file`, `row_number`, `reason`, `raw_row`; `id` and `ingested_at` are filled by the database), so it could take them. Whether it should is for Diya and Platform to decide.
- **Times** are UTC hour starts. India hours start at :30 in UTC, for example 00:00 India time = 18:30 UTC. A time with no time zone is refused, never assumed.
- **Empty values stay NULL** (121 empty `load_kw` hours, 120 of them F10's November 2023 gap). Never zero-filled, never guessed.

### When to run it

1. After Platform's `services/platform/pipeline/load_reference.py`, which fills `feeders`. Every `feeder_id` must exist there, and the zones are checked against `feeders.zone`.
2. Before the batch forecast job, if that job or anything else should read load and weather from the database.
3. Again whenever the cleaned files change (`python src/run_cleaning.py`). Only new or changed rows are written.

### Run it

From `services/forecast`, with the venv active and the database running (`docker compose up -d db`). `DATABASE_URL` points at `localhost` from your laptop, and `--env-file` reads it from the root `.env` without printing it:

```powershell
python -m app.jobs.load_clean_data --env-file ../../.env --dry-run    # only report what would be written
python -m app.jobs.load_clean_data --env-file ../../.env              # load (about 20 s)
```

Example output (first load, then a second run):

```
clean_load: read=184032 inserted=184032 updated=0 unchanged=0 failed=0 (not loaded: is_outage, is_planned_outage)
weather: read=61344 inserted=61344 updated=0 unchanged=0 failed=0 (not loaded: is_estimated)
clean_load: read=184032 inserted=0 updated=0 unchanged=184032 failed=0 ...
```

**How it writes:**
- **Upsert on the primary key:** `(feeder_id, ts_start)` and `(zone, ts_start)`. Running it twice never duplicates rows, and a row with the same values is left alone.
- **One transaction per table,** in batches of 10,000 rows. A failure leaves that table exactly as it was.
- **Writes only** `clean_load` and `weather`. It reads `feeders` and never writes it. It never creates or changes tables.
- **Row problems stop that table:** an unknown feeder or zone, a bad time or value, or a duplicate key. Nothing of that table is written, and every problem is reported (never skipped silently).

| Exit status | Meaning |
|---|---|
| 0 | Both tables loaded, or already up to date |
| 1 | A table had row problems or was rolled back and was not loaded (the other table may be) |
| 2 | Could not start: `DATABASE_URL` missing, database unreachable, or files missing or unreadable |

**Tests:** run `pytest tests/test_load_clean_data.py`.
- The tests without a database always run.
- The database tests write only rows dated in 1999, delete only those, check that no other row changed, and skip themselves when no database is reachable.

**In production** this step belongs to Platform's data pipeline, next to `load_reference.py`. This command is the forecast squad's version, so the tables can be filled now from the same cleaned files the model was trained on.


## Model versions

| Version | Trained on | Scored? | Use |
|---|---|---|---|
| `lstm-v1` | 2 Jan 2023 – 31 Mar 2024 | Yes: test WAPE 3.39%; rolling-origin mean 3.38% | The source of **all reported accuracy** |
| `lstm-v1-full` | 2 Jan 2023 – 29 Sep 2024 | **No**: no unseen data is left | Production (the trainers' Oct–Dec 2024 test) |

## Model registry (MLflow)

Both versions are registered in MLflow as **`gridsense-forecast`**, with two aliases: **`champion`** (the version in use) and **`challenger`** (a new version being checked). Each version records its training run, git commit and data version (a hash of `forecast_table.csv.gz`).

| Registry version | Model | Alias |
|---|---|---|
| 1 | `lstm-v1` (scored) | – |
| 2 | `lstm-v1-full` (production) | **champion** |

**`lstm-v1-full` became champion by a one-time setup step, not by the gate.** It was trained on all data, so it cannot be scored. Its reference WAPE on the gate's holdout is `lstm-v1`'s, **3.37%** (same settings, and `lstm-v1` never saw the holdout).

**Commands** (from `services/forecast`, venv active; they use `MLFLOW_TRACKING_URI`, default the local `mlflow.db`):

```powershell
python -m app.registry status                                       # versions, aliases, gate results
python -m app.registry setup                                        # ONE-TIME (done 8 Dec 2026): lstm-v1-full -> champion
python -m app.registry register --run-name <new MLflow run>         # a new version
python -m app.registry train-holdback --version N --out models/holdback-vN   # about 20 min
python -m app.registry gate --version N --holdback models/holdback-vN        # PASS or FAIL with reasons
python -m app.registry promote --version N                          # only if the gate passed
python -m app.registry rollback                                     # champion back to the version it replaced
```

Exit status: 0 = done (the gate passed), 1 = refused or the gate failed, 2 = could not run.

**The gate** (brief section 8.1; numbers in [`gate.toml`](gate.toml), rule in `app/registry/gate.py`). A challenger is promoted only if **all** of these hold:
- **Better than the champion by at least delta** on the fixed holdout (the last 4 full weeks, 2–29 Sep 2024): `WAPE_new <= (1 - delta) × WAPE_champion`, with **delta = 0.02**. Against today's champion reference of 3.372% (3.3719% unrounded) that means **3.304% or lower**; an equal score fails.
- **Extra rule:** its hold-back copy (same settings, trained without the holdout weeks) also **beats Ridge** trained on the same data.
- **Sanity:** 24 values per forecast, none missing or negative, on the holdout **and on 3 real edge-case days**:
  - F10 on 22 Nov 2023, its first forecast after the 120-hour gap
  - Diwali, 12 Nov 2023
  - the hottest day, 20 May 2024 (39.5 °C)
- **Budgets:** speed at most 50 ms for 12 feeders × 24 h; `model.pt` at most 5 MB.
- **Recorded:** the training run, data version and code commit are in MLflow.

delta, the budgets and the holdout dates still need agreeing with the team; `gate.toml` marks them `TEAM`.

**Versioned holdout:** every gate result stores, as tags on the model version in MLflow:
- the holdout dates and label
- a **holdout id**: a hash of the dates and of `forecast_table.csv.gz`
- delta and the full report

So any decision can be replayed. If the dates or the data change after a gate, `promote` refuses and asks for the gate to be run again.

**Release path:**
1. `register`
2. `train-holdback`, then `gate`
3. `promote`: **moves the `champion` alias**
4. **Restart or reload** the service with `FORECAST_MODEL_SOURCE=registry`
5. **Verify health:** `/ready` is 200 and `/model-info` shows the new `registry_version`

**Rollback is one step:** `python -m app.registry rollback` moves the `champion` alias back to the version it replaced (nothing is retrained or deleted). Then restart and verify health again.

**Gate demo:** a real run of the gate, a refused promotion, and promote and rollback with the service, on a copy of the registry: [docs/gate-demo.md](docs/gate-demo.md).

**Default is `folder`,** so the current setup and Docker keep working without an MLflow server. With `registry` on and no champion (or no MLflow), the service still starts, but `/ready` says not ready and forecasts give 503.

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
