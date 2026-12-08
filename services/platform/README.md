# Platform Service

The Platform is the foundation of GridSense. It gives out login passes, checks roles, monitors the other services, loads the shared reference data into the database, and provides the service template that the other services follow.

**Owner:** Waleed Murad
**Port:** 8000

## What it does

| Area             | What it provides                                                                                           |
| ---------------- | ---------------------------------------------------------------------------------------------------------- |
| Login and roles  | Checks a username and password and gives back a signed pass (token) that lasts 60 minutes                  |
| Monitoring       | Shows which model version each service is running, and whether the forecast input data has changed (drift) |
| Data loading     | Loads feeders, meters, crews, outage events and complaints into the shared database                        |
| Service template | A small, tested FastAPI service that shows the standard every service follows                              |

## Endpoints

| Endpoint                               | Who may use it     | What it returns                                                                                     |
| -------------------------------------- | ------------------ | --------------------------------------------------------------------------------------------------- |
| `GET /health`                          | Anyone             | `{"status": "ok"}` when the service is alive                                                        |
| `GET /ready`                           | Anyone             | Whether the service is ready to work                                                                |
| `GET /model-info`                      | Anyone             | Service name and version                                                                            |
| `POST /api/v1/auth/login`              | Anyone             | A pass (token), how long it lasts, and the user's role                                              |
| `GET /api/v1/auth/me`                  | Any signed-in user | The current user's name and role                                                                    |
| `GET /api/v1/platform/pipeline-status` | Administrator      | Recent data loading runs and how many rows were set aside (currently example data)                  |
| `GET /api/v1/platform/models`          | Administrator      | The model version each service is running; a service that does not answer is shown as `unreachable` |
| `GET /api/v1/platform/drift`           | Administrator      | A drift score (PSI) for load, temperature and humidity                                              |

## Login and roles

There are four demo users. Each uses the password stored in `DEMO_PASSWORD` in the root `.env` file.

| User        | Role          |
| ----------- | ------------- |
| `operator1` | Operator      |
| `engineer1` | Engineer      |
| `planner1`  | Planner       |
| `admin1`    | Administrator |

How it works:

1. The website sends the username and password to `POST /api/v1/auth/login`.
2. If they are correct, the Platform returns a signed pass stating who the user is, their role and when the pass expires.
3. Every service checks this pass using the same shared secret, `JWT_SECRET`.

Safety rules built in:

- A wrong username and a wrong password give the same message, so nobody can guess which usernames exist.
- Passwords are compared in a way that takes the same time for every attempt.
- The service refuses to create passes if `JWT_SECRET` is missing or shorter than 32 characters.
- A missing, expired or fake pass gives error 401. The wrong role gives error 403.

## Drift monitoring

Drift means that new data looks different from older data, which can make a model less reliable. The Platform measures it with the Population Stability Index (PSI):

- It compares the latest 30 days of data with the same 30 days one year earlier, so normal seasonal changes are not counted as drift.
- Missing values and outage hours are left out.
- A score below 0.1 means stable, 0.1 to 0.25 means watch, and above 0.25 means drift.

## Data loader

`pipeline/load_reference.py` loads the reference tables from `data/raw/` into PostgreSQL. It follows the team's data rules (`docs/data-rules.md`):

- IDs are trimmed and written in capital letters.
- All times are stored in UTC. Times without a time zone are treated as Indian time.
- Bad rows are saved in the `quarantine_rows` table with a reason, never silently dropped.
- It is safe to run more than once: existing rows are updated, not duplicated.

Run it from `services/platform`, with the database running and `DATABASE_URL` set in the root `.env`:

```
python pipeline/load_reference.py
```

## Folder structure

| Path                     | Contents                                                            |
| ------------------------ | ------------------------------------------------------------------- |
| `app/main.py`            | Creates the application and loads shared resources once at start-up |
| `app/api/health.py`      | `/health`, `/ready`, `/model-info`                                  |
| `app/api/v1/auth.py`     | Login and current user                                              |
| `app/api/v1/platform.py` | Pipeline status, models, drift                                      |
| `app/core/`              | Settings, login checks, request ID, error format                    |
| `app/schemas/`           | The shapes of every request and answer                              |
| `app/services/`          | Model listing (`models.py`) and drift calculation (`drift.py`)      |
| `pipeline/`              | The reference data loader                                           |
| `tests/`                 | Automatic tests, including a contract test                          |
| `Dockerfile`             | How the container is built                                          |

## Settings

| Setting                                                     | Required       | Purpose                                                                |
| ----------------------------------------------------------- | -------------- | ---------------------------------------------------------------------- |
| `JWT_SECRET`                                                | Yes            | Signs and checks login passes. At least 32 characters                  |
| `DEMO_PASSWORD`                                             | Yes            | Password of the demo users                                             |
| `PROCESSED_DIR`                                             | No             | Folder with cleaned data for drift. Default `/data/processed`          |
| `FORECAST_URL`, `ANOMALY_URL`, `KNOWLEDGE_URL`, `AGENT_URL` | No             | Addresses of the other services. Defaults use the Docker service names |
| `DATABASE_URL`                                              | For the loader | Database address                                                       |

## Running and testing

As part of the whole system, from the root folder:

```
docker compose up -d --build
```

On its own, from `services/platform`:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --port 8000
```

Run the tests from `services/platform`:

```
pytest -q
```

The tests cover health routes, request IDs, the error format, login and roles, monitoring and the contract in `contracts/api/platform.yaml`.

## Known limits

- The four demo users share one password. A real system would store a separate, protected password for each person.
- Pipeline status currently returns example data.
- Drift is measured for the forecast inputs only.
- The monitoring pages have no screen on the website yet; they are available through the API.
