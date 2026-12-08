# Anomaly API runbook

Build from repository root with `docker build -t gridsense-anomaly services/anomaly`.
Mount the repository `data` directory at `/opt/gridsense/data` read-only.
For local SQLite feedback, mount durable writable storage at
`/opt/gridsense/services/anomaly/.local`. The service runs as a non-root
user on port 8002. Provide `JWT_SECRET` from the deployment environment.
The old `ANOMALY_JWT_SECRET` setting is used when `JWT_SECRET` is absent.
The image starts in CSV mode. For registry serving, set `ANOMALY_MODEL_SOURCE=registry`
and provide a reachable `MLFLOW_TRACKING_URI`.
For a local container without shared authentication, explicitly set
`ANOMALY_ENV=local`. Set `ANOMALY_MODEL_SOURCE=csv` for the local score files.
`DATABASE_URL` selects PostgreSQL for feedback. Scores continue to use CSV
or MLflow.

| Symptom | Check |
|---|---|
| Liveness failure | Process or container logs |
| `/ready` returns 503 | Champion alias and tracking URI in registry mode, plus meter and feedback paths |
| Only history returns 503 | Generated history file, followed by an API restart |
| 401 or 403 | Platform token signature, expiry and operator role |
| Ranking or latency changes | `/model-info`, `/metrics`, request IDs and data freshness |

## PostgreSQL feedback handoff

1. Platform reviews and applies the additive
   [inspection feedback migration](../migrations/001_inspection_feedback.sql)
   to the target database, including existing installations. It preserves
   historical rows and leaves unknown metadata null. Inspect duplicate
   `(meter_id, inspected_on, inspector)` keys before resolving a failed index
   build. The migration makes no changes to scores or reference data.
2. After migration, pass `DATABASE_URL` to the Anomaly container. The local
   Compose database is reachable from Anomaly via `db:5432`. Put the URL and
   credentials in deployment settings. Export the corresponding host URL
   when running training or evaluation outside Docker.
3. Authenticate through Platform, save an inspection, retry it, rebuild the
   Anomaly container, and repeat the retry. Verify the ID stays the same and
   the label exporter includes the same row. Test the integration against a
   disposable PostgreSQL database by providing `ANOMALY_TEST_DATABASE_URL`
   and running `py -m pytest tests/api/test_postgres_feedback.py` from
   `services/anomaly`. That test creates and removes a unique schema on the
   test database.

Release approved scores, flags, history, and `report.json` as one bundle by
updating the configured paths and restarting. The Inbox reads the inclusive
`scoring_as_of` date from the report beside the score CSV when its `run_id`
matches. Verify readiness, serving version,
rankings, and history. For rollback, restore the previous approved bundle
and restart. Feedback storage persists through model releases.

## Local inspection smoke test

From `services/anomaly`, run `py -m pytest tests/test_review_period_flow.py`.
The test uses an isolated October fixture and a locally signed operator
token. It checks ranked retrieval, repeated feedback submissions against
SQLite, the resulting label's inclusion in the next candidate, and ranking
and history served from that candidate by a separate API instance. It also
checks the API response when scores are unavailable. The Inbox tests cover
the retry message when the service connection fails.

## Platform handoff

The API image expects the score CSV, meter metadata, flags and daily
history in the configured paths. The development workflow uses CSV/SQLite.
Point a staging API at a matching candidate score, flags and history
bundle to check readiness, operator access, and the selected meter chart.
The candidate trainer writes its MLflow artifacts and report to a separate
bundle for the model gate.

The Platform integration should provide its JWT issuer, shared PostgreSQL
repositories, Compose registration and CI, monthly loader and registry
promotion. The full-stack smoke scenario signs in with a Platform operator,
loads a ranked meter, submits an inspection, retries it with the same
payload, and checks that one row appears in the next eligible training
build. Stop the Anomaly container and confirm that the console reports it
unavailable and offers a retry. Verify the integrated secret scan and the
release gate before switching the champion alias.

For Anomaly contract changes, run `py src/generate_contract_types.py` from
the service directory. The backend contract test checks that the generated
Inbox types match the shared OpenAPI file and validates HTTP bodies.
Run `py -m pytest` in the service and `npm run build` and `npm test` in
the frontend as part of the handoff checks.

## Local latency baseline

Run `py -m src.benchmark_api --samples 200` from `services/anomaly`.
With the published 600-meter model `0.1.0`, observed warm p95 latency on
Windows 11 was **7.75 ms** for the top-20 inspection queue, **6.08 ms** for
meter detail, and **5.53 ms** for the full daily history of the top-ranked
meter. The test used 200 sequential authenticated requests per route after
10 warm-ups. These measurements cover in-process ASGI requests. Platform
will measure the gateway, network and shared database in the Compose stack.

## Quarterly model job

After a successful load, call the scheduled challenger command in the
[README](../README.md#quarterly-training-and-offline-evaluation). Keep
the same state database and output directory across calls. Dates outside
the four quarter-ends return `not_quarter_end`. A failed run can retry the same
quarter using the `quarterly_checks` and `quarterly_failures` tables.
Pass the agreed `--inspection-capacity` so blend selection and evaluation
use the same top-K operating point.

Pass `--trigger-evidence <json-file>` to record reviewed measurements
alongside the quarter-end decision. They do not determine the schedule.

```json
{
  "as_of": "2024-09-30",
  "drift": {
    "reviewed": true,
    "seasonal_or_one_off": false,
    "psi": {"zero_share": 0.29, "step_stat": 0.28}
  },
  "performance": {
    "reviewed": true,
    "comparable": true,
    "champion_rate": 0.25,
    "windows": [
      {"start": "2024-04-01", "end": "2024-06-30", "completed": 31, "confirmed": 6},
      {"start": "2024-07-01", "end": "2024-09-30", "completed": 32, "confirmed": 5}
    ]
  },
  "process_change_id": "anomaly-features-v2"
}
```

Calibrate PSI against the training months and identify expected seasonality,
holidays and isolated outages before recording drift evidence. Supply
comparable inspection windows for performance evidence.

The same-run offline gate requires at least five scored positive and five
scored negative holdout meters, a complete bounded ranking with unique
ranks, and better AP than the robust peer baseline. Against an existing
champion, the AP gain must be at least 0.02 and exceed one paired standard
error, with at most a 10% relative recall drop in each measured category.
The scheduled command logs the verdict and registers the challenger.
Use `py -m src.registry promote` to apply a passing verdict after checking
the current champion. To require additional shadow evidence for a specific
experiment, pass `--shadow-db` explicitly to promotion.
