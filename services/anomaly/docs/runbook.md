# Anomaly API runbook

Build from repository root with `docker build -t gridsense-anomaly services/anomaly`.
Mount the repository `data` directory at `/opt/gridsense/data` read-only.
For local SQLite feedback, mount durable writable storage at
`/opt/gridsense/services/anomaly/.local`. The service runs as a non-root
user on port 8002. Provide `JWT_SECRET` from the deployment environment.
Existing deployments can still set `ANOMALY_JWT_SECRET`.
For a local container without shared authentication, explicitly set
`ANOMALY_ENV=local`.

| Symptom | Check |
|---|---|
| Liveness failure | Process or container logs |
| `/ready` returns 503 | Score, meter and feedback storage paths and permissions |
| Only history returns 503 | Generated history file, followed by an API restart |
| 401 or 403 | Platform token signature, expiry and operator role |
| Ranking or latency changes | `/model-info`, `/metrics`, request IDs and data freshness |

Release approved scores, flags, and history as one bundle by updating the
configured paths and restarting. Verify readiness, serving version,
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

## Monthly loader integration

After a successful monthly load, call the scheduled challenger command in
the [README](../README.md#monthly-retraining-check). Keep the same state
database and output directory across calls. A failed check can retry the
same month. Check and failure records are in the state's `checks` and
`failures` tables. A run with `status=skipped` is a successful review.
Pass the agreed `--inspection-capacity` to each run so the supervised blend
decision and evaluation use the same top-K operating point.

Pass `--trigger-evidence <json-file>` when Platform supplies reviewed
measurements. Omitted sections simply do not trigger. For example:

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

Calibrate PSI against the training months and flag expected seasonality,
holidays and isolated outages for investigation. The PSI trigger requires a
reviewed nonseasonal shift above 0.25 on at least two supervised features and
at least one newly eligible label. Performance requires two consecutive,
non-overlapping three-month windows of at least 30 completed, comparably
selected inspections below the champion rate. Process-change IDs are
consumed once on successful training. The same four-week cooldown applies
to every trigger. Platform supplies the load event and these measurements.

Before promotion, compare the challenger, champion, and robust peer
baseline on identical time-aware, meter-grouped evaluation sets. The
proposed gate requires improvement over the champion in both average
precision and lift at the agreed capacity. For each metric use the larger
of 0.05 absolute or one paired standard error as its margin. Also require
the challenger to beat the robust peer baseline. Estimate uncertainty on
the common meter groups. Verify score
coverage against the active roster, valid scores, unique ranks, and API
latency. Record the evidence with the MLflow run before moving the champion
alias. The challenger command produces evidence and artifacts without
changing the published score bundle or model alias.
