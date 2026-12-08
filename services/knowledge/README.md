# Knowledge assistant

The FastAPI service answers questions about the fictional GridSense training corpus. The console opens from **Modules → Knowledge assistant → Open Knowledge Assistant**. The agent uses the same bearer-authenticated HTTP API. [OpenAPI contract](../../contracts/api/knowledge.yaml) · [Retrieval and edition policy](../../docs/knowledge.md)

## Parse and review the PDFs

From the repository root, using Python 3.12 and an activated virtual environment, run:

```powershell
cd services/knowledge
python -m pip install -r requirements.txt
python -m knowledge.corpus
```

Open a document’s Markdown file in [the review directory](../../data/processed/knowledge/) beside its [source PDF](../../data/raw/documents/). Headings identify the physical page and section. The [transformer guide](../../data/processed/knowledge/GUIDE-01_distribution_transformer_maintenance.md) includes the four-row maintenance table. The [manifest](../../data/processed/knowledge/manifest.json) lists every edition and its eligibility. [chunks.jsonl](../../data/processed/knowledge/chunks.jsonl) contains the exact active passages before embedding. This command runs offline.

## Configure and start

1. Fill the repository-root `.env`. For a new checkout, copy [.env.example](../../.env.example) to `.env`.
   - `DB_PASSWORD` is the password the `db` container creates the database with. `docker compose` refuses to start without it, and also without `DEMO_PASSWORD` (step 5).
   - `DATABASE_URL` is the PostgreSQL connection string that every service shares, with the same password as `DB_PASSWORD` and host `localhost`. [.env.example](../../.env.example) shows its format. In Docker, compose sets its own URL with host `db`.
   - `JWT_SECRET` is the HS256 signing secret shared with the token issuer, at least 32 bytes. For a local-only secret, generate one with `python -c "import secrets; print(secrets.token_hex(32))"`.
   - `GEMINI_API_KEY` authenticates embedding and answer generation. Reranking uses the team's Google Cloud service account in project `squilling`. Its key is in `GOOGLE_CREDENTIALS_JSON`. Lorenzo shares the team `.env`, with both keys, through the company secret manager: never commit it or post it in a shared channel. [Google Ranking API setup](https://docs.cloud.google.com/generative-ai-app-builder/docs/ranking)
   - Model IDs, chunk sizes, BM25 settings and the reranking threshold have defaults in [config.py](knowledge/config.py).
2. Start the team database from the repository root with `docker compose up -d db`. On its first start it creates [the shared schema](../../contracts/tables.sql) and [the knowledge schema](schema.sql) (this service's private tables). For any other **new** PostgreSQL database, apply both once, in this order:

   ```powershell
   psql -d "<DATABASE_URL>" -v ON_ERROR_STOP=1 -f contracts/tables.sql
   psql -d "<DATABASE_URL>" -v ON_ERROR_STOP=1 -f services/knowledge/schema.sql
   ```

   In an existing GridSense database with the shared schema, run only the second command.
3. From `services/knowledge`, publish the first index and start the service:

   ```powershell
   python -m knowledge.ingest
   python -m uvicorn knowledge.api:app --port 8003 --no-access-log
   ```

   The first command sends active passages to Gemini for embedding. Use it again after repository PDF changes. The API logs request IDs and route templates. Disabling Uvicorn's raw access log keeps the SSE question out of URL logs. Apply the same query-string redaction at the reverse proxy.
4. Start the [shared frontend](../../README.md#running-the-frontend). The Vite dev proxy routes knowledge requests to port 8003. Override the target with the `KNOWLEDGE_API_URL` process variable if needed. In production route `/api/v1/ask` (including `/stream`) and `/api/v1/documents` to this service.
5. Start the platform service (port 8000, overridable with `PLATFORM_API_URL`) and sign in on the console as `engineer1` or `operator1` with `DEMO_PASSWORD` from `.env`. Every Knowledge request sends the login token. The signing key and Google credentials stay on the server.

Open `http://localhost:8003/docs` to exercise the API. For example, send `{"question":"How much notice is required for a planned outage?"}` to `POST /api/v1/ask` with a token from the platform's `POST /api/v1/auth/login`. The answer should cite a current edition and page. An agent can supply the optional `filters.document` (document ID) and `filters.section` (full section heading).

The console uses the streaming endpoint for every question. To publish a PDF locally, sign in as an engineer or admin, choose the file under **Upload a document**, and click **Upload PDF**. The result shows whether the edition is searchable. Run `python -m knowledge.corpus` to refresh the offline Markdown and JSONL review files after an upload. [Edition and upload policy](../../docs/knowledge.md#source-of-truth)

## Run in Docker

From the repository root, with `.env` filled as in step 1:

```powershell
docker compose up -d knowledge   # also starts the database
```

The container publishes the index before it starts serving: on first start it embeds the repository PDFs, and later starts skip that unless the PDFs or index settings changed. If ingestion fails, the error is logged and the API still starts. The service listens on port 8003 and connects to the `db` container. The repository PDFs are mounted, so uploads persist on your computer. Without `GEMINI_API_KEY` ingestion fails and, with no index published yet, the API answers 503 `not_ready`. Without `GOOGLE_CREDENTIALS_JSON` the service still starts, and questions return 503 with "Google Cloud ranking credentials are unavailable."

## Stub for consumers

Squads that call this API, such as the agent, can build against [the stub](knowledge/stub.py) before the real service runs. It needs only `JWT_SECRET` in `.env`: no database, Google credentials or index. It serves the same contract, token checks and errors with fixed answers. The module docstring lists which questions it refuses. From `services/knowledge`:

```powershell
python -m uvicorn knowledge.stub:app --port 8003
```

## Verification

From `services/knowledge`, install the test dependencies and run the suite:

```powershell
python -m pip install -r requirements-dev.txt
pytest -v
```

A test fails when the API no longer matches [the contract](../../contracts/api/knowledge.yaml). After an intended API change, regenerate the contract and ask every consuming squad to review it in the pull request:

```powershell
python -c "import json,yaml,pathlib; from knowledge.api import app; pathlib.Path('../../contracts/api/knowledge.yaml').write_text(yaml.safe_dump(json.loads(json.dumps(app.openapi())), sort_keys=False, allow_unicode=True), encoding='utf-8', newline='\n')"
```

Set `KNOWLEDGE_TEST_DATABASE_URL` to a scratch PostgreSQL database to include the HTTP, publication, rollback and audit tests. They create and remove an isolated schema and substitute deterministic Google responses. The console tests run with `npm test` in `frontend`.

To compare the chunking and retrieval arms on [the labelled questions](../../data/eval/knowledge_questions.jsonl), run the following command with the Google credentials from step 1. It does not need the database.

```powershell
python -m knowledge.evaluate                # all arms: section:hybrid clause:hybrid section:dense
python -m knowledge.evaluate --limit 5      # quick smoke run
```

The report is written to [reports/](reports/). [What it measures](../../docs/knowledge.md#provenance-and-evaluation)

`/health` reports process liveness. `/ready` checks the published index, configuration, database tables, Google credentials and Gemini model access. Ranking permissions and quota are exercised on a real question. `/metrics` exposes Prometheus counters and latency. `/model-info` reports the current index and configured model versions.
