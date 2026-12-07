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
   - The local default is the PostgreSQL database `gridsense` on the standard port, using the current OS username. Create that database and use a matching PostgreSQL role, or select a role with libpq's `PGUSER` process setting. If that role requires a password, put it in `DB_PASSWORD`. For a deployment that supplies a password-bearing connection string, `KNOWLEDGE_DATABASE_URL` overrides the local connection.
   - `JWT_SECRET` is the HS256 signing secret shared with the token issuer, at least 32 bytes. For a local-only secret, generate one with `python -c "import secrets; print(secrets.token_hex(32))"`.
   - `GEMINI_API_KEY` authenticates embedding and answer generation. For ranking, select the team's Google Cloud project with `gcloud config set project PROJECT_ID` and set up Application Default Credentials with `gcloud auth application-default login`, or use the deployment's workload identity. Enable the Discovery Engine API and grant the calling identity `discoveryengine.rankingConfigs.rank` and permission to consume project quota. The service uses the detected project or ADC quota project. [Google Ranking API setup](https://docs.cloud.google.com/generative-ai-app-builder/docs/ranking)
   - Model IDs, chunk sizes, BM25 settings and the reranking threshold have defaults in [config.py](knowledge/config.py).
2. In a **new** PostgreSQL database, initialize [the shared schema](../../contracts/tables.sql) once. Apply [the knowledge schema](schema.sql) (this service's private tables) in that same database. For example, from the repository root with libpq connection settings pointing to the intended database:

   ```powershell
   psql -d gridsense -v ON_ERROR_STOP=1 -f contracts/tables.sql
   psql -d gridsense -v ON_ERROR_STOP=1 -f services/knowledge/schema.sql
   ```

   In an existing GridSense database with the shared schema, run only the second command.
3. From `services/knowledge`, publish the first index and start the service:

   ```powershell
   python -m knowledge.ingest
   python -m uvicorn knowledge.api:app --port 8003 --no-access-log
   ```

   The first command sends active passages to Gemini for embedding. Use it again after repository PDF changes. The API logs request IDs and route templates. Disabling Uvicorn's raw access log keeps the SSE question out of URL logs. Apply the same query-string redaction at the reverse proxy.
4. Start the [shared frontend](../../README.md#running-the-frontend). The Vite dev proxy routes knowledge requests to port 8003. Override the target with the `KNOWLEDGE_API_URL` process variable if needed. In production route `/api/v1/ask` (including `/stream`) and `/api/v1/documents` to this service.
5. Paste a short-lived operator token in the panel’s **Access token** field. The panel holds it in memory until navigation or refresh. The signing key and Google credentials stay on the server. Until Platform login is available, a local developer with the signing secret can mint a one-hour test token from `services/knowledge`:

   ```powershell
   python -c "import jwt,time; from knowledge.config import Settings; print(jwt.encode(dict(sub='local-operator',role='operator',exp=int(time.time())+3600),Settings().jwt_secret.get_secret_value(),algorithm='HS256'))"
   ```

Open `http://localhost:8003/docs` to exercise the API. For example, send `{"question":"How much notice is required for a planned outage?"}` to `POST /api/v1/ask` with an operator token. The answer should cite a current edition and page. An agent can supply the optional `filters.document` (document ID) and `filters.section` (full section heading).

The console uses the streaming endpoint for every question. To publish a PDF locally, enter an engineer or admin token, choose the file under **Upload a document**, and click **Upload PDF**. The result shows whether the edition is searchable. Run `python -m knowledge.corpus` to refresh the offline Markdown and JSONL review files after an upload. [Edition and upload policy](../../docs/knowledge.md#source-of-truth)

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
