# GridSense

GridSense is a control-room system for a fictional electricity distribution company in India. It helps the people in the control room answer four everyday questions:

- Which electricity meters should we inspect first?
- How much electricity will each part of the network need in the next 24 hours?
- What do our official procedures say about this situation?
- A customer has complained: what should we do, and who should go?

It was built by Team 5 as the capstone project of the Esyasoft Graduate Engineer Trainee programme.

## How the system is organised

GridSense is one product made of five small programs, called services. Each service does one job, runs in its own container, and talks to the others only through agreed, documented interfaces. All five share one database and one website.

| Service          | Folder                | What it does                                                                         | Owner             | Port |
| ---------------- | --------------------- | ------------------------------------------------------------------------------------ | ----------------- | ---- |
| Platform         | `services/platform/`  | Login and roles, shared database, monitoring, the shared service template            | Waleed Murad      | 8000 |
| Forecast         | `services/forecast/`  | Predicts the next 24 hours of electricity demand for each of the 12 feeders          | Diya Madhusudan   | 8001 |
| Anomaly          | `services/anomaly/`   | Ranks the meters most worth inspecting, and explains why                             | Sreedevi K        | 8002 |
| Knowledge        | `services/knowledge/` | Answers questions from 9 procedure documents, always citing the source, or refuses   | Lorenzo Trombetta | 8003 |
| Operations Agent | `services/agent/`     | Reads customer complaints and proposes action plans that a named person must approve | Waleed Murad      | 8004 |
| Website          | `frontend/`           | The React website used by operators, engineers, planners and administrators          | Everyone          | 5173 |

## Main principles

1. **The AI proposes; code and a named person decide.** No real-world action happens without human approval.
2. **Bad data is set aside with a reason, never hidden.** A missing value is never replaced with zero.
3. **Services agree on contracts first.** Every service publishes its interface in `contracts/api/`, and tests check that it keeps its promises.
4. **Every service keeps working when another one is down.** It says clearly what is missing instead of failing.
5. **No secrets in the code.** Passwords and keys live only in private `.env` files, which are never uploaded.

## Starting the system

You need Docker Desktop, Git, Node.js and Python 3.12 installed.

**1. Get the code**

```
git clone https://github.com/Waleed-Murad-03/gridsense.git
cd gridsense
```

**2. Add your private settings**

Copy `.env.example` to a new file called `.env` in the same folder, and fill in the values. Ask the team for the shared keys through a private channel. Never commit this file.

| Setting                                     | What it is for                                           |
| ------------------------------------------- | -------------------------------------------------------- |
| `DB_PASSWORD`                               | Password of the shared database                          |
| `JWT_SECRET`                                | Secret used to sign login passes. At least 32 characters |
| `DEMO_PASSWORD`                             | Password of the four demo users                          |
| `GEMINI_API_KEY`, `GOOGLE_CREDENTIALS_JSON` | Needed by the Knowledge service to answer questions      |

For the Operations Agent, also copy `services/agent/.env.example` to `services/agent/.env` and add `OPENAI_API_KEY` and `OPENAI_MODEL`. Without them, the agent still starts, but every complaint is safely passed to a person.

**3. Start everything with one command**

```
docker compose up -d --build
docker compose ps
```

After a minute or two, all services should show `healthy`.

**4. Open the website**

```
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 and sign in.

## Users and roles

There are four demo users. All of them use the password set in `DEMO_PASSWORD`.

| User        | Role          | Can use                                                                   |
| ----------- | ------------- | ------------------------------------------------------------------------- |
| `operator1` | Operator      | Operations Console, Anomaly Inbox, Forecast Explorer, Knowledge Assistant |
| `engineer1` | Engineer      | Knowledge Assistant, including uploading procedure documents              |
| `planner1`  | Planner       | Forecast accuracy views                                                   |
| `admin1`    | Administrator | Platform pages: pipeline status, model versions, data drift               |

## Repository layout

| Folder or file             | Contents                                                                                            |
| -------------------------- | --------------------------------------------------------------------------------------------------- |
| `services/`                | The five services, one folder each                                                                  |
| `frontend/`                | The website                                                                                         |
| `contracts/`               | Shared table definitions (`tables.sql`), one interface file per service (`api/*.yaml`), conventions |
| `data/raw/`                | Raw data and procedure documents supplied by the programme                                          |
| `data/processed/`          | Cleaned data produced by each service                                                               |
| `docs/`                    | Shared documents, including the data cleaning rules (`data-rules.md`)                               |
| `tests/integration/`       | End-to-end tests that run against the full running system                                           |
| `docker-compose.yml`       | Starts the whole system with one command                                                            |
| `.github/workflows/ci.yml` | Automatic tests that run on GitHub for every change                                                 |
| `.env.example`             | The names of the private settings, without values                                                   |

## Testing

- **Each service** has its own tests. Run `pytest` inside the service folder.
- **The website** has its own tests. Run `npm test` inside `frontend/`.
- **The full system** has end-to-end tests. With the system running, run `pytest tests/integration -v` from the root folder.
- **GitHub** runs the service and website tests automatically on every pull request and on every change to `main`.

## How we work

1. Pull the latest code before starting: `git checkout main`, then `git pull origin main`.
2. Create your own branch for every piece of work.
3. Commit small and often, with clear messages such as `feat(agent): ...` or `test(platform): ...`.
4. Open a pull request, wait for the automatic tests to pass, and merge with **Rebase and merge**.
5. Work inside your own folder. Ask the owner before changing shared files.
6. Never put passwords or keys in any file that is committed.

## Known limits

- Each laptop runs its own copy of the database; data is not shared between laptops.
- The four demo users share one password. A real system would store a separate, protected password for each person.
- Operations Agent runs are kept in memory and are lost when the agent restarts. The database tables for them are ready.
- There is no single gateway address yet; each service has its own port.

## Team

| Name              | Responsibility                                  |
| ----------------- | ----------------------------------------------- |
| Waleed Murad      | Platform and system structure, Operations Agent |
| Lorenzo Trombetta | Knowledge Assistant                             |
| Diya Madhusudan   | Load Forecasting                                |
| Sreedevi K        | Anomaly Detection                               |
