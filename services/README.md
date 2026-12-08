# Services

This folder holds the five services that make up GridSense. A service is a small program that does one job and answers requests from the website and from the other services.

| Folder       | Service          | What it does                                                                         | Owner             | Port |
| ------------ | ---------------- | ------------------------------------------------------------------------------------ | ----------------- | ---- |
| `platform/`  | Platform         | Login and roles, monitoring, the shared database loader, the shared service template | Waleed Murad      | 8000 |
| `forecast/`  | Forecast         | Predicts electricity demand for the next 24 hours, for each of the 12 feeders        | Diya Madhusudan   | 8001 |
| `anomaly/`   | Anomaly          | Ranks the meters most worth inspecting, with the reasons                             | Sreedevi K        | 8002 |
| `knowledge/` | Knowledge        | Answers questions from the procedure documents, with sources, or refuses             | Lorenzo Trombetta | 8003 |
| `agent/`     | Operations Agent | Turns customer complaints into action plans that a named person approves             | Waleed Murad      | 8004 |

## What every service has in common

All services follow the same standard, so they look and behave the same way.

| Feature                         | What it means                                                                                     |
| ------------------------------- | ------------------------------------------------------------------------------------------------- |
| Built with FastAPI and Pydantic | The same Python tools, and every request and answer has a checked shape                           |
| `/health`                       | Answers "I am alive"                                                                              |
| `/ready`                        | Answers "I can do my job" (for example, my model is loaded)                                       |
| `/model-info`                   | Says which model or version the service is using                                                  |
| Routes under `/api/v1/`         | All real requests start with this, so a future version can live next to it                        |
| One error format                | Every error looks like `{code, message, request_id}`                                              |
| Request ID                      | Every request carries an `X-Request-ID`, so it can be followed across services                    |
| Login check                     | Every route except health and login needs a valid pass from the Platform, with the right role     |
| Dockerfile                      | Each service runs in its own container, as a normal (non-administrator) user, with a health check |
| Tests                           | Each service has its own tests, including a contract test                                         |

## How services talk to each other

- Each service publishes its interface in `contracts/api/<service>.yaml`. Changes may only add things, never remove them.
- Services share one PostgreSQL database. Who writes and who reads each table is agreed in advance (see `contracts/tables.sql`).
- The Operations Agent uses the Forecast, Anomaly and Knowledge services as tools. If one of them is down, the agent continues and reports what it could not check.

## How passes (tokens) work

1. A person signs in on the website. The Platform checks the password and gives back a signed pass that lasts 60 minutes and states the person's role.
2. The website sends this pass with every request.
3. Each service checks the pass with the shared secret (`JWT_SECRET`). No pass gives error 401. The wrong role gives error 403.

## Running the services

The usual way is to start everything together from the root folder:

```
docker compose up -d --build
```

Each service folder also has its own README explaining how to run and test that service alone.
