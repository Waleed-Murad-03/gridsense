# GridSense

Our team's capstone: one control-room system for an electricity company, built in five parts.

| Folder | Module | Owner |
|---|---|---|
| `services/platform/` | Platform and MLOps | Waleed |
| `services/agent/` | Operations Agent | Waleed |
| `services/knowledge/` | Knowledge assistant (RAG) | Lorenzo |
| `services/forecast/` | Load forecasting (DL) | Diya |
| `services/anomaly/` | Anomaly detection (ML) | Sreedevi |
| `frontend/` | The shared React website | Everyone |
| `data/` | All data files (raw data from the trainers is in `data/raw/`) | Everyone |

## How we work

1. **Stay in your own folder.** It's your playground: organise it however you like.
2. **Data goes in `data/`** at the root, never inside your own folder.
3. **Your own branch → pull request → `main`.** Never push straight to `main`.
4. **Pull before you start:** run `git pull origin main` every time you begin working.
5. **Commit small and often**, with clear messages. Our commit history is part of our grade.
6. **No passwords or API keys** in any file, ever. Use a `.env` file (Git ignores it).
7. **Shared files** (this README, `.gitignore`, the frontend setup): ask Waleed before changing them.

## Running the frontend

    cd frontend
    npm install
    npm run dev

Then open http://localhost:5173. The colour theme and ready-made styles are explained in `frontend/README.md`.
