# Frontend

The one React website for the whole team: React, TypeScript, Vite and Tailwind CSS.

## Run it

    cd frontend
    npm install
    npm run dev

Then open http://localhost:5173

## Our theme

We use the Esyasoft colours, defined once in `src/index.css`. Use these Tailwind classes instead of picking your own colours:

| Use | Class |
|---|---|
| Brand green (buttons, highlights) | `bg-esy-green`, `text-esy-green` |
| Dark headings / dark sections | `text-esy-dark`, `bg-esy-dark` |
| Body text / muted text | `text-esy-text`, `text-esy-muted` |
| Page background / borders | `bg-esy-background`, `border-esy-border` |

Ready-made styles: `card`, `btn-primary`, `btn-secondary`, `chip`, `eyebrow`, `container-page`.

## Where your screen goes

Put your screen inside `src/features/<your-folder>/`, for example `src/features/forecast/`.

The folders are: `platform`, `agent`, `knowledge`, `forecast`, `anomaly`.

## Anomaly Inbox

The inbox is available at <http://localhost:5173/anomalies>. Start the anomaly
API on port 8002, then start Vite from `frontend`. The Vite development proxy
forwards `/anomaly-api/*` to `http://127.0.0.1:8002`; set `ANOMALY_API_URL` in
the shell before starting Vite to use a different backend address.

Copy `.env.example` to `.env.local` and set `VITE_DEV_API_TOKEN` to a valid
operator bearer token from the Platform service. For local token generation
and signing-secret setup, follow the Anomaly API instructions in
`services/anomaly/README.md`. The older `VITE_FORECAST_DEV_TOKEN` remains
supported for the Forecast Explorer.

The Inbox shows the global inspection queue. For capacity below 20, it fills
every place by rank. At capacity 20 or above, it reserves up to five random
audit picks and fills the remaining places by rank.
Audit picks retain their original ranks and remain stable for the score run
and capacity. The feeder filter narrows the displayed queue.

The “Scored since” filter sends midnight on the selected IST date and requires
`scored_at` in the score output. The Selected Meter chart fetches
`/api/v1/anomalies/{meter_id}/history` through the Vite proxy. It shows complete
daily totals in kWh and the same-category 25th–75th percentile band. Gaps mark
incomplete readings or dates with fewer than five valid peers. Hover over a
date to see its valid peer count. See the
[Anomaly API README](../services/anomaly/README.md#daily-consumption-history)
for data coverage, regeneration and API setup. The status column reflects
feedback submitted in the current browser session.
