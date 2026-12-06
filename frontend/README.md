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
