import type { ReactNode } from "react";

import { useAccuracy, useActuals, useForecast, useForecastSummary } from "./api/hooks";
import { usingDevToken } from "./api/token";
import type { AccuracyWindow, ActualPoint } from "./api/types";
import { AccuracyCards, WindowToggle } from "./components/AccuracyCards";
import { FeederSelector } from "./components/FeederSelector";
import { ForecastChart } from "./components/ForecastChart";
import { PeakSummary } from "./components/PeakMarker";
import { DegradedNotice, EmptyState, ErrorState, LoadingState } from "./components/QueryState";
import { SummaryStrip } from "./components/SummaryStrip";
import { DayErrorCard } from "./components/DayErrorCard";
import { toChartRows } from "./lib/chartRows";
import { computeDayError } from "./lib/dayError";
import { canRetry } from "./lib/errors";
import { DEFAULT_FEEDER, isFeeder } from "./lib/feeders";
import { findPeak } from "./lib/peak";
import { peakMarkerLayers } from "./lib/peakLayers";
import { formatIstDateTime } from "./lib/time";
import { useUrlParam } from "./lib/urlState";
import { WINDOW_LABELS, isAccuracyWindow } from "./lib/window";

function Section({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) {
  const id = `section-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
  return (
    <section aria-labelledby={id} className="card p-5 sm:p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h2 id={id} className="text-xl font-semibold">{title}</h2>
        {aside}
      </div>
      {children}
    </section>
  );
}

type ActualsQuery = ReturnType<typeof useActuals>;

/** What happened to the actual load. The forecast is always shown; only this part reports problems. */
function ActualsStatus({ feeder, query, aligned, points, modelVersion, forecastPoints }: {
  feeder: string; query: ActualsQuery; aligned: boolean; points?: ActualPoint[];
  modelVersion: string; forecastPoints: Parameters<typeof toChartRows>[0];
}) {
  if (query.isPending) return <LoadingState label={`Loading the actual load for ${feeder}… (the forecast above is already shown)`} />;
  if (query.isError) {
    return (
      <ErrorState
        error={query.error}
        what={`the actual load for ${feeder}`}
        title={`Actual load unavailable for ${feeder}: the forecast is still shown.`}
        onRetry={canRetry(query.error) ? () => void query.refetch() : undefined}
      />
    );
  }
  if (!aligned) {
    return <DegradedNotice title="Actual load not shown: it covers different hours from the forecast.">Reload the page; if it stays, report it.</DegradedNotice>;
  }
  if (!points || !points.some((p) => p.actual_kw !== null)) {
    return <EmptyState>No measured load for these hours yet (they may not have happened), so the forecast is shown alone.</EmptyState>;
  }
  return <DayErrorCard error={computeDayError(toChartRows(forecastPoints, points))} modelVersion={modelVersion} />;
}

function ForecastPanel({ feeder }: { feeder: string }) {
  const q = useForecast(feeder);
  const actuals = useActuals(feeder); // separate request: the forecast never waits for it
  if (q.isPending) return <LoadingState label={`Loading the forecast for ${feeder}…`} />;
  if (q.isError) return <ErrorState error={q.error} what={`the forecast for ${feeder}`} onRetry={canRetry(q.error) ? () => void q.refetch() : undefined} />;
  const { points, model_version: version, as_of: asOf } = q.data;
  if (points.length === 0) return <EmptyState>The service returned no forecast hours for {feeder}.</EmptyState>;
  const peak = findPeak(points);
  const aligned = !actuals.data || !asOf || Date.parse(actuals.data.as_of) === Date.parse(asOf); // same first hour
  const actualPoints = aligned ? actuals.data?.points : undefined;
  return (
    <div className="flex flex-col gap-3">
      <PeakSummary peak={peak} modelVersion={version} />
      {asOf && <p className="text-xs text-esy-text">Forecast made at {formatIstDateTime(asOf)} for the next {points.length} hours.</p>}
      {points.length < 24 && <DegradedNotice title={`Only ${points.length} of 24 hours were returned.`} />}
      <ForecastChart points={points} actuals={actualPoints} modelVersion={version}>{peak ? peakMarkerLayers(peak) : null}</ForecastChart>
      <ActualsStatus feeder={feeder} query={actuals} aligned={aligned} points={actualPoints} modelVersion={version} forecastPoints={points} />
    </div>
  );
}

function SummaryPanel({ feeder, onSelect }: { feeder: string; onSelect: (f: string) => void }) {
  const q = useForecastSummary();
  if (q.isPending) return <LoadingState label="Loading tomorrow's summary…" />;
  if (q.isError) return <ErrorState error={q.error} what="tomorrow's summary" onRetry={canRetry(q.error) ? () => void q.refetch() : undefined} />;
  if (q.data.items.length === 0) return <EmptyState>No feeder has a forecast for tomorrow.</EmptyState>;
  return <SummaryStrip summary={q.data} selected={feeder} onSelect={onSelect} />;
}

function AccuracyPanel({ feeder, window, forecastModel }: { feeder: string; window: AccuracyWindow; forecastModel?: string }) {
  const q = useAccuracy(feeder, window);
  if (q.isPending) return <LoadingState label={`Loading accuracy for ${feeder}…`} />;
  if (q.isError) return <ErrorState error={q.error} what={`accuracy for ${feeder}`} onRetry={canRetry(q.error) ? () => void q.refetch() : undefined} />;
  if (Object.keys(q.data.baselines).length === 0) {
    return <DegradedNotice title="No baselines were returned, so the LSTM cannot be compared." />;
  }
  return <AccuracyCards accuracy={q.data} forecastModelVersion={forecastModel} />;
}

export function ForecastExplorer() {
  const [feeder, setFeeder] = useUrlParam<string>("feeder", DEFAULT_FEEDER, isFeeder);
  const [accWindow, setAccWindow] = useUrlParam<AccuracyWindow>("window", "test", isAccuracyWindow);
  const forecast = useForecast(feeder); // shared with ForecastPanel through the query cache (one request)

  return (
    <div className="min-h-screen">
      <header className="bg-esy-dark grid-motif">
        <div className="container-page py-10">
          <a href="/" className="text-sm text-white/80 hover:text-white">← GridSense</a>
          <p className="eyebrow mt-4">Load forecasting</p>
          <h1 className="mt-2 text-4xl font-bold text-white">Forecast Explorer</h1>
          <p className="mt-3 max-w-2xl text-white/80">
            Next-day hourly load forecast for each feeder, its peak, and how accurate the model has been. All times are India time (IST).
          </p>
        </div>
      </header>

      <main className="container-page flex flex-col gap-6 py-8">
        {usingDevToken() ? (
          <DegradedNotice title="Development sign-in">
            Using the development token from <code>VITE_FORECAST_DEV_TOKEN</code>. The real Platform login is not built yet.
          </DegradedNotice>
        ) : (
          <DegradedNotice title="No sign-in token configured">
            Set <code>VITE_FORECAST_DEV_TOKEN</code> in <code>frontend/.env.local</code> and restart the dev server. Until then the service answers 401.
          </DegradedNotice>
        )}

        <div className="flex flex-wrap items-end gap-4">
          <FeederSelector value={feeder} onChange={setFeeder} />
        </div>

        <Section title={`24-hour forecast · ${feeder}`}>
          <ForecastPanel feeder={feeder} />
        </Section>

        <Section title="Tomorrow at a glance">
          <SummaryPanel feeder={feeder} onSelect={setFeeder} />
        </Section>

        <Section title={`How accurate is it? · ${feeder}`} aside={<WindowToggle value={accWindow} onChange={setAccWindow} />}>
          <p className="sr-only" aria-live="polite">Showing {WINDOW_LABELS[accWindow]}</p>
          <AccuracyPanel feeder={feeder} window={accWindow} forecastModel={forecast.data?.model_version} />
        </Section>
      </main>
    </div>
  );
}
