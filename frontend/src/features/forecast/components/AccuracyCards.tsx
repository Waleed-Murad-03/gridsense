import type { Accuracy, AccuracyWindow } from "../api/types";
import { formatIstDate } from "../lib/time";

export const WINDOW_LABELS: Record<AccuracyWindow, string> = {
  test: "Test period (Jul–Sep 2024)",
  rolling: "Rolling origin (6 cut-offs)",
};

const BASELINE_LABELS: Record<string, string> = {
  ridge: "Ridge regression",
  same_hour_last_week: "Same hour last week",
  same_hour_yesterday: "Same hour yesterday",
};
const BASELINE_ORDER = ["ridge", "same_hour_last_week", "same_hour_yesterday"];

export function isAccuracyWindow(v: string | null): v is AccuracyWindow {
  return v === "test" || v === "rolling";
}

/** Radio group: keyboard-usable (Tab to the group, arrow keys to switch). */
export function WindowToggle({ value, onChange }: { value: AccuracyWindow; onChange: (w: AccuracyWindow) => void }) {
  return (
    <fieldset className="flex flex-wrap items-center gap-2">
      <legend className="sr-only">Accuracy window</legend>
      {(Object.keys(WINDOW_LABELS) as AccuracyWindow[]).map((w) => (
        <label
          key={w}
          className={`cursor-pointer rounded-full border px-3 py-1.5 text-sm font-medium transition has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-esy-green ${
            value === w ? "border-esy-green bg-esy-green-pale text-esy-green-dark" : "border-esy-border bg-white text-esy-charcoal hover:border-esy-green/40"
          }`}
        >
          <input
            type="radio"
            name="accuracy-window"
            value={w}
            checked={value === w}
            onChange={() => onChange(w)}
            className="sr-only"
          />
          {WINDOW_LABELS[w]}
        </label>
      ))}
    </fieldset>
  );
}

function Card({ title, wape, rmse, highlight, footer }: {
  title: string; wape: number; rmse: number; highlight?: boolean; footer?: string;
}) {
  return (
    <div className={`card p-4 ${highlight ? "border-esy-green ring-1 ring-esy-green/40" : ""}`}>
      <h4 className="text-sm font-semibold text-esy-dark">{title}</h4>
      <p className="mt-2 text-3xl font-bold tabular-nums text-esy-dark">
        {wape.toFixed(2)}<span className="ml-1 text-base font-semibold text-esy-text">% WAPE</span>
      </p>
      <p className="mt-1 text-sm tabular-nums text-esy-text">RMSE {rmse.toFixed(2)} kW</p>
      {footer && <p className="mt-2 text-xs font-medium text-esy-text">{footer}</p>}
    </div>
  );
}

/** LSTM against the baselines for one feeder and window. Lower WAPE is better. */
export function AccuracyCards({ accuracy, forecastModelVersion }: { accuracy: Accuracy; forecastModelVersion?: string }) {
  const keys = [...BASELINE_ORDER.filter((k) => k in accuracy.baselines),
    ...Object.keys(accuracy.baselines).filter((k) => !BASELINE_ORDER.includes(k))];
  const period = accuracy.period_start && accuracy.period_end
    ? `${formatIstDate(accuracy.period_start)} – ${formatIstDate(accuracy.period_end)}` : null;
  return (
    <div>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Card title={`LSTM (${accuracy.model_version})`} wape={accuracy.wape} rmse={accuracy.rmse} highlight
              footer="The model behind this screen" />
        {keys.map((k) => {
          const b = accuracy.baselines[k];
          const diff = b.wape - accuracy.wape;
          const footer = diff >= 0
            ? `LSTM is ${diff.toFixed(2)} points better`
            : `LSTM is ${Math.abs(diff).toFixed(2)} points worse`;
          return <Card key={k} title={BASELINE_LABELS[k] ?? k} wape={b.wape} rmse={b.rmse} footer={footer} />;
        })}
      </div>
      <p className="mt-3 text-sm text-esy-text">
        <strong className="text-esy-dark">How to read this:</strong> WAPE is the average error as a share of the load
        (lower is better); outage hours are left out. These scores come from <span className="chip">{accuracy.model_version}</span>,
        scored on days it had never seen{period ? ` (${period}` : ""}{accuracy.hours ? `, ${accuracy.hours.toLocaleString("en-GB")} hours` : ""}{period ? ")" : ""}.
        {forecastModelVersion && forecastModelVersion !== accuracy.model_version && (
          <> The forecast above comes from <span className="chip">{forecastModelVersion}</span>: the same model settings,
            trained on all data, so it cannot be scored on unseen days.</>
        )}
      </p>
    </div>
  );
}
