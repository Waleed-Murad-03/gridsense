import type { ReactNode } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import type { Point } from "../api/types";
import { formatIstHour } from "../lib/time";

// Esyasoft tokens from src/index.css, used as CSS variables (SVG strokes accept them).
const GREEN = "var(--color-esy-green)";
const GRID = "var(--color-esy-border)";
const TEXT = "var(--color-esy-text)";
export const FORECAST_DASH = "6 4"; // forecast = dashed (actual load, when available, will be solid)

interface Props {
  points: Point[];
  modelVersion: string;
  /** Extra chart layers (for example the peak marker). */
  children?: ReactNode;
}

export interface ChartRow {
  hour: string;
  ts: string;
  forecast_kw: number;
}

export function toChartRows(points: Point[]): ChartRow[] {
  return points.map((p) => ({ hour: formatIstHour(p.target_ts), ts: p.target_ts, forecast_kw: p.predicted_kw }));
}

/** 24-hour forecast in kW against India-time hours. */
export function ForecastChart({ points, modelVersion, children }: Props) {
  const rows = toChartRows(points);
  return (
    <figure className="m-0">
      <div
        role="img"
        aria-label={`Line chart of the ${rows.length}-hour load forecast in kilowatts by India-time hour, model ${modelVersion}. The same values are in the table below the chart.`}
        className="h-80 w-full"
      >
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={{ top: 28, right: 24, bottom: 28, left: 12 }}>
            <CartesianGrid stroke={GRID} strokeDasharray="2 4" vertical={false} />
            <XAxis
              dataKey="hour"
              interval={2}
              tick={{ fill: TEXT, fontSize: 12 }}
              stroke={GRID}
              label={{ value: "Hour (India time, IST)", position: "insideBottom", offset: -18, fill: TEXT, fontSize: 12 }}
            />
            <YAxis
              tick={{ fill: TEXT, fontSize: 12 }}
              stroke={GRID}
              width={56}
              domain={[0, "auto"]}
              label={{ value: "Load (kW)", angle: -90, position: "insideLeft", offset: 6, fill: TEXT, fontSize: 12 }}
            />
            <Tooltip
              formatter={(value) => [`${Number(value).toFixed(1)} kW`, `Forecast (${modelVersion})`]}
              labelFormatter={(label) => `${String(label)} IST`}
            />
            <Line
              type="monotone"
              dataKey="forecast_kw"
              name={`Forecast (${modelVersion})`}
              stroke={GREEN}
              strokeWidth={2.5}
              strokeDasharray={FORECAST_DASH}
              dot={false}
              isAnimationActive={false}
            />
            {children}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="mt-2 flex flex-wrap items-center gap-x-6 gap-y-2 text-sm text-esy-text">
        <span className="inline-flex items-center gap-2">
          <svg width="32" height="10" aria-hidden="true">
            <line x1="0" y1="5" x2="32" y2="5" stroke={GREEN} strokeWidth="2.5" strokeDasharray={FORECAST_DASH} />
          </svg>
          Forecast <span className="chip">{modelVersion}</span>
        </span>
        <span className="inline-flex items-center gap-2">
          <svg width="32" height="10" aria-hidden="true">
            <line x1="0" y1="5" x2="32" y2="5" stroke={TEXT} strokeWidth="2.5" opacity="0.35" />
          </svg>
          Actual load (solid): not available from the API yet
        </span>
      </figcaption>
      <details className="mt-3 text-sm">
        <summary className="cursor-pointer font-medium text-esy-dark">Show the {rows.length} hourly values as a table</summary>
        <table className="mt-2 w-full max-w-md text-left">
          <caption className="sr-only">Hourly forecast in kW, India time</caption>
          <thead>
            <tr className="border-b border-esy-border text-esy-dark">
              <th scope="col" className="py-1 pr-4">Hour (IST)</th>
              <th scope="col" className="py-1">Forecast (kW)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.ts} className="border-b border-esy-border/60">
                <td className="py-1 pr-4">{r.hour}</td>
                <td className="py-1 tabular-nums">{r.forecast_kw.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
