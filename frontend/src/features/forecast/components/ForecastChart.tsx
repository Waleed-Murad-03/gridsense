import type { ReactNode } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import type { ActualPoint, Point } from "../api/types";
import { missingHours, toChartRows } from "../lib/chartRows";

// Esyasoft tokens from src/index.css, used as CSS variables (SVG strokes accept them).
const GREEN = "var(--color-esy-green)";
const DARK = "var(--color-esy-dark)";
const GRID = "var(--color-esy-border)";
const TEXT = "var(--color-esy-text)";
export const FORECAST_DASH = "6 4"; // forecast = dashed green; actual = solid dark with dots (not colour alone)

interface Props {
  points: Point[];
  /** Measured load for the same hours; undefined while it is loading or unavailable. */
  actuals?: ActualPoint[];
  modelVersion: string;
  /** Extra chart layers (for example the peak marker). */
  children?: ReactNode;
}

const kw = (v: number | null) => (v === null ? "no measurement" : `${v.toFixed(1)} kW`);

/** 24-hour forecast and measured load in kW against India-time hours. */
export function ForecastChart({ points, actuals, modelVersion, children }: Props) {
  const rows = toChartRows(points, actuals);
  const hasActuals = actuals !== undefined && rows.some((r) => r.actual_kw !== null);
  const missing = actuals !== undefined ? missingHours(rows) : [];
  return (
    <figure className="m-0">
      <div
        role="img"
        aria-label={`Line chart of the ${rows.length}-hour load forecast (dashed)${hasActuals ? " and the measured load (solid)" : ""} in kilowatts by India-time hour, model ${modelVersion}. The same values are in the table below the chart.`}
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
              formatter={(value, name) => [kw(typeof value === "number" ? value : null), name]}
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
            {hasActuals && (
              <Line
                type="monotone"
                dataKey="actual_kw"
                name="Actual (measured)"
                stroke={DARK}
                strokeWidth={2}
                dot={{ r: 2.5, fill: DARK, strokeWidth: 0 }}
                connectNulls={false}
                isAnimationActive={false}
              />
            )}
            {children}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="mt-2 flex flex-col gap-2 text-sm text-esy-text">
        <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
          <span className="inline-flex items-center gap-2">
            <svg width="32" height="10" aria-hidden="true">
              <line x1="0" y1="5" x2="32" y2="5" stroke={GREEN} strokeWidth="2.5" strokeDasharray={FORECAST_DASH} />
            </svg>
            Forecast (dashed) <span className="chip">{modelVersion}</span>
          </span>
          <span className="inline-flex items-center gap-2">
            <svg width="32" height="10" aria-hidden="true">
              <line x1="0" y1="5" x2="32" y2="5" stroke={DARK} strokeWidth="2" opacity={hasActuals ? 1 : 0.35} />
              <circle cx="16" cy="5" r="2.5" fill={DARK} opacity={hasActuals ? 1 : 0.35} />
            </svg>
            {hasActuals ? "Actual load, measured (solid)" : "Actual load (solid): not shown"}
          </span>
        </div>
        {missing.length > 0 && hasActuals && (
          <p>
            No measurement for {missing.length === 1 ? "1 hour" : `${missing.length} hours`} ({missing.join(", ")} IST): left as a gap in the
            solid line, never drawn as zero.
          </p>
        )}
      </figcaption>
      <details className="mt-3 text-sm">
        <summary className="cursor-pointer font-medium text-esy-dark">Show the {rows.length} hourly values as a table</summary>
        <table className="mt-2 w-full max-w-lg text-left">
          <caption className="sr-only">Hourly forecast and measured load in kW, India time</caption>
          <thead>
            <tr className="border-b border-esy-border text-esy-dark">
              <th scope="col" className="py-1 pr-4">Hour (IST)</th>
              <th scope="col" className="py-1 pr-4">Forecast (kW)</th>
              <th scope="col" className="py-1">Actual (kW)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.ts} className="border-b border-esy-border/60">
                <td className="py-1 pr-4">{r.hour}</td>
                <td className="py-1 pr-4 tabular-nums">{r.forecast_kw.toFixed(1)}</td>
                <td className="py-1 tabular-nums">
                  {actuals === undefined ? "not loaded" : r.actual_kw === null ? "missing" : r.actual_kw.toFixed(1)}
                  {r.is_estimated && " (estimated)"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
