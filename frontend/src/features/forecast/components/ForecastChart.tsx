import type { ReactNode } from "react";
import { Bar, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import type { ActualPoint, Point } from "../api/types";
import { missingHours, outageRanges, toChartRows, yAxisMax } from "../lib/chartRows";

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

const OUTAGE_FILL = "url(#outage-hatch)"; // hatched + shaded, so it does not rely on colour

function OutageHatch({ id, size = 6 }: { id: string; size?: number }) {
  return (
    <pattern id={id} width={size} height={size} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width={size} height={size} fill={DARK} fillOpacity={0.08} />
      <line x1="0" y1="0" x2="0" y2={size} stroke={DARK} strokeOpacity={0.35} strokeWidth={1.5} />
    </pattern>
  );
}

const kw = (v: number | null) => (v === null ? "no measurement" : `${v.toFixed(1)} kW`);

/** 24-hour forecast and measured load in kW against India-time hours. */
export function ForecastChart({ points, actuals, modelVersion, children }: Props) {
  const rows = toChartRows(points, actuals);
  const hasActuals = actuals !== undefined && rows.some((r) => r.actual_kw !== null);
  const missing = actuals !== undefined ? missingHours(rows) : [];
  const outages = outageRanges(rows);
  const yMax = yAxisMax(rows);
  const data = rows.map((r) => ({ ...r, outage_band: r.is_outage ? yMax : null })); // full-height band per outage hour
  return (
    <figure className="m-0">
      <div
        role="img"
        aria-label={`Line chart of the ${rows.length}-hour load forecast (dashed)${hasActuals ? " and the measured load (solid)" : ""} in kilowatts by India-time hour, model ${modelVersion}. The same values are in the table below the chart.`}
        className="h-80 w-full"
      >
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} barCategoryGap={0} margin={{ top: 28, right: 24, bottom: 28, left: 12 }}>
            <defs><OutageHatch id="outage-hatch" /></defs>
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
              domain={[0, yMax]}
              allowDataOverflow
              label={{ value: "Load (kW)", angle: -90, position: "insideLeft", offset: 6, fill: TEXT, fontSize: 12 }}
            />
            <Tooltip
              formatter={(value, name) => [kw(typeof value === "number" ? value : null), name]}
              labelFormatter={(label) => `${String(label)} IST`}
            />
            {outages.length > 0 && (
              <Bar dataKey="outage_band" name="Outage" fill={OUTAGE_FILL} tooltipType="none" isAnimationActive={false} />
            )}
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
          </ComposedChart>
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
          <span className="inline-flex items-center gap-2">
            <svg width="20" height="14" aria-hidden="true">
              <defs><OutageHatch id="outage-hatch-legend" size={5} /></defs>
              <rect width="20" height="14" fill="url(#outage-hatch-legend)" stroke={DARK} strokeOpacity={0.3} />
            </svg>
            Outage (not normal demand){outages.length === 0 && hasActuals && ": none in this window"}
          </span>
        </div>
        {outages.length > 0 && (
          <p>
            Outage {outages.length === 1 ? "hours" : "periods"}: {outages.map((o) => (o.from === o.to ? o.from : `${o.from}–${o.to}`)).join(", ")} IST
            (hatched). The low load there is real, but it is not normal demand.
          </p>
        )}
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
                  {r.is_outage && " (outage)"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
