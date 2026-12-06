import type { ActualPoint, Point } from "../api/types";
import { formatIstHour } from "./time";

export interface ChartRow {
  hour: string; // India time, HH:MM
  ts: string; // UTC, start of the hour
  forecast_kw: number;
  /** Measured kW; null when the hour has no measurement (drawn as a gap, never as zero). */
  actual_kw: number | null;
  is_outage: boolean;
  is_estimated: boolean;
}

/** One row per forecast hour, with the measured load for the SAME hour (matched on target_ts). */
export function toChartRows(points: readonly Point[], actuals: readonly ActualPoint[] = []): ChartRow[] {
  const byTs = new Map(actuals.map((a) => [Date.parse(a.target_ts), a]));
  return points.map((p) => {
    const a = byTs.get(Date.parse(p.target_ts));
    const kw = a?.actual_kw;
    return {
      hour: formatIstHour(p.target_ts),
      ts: p.target_ts,
      forecast_kw: p.predicted_kw,
      actual_kw: typeof kw === "number" && Number.isFinite(kw) ? kw : null,
      is_outage: a?.is_outage === true,
      is_estimated: a?.is_estimated === true,
    };
  });
}

/** India-time hours that have no measured value. */
export function missingHours(rows: readonly ChartRow[]): string[] {
  return rows.filter((r) => r.actual_kw === null).map((r) => r.hour);
}

/** Runs of consecutive outage hours, as India-time labels (first and last hour of each run). */
export function outageRanges(rows: readonly ChartRow[]): { from: string; to: string }[] {
  const out: { from: string; to: string }[] = [];
  rows.forEach((r, i) => {
    if (!r.is_outage) return;
    if (i > 0 && rows[i - 1].is_outage) out[out.length - 1].to = r.hour;
    else out.push({ from: r.hour, to: r.hour });
  });
  return out;
}

/** A round top for the kW axis, a little above the highest forecast or actual value. */
export function yAxisMax(rows: readonly ChartRow[]): number {
  const top = Math.max(0, ...rows.flatMap((r) => [r.forecast_kw, r.actual_kw ?? 0]).filter(Number.isFinite));
  if (top <= 0) return 10;
  const step = top > 200 ? 50 : top > 100 ? 20 : 10;
  return Math.ceil((top * 1.08) / step) * step;
}
