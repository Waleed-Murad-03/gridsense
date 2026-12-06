import type { ChartRow } from "./chartRows";

export interface HourMiss {
  hour: string; // India time
  ts: string; // UTC
  forecast_kw: number;
  actual_kw: number;
  /** forecast minus actual: positive = forecast too high, negative = too low. */
  diff_kw: number;
}

export interface DayError {
  /** Hours used: have a measured value and are not outage hours. */
  hours: number;
  excludedMissing: number;
  excludedOutage: number;
  /** Percent: sum |forecast - actual| / sum actual. Null when nothing can be compared. */
  wape: number | null;
  /** The hour with the largest |forecast - actual| (earliest on a tie). */
  biggestMiss: HourMiss | null;
}

/** How far off the forecast was on this one day. Missing hours and outage hours are left out:
 *  a missing hour has nothing to compare, and outage load is real but not normal demand. */
export function computeDayError(rows: readonly ChartRow[]): DayError {
  let excludedMissing = 0;
  let excludedOutage = 0;
  let absError = 0;
  let actualSum = 0;
  let biggestMiss: HourMiss | null = null;
  const used: HourMiss[] = [];
  for (const r of rows) {
    if (r.actual_kw === null) { excludedMissing++; continue; }
    if (r.is_outage) { excludedOutage++; continue; }
    if (!Number.isFinite(r.forecast_kw)) continue;
    const miss = { hour: r.hour, ts: r.ts, forecast_kw: r.forecast_kw, actual_kw: r.actual_kw, diff_kw: r.forecast_kw - r.actual_kw };
    used.push(miss);
    absError += Math.abs(miss.diff_kw);
    actualSum += r.actual_kw;
    if (biggestMiss === null || Math.abs(miss.diff_kw) > Math.abs(biggestMiss.diff_kw)) biggestMiss = miss;
  }
  return {
    hours: used.length,
    excludedMissing,
    excludedOutage,
    wape: used.length > 0 && actualSum > 0 ? (absError / actualSum) * 100 : null,
    biggestMiss,
  };
}
