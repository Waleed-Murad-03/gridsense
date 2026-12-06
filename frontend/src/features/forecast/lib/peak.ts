import type { Point } from "../api/types";
import { formatIstHour } from "./time";

export interface Peak {
  index: number;
  target_ts: string;
  predicted_kw: number;
}

/** The hour with the highest forecast. Ignores missing/non-finite values; on a tie the EARLIEST hour wins.
 *  Returns null when there is nothing to choose from. */
export function findPeak(points: readonly Point[]): Peak | null {
  let best: Peak | null = null;
  for (let index = 0; index < points.length; index++) {
    const p = points[index];
    if (!Number.isFinite(p.predicted_kw)) continue;
    if (best === null || p.predicted_kw > best.predicted_kw) {
      best = { index, target_ts: p.target_ts, predicted_kw: p.predicted_kw };
    }
  }
  return best;
}

export function peakLabel(peak: Peak): string {
  return `Forecast peak ${formatIstHour(peak.target_ts)} IST · ${peak.predicted_kw.toFixed(1)} kW`;
}
