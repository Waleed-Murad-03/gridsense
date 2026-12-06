import type { Peak } from "../lib/peak";
import { formatIstHour } from "../lib/time";

/** The same information as text, for everyone (and screen readers). */
export function PeakSummary({ peak, modelVersion }: { peak: Peak | null; modelVersion: string }) {
  if (!peak) return <p className="text-sm text-esy-text">No peak: the forecast has no values.</p>;
  return (
    <p className="text-sm text-esy-text">
      <span className="font-semibold text-esy-dark">
        Forecast peak: {peak.predicted_kw.toFixed(1)} kW at {formatIstHour(peak.target_ts)} IST
      </span>{" "}
      <span className="chip ml-1">{modelVersion}</span>
    </p>
  );
}
