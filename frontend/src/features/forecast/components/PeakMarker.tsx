import { ReferenceDot, ReferenceLine } from "recharts";

import type { Peak } from "../lib/peak";
import { formatIstHour } from "../lib/time";

const DARK = "var(--color-esy-dark)";

export function peakLabel(peak: Peak): string {
  return `Peak ${formatIstHour(peak.target_ts)} IST · ${peak.predicted_kw.toFixed(1)} kW`;
}

/** Chart layers for the peak (pass as children of ForecastChart). Plain elements, not a component,
 *  so Recharts sees them as direct chart children. */
export function peakMarkerLayers(peak: Peak) {
  const hour = formatIstHour(peak.target_ts);
  return [
    <ReferenceLine key="peak-line" x={hour} stroke={DARK} strokeOpacity={0.35} strokeDasharray="2 3" />,
    <ReferenceDot
      key="peak-dot"
      x={hour}
      y={peak.predicted_kw}
      r={6}
      fill={DARK}
      stroke="white"
      strokeWidth={2}
      label={{ value: peakLabel(peak), position: "top", fill: DARK, fontSize: 12, fontWeight: 600 }}
    />,
  ];
}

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
