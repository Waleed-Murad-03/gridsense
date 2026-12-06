import { ReferenceDot, ReferenceLine } from "recharts";

import type { Peak } from "./peak";
import { peakLabel } from "./peak";
import { formatIstHour } from "./time";

const DARK = "var(--color-esy-dark)";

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
