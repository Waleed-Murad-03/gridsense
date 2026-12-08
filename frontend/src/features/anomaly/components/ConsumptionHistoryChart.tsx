import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { useMeterHistory } from "../api/hooks";
import { ApiErrorState, DegradedState, EmptyState, LoadingState } from "./ApiState";

function formatKwh(value: number | null) {
  return value === null ? "Unavailable" : `${value.toFixed(2)} kWh`;
}

export function ConsumptionHistoryChart({ meterId }: { meterId: string }) {
  const history = useMeterHistory(meterId);
  if (history.isPending) {
    return <LoadingState label="Loading daily consumption and peer range…" />;
  }
  if (history.isError) {
    return (
      <ApiErrorState
        error={history.error}
        label="daily consumption and peer range"
        onRetry={() => void history.refetch()}
      />
    );
  }
  if (!history.data.days.length) {
    return <EmptyState>No historical readings are available for this meter.</EmptyState>;
  }

  const rows = history.data.days.map((point) => ({
    ...point,
    peerRange: point.peer_lower_kwh === null || point.peer_upper_kwh === null
      ? null
      : [point.peer_lower_kwh, point.peer_upper_kwh] as [number, number],
  }));
  const hasConsumption = rows.some((point) => point.consumption_kwh !== null);
  const hasPeerRange = rows.some((point) => point.peerRange !== null);
  const hasMissingPeerRange = rows.some((point) => point.peerRange === null);
  const pointsByDay = new Map(rows.map((point) => [point.day, point]));

  return (
    <>
      {!hasConsumption && (
        <DegradedState>No dates have 24 valid readings for this meter.</DegradedState>
      )}
      {!hasPeerRange && (
        <DegradedState>Too few valid peers to show a range on any date.</DegradedState>
      )}
      {(hasConsumption || hasPeerRange) && (
        <figure className="anomaly-chart">
          <div role="img" aria-label="Daily meter consumption and peer range">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={rows} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
                <CartesianGrid stroke="var(--color-esy-border)" strokeDasharray="2 4" vertical={false} />
                <XAxis dataKey="day" minTickGap={24} tick={{ fill: "var(--color-esy-text)", fontSize: 11 }} />
                <YAxis
                  tick={{ fill: "var(--color-esy-text)", fontSize: 11 }}
                  width={54}
                  label={{
                    value: "kWh/day",
                    angle: -90,
                    position: "insideLeft",
                    fill: "var(--color-esy-text)",
                    fontSize: 11,
                  }}
                />
                <Tooltip
                  filterNull={false}
                  content={({ active, label }) => {
                    const point = pointsByDay.get(String(label));
                    if (!active || !point) return null;
                    return (
                      <div className="anomaly-history-tooltip">
                        <strong>{point.day} IST</strong>
                        <div>This meter: {formatKwh(point.consumption_kwh)}</div>
                        <div>
                          Peer range: {point.peerRange
                            ? point.peerRange.map(formatKwh).join(" – ")
                            : "Too few valid peers"}
                        </div>
                        <div>Valid peers: {point.peer_count}</div>
                      </div>
                    );
                  }}
                />
                <Area
                  dataKey="peerRange"
                  stroke="var(--color-esy-green)"
                  fill="var(--color-esy-green)"
                  fillOpacity={0.18}
                  connectNulls={false}
                  isAnimationActive={false}
                />
                {rows.map((point, index) => (
                  point.peerRange && !rows[index - 1]?.peerRange && !rows[index + 1]?.peerRange
                    ? (
                      <ReferenceLine
                        key={point.day}
                        segment={[
                          { x: point.day, y: point.peerRange[0] },
                          { x: point.day, y: point.peerRange[1] },
                        ]}
                        stroke="var(--color-esy-green)"
                        strokeWidth={3}
                      />
                    )
                    : null
                ))}
                <Line
                  dataKey="consumption_kwh"
                  stroke="var(--color-esy-dark)"
                  strokeWidth={2}
                  dot={{ r: 1.5, fill: "var(--color-esy-dark)", strokeWidth: 0 }}
                  connectNulls={false}
                  isAnimationActive={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <figcaption className="anomaly-chart-legend">
            {hasConsumption && <span><i className="anomaly-legend-meter" />This meter</span>}
            {hasPeerRange && <span><i className="anomaly-legend-peers" />Peer range (25th–75th percentile)</span>}
            <span>Dates are in IST. Gaps indicate unavailable values.</span>
            {hasPeerRange && hasMissingPeerRange && <span>Some dates have too few valid peers.</span>}
          </figcaption>
        </figure>
      )}
    </>
  );
}
