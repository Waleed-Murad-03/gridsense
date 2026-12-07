const peerSignals: Record<string, string> = {
  mean_kwh: "Average consumption",
  load_factor: "Average use relative to peak use",
  night_day_ratio: "Night-to-day consumption",
  night_day_ratio_weekday: "Weekday night-to-day consumption",
  night_day_ratio_weekend: "Weekend night-to-day consumption",
  zero_share: "Share of near-zero readings",
  zero_streak_max: "Longest near-zero streak",
  silent_days: "Days since the last valid reading",
  step_stat: "Recent consumption versus earlier history",
  week_change: "Change in weekly consumption",
  peer_z: "Average consumption versus similar meters",
  feeder_corr: "Correlation with feeder demand",
  temp_sensitivity: "How consumption changes with temperature",
  energy_balance_gap: "Feeder energy balance gap",
};

export function AnomalyReasonChips({ reasons }: { reasons?: string[] | null }) {
  if (!reasons?.length) return <span className="anomaly-muted">No reasons returned</span>;
  return (
    <ul className="anomaly-reasons" aria-label="Anomaly reasons from peer comparison">
      {reasons.map((reason) => (
        <li key={reason} title={reason}>{peerSignals[reason] ?? reason.replaceAll("_", " ")}</li>
      ))}
    </ul>
  );
}
