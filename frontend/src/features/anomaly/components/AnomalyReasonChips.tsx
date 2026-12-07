export function AnomalyReasonChips({ reasons }: { reasons?: string[] | null }) {
  if (!reasons?.length) return <span className="anomaly-muted">No reasons returned</span>;
  return (
    <ul className="anomaly-reasons" aria-label="Anomaly reasons">
      {reasons.map((reason) => (
        <li key={reason}>{reason.replaceAll("_", " ")}</li>
      ))}
    </ul>
  );
}
