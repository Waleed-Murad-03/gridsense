export function AnomalyScoreBar({ score }: { score?: number | null }) {
  if (typeof score !== "number" || !Number.isFinite(score)) {
    return <span className="anomaly-muted">Not provided</span>;
  }
  const normalized = Math.min(1, Math.max(0, score));
  return (
    <div className="anomaly-score" aria-label={`Anomaly score ${score.toFixed(2)}`}>
      <span className="anomaly-score-track" aria-hidden="true">
        <span style={{ width: `${normalized * 100}%` }} />
      </span>
      <span className="anomaly-score-value">{score.toFixed(2)}</span>
    </div>
  );
}
