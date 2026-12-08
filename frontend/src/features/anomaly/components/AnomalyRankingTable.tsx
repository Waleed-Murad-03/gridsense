import type { AnomalyItem, FeedbackStatus, InspectionOutcome } from "../types";
import { AnomalyReasonChips } from "./AnomalyReasonChips";
import { AnomalyScoreBar } from "./AnomalyScoreBar";

const OUTCOME_LABELS: Record<InspectionOutcome, string> = {
  confirmed: "Confirmed",
  false_positive: "False positive",
  no_issue: "No issue",
  access_denied: "Access denied",
};

interface Props {
  items: AnomalyItem[];
  selectedMeterId: string | null;
  onSelect: (meterId: string) => void;
  feedbackByMeter: ReadonlyMap<string, FeedbackStatus>;
  missingFeedbackLabel: string;
}

export function AnomalyRankingTable({
  items,
  selectedMeterId,
  onSelect,
  feedbackByMeter,
  missingFeedbackLabel,
}: Props) {
  return (
    <div className="anomaly-table-wrap">
      <table className="anomaly-table">
        <caption className="anomaly-visually-hidden">Inspection queue</caption>
        <thead>
          <tr>
            <th scope="col">Rank</th>
            <th scope="col">Meter</th>
            <th scope="col">Selection</th>
            <th scope="col">Category</th>
            <th scope="col">Score</th>
            <th scope="col">Peer signals</th>
            <th scope="col">Latest inspection</th>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => {
            const feedback = feedbackByMeter.get(item.meter_id);
            const selected = item.meter_id === selectedMeterId;
            return (
              <tr
                key={item.meter_id}
                className={selected ? "anomaly-table-row is-selected" : "anomaly-table-row"}
              >
                <td className="anomaly-rank">{item.rank ?? "—"}</td>
                <td>
                  <button
                    className="anomaly-meter-select"
                    type="button"
                    aria-pressed={selected}
                    onClick={() => onSelect(item.meter_id)}
                  >
                    {item.meter_id}
                  </button>
                </td>
                <td>
                  {item.selection_method === "random_exploration" ? "Random audit"
                    : item.selection_method === "top_ranked" ? "Ranked pick" : "—"}
                </td>
                <td>{item.category ?? <span className="anomaly-muted">—</span>}</td>
                <td><AnomalyScoreBar score={item.score} /></td>
                <td><AnomalyReasonChips reasons={item.reasons} /></td>
                <td>
                  {feedback ? (
                    <span className="anomaly-status is-recorded" title={feedback.inspected_on ?? undefined}>
                      {OUTCOME_LABELS[feedback.outcome]}
                    </span>
                  ) : (
                    <span className="anomaly-status is-unknown">
                      {missingFeedbackLabel}
                    </span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
