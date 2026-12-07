import type { AnomalyItem, InspectionOutcome } from "../types";
import { AnomalyReasonChips } from "./AnomalyReasonChips";
import { AnomalyScoreBar } from "./AnomalyScoreBar";

export interface SessionFeedback {
  outcome: InspectionOutcome;
  labelId?: string;
}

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
  feedbackByMeter: Record<string, SessionFeedback>;
}

export function AnomalyRankingTable({
  items,
  selectedMeterId,
  onSelect,
  feedbackByMeter,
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
            <th scope="col">Status</th>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => {
            const feedback = feedbackByMeter[item.meter_id];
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
                    <span className="anomaly-status is-recorded">
                      {OUTCOME_LABELS[feedback.outcome]}
                    </span>
                  ) : (
                    <span className="anomaly-status is-unknown" title="The API has no feedback-read endpoint.">
                      No feedback in this session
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
