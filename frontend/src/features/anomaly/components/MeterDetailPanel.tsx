import type { AnomalyDetail, AnomalyItem } from "../types";
import { ApiErrorState, DegradedState, LoadingState } from "./ApiState";
import { ConsumptionHistoryChart } from "./ConsumptionHistoryChart";
import { InspectionActions } from "./InspectionActions";
import type { SessionFeedback } from "./AnomalyRankingTable";

function formatFeatureName(name: string) {
  return name.replaceAll("_", " ");
}

function formatFeatureValue(value: number | boolean | null) {
  if (value === null) return "Unavailable";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  return Number.isInteger(value) ? String(value) : value.toFixed(3);
}

export function MeterDetailPanel({
  meterId,
  selectedItem,
  detail,
  isLoading,
  isError,
  error,
  onRetry,
  onFeedbackRecorded,
}: {
  meterId: string | null;
  selectedItem?: AnomalyItem;
  detail?: AnomalyDetail;
  isLoading: boolean;
  isError: boolean;
  error: unknown;
  onRetry: () => void;
  onFeedbackRecorded: (meterId: string, value: SessionFeedback) => void;
}) {
  if (!meterId) {
    return (
      <section className="anomaly-detail-panel" aria-label="Meter detail">
        <DegradedState>Select a ranked meter to view its available details.</DegradedState>
      </section>
    );
  }

  return (
    <section className="anomaly-detail-panel" aria-label={`Detail for ${meterId}`}>
      {isLoading && <LoadingState label={`Loading detail for ${meterId}…`} />}
      {isError && (
        <ApiErrorState
          error={error}
          label={`detail for ${meterId}`}
          onRetry={onRetry}
        />
      )}
      {detail && (
        <>
          <div className="anomaly-detail-heading">
            <div>
              <p className="anomaly-eyebrow">Selected meter</p>
              <h2>
                {detail.meter_id} · {detail.category ?? "Category unavailable"} ·{" "}
                {detail.feeder_id ?? "Feeder unavailable"}
              </h2>
            </div>
            <div className="anomaly-detail-score">
              <span>Score</span>
              <strong>
                {(detail.score ?? selectedItem?.score) != null
                  ? (detail.score ?? selectedItem?.score)?.toFixed(2)
                  : "Not provided"}
              </strong>
              {(detail.rank ?? selectedItem?.rank) != null && (
                <span>Rank {(detail.rank ?? selectedItem?.rank)}</span>
              )}
            </div>
          </div>

          <div className="anomaly-feature-list">
            {detail.sanctioned_kw != null && (
              <div>
                <dt>Sanctioned load</dt>
                <dd>{detail.sanctioned_kw} kW</dd>
              </div>
            )}
            {Object.entries(detail.features ?? {}).map(([name, value]) => (
              <div key={name}>
                <dt>{formatFeatureName(name)}</dt>
                <dd>{formatFeatureValue(value)}</dd>
              </div>
            ))}
          </div>
          {!detail.features && (
            <p className="anomaly-detail-hint">
              The API did not return additional feature values for this meter.
            </p>
          )}

          <div className="anomaly-detail-chart">
            <h3>Daily consumption and peer range</h3>
            <ConsumptionHistoryChart meterId={meterId} />
          </div>

          <InspectionActions
            key={meterId}
            meterId={meterId}
            onRecorded={(outcome, result) =>
              onFeedbackRecorded(meterId, {
                outcome,
                labelId: result.label_id ?? result.inspection_id,
              })
            }
          />
        </>
      )}
    </section>
  );
}
