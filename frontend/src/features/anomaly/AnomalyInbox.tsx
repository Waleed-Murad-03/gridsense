import { useState } from "react";

import "./AnomalyInbox.css";
import { usingDevToken } from "../../shared/api/token";
import {
  useAnomalies,
  useAnomalyDetail,
  useAnomalyModelInfo,
  useFeedbackStatuses,
} from "./api/hooks";
import { AnomalyFilters } from "./components/AnomalyFilters";
import { AnomalyRankingTable } from "./components/AnomalyRankingTable";
import {
  ApiErrorState,
  DegradedState,
  EmptyState,
  LoadingState,
} from "./components/ApiState";
import { MeterDetailPanel } from "./components/MeterDetailPanel";
import type { AnomalyItem } from "./types";

const EMPTY_ITEMS: AnomalyItem[] = [];
const FEEDERS = [
  "F01",
  "F02",
  "F03",
  "F04",
  "F05",
  "F06",
  "F07",
  "F08",
  "F09",
  "F10",
  "F11",
  "F12",
];

function validTopK(value: string) {
  if (!/^\d+$/.test(value)) return false;
  const number = Number(value);
  return Number.isSafeInteger(number) && number >= 1 && number <= 200;
}

function formatScoredAt(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? null
    : new Intl.DateTimeFormat("en-IN", {
        dateStyle: "medium",
        timeStyle: "short",
        timeZone: "Asia/Kolkata",
      }).format(date) + " IST";
}

export function AnomalyInbox() {
  const [feederId, setFeederId] = useState("");
  const [topKInput, setTopKInput] = useState("40");
  const [topK, setTopK] = useState(40);
  const [sinceDate, setSinceDate] = useState("");
  const [selectedMeterId, setSelectedMeterId] = useState<string | null>(null);
  const rankingsQuery = useAnomalies(null, topK, sinceDate);
  const modelInfoQuery = useAnomalyModelInfo();
  const globalItems = rankingsQuery.data?.items ?? EMPTY_ITEMS;
  const feedbackQuery = useFeedbackStatuses(globalItems.map((item) => item.meter_id).sort());
  const feedbackByMeter = new Map(feedbackQuery.data?.items.map((entry) => [entry.meter_id, entry]));
  const missingFeedbackLabel = feedbackQuery.isError
    ? "Status unavailable"
    : feedbackQuery.isPending ? "Loading status…" : "No saved feedback";
  const items = feederId
    ? globalItems.filter((item) => item.feeder_id === feederId)
    : globalItems;
  const feederOptions = FEEDERS;

  const effectiveSelectedMeterId = items.some(
    (item) => item.meter_id === selectedMeterId,
  )
    ? selectedMeterId
    : items[0]?.meter_id ?? null;
  const detailQuery = useAnomalyDetail(effectiveSelectedMeterId);
  const selectedItem = items.find(
    (item) => item.meter_id === effectiveSelectedMeterId,
  );
  const modelVersion =
    rankingsQuery.data?.model_version ??
    items.find((item) => item.model_version)?.model_version ??
    modelInfoQuery.data?.model_version;
  const runId = globalItems.find((item) => item.run_id)?.run_id;
  const scoredAt = globalItems.find((item) => item.scored_at)?.scored_at;

  function changeTopK(value: string) {
    setTopKInput(value);
    if (validTopK(value)) setTopK(Number(value));
  }

  return (
    <main className="anomaly-page">
      <div className="anomaly-shell">
        <header className="anomaly-header">
          <a className="anomaly-back-link" href="/">← GridSense</a>
          <div className="anomaly-heading-row">
            <div>
              <p className="anomaly-eyebrow">Anomaly intelligence</p>
              <h1>Anomaly Inbox</h1>
              <p className="anomaly-subtitle">
                Review ranked picks and random audits, then record inspection outcomes.
              </p>
            </div>
            <div className="anomaly-model-meta" aria-label="Model information">
              <span>Model version {modelVersion ?? (modelInfoQuery.isPending ? "loading…" : "unavailable")}</span>
              {runId && <span>Run {runId}</span>}
              {scoredAt && <span>Scored {formatScoredAt(scoredAt) ?? scoredAt}</span>}
              {!scoredAt && <span>Scoring time unavailable</span>}
              {modelInfoQuery.data?.stub && <span className="anomaly-stub-tag">API stub</span>}
            </div>
          </div>
        </header>

        <section className="anomaly-content">
          {usingDevToken() ? (
            <div className="anomaly-auth-note">
              Development bearer token is configured. Use an operator token for inspection actions.
            </div>
          ) : (
            <div className="anomaly-auth-note">
              No development bearer token is configured. Set <code>VITE_DEV_API_TOKEN</code> in
              <code> frontend/.env.local</code>; protected API requests will return 401 without it.
            </div>
          )}

          <AnomalyFilters
            feeders={feederOptions}
            feederId={feederId}
            onFeederChange={setFeederId}
            topKInput={topKInput}
            onTopKChange={changeTopK}
            topKInvalid={!validTopK(topKInput)}
            sinceDate={sinceDate}
            onSinceDateChange={setSinceDate}
          />
          <div className="anomaly-filter-footer">
            {!validTopK(topKInput) && (
              <span className="anomaly-field-error">Top K must be an integer from 1 to 200.</span>
            )}
            <p className="anomaly-filter-info">
              {topK >= 20
                ? "The global queue reserves up to five places for random audits and fills the rest by rank."
                : "With Top K below 20, the global queue fills every place by rank."}
              The feeder filter narrows the displayed queue.
            </p>
          </div>

          {modelInfoQuery.isError && (
            <DegradedState>
              Model metadata is unavailable. The ranking response may still include a model version or run ID.
            </DegradedState>
          )}

          <section className="anomaly-ranking-panel" aria-labelledby="ranking-title">
            <div className="anomaly-section-title">
              <h2 id="ranking-title">Inspection queue</h2>
              <span>
                {items.length
                  ? feederId
                    ? `${items.length} of ${globalItems.length} picks · ${feederId}`
                    : `${items.length} picks`
                  : null}
              </span>
            </div>
            {rankingsQuery.isPending && (
              <LoadingState label="Loading ranked anomaly scores…" />
            )}
            {rankingsQuery.isError && (
              <ApiErrorState
                error={rankingsQuery.error}
                label="anomaly rankings"
                onRetry={() => void rankingsQuery.refetch()}
              />
            )}
            {rankingsQuery.isSuccess && items.length === 0 && (
              <EmptyState>
                {feederId
                  ? `No ${feederId} meters are in the current inspection queue.`
                  : "No anomaly records were returned for any feeder."}
              </EmptyState>
            )}
            {items.length > 0 && (
              <>
                <AnomalyRankingTable
                  items={items}
                  selectedMeterId={effectiveSelectedMeterId}
                  onSelect={setSelectedMeterId}
                  feedbackByMeter={feedbackByMeter}
                  missingFeedbackLabel={missingFeedbackLabel}
                />
                {feedbackQuery.isError && (
                  <ApiErrorState
                    error={feedbackQuery.error}
                    label="saved inspection outcomes"
                    onRetry={() => void feedbackQuery.refetch()}
                  />
                )}
              </>
            )}
          </section>

          <MeterDetailPanel
            meterId={effectiveSelectedMeterId}
            selectedItem={selectedItem}
            detail={detailQuery.data}
            isLoading={detailQuery.isPending}
            isError={detailQuery.isError}
            error={detailQuery.error}
            onRetry={() => void detailQuery.refetch()}
          />
        </section>
      </div>
    </main>
  );
}
