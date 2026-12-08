import { useEffect, useState } from "react";

import "./AnomalyInbox.css";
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
const DEFAULT_TOP_K = 40;
const readingsDateFormat = new Intl.DateTimeFormat("en-IN", { dateStyle: "medium", timeZone: "UTC" });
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

function readInboxFilters() {
  const params = new URLSearchParams(window.location.search);
  const feeder = params.get("feeder") ?? "";
  const topK = params.get("top_k") ?? "";
  const since = params.get("since") ?? "";
  const day = new Date(`${since}T00:00:00Z`);
  return {
    feederId: FEEDERS.includes(feeder) ? feeder : "",
    topK: validTopK(topK) ? Number(topK) : DEFAULT_TOP_K,
    sinceDate: !Number.isNaN(day.getTime()) && day.toISOString().slice(0, 10) === since ? since : "",
  };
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
  const [{ feederId, topK, sinceDate }, setFilters] = useState(readInboxFilters);
  const [topKInput, setTopKInput] = useState(() => String(topK));
  const [selectedMeterId, setSelectedMeterId] = useState<string | null>(null);

  useEffect(() => {
    const url = new URL(window.location.href);
    const filters = { feeder: feederId, top_k: topK === DEFAULT_TOP_K ? "" : String(topK), since: sinceDate };
    for (const [key, value] of Object.entries(filters)) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    if (url.search !== window.location.search) {
      window.history.replaceState(window.history.state, "", url);
    }
  }, [feederId, topK, sinceDate]);

  const rankingsQuery = useAnomalies(null, topK, sinceDate);
  const modelInfoQuery = useAnomalyModelInfo();
  const globalItems = rankingsQuery.data?.items ?? EMPTY_ITEMS;
  const runExcludedByDate = Boolean(sinceDate) && rankingsQuery.isSuccess && globalItems.length === 0;
  const currentRunQuery = useAnomalies(null, 1, "", runExcludedByDate);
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
  const runItems = runExcludedByDate ? currentRunQuery.data?.items ?? EMPTY_ITEMS : globalItems;
  const runId = runItems.find((item) => item.run_id)?.run_id;
  const scoredAt = runItems.find((item) => item.scored_at)?.scored_at;
  const readingsThrough = rankingsQuery.data?.readings_through;

  function changeTopK(value: string) {
    setTopKInput(value);
    if (validTopK(value)) setFilters((current) => ({ ...current, topK: Number(value) }));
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
              {rankingsQuery.isSuccess && (
                <>
                  <span>
                    Readings through {readingsThrough
                      ? <time dateTime={readingsThrough}>{readingsDateFormat.format(new Date(readingsThrough))}</time>
                      : "unavailable"}
                  </span>
                  <span>
                    Scores generated {scoredAt
                      ? <time dateTime={scoredAt}>{formatScoredAt(scoredAt) ?? scoredAt}</time>
                      : runExcludedByDate && currentRunQuery.isPending ? "loading…" : "unavailable"}
                  </span>
                </>
              )}
              {modelInfoQuery.data?.stub && <span className="anomaly-stub-tag">API stub</span>}
            </div>
          </div>
        </header>

        <section className="anomaly-content">
          <AnomalyFilters
            feeders={feederOptions}
            feederId={feederId}
            onFeederChange={(value) => setFilters((current) => ({ ...current, feederId: value }))}
            topKInput={topKInput}
            onTopKChange={changeTopK}
            topKInvalid={!validTopK(topKInput)}
            sinceDate={sinceDate}
            onSinceDateChange={(value) => setFilters((current) => ({ ...current, sinceDate: value }))}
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
                {runExcludedByDate
                  ? `The current ranking has no scores generated on or after ${sinceDate} IST. Clear the date to view the current ranking.`
                  : feederId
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
