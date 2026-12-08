import { apiGet, apiPost } from "../../../shared/api/client";
import type {
  AnomalyDetail,
  AnomalyList,
  FeedbackRequest,
  FeedbackResponse,
  FeedbackStatusList,
  MeterHistory,
  ModelInfo,
} from "../types";

const anomalyBaseUrl = import.meta.env.VITE_ANOMALY_API_BASE_URL ?? "/anomaly-api";

export function getAnomalies(
  feederId: string | null,
  topK: number,
  sinceDate: string,
  signal?: AbortSignal,
): Promise<AnomalyList> {
  const query = new URLSearchParams({ top_k: String(topK), selection: "inspection_queue" });
  if (feederId) query.set("feeder_id", feederId);
  if (sinceDate) query.set("since", `${sinceDate}T00:00:00+05:30`);
  return apiGet<AnomalyList>(`/api/v1/anomalies?${query}`, {
    baseUrl: anomalyBaseUrl,
    signal,
  });
}

export function getAnomalyDetail(
  meterId: string,
  signal?: AbortSignal,
): Promise<AnomalyDetail> {
  return apiGet<AnomalyDetail>(
    `/api/v1/anomalies/${encodeURIComponent(meterId)}`,
    { baseUrl: anomalyBaseUrl, signal },
  );
}

export function getAnomalyModelInfo(signal?: AbortSignal): Promise<ModelInfo> {
  return apiGet<ModelInfo>("/model-info", {
    baseUrl: anomalyBaseUrl,
    signal,
  });
}

export function getMeterHistory(meterId: string, signal?: AbortSignal): Promise<MeterHistory> {
  return apiGet<MeterHistory>(
    `/api/v1/anomalies/${encodeURIComponent(meterId)}/history`,
    { baseUrl: anomalyBaseUrl, signal },
  );
}

export function submitInspectionFeedback(
  meterId: string,
  feedback: FeedbackRequest,
): Promise<FeedbackResponse> {
  return apiPost<FeedbackResponse, FeedbackRequest>(
    `/api/v1/anomalies/${encodeURIComponent(meterId)}/feedback`,
    feedback,
    { baseUrl: anomalyBaseUrl },
  );
}

export function getFeedbackStatuses(meterIds: string[], signal?: AbortSignal): Promise<FeedbackStatusList> {
  const query = new URLSearchParams();
  for (const meterId of meterIds) query.append("meter_ids", meterId);
  return apiGet<FeedbackStatusList>(`/api/v1/anomalies/feedback-status?${query}`, {
    baseUrl: anomalyBaseUrl,
    signal,
  });
}
