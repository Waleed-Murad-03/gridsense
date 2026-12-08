import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { ApiError } from "../../../shared/api/client";
import {
  getAnomalies,
  getAnomalyDetail,
  getAnomalyModelInfo,
  getFeedbackStatuses,
  getMeterHistory,
  submitInspectionFeedback,
} from "./anomalyApi";
import type { FeedbackRequest } from "../types";

export const anomalyKeys = {
  lists: () => ["anomaly", "list"] as const,
  list: (feederId: string | null, topK: number, sinceDate: string) =>
    [...anomalyKeys.lists(), feederId, topK, sinceDate] as const,
  detail: (meterId: string | null) => ["anomaly", "detail", meterId] as const,
  modelInfo: () => ["anomaly", "model-info"] as const,
  feedbackStatuses: () => ["anomaly", "feedback-status"] as const,
};

const retry = (failureCount: number, error: unknown) => {
  if (error instanceof ApiError && error.status >= 400 && error.status < 500) {
    return false;
  }
  return failureCount < 2;
};

export function useAnomalies(
  feederId: string | null,
  topK: number,
  sinceDate = "",
  enabled = true,
) {
  return useQuery({
    queryKey: anomalyKeys.list(feederId, topK, sinceDate),
    queryFn: ({ signal }) => getAnomalies(feederId, topK, sinceDate, signal),
    enabled,
    retry,
    staleTime: 30_000,
    refetchOnWindowFocus: false,
  });
}

export function useAnomalyDetail(meterId: string | null) {
  return useQuery({
    queryKey: anomalyKeys.detail(meterId),
    queryFn: ({ signal }) => {
      if (!meterId) throw new Error("A meter ID is required.");
      return getAnomalyDetail(meterId, signal);
    },
    enabled: meterId !== null,
    retry,
    staleTime: 30_000,
    refetchOnWindowFocus: false,
  });
}

export function useAnomalyModelInfo() {
  return useQuery({
    queryKey: anomalyKeys.modelInfo(),
    queryFn: ({ signal }) => getAnomalyModelInfo(signal),
    retry,
    staleTime: 60_000,
    refetchOnWindowFocus: false,
  });
}

export function useMeterHistory(meterId: string) {
  return useQuery({
    queryKey: ["anomaly", "history", meterId],
    queryFn: ({ signal }) => getMeterHistory(meterId, signal),
    retry: false,
    staleTime: 60_000,
    refetchOnWindowFocus: false,
  });
}

export function useFeedbackStatuses(meterIds: string[]) {
  return useQuery({
    queryKey: [...anomalyKeys.feedbackStatuses(), meterIds],
    queryFn: ({ signal }) => getFeedbackStatuses(meterIds, signal),
    enabled: meterIds.length > 0,
    retry: false,
  });
}

export function useSubmitFeedback() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      meterId,
      feedback,
    }: {
      meterId: string;
      feedback: FeedbackRequest;
    }) => submitInspectionFeedback(meterId, feedback),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: anomalyKeys.feedbackStatuses() });
      void queryClient.invalidateQueries({ queryKey: anomalyKeys.lists() });
    },
  });
}
