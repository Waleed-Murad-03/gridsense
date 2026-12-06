// TanStack Query hooks: server data lives in the query cache, keyed by what was asked for.
import { useQuery } from "@tanstack/react-query";

import { ApiError, apiGet } from "./client";
import type { Accuracy, AccuracyWindow, Actuals, FeederId, Forecast, ForecastSummary } from "./types";

export const forecastKeys = {
  forecast: (feeder: FeederId) => ["forecast", "feeder", feeder] as const,
  actuals: (feeder: FeederId) => ["forecast", "actuals", feeder] as const,
  summary: () => ["forecast", "summary"] as const,
  accuracy: (feeder: FeederId, window: AccuracyWindow) => ["forecast", "accuracy", feeder, window] as const,
};

/** Retry only problems that may go away (network, 5xx); never 401/403/404/422. */
export function shouldRetry(failureCount: number, error: unknown): boolean {
  if (error instanceof ApiError && error.status >= 400 && error.status < 500) return false;
  return failureCount < 2;
}

const common = { retry: shouldRetry, staleTime: 5 * 60_000 };

export function useForecast(feeder: FeederId) {
  return useQuery({
    queryKey: forecastKeys.forecast(feeder),
    queryFn: ({ signal }) => apiGet<Forecast>(`/api/v1/forecast/${encodeURIComponent(feeder)}?horizon=24`, { signal }),
    ...common,
  });
}

export function useForecastSummary() {
  return useQuery({
    queryKey: forecastKeys.summary(),
    queryFn: ({ signal }) => apiGet<ForecastSummary>("/api/v1/forecast/summary", { signal }),
    ...common,
  });
}

export function useAccuracy(feeder: FeederId, window: AccuracyWindow) {
  return useQuery({
    queryKey: forecastKeys.accuracy(feeder, window),
    queryFn: ({ signal }) =>
      apiGet<Accuracy>(`/api/v1/forecast/${encodeURIComponent(feeder)}/accuracy?window=${window}`, { signal }),
    ...common,
  });
}

/** Measured load for the same 24 hours as useForecast (the service starts both at as_of). */
export function useActuals(feeder: FeederId) {
  return useQuery({
    queryKey: forecastKeys.actuals(feeder),
    queryFn: ({ signal }) =>
      apiGet<Actuals>(`/api/v1/forecast/${encodeURIComponent(feeder)}/actuals?horizon=24`, { signal }),
    ...common,
  });
}
