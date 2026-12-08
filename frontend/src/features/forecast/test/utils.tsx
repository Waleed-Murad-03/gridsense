// Test helpers for the forecast feature (not shipped: only imported by *.test.tsx files).
import "@testing-library/jest-dom/vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render } from "@testing-library/react";
import type { ReactElement } from "react";
import { afterEach, beforeEach, vi } from "vitest";

import { logIn } from "../../../shared/test/session";
import type { Accuracy, ActualPoint, Actuals, Forecast, ForecastSummary } from "../api/types";

// Every forecast test starts logged in as an operator.
beforeEach(() => {
  logIn("operator", "dev.token.here");
});

afterEach(() => {
  cleanup();
  sessionStorage.clear();
  vi.unstubAllGlobals();
  window.history.replaceState(null, "", "/");
});

// Recharts' ResponsiveContainer measures its parent; jsdom has no layout, so give it a size.
class FakeResizeObserver {
  private readonly cb: ResizeObserverCallback;
  constructor(cb: ResizeObserverCallback) { this.cb = cb; }
  observe(target: Element) {
    const entry = { target, contentRect: { width: 800, height: 320 } } as unknown as ResizeObserverEntry; // minimal fake entry
    this.cb([entry], this as unknown as ResizeObserver); // test double, only the fields Recharts reads
  }
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver = FakeResizeObserver as unknown as typeof ResizeObserver; // jsdom has none

export function renderWithClient(ui: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, retryDelay: 0, gcTime: 0 } } });
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>);
}

export function jsonResponse(body: unknown, status = 200, requestId = "req-test-1"): Response {
  return new Response(JSON.stringify(body), {
    status, headers: { "Content-Type": "application/json", "X-Request-ID": requestId },
  });
}

/** 24 hourly points from 00:00 IST on 30 Sep 2024 (= 18:30 UTC the day before). */
export function makeForecast(feeder = "F01", peakHour = 14, peakKw = 55.1): Forecast {
  const start = Date.parse("2024-09-29T18:30:00Z");
  return {
    feeder_id: feeder,
    model_version: "lstm-v1-full",
    as_of: "2024-09-29T18:30:00Z",
    points: Array.from({ length: 24 }, (_, h) => ({
      target_ts: new Date(start + h * 3_600_000).toISOString().replace(".000Z", "Z"),
      predicted_kw: h === peakHour ? peakKw : 20 + h,
    })),
  };
}

/** Measured load for the same 24 hours as makeForecast; override single hours with `patch`. */
export function makeActuals(feeder = "F01", patch: Record<number, Partial<ActualPoint>> = {}): Actuals {
  const f = makeForecast(feeder);
  return {
    feeder_id: feeder,
    as_of: f.as_of ?? "",
    note: "Measured load from test data.",
    points: f.points.map((p, h) => ({
      target_ts: p.target_ts, actual_kw: p.predicted_kw + (h % 2 === 0 ? 2 : -1), is_outage: false, is_estimated: false, ...patch[h],
    })),
  };
}

export const SUMMARY: ForecastSummary = {
  model_version: "lstm-v1-full",
  as_of: "2024-09-29T18:30:00Z",
  forecast_date_ist: "2024-09-30",
  unavailable: [],
  items: Array.from({ length: 12 }, (_, i) => ({
    feeder_id: `F${String(i + 1).padStart(2, "0")}`,
    peak_kw: 50 + i,
    peak_ts: "2024-09-30T12:30:00Z",
    energy_kwh: 900 + i * 10,
  })),
};

export function makeAccuracy(feeder = "F01", window = "test"): Accuracy {
  return {
    feeder_id: feeder, window, wape: window === "test" ? 3.15 : 3.3, rmse: 2.1,
    baselines: {
      same_hour_yesterday: { wape: 7.77, rmse: 9.1 },
      same_hour_last_week: { wape: 5.5, rmse: 6.2 },
      ridge: { wape: 4.3, rmse: 3.9 },
    },
    model_version: "lstm-v1", period_start: "2024-07-01", period_end: "2024-09-29", hours: 2180,
    note: "scored on unseen days",
  };
}
