import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ForecastExplorer } from "./ForecastExplorer";
import { SUMMARY, jsonResponse, makeAccuracy, makeActuals, makeForecast, renderWithClient } from "./test/utils";

type Handler = (url: URL) => Response;
const PEAK_TEXT = "Forecast peak: 55.1 kW at 14:00 IST";

function mockApi(overrides: Partial<Record<"forecast" | "summary" | "accuracy" | "actuals", Handler>> = {}) {
  const calls: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: string) => {
    const url = new URL(input, "http://localhost");
    calls.push(url.pathname + url.search);
    if (url.pathname === "/api/v1/forecast/summary") return (overrides.summary ?? (() => jsonResponse(SUMMARY)))(url);
    const accuracy = /^\/api\/v1\/forecast\/(F\d\d)\/accuracy$/.exec(url.pathname);
    if (accuracy) {
      return (overrides.accuracy ?? ((u) => jsonResponse(makeAccuracy(accuracy[1], u.searchParams.get("window") ?? "test"))))(url);
    }
    const actuals = /^\/api\/v1\/forecast\/(F\d\d)\/actuals$/.exec(url.pathname);
    if (actuals) return (overrides.actuals ?? (() => jsonResponse(makeActuals(actuals[1]))))(url);
    const forecast = /^\/api\/v1\/forecast\/(F\d\d)$/.exec(url.pathname);
    if (forecast) return (overrides.forecast ?? (() => jsonResponse(makeForecast(forecast[1]))))(url);
    return jsonResponse({ code: "not_found", message: "no route", request_id: "x" }, 404);
  }));
  vi.stubEnv("VITE_FORECAST_DEV_TOKEN", "dev.token.here");
  return calls;
}

describe("ForecastExplorer", () => {
  it("shows loading, then the forecast with its peak, model version, summary and accuracy", async () => {
    mockApi();
    renderWithClient(<ForecastExplorer />);
    expect(screen.getAllByRole("status").some((s) => s.getAttribute("aria-busy") === "true")).toBe(true);

    expect(await screen.findByText(PEAK_TEXT)).toBeInTheDocument();
    expect(screen.getAllByText("lstm-v1-full").length).toBeGreaterThanOrEqual(2); // next to every prediction
    expect(await screen.findByRole("heading", { name: "LSTM (lstm-v1)" })).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "F12" })).toBeInTheDocument();
    expect(await screen.findByText("Actual load, measured (solid)")).toBeInTheDocument();
    expect(screen.getByText("Development sign-in")).toBeInTheDocument();
  });

  it("keeps the feeder and window in the URL and asks the API for them", async () => {
    const calls = mockApi();
    renderWithClient(<ForecastExplorer />);
    await screen.findByText(PEAK_TEXT);

    await userEvent.selectOptions(screen.getByLabelText("Feeder"), "F06");
    expect(window.location.search).toContain("feeder=F06");
    await waitFor(() => expect(calls).toContain("/api/v1/forecast/F06?horizon=24"));

    await userEvent.click(screen.getByRole("radio", { name: /Rolling origin/ }));
    expect(window.location.search).toContain("window=rolling");
    await waitFor(() => expect(calls).toContain("/api/v1/forecast/F06/accuracy?window=rolling"));
  });

  it("reads the feeder from the URL on load", async () => {
    window.history.replaceState(null, "", "/forecast?feeder=F09&window=rolling");
    const calls = mockApi();
    renderWithClient(<ForecastExplorer />);
    await screen.findByText(PEAK_TEXT);
    expect(screen.getByLabelText("Feeder")).toHaveValue("F09");
    expect(calls).toContain("/api/v1/forecast/F09/accuracy?window=rolling");
  });

  it("shows a readable error with the request ID, and the other panels still work (degraded)", async () => {
    mockApi({
      forecast: () => jsonResponse({ code: "insufficient_data", message: "F01: 'load_kw' is empty for 1 hour(s)",
        request_id: "rid-forecast-503" }, 503),
    });
    renderWithClient(<ForecastExplorer />);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Not enough data for this forecast");
    expect(alert).toHaveTextContent("rid-forecast-503");
    expect(within(alert).getByRole("button", { name: "Try again" })).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "F12" })).toBeInTheDocument(); // summary still shown
  });

  it("shows an empty state when the forecast has no hours", async () => {
    mockApi({ forecast: () => jsonResponse({ ...makeForecast(), points: [] }) });
    renderWithClient(<ForecastExplorer />);
    expect(await screen.findByText(/returned no forecast hours/)).toBeInTheDocument();
  });

  it("warns when no development token is configured", async () => {
    mockApi();
    vi.stubEnv("VITE_FORECAST_DEV_TOKEN", "");
    renderWithClient(<ForecastExplorer />);
    expect(screen.getByText("No sign-in token configured")).toBeInTheDocument();
    await screen.findByText(PEAK_TEXT);
  });
});
