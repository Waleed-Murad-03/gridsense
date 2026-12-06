import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ApiError } from "../api/client";
import { SUMMARY, makeAccuracy, makeActuals, makeForecast } from "../test/utils";
import { AccuracyCards, WindowToggle } from "./AccuracyCards";
import { DayErrorCard } from "./DayErrorCard";
import { ForecastChart } from "./ForecastChart";
import { FeederSelector } from "./FeederSelector";
import { ErrorState, LoadingState } from "./QueryState";
import { SummaryStrip } from "./SummaryStrip";

describe("LoadingState", () => {
  it("announces loading to screen readers", () => {
    render(<LoadingState label="Loading the forecast for F01…" />);
    const status = screen.getByRole("status");
    expect(status).toHaveAttribute("aria-busy", "true");
    expect(status).toHaveTextContent("Loading the forecast for F01…");
  });
});

describe("ErrorState", () => {
  it("shows a readable message and the request ID from the API", () => {
    render(<ErrorState what="the forecast" error={new ApiError(404, "feeder_not_found", "unknown feeder_id 'F99'", "rid-404")} />);
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("Not found: could not load the forecast.");
    expect(alert).toHaveTextContent("unknown feeder_id 'F99'");
    expect(alert).toHaveTextContent("rid-404");
    expect(alert).toHaveTextContent("HTTP 404");
  });

  it("lists what is unavailable on a 503", () => {
    const error = new ApiError(503, "not_ready", "not ready: accuracy", "rid-503", { forecaster: "ok", accuracy: "failed: no files" });
    render(<ErrorState what="accuracy" error={error} />);
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("Part of the forecast service is unavailable");
    expect(alert).toHaveTextContent("accuracy: failed: no files");
    expect(alert).not.toHaveTextContent("forecaster: ok");
  });

  it("explains the development token on a 401", () => {
    render(<ErrorState what="the forecast" error={new ApiError(401, "missing_token", "send a token", "rid-401")} />);
    expect(screen.getByRole("alert")).toHaveTextContent("VITE_FORECAST_DEV_TOKEN");
  });

  it("offers a working retry button when given one", async () => {
    const onRetry = vi.fn();
    render(<ErrorState what="x" error={new ApiError(0, "network_error", "down", null)} onRetry={onRetry} />);
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledOnce();
  });
});

describe("FeederSelector", () => {
  it("is a labelled select with the 12 feeders, usable from the keyboard", async () => {
    const onChange = vi.fn();
    render(<FeederSelector value="F01" onChange={onChange} />);
    const select = screen.getByLabelText("Feeder");
    expect(screen.getAllByRole("option")).toHaveLength(12);
    await userEvent.selectOptions(select, "F06");
    expect(onChange).toHaveBeenCalledWith("F06");
  });
});

describe("WindowToggle", () => {
  it("switches window with the keyboard (radio group)", async () => {
    const onChange = vi.fn();
    render(<WindowToggle value="test" onChange={onChange} />);
    const test = screen.getByRole("radio", { name: /Test period/ });
    expect(test).toBeChecked();
    await userEvent.click(test); // focus the group
    await userEvent.keyboard("{ArrowRight}");
    expect(onChange).toHaveBeenLastCalledWith("rolling");
  });
});

describe("AccuracyCards", () => {
  it("compares the LSTM with every baseline and names the scored model", () => {
    render(<AccuracyCards accuracy={makeAccuracy()} forecastModelVersion="lstm-v1-full" />);
    expect(screen.getByRole("heading", { name: "LSTM (lstm-v1)" })).toBeInTheDocument();
    for (const name of ["Ridge regression", "Same hour last week", "Same hour yesterday"]) {
      expect(screen.getByRole("heading", { name })).toBeInTheDocument();
    }
    expect(screen.getByText("LSTM is 1.15 points better")).toBeInTheDocument(); // 4.30 - 3.15
    expect(screen.getByText(/scored on days it had never seen/)).toBeInTheDocument();
    expect(screen.getByText(/cannot be scored on unseen days/)).toBeInTheDocument();
  });
});

describe("SummaryStrip", () => {
  it("shows all feeders, highlights the selected one and lets you pick another", async () => {
    const onSelect = vi.fn();
    render(<SummaryStrip summary={SUMMARY} selected="F03" onSelect={onSelect} />);
    expect(screen.getAllByRole("row")).toHaveLength(13); // header + 12 feeders
    expect(screen.getByRole("button", { name: "F03" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText(/Mon, 30 Sept 2024/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "F07" }));
    expect(onSelect).toHaveBeenCalledWith("F07");
  });

  it("lists feeders the service could not forecast (degraded, never guessed)", () => {
    const summary = { ...SUMMARY, items: SUMMARY.items.slice(1), unavailable: [{ feeder_id: "F01", reason: "look-back has empty hours" }] };
    render(<SummaryStrip summary={summary} selected="F02" onSelect={() => {}} />);
    expect(screen.getByRole("status")).toHaveTextContent("No forecast for F01");
    expect(screen.getByRole("status")).toHaveTextContent("look-back has empty hours");
  });
});

describe("ForecastChart with actual load", () => {
  const forecast = makeForecast();

  it("draws the actual line solid with a gap for a missing hour, never a zero", () => {
    const actuals = makeActuals("F01", { 23: { actual_kw: null } }).points;
    render(<ForecastChart points={forecast.points} actuals={actuals} modelVersion="lstm-v1-full" />);
    expect(screen.getByText("Actual load, measured (solid)")).toBeInTheDocument();
    expect(screen.getByText(/Forecast \(dashed\)/)).toBeInTheDocument();
    expect(screen.getByText(/No measurement for 1 hour \(23:00 IST\): left as a gap/)).toBeInTheDocument();
    const cells = screen.getAllByRole("row").slice(1).map((r) => within(r).getAllByRole("cell")[2].textContent);
    expect(cells[23]).toBe("missing");
    expect(cells).not.toContain("0.0");
    // jsdom does not lay out the SVG, so the drawn gap is checked in the browser; here: the data has null, not 0
  });

  it("marks outage hours with a legend entry, a note and the table", () => {
    const actuals = makeActuals("F01", { 11: { actual_kw: 0, is_outage: true }, 12: { actual_kw: 0, is_outage: true } }).points;
    render(<ForecastChart points={forecast.points} actuals={actuals} modelVersion="lstm-v1-full" />);
    expect(screen.getByText("Outage (not normal demand)")).toBeInTheDocument();
    expect(screen.getByText(/Outage hours: 11:00–12:00 IST \(hatched\)/)).toBeInTheDocument();
    const cells = screen.getAllByRole("row").slice(1).map((r) => within(r).getAllByRole("cell")[2].textContent);
    expect(cells[11]).toBe("0.0 (outage)");                                            // real zero, kept and flagged
  });

  it("says when there are no outage hours, and when actual load is not loaded", () => {
    const { unmount } = render(<ForecastChart points={forecast.points} actuals={makeActuals().points} modelVersion="v" />);
    expect(screen.getByText(/Outage \(not normal demand\): none in this window/)).toBeInTheDocument();
    unmount();
    render(<ForecastChart points={forecast.points} modelVersion="v" />);
    expect(screen.getByText("Actual load (solid): not shown")).toBeInTheDocument();
    expect(screen.getAllByText("not loaded")).toHaveLength(24);
  });
});

describe("DayErrorCard", () => {
  it("shows WAPE, the biggest miss, the hours counted and that it is one day only", () => {
    render(<DayErrorCard modelVersion="lstm-v1-full" error={{
      hours: 22, excludedMissing: 1, excludedOutage: 1, wape: 4.56,
      biggestMiss: { hour: "19:00", ts: "x", forecast_kw: 45.4, actual_kw: 42.8, diff_kw: 2.6 },
    }} />);
    expect(screen.getByText("4.6 %")).toBeInTheDocument();
    expect(screen.getByText("2.6 kW")).toBeInTheDocument();
    expect(screen.getByText(/at 19:00 IST: forecast 45.4 kW, actual 42.8 kW \(too high\)/)).toBeInTheDocument();
    expect(screen.getByText("left out: 1 missing hour, 1 outage hour")).toBeInTheDocument();
    expect(screen.getByText(/This is one day, so it is not the model's overall accuracy/)).toBeInTheDocument();
  });

  it("says so when nothing can be compared", () => {
    render(<DayErrorCard modelVersion="v" error={{ hours: 0, excludedMissing: 24, excludedOutage: 0, wape: null, biggestMiss: null }} />);
    expect(screen.getByText(/No hours can be compared yet/)).toBeInTheDocument();
  });
});
