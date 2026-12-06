import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ApiError } from "../api/client";
import { SUMMARY, makeAccuracy } from "../test/utils";
import { AccuracyCards, WindowToggle } from "./AccuracyCards";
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
