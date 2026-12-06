import { describe, expect, it } from "vitest";

import { ApiError } from "../api/client";
import { shouldRetry } from "../api/hooks";
import { canRetry, errorTitle } from "./errors";
import { FEEDERS, isFeeder } from "./feeders";
import { findPeak, peakLabel } from "./peak";
import { formatIstDate, formatIstDateTime, formatIstHour, istDateOf } from "./time";

const pt = (h: number, kw: number) => ({ target_ts: `2024-09-30T${String(h).padStart(2, "0")}:30:00Z`, predicted_kw: kw });

describe("findPeak", () => {
  it("picks the highest hour", () => {
    expect(findPeak([pt(1, 10), pt(2, 30), pt(3, 20)])).toEqual({ index: 1, target_ts: pt(2, 0).target_ts, predicted_kw: 30 });
  });
  it("takes the earliest hour on a tie", () => {
    expect(findPeak([pt(1, 10), pt(2, 30), pt(3, 30)])?.index).toBe(1);
  });
  it("ignores values that are not finite numbers", () => {
    expect(findPeak([pt(1, Number.NaN), pt(2, 5), pt(3, Number.POSITIVE_INFINITY)])?.index).toBe(1);
  });
  it("returns null when there is nothing to choose", () => {
    expect(findPeak([])).toBeNull();
    expect(findPeak([pt(1, Number.NaN)])).toBeNull();
  });
  it("labels the peak in India time with kW", () => {
    expect(peakLabel({ index: 0, target_ts: "2024-09-30T12:30:00Z", predicted_kw: 55.106 })).toBe("Forecast peak 18:00 IST · 55.1 kW");
  });
});

describe("time formatting (always India time)", () => {
  it("shows UTC hours as IST hours", () => {
    expect(formatIstHour("2024-09-29T18:30:00Z")).toBe("00:00");
    expect(formatIstHour("2024-09-30T12:30:00Z")).toBe("18:00");
    expect(formatIstHour("2024-09-30T17:30:00Z")).toBe("23:00");
  });
  it("formats a full date-time with the IST label", () => {
    expect(formatIstDateTime("2024-09-29T18:30:00Z")).toBe("Mon, 30 Sept 2024, 00:00 IST");
  });
  it("formats an India-time calendar date without shifting the day", () => {
    expect(formatIstDate("2024-09-30")).toBe("Mon, 30 Sept 2024");
  });
  it("finds the India-time date of an instant", () => {
    expect(istDateOf("2024-09-29T18:30:00Z")).toBe("2024-09-30");
    expect(istDateOf("2024-09-29T18:29:00Z")).toBe("2024-09-29");
  });
  it("refuses invalid input instead of showing a wrong time", () => {
    expect(() => formatIstHour("not a time")).toThrow(RangeError);
    expect(() => formatIstDate("30/09/2024")).toThrow(RangeError);
  });
});

describe("feeders", () => {
  it("has F01 to F12", () => {
    expect(FEEDERS).toHaveLength(12);
    expect(FEEDERS[0]).toBe("F01");
    expect(FEEDERS[11]).toBe("F12");
    expect(isFeeder("F06")).toBe(true);
    expect(isFeeder("F13")).toBe(false);
    expect(isFeeder(null)).toBe(false);
  });
});

describe("errors and retries", () => {
  const err = (status: number, code = "x") => new ApiError(status, code, "m", "rid");
  it("gives each failure a readable title", () => {
    expect(errorTitle(err(401))).toMatch(/Not signed in/);
    expect(errorTitle(err(403))).toMatch(/role/);
    expect(errorTitle(err(503, "insufficient_data"))).toBe("Not enough data for this forecast");
    expect(errorTitle(err(503, "not_ready"))).toMatch(/unavailable/);
    expect(errorTitle(err(0))).toMatch(/could not be reached/);
    expect(errorTitle(new Error("boom"))).toBe("Something went wrong");
  });
  it("retries only failures that can go away", () => {
    expect(shouldRetry(0, err(503))).toBe(true);
    expect(shouldRetry(2, err(503))).toBe(false);
    expect(shouldRetry(0, err(401))).toBe(false);
    expect(shouldRetry(0, err(404))).toBe(false);
    expect(canRetry(err(0))).toBe(true);
    expect(canRetry(err(500))).toBe(true);
    expect(canRetry(err(422))).toBe(false);
  });
});
