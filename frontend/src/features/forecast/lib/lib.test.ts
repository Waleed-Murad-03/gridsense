import { describe, expect, it } from "vitest";

import { ApiError } from "../api/client";
import type { ActualPoint } from "../api/types";
import { missingHours, outageRanges, toChartRows, yAxisMax } from "./chartRows";
import { computeDayError } from "./dayError";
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

describe("forecast and actual rows", () => {
  const forecast = [pt(1, 10), pt(2, 20), pt(3, 30), pt(4, 40)];
  const actual = (h: number, kw: number | null, extra: Partial<ActualPoint> = {}): ActualPoint =>
    ({ target_ts: pt(h, 0).target_ts, actual_kw: kw, is_outage: false, is_estimated: false, ...extra });

  it("matches each forecast hour with the measured load for the same hour", () => {
    const rows = toChartRows(forecast, [actual(3, 33), actual(1, 11)]);           // order does not matter
    expect(rows.map((r) => r.actual_kw)).toEqual([11, null, 33, null]);
    expect(rows.map((r) => r.forecast_kw)).toEqual([10, 20, 30, 40]);
  });

  it("keeps a missing value as null (a gap), never zero", () => {
    const rows = toChartRows(forecast, [actual(1, 11), actual(2, null), actual(3, Number.NaN), actual(4, 0)]);
    expect(rows.map((r) => r.actual_kw)).toEqual([11, null, null, 0]);           // a real 0 stays 0
    expect(missingHours(rows)).toEqual(["08:00", "09:00"]);                       // 02:30 and 03:30 UTC in IST
  });

  it("groups consecutive outage hours into ranges", () => {
    const rows = toChartRows(forecast, [actual(1, 0, { is_outage: true }), actual(2, 0, { is_outage: true }), actual(3, 30), actual(4, 5, { is_outage: true })]);
    expect(outageRanges(rows)).toEqual([{ from: "07:00", to: "08:00" }, { from: "10:00", to: "10:00" }]);
    expect(outageRanges(toChartRows(forecast, []))).toEqual([]);
  });

  it("picks a round kW axis top above every value", () => {
    expect(yAxisMax(toChartRows(forecast, [actual(4, 47)]))).toBe(60);           // 47 * 1.08 -> 60
    expect(yAxisMax(toChartRows([pt(1, 180)]))).toBe(200);
    expect(yAxisMax([])).toBe(10);
  });
});

describe("day error (one day, not overall accuracy)", () => {
  const actual = (h: number, kw: number | null, extra: Partial<ActualPoint> = {}): ActualPoint =>
    ({ target_ts: pt(h, 0).target_ts, actual_kw: kw, is_outage: false, is_estimated: false, ...extra });
  const forecast = [pt(1, 10), pt(2, 20), pt(3, 30), pt(4, 40), pt(5, 50)];

  it("computes WAPE and the biggest miss on hours with a value, leaving out missing and outage hours", () => {
    const rows = toChartRows(forecast, [
      actual(1, 12),                        // miss -2 (forecast too low)
      actual(2, null),                      // missing: left out
      actual(3, 0, { is_outage: true }),    // outage: left out (a 30 kW "miss" that is not normal demand)
      actual(4, 35),                        // miss +5 (forecast too high)
      actual(5, 53),                        // miss -3
    ]);
    const e = computeDayError(rows);
    expect(e.hours).toBe(3);
    expect(e.excludedMissing).toBe(1);
    expect(e.excludedOutage).toBe(1);
    expect(e.wape).toBeCloseTo((2 + 5 + 3) / (12 + 35 + 53) * 100, 10);          // 10 %
    expect(e.biggestMiss).toMatchObject({ hour: "10:00", forecast_kw: 40, actual_kw: 35, diff_kw: 5 });
  });

  it("takes the earliest hour when two misses are equal", () => {
    const e = computeDayError(toChartRows(forecast.slice(0, 2), [actual(1, 13), actual(2, 17)]));
    expect(e.biggestMiss?.hour).toBe("07:00");
  });

  it("gives no WAPE when nothing can be compared", () => {
    const none = computeDayError(toChartRows(forecast, [actual(1, null), actual(2, 0, { is_outage: true })]));
    expect(none).toMatchObject({ hours: 0, wape: null, biggestMiss: null, excludedMissing: 4, excludedOutage: 1 });
    expect(computeDayError(toChartRows([pt(1, 3)], [actual(1, 0)])).wape).toBeNull();   // nothing to divide by
  });
});
