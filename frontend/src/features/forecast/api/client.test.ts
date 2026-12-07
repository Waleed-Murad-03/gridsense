import { describe, expect, it, vi } from "vitest";

import "../test/utils";
import { jsonResponse } from "../test/utils";
import { ApiError, apiGet } from "./client";

function stubFetch(response: Response | Error) {
  const fetchMock = vi.fn(async () => {
    if (response instanceof Error) throw response;
    return response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("apiGet", () => {
  it("sends the token only in the Authorization header, never in the URL", async () => {
    vi.stubEnv("VITE_DEV_API_TOKEN", "");
    vi.stubEnv("VITE_FORECAST_DEV_TOKEN", "secret.token.value");
    const fetchMock = stubFetch(jsonResponse({ ok: 1 }));
    await expect(apiGet<{ ok: number }>("/api/v1/forecast/F01")).resolves.toEqual({ ok: 1 });
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]; // fetch(url, init)
    expect(url).toBe("/api/v1/forecast/F01");
    expect(url).not.toContain("secret");
    expect((init.headers as Record<string, string>).Authorization).toBe("Bearer secret.token.value");
  });

  it("sends no Authorization header when no token is set", async () => {
    vi.stubEnv("VITE_DEV_API_TOKEN", "");
    vi.stubEnv("VITE_FORECAST_DEV_TOKEN", "");
    const fetchMock = stubFetch(jsonResponse({}));
    await apiGet("/x");
    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(init.headers as Record<string, string>).not.toHaveProperty("Authorization");
  });

  it("turns the contract error body into an ApiError with the request ID", async () => {
    stubFetch(jsonResponse({ code: "not_ready", message: "model unavailable", request_id: "abc-123",
      checks: { forecaster: "failed: missing" } }, 503));
    const error = await apiGet("/ready").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 503, code: "not_ready", message: "model unavailable", requestId: "abc-123",
      checks: { forecaster: "failed: missing" } });
  });

  it("handles an error without the contract body", async () => {
    stubFetch(new Response("<html>bad gateway</html>", { status: 502, headers: { "X-Request-ID": "h-1" } }));
    await expect(apiGet("/x")).rejects.toMatchObject({ status: 502, code: "http_error", requestId: "h-1" });
  });

  it("reports an unreachable service clearly", async () => {
    stubFetch(new TypeError("Failed to fetch"));
    await expect(apiGet("/x")).rejects.toMatchObject({ status: 0, code: "network_error" });
  });
});
