// Typed client for the forecast API. Every call goes through apiGet().
// Kept inside the forecast feature for now: there is no shared client in the app yet.
// It has no forecast-specific logic, so it can move to src/shared/ unchanged later.
import type { ApiErrorBody } from "./types";
import { getAccessToken } from "./token";

/** An error response from the API, in the contract's format. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string | null;
  readonly checks?: Record<string, string>;

  constructor(status: number, code: string, message: string, requestId: string | null,
              checks?: Record<string, string>) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.checks = checks;
  }
}

function isErrorBody(value: unknown): value is ApiErrorBody {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return typeof v.code === "string" && typeof v.message === "string";
}

/** GET a JSON resource. The token goes only in the Authorization header (never in the URL, never logged). */
export async function apiGet<T>(path: string, options: { signal?: AbortSignal } = {}): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  const token = getAccessToken();
  if (token) headers.Authorization = `Bearer ${token}`;

  let response: Response;
  try {
    response = await fetch(path, { headers, signal: options.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, "network_error", "The forecast service could not be reached. Is it running?", null);
  }

  const requestId = response.headers.get("X-Request-ID");
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    if (isErrorBody(body)) {
      throw new ApiError(response.status, body.code, body.message, body.request_id ?? requestId, body.checks);
    }
    throw new ApiError(response.status, "http_error", `The service answered with HTTP ${response.status}.`, requestId);
  }
  if (body === null) {
    throw new ApiError(response.status, "invalid_response", "The service sent a response that is not JSON.", requestId);
  }
  return body as T; // shape is defined by the contract types in types.ts
}
