import { getAccessToken } from "./token";

interface ApiErrorBody {
  code: string;
  message: string;
  request_id?: string;
  checks?: Record<string, string>;
}

export interface ApiRequestOptions {
  signal?: AbortSignal;
  baseUrl?: string;
}

/** An error response from an API using the shared GridSense envelope. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string | null;
  readonly checks?: Record<string, string>;

  constructor(
    status: number,
    code: string,
    message: string,
    requestId: string | null,
    checks?: Record<string, string>,
  ) {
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
  const body = value as Record<string, unknown>;
  return typeof body.code === "string" && typeof body.message === "string";
}

function makeUrl(path: string, baseUrl: string): string {
  const base = baseUrl.replace(/\/+$/, "");
  const suffix = path.startsWith("/") ? path : `/${path}`;
  return `${base}${suffix}`;
}

async function request<T>(
  path: string,
  init: RequestInit,
  options: ApiRequestOptions = {},
): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  if (init.headers instanceof Headers) {
    init.headers.forEach((value, key) => {
      headers[key] = value;
    });
  } else if (init.headers) {
    Object.assign(headers, init.headers);
  }
  const token = getAccessToken();
  if (token) headers.Authorization = `Bearer ${token}`;

  let response: Response;
  try {
    response = await fetch(makeUrl(path, options.baseUrl ?? ""), {
      ...init,
      headers,
      signal: options.signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(
      0,
      "network_error",
      "The service could not be reached. Check that it is running.",
      null,
    );
  }

  const headerRequestId = response.headers.get("X-Request-ID");
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }

  if (!response.ok) {
    if (isErrorBody(body)) {
      throw new ApiError(
        response.status,
        body.code,
        body.message,
        body.request_id ?? headerRequestId,
        body.checks,
      );
    }
    throw new ApiError(
      response.status,
      "http_error",
      `The service answered with HTTP ${response.status}.`,
      headerRequestId,
    );
  }
  if (body === null) {
    throw new ApiError(
      response.status,
      "invalid_response",
      "The service sent a response that is not JSON.",
      headerRequestId,
    );
  }
  return body as T;
}

/** GET JSON through the shared request/error/authentication handling. */
export function apiGet<T>(
  path: string,
  options: ApiRequestOptions = {},
): Promise<T> {
  return request<T>(path, { method: "GET" }, options);
}

/** POST JSON through the shared request/error/authentication handling. */
export function apiPost<TResponse, TBody>(
  path: string,
  body: TBody,
  options: ApiRequestOptions = {},
): Promise<TResponse> {
  return request<TResponse>(
    path,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    options,
  );
}
