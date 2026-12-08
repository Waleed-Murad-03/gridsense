import { getAccessToken } from "../../shared/api/token";

interface ApiErrorBody {
  code: string;
  message: string;
  request_id: string;
}

/** An error response from the API, in the contract's format. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string | null;

  constructor(status: number, code: string, message: string, requestId: string | null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

export function isErrorBody(value: unknown): value is ApiErrorBody {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return typeof v.code === "string" && typeof v.message === "string";
}

export async function requestResponse(path: string,
                                      options: { signal?: AbortSignal; body?: FormData; accept?: string;
                                                 put?: unknown } = {}): Promise<Response> {
  const headers: Record<string, string> = { Accept: options.accept ?? "application/json" };
  const token = getAccessToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  if (options.put !== undefined) headers["Content-Type"] = "application/json";

  let response: Response;
  try {
    response = await fetch(path, options.put !== undefined
      ? { headers, signal: options.signal, method: "PUT", body: JSON.stringify(options.put) }
      : { headers, signal: options.signal, method: options.body === undefined ? "GET" : "POST", body: options.body });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, "network_error", "The knowledge service could not be reached. Is it running?", null);
  }

  if (!response.ok) {
    const requestId = response.headers.get("X-Request-ID");
    const body: unknown = await response.json().catch(() => null);
    if (isErrorBody(body)) {
      throw new ApiError(response.status, body.code, body.message, body.request_id ?? requestId);
    }
    throw new ApiError(response.status, "http_error", `The service answered with HTTP ${response.status}.`, requestId);
  }
  return response;
}

export async function requestJson<T>(path: string, bodyForm: FormData): Promise<T> {
  const response = await requestResponse(path, { body: bodyForm });
  const body: unknown = await response.json().catch(() => null);
  if (body === null) {
    throw new ApiError(response.status, "invalid_response", "The service sent a response that is not JSON.", response.headers.get("X-Request-ID"));
  }
  return body as T;
}
