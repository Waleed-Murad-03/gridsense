import { ApiError } from "../api/client";

/** A readable title for each kind of failure. */
export function errorTitle(error: unknown): string {
  if (!(error instanceof ApiError)) return "Something went wrong";
  if (error.status === 0) return "The forecast service could not be reached";
  if (error.status === 401) return "Not signed in, or the sign-in has expired";
  if (error.status === 403) return "Your role is not allowed to see this";
  if (error.status === 404) return "Not found";
  if (error.status === 422) return "The request was not valid";
  if (error.status === 503) return error.code === "insufficient_data" ? "Not enough data for this forecast" : "Part of the forecast service is unavailable";
  return "The forecast service had a problem";
}

/** Retry is offered only where it can help (network or service problems, not 4xx). */
export function canRetry(error: unknown): boolean {
  return !(error instanceof ApiError) || error.status === 0 || error.status >= 500;
}
