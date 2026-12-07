import type { ReactNode } from "react";

import { ApiError } from "../../../shared/api/client";

export function LoadingState({ label }: { label: string }) {
  return (
    <div className="anomaly-state" role="status" aria-busy="true">
      <span className="anomaly-spinner" aria-hidden="true" />
      {label}
    </div>
  );
}

export function EmptyState({ children }: { children: ReactNode }) {
  return (
    <div className="anomaly-empty" role="status">
      {children}
    </div>
  );
}

export function DegradedState({ children }: { children: ReactNode }) {
  return (
    <div className="anomaly-degraded" role="status">
      {children}
    </div>
  );
}

export function ApiErrorState({
  error,
  label,
  onRetry,
}: {
  error: unknown;
  label: string;
  onRetry?: () => void;
}) {
  const apiError = error instanceof ApiError ? error : null;
  const message =
    error instanceof Error ? error.message : "An unexpected error occurred.";
  return (
    <div className="anomaly-error" role="alert">
      <div>
        <strong>Could not load {label}.</strong>
        <p>{message}</p>
        {apiError && (
          <p className="anomaly-error-meta">
            {apiError.status > 0 && `HTTP ${apiError.status} · `}
            code <code>{apiError.code}</code>
            {apiError.requestId && (
              <>
                {" · request ID "}
                <code className="select-all">{apiError.requestId}</code>
              </>
            )}
          </p>
        )}
      </div>
      {onRetry && (
        <button className="anomaly-button anomaly-button-secondary" onClick={onRetry} type="button">
          Retry
        </button>
      )}
    </div>
  );
}
