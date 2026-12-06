import type { ReactNode } from "react";

import { ApiError } from "../api/client";
import { errorTitle } from "../lib/errors";

// Notices use only Esyasoft tokens and never rely on colour alone (each has a text title).
const NOTICE = "rounded-xl border border-esy-border border-l-4 bg-esy-background p-4 text-sm text-esy-text";

export function LoadingState({ label }: { label: string }) {
  return (
    <div role="status" aria-live="polite" aria-busy="true" className="flex flex-col gap-2 py-2">
      <span className="text-sm text-esy-text">{label}</span>
      <div className="h-3 w-2/3 animate-pulse rounded-full bg-esy-border" aria-hidden="true" />
      <div className="h-3 w-1/2 animate-pulse rounded-full bg-esy-border" aria-hidden="true" />
    </div>
  );
}

export function EmptyState({ children }: { children: ReactNode }) {
  return <div className={`${NOTICE} border-l-esy-muted`}><strong className="text-esy-dark">Nothing to show.</strong> {children}</div>;
}

export function DegradedNotice({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div role="status" className={`${NOTICE} border-l-esy-charcoal`}>
      <strong className="text-esy-dark">{title}</strong>
      {children && <div className="mt-1">{children}</div>}
    </div>
  );
}

export function ErrorState({ error, what, onRetry, title }: { error: unknown; what: string; onRetry?: () => void; title?: string }) {
  const api = error instanceof ApiError ? error : null;
  const message = error instanceof Error ? error.message : "Unknown error.";
  const failedChecks = api?.checks ? Object.entries(api.checks).filter(([, v]) => v !== "ok") : [];
  return (
    <div role="alert" className={`${NOTICE} border-l-esy-dark`}>
      <p className="font-semibold text-esy-dark">{title ?? `${errorTitle(error)}: could not load ${what}.`}</p>
      <p className="mt-1">{title ? `${errorTitle(error)}. ${message}` : message}</p>
      {failedChecks.length > 0 && (
        <ul className="mt-1 list-disc pl-5">
          {failedChecks.map(([name, state]) => <li key={name}><strong>{name}</strong>: {state}</li>)}
        </ul>
      )}
      {api?.status === 401 && (
        <p className="mt-1">Development: set <code>VITE_FORECAST_DEV_TOKEN</code> in <code>frontend/.env.local</code> (see the README).</p>
      )}
      {api && (
        <p className="mt-2 text-xs text-esy-text">
          {api.status > 0 && <>HTTP {api.status} · </>}code <code>{api.code}</code>
          {api.requestId && <> · request ID <code className="select-all">{api.requestId}</code> (quote it when reporting)</>}
        </p>
      )}
      {onRetry && (
        <button type="button" onClick={onRetry} className="btn-secondary mt-3">
          Try again
        </button>
      )}
    </div>
  );
}
