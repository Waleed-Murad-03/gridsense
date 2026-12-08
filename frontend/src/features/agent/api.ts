// Calls to the Operations Agent service (contracts/api/agent.yaml).
import { getAccessToken } from "../../shared/api/token";
export type Plan = {
  action: string;
  feeder_id: string | null;
  zone: string | null;
  crew_id: string | null;
  priority_score: number;
  priority_band: string;
  priority_breakdown: Record<string, number>;
  situation: string;
  evidence: string[];
  gaps: string[];
  rules_applied: string[];
};

export type Step = {
  step_no: number;
  tool: string;
  args: Record<string, unknown>;
  ok: boolean;
};

export type Run = {
  run_id: string;
  status: string;
  created_at: string;
  priority_score: number | null;
  priority_band: string | null;
  action: string | null;
};

export type RunDetail = Run & {
  complaint: { text: string; area_text: string | null };
  plan: Plan | null;
  steps: Step[];
  escalation_reason: string | null;
  model: string;
  decided_by: string | null;
  dispatch_id: string | null;
};

async function call<T>(path: string, options?: RequestInit): Promise<T> {
  // Send the login token, so the agent knows who is calling.
  const token = getAccessToken();
  const response = await fetch(path, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...options?.headers,
    },
  });
  const body = await response.json();
  if (!response.ok) {
    // Our services all use the same error shape: { code, message, request_id }.
    throw new Error(
      `${body.message ?? "Request failed"} (request ${body.request_id ?? "unknown"})`,
    );
  }
  return body as T;
}

export const agentApi = {
  listRuns: () => call<{ items: Run[] }>("/api/v1/runs"),
  getRun: (runId: string) => call<RunDetail>(`/api/v1/runs/${runId}`),
  triage: (complaint: {
    text: string;
    area_text?: string;
    received_ts?: string;
  }) =>
    call<RunDetail>("/api/v1/triage", {
      method: "POST",
      body: JSON.stringify(complaint),
    }),
  decide: (runId: string, decision: "approve" | "reject", approvedBy: string) =>
    call<RunDetail>(`/api/v1/runs/${runId}/approve`, {
      method: "POST",
      body: JSON.stringify({ decision, approved_by: approvedBy }),
    }),
  briefing: () =>
    call<{ text: string; sources: string[] }>("/api/v1/briefing", {
      method: "POST",
    }),
};
