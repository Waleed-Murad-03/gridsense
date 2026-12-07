import { useEffect, useState } from "react";
import { agentApi, type Run, type RunDetail } from "./api";

const ACTION_LABELS: Record<string, string> = {
  dispatch_crew: "Dispatch crew",
  link_to_planned_outage: "Link to planned outage",
  escalate_hazard: "Escalate hazard",
  route_to_billing: "Route to billing",
  route_to_customer_service: "Route to customer service",
  no_action: "No action",
  manual_triage: "Manual triage",
};

export default function OperationsConsole() {
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState<RunDetail | null>(null);
  const [text, setText] = useState("");
  const [area, setArea] = useState("");
  const [receivedTs, setReceivedTs] = useState("");
  const [approver, setApprover] = useState("");
  const [briefing, setBriefing] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const refresh = () =>
    agentApi
      .listRuns()
      .then((result) => setRuns(result.items))
      .catch((e: Error) => setError(`Agent service unavailable: ${e.message}`));

  // Load the run list once when the page opens.
  useEffect(() => {
    refresh();
  }, []);

  async function run(task: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await task();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const submit = () =>
    run(async () => {
      const result = await agentApi.triage({
        text,
        area_text: area || undefined,
        received_ts: receivedTs || undefined,
      });
      setSelected(result);
      setText("");
      await refresh();
    });

  const open = (runId: string) =>
    run(async () => setSelected(await agentApi.getRun(runId)));

  const decide = (decision: "approve" | "reject") =>
    run(async () => {
      if (!selected) return;
      setSelected(await agentApi.decide(selected.run_id, decision, approver));
      await refresh();
    });

  const loadBriefing = () =>
    run(async () => setBriefing((await agentApi.briefing()).text));

  const plan = selected?.plan;

  return (
    <div className="min-h-screen">
      <header className="bg-esy-dark grid-motif">
        <div className="container-page py-10">
          <a href="/" className="text-sm text-white/60">
            ← GridSense
          </a>
          <p className="eyebrow mt-3">Operations agent</p>
          <h1 className="mt-2 text-4xl font-bold text-white">
            Operations Console
          </h1>
          <p className="mt-2 max-w-xl text-white/70">
            The agent proposes a plan. Code checks it. A named person approves
            it.
          </p>
        </div>
      </header>

      <main className="container-page grid gap-6 py-8 lg:grid-cols-3">
        <section className="space-y-6">
          <div className="card p-5">
            <h2 className="text-lg font-semibold">New complaint</h2>
            <textarea
              aria-label="Complaint text"
              className="mt-3 w-full rounded border border-esy-border p-2"
              rows={3}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="e.g. No power at Harbour Road, whole street is dark"
            />
            <input
              aria-label="Area"
              className="mt-2 w-full rounded border border-esy-border p-2"
              value={area}
              onChange={(e) => setArea(e.target.value)}
              placeholder="Area, e.g. Harbour Road"
            />
            <input
              aria-label="Received time"
              className="mt-2 w-full rounded border border-esy-border p-2"
              value={receivedTs}
              onChange={(e) => setReceivedTs(e.target.value)}
              placeholder="Optional time, e.g. 2023-01-21T18:06:28+05:30"
            />
            <button
              className="btn-primary mt-3"
              disabled={busy || !text.trim()}
              onClick={submit}
            >
              {busy ? "Working..." : "Triage"}
            </button>
          </div>

          <div className="card p-5">
            <div className="flex items-center justify-between">
              <h2 className="text-lg font-semibold">Runs</h2>
              <button
                className="btn-secondary"
                onClick={loadBriefing}
                disabled={busy}
              >
                Shift briefing
              </button>
            </div>
            {briefing && (
              <pre className="mt-3 whitespace-pre-wrap text-sm">{briefing}</pre>
            )}
            <ul className="mt-3 space-y-2">
              {runs.length === 0 && (
                <li className="text-sm text-esy-muted">No runs yet.</li>
              )}
              {runs.map((r) => (
                <li key={r.run_id}>
                  <button
                    className="w-full rounded border border-esy-border p-2 text-left text-sm"
                    onClick={() => open(r.run_id)}
                  >
                    <span className="chip">{r.priority_band ?? "-"}</span>{" "}
                    {ACTION_LABELS[r.action ?? ""] ?? "Escalated"} · {r.status}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        </section>

        <section className="card p-5 lg:col-span-2">
          {error && (
            <p
              role="alert"
              className="mb-4 rounded bg-red-50 p-3 text-sm text-red-700"
            >
              {error}
            </p>
          )}
          {!selected && (
            <p className="text-esy-muted">Submit a complaint or pick a run.</p>
          )}
          {selected && (
            <div className="space-y-4">
              <div>
                <p className="eyebrow">
                  {selected.run_id} · {selected.status}
                </p>
                <p className="mt-2 italic">"{selected.complaint.text}"</p>
              </div>

              {selected.escalation_reason && (
                <p className="rounded bg-amber-50 p-3 text-sm">
                  Sent to manual triage: {selected.escalation_reason}
                </p>
              )}

              {plan && (
                <>
                  <div className="grid gap-3 sm:grid-cols-4">
                    <Fact
                      label="Action"
                      value={ACTION_LABELS[plan.action] ?? plan.action}
                    />
                    <Fact
                      label="Priority"
                      value={`${plan.priority_band} (${plan.priority_score})`}
                    />
                    <Fact
                      label="Feeder"
                      value={`${plan.feeder_id ?? "unknown"} ${plan.zone ?? ""}`}
                    />
                    <Fact label="Crew" value={plan.crew_id ?? "none"} />
                  </div>
                  <p>{plan.situation}</p>
                  <List
                    title="Priority breakdown"
                    items={Object.entries(plan.priority_breakdown).map(
                      ([k, v]) => `${k}: ${v}`,
                    )}
                  />
                  <List
                    title="Rules applied by code"
                    items={plan.rules_applied}
                    empty="None"
                  />
                  <List title="Evidence" items={plan.evidence} />
                  <List title="Gaps" items={plan.gaps} empty="None" />
                  <List
                    title="Tool steps"
                    items={selected.steps.map(
                      (s) =>
                        `${s.step_no}. ${s.tool} ${s.ok ? "" : "(failed)"}`,
                    )}
                    empty="No tools used"
                  />
                </>
              )}

              {selected.status === "pending_approval" && (
                <div className="rounded border border-esy-border p-4">
                  <h3 className="font-semibold">Approval</h3>
                  <input
                    aria-label="Your name"
                    className="mt-2 w-full rounded border border-esy-border p-2"
                    value={approver}
                    onChange={(e) => setApprover(e.target.value)}
                    placeholder="Your name (required)"
                  />
                  <div className="mt-3 flex gap-3">
                    <button
                      className="btn-primary"
                      disabled={busy || approver.trim().length < 2}
                      onClick={() => decide("approve")}
                    >
                      Approve
                    </button>
                    <button
                      className="btn-secondary"
                      disabled={busy || approver.trim().length < 2}
                      onClick={() => decide("reject")}
                    >
                      Reject
                    </button>
                  </div>
                </div>
              )}

              {selected.decided_by && (
                <p className="text-sm">
                  {selected.status} by <strong>{selected.decided_by}</strong>
                  {selected.dispatch_id &&
                    ` · dispatch ${selected.dispatch_id}`}
                </p>
              )}
              <p className="text-xs text-esy-muted">Model: {selected.model}</p>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

function Fact({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded border border-esy-border p-3">
      <p className="text-xs text-esy-muted">{label}</p>
      <p className="font-semibold">{value}</p>
    </div>
  );
}

function List({
  title,
  items,
  empty = "-",
}: {
  title: string;
  items: string[];
  empty?: string;
}) {
  return (
    <div>
      <h3 className="text-sm font-semibold">{title}</h3>
      <ul className="mt-1 list-disc pl-5 text-sm">
        {items.length === 0 ? (
          <li className="text-esy-muted">{empty}</li>
        ) : (
          items.map((i) => <li key={i}>{i}</li>)
        )}
      </ul>
    </div>
  );
}
