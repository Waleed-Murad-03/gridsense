import { useState } from "react";
import { ApiError, requestResponse } from "./http";

/** Rate one answer. A side effect, so it shows what will be sent and asks for confirmation first. */
export default function Feedback({ requestId, token }: { requestId: string; token: string }) {
  const [choice, setChoice] = useState<boolean | null>(null);
  const [comment, setComment] = useState("");
  const [saved, setSaved] = useState<boolean | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function send() {
    if (choice === null || busy) return;
    setBusy(true);
    setError("");
    try {
      await requestResponse(`/api/v1/ask/${encodeURIComponent(requestId)}/feedback`, token,
        { put: { helpful: choice, comment: comment.trim() || null } });
      setSaved(choice);
      setChoice(null);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Feedback could not be sent.";
      setError(err instanceof ApiError && err.requestId ? `${message} Request ID ${err.requestId}` : message);
    } finally {
      setBusy(false);
    }
  }

  const label = (helpful: boolean) => (helpful ? "Helpful" : "Not helpful");
  return <div className="mt-5 border-t border-esy-border pt-4 text-sm">
    {choice === null
      ? <div className="flex flex-wrap items-center gap-2">
          <span>{saved === null ? "Was this answer useful?" : `Recorded as “${label(saved)}”. Change it?`}</span>
          {[true, false].map(helpful => <button key={String(helpful)} type="button" className="btn-secondary"
            onClick={() => { setChoice(helpful); setError(""); }}>{label(helpful)}</button>)}
        </div>
      : <div role="group" aria-label="Confirm feedback" className="space-y-2">
          <p>Send “{label(choice)}” for this answer? Your name, the answer and its sources are stored for the
            Knowledge team to review. Sending again replaces your rating.</p>
          <label className="block" htmlFor="kb-feedback-comment">Comment (optional)</label>
          <textarea id="kb-feedback-comment" maxLength={1000} rows={2} value={comment}
            className="w-full rounded-lg border border-esy-border p-2" onChange={e => setComment(e.target.value)} />
          <div className="flex gap-2">
            <button type="button" className="btn-primary disabled:opacity-60" disabled={busy} onClick={send}>
              {busy ? "Sending…" : "Send feedback"}
            </button>
            <button type="button" className="btn-secondary" disabled={busy} onClick={() => setChoice(null)}>Cancel</button>
          </div>
        </div>}
    {error && <p role="alert" className="mt-2">{error}</p>}
  </div>;
}
