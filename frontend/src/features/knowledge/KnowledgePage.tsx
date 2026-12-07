import { useEffect, useRef, useState, type FormEvent } from "react";
import CitedAnswer from "./CitedAnswer";
import Feedback from "./Feedback";
import { ApiError } from "./http";
import { streamAnswer, type Answer, type Delta } from "./stream";
import DocumentUpload from "./DocumentUpload";

const EMPTY: Delta = { text: "", citations: [] };

function refusalNote(reason: string) {
  return reason === "unsupported_claim"
    ? "A draft answer could not be matched to the cited passages, so it was withheld."
    : "The current documents do not contain an answer to this question.";
}

export default function KnowledgePage() {
  const [token, setToken] = useState("");
  const [question, setQuestion] = useState("");
  const [submitted, setSubmitted] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [partial, setPartial] = useState<Delta>(EMPTY);
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!question.trim() || busy) return;
    setBusy(true);
    setError("");
    setAnswer(null);
    setPartial(EMPTY);
    setSubmitted(question.trim());
    const controller = new AbortController();
    active.current = controller;
    try {
      const result = await streamAnswer(question.trim(), token.trim(), controller.signal,
        delta => setPartial(previous => ({ text: previous.text + delta.text, citations: delta.citations })));
      setAnswer(result);
    } catch (err) {
      if (controller.signal.aborted) return;
      setPartial(EMPTY);
      const message = err instanceof Error ? err.message : "Unable to reach the knowledge service.";
      setError(err instanceof ApiError && err.requestId ? message + " Request ID " + err.requestId : message);
    } finally {
      active.current = null;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <main className="container-page max-w-4xl py-10">
      <a className="font-medium text-esy-green-dark" href="/">← GridSense modules</a>
      <h1 className="mt-7 text-4xl font-bold">Knowledge assistant</h1>
      <p className="mt-2 text-esy-text">Ask about the current GridSense training procedures, guides and service standards.</p>
      <form className="card mt-7 space-y-4 p-6" onSubmit={submit}>
        <details>
          <summary className="cursor-pointer text-sm font-semibold">Access token</summary>
          <label className="mt-3 block text-sm" htmlFor="knowledge-token">Bearer token for this session</label>
          <input id="knowledge-token" type="password" autoComplete="off" spellCheck={false}
            className="mt-1 w-full rounded-lg border border-esy-border p-2"
            value={token} onChange={e => setToken(e.target.value)} />
        </details>
        <label htmlFor="kb-question" className="block font-semibold">Your question</label>
        <textarea id="kb-question" required maxLength={2000} rows={3}
          placeholder="How much notice is required for a planned outage?"
          className="w-full rounded-xl border border-esy-border p-3"
          value={question} onChange={e => setQuestion(e.target.value)} />
        <button type="submit" className="btn-primary disabled:opacity-60" disabled={busy || !question.trim()}>
          {busy ? "Searching…" : "Ask question"}
        </button>
      </form>
      <div aria-live="polite" aria-busy={busy}>
        {error && <p className="card mt-5 p-5" role="alert">{error}</p>}
        {(answer || partial.text) && <article className="card mt-5 space-y-4 p-6">
          <h2 className="text-xl font-semibold">{submitted}</h2>
          {answer?.refused
            ? <div role="status" className="border-l-4 border-esy-border pl-4">
                <p className="font-semibold">{answer.answer}</p>
                <p className="mt-1 text-sm text-esy-muted">{refusalNote(answer.reason)}</p>
              </div>
            : <CitedAnswer key={submitted} token={token.trim()}
                text={answer?.answer ?? partial.text} citations={answer?.citations ?? partial.citations} />}
          {answer && <Feedback key={answer.request_id} requestId={answer.request_id} token={token.trim()} />}
        </article>}
      </div>
      <DocumentUpload token={token.trim()} />
    </main>
  );
}
