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
      const result = await streamAnswer(question.trim(), controller.signal,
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
    <div className="min-h-screen">
      <header className="bg-esy-dark grid-motif">
        <div className="container-page py-10">
          <a className="text-sm text-white/80 hover:text-white" href="/">← GridSense</a>
          <h1 className="mt-4 text-4xl font-bold text-white">Knowledge assistant</h1>
          <p className="mt-3 max-w-2xl text-white/80">Ask about the current GridSense training procedures, guides and service standards.</p>
        </div>
      </header>

      <main className="container-page py-8">
        <div className="mx-auto flex w-full max-w-4xl flex-col gap-6">
          <form className="card space-y-4 p-4 sm:p-6" onSubmit={submit}>
            <label htmlFor="kb-question" className="block text-lg font-semibold text-esy-dark">Your question</label>
            <textarea id="kb-question" required maxLength={2000} rows={3}
              placeholder="How much notice is required for a planned outage?"
              className="w-full resize-y rounded-xl border border-esy-border bg-esy-background p-3 text-sm text-esy-dark"
              value={question} onChange={e => setQuestion(e.target.value)} />
            <button type="submit" className="btn-primary disabled:opacity-60" disabled={busy || !question.trim()}>
              {busy ? "Searching…" : "Ask question"}
            </button>
          </form>
          <div aria-live="polite" aria-busy={busy} className="space-y-4 empty:sr-only">
            {error && <p className="rounded-xl border border-esy-border border-l-4 border-l-red-600 bg-white p-4 text-sm text-esy-dark" role="alert">{error}</p>}
            {(answer || partial.text) && <article className="card space-y-4 p-4 sm:p-6">
              <h2 className="text-xl font-semibold">{submitted}</h2>
              {answer?.refused
                ? <div role="status" className="rounded-xl border border-esy-border border-l-4 border-l-esy-muted bg-esy-background p-4">
                    <p className="font-semibold text-esy-dark">{answer.answer}</p>
                    <p className="mt-1 text-sm text-esy-text">{refusalNote(answer.reason)}</p>
                  </div>
                : <CitedAnswer key={submitted}
                    text={answer?.answer ?? partial.text} citations={answer?.citations ?? partial.citations} />}
              {answer && <Feedback key={answer.request_id} requestId={answer.request_id} />}
            </article>}
          </div>
          <DocumentUpload />
        </div>
      </main>
    </div>
  );
}
