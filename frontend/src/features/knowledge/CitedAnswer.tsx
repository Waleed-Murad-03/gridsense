import { useState } from "react";
import { ApiError, requestResponse } from "./http";
import type { Citation } from "./stream";

/** The passage with the supporting quote marked, when it appears verbatim (the server matches more loosely). */
function Passage({ text, quote }: { text: string; quote: string }) {
  const at = text.toLowerCase().indexOf(quote.toLowerCase().trim());
  if (at < 0) return <p className="whitespace-pre-line text-sm">{text}</p>;
  const end = at + quote.trim().length;
  return <p className="whitespace-pre-line text-sm">
    {text.slice(0, at)}<mark className="rounded-sm bg-esy-green-light text-esy-dark">{text.slice(at, end)}</mark>{text.slice(end)}
  </p>;
}

function SourceView({ number, source }: { number: number; source: Citation }) {
  const [status, setStatus] = useState("");

  async function openPage() {
    setStatus("");
    // Open the tab inside the click so pop-up blockers allow it, then load the PDF with the login token.
    const tab = window.open("about:blank", "_blank");
    try {
      const response = await requestResponse(
        `/api/v1/documents/${encodeURIComponent(source.document)}/${encodeURIComponent(source.version)}/file`,
        { accept: "application/pdf" });
      const url = URL.createObjectURL(await response.blob());
      if (tab) tab.location.replace(`${url}#page=${source.page}`);
      setTimeout(() => URL.revokeObjectURL(url), 60_000);
    } catch (err) {
      tab?.close();
      const message = err instanceof Error ? err.message : "The PDF could not be opened.";
      setStatus(err instanceof ApiError && err.requestId ? `${message} Request ID ${err.requestId}` : message);
    }
  }

  return <section aria-label={`Source ${number}`} className="mt-4 rounded-xl border border-esy-border bg-esy-background p-4">
    <p className="font-medium text-esy-dark">[{number}] {source.document} · {source.title}</p>
    <p className="text-sm">v{source.version} · effective {source.effective} · § {source.section} · p. {source.page}</p>
    <div className="mt-2"><Passage text={source.text} quote={source.snippet} /></div>
    <button type="button" className="btn-secondary mt-3" onClick={openPage}>Open PDF at page {source.page}</button>
    {status && <p role="alert" className="mt-2 text-sm">{status}</p>}
  </section>;
}

/** Answer text whose [n] markers open the cited passage. */
export default function CitedAnswer({ text, citations }: { text: string; citations: Citation[] }) {
  const [open, setOpen] = useState<number | null>(null);
  const chip = (n: number, label: string) => {
    const source = citations[n - 1];
    if (!source) return label;
    return <button type="button" aria-pressed={open === n} aria-label={`Source ${n}: ${source.document}, page ${source.page}`}
      className="mx-0.5 rounded bg-esy-green-light px-1 text-sm font-semibold text-esy-green-dark aria-pressed:bg-esy-green-dark aria-pressed:text-white" onClick={() => setOpen(open === n ? null : n)}>
      {n}
    </button>;
  };

  return <div>
    <p>{text.split(/(\[\d+\])/).map((part, i) => {
      const n = /^\[(\d+)\]$/.exec(part);
      return <span key={i}>{n ? chip(Number(n[1]), part) : part}</span>;
    })}</p>
    {citations.length > 0 && <div className="mt-4">
      <p className="font-semibold">Sources</p>
      <ol className="mt-1 flex flex-wrap gap-2">{citations.map((source, i) =>
        <li key={source.chunk_id}>
          <button type="button" className="chip aria-pressed:border-esy-green aria-pressed:bg-esy-green-pale aria-pressed:text-esy-green-dark" aria-pressed={open === i + 1} onClick={() => setOpen(open === i + 1 ? null : i + 1)}>
            [{i + 1}] {source.document} · p. {source.page}
          </button>
        </li>)}</ol>
    </div>}
    {open !== null && citations[open - 1] && <SourceView number={open} source={citations[open - 1]} />}
  </div>;
}
