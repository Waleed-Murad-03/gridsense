import { type FormEvent, useState } from "react";
import { getAccessToken } from "../../shared/api/token";
import { ApiError, requestJson } from "./http";

function canUpload() {
  // This controls visibility only. FastAPI verifies the signature, expiry and role.
  try {
    const payload = (getAccessToken() ?? "").split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
    const { role } = JSON.parse(atob(payload));
    return role === "admin" || role === "engineer";
  } catch {
    return false;
  }
}

interface Edition { doc_id: string; version: string; active: boolean }

export default function DocumentUpload() {
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  if (!canUpload()) return null;

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || busy) return;
    const form = event.currentTarget;
    const data = new FormData();
    data.append("file", file);
    setStatus("");
    setBusy(true);
    try {
      const edition = await requestJson<Edition>("/api/v1/documents/upload", data);
      setStatus(edition.doc_id + " v" + edition.version + (edition.active ? " is searchable." : " is cataloged as inactive."));
      form.reset();
      setFile(null);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Upload failed.";
      setStatus(err instanceof ApiError && err.requestId ? message + " Request ID " + err.requestId : message);
    } finally {
      setBusy(false);
    }
  }

  return <form className="card space-y-3 p-4 sm:p-6" onSubmit={submit}>
    <h2 className="text-xl font-semibold">Upload a document</h2>
    <label className="block text-sm" htmlFor="kb-pdf">Repository PDF · up to 16 MiB</label>
    <input id="kb-pdf" type="file" accept="application/pdf,.pdf" disabled={busy}
      className="block w-full rounded-xl border border-esy-border bg-esy-background text-sm file:mr-3 file:border-0 file:bg-esy-green-light file:px-4 file:py-2.5 file:font-semibold file:text-esy-green-dark"
      onChange={e => { setFile(e.target.files?.[0] ?? null); setStatus(""); }} />
    <button type="submit" className="btn-secondary disabled:opacity-60" disabled={!file || busy}>
      {busy ? "Indexing…" : "Upload PDF"}
    </button>
    <p role="status">{status}</p>
  </form>;
}
