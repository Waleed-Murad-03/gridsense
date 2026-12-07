import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { cleanup } from "@testing-library/react";
import App from "../../App";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  history.replaceState(null, "", "/");
});

it("opens the knowledge panel from its module and shows a service error with its request ID", async () => {
  const view = render(<App />);
  const link = screen.getByRole("link", { name: "Open Knowledge Assistant" });
  history.replaceState(null, "", link.getAttribute("href")!);
  view.rerender(<App />);
  const fetcher = vi.fn(async () => new Response(JSON.stringify({
    code: "dependency_unavailable", message: "Ranking unavailable.", request_id: "REQ-42",
  }), { status: 503 }));
  vi.stubGlobal("fetch", fetcher);
  fireEvent.change(screen.getByLabelText("Your question"), { target: { value: "What notice is required?" } });
  fireEvent.click(screen.getByRole("button", { name: "Ask question" }));
  expect((await screen.findByRole("alert")).textContent).toContain("REQ-42");
  expect(fetcher).toHaveBeenCalledWith("/api/v1/ask/stream?question=What+notice+is+required%3F",
    expect.objectContaining({ method: "GET", headers: { Accept: "text/event-stream" } }));
});

it("displays a fragmented UTF-8 delta before the terminal answer arrives", async () => {
  history.replaceState(null, "", "/knowledge");
  render(<App />);
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({ start(c) { controller = c; } });
  vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { headers: { "Content-Type": "text/event-stream" } })));
  fireEvent.change(screen.getByLabelText("Your question"), { target: { value: "Notice?" } });
  fireEvent.click(screen.getByRole("button", { name: "Ask question" }));
  const encoder = new TextEncoder();
  const delta = encoder.encode('event: delta\r\ndata: {"text":"Notice · [1]"}\r\n\r\n');
  for (const byte of delta) controller.enqueue(Uint8Array.of(byte));
  expect(await screen.findByText("Notice · [1]")).toBeDefined();
  const answer = { answer: "Notice · [1]", refused: false, citations: [{ document: "SOP-06", title: "Notice",
    section: "1. Notice", page: 1, version: "1.0", effective: "2024-01-01", snippet: "Notice" }] };
  controller.enqueue(encoder.encode("event: answer\ndata: " + JSON.stringify(answer) + "\n\n"));
  controller.close();
  expect(await screen.findByText("Sources (1)")).toBeDefined();
});

it("shows upload for an engineer and sends the selected PDF with their token", async () => {
  history.replaceState(null, "", "/knowledge");
  render(<App />);
  const input = screen.getByLabelText("Bearer token for this session");
  fireEvent.change(input, { target: { value: "h." + btoa('{"role":"operator"}') + ".s" } });
  expect(screen.queryByRole("button", { name: "Upload PDF" })).toBeNull();
  const token = "h." + btoa('{"role":"engineer"}') + ".s";
  fireEvent.change(input, { target: { value: token } });
  const file = new File(["pdf"], "SOP-02-v3.pdf", { type: "application/pdf" });
  const fetcher = vi.fn(async (_path: string, _init: RequestInit) => new Response(
    JSON.stringify({ doc_id: "SOP-02", version: "3.0", active: true }), { status: 201 }));
  vi.stubGlobal("fetch", fetcher);
  fireEvent.change(screen.getByLabelText(/Repository PDF/), { target: { files: [file] } });
  fireEvent.click(screen.getByRole("button", { name: "Upload PDF" }));
  expect(await screen.findByText("SOP-02 v3.0 is searchable.")).toBeDefined();
  const [path, init] = fetcher.mock.calls[0];
  expect(path).toBe("/api/v1/documents/upload");
  expect(init.headers).toEqual({ Authorization: "Bearer " + token, Accept: "application/json" });
  expect((init.body as FormData).get("file")).toBe(file);
});
