import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { cleanup } from "@testing-library/react";
import App from "../../App";
import { saveSession } from "../../shared/api/token";

// App shows the login screen first, so these tests start logged in.
beforeEach(() => {
  saveSession({
    token: "test-token",
    username: "engineer1",
    role: "engineer",
    expiresAt: new Date(Date.now() + 60 * 60_000).toISOString(),
  });
});

afterEach(() => {
  cleanup();
  sessionStorage.clear();
  vi.unstubAllGlobals();
  history.replaceState(null, "", "/");
});

it("opens the knowledge panel from its module and shows a service error with its request ID", async () => {
  const view = render(<App />);
  const link = screen.getByRole("link", { name: "Open Knowledge Assistant" });
  history.replaceState(null, "", link.getAttribute("href")!);
  view.rerender(<App />);
  const fetcher = vi.fn(
    async () =>
      new Response(
        JSON.stringify({
          code: "not_ready",
          message: "Ranking unavailable.",
          request_id: "REQ-42",
        }),
        { status: 503 },
      ),
  );
  vi.stubGlobal("fetch", fetcher);
  fireEvent.change(screen.getByLabelText("Your question"), {
    target: { value: "What notice is required?" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Ask question" }));
  expect((await screen.findByRole("alert")).textContent).toContain("REQ-42");
  expect(fetcher).toHaveBeenCalledWith(
    "/api/v1/ask/stream?question=What+notice+is+required%3F",
    expect.objectContaining({
      method: "GET",
      headers: { Accept: "text/event-stream" },
    }),
  );
});

const source = {
  document: "SOP-06",
  title: "Planned Maintenance Notification",
  section: "2. Notice",
  page: 1,
  version: "1.0",
  effective: "2023-06-01",
  snippet: "notified at least 48 hours in advance",
  chunk_id: "CK-1",
  text: "2.1 Affected consumers must be notified at least 48 hours in advance.",
};

function openStream() {
  history.replaceState(null, "", "/knowledge");
  render(<App />);
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      controller = c;
    },
  });
  const fetcher = vi.fn(
    async (_path: string, _init?: RequestInit) =>
      new Response(body, { headers: { "Content-Type": "text/event-stream" } }),
  );
  vi.stubGlobal("fetch", fetcher);
  fireEvent.change(screen.getByLabelText("Your question"), {
    target: { value: "Notice?" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Ask question" }));
  const encoder = new TextEncoder();
  const send = (event: string, data: unknown) =>
    controller.enqueue(
      encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`),
    );
  return { controller, encoder, send, fetcher };
}

it("streams verified sentences with clickable citations that open the passage and its PDF page", async () => {
  const { controller, encoder, send, fetcher } = openStream();
  const delta = encoder.encode(
    `event: delta\r\ndata: ${JSON.stringify({ text: "Give 48 hours · notice. [1]", citations: [source] })}\r\n\r\n`,
  );
  for (const byte of delta) controller.enqueue(Uint8Array.of(byte)); // fragmented UTF-8
  const chip = await screen.findByRole("button", {
    name: "Source 1: SOP-06, page 1",
  });
  expect(screen.getByText(/Give 48 hours · notice\./)).toBeDefined();
  send("answer", {
    answer: "Give 48 hours · notice. [1]",
    refused: false,
    reason: "grounded",
    citations: [source],
  });
  controller.close();
  fireEvent.click(chip);
  expect(
    (await screen.findByText("notified at least 48 hours in advance")).tagName,
  ).toBe("MARK");
  fetcher.mockImplementation(
    async () =>
      new Response(new Blob(["%PDF"]), {
        headers: { "Content-Type": "application/pdf" },
      }),
  );
  const tab = { location: { replace: vi.fn() }, close: vi.fn() };
  vi.stubGlobal(
    "open",
    vi.fn(() => tab),
  );
  vi.stubGlobal(
    "URL",
    class extends URL {
      static createObjectURL = () => "blob:pdf";
      static revokeObjectURL = () => {};
    },
  );
  fireEvent.click(screen.getByRole("button", { name: "Open PDF at page 1" }));
  await vi.waitFor(() =>
    expect(tab.location.replace).toHaveBeenCalledWith("blob:pdf#page=1"),
  );
  expect(fetcher).toHaveBeenLastCalledWith(
    "/api/v1/documents/SOP-06/1.0/file",
    expect.objectContaining({ headers: { Accept: "application/pdf" } }),
  );
});

it("replaces streamed sentences with a clear refusal when the answer is withdrawn", async () => {
  const { controller, send } = openStream();
  send("delta", { text: "Give 48 hours notice. [1]", citations: [source] });
  await screen.findByText(/Give 48 hours notice\./);
  send("answer", {
    answer: "I cannot find that",
    refused: true,
    reason: "unsupported_claim",
    citations: [],
  });
  controller.close();
  expect(await screen.findByText("I cannot find that")).toBeDefined();
  expect(
    screen.getByText(/could not be matched to the cited passages/),
  ).toBeDefined();
  expect(screen.queryByText(/Give 48 hours notice\./)).toBeNull();
});

it("asks for confirmation before sending feedback, then sends it once", async () => {
  const { controller, send, fetcher } = openStream();
  send("answer", {
    answer: "I cannot find that",
    refused: true,
    reason: "not_in_passages",
    citations: [],
    request_id: "REQ-9",
  });
  controller.close();
  fireEvent.click(await screen.findByRole("button", { name: "Not helpful" }));
  expect(fetcher).toHaveBeenCalledTimes(1); // nothing sent before confirmation
  expect(
    screen.getByRole("group", { name: "Confirm feedback" }).textContent,
  ).toContain("Send “Not helpful”");
  fireEvent.change(screen.getByLabelText("Comment (optional)"), {
    target: { value: " SOP-06 covers this. " },
  });
  let finish!: (r: Response) => void;
  fetcher.mockImplementation(
    () =>
      new Promise<Response>((resolve) => {
        finish = resolve;
      }),
  );
  fireEvent.click(screen.getByRole("button", { name: "Send feedback" }));
  expect(
    screen.getByRole("button", { name: "Sending…" }).hasAttribute("disabled"),
  ).toBe(true);
  finish(
    new Response(
      JSON.stringify({
        request_id: "REQ-9",
        helpful: false,
        comment: "SOP-06 covers this.",
        updated_at: "2026-12-07T20:00:00Z",
      }),
    ),
  );
  expect(
    await screen.findByText("Recorded as “Not helpful”. Change it?"),
  ).toBeDefined();
  expect(fetcher).toHaveBeenCalledTimes(2);
  const [path, init] = fetcher.mock.calls[1];
  expect(path).toBe("/api/v1/ask/REQ-9/feedback");
  expect(init).toMatchObject({
    method: "PUT",
    body: JSON.stringify({ helpful: false, comment: "SOP-06 covers this." }),
  });
});

it("shows a failure during the stream with its request ID", async () => {
  const { controller, send } = openStream();
  send("delta", { text: "Give 48 hours notice. [1]", citations: [source] });
  send("error", {
    code: "not_ready",
    message: "Gemini request failed.",
    request_id: "REQ-7",
  });
  controller.close();
  expect((await screen.findByRole("alert")).textContent).toBe(
    "Gemini request failed. Request ID REQ-7",
  );
});

it("shows upload for an engineer and sends the selected PDF with their token", async () => {
  history.replaceState(null, "", "/knowledge");
  render(<App />);
  const input = screen.getByLabelText("Bearer token for this session");
  fireEvent.change(input, {
    target: { value: "h." + btoa('{"role":"operator"}') + ".s" },
  });
  expect(screen.queryByRole("button", { name: "Upload PDF" })).toBeNull();
  const token = "h." + btoa('{"role":"engineer"}') + ".s";
  fireEvent.change(input, { target: { value: token } });
  const file = new File(["pdf"], "SOP-02-v3.pdf", { type: "application/pdf" });
  const fetcher = vi.fn(
    async (_path: string, _init: RequestInit) =>
      new Response(
        JSON.stringify({ doc_id: "SOP-02", version: "3.0", active: true }),
        { status: 201 },
      ),
  );
  vi.stubGlobal("fetch", fetcher);
  fireEvent.change(screen.getByLabelText(/Repository PDF/), {
    target: { files: [file] },
  });
  fireEvent.click(screen.getByRole("button", { name: "Upload PDF" }));
  expect(await screen.findByText("SOP-02 v3.0 is searchable.")).toBeDefined();
  const [path, init] = fetcher.mock.calls[0];
  expect(path).toBe("/api/v1/documents/upload");
  expect(init.headers).toEqual({
    Authorization: "Bearer " + token,
    Accept: "application/json",
  });
  expect((init.body as FormData).get("file")).toBe(file);
});
