import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { todayInKolkata } from "./components/inspectionDate";
import { afterEach, describe, expect, it, vi } from "vitest";

import { logIn } from "../../shared/test/session";
import { AnomalyInbox } from "./AnomalyInbox";
import type { AnomalyItem, FeedbackRequest, FeedbackStatus, InspectionOutcome, MeterHistoryDay } from "./types";

const SCORED_AT = "2026-12-06T19:05:39Z";

const ITEMS = [
  {
    meter_id: "M000001",
    feeder_id: "F01",
    category: "household",
    score: 0.94,
    rank: 1,
    reasons: ["zero_streak_max", "peer_z"],
    model_version: "ranker-v2",
    run_id: "run-2026-12-05",
    scored_at: SCORED_AT,
  },
  {
    meter_id: "M000007",
    feeder_id: "F07",
    category: "commercial",
    score: 0.81,
    rank: 7,
    reasons: ["load_factor"],
    model_version: "ranker-v2",
    run_id: "run-2026-12-05",
    scored_at: SCORED_AT,
  },
];

const outcomes: {
  outcome: InspectionOutcome;
  button: string;
  tableStatus: string;
}[] = [
  { outcome: "confirmed", button: "Confirm anomaly", tableStatus: "Confirmed" },
  { outcome: "false_positive", button: "False positive", tableStatus: "False positive" },
];

function jsonResponse(body: unknown, status = 200, requestId = "anomaly-test-id") {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      "X-Request-ID": requestId,
    },
  });
}

function renderInbox() {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, gcTime: 0 },
      mutations: { retry: false },
    },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <AnomalyInbox />
    </QueryClientProvider>,
  );
}

function mockApi(options: {
  items?: (typeof ITEMS[number] & Pick<AnomalyItem, "selection_method">)[];
  listError?: boolean;
  readingsThrough?: string;
  postCreated?: boolean;
  postResponse?: () => Promise<Response>;
  history?: MeterHistoryDay[];
  historyResponse?: () => Promise<Response>;
  feedbackResponse?: () => Promise<Response>;
} = {}) {
  logIn("operator", "operator-test-token");
  const savedFeedback = new Map<string, FeedbackStatus>();
  const calls: {
    lists: string[];
    feedbackReads: string[][];
    posts: { path: string; body: FeedbackRequest }[];
  } = { lists: [], feedbackReads: [], posts: [] };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, init?: RequestInit) => {
      const url = new URL(input, "http://localhost");
      const path = url.pathname.replace(/^\/anomaly-api/, "");

      if (path === "/model-info") {
        return jsonResponse({
          service: "anomaly",
          version: "1.0.0",
          model_version: "ranker-v2",
          stub: false,
        });
      }

      if (path === "/api/v1/anomalies" && init?.method !== "POST") {
        calls.lists.push(url.pathname + url.search);
        if (options.listError) {
          return jsonResponse(
            {
              code: "score_data_unavailable",
              message: "score output is unavailable",
              request_id: "request-rankings-503",
            },
            503,
            "request-rankings-503",
          );
        }
        const topK = Number(url.searchParams.get("top_k"));
        const since = url.searchParams.get("since");
        const allItems = options.items ?? ITEMS;
        const matchingItems = since
          ? allItems.filter((item) => Date.parse(item.scored_at) >= Date.parse(since))
          : allItems;
        return jsonResponse({
          items: matchingItems.slice(0, topK),
          model_version: "ranker-v2",
          readings_through: options.readingsThrough,
        });
      }

      if (path === "/api/v1/anomalies/feedback-status") {
        const ids = url.searchParams.getAll("meter_ids");
        calls.feedbackReads.push(ids);
        return options.feedbackResponse?.() ?? jsonResponse({
          items: ids.flatMap((id) => savedFeedback.get(id) ?? []),
        });
      }

      const detailMatch = /^\/api\/v1\/anomalies\/(M\d{6})$/.exec(path);
      if (detailMatch) {
        const item = (options.items ?? ITEMS).find(
          (candidate) => candidate.meter_id === detailMatch[1],
        );
        return jsonResponse({
          meter_id: detailMatch[1],
          feeder_id: item?.feeder_id ?? "F01",
          category: item?.category ?? "household",
          sanctioned_kw: 5,
          score: item?.score ?? 0.94,
          rank: item?.rank ?? 1,
          reasons: ["zero_streak_max", "peer_z"],
          features: { peer_z: -2.7, load_factor: 0.12 },
        });
      }

      const historyMatch = /^\/api\/v1\/anomalies\/(M\d{6})\/history$/.exec(path);
      if (historyMatch) {
        return options.historyResponse?.() ?? jsonResponse({
          meter_id: historyMatch[1],
          days: options.history ?? [],
        });
      }

      const feedbackMatch = /^\/api\/v1\/anomalies\/(M\d{6})\/feedback$/.exec(path);
      if (feedbackMatch && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as FeedbackRequest;
        calls.posts.push({ path, body });
        const response = await (options.postResponse?.() ?? jsonResponse({
          inspection_id: "label-123",
          label_id: "label-123",
          status: "recorded",
          created: options.postCreated ?? true,
          used_for_training: body.outcome !== "access_denied",
        }));
        if (response.ok) {
          savedFeedback.set(feedbackMatch[1], {
            meter_id: feedbackMatch[1], outcome: body.outcome, inspected_on: body.inspected_on,
          });
        }
        return response;
      }
      return jsonResponse(
        { code: "not_found", message: "route not found", request_id: "request-404" },
        404,
      );
    }),
  );
  return calls;
}

afterEach(() => {
  cleanup();
  sessionStorage.clear();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  window.history.replaceState(null, "", "/");
});

describe("AnomalyInbox", () => {
  it("renders real ranking/detail fields and degrades honestly without history", async () => {
    mockApi();
    renderInbox();

    expect(await screen.findByRole("heading", {
      name: "M000001 · household · F01",
    })).toBeInTheDocument();
    expect(screen.getByText("Model version ranker-v2")).toBeInTheDocument();
    expect(screen.getByLabelText("Model information")).not.toHaveTextContent("run-2026-12-05");
    expect(screen.getAllByText("0.94").length).toBeGreaterThan(0);
    const firstRow = screen.getByRole("row", { name: /M000001/ });
    expect(within(firstRow).getByText("Longest near-zero streak")).toBeInTheDocument();
    expect(screen.getByText("peer z", { selector: "dt" })).toBeInTheDocument();
    expect(await screen.findByText("No historical readings are available for this meter.")).toBeInTheDocument();
    expect(screen.getByText("Readings through unavailable")).toBeInTheDocument();
    expect(await within(firstRow).findByText("No saved feedback")).toBeInTheDocument();
  });

  it("only offers confirmed anomaly and false positive feedback", async () => {
    mockApi();
    renderInbox();
    await screen.findByRole("heading", { name: "M000001 · household · F01" });

    expect(screen.getByRole("button", { name: "Confirm anomaly" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "False positive" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "No issue" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Access denied" })).not.toBeInTheDocument();
  });

  it("filters by feeder and top K", async () => {
    const calls = mockApi();
    renderInbox();
    await screen.findByRole("heading", { name: "M000001 · household · F01" });

    await userEvent.selectOptions(screen.getByLabelText("Feeder"), "F07");
    expect(calls.lists).toEqual(["/anomaly-api/api/v1/anomalies?top_k=40&selection=inspection_queue"]);
    expect(await screen.findByRole("heading", {
      name: "M000007 · commercial · F07",
    })).toBeInTheDocument();
    expect(await screen.findByText("M000007")).toBeInTheDocument();

    const topK = screen.getByLabelText("Top K (inspection capacity)");
    await userEvent.clear(topK);
    await userEvent.type(topK, "1");
    await waitFor(() =>
      expect(calls.lists).toContain("/anomaly-api/api/v1/anomalies?top_k=1&selection=inspection_queue"),
    );
    expect(screen.getByText(/With Top K below 20/)).toBeInTheDocument();
  });

  it("restores the selected feeder, Top K, and scoring date before fetching on reload", async () => {
    window.history.replaceState(null, "", "/anomalies?ref=demo#queue");
    const calls = mockApi();
    const inbox = renderInbox();
    await screen.findByRole("row", { name: /M000001/ });

    await userEvent.selectOptions(screen.getByLabelText("Feeder"), "F07");
    fireEvent.change(screen.getByLabelText("Top K (inspection capacity)"), { target: { value: "12" } });
    fireEvent.change(screen.getByLabelText("Scored since (IST)"), { target: { value: "2026-12-07" } });
    const filteredRequest = "/anomaly-api/api/v1/anomalies?top_k=12&selection=inspection_queue&since=2026-12-07T00%3A00%3A00%2B05%3A30";
    await waitFor(() => expect(calls.lists).toContain(filteredRequest));
    expect(Object.fromEntries(new URLSearchParams(window.location.search))).toEqual({
      ref: "demo", feeder: "F07", top_k: "12", since: "2026-12-07",
    });
    expect(window.location.hash).toBe("#queue");

    inbox.unmount();
    calls.lists.length = 0;
    renderInbox();

    expect(screen.getByLabelText("Feeder")).toHaveValue("F07");
    expect(screen.getByLabelText("Top K (inspection capacity)")).toHaveValue(12);
    expect(screen.getByLabelText("Scored since (IST)")).toHaveValue("2026-12-07");
    expect(await screen.findByRole("row", { name: /M000007/ })).toBeInTheDocument();
    expect(screen.queryByRole("row", { name: /M000001/ })).not.toBeInTheDocument();
    expect(calls.lists).toEqual([filteredRequest]);
  });

  it("uses the default filters when the URL contains invalid values", async () => {
    window.history.replaceState(null, "", "/anomalies?feeder=F00&top_k=201&since=2026-02-30");
    const calls = mockApi();
    renderInbox();

    expect(screen.getByLabelText("Feeder")).toHaveValue("");
    expect(screen.getByLabelText("Top K (inspection capacity)")).toHaveValue(40);
    expect(screen.getByLabelText("Scored since (IST)")).toHaveValue("");
    expect(await screen.findByRole("row", { name: /M000001/ })).toBeInTheDocument();
    expect(calls.lists).toEqual(["/anomaly-api/api/v1/anomalies?top_k=40&selection=inspection_queue"]);
  });

  it("filters within the returned inspection queue without drawing another sample", async () => {
    const rankedItems = [
      { ...ITEMS[0], rank: 1 },
      { ...ITEMS[1], meter_id: "M000002", feeder_id: "F02", rank: 2 },
      { ...ITEMS[1], meter_id: "M000003", feeder_id: "F07", rank: 3 },
      { ...ITEMS[1], meter_id: "M000004", feeder_id: "F07", rank: 4 },
    ];
    const calls = mockApi({ items: rankedItems });
    renderInbox();
    await screen.findByRole("heading", { name: "M000001 · household · F01" });

    await userEvent.clear(screen.getByLabelText("Top K (inspection capacity)"));
    await userEvent.type(screen.getByLabelText("Top K (inspection capacity)"), "3");
    await waitFor(() =>
      expect(calls.lists).toContain("/anomaly-api/api/v1/anomalies?top_k=3&selection=inspection_queue"),
    );
    await userEvent.selectOptions(screen.getByLabelText("Feeder"), "F07");

    const selectedMeterRow = await screen.findByRole("row", { name: /M000003/ });
    expect(within(selectedMeterRow).getByText("3")).toBeInTheDocument();
    expect(screen.queryByRole("row", { name: /M000004/ })).not.toBeInTheDocument();
    expect(calls.lists).toEqual([
      "/anomaly-api/api/v1/anomalies?top_k=40&selection=inspection_queue",
      "/anomaly-api/api/v1/anomalies?top_k=3&selection=inspection_queue",
    ]);
  });

  it.each([["2024-09-30", "30 Sept 2024"], ["2024-12-31", "31 Dec 2024"]])(
    "shows the published readings cutoff %s and generation time as read-only dates",
    async (readingsThrough, label) => {
      mockApi({ readingsThrough });
      renderInbox();

      const cutoff = await screen.findByText(label);
      const generationTime = screen.getByText(/7 Dec 2026/);
      const meta = screen.getByLabelText("Model information");
      expect(meta).toHaveTextContent("Readings through");
      expect(meta).toHaveTextContent("Scores generated");
      expect(cutoff).toHaveAttribute("datetime", readingsThrough);
      expect(generationTime).toHaveAttribute("datetime", SCORED_AT);
      expect(screen.getByLabelText("Scored since (IST)")).toBeEnabled();
    },
  );

  it("filters the queue by IST scoring date while keeping both published dates visible", async () => {
    const calls = mockApi({ readingsThrough: "2024-09-30" });
    renderInbox();
    expect(await screen.findByRole("row", { name: /M000001/ })).toBeInTheDocument();
    const since = screen.getByLabelText("Scored since (IST)");

    fireEvent.change(since, { target: { value: "2026-12-07" } });
    await waitFor(() => expect(calls.lists.some((url) => url.includes("since=2026-12-07T00%3A00%3A00%2B05%3A30"))).toBe(true));
    expect(await screen.findByRole("row", { name: /M000001/ })).toBeInTheDocument();

    fireEvent.change(since, { target: { value: "2026-12-08" } });
    expect(await screen.findByText(/no scores generated on or after 2026-12-08 IST/)).toBeInTheDocument();
    expect(screen.getByText("30 Sept 2024")).toHaveAttribute("datetime", "2024-09-30");
    expect(await screen.findByText(/7 Dec 2026/)).toHaveAttribute("datetime", SCORED_AT);
    expect(screen.queryByRole("table")).not.toBeInTheDocument();

    fireEvent.change(since, { target: { value: "" } });
    expect(await screen.findByRole("row", { name: /M000001/ })).toBeInTheDocument();
  });

  it("shows ranked picks and marks the five random audit rows without changing their ranks", async () => {
    const items = Array.from({ length: 40 }, (_, index) => ({
      ...ITEMS[0],
      meter_id: `M${String(index + 1).padStart(6, "0")}`,
      rank: index < 35 ? index + 1 : index + 10,
      selection_method: index < 35 ? "top_ranked" as const : "random_exploration" as const,
    }));
    mockApi({ items });
    renderInbox();

    expect(await screen.findAllByText("Random audit")).toHaveLength(5);
    expect(screen.getAllByText("Ranked pick")).toHaveLength(35);
    expect(within(screen.getByRole("row", { name: /M000036/ })).getByText("45")).toBeInTheDocument();
  });

  it("loads the selected meter's details from a row cell or the keyboard", async () => {
    mockApi();
    renderInbox();
    await screen.findByRole("heading", {
      name: "M000001 · household · F01",
    });

    const row = screen.getByRole("row", { name: /M000007/ });
    await userEvent.click(within(row).getByRole("cell", { name: "commercial" }));

    expect(await screen.findByRole("heading", {
      name: "M000007 · commercial · F07",
    })).toBeInTheDocument();

    const firstMeter = screen.getByRole("button", { name: "M000001" });
    firstMeter.focus();
    await userEvent.keyboard("{Enter}");
    expect(await screen.findByRole("heading", {
      name: "M000001 · household · F01",
    })).toBeInTheDocument();
    expect(firstMeter).toHaveAttribute("aria-pressed", "true");
  });

  it("validates top-K as an integer from 1 through 200", async () => {
    mockApi();
    renderInbox();
    await screen.findByRole("heading", { name: "M000001 · household · F01" });
    const topK = screen.getByLabelText("Top K (inspection capacity)");
    fireEvent.change(topK, { target: { value: "201" } });
    expect(topK).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByText("Top K must be an integer from 1 to 200.")).toBeInTheDocument();
  });

  it("shows loading, empty, and error states with request IDs", async () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})));
    renderInbox();
    expect(await screen.findByText("Loading ranked anomaly scores…")).toBeInTheDocument();
  });

  it("renders an empty queue", async () => {
    mockApi({ items: [] });
    renderInbox();
    expect(await screen.findByText("No anomaly records were returned for any feeder.")).toBeInTheDocument();
  });

  it("shows API error detail and request ID", async () => {
    mockApi({ listError: true });
    renderInbox();
    const alert = await screen.findByRole("alert", {}, { timeout: 5000 });
    expect(alert).toHaveTextContent("score output is unavailable");
    expect(alert).toHaveTextContent("request-rankings-503");
    expect(within(alert).getByRole("button", { name: "Retry" })).toBeInTheDocument();
  });

  it("shows a retry action when the anomaly service cannot be reached", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    renderInbox();
    const alert = await screen.findByRole("alert", {}, { timeout: 5000 });
    expect(alert).toHaveTextContent("The service could not be reached.");
    expect(within(alert).getByRole("button", { name: "Retry" })).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it.each(outcomes)(
    "confirms and submits $outcome feedback, then reloads the saved status",
    async ({ outcome, button, tableStatus }) => {
      const calls = mockApi();
      const inbox = renderInbox();
      await screen.findByRole("heading", { name: "M000001 · household · F01" });
      await userEvent.click(screen.getByRole("button", { name: button }));

      const dialog = screen.getByRole("dialog");
      if (outcome === "access_denied") {
        expect(dialog).toHaveTextContent("not used as a supervised training label");
      }
      await userEvent.type(within(dialog).getByLabelText("Inspector"), "INS-17");
      const inspectedOn = within(dialog).getByLabelText("Inspected on");
      expect(inspectedOn.getAttribute("value")).toMatch(/^\d{4}-\d{2}-\d{2}$/);
      await userEvent.click(within(dialog).getByRole("button", { name: "Confirm and save" }));

      await waitFor(() => expect(calls.posts).toHaveLength(1));
      expect(calls.posts[0].path).toBe("/api/v1/anomalies/M000001/feedback");
      expect(calls.posts[0].body).toMatchObject({
        outcome,
        inspector: "INS-17",
      });
      expect(calls.posts[0].body.inspected_on).toEqual(expect.stringMatching(/^\d{4}-\d{2}-\d{2}$/));
      const row = screen.getByRole("row", { name: /M000001/ });
      expect(await within(row).findByText(tableStatus)).toBeInTheDocument();
      expect(screen.getByText("Feedback saved.")).toBeInTheDocument();
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
      expect(calls.feedbackReads[0]).toEqual(["M000001", "M000007"]);

      inbox.unmount();
      renderInbox();
      const reloadedRow = await screen.findByRole("row", { name: /M000001/ });
      expect(await within(reloadedRow).findByText(tableStatus)).toBeInTheDocument();
      expect(screen.queryByText("Feedback saved.")).not.toBeInTheDocument();
    },
  );

  it("keeps the queue usable when saved inspection status is unavailable", async () => {
    const feedbackResponse = vi.fn()
      .mockResolvedValueOnce(jsonResponse({
        code: "feedback_storage_unavailable", message: "Storage unavailable", request_id: "feedback-503",
      }, 503))
      .mockImplementationOnce(async () => jsonResponse({ items: [] }));
    mockApi({ feedbackResponse });
    renderInbox();

    const alert = await screen.findByRole("alert");
    const row = screen.getByRole("row", { name: /M000001/ });
    expect(within(row).getByText("Status unavailable")).toBeInTheDocument();
    expect(within(row).queryByText("No saved feedback")).not.toBeInTheDocument();
    await userEvent.click(within(alert).getByRole("button", { name: "Retry" }));
    expect(await within(row).findByText("No saved feedback")).toBeInTheDocument();
  });

  it("defaults inspection dates at Kolkata midnight", () => {
    expect(todayInKolkata(new Date("2024-09-30T18:29:59Z"))).toBe("2024-09-30");
    expect(todayInKolkata(new Date("2024-09-30T18:30:00Z"))).toBe("2024-10-01");
  });

  it("opens, navigates and closes the feedback confirmation with the keyboard", async () => {
    const calls = mockApi();
    const keyboard = userEvent.setup();
    renderInbox();
    const trigger = await screen.findByRole("button", { name: "Confirm anomaly" });
    trigger.focus();
    await keyboard.keyboard("{Enter}");
    const dialog = screen.getByRole("dialog");
    const inspector = within(dialog).getByLabelText("Inspector");
    expect(inspector).toHaveFocus();
    await keyboard.tab({ shift: true });
    expect(within(dialog).getByRole("button", { name: "Cancel" })).toHaveFocus();
    await keyboard.tab();
    expect(inspector).toHaveFocus();
    await keyboard.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await waitFor(() => expect(trigger).toHaveFocus());
    expect(calls.posts).toHaveLength(0);
  });

  it("prevents a second click while feedback is being submitted", async () => {
    let finishRequest: ((response: Response) => void) | undefined;
    const calls = mockApi({
      postResponse: () =>
        new Promise<Response>((resolve) => {
          finishRequest = resolve;
        }),
    });
    renderInbox();
    await screen.findByRole("heading", { name: "M000001 · household · F01" });
    await userEvent.click(screen.getByRole("button", { name: "Confirm anomaly" }));
    const dialog = screen.getByRole("dialog");
    await userEvent.type(within(dialog).getByLabelText("Inspector"), "INS-17");
    await userEvent.click(within(dialog).getByRole("button", { name: "Confirm and save" }));

    await waitFor(() => expect(calls.posts).toHaveLength(1));
    const saving = within(dialog).getByRole("button", { name: "Saving…" });
    expect(saving).toBeDisabled();
    await userEvent.click(saving);
    expect(calls.posts).toHaveLength(1);

    finishRequest?.(
      jsonResponse({
        inspection_id: "label-123",
        label_id: "label-123",
        status: "recorded",
        created: true,
        used_for_training: true,
      }),
    );
    expect(await screen.findByText("Confirmed")).toBeInTheDocument();
  });

  it("shows the backend's idempotent-retry response without creating a new label", async () => {
    mockApi({ postCreated: false });
    renderInbox();
    await screen.findByRole("heading", {
      name: "M000001 · household · F01",
    });
    await userEvent.click(screen.getByRole("button", { name: "False positive" }));
    const dialog = screen.getByRole("dialog");
    await userEvent.type(within(dialog).getByLabelText("Inspector"), "INS-17");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Confirm and save" }),
    );

    expect(await screen.findByText("Inspection already recorded.")).toBeInTheDocument();
    expect(screen.getByText(/Label ID: label-123/)).toBeInTheDocument();
  });

  it("draws the chart only from history returned by the API", async () => {
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(720);
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(205);
    vi.stubGlobal("ResizeObserver", class {
      observe() {}
      disconnect() {}
    });
    const readings = [
      { day: "2024-01-01", consumption_kwh: 0, peer_lower_kwh: 1, peer_upper_kwh: 3, peer_count: 5 },
      { day: "2024-01-02", consumption_kwh: 5, peer_lower_kwh: 2, peer_upper_kwh: 4, peer_count: 6 },
      { day: "2024-01-03", consumption_kwh: null, peer_lower_kwh: null, peer_upper_kwh: null, peer_count: 4 },
      { day: "2024-01-04", consumption_kwh: 3, peer_lower_kwh: 1, peer_upper_kwh: 3, peer_count: 5 },
      { day: "2024-01-05", consumption_kwh: 7, peer_lower_kwh: 2, peer_upper_kwh: 4, peer_count: 6 },
    ];
    mockApi({
      history: readings,
    });
    renderInbox();
    const chart = await screen.findByRole("img", {
      name: "Daily meter consumption and peer range",
    });
    expect(screen.getByText("This meter")).toBeInTheDocument();
    expect(screen.getByText("Peer range (25th–75th percentile)")).toBeInTheDocument();
    expect(screen.getByText("Some dates have too few valid peers.")).toBeInTheDocument();
    await waitFor(() => {
      expect(chart.querySelector(".recharts-line-curve")?.getAttribute("d")?.match(/M/g)).toHaveLength(2);
      expect(chart.querySelector("path.recharts-area-area")?.getAttribute("d")?.match(/M/g)).toHaveLength(2);
    });
  });

  it("shows history loading, failure and a retry without hiding meter detail", async () => {
    let resolveHistory!: (response: Response) => void;
    const pending = new Promise<Response>((resolve) => { resolveHistory = resolve; });
    const historyResponse = vi.fn()
      .mockReturnValueOnce(pending)
      .mockImplementationOnce(async () => jsonResponse({ meter_id: "M000001", days: [] }));
    mockApi({ historyResponse });
    renderInbox();

    expect(await screen.findByText("Loading daily consumption and peer range…")).toBeInTheDocument();
    resolveHistory(jsonResponse({
      code: "history_data_unavailable", message: "History file missing.", request_id: "history-503",
    }, 503));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Could not load daily consumption and peer range.");
    expect(screen.getByRole("heading", { name: /M000001.*household/ })).toBeInTheDocument();
    await userEvent.click(within(alert).getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("No historical readings are available for this meter.")).toBeInTheDocument();
  });

  it("reports insufficient meter and peer readings without a chart", async () => {
    mockApi({ history: [
      { day: "2024-01-01", consumption_kwh: null, peer_lower_kwh: null, peer_upper_kwh: null, peer_count: 4 },
    ] });
    renderInbox();

    expect(await screen.findByText("No dates have 24 valid readings for this meter.")).toBeInTheDocument();
    expect(screen.getByText("Too few valid peers to show a range on any date.")).toBeInTheDocument();
    expect(screen.queryByRole("img", { name: "Daily meter consumption and peer range" })).not.toBeInTheDocument();
  });
});
