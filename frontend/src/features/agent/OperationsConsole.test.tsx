import "@testing-library/jest-dom/vitest";
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import OperationsConsole from "./OperationsConsole";

const RUN = {
  run_id: "R-1",
  status: "pending_approval",
  created_at: "2026-12-07T10:00:00Z",
  priority_score: 3.98,
  priority_band: "P3",
  action: "dispatch_crew",
  complaint: { text: "No power at Harbour Road", area_text: "Harbour Road" },
  plan: {
    action: "dispatch_crew",
    feeder_id: "F03",
    zone: "Z1",
    crew_id: "C06",
    priority_score: 3.98,
    priority_band: "P3",
    priority_breakdown: { customers: 3.93 },
    situation: "F03 outage.",
    evidence: [],
    gaps: [],
    rules_applied: [],
  },
  steps: [],
  escalation_reason: null,
  model: "fake",
  decided_by: null,
  dispatch_id: null,
};

function reply(body: unknown, status = 200) {
  return Promise.resolve(new Response(JSON.stringify(body), { status }));
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

test("approve needs a name and sends it to the agent", async () => {
  const fetchMock = vi
    .spyOn(globalThis, "fetch")
    .mockImplementation((url, options) => {
      const path = String(url);
      if (path === "/api/v1/runs") return reply({ items: [RUN] });
      if (path === "/api/v1/runs/R-1") return reply(RUN);
      if (path.endsWith("/approve")) {
        return reply({
          ...RUN,
          status: "approved",
          decided_by: "Waleed",
          dispatch_id: "D-R-1",
        });
      }
      throw new Error(`unexpected ${path} ${options?.method}`);
    });

  render(<OperationsConsole />);
  await userEvent.click(await screen.findByText(/Dispatch crew/));
  const approve = await screen.findByRole("button", { name: "Approve" });
  expect(approve).toBeDisabled();

  await userEvent.type(screen.getByLabelText("Your name"), "Waleed");
  await userEvent.click(approve);

  expect(await screen.findByText(/dispatch D-R-1/)).toBeInTheDocument();
  const approveCall = fetchMock.mock.calls.find(([url]) =>
    String(url).endsWith("/approve"),
  );
  expect(JSON.parse(String(approveCall?.[1]?.body))).toEqual({
    decision: "approve",
    approved_by: "Waleed",
  });
});

test("shows the shared error message when the agent is down", async () => {
  vi.spyOn(globalThis, "fetch").mockImplementation(() =>
    reply({ code: "http_503", message: "down", request_id: "abc" }, 503),
  );
  render(<OperationsConsole />);
  expect(await screen.findByRole("alert")).toHaveTextContent("request abc");
});
