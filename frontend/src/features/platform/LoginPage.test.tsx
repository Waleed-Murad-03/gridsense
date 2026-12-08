import "@testing-library/jest-dom/vitest";
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { getAccessToken, getSession } from "../../shared/api/token";
import LoginPage from "./LoginPage";

afterEach(() => {
  cleanup();
  sessionStorage.clear();
  vi.unstubAllGlobals();
});

function reply(body: unknown, status = 200) {
  return Promise.resolve(new Response(JSON.stringify(body), { status }));
}

async function fillAndSubmit(password = "pw") {
  await userEvent.type(screen.getByLabelText("Username"), "operator1");
  await userEvent.type(screen.getByLabelText("Password"), password);
  await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
}

test("a good login saves the session and calls onLogin", async () => {
  const future = new Date(Date.now() + 60 * 60_000).toISOString();
  vi.stubGlobal(
    "fetch",
    vi.fn(() =>
      reply({
        access_token: "tok-123",
        token_type: "bearer",
        expires_at: future,
        role: "operator",
      }),
    ),
  );
  const onLogin = vi.fn();
  render(<LoginPage onLogin={onLogin} />);
  await fillAndSubmit();
  expect(onLogin).toHaveBeenCalled();
  expect(getSession()?.username).toBe("operator1");
  expect(getAccessToken()).toBe("tok-123");
});

test("a wrong password shows the error with the request ID", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(() =>
      reply(
        {
          code: "http_401",
          message: "wrong username or password",
          request_id: "rid-9",
        },
        401,
      ),
    ),
  );
  render(<LoginPage onLogin={vi.fn()} />);
  await fillAndSubmit("bad");
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "wrong username or password",
  );
  expect(screen.getByRole("alert")).toHaveTextContent("rid-9");
  expect(getSession()).toBeNull();
});

test("an expired session counts as logged out", () => {
  sessionStorage.setItem(
    "gridsense.session",
    JSON.stringify({
      token: "old",
      username: "u",
      role: "operator",
      expiresAt: "2000-01-01T00:00:00Z",
    }),
  );
  expect(getSession()).toBeNull();
});
