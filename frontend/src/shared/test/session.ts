// Test helper (not shipped: only imported by *.test.tsx files).
import { saveSession } from "../api/token";

/** Start a test logged in. The default token is JWT-shaped, so its role can be read back. */
export function logIn(role = "operator", token = "h." + btoa(JSON.stringify({ role })) + ".s"): string {
  saveSession({
    token,
    username: role + "1",
    role,
    expiresAt: new Date(Date.now() + 60 * 60_000).toISOString(),
  });
  return token;
}
