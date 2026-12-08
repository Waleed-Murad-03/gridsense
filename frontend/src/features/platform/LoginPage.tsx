import { useState, type FormEvent } from "react";
import { saveSession } from "../../shared/api/token";

type LoginResponse = {
  access_token: string;
  expires_at: string;
  role: string;
};

/** Login screen. On success it saves the token and reloads the page. */
export default function LoginPage({ onLogin }: { onLogin?: () => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const response = await fetch("/api/v1/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: username.trim(), password }),
      });
      const body = await response.json();
      if (!response.ok) {
        setError(
          `${body.message ?? "Login failed"} (request ${body.request_id ?? "unknown"})`,
        );
        return;
      }
      const result = body as LoginResponse;
      saveSession({
        token: result.access_token,
        username: username.trim(),
        role: result.role,
        expiresAt: result.expires_at,
      });
      if (onLogin) onLogin();
      else window.location.reload();
    } catch {
      setError(
        "The login service could not be reached. Is the platform service running?",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-h-screen bg-esy-dark grid-motif flex items-center justify-center p-6">
      <form onSubmit={submit} className="card w-full max-w-sm p-6">
        <p className="eyebrow">GridSense control room</p>
        <h1 className="mt-2 text-2xl font-bold">Sign in</h1>

        <label
          className="mt-6 block text-sm font-medium"
          htmlFor="login-username"
        >
          Username
        </label>
        <input
          id="login-username"
          className="mt-1 w-full rounded border border-esy-border px-3 py-2"
          autoComplete="username"
          value={username}
          onChange={(e) => setUsername(e.target.value)}
          required
        />

        <label
          className="mt-4 block text-sm font-medium"
          htmlFor="login-password"
        >
          Password
        </label>
        <input
          id="login-password"
          type="password"
          className="mt-1 w-full rounded border border-esy-border px-3 py-2"
          autoComplete="current-password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          required
        />

        {error && (
          <p role="alert" className="mt-4 text-sm text-red-700">
            {error}
          </p>
        )}

        <button
          type="submit"
          className="btn-primary mt-6 w-full"
          disabled={busy}
        >
          {busy ? "Signing in..." : "Sign in"}
        </button>
        <p className="mt-4 text-xs text-esy-muted">
          Demo users: operator1, engineer1, planner1, admin1.
        </p>
      </form>
    </div>
  );
}
