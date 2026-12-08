/**
 * Where the login token lives in the browser.
 *
 * After login we keep the token in sessionStorage:
 * - it is gone when the browser tab closes (short exposure);
 * - it is never sent automatically like a cookie, so no CSRF risk;
 * - but any script on the page could read it (XSS risk), so we never
 *   log it, never put it in a URL, and the token expires after 60 minutes.
 */

const KEY = "gridsense.session";

export type Session = {
  token: string;
  username: string;
  role: string;
  expiresAt: string;
};

export function saveSession(session: Session): void {
  sessionStorage.setItem(KEY, JSON.stringify(session));
}

export function clearSession(): void {
  sessionStorage.removeItem(KEY);
}

/** The logged-in user, or null if nobody is logged in or the token expired. */
export function getSession(): Session | null {
  try {
    const raw = sessionStorage.getItem(KEY);
    if (!raw) return null;
    const session = JSON.parse(raw) as Session;
    if (new Date(session.expiresAt).getTime() <= Date.now()) {
      clearSession();
      return null;
    }
    return session;
  } catch {
    return null;
  }
}

/** Development token from .env.local (optional), used only when not logged in. */
function devToken(): string | null {
  const sharedToken = import.meta.env.VITE_DEV_API_TOKEN;
  const forecastToken = import.meta.env.VITE_FORECAST_DEV_TOKEN;
  const token =
    typeof sharedToken === "string" && sharedToken.trim()
      ? sharedToken
      : forecastToken;
  return typeof token === "string" && token.trim() ? token.trim() : null;
}

/** The token every API call sends: the login token first, else a dev token. */
export function getAccessToken(): string | null {
  return getSession()?.token ?? devToken();
}

export const usingDevToken = (): boolean =>
  getSession() === null && devToken() !== null;
