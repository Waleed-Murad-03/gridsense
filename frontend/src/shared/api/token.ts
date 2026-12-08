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

/** The token every API call sends, or null when nobody is logged in. */
export function getAccessToken(): string | null {
  return getSession()?.token ?? null;
}
