// Where the access token comes from.
//
// DEVELOPMENT ONLY: the Platform login (POST /api/v1/auth/login) is not built yet, so the
// token is read from VITE_FORECAST_DEV_TOKEN in frontend/.env.local (git-ignored).
// Make one with:  cd services/forecast; python -m app.core.auth --role operator --minutes 480
//
// LATER: replace getAccessToken() with the token from the Platform login (kept in memory by
// the app shell). Nothing else in the forecast feature needs to change.
// Rules: the token is only ever sent in the Authorization header; never logged, never in a URL.

export function getAccessToken(): string | null {
  const token: unknown = import.meta.env.VITE_FORECAST_DEV_TOKEN;
  return typeof token === "string" && token.trim() !== "" ? token.trim() : null;
}

export const usingDevToken = (): boolean => getAccessToken() !== null;
