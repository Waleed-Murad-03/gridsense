/** Development token source shared by the frontend feature clients. */
export function getAccessToken(): string | null {
  const sharedToken = import.meta.env.VITE_DEV_API_TOKEN;
  const forecastToken = import.meta.env.VITE_FORECAST_DEV_TOKEN;
  const token =
    typeof sharedToken === "string" && sharedToken.trim()
      ? sharedToken
      : forecastToken;
  return typeof token === "string" && token.trim() ? token.trim() : null;
}

export const usingDevToken = (): boolean => getAccessToken() !== null;
