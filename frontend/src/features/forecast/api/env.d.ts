// Development-only tokens; VITE_FORECAST_DEV_TOKEN remains supported for compatibility.
interface ImportMetaEnv {
  readonly VITE_DEV_API_TOKEN?: string;
  readonly VITE_FORECAST_DEV_TOKEN?: string;
  readonly VITE_ANOMALY_API_BASE_URL?: string;
}
