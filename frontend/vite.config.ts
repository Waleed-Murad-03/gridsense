/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

// Dev only: forward API calls to the forecast service (no CORS needed).
// Override with FORECAST_API_URL=http://host:port when it runs elsewhere.
const forecastApi = process.env.FORECAST_API_URL ?? "http://127.0.0.1:8001";
const anomalyApi = process.env.ANOMALY_API_URL ?? "http://127.0.0.1:8002";
const knowledgeApi = process.env.KNOWLEDGE_API_URL ?? "http://127.0.0.1:8003";
const agentApi = process.env.AGENT_API_URL ?? "http://127.0.0.1:8004";
const platformApi = process.env.PLATFORM_API_URL ?? "http://127.0.0.1:8000";

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    fs: { allow: [".."] }, // the repo root, so tests can read contracts/api/forecast.yaml
    proxy: {
      "/api/v1/auth": platformApi,
      "/api/v1/forecast": forecastApi,
      "/api/v1/ask": knowledgeApi,
      "/api/v1/documents": knowledgeApi,
      "/api/v1/triage": agentApi,
      "/api/v1/runs": agentApi,
      "/api/v1/briefing": agentApi,
      "/ready": forecastApi,
      "/model-info": forecastApi,
      "/anomaly-api": {
        target: anomalyApi,
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/anomaly-api/, ""),
      },
    },
  },
  test: {
    environment: "jsdom",
  },
});
