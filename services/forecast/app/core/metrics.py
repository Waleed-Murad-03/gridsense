"""Simple service metrics for GET /metrics (brief: request count, latency, errors, model version).

Written by hand in the Prometheus text format, so no extra package is needed and any
Prometheus-style scraper (or a person with curl) can read it.

What is counted, and what is never shown:
- Requests per route TEMPLATE, method and status, e.g. route="/api/v1/forecast/{feeder_id}".
  The real path is never used, so no feeder ID, query string or typed-in URL ends up in a label.
- Request time per route, and how long one forecast takes (reading its input + running the model).
- The model version that is loaded.
No tokens, headers, request IDs, feeder IDs or forecast values are stored.
"""
import threading
import time
from collections import defaultdict

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse

# Upper limits of the time buckets, in seconds (a forecast takes milliseconds to about a second).
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
UNMATCHED = "unmatched"          # any path the service does not have (404): one label, not the path itself
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


class Histogram:
    """Counts of observations at or below each bucket limit, plus their sum and count."""

    def __init__(self):
        self.buckets = [0] * len(BUCKETS)
        self.sum = 0.0
        self.count = 0

    def observe(self, seconds: float) -> None:
        for i, limit in enumerate(BUCKETS):
            if seconds <= limit:
                self.buckets[i] += 1
        self.sum += seconds
        self.count += 1


class Metrics:
    """All counters of one app. Thread-safe: forecast routes run in FastAPI's thread pool."""

    def __init__(self):
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, str, str], int] = defaultdict(int)     # (method, route, status) -> n
        self.request_seconds: dict[str, Histogram] = defaultdict(Histogram)   # route -> times
        self.forecast_seconds = Histogram()
        self.forecast_failures = 0

    def record_request(self, method: str, route: str, status: int, seconds: float) -> None:
        with self._lock:
            self.requests[(method, route, str(status))] += 1
            self.request_seconds[route].observe(seconds)

    def record_forecast(self, seconds: float, ok: bool = True) -> None:
        with self._lock:
            self.forecast_seconds.observe(seconds)
            if not ok:
                self.forecast_failures += 1

    def render(self, model_version: str | None) -> str:
        with self._lock:
            lines = [
                "# HELP forecast_http_requests_total Requests handled, by method, route template and HTTP status.",
                "# TYPE forecast_http_requests_total counter",
            ]
            for (method, route, status), n in sorted(self.requests.items()):
                lines.append(f'forecast_http_requests_total{{method="{method}",route="{_esc(route)}",status="{status}"}} {n}')
            lines += [
                "# HELP forecast_http_request_duration_seconds Time to answer a request, by route template.",
                "# TYPE forecast_http_request_duration_seconds histogram",
            ]
            for route, h in sorted(self.request_seconds.items()):
                lines += _histogram("forecast_http_request_duration_seconds", h, f'route="{_esc(route)}"')
            lines += [
                "# HELP forecast_compute_seconds Time for one feeder forecast: reading its input and running the model.",
                "# TYPE forecast_compute_seconds histogram",
                *_histogram("forecast_compute_seconds", self.forecast_seconds),
                "# HELP forecast_compute_failures_total Feeder forecasts refused because input data was missing.",
                "# TYPE forecast_compute_failures_total counter",
                f"forecast_compute_failures_total {self.forecast_failures}",
            ]
        lines += [
            "# HELP forecast_model_loaded 1 when a model is loaded, with its version as a label; 0 when none is.",
            "# TYPE forecast_model_loaded gauge",
            (f'forecast_model_loaded{{model_version="{_esc(model_version)}"}} 1' if model_version
             else "forecast_model_loaded 0"),
        ]
        return "\n".join(lines) + "\n"


def _esc(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _histogram(name: str, h: Histogram, labels: str = "") -> list[str]:
    sep = "," if labels else ""
    out = [f'{name}_bucket{{{labels}{sep}le="{limit}"}} {n}' for limit, n in zip(BUCKETS, h.buckets)]
    out.append(f'{name}_bucket{{{labels}{sep}le="+Inf"}} {h.count}')
    suffix = f"{{{labels}}}" if labels else ""
    out += [f"{name}_sum{suffix} {h.sum:.6f}", f"{name}_count{suffix} {h.count}"]
    return out


def route_template(request: Request) -> str:
    """The route's path template (never the real path), or UNMATCHED."""
    route = request.scope.get("route")
    return getattr(route, "path", None) or UNMATCHED


def install(app: FastAPI) -> None:
    """Count every request. Add after errors.install, so this is the outer layer and sees final statuses."""
    app.state.metrics = Metrics()

    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            app.state.metrics.record_request(request.method, route_template(request), 500, time.perf_counter() - start)
            raise
        app.state.metrics.record_request(request.method, route_template(request), response.status_code,
                                         time.perf_counter() - start)
        return response


def metrics_response(request: Request) -> PlainTextResponse:
    forecaster = getattr(request.app.state, "forecaster", None)
    version = getattr(forecaster, "model_version", None) if forecaster is not None else None
    return PlainTextResponse(request.app.state.metrics.render(version), media_type=CONTENT_TYPE)
