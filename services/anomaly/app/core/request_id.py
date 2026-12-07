import json
import logging
import uuid
from collections import Counter
from time import perf_counter

from fastapi import FastAPI, Request

REQUEST_ID_HEADER = "X-Request-ID"
LOGGER = logging.getLogger("uvicorn.error")


def add_request_id(app: FastAPI) -> None:
    app.state.request_counts = Counter()
    app.state.request_seconds = Counter()

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = request.headers.get(REQUEST_ID_HEADER)
        if not request_id or len(request_id) > 64:
            request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers[REQUEST_ID_HEADER] = request_id
            return response
        finally:
            elapsed = perf_counter() - started
            path = getattr(request.scope.get("route"), "path", "unmatched")
            if path != "/metrics":
                method = request.method if request.method in {"GET", "POST", "HEAD", "OPTIONS"} else "OTHER"
                key = (method, path, status)
                app.state.request_counts[key] += 1
                app.state.request_seconds[key] += elapsed
                LOGGER.info(json.dumps({
                    "event": "anomaly_request",
                    "request_id": request_id,
                    "method": method,
                    "route": path,
                    "status": status,
                    "duration_ms": round(elapsed * 1000, 3),
                }))
