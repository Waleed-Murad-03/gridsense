import json

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

from app.core.config import SERVICE_NAME, SERVICE_VERSION
from app.core.errors import APIError
from app.schemas.anomaly import ErrorOut
from app.schemas.health import ModelInfoOut, StatusOut

router = APIRouter(tags=["health"])


@router.get("/health", response_model=StatusOut)
def health() -> StatusOut:
    return StatusOut(status="ok")


@router.get(
    "/ready",
    response_model=StatusOut,
    responses={503: {"description": "not ready", "model": ErrorOut}},
)
def ready(request: Request) -> StatusOut:
    missing = []
    if getattr(request.app.state, "score_repository", None) is None:
        missing.append(getattr(request.app.state, "score_load_error", None))
    if getattr(request.app.state, "feedback_repository", None) is None:
        missing.append(getattr(request.app.state, "feedback_load_error", None))
    missing = [message for message in missing if message]
    if (
        getattr(request.app.state, "score_repository", None) is None
        or getattr(request.app.state, "feedback_repository", None) is None
    ):
        raise APIError(
            503,
            "not_ready",
            "; ".join(missing) or "a required repository is unavailable",
        )
    return StatusOut(status="ready")


@router.get(
    "/model-info",
    response_model=ModelInfoOut,
    response_model_exclude_none=True,
    responses={503: {"description": "score data unavailable", "model": ErrorOut}},
)
def model_info(request: Request) -> ModelInfoOut:
    repository = getattr(request.app.state, "score_repository", None)
    if repository is None:
        message = getattr(request.app.state, "score_load_error", None)
        raise APIError(
            503,
            "score_data_unavailable",
            message or "score repository is unavailable",
        )
    return ModelInfoOut(
        service=SERVICE_NAME,
        version=SERVICE_VERSION,
        model_version=repository.model_version,
        stub=repository.is_stub,
        run_id=getattr(request.app.state, "registry_run_id", None),
    )


@router.get("/metrics", response_class=PlainTextResponse, summary="Prometheus metrics")
async def metrics(request: Request) -> PlainTextResponse:
    counts = request.app.state.request_counts.copy()
    times = request.app.state.request_seconds.copy()
    lines = ["# TYPE anomaly_http_requests_total counter"]
    samples = []
    for (method, path, status), count in sorted(counts.items()):
        labels = 'method="%s",route=%s,status="%s"' % (method, json.dumps(path), status)
        lines.append(f"anomaly_http_requests_total{{{labels}}} {count}")
        samples.append((labels, count, times[method, path, status]))
    lines.append("# TYPE anomaly_http_request_duration_seconds summary")
    for labels, count, elapsed in samples:
        lines.append(f"anomaly_http_request_duration_seconds_count{{{labels}}} {count}")
        lines.append(f"anomaly_http_request_duration_seconds_sum{{{labels}}} {elapsed}")
    repository = request.app.state.score_repository
    if repository is not None:
        version = json.dumps(repository.model_version, ensure_ascii=False)
        lines.extend([
            "# TYPE anomaly_model_info gauge",
            f"anomaly_model_info{{version={version}}} 1",
        ])
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
