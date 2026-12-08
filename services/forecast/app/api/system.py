"""/health and /metrics (open), /ready and /model-info (token, any role).

The contract applies the bearer token to every route; /health and /metrics are left open on
purpose (so a container platform or a metrics scraper can use them without a token). /metrics
shows only counts and times per route template and the model version: no tokens or feeder data.
"""
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from app.api import deps
from app.core.auth import User, current_user
from app.core.errors import APIError
from app.core.metrics import CONTENT_TYPE, metrics_response
from app.schemas import ErrorBody, Health, ModelInfo, Readiness

router = APIRouter(tags=["system"])
AUTH_ERRORS = {401: {"description": "No or invalid token", "model": ErrorBody}}
CHECKS = ("forecaster", "repository", "as_of", "accuracy")


@router.get("/health", response_model=Health, summary="Liveness")
def health():
    return Health(status="ok")


@router.get("/metrics", summary="Request counts, times and model version (Prometheus text format)",
            response_class=PlainTextResponse,
            responses={200: {"content": {CONTENT_TYPE.split(";")[0]: {}}, "description": "metrics as text"}})
def metrics(request: Request):
    return metrics_response(request)


@router.get("/ready", response_model=Readiness, summary="Readiness (dependencies usable)",
            responses={**AUTH_ERRORS, 503: {"description": "not ready", "model": ErrorBody}})
def ready(request: Request, user: User = Depends(current_user)):
    state = request.app.state
    checks = {name: ("ok" if getattr(state, name, None) is not None
                     else f"failed: {state.load_errors.get(name, 'not loaded')}") for name in CHECKS}
    acc = getattr(state, "accuracy", None)
    if acc is not None:
        for window, reason in acc.unavailable.items():
            checks[f"accuracy_{window}"] = f"failed: {reason}"
    failed = [k for k, v in checks.items() if v != "ok"]
    if failed:
        message = f"not ready: {', '.join(failed)}"
        if "forecaster" in failed:
            message = f"model not loaded; {message}"       # the clearest reason first
        raise APIError(503, "not_ready", message, extra={"checks": checks})
    return Readiness(status="ready", checks=checks)


@router.get("/model-info", response_model=ModelInfo, summary="Model version and training metadata",
            responses={**AUTH_ERRORS, 503: {"description": "model not loaded", "model": ErrorBody}})
def model_info(request: Request, user: User = Depends(current_user)):
    f = deps.forecaster(request)
    cfg, scored = f.config, f.scored_config
    repo = getattr(request.app.state, "repository", None)
    as_of = getattr(request.app.state, "as_of", None)
    return ModelInfo(
        model_version=cfg["model_version"], based_on_run=cfg["based_on_run"], trained_on_ist=cfg["trained_on_ist"],
        train_windows=cfg["train_windows"], epochs=cfg["epochs"], n_parameters=cfg["n_parameters"],
        settings={k: cfg[k] for k in ["cell", "hidden", "layers", "dropout", "emb", "lr", "batch", "clip",
                                      "stride", "seed"]},
        lookback_hours=cfg["lookback_hours"], horizon_hours=cfg["horizon_hours"],
        forecast_origins_ist=cfg["forecast_origins_ist"],
        as_of=as_of.to_pydatetime() if as_of is not None else None,
        data_last_ts=repo.last_ts.to_pydatetime() if repo is not None else None,
        accuracy_model_version=scored["model_version"] if scored else None,
        reported_accuracy=scored.get("scores") if scored else None,
        note=cfg.get("scored", ""),
        **f.source,
    )
