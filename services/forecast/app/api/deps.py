"""Shared route helpers: get the loaded dependencies or fail clearly with 503."""
from fastapi import Request

from app.core.errors import APIError


def _need(request: Request, name: str):
    value = getattr(request.app.state, name, None)
    if value is None:
        reason = request.app.state.load_errors.get(name, "not loaded")
        raise APIError(503, "not_ready", f"the service is not ready: {name} unavailable ({reason})")
    return value


def forecaster(request: Request):
    return _need(request, "forecaster")


def repository(request: Request):
    return _need(request, "repository")


def as_of(request: Request):
    return _need(request, "as_of")


def accuracy(request: Request):
    return _need(request, "accuracy")


def known_feeder(request: Request, feeder_id: str) -> str:
    feeders = forecaster(request).feeder_ids
    if feeder_id not in feeders:
        raise APIError(404, "feeder_not_found", f"unknown feeder_id '{feeder_id}'; expected one of {', '.join(feeders)}")
    return feeder_id


ERROR_RESPONSES = {
    401: {"description": "No or invalid token", "model": None},
    403: {"description": "Role not allowed", "model": None},
    404: {"description": "Unknown feeder (additive)", "model": None},
    422: {"description": "Validation error", "model": None},
    503: {"description": "Not ready, not enough data for this forecast, or measured load unreadable (additive)", "model": None},
}
