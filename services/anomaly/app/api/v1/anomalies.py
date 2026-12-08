from datetime import date, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path, Query, Response
from pydantic import StringConstraints

from app.api.deps import (
    get_anomaly_service,
    get_feedback_repository,
    get_feedback_service,
    get_history_repository,
    get_score_repository,
)
from app.core.auth import User, require_roles
from app.core.errors import APIError
from app.schemas.anomaly import (
    AnomalyDetailOut,
    AnomalyListOut,
    ErrorOut,
    FeedbackIn,
    FeedbackOut,
    FeedbackStatusList,
    MeterHistoryOut,
)
from app.services.anomaly_service import (
    AnomalyService,
    MeterNotFoundError,
    ScoreTimestampUnavailableError,
)
from app.services.exceptions import FeedbackConflictError
from app.services.feedback_service import FeedbackService
from app.repositories.feedback_repository import FeedbackRepository, FeedbackRepositoryError
from app.repositories.history_repository import MeterHistoryRepository
from app.repositories.score_repository import ScoreRepository

router = APIRouter(prefix="/anomalies", tags=["anomalies"])
operator_required = require_roles("operator")

ERRORS = {
    401: {"description": "No or invalid token", "model": ErrorOut},
    403: {"description": "Role not allowed", "model": ErrorOut},
    422: {"description": "Validation error", "model": ErrorOut},
    503: {"description": "Score data unavailable", "model": ErrorOut},
}
DETAIL_ERRORS = {
    **ERRORS,
    404: {"description": "Unknown meter", "model": ErrorOut},
}
FEEDBACK_ERRORS = {
    **ERRORS,
    409: {"description": "Inspection key already has a different outcome or notes", "model": ErrorOut},
}


@router.get(
    "",
    response_model=AnomalyListOut,
    response_model_exclude_unset=True,
    responses=ERRORS,
    summary="Ranked suspicious meters",
    description=(
        "Roles: operator. Returns scores ordered by global pipeline rank by default. "
        "Inspection queue mode reserves up to five random audit places when top_k is at least 20."
    ),
)
def list_anomalies(
    user: Annotated[User, Depends(operator_required)],
    service: Annotated[AnomalyService, Depends(get_anomaly_service)],
    feeder_id: Annotated[
        str,
        Query(
            pattern=r"^F(?:0[1-9]|1[0-2])$",
            examples=["F07"],
            description="Optional feeder filter; valid values are F01 through F12.",
        ),
    ] = None,
    top_k: Annotated[
        int,
        Query(ge=1, le=200, examples=[20]),
    ] = 20,
    since: Annotated[
        datetime,
        Query(
            examples=["2024-09-01T00:00:00Z"],
            description=(
                "Optional ISO datetime; retains scores at or after this time. "
                "Requires a scored_at column in the score CSV."
            ),
        ),
    ] = None,
    selection: Annotated[
        Literal["ranked", "inspection_queue"],
        Query(description="Use inspection_queue for the operator display with random audit picks."),
    ] = "ranked",
) -> AnomalyListOut:
    try:
        result = service.list_anomalies(
            feeder_id, top_k, since, inspection_queue=selection == "inspection_queue"
        )
    except ScoreTimestampUnavailableError as exc:
        raise APIError(422, "validation_error", str(exc)) from None
    return AnomalyListOut(**result)


@router.get(
    "/feedback-status",
    response_model=FeedbackStatusList,
    responses={**ERRORS, 503: {"description": "Feedback storage unavailable", "model": ErrorOut}},
    summary="Latest saved inspection outcomes for the requested meters",
)
def feedback_status(
    meter_ids: Annotated[
        list[Annotated[str, StringConstraints(pattern=r"^M\d{6}$")]],
        Query(min_length=1, max_length=200),
    ],
    response: Response,
    user: Annotated[User, Depends(operator_required)],
    feedback: Annotated[FeedbackRepository, Depends(get_feedback_repository)],
) -> FeedbackStatusList:
    response.headers["Cache-Control"] = "no-store"
    try:
        return FeedbackStatusList(items=feedback.latest_outcomes(meter_ids))
    except FeedbackRepositoryError as exc:
        raise APIError(503, "feedback_storage_unavailable", str(exc)) from None


@router.get(
    "/{meter_id}",
    response_model=AnomalyDetailOut,
    response_model_exclude_unset=True,
    responses=DETAIL_ERRORS,
    summary="Meter history, features and peer comparison",
    description=(
        "Roles: operator. Contract fields remain unchanged; score, rank, reasons, "
        "sanctioned_kw and history_daily are optional extensions."
    ),
)
def anomaly_detail(
    meter_id: Annotated[
        str,
        Path(pattern=r"^M\d{6}$", examples=["M000346"]),
    ],
    user: Annotated[User, Depends(operator_required)],
    service: Annotated[AnomalyService, Depends(get_anomaly_service)],
) -> AnomalyDetailOut:
    try:
        return AnomalyDetailOut(**service.get_anomaly(meter_id))
    except MeterNotFoundError:
        raise APIError(404, "meter_not_found", f"unknown meter_id '{meter_id}'") from None


@router.get(
    "/{meter_id}/history",
    response_model=MeterHistoryOut,
    responses={
        **DETAIL_ERRORS,
        503: {"description": "Score or history data unavailable", "model": ErrorOut},
    },
    summary="Daily meter consumption and same-category peer range",
    description=(
        "Roles: operator. Returns IST dates in ascending order. Filter bounds are "
        "inclusive. Incomplete totals and insufficient peer bounds are null."
    ),
)
def meter_history(
    meter_id: Annotated[str, Path(pattern=r"^M\d{6}$", examples=["M000337"])],
    user: Annotated[User, Depends(operator_required)],
    scores: Annotated[ScoreRepository, Depends(get_score_repository)],
    history: Annotated[MeterHistoryRepository, Depends(get_history_repository)],
    start_date: Annotated[date | None, Query(description="First IST date (inclusive).")] = None,
    end_date: Annotated[date | None, Query(description="Last IST date (inclusive).")] = None,
) -> MeterHistoryOut:
    if start_date and end_date and start_date > end_date:
        raise APIError(422, "validation_error", "start_date must be on or before end_date")
    if not scores.has_meter(meter_id):
        raise APIError(404, "meter_not_found", f"unknown meter_id '{meter_id}'")
    return MeterHistoryOut(
        meter_id=meter_id, days=history.get_days(meter_id, start_date, end_date)
    )


@router.post(
    "/{meter_id}/feedback",
    response_model=FeedbackOut,
    status_code=201,
    responses={
        **FEEDBACK_ERRORS,
        200: {
            "description": "Identical outcome and notes return the original inspection",
            "model": FeedbackOut,
        },
    },
    summary="Record an inspection outcome",
    description=(
        "Roles: operator. Feedback is persisted for export as inspection labels. "
        "`inspected_on` participates in the idempotency key."
    ),
)
def record_feedback(
    meter_id: Annotated[
        str,
        Path(pattern=r"^M\d{6}$", examples=["M000346"]),
    ],
    body: FeedbackIn,
    response: Response,
    user: Annotated[User, Depends(operator_required)],
    service: Annotated[FeedbackService, Depends(get_feedback_service)],
) -> FeedbackOut:
    if (
        body.outcome is None
        or body.inspector is None
        or not body.inspector.strip()
        or body.inspected_on is None
    ):
        raise APIError(
            422,
            "validation_error",
            "outcome, inspector, and inspected_on are required",
        )
    try:
        feedback, created = service.record_feedback(
            meter_id,
            body.inspected_on,
            body.inspector.strip(),
            body.outcome,
            body.notes,
            user.username,
        )
    except FeedbackConflictError as exc:
        raise APIError(409, "feedback_conflict", str(exc)) from None
    except FeedbackRepositoryError as exc:
        raise APIError(503, "feedback_storage_unavailable", str(exc)) from None
    except ValueError as exc:
        raise APIError(422, "validation_error", str(exc)) from None

    response.status_code = 201 if created else 200
    return FeedbackOut(**feedback)
