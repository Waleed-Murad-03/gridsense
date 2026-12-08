from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import processed_dir
from app.core.security import create_token, require_role
from app.schemas.platform import DriftReport, ModelList, PipelineRun, PipelineStatus
from app.services.drift import forecast_drift
from app.services.models import list_models

# Every platform route is for admins only.
router = APIRouter(
    prefix="/platform",
    tags=["platform"],
    dependencies=[Depends(require_role("admin"))],
)


@router.get("/pipeline-status", response_model=PipelineStatus)
def pipeline_status() -> PipelineStatus:
    # Stub: fixed example data until the real pipeline exists.
    return PipelineStatus(
        runs=[
            PipelineRun(
                run_id="stub-001",
                status="success",
                started=datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc),
                rows_in=1000,
                rows_quarantined=12,
            )
        ]
    )


@router.get("/models", response_model=ModelList)
def models() -> ModelList:
    # A short-lived token so the platform may ask the other services.
    token, _ = create_token("platform-service", "admin")
    return ModelList(models=list_models(token))


@router.get("/drift", response_model=DriftReport)
def drift() -> DriftReport:
    try:
        items = forecast_drift(Path(processed_dir()))
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(503, f"drift data not available: {error}") from None
    return DriftReport(
        items=items,
        note="PSI: below 0.1 stable, 0.1 to 0.25 watch, above 0.25 drift.",
    )
