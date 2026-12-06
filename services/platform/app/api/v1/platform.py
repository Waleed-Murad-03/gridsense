from datetime import datetime, timezone

from fastapi import APIRouter

from app.schemas.platform import PipelineRun, PipelineStatus

router = APIRouter(prefix="/platform", tags=["platform"])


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
