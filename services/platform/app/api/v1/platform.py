from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app.core.security import require_role
from app.schemas.platform import PipelineRun, PipelineStatus

router = APIRouter(prefix="/platform", tags=["platform"])


# Only admins may see pipeline status.
@router.get(
    "/pipeline-status",
    response_model=PipelineStatus,
    dependencies=[Depends(require_role("admin"))],
)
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
