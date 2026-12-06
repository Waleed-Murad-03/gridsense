from datetime import datetime

from pydantic import BaseModel, Field


class PipelineRun(BaseModel):
    run_id: str
    status: str
    started: datetime
    rows_in: int = Field(ge=0)
    rows_quarantined: int = Field(ge=0)


class PipelineStatus(BaseModel):
    runs: list[PipelineRun]
