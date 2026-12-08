from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class PipelineRun(BaseModel):
    run_id: str
    status: str
    started: datetime
    rows_in: int = Field(ge=0)
    rows_quarantined: int = Field(ge=0)


class PipelineStatus(BaseModel):
    runs: list[PipelineRun]


class ModelEntry(BaseModel):
    name: str
    champion: str | None = None
    challenger: str | None = None
    metric: float | None = None
    status: Literal["ok", "unreachable"]


class ModelList(BaseModel):
    models: list[ModelEntry]


class DriftItem(BaseModel):
    model: str
    feature: str
    psi: float
    status: Literal["stable", "watch", "drift"]
    reference: str
    current: str


class DriftReport(BaseModel):
    items: list[DriftItem]
    note: str
