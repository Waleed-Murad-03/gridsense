from pydantic import BaseModel


class StatusOut(BaseModel):
    status: str


class ModelInfoOut(BaseModel):
    service: str
    version: str
    model_version: str
    stub: bool
    run_id: str | None = None
