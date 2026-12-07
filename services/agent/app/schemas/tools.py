from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class FeederStatus(BaseModel):
    feeder_id: str
    state: Literal["normal", "outage", "planned_outage"]
    event_id: str | None = None
    cause: str | None = None
    started: datetime | None = None
    ended: datetime | None = None


class Crew(BaseModel):
    crew_id: str
    zone: str
    skill: str
    base: str
