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


class NearbyComplaints(BaseModel):
    feeder_id: str
    window_minutes: int
    complaint_ids: list[str]
    distinct_customers: int
    probable_feeder_outage: bool
