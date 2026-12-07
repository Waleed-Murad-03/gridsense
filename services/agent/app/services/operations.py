import csv
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.schemas.tools import Crew, FeederStatus

# Outage times in the data are Indian time without a zone (see docs/data-rules.md).
IST = timezone(timedelta(hours=5, minutes=30))
FEEDER_PATTERN = re.compile(r"^F(0[1-9]|1[0-2])$")


def check_feeder_id(feeder_id: str) -> str:
    feeder_id = feeder_id.strip().upper()
    if not FEEDER_PATTERN.match(feeder_id):
        raise ValueError(f"invalid feeder id: {feeder_id!r}")
    return feeder_id


def _read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _ist(text: str) -> datetime:
    return datetime.fromisoformat(text.strip()).replace(tzinfo=IST)


class OperationsData:
    """Read-only access to outage events and crews. Later this reads PostgreSQL."""

    def __init__(self, outages: list[dict], crews: list[Crew]):
        self._outages = outages
        self._crews = crews

    @classmethod
    def from_csv(cls, data_dir: Path) -> "OperationsData":
        outages = [
            {
                "event_id": row["event_id"],
                "feeder_id": row["feeder_id"].strip().upper(),
                "started": _ist(row["start_ts"]),
                "ended": _ist(row["end_ts"]),
                "cause": row["cause"],
                "planned": row["planned"].strip() == "1",
            }
            for row in _read_rows(data_dir / "outage_events.csv")
        ]
        crews = [
            Crew(
                crew_id=row["crew_id"],
                zone=row["zone"],
                skill=row["skill"],
                base=row["base"],
            )
            for row in _read_rows(data_dir / "crews.csv")
            if row["status"].strip() == "available"
        ]
        return cls(outages, crews)

    def feeder_status(self, feeder_id: str, at: datetime) -> FeederStatus:
        feeder_id = check_feeder_id(feeder_id)
        if at.tzinfo is None:
            raise ValueError("time must include a time zone")
        for event in self._outages:
            if (
                event["feeder_id"] == feeder_id
                and event["started"] <= at < event["ended"]
            ):
                return FeederStatus(
                    feeder_id=feeder_id,
                    state="planned_outage" if event["planned"] else "outage",
                    event_id=event["event_id"],
                    cause=event["cause"],
                    started=event["started"],
                    ended=event["ended"],
                )
        return FeederStatus(feeder_id=feeder_id, state="normal")

    def available_crews(self, zone: str, skill: str | None = None) -> list[Crew]:
        return [
            crew
            for crew in self._crews
            if crew.zone == zone.strip().upper()
            and (skill is None or crew.skill == skill)
        ]
