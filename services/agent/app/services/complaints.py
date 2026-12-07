import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from app.schemas.tools import NearbyComplaints
from app.services.feeder_lookup import FeederLookup
from app.services.operations import check_feeder_id

# SOP-01: 5 or more complaints from one feeder area within 20 minutes
# means a probable feeder outage.
SOP01_WINDOW_MINUTES = 20
SOP01_MIN_CUSTOMERS = 5


@dataclass(frozen=True)
class ComplaintRecord:
    complaint_id: str
    received: datetime
    consumer_ref: str | None
    feeder_id: str | None


class ComplaintLog:
    """All complaints, each linked to its feeder. Later this reads PostgreSQL."""

    def __init__(self, records: list[ComplaintRecord]):
        self._records = records

    @classmethod
    def from_csv(cls, data_dir: Path, lookup: FeederLookup) -> "ComplaintLog":
        records = []
        with open(data_dir / "complaints.csv", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                match = lookup.find(row["area_text"])
                consumer_ref = row["consumer_ref"].strip().upper() or None
                records.append(
                    ComplaintRecord(
                        complaint_id=row["complaint_id"],
                        received=datetime.fromisoformat(row["received_ts"]),
                        consumer_ref=consumer_ref,
                        feeder_id=match.feeder_id if match else None,
                    )
                )
        return cls(records)

    def add(self, record: ComplaintRecord) -> None:
        """Remember a new complaint, so later complaints can see it (SOP-01)."""
        self._records.append(record)

    def nearby(
        self, feeder_id: str, at: datetime, window_minutes: int = SOP01_WINDOW_MINUTES
    ) -> NearbyComplaints:
        feeder_id = check_feeder_id(feeder_id)
        if at.tzinfo is None:
            raise ValueError("time must include a time zone")
        window_start = at - timedelta(minutes=window_minutes)
        matches = [
            record
            for record in self._records
            if record.feeder_id == feeder_id and window_start <= record.received <= at
        ]
        # The same meter complaining twice is one customer. Without a meter
        # number we cannot tell, so each such complaint counts once.
        customers = {record.consumer_ref or record.complaint_id for record in matches}
        return NearbyComplaints(
            feeder_id=feeder_id,
            window_minutes=window_minutes,
            complaint_ids=[record.complaint_id for record in matches],
            distinct_customers=len(customers),
            probable_feeder_outage=len(customers) >= SOP01_MIN_CUSTOMERS,
        )
