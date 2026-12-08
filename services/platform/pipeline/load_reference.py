"""Load the small reference tables into PostgreSQL.

Tables: feeders, meters, crews, outage_events, complaints.
Follows docs/data-rules.md: IDs trimmed and in capitals, times stored in UTC,
bad rows go to quarantine_rows with a reason (never silently dropped).
Safe to run again: existing rows are updated, not duplicated.

Run from services/platform (venv active, database running):
    python pipeline/load_reference.py
"""

import csv
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "data" / "raw"
IST = timezone(timedelta(hours=5, minutes=30))

load_dotenv(REPO / ".env")


def clean_id(value: str) -> str:
    return value.strip().upper()


def to_utc(text: str) -> datetime:
    """Times with an offset keep it; times without one are Indian time (data rules)."""
    moment = datetime.fromisoformat(text.strip())
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=IST)
    return moment.astimezone(timezone.utc)


def number(text: str) -> float | None:
    return float(text) if text.strip() else None


def read(name: str) -> list[dict]:
    with open(RAW / name, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def quarantine(cur, source: str, row_number: int, reason: str, row: dict) -> None:
    cur.execute(
        "INSERT INTO quarantine_rows (source_file, row_number, reason, raw_row) VALUES (%s, %s, %s, %s)",
        (source, row_number, reason, str(row)),
    )


def load(conn) -> dict[str, int]:
    counts = {"quarantined": 0}
    with conn.cursor() as cur:
        rows = read("feeders.csv")
        for row in rows:
            cur.execute(
                """INSERT INTO feeders (feeder_id, zone, rated_kw, area_type, areas)
                   VALUES (%s, %s, %s, %s, %s)
                   ON CONFLICT (feeder_id) DO UPDATE SET zone = EXCLUDED.zone,
                     rated_kw = EXCLUDED.rated_kw, area_type = EXCLUDED.area_type, areas = EXCLUDED.areas""",
                (
                    clean_id(row["feeder_id"]),
                    clean_id(row["zone"]),
                    number(row["rated_kw"]),
                    row["area_type"].strip(),
                    row["areas"].strip(),
                ),
            )
        counts["feeders"] = len(rows)
        feeders = {clean_id(row["feeder_id"]) for row in rows}

        loaded = 0
        for number_in_file, row in enumerate(read("meters.csv"), start=2):
            feeder_id = clean_id(row["feeder_id"])
            if feeder_id not in feeders:
                quarantine(
                    cur,
                    "meters.csv",
                    number_in_file,
                    f"unknown feeder {feeder_id}",
                    row,
                )
                counts["quarantined"] += 1
                continue
            cur.execute(
                """INSERT INTO meters (meter_id, feeder_id, category, sanctioned_kw, install_date, locality)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (meter_id) DO UPDATE SET feeder_id = EXCLUDED.feeder_id,
                     category = EXCLUDED.category, sanctioned_kw = EXCLUDED.sanctioned_kw,
                     install_date = EXCLUDED.install_date, locality = EXCLUDED.locality""",
                (
                    clean_id(row["meter_id"]),
                    feeder_id,
                    row["category"].strip(),
                    number(row["sanctioned_kw"]),
                    row["install_date"].strip() or None,
                    row["locality"].strip(),
                ),
            )
            loaded += 1
        counts["meters"] = loaded

        rows = read("crews.csv")
        for row in rows:
            cur.execute(
                """INSERT INTO crews (crew_id, zone, skill, status, base) VALUES (%s, %s, %s, %s, %s)
                   ON CONFLICT (crew_id) DO UPDATE SET zone = EXCLUDED.zone, skill = EXCLUDED.skill,
                     status = EXCLUDED.status, base = EXCLUDED.base""",
                (
                    clean_id(row["crew_id"]),
                    clean_id(row["zone"]),
                    row["skill"].strip(),
                    row["status"].strip(),
                    row["base"].strip(),
                ),
            )
        counts["crews"] = len(rows)

        loaded = 0
        for number_in_file, row in enumerate(read("outage_events.csv"), start=2):
            feeder_id = clean_id(row["feeder_id"])
            if feeder_id not in feeders:
                quarantine(
                    cur,
                    "outage_events.csv",
                    number_in_file,
                    f"unknown feeder {feeder_id}",
                    row,
                )
                counts["quarantined"] += 1
                continue
            cur.execute(
                """INSERT INTO outage_events (event_id, feeder_id, start_ts, end_ts, cause, planned)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (event_id) DO UPDATE SET feeder_id = EXCLUDED.feeder_id,
                     start_ts = EXCLUDED.start_ts, end_ts = EXCLUDED.end_ts,
                     cause = EXCLUDED.cause, planned = EXCLUDED.planned""",
                (
                    row["event_id"].strip(),
                    feeder_id,
                    to_utc(row["start_ts"]),
                    to_utc(row["end_ts"]) if row["end_ts"].strip() else None,
                    row["cause"].strip(),
                    row["planned"].strip() == "1",
                ),
            )
            loaded += 1
        counts["outage_events"] = loaded

        loaded = 0
        for number_in_file, row in enumerate(read("complaints.csv"), start=2):
            if not row["text"].strip():
                quarantine(
                    cur, "complaints.csv", number_in_file, "empty complaint text", row
                )
                counts["quarantined"] += 1
                continue
            cur.execute(
                """INSERT INTO complaints (complaint_id, received_ts, channel, consumer_ref, area_text, text)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (complaint_id) DO UPDATE SET received_ts = EXCLUDED.received_ts,
                     channel = EXCLUDED.channel, consumer_ref = EXCLUDED.consumer_ref,
                     area_text = EXCLUDED.area_text, text = EXCLUDED.text""",
                (
                    row["complaint_id"].strip(),
                    to_utc(row["received_ts"]),
                    row["channel"].strip(),
                    clean_id(row["consumer_ref"]) or None,
                    row["area_text"].strip(),
                    row["text"].strip(),
                ),
            )
            loaded += 1
        counts["complaints"] = loaded
    conn.commit()
    return counts


def main() -> int:
    url = os.getenv("DATABASE_URL")
    if not url:
        print(
            "DATABASE_URL is not set. Add it to the .env file in the gridsense folder."
        )
        return 1
    with psycopg.connect(url) as conn:
        counts = load(conn)
    for table, count in counts.items():
        print(f"{table:15} {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
