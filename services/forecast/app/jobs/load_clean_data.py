"""Load the cleaned load and weather data into the shared PostgreSQL tables clean_load and weather.

Run from services/forecast with the venv active, after Platform's load_reference.py (it fills
`feeders`) and before the batch forecast job:

    python -m app.jobs.load_clean_data --env-file ../../.env --dry-run    # only report what it would do
    python -m app.jobs.load_clean_data --env-file ../../.env              # load

Reads   data/processed/forecast/clean_load.csv and clean_weather.csv (FORECAST_DATA_DIR)
Writes  ONLY clean_load and weather (contracts/tables.sql). Reads `feeders`, never writes it.
        Never creates or changes tables.

    clean_load.csv  feeder_id, ts_start, load_kw, is_estimated  -> clean_load (same names)
                    is_outage, is_planned_outage                -> not loaded (no column for them)
    clean_weather.csv zone, ts_start, temp_c, humidity_pct      -> weather (same names)
                    is_estimated                                -> not loaded (no column for it)

Rules
  - an empty value stays NULL: never zero-filled, never guessed
  - safe to re-run: upsert on the primary key; a row with the same values is left alone
  - one transaction per table, in batches: a failure leaves that table as it was
  - a row problem (unknown feeder or zone, bad time, bad flag, duplicate key) stops that table:
    nothing of it is written and every problem is reported (never skipped silently)

Exit status: 0 = both tables loaded (or already up to date); 1 = a table had row problems and was
not loaded (the other may be); 2 = could not start (DATABASE_URL missing, database unreachable,
files missing or unreadable).
"""
import argparse
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from app.core.settings import Settings

log = logging.getLogger("forecast.load_clean")
BATCH_ROWS = 10_000
SHOW_PROBLEMS = 10
IST_OFFSET = pd.Timedelta(hours=5, minutes=30)


@dataclass(frozen=True)
class TableSpec:
    table: str           # target table
    file: str            # cleaned file in the data folder
    key: str             # feeder_id or zone (with ts_start: the primary key)
    values: tuple        # value columns written to the table
    flags: tuple         # boolean columns among `values`
    not_loaded: tuple    # columns of the file that have no place in the table


LOAD = TableSpec("clean_load", "clean_load.csv", "feeder_id", ("load_kw", "is_estimated"), ("is_estimated",),
                 ("is_outage", "is_planned_outage"))
WEATHER = TableSpec("weather", "clean_weather.csv", "zone", ("temp_c", "humidity_pct"), (), ("is_estimated",))
SPECS = (LOAD, WEATHER)


@dataclass
class TableResult:
    table: str
    read: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    failed: int = 0
    problems: list = field(default_factory=list)     # human-readable, first few
    loaded: bool = False

    def summary(self, dry_run: bool) -> str:
        verb = "would be " if dry_run else ""
        return (f"{self.table}: read={self.read} {verb}inserted={self.inserted} {verb}updated={self.updated} "
                f"unchanged={self.unchanged} failed={self.failed}")


class RowProblems(ValueError):
    pass


# ---------- reading and checking (no database) ----------

def read_clean_file(path: Path, spec: TableSpec) -> pd.DataFrame:
    """The file as text, empty cells as empty strings (so nothing is guessed while reading)."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in (spec.key, "ts_start", *spec.values) if c not in raw.columns]
    if missing:
        raise ValueError(f"{path.name} has no column(s) {missing}")
    return raw


def _flag(text: str):
    return {"True": True, "False": False, "true": True, "false": False}.get(text.strip())


def to_table_rows(raw: pd.DataFrame, spec: TableSpec, known_keys: set[str]) -> tuple[pd.DataFrame, list[str], int]:
    """Map the file's columns to the table's columns and check every row.
    Returns (rows, problems, number of bad rows). rows has: key, ts_start (UTC), the value
    columns; an empty number becomes None (NULL), never 0."""
    problems = []
    key = raw[spec.key].str.strip()
    bad_key = ~key.isin(known_keys)
    for k, n in key[bad_key].value_counts().items():
        problems.append(f"{spec.key} {k!r} is not in feeders ({n} rows)")

    has_zone = raw["ts_start"].str.strip().str.contains(r"(?:Z|[+-]\d\d:?\d\d)$", regex=True)
    ts = pd.to_datetime(raw["ts_start"].where(has_zone), utc=True, errors="coerce", format="ISO8601")
    bad_ts = ts.isna()                                       # unreadable, or no time zone (never assumed)
    local = ts + IST_OFFSET                                  # an hour start in India time
    off_hour = ~bad_ts & ((local.dt.minute != 0) | (local.dt.second != 0))
    for i in raw.index[bad_ts][:SHOW_PROBLEMS]:
        problems.append(f"row {i + 2}: ts_start {raw.at[i, 'ts_start']!r} is not a time with a time zone")
    for i in raw.index[off_hour][:SHOW_PROBLEMS]:
        problems.append(f"row {i + 2}: ts_start {raw.at[i, 'ts_start']!r} is not the start of an hour")

    rows = pd.DataFrame({spec.key: key, "ts_start": ts})
    bad = bad_key | bad_ts | off_hour
    for c in spec.values:
        text = raw[c].str.strip()
        if c in spec.flags:
            col = text.map(_flag)
            wrong = col.isna()
            rows[c] = col
        else:
            num = pd.to_numeric(text.where(text != ""), errors="coerce")
            wrong = (text != "") & num.isna()                # text that is not a number
            rows[c] = num.astype(object).where(num.notna(), None)   # empty -> NULL, never 0
        for i in raw.index[wrong][:SHOW_PROBLEMS]:
            problems.append(f"row {i + 2}: {c} {raw.at[i, c]!r} is not valid")
        bad |= wrong

    dup = ~bad_ts & rows.duplicated([spec.key, "ts_start"], keep=False)
    if dup.any():
        problems.append(f"{int(dup.sum())} rows share a ({spec.key}, ts_start) with another row")
    bad |= dup
    return rows, (problems if bad.any() else []), int(bad.sum())


# ---------- the database ----------

def _connect(database_url: str):
    import psycopg
    return psycopg.connect(database_url, connect_timeout=5, autocommit=True)   # each table: its own transaction


def known_keys(conn, spec: TableSpec) -> set[str]:
    """Feeder ids or zones from the shared feeders table (read only)."""
    column = "feeder_id" if spec.key == "feeder_id" else "zone"
    return {r[0] for r in conn.execute(f"SELECT DISTINCT {column} FROM feeders").fetchall()}


def _arrays(rows: pd.DataFrame, spec: TableSpec) -> list:
    out = [rows[spec.key].tolist(), [t.to_pydatetime() for t in rows["ts_start"]]]
    for c in spec.values:
        out.append([None if v is None or (isinstance(v, float) and math.isnan(v)) else v for v in rows[c]])
    return out


def _types(spec: TableSpec) -> list[str]:
    return ["text", "timestamptz"] + ["bool" if c in spec.flags else "float8" for c in spec.values]


def upsert_sql(spec: TableSpec) -> str:
    cols = [spec.key, "ts_start", *spec.values]
    unnest = ", ".join(f"%s::{t}[]" for t in _types(spec))
    changed = (f"({', '.join(f'{spec.table}.{c}' for c in spec.values)}) IS DISTINCT FROM "
               f"({', '.join(f'EXCLUDED.{c}' for c in spec.values)})")
    return (f"INSERT INTO {spec.table} ({', '.join(cols)}) SELECT * FROM unnest({unnest}) "
            f"ON CONFLICT ({spec.key}, ts_start) DO UPDATE SET "
            f"{', '.join(f'{c} = EXCLUDED.{c}' for c in spec.values)} WHERE {changed} "
            f"RETURNING (xmax = 0) AS inserted")


def compare_sql(spec: TableSpec) -> str:
    """Dry run: for each row, is it new (no stored row), changed or unchanged? Reads only."""
    cols = [spec.key, "ts_start", *spec.values]
    unnest = ", ".join(f"%s::{t}[]" for t in _types(spec))
    changed = (f"({', '.join(f't.{c}' for c in spec.values)}) IS DISTINCT FROM "
               f"({', '.join(f'n.{c}' for c in spec.values)})")
    return (f"SELECT count(*) FILTER (WHERE t.{spec.key} IS NULL), "
            f"count(*) FILTER (WHERE t.{spec.key} IS NOT NULL AND {changed}), "
            f"count(*) FILTER (WHERE t.{spec.key} IS NOT NULL AND NOT {changed}) "
            f"FROM unnest({unnest}) AS n({', '.join(cols)}) "
            f"LEFT JOIN {spec.table} t ON t.{spec.key} = n.{spec.key} AND t.ts_start = n.ts_start")


def load_table(conn, spec: TableSpec, rows: pd.DataFrame, result: TableResult, dry_run: bool) -> None:
    """Upsert all rows in ONE transaction, in batches. Unchanged rows are not touched."""
    batches = [rows.iloc[i:i + BATCH_ROWS] for i in range(0, len(rows), BATCH_ROWS)]
    if dry_run:
        for b in batches:
            new, changed, same = conn.execute(compare_sql(spec), _arrays(b, spec)).fetchone()
            result.inserted += new
            result.updated += changed
            result.unchanged += same
        return
    with conn.transaction():
        for b in batches:
            returned = conn.execute(upsert_sql(spec), _arrays(b, spec)).fetchall()
            inserted = sum(1 for (was_insert,) in returned if was_insert)
            result.inserted += inserted
            result.updated += len(returned) - inserted
            result.unchanged += len(b) - len(returned)
    result.loaded = True


# ---------- the command ----------

def run(settings: Settings, dry_run: bool = False, connect=_connect) -> tuple[int, list[TableResult]]:
    """Returns (exit status, per-table results)."""
    from app.jobs.run_forecast import _without
    if not settings.database_url:
        log.error("could not start: DATABASE_URL is not set (the shared database address)")
        return 2, []
    try:
        raws = {spec.table: read_clean_file(settings.data_dir / spec.file, spec) for spec in SPECS}
    except Exception as e:  # noqa: BLE001
        log.error("could not start: cannot read the cleaned files: %s: %s", type(e).__name__, e)
        return 2, []
    try:
        conn = connect(settings.database_url)
    except Exception as e:  # noqa: BLE001
        log.error("could not start: cannot reach the database: %s",
                  _without(str(e).strip(), settings.database_url))
        return 2, []

    results, status = [], 0
    with conn:
        for spec in SPECS:
            raw = raws[spec.table]
            r = TableResult(spec.table, read=len(raw))
            results.append(r)
            rows, problems, n_bad = to_table_rows(raw, spec, known_keys(conn, spec))
            if problems:
                r.failed, r.problems = n_bad, problems
                log.error("%s NOT loaded (nothing written): read=%d failed=%d; problem(s):\n  %s", spec.table,
                          r.read, n_bad, "\n  ".join(problems[:SHOW_PROBLEMS]))
                status = 1
                continue
            try:
                load_table(conn, spec, rows, r, dry_run)
            except Exception as e:  # noqa: BLE001 - the transaction rolled back: nothing of this table written
                r.inserted = r.updated = r.unchanged = 0
                r.failed = len(raw)
                r.problems = [f"{type(e).__name__}: {_without(str(e).strip(), settings.database_url)}"]
                log.error("%s NOT loaded (rolled back): %s", spec.table, r.problems[0])
                status = 1
                continue
            log.info("%s%s (not loaded: %s)", "DRY RUN " if dry_run else "", r.summary(dry_run),
                     ", ".join(spec.not_loaded))
    return status, results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load clean_load.csv and clean_weather.csv into PostgreSQL.")
    parser.add_argument("--dry-run", action="store_true", help="only report what would be written")
    parser.add_argument("--env-file", help="read DATABASE_URL from this file (e.g. ../../.env); never printed")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [forecast.load_clean] %(message)s")
    if args.env_file:
        if not Path(args.env_file).exists():
            log.error("could not start: env file %s not found", args.env_file)
            return 2
        from dotenv import load_dotenv
        load_dotenv(args.env_file)
    try:
        settings = Settings.from_env()
    except Exception as e:  # noqa: BLE001
        log.error("could not start: %s: %s", type(e).__name__, e)
        return 2
    status, _ = run(settings, dry_run=args.dry_run)
    return status


if __name__ == "__main__":
    sys.exit(main())
