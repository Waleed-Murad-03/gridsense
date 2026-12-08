"""Clean data loader tests. Run:  pytest tests/test_load_clean_data.py

Part 1 needs no database: mapping, UTC handling, NULL stays NULL, unknown feeders, exit codes.
Part 2 uses the real shared database (docker compose up -d db; DATABASE_URL from the environment or
the root .env) and skips itself when it is not reachable. It only writes rows dated in 1999, far
outside the real data (2022-12-31 to 2024-09-30), deletes only those rows, and checks that every
other row of clean_load and weather is unchanged.
"""
import os

import pandas as pd
import pytest

from app.core.settings import REPO_DIR, Settings
from app.jobs import load_clean_data as job
from app.jobs.load_clean_data import LOAD, WEATHER, main, run, to_table_rows

FEEDERS = {f"F{i:02d}" for i in range(1, 13)}
ZONES = {"Z1", "Z2", "Z3", "Z4"}
LOAD_HEADER = "feeder_id,ts_start,load_kw,is_estimated,is_outage,is_planned_outage\n"
WEATHER_HEADER = "zone,ts_start,temp_c,humidity_pct,is_estimated\n"


def frame(text: str) -> pd.DataFrame:
    from io import StringIO
    return pd.read_csv(StringIO(text), dtype=str, keep_default_na=False)


def write_files(folder, load_lines, weather_lines):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "clean_load.csv").write_text(LOAD_HEADER + "".join(load_lines), encoding="utf-8")
    (folder / "clean_weather.csv").write_text(WEATHER_HEADER + "".join(weather_lines), encoding="utf-8")
    return folder


def settings_for(folder, url="postgresql://u:not-a-real-password@127.0.0.1:1/x"):
    return Settings.from_env({"FORECAST_DATA_DIR": str(folder), "DATABASE_URL": url} if url
                             else {"FORECAST_DATA_DIR": str(folder)})


# ---------- part 1: no database ----------

def test_columns_map_to_the_table_and_extra_columns_are_not_loaded():
    rows, problems, bad = to_table_rows(frame(LOAD_HEADER + "F01,2024-01-01 18:30:00+00:00,16.5,False,True,False\n"),
                                        LOAD, FEEDERS)
    assert problems == [] and bad == 0
    assert list(rows.columns) == ["feeder_id", "ts_start", "load_kw", "is_estimated"]      # no outage columns
    w, _, _ = to_table_rows(frame(WEATHER_HEADER + "Z1,2024-01-01 18:30:00+00:00,22.5,80.1,True\n"), WEATHER, ZONES)
    assert list(w.columns) == ["zone", "ts_start", "temp_c", "humidity_pct"]               # no is_estimated


def test_times_are_utc_and_india_time_is_converted():
    rows, problems, _ = to_table_rows(frame(LOAD_HEADER + "F01,2024-01-01T00:00:00+05:30,1,False,False,False\n"
                                                         "F02,2023-12-31T18:30:00Z,1,False,False,False\n"), LOAD, FEEDERS)
    assert problems == []
    assert (rows["ts_start"] == pd.Timestamp("2023-12-31T18:30:00Z")).all()               # the same moment, in UTC
    assert str(rows["ts_start"].dt.tz) == "UTC"


@pytest.mark.parametrize("ts, why", [("2024-01-01 18:30:00", "time zone"),               # never assumed
                                     ("2024-01-01 18:00:00+00:00", "start of an hour"),    # 23:30 India time
                                     ("yesterday", "time zone")])
def test_a_bad_time_is_reported(ts, why):
    _, problems, bad = to_table_rows(frame(LOAD_HEADER + f"F01,{ts},1,False,False,False\n"), LOAD, FEEDERS)
    assert bad == 1 and why in problems[0]


def test_an_empty_value_stays_null_never_zero():
    rows, problems, _ = to_table_rows(frame(LOAD_HEADER + "F01,2024-01-01 18:30:00+00:00,,False,True,False\n"
                                                         "F01,2024-01-01 19:30:00+00:00,0.0,False,True,False\n"),
                                      LOAD, FEEDERS)
    assert problems == [] and rows["load_kw"].tolist() == [None, 0.0]                     # empty -> NULL, a real 0 stays 0
    w, _, _ = to_table_rows(frame(WEATHER_HEADER + "Z2,2024-01-01 18:30:00+00:00,,,False\n"), WEATHER, ZONES)
    assert w["temp_c"].tolist() == [None] and w["humidity_pct"].tolist() == [None]


@pytest.mark.parametrize("line, why", [("F01,2024-01-01 18:30:00+00:00,abc,False,False,False\n", "load_kw"),
                                       ("F01,2024-01-01 18:30:00+00:00,1,maybe,False,False\n", "is_estimated")])
def test_a_bad_value_is_reported(line, why):
    _, problems, bad = to_table_rows(frame(LOAD_HEADER + line), LOAD, FEEDERS)
    assert bad == 1 and why in problems[0]


def test_an_unknown_feeder_or_zone_is_reported_not_skipped():
    _, problems, bad = to_table_rows(frame(LOAD_HEADER + "F99,2024-01-01 18:30:00+00:00,1,False,False,False\n"
                                                         "F01,2024-01-01 18:30:00+00:00,1,False,False,False\n"),
                                     LOAD, FEEDERS)
    assert bad == 1 and problems == ["feeder_id 'F99' is not in feeders (1 rows)"]
    _, problems, _ = to_table_rows(frame(WEATHER_HEADER + "Z9,2024-01-01 18:30:00+00:00,1,1,False\n"), WEATHER, ZONES)
    assert "'Z9'" in problems[0]


def test_a_duplicate_key_is_reported():
    line = "F01,2024-01-01 18:30:00+00:00,1,False,False,False\n"
    _, problems, bad = to_table_rows(frame(LOAD_HEADER + line + line), LOAD, FEEDERS)
    assert bad == 2 and "share" in problems[0]


class FakeConnection:
    """Only answers the feeders query; any write would fail loudly."""

    def __init__(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, sql, *_):
        assert sql.startswith("SELECT DISTINCT"), f"unexpected write: {sql[:40]}"
        column = sql.split()[2]
        values = FEEDERS if column == "feeder_id" else ZONES
        return type("R", (), {"fetchall": lambda self: [(v,) for v in values]})()


def test_exit_2_without_database_url(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    write_files(tmp_path, [], [])
    assert run(settings_for(tmp_path, url=None))[0] == 2


def test_exit_2_when_the_database_is_unreachable(tmp_path):
    write_files(tmp_path, [], [])
    assert run(settings_for(tmp_path))[0] == 2                    # port 1: nothing listens there


def test_exit_2_when_a_file_is_missing(tmp_path):
    assert run(settings_for(tmp_path), connect=FakeConnection)[0] == 2


def test_exit_2_from_the_command_line_without_database_url(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("FORECAST_DATA_DIR", str(write_files(tmp_path, [], [])))
    assert main([]) == 2
    assert main(["--env-file", str(tmp_path / "no-such.env")]) == 2


def test_exit_1_and_nothing_written_when_a_feeder_is_unknown(tmp_path):
    folder = write_files(tmp_path, ["F99,1999-01-01 18:30:00+00:00,1,False,False,False\n"], [])
    status, results = run(settings_for(folder), connect=FakeConnection)
    assert status == 1
    load = results[0]
    assert (load.table, load.read, load.failed, load.loaded) == ("clean_load", 1, 1, False)
    assert "F99" in load.problems[0]


# ---------- part 2: the real database ----------

TEST_BEFORE = "2000-01-01"          # every test row is dated in 1999


def _database_url():
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    env_file = REPO_DIR / ".env"
    if env_file.exists():
        from dotenv import dotenv_values
        return dotenv_values(env_file).get("DATABASE_URL")
    return None


@pytest.fixture(scope="module")
def db_url():
    url = _database_url()
    if not url:
        pytest.skip("no DATABASE_URL (environment or root .env): clean data loader database tests skipped")
    try:
        with job._connect(url) as conn:
            conn.execute("SELECT 1 FROM clean_load, weather, feeders LIMIT 0")
    except Exception:  # noqa: BLE001
        pytest.skip("no PostgreSQL reachable (start it: docker compose up -d db): "
                    "clean data loader database tests skipped")
    return url


def _delete_test_rows(url):
    with job._connect(url) as conn:
        conn.execute("DELETE FROM clean_load WHERE ts_start < %s", (TEST_BEFORE,))
        conn.execute("DELETE FROM weather WHERE ts_start < %s", (TEST_BEFORE,))


def _fingerprint_of_other_rows(url):
    """Count and a hash of every row that is NOT a test row, in key order (exact: float sums are not,
    as the database may add them up in a different order each time)."""
    with job._connect(url) as conn:
        return tuple(conn.execute(f"SELECT count(*), md5(coalesce(string_agg(t::text, '|' ORDER BY t.{key}, t.ts_start), '')) "
                                  f"FROM (SELECT * FROM {table} WHERE ts_start >= %s) t", (TEST_BEFORE,)).fetchone()
                     for table, key in (("clean_load", "feeder_id"), ("weather", "zone")))


def _test_rows(url, table):
    with job._connect(url) as conn:
        return conn.execute(f"SELECT * FROM {table} WHERE ts_start < %s ORDER BY 1, 2", (TEST_BEFORE,)).fetchall()


@pytest.fixture
def db(db_url):
    _delete_test_rows(db_url)
    before = _fingerprint_of_other_rows(db_url)
    yield db_url
    _delete_test_rows(db_url)
    assert _fingerprint_of_other_rows(db_url) == before, "a test changed rows that were not its own"


LOAD_1999 = ["F01,1999-01-01 18:30:00+00:00,10.5,False,False,False\n",
             "F01,1999-01-01 19:30:00+00:00,,False,True,True\n",           # empty: must stay NULL
             "F02,1999-01-01 18:30:00+00:00,7.25,True,False,False\n"]
WEATHER_1999 = ["Z1,1999-01-01 18:30:00+00:00,21.5,80.0,False\n",
                "Z1,1999-01-01 19:30:00+00:00,,55.5,True\n"]


def counts(results):
    return {r.table: (r.read, r.inserted, r.updated, r.unchanged, r.failed) for r in results}


def test_load_then_reload_changes_nothing(db, tmp_path):
    folder = write_files(tmp_path, LOAD_1999, WEATHER_1999)
    status, results = run(settings_for(folder, db))
    assert status == 0 and counts(results) == {"clean_load": (3, 3, 0, 0, 0), "weather": (2, 2, 0, 0, 0)}
    stored = _test_rows(db, "clean_load")
    assert [r[2] for r in stored] == [10.5, None, 7.25]                       # NULL stayed NULL
    assert [r[3] for r in stored] == [False, False, True]
    assert [r[2] for r in _test_rows(db, "weather")] == [21.5, None]

    status, results = run(settings_for(folder, db))                         # second run
    assert status == 0 and counts(results) == {"clean_load": (3, 0, 0, 3, 0), "weather": (2, 0, 0, 2, 0)}
    assert _test_rows(db, "clean_load") == stored


def test_a_changed_value_is_updated(db, tmp_path):
    run(settings_for(write_files(tmp_path / "a", LOAD_1999, WEATHER_1999), db))
    changed = [LOAD_1999[0].replace("10.5", "11.0"), *LOAD_1999[1:]]
    status, results = run(settings_for(write_files(tmp_path / "b", changed, WEATHER_1999), db))
    assert status == 0 and counts(results)["clean_load"] == (3, 0, 1, 2, 0)
    assert _test_rows(db, "clean_load")[0][2] == 11.0


def test_a_dry_run_predicts_the_counts_and_writes_nothing(db, tmp_path):
    folder = write_files(tmp_path, LOAD_1999, WEATHER_1999)
    status, dry = run(settings_for(folder, db), dry_run=True)
    assert status == 0 and _test_rows(db, "clean_load") == [] and _test_rows(db, "weather") == []
    _, real = run(settings_for(folder, db))
    assert counts(dry) == counts(real)


def test_a_failure_in_a_later_batch_leaves_the_table_as_it_was(db, tmp_path, monkeypatch):
    # F99 passes the check here only to make the database refuse it in the 2nd batch (foreign key)
    monkeypatch.setattr(job, "BATCH_ROWS", 2)
    monkeypatch.setattr(job, "known_keys", lambda conn, spec: (FEEDERS | {"F99"}) if spec.key == "feeder_id" else ZONES)
    bad = LOAD_1999 + ["F99,1999-01-02 18:30:00+00:00,1,False,False,False\n"]
    status, results = run(settings_for(write_files(tmp_path, bad, WEATHER_1999), db))
    assert status == 1 and not results[0].loaded and results[0].failed == 4
    assert _test_rows(db, "clean_load") == []                               # the 1st batch was rolled back too
    assert len(_test_rows(db, "weather")) == 2                              # the other table still loaded
