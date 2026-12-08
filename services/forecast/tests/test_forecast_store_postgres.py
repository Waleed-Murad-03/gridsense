"""PostgreSQL forecast store tests, against the real shared database. Run:  pytest tests/test_forecast_store_postgres.py

They need the team database (docker compose up -d db) and DATABASE_URL (from the environment or
the root .env). Without a reachable database they skip themselves with a message.
They only write rows with model_version = TEST_VERSION and delete only those rows, before and
after each test; every other row of the shared table is left alone (checked).
They never create or change tables.
"""
import os

import pandas as pd
import pytest

from app.core.settings import REPO_DIR, Settings
from app.jobs.run_forecast import main, make_store
from app.repositories.forecast_store import PostgresForecastStore

TEST_VERSION = "pytest-forecast-store-test"           # only rows with this model_version are touched
HOURS = pd.date_range("2024-09-29T18:30:00Z", periods=3, freq="h")
FIRST_RUN = pd.Timestamp("2026-01-01T00:00:00Z")
SECOND_RUN = pd.Timestamp("2026-01-02T00:00:00Z")


def _database_url() -> str | None:
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    env_file = REPO_DIR / ".env"
    if env_file.exists():
        from dotenv import dotenv_values
        return dotenv_values(env_file).get("DATABASE_URL")
    return None


@pytest.fixture(scope="module")
def db():
    url = _database_url()
    if not url:
        pytest.skip("no DATABASE_URL (environment or root .env): PostgreSQL store tests skipped")
    store = PostgresForecastStore(url, connect_timeout=3)
    try:
        store.check()
    except Exception:  # noqa: BLE001
        pytest.skip(f"no PostgreSQL reachable at {store.describe()} (start it: docker compose up -d db): "
                    "PostgreSQL store tests skipped")
    return store


def _delete_test_rows(store):
    with store._connect() as conn:
        conn.execute("DELETE FROM forecasts WHERE model_version = %s", (TEST_VERSION,))


def _other_rows(store) -> int:
    with store._connect() as conn:
        return conn.execute("SELECT count(*) FROM forecasts WHERE model_version <> %s", (TEST_VERSION,)).fetchone()[0]


@pytest.fixture
def store(db):
    _delete_test_rows(db)
    others = _other_rows(db)
    yield db
    _delete_test_rows(db)
    assert _other_rows(db) == others, "a test touched rows that were not its own"


def rows(values=(10.0, 11.5, 12.25), feeder="F01", created_at=FIRST_RUN):
    return pd.DataFrame({"feeder_id": feeder, "target_ts": HOURS[:len(values)], "predicted_kw": list(values),
                         "model_version": TEST_VERSION, "created_at": created_at})


def test_new_rows_are_inserted(store):
    r = store.upsert(rows())
    assert (r.inserted, r.replaced, r.unchanged, r.written) == (3, 0, 0, 3)
    got = store.read(TEST_VERSION)
    assert got["predicted_kw"].tolist() == [10.0, 11.5, 12.25]
    assert (got["target_ts"] == HOURS).all() and (got["created_at"] == FIRST_RUN).all()


def test_same_values_are_skipped_and_keep_their_created_at(store):
    store.upsert(rows())
    r = store.upsert(rows(created_at=SECOND_RUN))
    assert (r.inserted, r.replaced, r.unchanged) == (0, 0, 3)
    got = store.read(TEST_VERSION)
    assert len(got) == 3 and (got["created_at"] == FIRST_RUN).all()           # no duplicates, original time


def test_a_changed_value_replaces_the_row(store):
    store.upsert(rows())
    r = store.upsert(rows(values=(10.0, 99.0, 12.25), created_at=SECOND_RUN))
    assert (r.inserted, r.replaced, r.unchanged) == (0, 1, 2)
    got = store.read(TEST_VERSION).set_index("target_ts")
    assert got.loc[HOURS[1], "predicted_kw"] == 99.0 and got.loc[HOURS[1], "created_at"] == SECOND_RUN
    assert got.loc[HOURS[0], "created_at"] == FIRST_RUN                       # unchanged row kept


def test_a_failed_run_writes_nothing(store):
    store.upsert(rows())
    bad = pd.concat([rows(values=(50.0, 51.0, 52.0), feeder="F02"),          # 3 new rows ...
                     rows(values=(1.0,), feeder=None)], ignore_index=True)    # ... and one the table refuses
    with pytest.raises(Exception):
        store.upsert(bad)
    got = store.read(TEST_VERSION)
    assert set(got["feeder_id"]) == {"F01"} and len(got) == 3                # one transaction: all or nothing


def test_the_same_key_twice_is_refused(store):
    with pytest.raises(ValueError, match="twice"):
        store.upsert(pd.concat([rows(), rows()], ignore_index=True))
    assert store.read(TEST_VERSION).empty


def test_postgres_without_database_url_stops_with_status_2(monkeypatch):
    monkeypatch.setenv("FORECAST_STORE", "postgres")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    settings = Settings.from_env({"FORECAST_STORE": "postgres"})
    with pytest.raises(ValueError, match="DATABASE_URL"):
        make_store(settings)
    assert main([]) == 2


def test_an_unreachable_database_stops_with_status_2(monkeypatch):
    monkeypatch.setenv("FORECAST_STORE", "postgres")
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody:not-a-real-password@127.0.0.1:1/nothing")
    assert main([]) == 2


def test_an_unknown_store_is_refused():
    with pytest.raises(ValueError, match="FORECAST_STORE must be one of file, postgres"):
        Settings.from_env({"FORECAST_STORE": "s3"})
