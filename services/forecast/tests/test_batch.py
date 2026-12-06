"""Batch forecast job tests. Run from services/forecast:  pytest tests/test_batch.py

Needs the saved models (not in git): python src/package_models.py --v1 --full
"""
import numpy as np
import pandas as pd
import pytest

from app.core.settings import Settings
from app.jobs import run_forecast
from app.jobs.run_forecast import main, run_batch
from app.repositories.forecast_data import ProcessedFileRepository
from app.repositories.forecast_store import FileForecastStore
from app.services.inference import ForecastService, MissingDataError
from predict import predict_next_24h

AS_OF = pd.Timestamp("2024-09-29T18:30:00Z")          # 30 Sep 2024, 00:00 India time
FEEDERS = [f"F{i:02d}" for i in range(1, 13)]
SETTINGS = Settings.from_env({"FORECAST_JWT_SECRET": "pytest-only-secret-0123456789", "FORECAST_ENV": "test"})


def _load(version):
    s = Settings.from_env({"FORECAST_JWT_SECRET": "pytest-only-secret-0123456789", "FORECAST_ENV": "test",
                           "FORECAST_MODEL_VERSION": version})
    if not (s.model_dir / version / "model.pt").exists():
        pytest.skip("saved models missing: run python src/package_models.py --v1 --full")
    return ForecastService.load(s)


@pytest.fixture(scope="module")
def forecaster():
    return _load("lstm-v1-full")


@pytest.fixture(scope="module")
def repository():
    return ProcessedFileRepository(SETTINGS.data_dir)


@pytest.fixture
def store(tmp_path):
    return FileForecastStore(tmp_path / "forecasts.csv")


class GapRepository:
    """The real data, but one feeder has an empty hour in its look-back week."""

    def __init__(self, repository, broken_feeder):
        self.repository, self.broken = repository, broken_feeder

    def model_input(self, feeder_id, forecast_time, lookback, horizon):
        rows = self.repository.model_input(feeder_id, forecast_time, lookback, horizon)
        if feeder_id == self.broken:
            rows.loc[100, "load_kw"] = np.nan
        return rows


def test_all_12_feeders_give_24_rows_each(forecaster, repository, store):
    result = run_batch(forecaster, repository, store, AS_OF)
    rows = store.read()
    assert result.ok and result.store.inserted == 288 and len(rows) == 288
    assert sorted(rows["feeder_id"].unique()) == FEEDERS
    assert (rows.groupby("feeder_id").size() == 24).all()
    assert set(rows["model_version"]) == {"lstm-v1-full"}
    assert (rows["predicted_kw"] >= 0).all() and rows["predicted_kw"].notna().all()


def test_times_are_utc_hours_starting_at_the_forecast_time(forecaster, repository, store):
    run_batch(forecaster, repository, store, AS_OF, feeders=["F06"])
    rows = store.read()
    assert str(rows["target_ts"].dt.tz) == "UTC" and str(rows["created_at"].dt.tz) == "UTC"
    assert rows["target_ts"].iloc[0] == AS_OF
    assert (rows["target_ts"].diff().dropna() == pd.Timedelta(hours=1)).all()
    raw = pd.read_csv(store.path, dtype=str)
    assert raw["target_ts"].str.endswith("Z").all() and raw["created_at"].str.endswith("Z").all()
    assert raw["target_ts"].iloc[0] == "2024-09-29T18:30:00Z"


def test_running_twice_does_not_create_duplicates(forecaster, repository, store):
    first_run = pd.Timestamp("2026-01-01T00:00:00Z")
    run_batch(forecaster, repository, store, AS_OF, now=first_run)
    again = run_batch(forecaster, repository, store, AS_OF, now=pd.Timestamp("2026-01-02T00:00:00Z"))
    rows = store.read()
    assert len(rows) == 288 and not rows.duplicated(["feeder_id", "target_ts", "model_version"]).any()
    assert (again.store.inserted, again.store.replaced, again.store.unchanged) == (0, 0, 288)
    assert (rows["created_at"] == first_run).all()                   # unchanged rows keep their first time


def test_a_changed_value_replaces_the_row(forecaster, repository, store):
    run_batch(forecaster, repository, store, AS_OF, feeders=["F01"])
    changed = store.read().assign(predicted_kw=lambda d: d["predicted_kw"] + 1.0)
    result = store.upsert(changed)
    assert (result.inserted, result.replaced, result.unchanged) == (0, 24, 0)
    assert len(store.read()) == 24


def test_a_different_model_version_adds_rows(forecaster, repository, store):
    run_batch(forecaster, repository, store, AS_OF)
    result = run_batch(_load("lstm-v1"), repository, store, AS_OF)
    rows = store.read()
    assert result.store.inserted == 288 and len(rows) == 576
    assert rows.groupby("model_version").size().to_dict() == {"lstm-v1": 288, "lstm-v1-full": 288}


def test_a_feeder_with_missing_data_is_reported_and_the_others_are_written(forecaster, repository, store):
    result = run_batch(forecaster, GapRepository(repository, "F03"), store, AS_OF, feeders=FEEDERS + ["F99"])
    assert not result.ok
    assert set(result.failed) == {"F03", "F99"}
    assert "look-back" in result.failed["F03"] and "F99" in result.failed["F99"]
    rows = store.read()
    assert len(rows) == 11 * 24 and "F03" not in set(rows["feeder_id"])      # skipped, never guessed
    assert "feeders_failed=2" in result.summary()


def test_rows_equal_the_predict_function(forecaster, repository, store):
    run_batch(forecaster, repository, store, AS_OF)
    rows = store.read()
    for feeder in ["F01", "F06", "F12"]:
        expected = predict_next_24h(feeder, AS_OF.isoformat(), model_version="lstm-v1-full")
        got = rows[rows["feeder_id"] == feeder].sort_values("target_ts")
        assert (got["target_ts"].to_numpy() == pd.DatetimeIndex(expected["target_ts"]).as_unit("s").to_numpy()).all()
        assert got["predicted_kw"].to_numpy() == pytest.approx(expected["predicted_kw"].to_numpy(), abs=1e-9)


def test_command_line_exit_status(tmp_path, monkeypatch):
    monkeypatch.setenv("FORECAST_AS_OF", "2024-09-30T00:00+05:30")
    out = tmp_path / "forecasts.csv"
    assert main(["--output", str(out)]) == 0                              # all 12 feeders written
    assert len(FileForecastStore(out).read()) == 288

    class BrokenF05(ProcessedFileRepository):
        def model_input(self, feeder_id, *args):
            if feeder_id == "F05":
                raise MissingDataError("F05: look-back has empty hours")
            return super().model_input(feeder_id, *args)

    monkeypatch.setattr(run_forecast, "ProcessedFileRepository", BrokenF05)
    assert main(["--output", str(tmp_path / "other.csv")]) == 1           # one feeder failed
    assert len(FileForecastStore(tmp_path / "other.csv").read()) == 11 * 24

    monkeypatch.setenv("FORECAST_MODEL_DIR", str(tmp_path / "no-models-here"))
    assert main(["--output", str(tmp_path / "third.csv")]) == 2           # cannot start
    assert not (tmp_path / "third.csv").exists()
