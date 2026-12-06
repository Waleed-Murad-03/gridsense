"""Checks for src/predict.py (the function the FastAPI service will call).

Run (from services/forecast, with the venv active):
    python tests/test_predict.py
Also works with pytest. Needs the saved models (not in git): create them first with
    python src/package_models.py --v1      (and --full for the production model)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation import FEEDERS, load_windows  # noqa: E402
from predict import MODELS, OUTPUT_COLUMNS, _default_table, load_model, predict_next_24h  # noqa: E402
from train import predict as predict_windows, to_tensors  # noqa: E402

V1 = "lstm-v1"
TIME = "2024-07-01T00:00+05:30"            # first test-period forecast


def _raises(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), f"wrong message: {e}"
        return
    raise AssertionError(f"expected a ValueError mentioning {text!r}")


def _one_feeder(feeder="F06"):
    return _default_table().query("feeder_id == @feeder").copy()


def test_output_is_in_contract_format():
    out = predict_next_24h("F06", TIME, model_version=V1)
    assert list(out.columns) == OUTPUT_COLUMNS, out.columns
    assert len(out) == 24
    assert (out["feeder_id"] == "F06").all() and (out["model_version"] == V1).all()
    assert str(out["target_ts"].dt.tz) == "UTC"
    expected = pd.date_range("2024-06-30 18:30", periods=24, freq="h", tz="UTC")   # 00:00 IST = 18:30 UTC
    assert (out["target_ts"].values == expected.values).all()
    assert np.isfinite(out["predicted_kw"]).all() and (out["predicted_kw"] >= 0).all()


def test_same_numbers_as_the_evaluated_model():
    """predict_next_24h must reproduce the predictions behind the reported test scores."""
    model, _, scaler = load_model(V1)
    w = load_windows("test")
    days = {"2024-07-01": "2024-06-30 18:30:00+00:00", "2024-09-29": "2024-09-28 18:30:00+00:00"}
    expected = predict_windows(model, to_tensors(w)).numpy() * w["rated_kw"][:, None]
    checked = 0
    for day, start in days.items():
        for i in np.where(w["target_start"] == start)[0]:
            f = FEEDERS[w["feeder_idx"][i]]
            got = predict_next_24h(f, f"{day}T00:00+05:30", model_version=V1)["predicted_kw"].to_numpy()
            assert np.abs(got - expected[i]).max() < 1e-3, f"{f} {day}: differs from the evaluated predictions"
            checked += 1
    assert checked == 24, checked
    print(f"    matched the evaluated predictions for {checked} feeder-days")


def test_future_load_is_not_needed():
    """In real use the load of the forecast hours does not exist yet."""
    table = _one_feeder()
    ts = pd.to_datetime(table["ts_start"], utc=True)
    future = ts >= pd.Timestamp(TIME)
    with_future = predict_next_24h("F06", TIME, V1, table)
    table[["is_outage", "load_is_estimated"]] = table[["is_outage", "load_is_estimated"]].astype(object)
    table.loc[future, ["load_kw", "is_outage", "load_is_estimated"]] = np.nan
    without = predict_next_24h("F06", TIME, V1, table)
    pd.testing.assert_frame_equal(with_future, without)


def test_rejects_bad_requests():
    _raises(lambda: predict_next_24h("F13", TIME, V1), "unknown feeder_id")
    _raises(lambda: predict_next_24h("F06", "2024-07-01T00:00", V1), "no time zone")
    _raises(lambda: predict_next_24h("F06", "2024-07-01T03:00+05:30", V1), "India time")
    table = _one_feeder()
    ts = pd.to_datetime(table["ts_start"], utc=True)
    t = pd.Timestamp(TIME)
    gap = table.copy()
    gap.loc[ts == t - pd.Timedelta(hours=5), "load_kw"] = np.nan
    _raises(lambda: predict_next_24h("F06", TIME, V1, gap), "look-back")
    no_weather = table.copy()
    no_weather.loc[ts == t + pd.Timedelta(hours=10), "temp_c"] = np.nan
    _raises(lambda: predict_next_24h("F06", TIME, V1, no_weather), "temp_c")
    _raises(lambda: predict_next_24h("F06", "2024-10-05T00:00+05:30", V1), "not in the table")


def test_production_model_if_present():
    if not (MODELS / "lstm-v1-full" / "model.pt").exists():
        print("    skipped: lstm-v1-full not trained yet (python src/package_models.py --full)")
        return
    out = predict_next_24h("F10", "2024-09-29T00:00+05:30")          # default model
    assert len(out) == 24 and (out["model_version"] == "lstm-v1-full").all()
    assert np.isfinite(out["predicted_kw"]).all()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}\n      {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} predict checks passed")
    sys.exit(1 if failed else 0)
