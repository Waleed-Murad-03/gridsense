"""Leak check: no model input may come from at or after the forecast time
(00:00 Indian time of the target day), except the known-in-advance features
of the 24 target hours (temperature and calendar).

Run (from services/forecast, with the venv active):
    python tests/test_no_leakage.py
Also works with pytest. Exits with an error and a clear message if any check fails.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model import Seq2SeqForecaster  # noqa: E402
from prepare_windows import (FUTURE_FEATURES, LOCAL_TZ, LOOKBACK, PAST_FEATURES,  # noqa: E402
                             load_scaled_table, make_windows)
from split_config import SPLITS  # noqa: E402

KNOWN_IN_ADVANCE = {"temp_z", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday"}
PAST_ONLY = ["load_scaled", "is_outage", "load_is_estimated"]   # only known once the hour has happened
POISON = 50.0
# Forecast days to test: start, middle and end of each period, plus a holiday and an outage day.
TEST_DAYS = ["2023-01-08", "2023-08-15", "2023-11-21", "2024-03-31",
             "2024-04-01", "2024-04-11", "2024-06-30",
             "2024-07-01", "2024-08-15", "2024-09-29"]

_cache = {}


def _table():
    if "df" not in _cache:
        _cache["df"], _cache["scaler"] = load_scaled_table()
    return _cache["df"], _cache["scaler"]


def _poison(df, day):
    """Overwrite everything the model must NOT see for a forecast made at 00:00 IST of `day`."""
    origin = pd.Timestamp(day, tz=LOCAL_TZ).tz_convert("UTC")
    bad = df.copy()
    at_or_after = bad["ts_start"] >= origin
    beyond_horizon = bad["ts_start"] >= origin + pd.Timedelta(hours=24)
    bad.loc[at_or_after, PAST_ONLY] = POISON                     # load/outage/estimate from forecast time on
    bad.loc[beyond_horizon, sorted(set(PAST_FEATURES + FUTURE_FEATURES))] = POISON  # everything after the 24 target hours
    return bad


def test_future_features_are_known_in_advance():
    extra = set(FUTURE_FEATURES) - KNOWN_IN_ADVANCE
    assert not extra, f"LEAK: future inputs include features not known in advance: {extra}"


def test_scaler_fitted_before_first_forecast():
    _, scaler = _table()
    last = scaler["fitted_on"]["last_date_ist"]
    assert last < SPLITS["validation"][0], f"LEAK: scaler fitted on data up to {last}, after forecasts start"


def test_inputs_unchanged_when_future_is_poisoned():
    df, scaler = _table()
    torch.manual_seed(0)
    model = Seq2SeqForecaster().eval()   # architecture check: random weights are enough
    checked = 0
    for day in TEST_DAYS:
        clean = make_windows(df, scaler, day, day)
        dirty = make_windows(_poison(df, day), scaler, day, day)
        assert np.array_equal(clean["feeder_idx"], dirty["feeder_idx"]), f"{day}: different windows built"
        assert clean["X_past"].shape == dirty["X_past"].shape, f"{day}: poisoning changed the table layout (test is broken)"
        for k in ["X_past", "X_future"]:
            same = np.array_equal(clean[k], dirty[k])
            assert same, (f"LEAK on {day}: {k} changed when data at/after the forecast time was "
                          f"overwritten, so {k} uses information from the future")
        assert not np.array_equal(clean["y"], dirty["y"]), f"{day}: poison did not reach the targets (test is broken)"
        with torch.no_grad():
            p_clean = model(*[torch.tensor(clean[k]) for k in ["X_past", "X_future", "feeder_idx"]])
            p_dirty = model(*[torch.tensor(dirty[k]) for k in ["X_past", "X_future", "feeder_idx"]])
        assert torch.equal(p_clean, p_dirty), f"LEAK on {day}: predictions changed when the future was poisoned"
        checked += len(clean["y"])
    print(f"    poisoning test passed on {checked} windows ({len(TEST_DAYS)} days x feeders)")


def test_decoder_lags_come_from_before_forecast_time():
    torch.manual_seed(0)
    model = Seq2SeqForecaster().eval()
    x_past = torch.zeros(1, LOOKBACK, len(PAST_FEATURES))
    hours_before = torch.arange(-LOOKBACK, 0, dtype=torch.float32)       # -168 ... -1
    x_past[0, :, PAST_FEATURES.index("load_scaled")] = hours_before
    captured = {}
    hook = model.decoder.register_forward_pre_hook(lambda m, args: captured.setdefault("x", args[0]))
    with torch.no_grad():
        model(x_past, torch.zeros(1, 24, len(FUTURE_FEATURES)), torch.zeros(1, dtype=torch.long))
    hook.remove()
    lag24 = captured["x"][0, :, len(FUTURE_FEATURES)]
    lag168 = captured["x"][0, :, len(FUTURE_FEATURES) + 1]
    assert torch.equal(lag24, torch.arange(-24, 0, dtype=torch.float32)), \
        f"LEAK: decoder 'same hour yesterday' does not use hours -24..-1: {lag24.tolist()}"
    assert torch.equal(lag168, torch.arange(-168, -144, dtype=torch.float32)), \
        f"LEAK: decoder 'same hour last week' does not use hours -168..-145: {lag168.tolist()}"
    assert (lag24 < 0).all() and (lag168 < 0).all(), "LEAK: decoder uses load at/after the forecast time"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}\n      {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} leak checks passed")
    sys.exit(1 if failed else 0)
