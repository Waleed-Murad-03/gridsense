"""Forecast the next 24 hours for one feeder with a saved model.

This is the stepping stone for the FastAPI service: the API will call
predict_next_24h() and return its rows.

Python:
    from predict import predict_next_24h
    df = predict_next_24h("F06", "2024-09-29T00:00+05:30")             # lstm-v1-full by default
    df = predict_next_24h("F06", "2024-09-28T18:30Z", model_version="lstm-v1")

Command line (from services/forecast, with the venv active):
    python src/predict.py --feeder F06 --time 2024-09-29T00:00+05:30

Returns a DataFrame in the contract format (contracts/tables.sql, table `forecasts`):
    feeder_id     "F01" ... "F12"
    target_ts     start of each forecast hour, UTC (pandas Timestamp, tz=UTC)
    predicted_kw  forecast load in kW (never negative)
    model_version "lstm-v1" or "lstm-v1-full"

Inputs come from a table in the format of data/processed/forecast/forecast_table.csv.gz
(the default). For the forecast time T it needs, for that feeder:
  - the 168 hours before T: load_kw, is_outage, load_is_estimated, temp_c and calendar
    (no empty load hours, the same rule as in training)
  - the 24 hours from T on: temp_c (in real use, a weather FORECAST) and calendar
    (hour_ist, dow_ist, is_weekend, is_holiday). Load for these hours is not needed and
    is never read.
T must be the start of an hour at 00:00, 06:00, 12:00 or 18:00 India time, the forecast
times the model was trained on. Reported accuracy is for 00:00 IST forecasts.
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import Seq2SeqForecaster
from prepare_windows import FUTURE_FEATURES, HORIZON, LOOKBACK, PAST_FEATURES, TABLE, apply_scaler

MODELS = Path(__file__).resolve().parents[1] / "models"
DEFAULT_VERSION = "lstm-v1-full"
LOCAL_TZ = "Asia/Kolkata"
NEEDED = ["feeder_id", "ts_start", "load_kw", "temp_c", "hour_ist", "dow_ist",
          "is_weekend", "is_holiday", "is_outage", "load_is_estimated"]
PAST_ONLY = ["load_kw", "is_outage", "load_is_estimated"]   # only known once an hour has happened
OUTPUT_COLUMNS = ["feeder_id", "target_ts", "predicted_kw", "model_version"]


class MissingDataError(ValueError):
    """The input data is incomplete for this forecast (never guessed or filled with zero)."""


@lru_cache(maxsize=4)
def load_model(model_version=DEFAULT_VERSION, models_dir=None):
    """Model, settings and scaler saved by src/package_models.py (cached after first use)."""
    models_dir = Path(models_dir) if models_dir else MODELS
    folder = models_dir / model_version
    if not (folder / "model.pt").exists():
        raise FileNotFoundError(f"no saved model '{model_version}' in {models_dir} "
                                f"(create it with: python src/package_models.py --v1 / --full)")
    cfg = json.loads((folder / "config.json").read_text())
    scaler = json.loads((folder / "scaler.json").read_text())
    model = Seq2SeqForecaster(cell=cfg["cell"], hidden=cfg["hidden"], layers=cfg["layers"],
                              dropout=cfg["dropout"], emb_dim=cfg["emb"])
    model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
    model.eval()
    return model, cfg, scaler


@lru_cache(maxsize=1)
def _default_table():
    return pd.read_csv(TABLE, parse_dates=["ts_start"])


def _forecast_time_utc(forecast_time, origins_ist):
    t = pd.Timestamp(forecast_time)
    if t.tzinfo is None:
        raise ValueError(f"forecast_time {forecast_time!r} has no time zone; give one, e.g. "
                         "'2024-09-29T00:00+05:30' or '2024-09-28T18:30Z'")
    local = t.tz_convert(LOCAL_TZ)
    if local.minute or local.second or local.hour not in origins_ist:
        raise ValueError(f"forecast_time must be {', '.join(f'{h:02d}:00' for h in origins_ist)} India time "
                         f"(the forecast times the model was trained on); got {local:%Y-%m-%d %H:%M} IST")
    return t.tz_convert("UTC")


def _window(table, feeder_id, t, scaler):
    """X_past (1,168,10) and X_future (1,24,7), built exactly as in training."""
    missing_cols = [c for c in NEEDED if c not in table.columns]
    if missing_cols:
        raise MissingDataError(f"input table lacks columns {missing_cols}")
    hours = pd.date_range(t - pd.Timedelta(hours=LOOKBACK), periods=LOOKBACK + HORIZON, freq="h")
    g = table[table["feeder_id"] == feeder_id].copy()
    g["ts_start"] = pd.to_datetime(g["ts_start"], utc=True)
    g = g.drop_duplicates("ts_start", keep="last").set_index("ts_start").reindex(hours)
    past, future = g.index < t, g.index >= t

    absent = g["feeder_id"].isna()
    if absent.any():
        raise MissingDataError(f"{feeder_id}: {int(absent.sum())} of the {len(hours)} hours needed "
                         f"({hours[0]:%Y-%m-%d %H:%M} to {hours[-1]:%Y-%m-%d %H:%M} UTC) are not in the table")
    for c in PAST_ONLY:
        if g.loc[past, c].isna().any():
            raise MissingDataError(f"{feeder_id}: '{c}' is empty for {int(g.loc[past, c].isna().sum())} hour(s) of the "
                             "168-hour look-back; the model needs a complete week (never filled with zero)")
    for c in ["temp_c", "hour_ist", "dow_ist", "is_weekend", "is_holiday"]:
        if g[c].isna().any():
            raise MissingDataError(f"{feeder_id}: '{c}' is empty for {int(g[c].isna().sum())} hour(s); temperature and "
                             "calendar are needed for the look-back and all 24 forecast hours")

    # Load and its flags are never read for the forecast hours (see tests/test_no_leakage.py);
    # blank them so this is true by construction, whatever the table holds.
    g.loc[future, "load_kw"] = np.nan
    for c in ["is_weekend", "is_holiday", "is_outage", "load_is_estimated"]:
        col = g[c].astype(object)
        if c in PAST_ONLY:
            col[future] = False
        g[c] = col.astype(bool)
    g = apply_scaler(g.reset_index(names="ts_start"), scaler)
    x_past = g.loc[:LOOKBACK - 1, PAST_FEATURES].to_numpy(np.float32)[None]
    x_future = g.loc[LOOKBACK:, FUTURE_FEATURES].to_numpy(np.float32)[None]
    return x_past, x_future, hours[LOOKBACK:]


def predict_next_24h(feeder_id, forecast_time, model_version=DEFAULT_VERSION, table=None):
    """The next 24 hourly forecasts for one feeder, made at `forecast_time`."""
    model, cfg, scaler = load_model(model_version)
    return forecast_with_model(model, cfg, scaler, feeder_id, forecast_time,
                               _default_table() if table is None else table)


def forecast_with_model(model, cfg, scaler, feeder_id, forecast_time, table):
    """Same as predict_next_24h, for a model that is already loaded (the API loads it once)."""
    if feeder_id not in scaler["feeder_index"]:
        raise ValueError(f"unknown feeder_id {feeder_id!r}; expected one of {list(scaler['feeder_index'])}")
    t = _forecast_time_utc(forecast_time, cfg["forecast_origins_ist"])
    x_past, x_future, targets = _window(table, feeder_id, t, scaler)
    with torch.no_grad():
        scaled = model(torch.from_numpy(x_past), torch.from_numpy(x_future),
                       torch.tensor([scaler["feeder_index"][feeder_id]]))[0].numpy()
    kw = np.clip(scaled * scaler["load"]["rated_kw"][feeder_id], 0, None)
    return pd.DataFrame({"feeder_id": feeder_id, "target_ts": targets, "predicted_kw": kw.round(3),
                         "model_version": cfg["model_version"]})[OUTPUT_COLUMNS]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Forecast the next 24 hours for one feeder.")
    p.add_argument("--feeder", required=True, help="F01 ... F12")
    p.add_argument("--time", required=True, help="forecast time with time zone, e.g. 2024-09-29T00:00+05:30")
    p.add_argument("--model", default=DEFAULT_VERSION, help="lstm-v1-full (default) or lstm-v1")
    a = p.parse_args()
    out = predict_next_24h(a.feeder, a.time, a.model)
    print(out.to_string(index=False))
