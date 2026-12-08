"""Inference: the production model, loaded ONCE at startup and reused for every request.

Uses the same code as src/predict.py (forecast_with_model), so the API returns exactly
what predict_next_24h returns for the same feeder, time and data.
"""
import json
from dataclasses import dataclass, field

import pandas as pd
import torch

from predict import MissingDataError, _forecast_time_utc, forecast_with_model, load_model  # src/

torch.set_num_threads(2)   # inference is tiny; leave CPU for other requests


@dataclass
class ForecastService:
    model: torch.nn.Module
    config: dict
    scaler: dict
    scored_config: dict | None     # lstm-v1: the model the reported accuracy comes from
    source: dict = field(default_factory=lambda: {"model_source": "folder"})   # where the model came from

    @classmethod
    def load(cls, settings):
        """FORECAST_MODEL_SOURCE=folder (default): FORECAST_MODEL_VERSION from FORECAST_MODEL_DIR.
        FORECAST_MODEL_SOURCE=registry: the "champion" alias of gridsense-forecast in MLflow
        (MLFLOW_TRACKING_URI). If the registry cannot be read, loading fails and /ready says so."""
        if settings.model_source == "registry":
            from app.registry.registry import load_champion
            model, cfg, scaler, source = load_champion(settings)
        else:
            model, cfg, scaler = load_model(settings.model_version, settings.model_dir)
            source = {"model_source": "folder"}
        scored_path = settings.model_dir / settings.scored_model_version / "config.json"
        scored = json.loads(scored_path.read_text()) if scored_path.exists() else None
        return cls(model, cfg, scaler, scored, source)

    @property
    def model_version(self) -> str:
        return self.config["model_version"]

    @property
    def feeder_ids(self) -> list[str]:
        return list(self.scaler["feeder_index"])

    @property
    def horizon_hours(self) -> int:
        return int(self.config["horizon_hours"])

    def forecast(self, feeder_id: str, forecast_time: pd.Timestamp, model_input: pd.DataFrame) -> pd.DataFrame:
        """24 rows: feeder_id, target_ts (UTC), predicted_kw, model_version.
        Raises MissingDataError if the input is incomplete (never guessed or zero-filled)."""
        return forecast_with_model(self.model, self.config, self.scaler, feeder_id, forecast_time, model_input)


def resolve_as_of(setting: str | None, repository, forecaster: ForecastService) -> pd.Timestamp:
    """The service's "now" = the forecast time used by every forecast route.

    FORECAST_AS_OF if set (with a time zone, at 00/06/12/18 India time); otherwise the last
    00:00 India time in the data that has temperature for all 24 forecast hours.
    """
    if setting:
        return _forecast_time_utc(setting, forecaster.config["forecast_origins_ist"])
    return repository.latest_forecast_time(forecaster.horizon_hours)


__all__ = ["ForecastService", "MissingDataError", "resolve_as_of"]
