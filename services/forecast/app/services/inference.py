"""Inference: the production model, loaded ONCE at startup and reused for every request.

Uses the same code as src/predict.py (forecast_with_model), so the API returns exactly
what predict_next_24h returns for the same feeder, time and data.
"""
import json
from dataclasses import dataclass

import pandas as pd
import torch

from predict import MissingDataError, forecast_with_model, load_model  # src/

torch.set_num_threads(2)   # inference is tiny; leave CPU for other requests


@dataclass
class ForecastService:
    model: torch.nn.Module
    config: dict
    scaler: dict
    scored_config: dict | None     # lstm-v1: the model the reported accuracy comes from

    @classmethod
    def load(cls, settings):
        model, cfg, scaler = load_model(settings.model_version, settings.model_dir)
        scored_path = settings.model_dir / settings.scored_model_version / "config.json"
        scored = json.loads(scored_path.read_text()) if scored_path.exists() else None
        return cls(model, cfg, scaler, scored)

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


__all__ = ["ForecastService", "MissingDataError"]
