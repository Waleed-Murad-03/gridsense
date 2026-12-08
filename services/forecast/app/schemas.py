"""Response shapes, following contracts/api/forecast.yaml.

Fields marked "additive" are not in the starter contract; the contract allows the owning
squad to add fields (never remove or rename the ones that are there).
Times are UTC (ISO 8601), power in kW, energy in kWh, WAPE in percent.
"""
from datetime import date, datetime

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class Point(BaseModel):
    target_ts: datetime = Field(description="start of the forecast hour, UTC")
    predicted_kw: float


class Forecast(BaseModel):
    feeder_id: str
    model_version: str
    points: list[Point]
    as_of: datetime = Field(description="additive: forecast time (UTC) the forecast was made at")


class ActualPoint(BaseModel):
    target_ts: datetime = Field(description="start of the hour, UTC")
    actual_kw: float | None = Field(description="measured load in kW; null when missing (never zero-filled)")
    is_outage: bool | None = Field(description="true inside an outage (the low load is real); null when there is no row")
    is_estimated: bool | None = Field(description="true when the cleaned value was estimated; null when there is no row")


class Actuals(BaseModel):
    """Additive route: measured load for the same hours as the forecast."""
    feeder_id: str
    as_of: datetime = Field(description="forecast time (UTC); the first hour returned, same as the forecast")
    points: list[ActualPoint]
    note: str = Field(description="where the measured load comes from")


class SummaryItem(BaseModel):
    feeder_id: str
    peak_kw: float
    peak_ts: datetime
    energy_kwh: float


class Unavailable(BaseModel):
    feeder_id: str
    reason: str


class ForecastSummary(BaseModel):
    items: list[SummaryItem]
    model_version: str
    as_of: datetime = Field(description="additive: forecast time (UTC) = start of 'tomorrow' (00:00 India time)")
    forecast_date_ist: date = Field(description="additive: the India-time day the peak and energy are for")
    unavailable: list[Unavailable] = Field(default_factory=list,
                                           description="additive: feeders with no forecast and why (never guessed)")


class Score(BaseModel):
    wape: float = Field(description="percent")
    rmse: float = Field(description="kW")


class Accuracy(BaseModel):
    feeder_id: str
    window: str
    wape: float = Field(description="percent; outage hours excluded")
    rmse: float = Field(description="kW; outage hours excluded")
    baselines: dict[str, Score]
    model_version: str = Field(description="the model that was scored (lstm-v1); see note")
    period_start: date = Field(description="additive: first India-time day scored")
    period_end: date = Field(description="additive: last India-time day scored")
    hours: int = Field(description="additive: hours scored")
    note: str = Field(description="additive")


class Health(BaseModel):
    status: str


class Readiness(BaseModel):
    status: str
    checks: dict[str, str]


class ModelInfo(BaseModel):
    model_version: str
    based_on_run: str
    trained_on_ist: list[str]
    train_windows: int
    epochs: int | str
    n_parameters: int
    settings: dict
    lookback_hours: int
    horizon_hours: int
    forecast_origins_ist: list[int]
    as_of: datetime | None
    data_last_ts: datetime | None
    accuracy_model_version: str | None
    reported_accuracy: dict | None
    note: str
    # Additive: where the served model came from (FORECAST_MODEL_SOURCE).
    model_source: str = "folder"                 # folder | registry
    registered_model: str | None = None          # e.g. gridsense-forecast (registry only)
    registry_version: str | None = None          # the MLflow model version number (registry only)
    registry_alias: str | None = None            # champion (registry only)
