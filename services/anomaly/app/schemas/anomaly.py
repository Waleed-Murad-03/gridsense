from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Outcome = Literal["confirmed", "no_issue", "false_positive", "access_denied"]


class ErrorOut(BaseModel):
    code: str
    message: str
    request_id: str


class AnomalyItem(BaseModel):
    meter_id: str = Field(examples=["M000346"])
    score: float = Field(default=None, ge=0, le=1, examples=[0.93])
    rank: int = Field(default=None, ge=1, examples=[7])
    reasons: list[str] = Field(default=None, examples=[["zero_streak_max"]])
    model_version: str = Field(default=None, examples=["stub-0.1.0"])
    run_id: str = Field(default=None, examples=["stub-run-2024-09-30"])
    scored_at: datetime = Field(
        default=None, examples=["2024-09-30T00:00:00Z"]
    )
    feeder_id: str = Field(
        default=None,
        description="Extension: feeder owning the meter.",
        examples=["F07"],
    )
    category: str = Field(
        default=None,
        description="Extension: meter peer category.",
        examples=["household"],
    )
    selection_method: Literal["top_ranked", "random_exploration"] = Field(
        default=None,
        description="Extension: selection reason for inspection queue rows only.",
    )


class AnomalyListOut(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "items": [
                        {
                            "meter_id": "M000346",
                            "feeder_id": "F07",
                            "category": "household",
                            "score": 0.93,
                            "rank": 7,
                            "reasons": ["zero_streak_max"],
                            "model_version": "stub-0.1.0",
                            "run_id": "stub-run-2024-09-30",
                            "scored_at": "2024-09-30T00:00:00Z",
                        }
                    ],
                    "model_version": "stub-0.1.0",
                }
            ]
        }
    )
    items: list[AnomalyItem] = Field(examples=[[]])
    model_version: str = Field(default=None, examples=["stub-0.1.0"])
    readings_through: date = Field(
        default=None, description="Inclusive IST readings cutoff of the published scoring run.",
    )


class DailyHistoryPoint(BaseModel):
    day: date = Field(default=None, description="IST calendar date.")
    kwh_mean: float | None = Field(default=None)
    peer_p10: float = Field(default=None)
    peer_median: float = Field(default=None)
    peer_p90: float = Field(default=None)


class MeterHistoryDay(BaseModel):
    day: date = Field(description="Calendar date in Asia/Kolkata.")
    consumption_kwh: float | None = Field(ge=0, allow_inf_nan=False)
    peer_lower_kwh: float | None = Field(ge=0, allow_inf_nan=False)
    peer_upper_kwh: float | None = Field(ge=0, allow_inf_nan=False)
    peer_count: int = Field(ge=0)


class MeterHistoryOut(BaseModel):
    meter_id: str
    days: list[MeterHistoryDay]


class AnomalyDetailOut(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "meter_id": "M000346",
                    "feeder_id": "F07",
                    "category": "household",
                    "sanctioned_kw": 5.0,
                    "score": 0.93,
                    "rank": 7,
                    "reasons": ["zero_streak_max"],
                    "history_kwh": [0.0],
                    "peer_band_kwh": [1.8],
                    "history_daily": [
                        {
                            "day": "2024-09-30",
                            "kwh_mean": 0.0,
                            "peer_p10": 1.3,
                            "peer_median": 1.8,
                            "peer_p90": 2.4,
                        }
                    ],
                    "features": {"zero_streak_max": 2184},
                }
            ]
        }
    )
    meter_id: str = Field(examples=["M000346"])
    feeder_id: str = Field(default=None, examples=["F07"])
    category: str = Field(default=None, examples=["household"])
    history_kwh: list[float] = Field(
        default=None,
        description="Contract field retained as a numeric daily series.",
    )
    peer_band_kwh: list[float] = Field(
        default=None,
        description="Contract field retained as the daily peer-median series.",
    )
    features: dict[str, float | int | bool | None] = Field(default=None)
    sanctioned_kw: float = Field(
        default=None,
        description="Extension: meter sanctioned load in kW.",
        examples=[5.0],
    )
    history_daily: list[DailyHistoryPoint] = Field(
        default=None,
        description=(
            "Extension: 90 daily observations. Dates and peer bands are in "
            "Asia/Kolkata; null kWh means the meter had stopped reporting."
        ),
    )
    score: float = Field(
        default=None,
        ge=0,
        le=1,
        description="Extension: the meter's current stub ranking score.",
    )
    rank: int = Field(
        default=None,
        ge=1,
        description="Extension: the global rank shared with the list endpoint.",
    )
    reasons: list[str] = Field(
        default=None,
        description="Extension: feature names supporting the flag.",
    )


class FeedbackStatus(BaseModel):
    meter_id: str
    outcome: Outcome
    inspected_on: date | None


class FeedbackStatusList(BaseModel):
    items: list[FeedbackStatus]


class FeedbackIn(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "outcome": "confirmed",
                    "inspector": "inspector-17",
                    "inspected_on": "2024-09-28",
                    "notes": "Seal was damaged.",
                }
            ]
        }
    )
    outcome: Outcome = Field(
        examples=["confirmed"],
    )
    inspector: str = Field(examples=["inspector-17"])
    notes: str = Field(default=None, examples=["Seal was damaged."])
    inspected_on: date = Field(
        description=(
            "Required inspection date in Asia/Kolkata. Part of the retry key."
        ),
        examples=["2024-09-28"],
    )


class FeedbackOut(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "inspection_id": "label-0001",
                    "label_id": "label-0001",
                    "status": "recorded",
                    "created": True,
                    "used_for_training": True,
                }
            ]
        }
    )
    inspection_id: str = Field(examples=["label-0001"])
    status: str = Field(examples=["recorded"])
    label_id: str = Field(
        default=None,
        description="Extension: stable identifier for this inspection label.",
    )
    created: bool = Field(
        default=None,
        description="Extension: false when an identical request was retried.",
    )
    used_for_training: bool = Field(
        default=None,
        description="Extension: false for access_denied outcomes.",
    )
