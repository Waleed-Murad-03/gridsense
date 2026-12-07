from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Category = Literal[
    "outage_feeder",
    "no_power_single",
    "voltage",
    "hazard",
    "billing",
    "meter",
    "service_request",
    "acknowledgement",
]

Language = Literal["english", "hindi", "kannada", "mixed", "other"]


class ComplaintExtraction(BaseModel):
    """The fields the language model must return for one complaint."""

    category: Category
    hazard: bool
    hazard_reason: str | None = Field(default=None, max_length=200)
    area_mentioned: str | None = Field(default=None, max_length=100)
    meter_id: str | None = Field(default=None, pattern=r"^M\d{6}$")
    is_repeat: bool = False
    language: Language
    summary: str = Field(min_length=1, max_length=200)

    @field_validator("meter_id", mode="before")
    @classmethod
    def clean_meter_id(cls, value):
        # Same rule as docs/data-rules.md: trim spaces, use capitals.
        if isinstance(value, str):
            value = value.strip().upper()
            return value or None
        return value

    @model_validator(mode="after")
    def hazard_category_needs_hazard_flag(self):
        # Safety rule: a hazard complaint must always carry the hazard flag.
        if self.category == "hazard" and not self.hazard:
            raise ValueError("category is 'hazard' but hazard is false")
        return self
