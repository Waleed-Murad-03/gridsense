import pytest
from pydantic import ValidationError

from app.schemas.complaint import ComplaintExtraction


def valid_fields(**changes):
    fields = {
        "category": "outage_feeder",
        "hazard": False,
        "area_mentioned": "Hospital Road",
        "meter_id": "M000134",
        "language": "english",
        "summary": "Whole colony has no power.",
    }
    fields.update(changes)
    return fields


def test_valid_complaint_is_accepted():
    result = ComplaintExtraction(**valid_fields())
    assert result.category == "outage_feeder"
    assert result.is_repeat is False


def test_unknown_category_is_rejected():
    with pytest.raises(ValidationError):
        ComplaintExtraction(**valid_fields(category="power_problem"))


def test_meter_id_is_cleaned():
    result = ComplaintExtraction(**valid_fields(meter_id="  m000121 "))
    assert result.meter_id == "M000121"


def test_bad_meter_id_is_rejected():
    with pytest.raises(ValidationError):
        ComplaintExtraction(**valid_fields(meter_id="M12"))


def test_empty_meter_id_becomes_none():
    result = ComplaintExtraction(**valid_fields(meter_id="   "))
    assert result.meter_id is None


def test_hazard_category_without_hazard_flag_is_rejected():
    with pytest.raises(ValidationError):
        ComplaintExtraction(**valid_fields(category="hazard", hazard=False))


def test_hazard_category_with_hazard_flag_is_accepted():
    result = ComplaintExtraction(
        **valid_fields(category="hazard", hazard=True, hazard_reason="Sparks and smoke")
    )
    assert result.hazard is True


def test_empty_summary_is_rejected():
    with pytest.raises(ValidationError):
        ComplaintExtraction(**valid_fields(summary=""))
