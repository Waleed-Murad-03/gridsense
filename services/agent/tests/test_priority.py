import pytest

from app.services.priority import MAX_CUSTOMERS, MAX_OUTAGE_HOURS, compute_priority


def test_hazard_beats_the_worst_case_without_hazard():
    worst_without_hazard = compute_priority(
        affected_customers=MAX_CUSTOMERS * 10,
        critical_facility=True,
        safety_hazard=False,
        outage_hours=MAX_OUTAGE_HOURS * 10,
    )
    smallest_hazard = compute_priority(
        affected_customers=0,
        critical_facility=False,
        safety_hazard=True,
        outage_hours=0,
    )
    assert smallest_hazard.score > worst_without_hazard.score
    assert smallest_hazard.band == "P1"
    assert worst_without_hazard.band != "P1"


def test_more_customers_means_higher_priority():
    few = compute_priority(5, False, False, 1)
    many = compute_priority(50, False, False, 1)
    assert many.score > few.score


def test_customer_effect_grows_slowly():
    # Going from 1 to 10 customers matters more than going from 100 to 110.
    small_step = (
        compute_priority(10, False, False, 0).score
        - compute_priority(1, False, False, 0).score
    )
    big_step = (
        compute_priority(110, False, False, 0).score
        - compute_priority(100, False, False, 0).score
    )
    assert small_step > big_step


def test_critical_facility_adds_its_weight():
    without = compute_priority(20, False, False, 1)
    with_facility = compute_priority(20, True, False, 1)
    assert with_facility.score - without.score == pytest.approx(3.0)


def test_outage_hours_are_capped():
    six_hours = compute_priority(20, False, False, 6)
    sixty_hours = compute_priority(20, False, False, 60)
    assert sixty_hours.score == six_hours.score


def test_breakdown_adds_up_to_score():
    result = compute_priority(50, True, False, 2)
    assert sum(result.breakdown.values()) == pytest.approx(result.score)


def test_single_house_is_low_priority():
    assert compute_priority(1, False, False, 0.5).band == "P4"


def test_feeder_outage_bands():
    assert compute_priority(50, False, False, 1).band == "P3"
    assert compute_priority(50, True, False, 1).band == "P2"


@pytest.mark.parametrize("customers, hours", [(-1, 1), (10, -0.5)])
def test_negative_inputs_are_rejected(customers, hours):
    with pytest.raises(ValueError):
        compute_priority(customers, False, False, hours)
