import pandas as pd
import pytest

from daily_history import build_daily_history


def make_inputs(
    *,
    values_by_meter=None,
    missing_hours=None,
    estimated_hours=None,
    masked_hours=None,
    meter_rows=None,
):
    meter_rows = meter_rows or [
        ("M000001", "F01", "household"),
        ("M000002", "F01", "household"),
        ("M000003", "F02", "household"),
        ("M000004", "F02", "household"),
        ("M000005", "F03", "commercial"),
    ]
    meters = pd.DataFrame(
        meter_rows, columns=["meter_id", "feeder_id", "category"]
    )
    values_by_meter = values_by_meter or {
        "M000001": 10.0,
        "M000002": 2.0,
        "M000003": 4.0,
        "M000004": 8.0,
        "M000005": 100.0,
    }
    missing_hours = missing_hours or {}
    estimated_hours = estimated_hours or {}
    masked_hours = masked_hours or {}
    rows = []
    for meter_id, _, _ in meter_rows:
        for hour in range(24):
            if hour in missing_hours.get(meter_id, set()):
                continue
            rows.append(
                {
                    "meter_id": meter_id,
                    "ts_start": pd.Timestamp("2023-12-31 18:30", tz="UTC")
                    + pd.Timedelta(hours=hour),
                    "kwh": values_by_meter[meter_id],
                    "is_estimated": hour in estimated_hours.get(meter_id, set()),
                    "is_masked": hour in masked_hours.get(meter_id, set()),
                }
            )
    readings = pd.DataFrame(rows)
    outages = pd.DataFrame(columns=["feeder_id", "start_ts", "end_ts"])
    return readings, meters, outages


def test_daily_totals_and_category_peer_quartiles_exclude_selected_meter():
    readings, meters, outages = make_inputs()
    history = build_daily_history(
        readings, meters, outages, min_peer_meters=3
    ).set_index("meter_id")

    selected = history.loc["M000001"]
    assert selected["day"] == "2024-01-01"
    assert selected["consumption_kwh"] == 240
    assert selected["valid_hours"] == 24
    assert selected["peer_count"] == 3
    assert selected["peer_lower_kwh"] == 72
    assert selected["peer_upper_kwh"] == 144

    commercial = history.loc["M000005"]
    assert commercial["peer_count"] == 0
    assert pd.isna(commercial["peer_lower_kwh"])
    assert pd.isna(commercial["peer_upper_kwh"])


@pytest.mark.parametrize("flag", ["missing", "estimated", "masked"])
def test_incomplete_or_unusable_hour_keeps_daily_consumption_null(flag):
    readings, meters, outages = make_inputs(**{flag + "_hours": {"M000001": {3}}})
    selected = build_daily_history(
        readings, meters, outages, min_peer_meters=3
    ).set_index("meter_id").loc["M000001"]

    assert selected["valid_hours"] == 23
    assert pd.isna(selected["consumption_kwh"])
    assert selected["peer_count"] == 3


def test_outage_mask_removes_the_affected_feeder_hour_from_daily_total():
    readings, meters, _ = make_inputs()
    outages = pd.DataFrame(
        [
            {
                "feeder_id": "F01",
                "start_ts": "2023-12-31T19:30:00Z",
                "end_ts": "2023-12-31T20:30:00Z",
            }
        ]
    )
    selected = build_daily_history(
        readings, meters, outages, min_peer_meters=3
    ).set_index("meter_id").loc["M000001"]
    assert selected["valid_hours"] == 23
    assert pd.isna(selected["consumption_kwh"])


def test_insufficient_peer_count_keeps_band_null_but_reports_count():
    meters_rows = [
        ("M000001", "F01", "household"),
        ("M000002", "F01", "household"),
    ]
    readings, meters, outages = make_inputs(meter_rows=meters_rows)
    selected = build_daily_history(readings, meters, outages).set_index(
        "meter_id"
    ).loc["M000001"]
    assert selected["peer_count"] == 1
    assert pd.isna(selected["peer_lower_kwh"])
    assert pd.isna(selected["peer_upper_kwh"])


def test_duplicate_meter_timestamp_is_rejected():
    readings, meters, outages = make_inputs()
    readings = pd.concat([readings, readings.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate meter/timestamp"):
        build_daily_history(readings, meters, outages)


def test_peer_counts_use_only_complete_days_and_keep_actual_zero():
    readings, meters, outages = make_inputs(
        values_by_meter={
            "M000001": 10, "M000002": 0, "M000003": 4, "M000004": 4, "M000005": 100,
        },
        estimated_hours={"M000003": {1}},
        masked_hours={"M000004": {1}},
    )
    history = build_daily_history(
        readings, meters, outages, min_peer_meters=1
    ).set_index("meter_id")
    assert history.loc["M000002", "consumption_kwh"] == 0
    assert history.loc["M000001", "peer_count"] == 1
    assert history.loc["M000001", "peer_lower_kwh"] == 0
    assert history.loc["M000003", "peer_count"] == 2
    assert history.loc["M000003", "peer_upper_kwh"] == 180
    assert history.loc["M000005", "peer_count"] == 0


def test_history_keeps_blank_ist_calendar_dates():
    readings, meters, outages = make_inputs()
    later = readings.assign(ts_start=readings["ts_start"] + pd.Timedelta(days=2))
    readings = pd.concat([readings, later], ignore_index=True)
    readings.index += 1000
    readings = readings.sample(frac=1, random_state=42)
    history = build_daily_history(readings, meters, outages, min_peer_meters=3)
    selected = history[history["meter_id"].eq("M000001")]
    assert selected["day"].tolist() == ["2024-01-01", "2024-01-02", "2024-01-03"]
    assert selected["valid_hours"].tolist() == [24, 0, 24]
    assert selected["peer_count"].tolist() == [3, 0, 3]
    assert pd.isna(selected.iloc[1]["consumption_kwh"])
    assert pd.isna(selected.iloc[1]["peer_lower_kwh"])


def test_quartiles_match_direct_leave_one_out_reference_with_ties():
    import numpy as np

    readings, meters, outages = make_inputs()
    readings.loc[readings["meter_id"].eq("M000003"), "kwh"] = 2
    result = build_daily_history(readings, meters, outages, min_peer_meters=3)
    household = result[result["meter_id"].ne("M000005")]
    for index, row in household.iterrows():
        peers = household.drop(index)["consumption_kwh"]
        assert [row["peer_lower_kwh"], row["peer_upper_kwh"]] == pytest.approx(
            np.quantile(peers, [0.25, 0.75])
        )
