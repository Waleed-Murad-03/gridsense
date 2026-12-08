"""Anomaly scenario from brief 9.1: an inspection outcome becomes a label."""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from conftest import URLS

IST = timezone(timedelta(hours=5, minutes=30))


def test_inspection_outcome_becomes_a_label(operator):
    base = f"{URLS['anomaly']}/api/v1/anomalies"
    queue = operator.get(base, params={"top_k": 1}).raise_for_status().json()
    meter_id = queue["items"][0]["meter_id"]
    inspection = {
        "inspected_on": datetime.now(IST).date().isoformat(),
        "inspector": f"integration-{uuid4().hex}",
        "outcome": "confirmed",
    }

    feedback_url = f"{base}/{meter_id}/feedback"
    created = operator.post(feedback_url, json=inspection)
    assert created.status_code == 201, created.text
    receipt = created.json()
    assert receipt["created"] is True
    assert receipt["used_for_training"] is True
    assert receipt["label_id"] == receipt["inspection_id"]

    retried = operator.post(feedback_url, json=inspection)
    assert retried.status_code == 200, retried.text
    retry_receipt = retried.json()
    assert retry_receipt["created"] is False
    assert retry_receipt["inspection_id"] == receipt["inspection_id"]
    assert retry_receipt["label_id"] == receipt["label_id"]

    saved = operator.get(
        f"{base}/feedback-status", params={"meter_ids": meter_id},
    ).raise_for_status().json()
    assert saved["items"] == [{
        "meter_id": meter_id,
        "outcome": inspection["outcome"],
        "inspected_on": inspection["inspected_on"],
    }]
