from datetime import date

import pytest

from app.core.auth import create_token


BASE = "/api/v1/anomalies"
FEEDBACK = {
    "outcome": "confirmed",
    "inspector": "inspector-17",
    "inspected_on": "2024-09-28",
    "notes": "Seal was damaged.",
}


def assert_error_envelope(response, status_code: int) -> None:
    assert response.status_code == status_code
    body = response.json()
    assert set(body) == {"code", "message", "request_id"}
    assert body["request_id"]
    assert response.headers["X-Request-ID"] == body["request_id"]


def test_health_readiness_and_model_info(operator_client):
    health = operator_client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    ready = operator_client.get("/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready"}

    info = operator_client.get("/model-info")
    assert info.status_code == 200
    assert info.json()["service"] == "anomaly"
    assert info.json()["stub"] is True
    assert info.json()["model_version"] == "stub-0.1.0"


def test_list_is_ranked_and_obeys_top_k_and_feeder_filter(operator_client):
    response = operator_client.get(BASE, params={"top_k": 5})
    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) == 5
    assert [item["rank"] for item in items] == sorted(
        item["rank"] for item in items
    )
    assert all("selection_method" not in item for item in items)

    feeder = operator_client.get(BASE, params={"feeder_id": "F07", "top_k": 20})
    assert feeder.status_code == 200
    assert len(feeder.json()["items"]) == 3
    assert {item["feeder_id"] for item in feeder.json()["items"]} == {"F07"}

    empty = operator_client.get(BASE, params={"feeder_id": "F12"})
    assert empty.status_code == 200
    assert empty.json()["items"] == []


def test_inspection_display_reserves_five_places_from_the_remaining_pool(operator_client):
    ranked = operator_client.get(BASE, params={"top_k": 200}).json()["items"]
    params = {"top_k": 20, "selection": "inspection_queue"}
    response = operator_client.get(BASE, params=params)
    assert response.status_code == 200
    queue = response.json()["items"]
    assert len(queue) == len({item["meter_id"] for item in queue}) == 20
    assert [item["meter_id"] for item in queue[:15]] == [
        item["meter_id"] for item in ranked[:15]
    ]
    assert [item["selection_method"] for item in queue] == (
        ["top_ranked"] * 15 + ["random_exploration"] * 5
    )
    assert any(item["rank"] > 20 for item in queue[15:])
    assert operator_client.get(BASE, params=params).json()["items"] == queue
    assert operator_client.get(BASE, params={"top_k": 20}).json()["items"] == ranked[:20]


def test_inspection_display_handles_small_and_empty_pools(operator_client):
    params = {"top_k": 20, "selection": "inspection_queue", "feeder_id": "F07"}
    queue = operator_client.get(BASE, params=params).json()["items"]
    assert len(queue) == 3
    assert all(
        item["selection_method"] == "random_exploration" and item["feeder_id"] == "F07"
        for item in queue
    )
    small = operator_client.get(BASE, params={**params, "top_k": 2}).json()["items"]
    assert len(small) == 2
    assert all(item["selection_method"] == "top_ranked" for item in small)
    empty = operator_client.get(BASE, params={**params, "since": "2024-10-01T00:00:00Z"})
    assert empty.status_code == 200
    assert empty.json()["items"] == []


def test_inspection_display_below_twenty_keeps_every_pick_ranked(operator_client):
    params = {"top_k": 19}
    ranked = operator_client.get(BASE, params=params).json()["items"]
    displayed = operator_client.get(BASE, params={**params, "selection": "inspection_queue"}).json()["items"]
    assert len(displayed) == 19
    assert displayed == [{**item, "selection_method": "top_ranked"} for item in ranked]


@pytest.mark.parametrize(
    "params",
    [
        {"feeder_id": "F13"},
        {"feeder_id": "feeder-1"},
        {"top_k": 0},
        {"top_k": 201},
        {"since": "not-a-date"},
        {"selection": "unknown"},
    ],
)
def test_list_validation_returns_shared_error(params, operator_client):
    response = operator_client.get(BASE, params=params)
    assert_error_envelope(response, 422)


def test_list_since_filters_scored_at(operator_client):
    response = operator_client.get(
        BASE, params={"since": "2024-10-01T00:00:00Z"}
    )
    assert response.status_code == 200
    assert response.json()["items"] == []


def test_list_since_includes_scores_at_the_cutoff(operator_client):
    response = operator_client.get(
        BASE, params={"since": "2024-09-30T00:00:00Z"}
    )
    assert response.status_code == 200
    assert len(response.json()["items"]) == 20


def test_detail_returns_contract_fields_extensions_and_ninety_days(operator_client):
    response = operator_client.get(f"{BASE}/M000346")
    assert response.status_code == 200
    detail = response.json()
    assert detail["meter_id"] == "M000346"
    assert detail["feeder_id"] == "F07"
    assert detail["category"] == "household"
    assert detail["sanctioned_kw"] == 5.0
    assert detail["score"] == 0.93
    assert detail["reasons"] == ["zero_streak_max"]
    assert len(detail["history_kwh"]) == 90
    assert len(detail["peer_band_kwh"]) == 90
    assert len(detail["history_daily"]) == 90
    assert detail["history_daily"][-1]["day"] == "2024-09-30"
    assert all(point["kwh_mean"] == 0 for point in detail["history_daily"])

    listed = operator_client.get(
        BASE, params={"feeder_id": "F07", "top_k": 20}
    ).json()["items"]
    meter_row = next(item for item in listed if item["meter_id"] == "M000346")
    assert detail["rank"] == meter_row["rank"]
    assert detail["score"] == meter_row["score"]


def test_stopped_reporting_meter_marks_missing_daily_values(operator_client):
    detail = operator_client.get(f"{BASE}/M000359").json()
    before_stop = [
        point
        for point in detail["history_daily"]
        if point["day"] < "2024-08-15"
    ]
    after_stop = [
        point
        for point in detail["history_daily"]
        if point["day"] >= "2024-08-15"
    ]
    assert before_stop and all(point["kwh_mean"] is not None for point in before_stop)
    assert after_stop and all(point["kwh_mean"] is None for point in after_stop)
    assert all(isinstance(value, (int, float)) for value in detail["history_kwh"])


def test_unknown_detail_uses_shared_404_and_invalid_id_uses_422(operator_client):
    assert_error_envelope(operator_client.get(f"{BASE}/M999999"), 404)
    assert_error_envelope(operator_client.get(f"{BASE}/M123"), 422)


def test_feedback_is_idempotent_and_preserves_contract_fields(operator_client):
    first = operator_client.post(f"{BASE}/M000346/feedback", json=FEEDBACK)
    assert first.status_code == 201
    first_body = first.json()
    assert first_body["created"] is True
    assert first_body["used_for_training"] is True
    assert first_body["inspection_id"] == first_body["label_id"]
    assert first_body["status"] == "recorded"

    retry = operator_client.post(f"{BASE}/M000346/feedback", json=FEEDBACK)
    assert retry.status_code == 200
    retry_body = retry.json()
    assert retry_body["created"] is False
    assert retry_body["inspection_id"] == first_body["inspection_id"]
    assert retry_body["label_id"] == first_body["label_id"]


def test_feedback_conflict_and_access_denied(operator_client):
    first = operator_client.post(f"{BASE}/M000359/feedback", json=FEEDBACK)
    assert first.status_code == 201

    conflict = dict(FEEDBACK, outcome="no_issue")
    assert_error_envelope(
        operator_client.post(f"{BASE}/M000359/feedback", json=conflict), 409
    )

    denied = dict(
        FEEDBACK,
        outcome="access_denied",
        inspector="inspector-18",
        inspected_on=date(2024, 9, 29).isoformat(),
    )
    response = operator_client.post(f"{BASE}/M000409/feedback", json=denied)
    assert response.status_code == 201
    assert response.json()["used_for_training"] is False


def test_feedback_requires_idempotency_fields(operator_client):
    response = operator_client.post(
        f"{BASE}/M000346/feedback",
        json={"outcome": "confirmed", "inspector": "inspector-17"},
    )
    assert_error_envelope(response, 422)

    invalid_outcome = dict(FEEDBACK, outcome="unknown")
    assert_error_envelope(
        operator_client.post(
            f"{BASE}/M000346/feedback", json=invalid_outcome
        ),
        422,
    )


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("get", BASE, {}),
        ("get", f"{BASE}/M000346", {}),
        ("get", f"{BASE}/feedback-status?meter_ids=M000346", {}),
        ("post", f"{BASE}/M000346/feedback", {"json": FEEDBACK}),
    ],
)
def test_every_anomaly_route_requires_auth(client, method, path, kwargs):
    response = getattr(client, method)(path, **kwargs)
    assert_error_envelope(response, 401)


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("get", BASE, {}),
        ("get", f"{BASE}/M000346", {}),
        ("get", f"{BASE}/feedback-status?meter_ids=M000346", {}),
        ("post", f"{BASE}/M000346/feedback", {"json": FEEDBACK}),
    ],
)
def test_every_anomaly_route_requires_operator(
    planner_client, method, path, kwargs
):
    response = getattr(planner_client, method)(path, **kwargs)
    assert_error_envelope(response, 403)


def test_request_id_is_echoed_on_success(operator_client):
    response = operator_client.get(
        BASE, headers={"X-Request-ID": "stub-request-123"}
    )
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "stub-request-123"


def test_signed_operator_token_is_accepted(client):
    token = create_token(
        "test-operator",
        "operator",
        client.app.state.settings.jwt_secret,
    )
    response = client.get(
        BASE, headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200
