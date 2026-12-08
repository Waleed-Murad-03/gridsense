from datetime import date, datetime
import gzip
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from app.main import create_app
from app.repositories.feedback_repository import SQLiteFeedbackRepository
from app.repositories.history_repository import MeterHistoryRepository
from app.repositories.score_repository import StubScoreRepository
from generate_contract_types import OUTPUT, render_types

REPO_ROOT = Path(__file__).resolve().parents[4]
CONTRACT_PATH = REPO_ROOT / "contracts" / "api" / "anomaly.yaml"


def _resolve(schema, components):
    while "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        schema = components[name]
    return schema


def _schema_types(schema):
    if "type" in schema:
        value = schema["type"]
        return set(value) if isinstance(value, list) else {value}
    types = set()
    for branch in schema.get("anyOf", []) + schema.get("oneOf", []):
        types.update(_schema_types(branch))
    return types


def _assert_schema_matches(contract_schema, app_schema, contract, openapi):
    contract_schema = _resolve(contract_schema, contract["components"]["schemas"])
    app_schema = _resolve(app_schema, openapi["components"]["schemas"])

    if "type" in contract_schema:
        assert contract_schema["type"] in _schema_types(app_schema)
    if "format" in contract_schema:
        branches = app_schema.get("anyOf", [app_schema])
        assert any(branch.get("format") == contract_schema["format"] for branch in branches)
    if "enum" in contract_schema:
        assert set(contract_schema["enum"]) <= set(app_schema["enum"])
    if contract_schema.get("nullable"):
        assert "null" in _schema_types(app_schema)

    contract_required = set(contract_schema.get("required", []))
    app_required = set(app_schema.get("required", []))
    assert contract_required <= app_required
    if "properties" in contract_schema:
        app_properties = app_schema.get("properties", {})
        for name, child in contract_schema["properties"].items():
            assert name in app_properties
            if name not in contract_required:
                assert name not in app_required, f"{name} became required"
            _assert_schema_matches(
                child, app_properties[name], contract, openapi
            )
        for name in set(app_properties) - set(contract_schema["properties"]):
            assert name not in app_required, f"extension {name} must be optional"

    if "items" in contract_schema:
        assert "items" in app_schema
        _assert_schema_matches(
            contract_schema["items"], app_schema["items"], contract, openapi
        )


def test_anomaly_openapi_preserves_contract_paths_methods_statuses_and_fields(
    tmp_path,
):
    contract = yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))
    with TestClient(
        create_app(
            score_repository=StubScoreRepository(),
            feedback_repository=SQLiteFeedbackRepository(
                tmp_path / "feedback.sqlite3"
            ),
        )
    ) as client:
        openapi = client.get("/openapi.json").json()

    for path, operations in contract["paths"].items():
        assert path in openapi["paths"]
        for method, operation in operations.items():
            assert method in openapi["paths"][path]
            actual_operation = openapi["paths"][path][method]

            expected_parameters = {
                (parameter["name"], parameter["in"])
                for parameter in operation.get("parameters", [])
            }
            actual_parameters = {
                (parameter["name"], parameter["in"])
                for parameter in actual_operation.get("parameters", [])
            }
            assert expected_parameters <= actual_parameters

            for status, response in operation.get("responses", {}).items():
                assert status in actual_operation["responses"]
                expected_content = response.get("content", {}).get(
                    "application/json", {}
                )
                if "schema" not in expected_content:
                    continue
                actual_content = actual_operation["responses"][status][
                    "content"
                ]["application/json"]
                _assert_schema_matches(
                    expected_content["schema"],
                    actual_content["schema"],
                    contract,
                    openapi,
                )

            expected_body = operation.get("requestBody", {})
            if expected_body:
                assert "requestBody" in actual_operation
                expected_schema = expected_body["content"]["application/json"][
                    "schema"
                ]
                actual_schema = actual_operation["requestBody"]["content"][
                    "application/json"
                ]["schema"]
                _assert_schema_matches(
                    expected_schema, actual_schema, contract, openapi
                )

    paths = openapi["paths"]
    assert "404" in paths["/api/v1/anomalies/{meter_id}"]["get"]["responses"]
    feedback_responses = paths[
        "/api/v1/anomalies/{meter_id}/feedback"
    ]["post"]["responses"]
    assert {"200", "409"} <= set(feedback_responses)

    def assert_optional_extensions(schema_name, names):
        schema = openapi["components"]["schemas"][schema_name]
        properties = schema["properties"]
        required = set(schema.get("required", []))
        for name in names:
            assert name in properties
            assert name not in required
            assert "Extension:" in properties[name].get("description", "")

    assert_optional_extensions("AnomalyItem", {"feeder_id", "category", "selection_method"})
    assert_optional_extensions(
        "AnomalyDetailOut",
        {"sanctioned_kw", "history_daily", "score", "rank", "reasons"},
    )
    assert_optional_extensions(
        "FeedbackOut", {"label_id", "created", "used_for_training"}
    )

    daily_schema = _resolve(
        openapi["components"]["schemas"]["AnomalyDetailOut"]["properties"][
            "history_daily"
        ]["items"],
        openapi["components"]["schemas"],
    )
    assert set(daily_schema["properties"]) == {
        "day",
        "kwh_mean",
        "peer_p10",
        "peer_median",
        "peer_p90",
    }
    assert not daily_schema.get("required")


def test_inbox_types_are_current():
    assert OUTPUT.read_text(encoding="utf-8") == render_types()


def _check_json(value, schema, components):
    """Validate the OpenAPI shapes used by the Anomaly endpoints."""
    schema = _resolve(schema, components)
    if value is None and schema.get("nullable"):
        return
    if "anyOf" in schema:
        for alternative in schema["anyOf"]:
            try:
                _check_json(value, alternative, components)
                return
            except AssertionError:
                continue
        raise AssertionError(f"{value!r} failed every alternative: {schema}")
    kind = schema["type"]
    allowed = {
        "number": (float, int), "integer": (int,), "string": (str,),
        "boolean": (bool,), "array": (list,), "object": (dict,), "null": (type(None),),
    }
    assert type(value) in allowed[kind], (value, schema)
    if "enum" in schema:
        assert value in schema["enum"]
    if "minimum" in schema:
        assert value >= schema["minimum"]
    if schema.get("format") == "date":
        assert date.fromisoformat(value).isoformat() == value
    if schema.get("format") == "date-time":
        assert datetime.fromisoformat(value).tzinfo is not None
    if kind == "array":
        for item in value:
            _check_json(item, schema["items"], components)
    if kind == "object":
        assert set(schema.get("required", ())) <= value.keys()
        for key, item in value.items():
            child = schema.get("properties", {}).get(key, schema.get("additionalProperties"))
            if child is not None:
                _check_json(item, child, components)


def test_http_responses_match_shared_anomaly_contract(operator_client, tmp_path):
    history = tmp_path / "history.csv.gz"
    with gzip.open(history, "wt", encoding="utf-8") as output:
        output.write(
            "meter_id,day,consumption_kwh,peer_lower_kwh,peer_upper_kwh,peer_count\n"
            "M000346,2024-09-30,,,,3\n"
        )
    operator_client.app.state.history_repository = MeterHistoryRepository(history)
    contract = yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))
    base = "/api/v1/anomalies"
    detail = f"{base}/{{meter_id}}"
    meter = f"{base}/M000346"
    feedback_url = meter + "/feedback"
    feedback = {"outcome": "confirmed", "inspector": "contract-test", "inspected_on": "2024-09-30"}
    created = operator_client.post(feedback_url, json=feedback)
    retry = operator_client.post(feedback_url, json=feedback)
    notes_conflict = operator_client.post(feedback_url, json={**feedback, "notes": "Changed note"})
    cases = [
        ("get", base, 200, operator_client.get(base + "?selection=inspection_queue")),
        ("get", detail, 200, operator_client.get(meter)),
        ("get", detail + "/history", 200, operator_client.get(meter + "/history")),
        ("get", detail + "/history", 422, operator_client.get(meter + "/history?start_date=not-a-date")),
        ("get", base + "/feedback-status", 200, operator_client.get(
            base + "/feedback-status", params={"meter_ids": "M000346"},
        )),
        ("post", detail + "/feedback", 201, created),
        ("post", detail + "/feedback", 200, retry),
        ("post", detail + "/feedback", 409, notes_conflict),
        ("post", detail + "/feedback", 422, operator_client.post(
            feedback_url, json={"outcome": "confirmed", "inspector": "contract-test"},
        )),
    ]
    for method, path, status, response in cases:
        assert response.status_code == status, response.text
        schema = contract["paths"][path][method]["responses"][str(status)]["content"]["application/json"]["schema"]
        _check_json(response.json(), schema, contract["components"]["schemas"])
    assert created.json()["created"] is True
    assert retry.json()["created"] is False
    assert retry.json()["inspection_id"] == created.json()["inspection_id"]
    assert notes_conflict.json()["code"] == "feedback_conflict"
    assert notes_conflict.json()["request_id"] == notes_conflict.headers["X-Request-ID"]
