from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from app.main import create_app
from app.repositories.feedback_repository import SQLiteFeedbackRepository
from app.repositories.score_repository import StubScoreRepository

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
        assert app_schema.get("format") == contract_schema["format"]
    if "enum" in contract_schema:
        assert set(contract_schema["enum"]) <= set(app_schema["enum"])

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

    assert_optional_extensions("AnomalyItem", {"feeder_id", "category"})
    assert_optional_extensions(
        "AnomalyDetailOut",
        {"sanctioned_kw", "history_daily", "score", "rank", "reasons"},
    )
    assert_optional_extensions(
        "FeedbackOut", {"label_id", "created", "used_for_training"}
    )
    assert_optional_extensions("FeedbackIn", {"inspected_on"})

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
