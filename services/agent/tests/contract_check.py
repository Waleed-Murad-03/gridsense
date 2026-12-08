"""Shared helper: does a running app's OpenAPI keep every promise in our contract?

Rules (contracts/conventions.md: additive changes only):
- every path and method in the contract exists in the app;
- every field the contract lists for a 200 response exists in the app's response.
Extra paths and extra fields in the app are allowed.
"""

from pathlib import Path

import yaml

CONTRACTS = Path(__file__).resolve().parents[3] / "contracts" / "api"


def _resolve(schema: dict, spec: dict) -> dict:
    """Follow $ref and allOf/anyOf so we can read the real properties."""
    if "$ref" in schema:
        name = schema["$ref"].split("/")[-1]
        return _resolve(spec["components"]["schemas"][name], spec)
    for key in ("allOf", "anyOf"):
        if key in schema:
            merged: dict = {"properties": {}}
            for part in schema[key]:
                part = _resolve(part, spec)
                merged["properties"].update(part.get("properties", {}))
                if "items" in part:
                    merged["items"] = part["items"]
            return merged
    return schema


def _missing(
    contract: dict, cspec: dict, app: dict, aspec: dict, where: str
) -> list[str]:
    contract, app = _resolve(contract, cspec), _resolve(app, aspec)
    problems = []
    if "items" in contract and "items" in app:
        problems += _missing(
            contract["items"], cspec, app["items"], aspec, f"{where}[]"
        )
    app_props = app.get("properties", {})
    for field, sub in contract.get("properties", {}).items():
        if field not in app_props:
            problems.append(f"{where}.{field} is missing")
        else:
            problems += _missing(
                sub, cspec, app_props[field], aspec, f"{where}.{field}"
            )
    return problems


def contract_problems(service: str, app_spec: dict) -> list[str]:
    contract = yaml.safe_load((CONTRACTS / f"{service}.yaml").read_text())
    problems = []
    for path, methods in contract["paths"].items():
        for method, operation in methods.items():
            app_operation = app_spec["paths"].get(path, {}).get(method)
            if app_operation is None:
                problems.append(f"{method.upper()} {path} is missing")
                continue
            try:
                promised = operation["responses"]["200"]["content"]["application/json"][
                    "schema"
                ]
                actual = app_operation["responses"]["200"]["content"][
                    "application/json"
                ]["schema"]
            except KeyError:
                continue  # no JSON body promised (for example /health)
            problems += _missing(
                promised, contract, actual, app_spec, f"{method.upper()} {path}"
            )
    return problems
