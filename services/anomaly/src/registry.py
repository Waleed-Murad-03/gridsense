"""Register frozen ranking bundles, compare evidence, and manage MLflow aliases."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from app.core.config import REGISTERED_MODEL_NAME

from .gate import passes_gate
from .config import DEFAULT_TRACKING_URI

MODEL = REGISTERED_MODEL_NAME
CHALLENGER = "challenger"
CHAMPION = "champion"


def connect(uri=None):
    uri = uri or os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)


def alias(client, name):
    try:
        registered = client.get_registered_model(MODEL)
    except MlflowException as error:
        if error.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    version = registered.aliases.get(name)
    return client.get_model_version(MODEL, version) if version else None


def training_report(client, version):
    model = client.get_model_version(MODEL, str(version))
    run_id = model.tags["training_run_id"]
    return json.loads(Path(client.download_artifacts(run_id, "report.json")).read_text(encoding="utf-8"))


def register_challenger(client, run_id, *, activate=True):
    run = client.get_run(run_id)
    if run.info.status != "FINISHED":
        raise ValueError("register a finished candidate run")
    evidence = json.loads(Path(client.download_artifacts(run_id, "report.json")).read_text(encoding="utf-8"))
    if evidence["run_id"] != run_id or "promotion_evidence" not in evidence:
        raise ValueError("run has no matching Anomaly promotion evidence")
    try:
        previous_versions = client.search_model_versions(f"name = '{MODEL}'")
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        previous_versions = []
    previous = next((item for item in previous_versions if item.tags.get("training_run_id") == run_id), None)
    if previous:
        if activate and CHAMPION not in (previous.aliases or []) and not previous.tags.get("rolled_back_at"):
            client.set_registered_model_alias(MODEL, CHALLENGER, previous.version)
        return previous.version

    class RankingSnapshot(mlflow.pyfunc.PythonModel):
        def load_context(self, context):
            self.ranking = pd.read_csv(context.artifacts["scores"])[["meter_id", "score", "rank"]]

        def predict(self, context, model_input):
            result = model_input[["meter_id"]].merge(self.ranking, how="left", on="meter_id")
            if result["score"].isna().any():
                raise ValueError("meter is outside the registered scoring snapshot")
            return result

    scores = client.download_artifacts(run_id, "candidate_scores.csv")
    fitted = client.download_artifacts(run_id, "candidate_models.joblib")
    example = pd.read_csv(scores, nrows=2)[["meter_id", "score", "rank"]]
    with mlflow.start_run(experiment_id=run.info.experiment_id, run_name="register-anomaly-ranking") as registration:
        mlflow.set_tag("training_run_id", run_id)
        logged = mlflow.pyfunc.log_model(
            name="ranking", python_model=RankingSnapshot(),
            artifacts={"scores": scores, "fitted_models": fitted},
            signature=infer_signature(example[["meter_id"]], example), input_example=example[["meter_id"]],
            pip_requirements=[f"mlflow=={mlflow.__version__}", f"pandas=={pd.__version__}"],
        )
        version = mlflow.register_model(logged.model_uri, MODEL, tags={
            "training_run_id": run_id, "registration_run_id": registration.info.run_id,
            "git_commit": evidence.get("provenance", {}).get("code_commit") or "",
            "data_version": evidence["promotion_evidence"]["candidate"]["data_version"],
        })
    if activate:
        client.set_registered_model_alias(MODEL, CHALLENGER, version.version)
    return version.version


def promote(client, version=None, *, shadow_db=None, shadow_start=None):
    challenger = alias(client, CHALLENGER)
    candidate = client.get_model_version(MODEL, str(version)) if version and shadow_db else challenger
    if candidate is None or (version is not None and str(version) != str(candidate.version)):
        raise ValueError("the requested version must be the current challenger")
    active = alias(client, CHAMPION)
    record = client.get_model_version(MODEL, candidate.version)
    if record.tags.get("rolled_back_at"):
        raise ValueError("register a fresh training run after rolling back this version")
    run_id = record.tags["training_run_id"]
    evidence = json.loads(Path(client.download_artifacts(run_id, "report.json")).read_text(encoding="utf-8"))
    evidence = evidence["promotion_evidence"]
    active_version = str(active.version) if active else None
    if active_version != evidence["compared_champion_version"]:
        raise ValueError("champion changed or was not evaluated on this cohort; repeat comparison")
    passed, reasons = passes_gate(evidence["candidate"], evidence["champion"], evidence["baseline"])
    policy = client.get_registered_model(MODEL).tags.get("shadow_policy")
    if (active and policy == "required") or record.tags.get("shadow_required") == "true" or shadow_db:
        if shadow_db is None:
            raise ValueError("this challenger requires its 90-day shadow evaluation")
        from app.core.settings import Settings
        from app.repositories.feedback_repository import SQLiteFeedbackRepository
        from .shadow import evaluate, period

        pinned = period(shadow_db, shadow_start)
        if (pinned["champion"], pinned["challenger"]) != (active_version, str(candidate.version)):
            raise ValueError("shadow evidence belongs to a different model pair")
        feedback = SQLiteFeedbackRepository(Settings.from_env().feedback_db_path).list_feedback()
        checked_at = datetime.now(timezone.utc)
        shadow = evaluate(shadow_db, pinned, feedback, checked_at)
        client.log_dict(run_id, shadow, f"shadow/promotion-{checked_at.strftime('%Y%m%dT%H%M%S%fZ')}.json")
        if shadow["status"] != "pass":
            reasons.extend(shadow["reasons"])
            passed = False
    client.set_model_version_tag(MODEL, candidate.version, "gate_result", "pass" if passed else "fail")
    if not passed:
        raise ValueError("; ".join(reasons))
    if active:
        client.set_model_version_tag(MODEL, candidate.version, "previous_champion", active.version)
    client.log_dict(run_id, {
        "action": "promote", "version": str(candidate.version), "previous": active_version,
    }, f"registry/{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json")
    client.set_registered_model_alias(MODEL, CHAMPION, candidate.version)
    if challenger and str(challenger.version) == str(candidate.version):
        client.delete_registered_model_alias(MODEL, CHALLENGER)
    return candidate.version


def rollback(client):
    active = alias(client, CHAMPION)
    previous = active.tags.get("previous_champion") if active else None
    if not previous:
        raise ValueError("there is no previous champion to restore")
    client.get_model_version(MODEL, previous)
    now = datetime.now(timezone.utc)
    run_id = active.tags.get("training_run_id")
    if run_id:
        client.log_dict(run_id, {
            "action": "rollback", "version": str(active.version), "restored": previous,
        }, f"registry/{now.strftime('%Y%m%dT%H%M%S%fZ')}.json")
    client.set_registered_model_alias(MODEL, CHAMPION, previous)
    client.set_model_version_tag(MODEL, active.version, "rolled_back_at", now.isoformat())
    return previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("register").add_argument("run_id")
    promotion = commands.add_parser("promote")
    promotion.add_argument("--version")
    promotion.add_argument("--shadow-db", type=Path)
    promotion.add_argument("--shadow-start")
    commands.add_parser("rollback")
    args = parser.parse_args()
    client = connect(args.tracking_uri)
    try:
        if args.command == "register":
            print("challenger", register_challenger(client, args.run_id))
        elif args.command == "promote":
            print("champion", promote(client, args.version, shadow_db=args.shadow_db, shadow_start=args.shadow_start))
        elif args.command == "rollback":
            print("champion", rollback(client))
        else:
            for name in (CHAMPION, CHALLENGER):
                version = alias(client, name)
                print(name, version.version if version else "unset")
            for version in client.search_model_versions(f"name = '{MODEL}'"):
                print("version", version.version, "gate", version.tags.get("gate_result", "pending"),
                      "previous", version.tags.get("previous_champion", "unset"))
    except ValueError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
