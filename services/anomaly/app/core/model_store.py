"""Resolve and load an immutable MLflow champion once at API startup."""

from pathlib import Path

from app.core.config import REGISTERED_MODEL_NAME
from app.core.settings import SERVICE_ROOT
from app.repositories.score_repository import CsvScoreRepository, ScoreRepositoryLoadError


def load_champion(settings):
    try:
        import mlflow
        from mlflow.exceptions import MlflowException
    except ImportError as error:
        raise ScoreRepositoryLoadError("MLflow is required in registry mode") from error

    uri = settings.mlflow_tracking_uri or f"sqlite:///{(SERVICE_ROOT / 'mlflow.db').as_posix()}"
    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(uri)
        client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
        version = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
        run_id = version.tags["training_run_id"]
        model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}/{version.version}")
        paths = {item.path for item in client.list_artifacts(run_id)}
        scores = client.download_artifacts(run_id, "candidate_scores.csv")
        flags = client.download_artifacts(run_id, "no_consumption_flags.csv") if "no_consumption_flags.csv" in paths else None
        report = client.download_artifacts(run_id, "report.json") if "report.json" in paths else None
        history = (
            Path(client.download_artifacts(run_id, "daily_meter_history.csv.gz"))
            if "daily_meter_history.csv.gz" in paths else settings.history_csv_path
        )
        repository = CsvScoreRepository(
            scores, settings.meter_csv_path, flags,
            registry_version=f"{REGISTERED_MODEL_NAME}/{version.version}",
            report_path=report,
        )
    except (MlflowException, KeyError, OSError) as error:
        raise ScoreRepositoryLoadError("the registered Anomaly champion could not be loaded") from error
    return model, repository, run_id, history
