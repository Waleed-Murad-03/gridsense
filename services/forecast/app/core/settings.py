"""Service settings, read from environment variables (never hard-coded).

| Variable                       | Default (local use only)                     |
|--------------------------------|----------------------------------------------|
| FORECAST_MODEL_DIR             | services/forecast/models                     |
| FORECAST_MODEL_VERSION         | lstm-v1-full  (the production model)         |
| FORECAST_SCORED_MODEL_VERSION  | lstm-v1       (the model behind all reported accuracy) |
| FORECAST_DATA_DIR              | data/processed/forecast                      |
| FORECAST_AS_OF                 | empty = the last midnight (India time) that has 24 h of weather |
| JWT_SECRET  (shared team name) | a development-only secret (refused unless FORECAST_ENV=local) |
| FORECAST_ENV                   | local                                        |
| FORECAST_MODEL_SOURCE          | folder (registry = load the "champion" alias from MLflow) |
| MLFLOW_TRACKING_URI            | sqlite:///services/forecast/mlflow.db (the local MLflow store) |
| DATABASE_URL  (shared team name) | empty (needed only for FORECAST_STORE=postgres) |
| FORECAST_STORE                 | file (postgres = the batch job writes the shared forecasts table) |
"""
import os
from dataclasses import dataclass
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[2]          # services/forecast
REPO_DIR = SERVICE_DIR.parents[1]
DEV_JWT_SECRET = "local-development-only-not-a-real-secret"
MODEL_SOURCES = ("folder", "registry")
STORES = ("file", "postgres")
DEFAULT_TRACKING_URI = f"sqlite:///{(SERVICE_DIR / 'mlflow.db').as_posix()}"


class SettingsError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    model_version: str
    scored_model_version: str
    data_dir: Path
    as_of: str | None
    jwt_secret: str
    environment: str
    model_source: str = "folder"
    mlflow_tracking_uri: str = DEFAULT_TRACKING_URI
    database_url: str | None = None          # shared team name; used by FORECAST_STORE=postgres
    store: str = "file"                      # where the batch job writes forecasts

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        settings = cls(
            model_dir=Path(env.get("FORECAST_MODEL_DIR") or SERVICE_DIR / "models"),
            model_version=env.get("FORECAST_MODEL_VERSION") or "lstm-v1-full",
            scored_model_version=env.get("FORECAST_SCORED_MODEL_VERSION") or "lstm-v1",
            data_dir=Path(env.get("FORECAST_DATA_DIR") or REPO_DIR / "data" / "processed" / "forecast"),
            as_of=env.get("FORECAST_AS_OF") or None,
            jwt_secret=env.get("JWT_SECRET") or DEV_JWT_SECRET,
            environment=env.get("FORECAST_ENV") or "local",
            model_source=(env.get("FORECAST_MODEL_SOURCE") or "folder").strip().lower(),
            mlflow_tracking_uri=env.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI,
            database_url=env.get("DATABASE_URL") or None,
            store=(env.get("FORECAST_STORE") or "file").strip().lower(),
        )
        if settings.environment != "local" and settings.jwt_secret == DEV_JWT_SECRET:
            raise SettingsError("JWT_SECRET must be set when FORECAST_ENV is not 'local'")
        if len(settings.jwt_secret) < 16:
            raise SettingsError("JWT_SECRET must be at least 16 characters")
        if settings.model_source not in MODEL_SOURCES:
            raise SettingsError(f"FORECAST_MODEL_SOURCE must be one of {', '.join(MODEL_SOURCES)}, "
                                f"not {settings.model_source!r}")
        if settings.store not in STORES:
            raise SettingsError(f"FORECAST_STORE must be one of {', '.join(STORES)}, not {settings.store!r}")
        return settings

    @property
    def uses_dev_secret(self):
        return self.jwt_secret == DEV_JWT_SECRET
