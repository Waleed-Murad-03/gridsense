import os
from dataclasses import dataclass
from pathlib import Path

DEV_JWT_SECRET = "local-development-only-not-a-real-secret"
SERVICE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = SERVICE_ROOT.parents[1]
DEFAULT_SCORE_CSV = (
    REPO_ROOT
    / "data"
    / "processed"
    / "anomaly"
    / "scores"
    / "final_scores.csv"
)
DEFAULT_METER_CSV = REPO_ROOT / "data" / "raw" / "meters.csv"
DEFAULT_HISTORY_CSV = (
    REPO_ROOT / "data" / "processed" / "anomaly" / "history" / "daily_meter_history.csv.gz"
)
DEFAULT_FEEDBACK_DB = SERVICE_ROOT / ".local" / "inspection_feedback.sqlite3"
DEFAULT_LEGACY_INSPECTIONS_CSV = (
    REPO_ROOT
    / "data"
    / "processed"
    / "anomaly"
    / "prep"
    / "inspection_labels.csv"
)


@dataclass(frozen=True)
class Settings:
    jwt_secret: str
    environment: str
    score_csv_path: Path
    meter_csv_path: Path
    flags_csv_path: Path
    feedback_db_path: Path
    legacy_inspections_csv_path: Path
    history_csv_path: Path = DEFAULT_HISTORY_CSV
    model_source: str = "csv"
    mlflow_tracking_uri: str | None = None
    database_url: str | None = None

    @property
    def uses_dev_secret(self) -> bool:
        return self.jwt_secret == DEV_JWT_SECRET

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        env = os.environ if env is None else env
        score_csv_path = cls._resolve_path(
            env.get("ANOMALY_SCORE_CSV") or DEFAULT_SCORE_CSV
        )
        meter_csv_path = cls._resolve_path(
            env.get("ANOMALY_METER_METADATA_CSV") or DEFAULT_METER_CSV
        )
        flags_csv_path = cls._resolve_path(
            env.get("ANOMALY_FLAGS_CSV")
            or score_csv_path.parent / "no_consumption_flags.csv"
        )
        feedback_db_path = cls._resolve_path(
            env.get("ANOMALY_FEEDBACK_DB") or DEFAULT_FEEDBACK_DB
        )
        legacy_inspections_csv_path = cls._resolve_path(
            env.get("ANOMALY_LEGACY_INSPECTIONS_CSV")
            or DEFAULT_LEGACY_INSPECTIONS_CSV
        )
        settings = cls(
            jwt_secret=env.get("JWT_SECRET") or env.get("ANOMALY_JWT_SECRET") or DEV_JWT_SECRET,
            environment=env.get("ANOMALY_ENV") or "local",
            score_csv_path=score_csv_path,
            meter_csv_path=meter_csv_path,
            flags_csv_path=flags_csv_path,
            feedback_db_path=feedback_db_path,
            legacy_inspections_csv_path=legacy_inspections_csv_path,
            history_csv_path=cls._resolve_path(
                env.get("ANOMALY_HISTORY_CSV") or DEFAULT_HISTORY_CSV
            ),
            model_source=env.get("ANOMALY_MODEL_SOURCE") or "csv",
            mlflow_tracking_uri=env.get("MLFLOW_TRACKING_URI") or None,
            database_url=env.get("DATABASE_URL") or None,
        )
        if settings.model_source not in {"csv", "registry"}:
            raise ValueError("ANOMALY_MODEL_SOURCE must be csv or registry")
        if settings.environment != "local" and settings.jwt_secret == DEV_JWT_SECRET:
            raise ValueError("JWT_SECRET must be set outside local development")
        if len(settings.jwt_secret) < 16:
            raise ValueError("JWT_SECRET must be at least 16 characters")
        return settings

    @staticmethod
    def _resolve_path(path: str | Path) -> Path:
        value = Path(path).expanduser()
        if not value.is_absolute():
            value = REPO_ROOT / value
        return value.resolve()
