import os
from dataclasses import dataclass

DEV_JWT_SECRET = "local-development-only-not-a-real-secret"


@dataclass(frozen=True)
class Settings:
    jwt_secret: str
    environment: str

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        env = os.environ if env is None else env
        settings = cls(
            jwt_secret=env.get("ANOMALY_JWT_SECRET") or DEV_JWT_SECRET,
            environment=env.get("ANOMALY_ENV") or "local",
        )
        if settings.environment != "local" and settings.jwt_secret == DEV_JWT_SECRET:
            raise ValueError("ANOMALY_JWT_SECRET must be set outside local development")
        if len(settings.jwt_secret) < 16:
            raise ValueError("ANOMALY_JWT_SECRET must be at least 16 characters")
        return settings
