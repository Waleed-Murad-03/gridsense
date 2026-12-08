import os

SERVICE_NAME = "platform"
SERVICE_VERSION = "0.1.0"

# How long a login token stays valid.
TOKEN_MINUTES = 60


def jwt_secret() -> str:
    # The secret that signs tokens. Same JWT_SECRET as every other service.
    return os.getenv("JWT_SECRET", "")


def demo_password() -> str:
    # One shared password for the four demo users. Lives only in .env.
    return os.getenv("DEMO_PASSWORD", "")


# Where each service lives (Docker service names). Used by /platform/models.
SERVICE_URLS = {
    "forecast": os.getenv("FORECAST_URL", "http://forecast:8001"),
    "anomaly": os.getenv("ANOMALY_URL", "http://anomaly:8002"),
    "knowledge": os.getenv("KNOWLEDGE_URL", "http://knowledge:8003"),
    "agent": os.getenv("AGENT_URL", "http://agent:8004"),
}


def processed_dir() -> str:
    # Cleaned data from each module. Docker mounts it at /data/processed.
    return os.getenv("PROCESSED_DIR", "/data/processed")
