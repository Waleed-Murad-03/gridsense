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
