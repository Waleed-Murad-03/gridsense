import os
from pathlib import Path

SERVICE_NAME = "agent"
SERVICE_VERSION = "0.1.0"

DATA_DIR = Path(
    os.getenv("AGENT_DATA_DIR", Path(__file__).resolve().parents[4] / "data" / "raw")
)
