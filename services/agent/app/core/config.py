import os
from pathlib import Path

from dotenv import load_dotenv

# Read services/agent/.env if it exists. Real environment variables win.
load_dotenv()

SERVICE_NAME = "agent"
SERVICE_VERSION = "0.1.0"

DATA_DIR = Path(
    os.getenv("AGENT_DATA_DIR", Path(__file__).resolve().parents[4] / "data" / "raw")
)

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
