import os
from pathlib import Path

from dotenv import load_dotenv

# Read services/agent/.env if it exists. Real environment variables win.
load_dotenv()

SERVICE_NAME = "agent"
SERVICE_VERSION = "0.1.0"

# Use AGENT_DATA_DIR if it is set (Docker sets it). Otherwise use the repo's data/raw.
_data_dir = os.getenv("AGENT_DATA_DIR")
if _data_dir:
    DATA_DIR = Path(_data_dir)
else:
    DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "raw"

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

# Where the other services live. Default: the stubs on port 8090.
FORECAST_URL = os.getenv("FORECAST_URL", "http://127.0.0.1:8090")
ANOMALY_URL = os.getenv("ANOMALY_URL", "http://127.0.0.1:8090")
KNOWLEDGE_URL = os.getenv("KNOWLEDGE_URL", "http://127.0.0.1:8090")
