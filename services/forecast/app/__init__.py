"""GridSense forecast service (FastAPI). Start it with: uvicorn app.main:app (see README.md)."""
import sys
from pathlib import Path

# The model and its window builder live in services/forecast/src (flat modules: model.py,
# predict.py, ...). Make them importable for the service, exactly as the scripts use them.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
