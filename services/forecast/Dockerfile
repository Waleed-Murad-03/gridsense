# Build from the REPO ROOT:  docker build -f services/forecast/Dockerfile -t gridsense-forecast .
# (ignore list: services/forecast/Dockerfile.dockerignore)
FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/gridsense/services/forecast
COPY services/forecast/requirements-api.txt services/forecast/requirements-registry.txt ./
# Set to true to add MLflow, for FORECAST_MODEL_SOURCE=registry (a bigger image).
ARG WITH_REGISTRY=false
# torch first, from the PyTorch CPU index: same pinned version, no GPU libraries (a much smaller image).
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-api.txt \
    && if [ "$WITH_REGISTRY" = "true" ]; then pip install --no-cache-dir -r requirements-registry.txt; fi \
    && groupadd --system forecast \
    && useradd --system --gid forecast forecast
COPY services/forecast/app ./app
COPY services/forecast/src ./src
COPY services/forecast/gate.toml ./
# The champion model and the processed data the API serves (from git, about 8 MB), so the image
# works with no mounts. A mount on either path replaces them (e.g. a newer model). See README.md.
COPY services/forecast/models ./models
COPY data/processed/forecast /opt/gridsense/data/processed/forecast
ENV FORECAST_ENV=production \
    FORECAST_MODEL_DIR=/opt/gridsense/services/forecast/models \
    FORECAST_DATA_DIR=/opt/gridsense/data/processed/forecast
USER forecast
EXPOSE 8001
# /ready needs a token: the check makes a 1-minute one from JWT_SECRET inside the container (never printed).
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import os; from urllib.request import Request, urlopen; from app.core.auth import create_token; t = create_token('healthcheck', 'engineer', os.environ['JWT_SECRET'], 1); urlopen(Request('http://localhost:8001/ready', headers={'Authorization': 'Bearer ' + t}), timeout=2).close()"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001", "--no-access-log"]
