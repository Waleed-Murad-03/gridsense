FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Install libraries first, so Docker can reuse this layer when only code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --system --no-create-home agent

# Copy only what the service needs to run.
COPY app ./app
COPY stubs ./stubs

# Data is mounted by docker-compose at /data/raw (read only).
ENV AGENT_DATA_DIR=/data/raw

USER agent
EXPOSE 8004
HEALTHCHECK --interval=15s --timeout=3s --start-period=15s --retries=5 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://localhost:8004/ready', timeout=2).close()"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8004"]