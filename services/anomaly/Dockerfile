FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/gridsense/services/anomaly

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt \
    && groupadd --system anomaly \
    && useradd --system --gid anomaly anomaly \
    && install -d -o anomaly -g anomaly .local

COPY app ./app

ENV ANOMALY_ENV=production ANOMALY_MODEL_SOURCE=registry
USER anomaly
EXPOSE 8002
HEALTHCHECK --interval=15s --timeout=3s --start-period=15s --retries=5 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://localhost:8002/ready', timeout=2).close()"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002", "--no-access-log"]
