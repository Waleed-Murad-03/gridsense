FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Mirrors the repository layout: the service finds its PDFs in /opt/gridsense/data/raw/documents.
WORKDIR /opt/gridsense/services/knowledge

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && groupadd --system knowledge \
    && useradd --system --gid knowledge knowledge \
    && install -d -o knowledge -g knowledge /opt/gridsense/data/raw/documents

COPY knowledge ./knowledge

USER knowledge
EXPOSE 8003
# Liveness only: /ready calls Google on every check.
HEALTHCHECK --interval=15s --timeout=3s --start-period=15s --retries=5 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://localhost:8003/health', timeout=2).close()"]
# Publish the index before serving. Ingestion is a no-op when the PDFs and settings are unchanged, and a
# failure (e.g. no Google credentials) is logged without stopping the API, which then answers 503.
CMD ["sh", "-c", "python -m knowledge.ingest || echo 'knowledge ingestion failed; serving the existing index' >&2; exec uvicorn knowledge.api:app --host 0.0.0.0 --port 8003 --no-access-log"]
