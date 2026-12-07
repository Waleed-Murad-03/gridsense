"""Measure warm Anomaly request latency against the supplied serving snapshot."""

import argparse
import json
import platform
from pathlib import Path
from secrets import token_hex
from statistics import quantiles
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi.testclient import TestClient

from app.core.auth import create_token
from app.core.settings import Settings
from app.main import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")

    base = "/api/v1/anomalies"
    with TemporaryDirectory(prefix="anomaly-benchmark-") as directory:
        settings = Settings.from_env({
            "ANOMALY_JWT_SECRET": token_hex(24),
            "ANOMALY_FEEDBACK_DB": str(Path(directory) / "feedback.sqlite3"),
        })
        token = create_token("latency-benchmark", "operator", settings.jwt_secret)
        with TestClient(create_app(settings=settings), headers={"Authorization": f"Bearer {token}"}) as client:
            ready = client.get("/ready")
            ready.raise_for_status()
            model = client.get("/model-info").raise_for_status().json()
            ranked = client.get(base).raise_for_status().json()
            meter = ranked["items"][0]["meter_id"]
            paths = {
                "top_20": f"{base}?top_k=20&selection=inspection_queue",
                "detail": f"{base}/{meter}",
                "history": f"{base}/{meter}/history",
            }
            latencies = {}
            for name, path in paths.items():
                for _ in range(10):
                    client.get(path).raise_for_status()
                samples = []
                for _ in range(args.samples):
                    start = perf_counter()
                    client.get(path).raise_for_status()
                    samples.append((perf_counter() - start) * 1000)
                latencies[name] = round(quantiles(samples, n=100, method="inclusive")[94], 3)
    with settings.score_csv_path.open(encoding="utf-8") as scores:
        score_rows = sum(1 for _ in scores) - 1
    print(json.dumps({
        "model_version": model["model_version"],
        "score_rows": score_rows,
        "environment": platform.platform(),
        "samples_per_route": args.samples,
        "transport": "in-process ASGI; sequential warm requests",
        "p95_ms": latencies,
    }, indent=2))


if __name__ == "__main__":
    main()
