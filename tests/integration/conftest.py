"""Shared helpers for the end-to-end scenarios (brief section 9.1, point 4).

These tests run against the REAL running system, not against fakes:
start it first with `docker compose up -d --build` in the repo root.

Run from the repo root:
    pip install -r tests/integration/requirements.txt
    pytest tests/integration -v

If the system is not running, every test is skipped (not failed).
"""

import os
import subprocess
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]

URLS = {
    "platform": "http://localhost:8000",
    "forecast": "http://localhost:8001",
    "anomaly": "http://localhost:8002",
    "knowledge": "http://localhost:8003",
    "agent": "http://localhost:8004",
}


def _demo_password() -> str:
    """Read DEMO_PASSWORD from the environment or from the root .env file."""
    if os.getenv("DEMO_PASSWORD"):
        return os.environ["DEMO_PASSWORD"]
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("DEMO_PASSWORD="):
                return line.split("=", 1)[1].strip()
    pytest.skip("DEMO_PASSWORD not set (root .env)")


@pytest.fixture(scope="session", autouse=True)
def system_is_running():
    try:
        httpx.get(f"{URLS['platform']}/health", timeout=2).raise_for_status()
    except httpx.HTTPError:
        pytest.skip("system not running: start it with docker compose up -d --build")


def login(username: str) -> httpx.Client:
    """Log in through the Platform and return a client that sends the token."""
    response = httpx.post(
        f"{URLS['platform']}/api/v1/auth/login",
        json={"username": username, "password": _demo_password()},
        timeout=10,
    )
    response.raise_for_status()
    token = response.json()["access_token"]
    return httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=120)


@pytest.fixture
def operator() -> httpx.Client:
    return login("operator1")


@pytest.fixture
def engineer() -> httpx.Client:
    return login("engineer1")


@pytest.fixture
def admin() -> httpx.Client:
    return login("admin1")


def compose(*args: str) -> None:
    """Run a docker compose command in the repo root (used to stop a service)."""
    subprocess.run(["docker", "compose", *args], cwd=ROOT, check=True)
