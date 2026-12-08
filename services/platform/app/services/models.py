"""Which model version each service is serving right now.

Each service reports its champion on /model-info. The platform asks every
service and lists the answers. A service that does not answer is shown as
"unreachable" instead of failing the whole page (degraded mode).
"""

from typing import Callable

import httpx

from app.core.config import SERVICE_URLS
from app.schemas.platform import ModelEntry

Fetch = Callable[[str, dict], dict]


def http_get(url: str, headers: dict) -> dict:
    response = httpx.get(url, headers=headers, timeout=2.0)
    response.raise_for_status()
    return response.json()


def list_models(token: str, fetch: Fetch = http_get) -> list[ModelEntry]:
    headers = {"Authorization": f"Bearer {token}"}
    entries = []
    for name, base_url in SERVICE_URLS.items():
        try:
            info = fetch(f"{base_url}/model-info", headers)
            entries.append(
                ModelEntry(name=name, champion=info.get("model_version"), status="ok")
            )
        except Exception:
            entries.append(ModelEntry(name=name, status="unreachable"))
    return entries
