import uuid

from .config import Settings
from .providers import Google
from .store import ingest

if __name__ == "__main__":
    settings = Settings()
    _, version, changed = ingest(settings, Google(settings), "repository-job", "JOB-"+uuid.uuid4().hex)
    print(f"{version} {'published' if changed else 'already current'}")
