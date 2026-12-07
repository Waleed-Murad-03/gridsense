import threading
import uuid
from datetime import datetime, timezone

from app.schemas.runs import Decision, RunDetail


class RunNotFound(Exception):
    pass


class RunNotPending(Exception):
    pass


class RunStore:
    """Keeps every run and every dispatch. In memory for now; PostgreSQL later."""

    def __init__(self):
        self._runs: dict[str, RunDetail] = {}
        self.dispatches: list[dict] = []
        self._lock = threading.Lock()

    @staticmethod
    def new_run_id() -> str:
        return f"R-{uuid.uuid4().hex[:12]}"

    def save(self, run: RunDetail) -> RunDetail:
        with self._lock:
            self._runs[run.run_id] = run
        return run

    def get(self, run_id: str) -> RunDetail:
        run = self._runs.get(run_id)
        if run is None:
            raise RunNotFound(run_id)
        return run

    def list(self, limit: int = 50) -> list[RunDetail]:
        # Newest first, by the order runs were saved (clock ticks can tie on Windows).
        return list(reversed(self._runs.values()))[:limit]

    def decide(self, run_id: str, decision: Decision) -> RunDetail:
        """A named human approves or rejects. Dispatch happens at most once per run."""
        with self._lock:
            run = self.get(run_id)

            # Idempotent: the same decision twice returns the same result, no second dispatch.
            already = {"approve": "approved", "reject": "rejected"}[decision.decision]
            if run.status == already:
                return run
            if run.status != "pending_approval":
                raise RunNotPending(f"run {run_id} is {run.status}")

            run.status = already
            run.decided_by = decision.approved_by.strip()
            run.decided_at = datetime.now(timezone.utc)
            run.decision_notes = decision.notes

            plan = run.plan
            if (
                decision.decision == "approve"
                and plan
                and plan.action == "dispatch_crew"
                and plan.crew_id
            ):
                # The idempotency key is the run id: one run can never dispatch twice.
                dispatch_id = f"D-{run_id}"
                if not any(d["dispatch_id"] == dispatch_id for d in self.dispatches):
                    self.dispatches.append(
                        {
                            "dispatch_id": dispatch_id,
                            "run_id": run_id,
                            "crew_id": plan.crew_id,
                            "feeder_id": plan.feeder_id,
                            "approved_by": run.decided_by,
                            "at": run.decided_at,
                        }
                    )
                run.dispatch_id = dispatch_id
            return run
