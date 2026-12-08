from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from app.core.security import require_role
from app.schemas.runs import ComplaintIn, Decision, Run, RunDetail, RunList
from app.services.run_store import RunNotFound, RunNotPending

# Every agent route needs a logged-in operator (token from the Platform service).
router = APIRouter(tags=["agent"], dependencies=[Depends(require_role("operator"))])


class Briefing(BaseModel):
    text: str
    sources: list[str]


def _triage_service(request: Request):
    return request.app.state.triage


@router.post("/triage", response_model=RunDetail, status_code=201)
def triage(complaint: ComplaintIn, request: Request) -> RunDetail:
    return _triage_service(request).triage(complaint)


@router.get("/runs", response_model=RunList)
def list_runs(
    request: Request, limit: int = Query(default=50, ge=1, le=200)
) -> RunList:
    runs = _triage_service(request).store.list(limit)
    return RunList(items=[Run(**run.model_dump()) for run in runs])


@router.get("/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: str, request: Request) -> RunDetail:
    try:
        return _triage_service(request).store.get(run_id)
    except RunNotFound:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")


@router.post("/runs/{run_id}/approve", response_model=RunDetail)
def approve_run(run_id: str, decision: Decision, request: Request) -> RunDetail:
    try:
        return _triage_service(request).store.decide(run_id, decision)
    except RunNotFound:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    except RunNotPending as error:
        raise HTTPException(status_code=409, detail=str(error))


@router.post("/briefing", response_model=Briefing)
def briefing(request: Request) -> Briefing:
    return Briefing(**_triage_service(request).briefing())
