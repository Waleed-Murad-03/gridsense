"""Stub of the Knowledge API for consumers such as the agent (brief section 9.1): the real request and response models,
token checks and error envelope, with fixed answers and no database or Google calls.

    python -m uvicorn knowledge.stub:app --port 8003

POST /api/v1/ask answers every question with SOP-01 clause 4.1, the clustering rule, cited from the parsed corpus.
It refuses, exactly as the real service does, when the question contains "unanswerable" (reason
below_relevance_threshold) or `filters.document` names another document (reason no_matching_passages). Tokens are
checked like the real service's, so JWT_SECRET must be set; the real answers and errors then need no consumer change.
"""
import json
from datetime import date

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import api
from .answers import Answer, Citation, Question, refusal
from .config import ROOT
from .providers import Unavailable

VERSION = "KI-stub"
CLAUSE = "4.1 If five or more complaints"


def passage():
    with (ROOT / "data/processed/knowledge/chunks.jsonl").open(encoding="utf-8") as lines:
        return next(c for c in map(json.loads, lines) if c["doc_id"] == "SOP-01" and CLAUSE in c["text"])


CHUNK = passage()
SNIPPET = CHUNK["text"].splitlines()[0].removeprefix("4.1 ")

app = FastAPI(title="GridSense Knowledge API (stub)", version="1.0.0", responses=api.errors)
app.state.settings = api.app.state.settings
app.middleware("http")(api.observe)
app.add_exception_handler(StarletteHTTPException, api.http_error)
app.add_exception_handler(RequestValidationError, api.validation_error)
app.add_exception_handler(Unavailable, api.outage)


@app.get("/health")
def health():
    return {"status": "alive"}


@app.get("/ready")
def ready():
    return {"status": "ready"}


@app.post("/api/v1/ask", response_model=Answer, description="Stub: fixed cited answer or refusal. Roles: operator, engineer.")
def post_ask(body: Question, request: Request, actor: api.AskActor):
    rid = request.state.request_id
    if "unanswerable" in body.question.casefold():
        return refusal(VERSION, "below_relevance_threshold", rid)
    if body.filters.document not in (None, CHUNK["doc_id"]):
        return refusal(VERSION, "no_matching_passages", rid)
    citation = Citation(document=CHUNK["doc_id"], title=CHUNK["document_title"], version=CHUNK["version"],
                        effective=date.fromisoformat(CHUNK["effective"]), section=CHUNK["section"], page=CHUNK["page"],
                        score=0.9, snippet=SNIPPET, text=CHUNK["text"], chunk_id=CHUNK["chunk_id"])
    return Answer(answer="Five or more complaints from the same feeder area within 20 minutes indicate a probable "
                         "feeder-level outage, and the shift engineer must be notified. [1]",
                  refused=False, reason="grounded", citations=[citation], index_version=VERSION, request_id=rid)
