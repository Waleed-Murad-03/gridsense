import hashlib
import json
import logging
import re
import time
import uuid
from datetime import date, datetime, timezone
from typing import Annotated

import jwt
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import store
from .answers import Answer, Question, QuestionText, ask, compose
from .config import PIPELINE, PROMPT, Settings
from .corpus import Doc
from .providers import Google, Unavailable

log = logging.getLogger("uvicorn.error")
requests = Counter("knowledge_http_requests", "HTTP requests", ["route", "status"])
duration = Histogram("knowledge_http_seconds", "HTTP handler duration", ["route"])
outcomes = Counter("knowledge_answer_outcomes", "Knowledge answer decisions", ["reason"])
bearer = HTTPBearer(auto_error=False, scheme_name="bearer", bearerFormat="JWT")
# Roles the Platform login issues (contracts/api/platform.yaml, User.role). The agent calls with its user's token.
ROLES = ("operator", "engineer", "planner", "admin")
# The forecast service's error codes, so the console and the agent handle one vocabulary.
HTTP_CODES = {400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed",
              409: "conflict", 413: "payload_too_large", 422: "validation_error", 503: "not_ready"}


class ApiError(HTTPException):
    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        super().__init__(status, message, headers)
        self.code = code


class Error(BaseModel):
    code: str
    message: str
    request_id: str


class DocList(BaseModel):
    items: list[Doc]


class DocIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str | None = Field(None, description="Exact repository basename. No uploads or paths.")
    title: str | None = None
    version: str | None = None
    effective: date | None = None


def unauthorized(code, message):
    return ApiError(401, code, message, {"WWW-Authenticate": "Bearer"})


def roles(*allowed):
    assert set(allowed) <= set(ROLES), allowed

    def check(request: Request, token: HTTPAuthorizationCredentials | None = Depends(bearer)):
        secret = request.app.state.settings.jwt_secret
        if not token:
            raise unauthorized("missing_token", "Send a token: Authorization: Bearer <token>.")
        if not secret or len(secret.get_secret_value().encode()) < 32:
            raise Unavailable("Configure JWT_SECRET with at least 32 bytes.")
        try:
            claims = jwt.decode(token.credentials, secret.get_secret_value(), algorithms=["HS256"],
                                options={"require": ["exp", "sub", "role"]})
            if not isinstance(claims["sub"], str) or not claims["sub"].strip():
                raise jwt.InvalidTokenError()
        except jwt.ExpiredSignatureError:
            raise unauthorized("token_expired", "The bearer token has expired.") from None
        except (jwt.InvalidTokenError, TypeError, ValueError, OverflowError):
            raise unauthorized("invalid_token", "The bearer token is not valid.") from None
        if claims["role"] not in ROLES:
            raise unauthorized("invalid_token", f"Token role must be one of {', '.join(ROLES)}.")
        if claims["role"] not in allowed:
            raise ApiError(403, "forbidden", f"Role '{claims['role']}' may not use this route; allowed: {', '.join(allowed)}.")
        return claims["sub"]
    return check


def failure(request, status, code, message, headers=None):
    rid = request.state.request_id
    return JSONResponse(Error(code=code, message=message, request_id=rid).model_dump(), status,
                        headers={**(headers or {}), "X-Request-ID": rid})


errors = {s: {"model": Error} for s in (401, 403, 422, 500, 503)}
app = FastAPI(title="GridSense Knowledge API", version="1.0.0", responses=errors)
app.state.settings = Settings()
app.state.provider = Google(app.state.settings)


@app.middleware("http")
async def observe(request, call_next):
    supplied = request.headers.get("X-Request-ID", "")
    rid = supplied if re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", supplied) else "REQ-"+uuid.uuid4().hex
    request.state.request_id = rid
    start = time.monotonic()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("knowledge unhandled request_id=%s", rid)
        response = failure(request, 500, "internal_error", "Unexpected knowledge service error.")
    route = getattr(request.scope.get("route"), "path", "unmatched")
    requests.labels(route, response.status_code).inc()
    duration.labels(route).observe(time.monotonic() - start)
    log.info("knowledge request_id=%s route=%s status=%d", rid, route, response.status_code)
    response.headers["X-Request-ID"] = rid
    return response


@app.exception_handler(StarletteHTTPException)
async def http_error(request, exc):
    code = getattr(exc, "code", None) or HTTP_CODES.get(exc.status_code, "http_error")
    return failure(request, exc.status_code, code, str(exc.detail), exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return failure(request, 422, "validation_error", exc.errors()[0]["msg"])


@app.exception_handler(Unavailable)
async def outage(request, exc):
    return failure(request, 503, "not_ready", str(exc))


@app.get("/health")
def health():
    return {"status": "alive"}


@app.get("/model-info")
def model_info(request: Request):
    s = request.app.state.settings
    with store.database(s) as conn:
        index = store.catalog(conn)
    return {"pipeline": PIPELINE, "prompt": PROMPT, "answer_model": s.knowledge_answer_model,
            "ranking_model": s.knowledge_rank_model, "embedding_model": s.knowledge_embedding_model,
            "index_version": index["index_version"] if index else None,
            "indexed_at": index["indexed_at"].astimezone(timezone.utc) if index else None}


@app.get("/ready")
def ready(request: Request):
    s = request.app.state.settings
    if not s.gemini_api_key or not s.jwt_secret or len(s.jwt_secret.get_secret_value().encode()) < 32:
        raise Unavailable("Configure the Gemini API key and JWT signing secret.")
    with store.database(s) as conn:
        store.ready_index(conn, s)
        conn.execute("SELECT chunk_id FROM knowledge_chunks LIMIT 1")
        conn.execute("SELECT id FROM audit_log LIMIT 0")
    request.app.state.provider.ready()
    return {"status": "ready"}


@app.get("/metrics", response_class=Response)
def metrics():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


AskActor = Annotated[str, Depends(roles("operator", "engineer"))]
SourceActor = Annotated[str, Depends(roles("operator", "engineer", "admin"))]
DocumentActor = Annotated[str, Depends(roles("engineer", "admin"))]


@app.post("/api/v1/ask", response_model=Answer, description="Cited answer or refusal. Roles: operator, engineer.")
def post_ask(body: Question, request: Request, actor: AskActor):
    result = ask(request.app.state.settings, request.app.state.provider, body, actor, request.state.request_id)
    outcomes.labels(result.reason).inc()
    return result


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/api/v1/ask/stream", response_class=StreamingResponse,
         responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
         description="Roles: operator, engineer. Retrieval failures are HTTP JSON errors. Then: one `delta` event per "
                     "verified sentence ({text, citations so far}); a final `answer` event with the complete Answer, "
                     "which replaces the deltas (a refusal withdraws them); or an `error` event with the error "
                     "envelope if generation fails mid-stream.")
def stream(question: Annotated[QuestionText, Query()], request: Request, actor: AskActor):
    rid = request.state.request_id
    events = compose(request.app.state.settings, request.app.state.provider, Question(question=question), actor, rid)

    def body():
        try:
            for i, (kind, value, citations) in enumerate(events):
                cited = [c.model_dump(mode="json") for c in citations]
                if kind == "sentence":
                    yield sse("delta", {"text": (" " if i else "") + value, "citations": cited})
                else:
                    outcomes.labels(value.reason).inc()
                    yield sse("answer", value.model_dump(mode="json"))
        except Unavailable as exc:
            yield sse("error", Error(code="not_ready", message=str(exc), request_id=rid).model_dump())
        except Exception:
            log.exception("knowledge stream failed request_id=%s", rid)
            yield sse("error", Error(code="internal_error", message="Unexpected knowledge service error.",
                                     request_id=rid).model_dump())

    return StreamingResponse(body(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


class FeedbackIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    helpful: bool
    comment: Annotated[str, StringConstraints(strip_whitespace=True, max_length=1000)] | None = None


class Feedback(BaseModel):
    request_id: str
    helpful: bool
    comment: str | None
    updated_at: datetime


@app.put("/api/v1/ask/{request_id}/feedback", response_model=Feedback, responses={404: {"model": Error}},
         description="Rate your own answer, identified by the Answer's request_id. One rating per person per answer: "
                     "sending again replaces it, so retries are safe. Roles: operator, engineer.")
def feedback(request_id: Annotated[str, Path(pattern=r"^[A-Za-z0-9._:-]{1,64}$")], body: FeedbackIn,
             request: Request, actor: AskActor):
    saved = store.save_feedback(request.app.state.settings, actor, request_id, body.helpful, body.comment or None)
    if not saved:
        raise ApiError(404, "not_found", "No answer with this request ID was given to you.")
    return Feedback(**{**saved, "updated_at": saved["updated_at"].astimezone(timezone.utc)})


@app.get("/api/v1/documents/{doc_id}/{version}/file", response_class=Response,
         responses={200: {"content": {"application/pdf": {}}}, 404: {"model": Error}},
         description="The indexed PDF of one edition, to open a citation at its page. Roles: operator, engineer, admin.")
def document_file(doc_id: str, version: str, request: Request, actor: SourceActor):
    with store.database(request.app.state.settings) as conn:
        index = store.catalog(conn)
    doc = next((d for d in store.editions(index) if (d.doc_id, d.version) == (doc_id, version)), None)
    if not doc:
        raise ApiError(404, "not_found", f"No indexed edition {doc_id} v{version}.")
    try:
        raw = (store.RAW / doc.filename).read_bytes()
    except OSError:
        raise ApiError(404, "not_found", f"The PDF of {doc_id} v{version} is missing from the repository.") from None
    if hashlib.sha256(raw).hexdigest() != doc.sha256:
        raise Unavailable(f"The PDF of {doc_id} v{version} changed after indexing. Re-run ingestion.")
    return Response(raw, media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="{doc.filename}"', "Cache-Control": "no-store"})


@app.get("/api/v1/documents", response_model=DocList, description="Indexed repository editions. Roles: engineer, admin.")
def documents(request: Request, actor: DocumentActor):
    with store.database(request.app.state.settings) as conn:
        index = store.catalog(conn)
    return DocList(items=store.editions(index))


@app.post("/api/v1/documents", response_model=Doc, status_code=201, responses={200: {"model": Doc}},
          description="Reconcile repository editions atomically. Identify the PDF by basename or its metadata. A replay returns 200. Roles: engineer, admin.")
def post_document(body: DocIn, request: Request, response: Response, actor: DocumentActor):
    selector = body.model_dump(exclude_none=True)
    if not selector:
        raise HTTPException(422, "Supply the repository filename or edition metadata.")
    try:
        document, _, changed = store.ingest(request.app.state.settings, request.app.state.provider,
                                           actor, request.state.request_id, selector)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not changed:
        response.status_code = 200
    return document


@app.post("/api/v1/documents/upload", response_model=Doc, status_code=201,
          responses={200: {"model": Doc}, 409: {"model": Error}, 413: {"model": Error}},
          description="Upload a controlled PDF (up to 16 MiB) to the local repository and publish the index. "
                      "Roles: engineer, admin. Identical retries return 200. Existing filenames are immutable.")
def upload_document(file: UploadFile, request: Request, response: Response, actor: DocumentActor):
    limit = 16 * 1024 * 1024
    if file.size is not None and file.size > limit:
        raise HTTPException(413, "Maximum PDF size is 16 MiB.")
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, "Maximum PDF size is 16 MiB.")
    if not raw:
        raise HTTPException(422, "The uploaded PDF is empty.")
    try:
        name = store.upload_target(file.filename).name
        doc, _, changed = store.ingest(request.app.state.settings, request.app.state.provider, actor,
                                       request.state.request_id, {"filename": name}, upload=raw)
    except store.FileConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise Unavailable("The local PDF directory could not be read or written.") from exc
    if not changed:
        response.status_code = 200
    return doc
