from datetime import date
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from . import store
from .config import PROMPT
from .providers import Unavailable
from .retrieval import bm25, cosine, distinct, fuse

QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document: str | None = None
    section: str | None = None


class Question(BaseModel):
    question: QuestionText
    filters: Filters = Field(default_factory=Filters)


class Citation(BaseModel):
    document: str
    title: str
    version: str
    effective: date
    section: str
    page: int
    score: float
    snippet: str
    chunk_id: str


class Answer(BaseModel):
    answer: str
    refused: bool
    reason: str
    citations: list[Citation]
    index_version: str


def grounded(selection, allowed, scores, version):
    citations = []
    for item in selection.evidence:
        chunk = allowed.get(item.chunk_id)
        if (not chunk or item.quote not in chunk.text.splitlines()
                or item.quote.startswith("…") or item.quote.endswith("…")):
            return refusal(version, "invalid_evidence")
        citation = Citation(document=chunk.doc_id, title=chunk.document_title, version=chunk.version,
                            effective=chunk.effective, section=chunk.section, page=chunk.page,
                            score=scores[chunk.chunk_id], snippet=item.quote, chunk_id=chunk.chunk_id)
        if citation not in citations:
            citations.append(citation)
    if not citations:
        return refusal(version, "insufficient_evidence")
    answer = "\n\n".join(f"{c.snippet} [{i}]" for i, c in enumerate(citations, 1))
    return Answer(answer=answer, refused=False, reason="grounded", citations=citations, index_version=version)


def refusal(version, reason):
    return Answer(answer="I cannot find that", refused=True, reason=reason, citations=[], index_version=version)


def ask(settings, provider, query, actor, request_id):
    version, chunks, vectors = store.snapshot(settings, query.filters)
    trace = {"question": query.model_dump(mode="json"), "prompt": PROMPT,
             "embedding_model": settings.knowledge_embedding_model, "answer_model": settings.knowledge_answer_model,
             "rank_model": settings.knowledge_rank_model, "threshold": settings.knowledge_rank_threshold,
             "bm25_k1": settings.knowledge_bm25_k1, "bm25_b": settings.knowledge_bm25_b}
    answer = refusal(version, "no_matching_passages")
    try:
        if chunks:
            lexical = bm25(query.question, chunks.values(), settings.knowledge_bm25_k1, settings.knowledge_bm25_b)
            embedding, = provider.embed([f"task: question answering | query: {query.question}"])
            similarities = {cid: cosine(embedding, v) for cid, v in vectors.items()}
            semantic = sorted(similarities, key=lambda k: (-similarities[k], k))[:5]
            fused = fuse(lexical, semantic)
            candidates = [chunks[k] for k in fused]
            scores = provider.rank(query.question, candidates)
            ranked = distinct(sorted(candidates, key=lambda c: -scores[c.chunk_id]))
            allowed = {c.chunk_id: c for c in ranked if scores[c.chunk_id] >= settings.knowledge_rank_threshold}
            trace.update(bm25=lexical, cosine={k: similarities[k] for k in semantic},
                         rrf=fused, rerank=scores, context=list(allowed))
            if allowed:
                selected, trace["served_model"] = provider.select(query.question, allowed.values())
                answer = grounded(selected, allowed, scores, version)
            else:
                answer = refusal(version, "below_relevance_threshold")
    except Unavailable as exc:
        with store.database(settings) as conn:
            store.audit(conn, actor, "knowledge.ask.error", version, request_id, {**trace, "error": str(exc)})
        raise
    with store.database(settings) as conn:
        store.audit(conn, actor, "knowledge.ask", version, request_id, {**trace, "result": answer.model_dump(mode="json")})
    return answer
