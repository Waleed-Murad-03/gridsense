"""Retrieve, then let Gemini write the answer, checking each sentence against its cited passages as it streams."""
import json
import re
import unicodedata
from datetime import date
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from . import store
from .config import PROMPT
from .providers import Declined, Draft, Sentence, Unavailable
from .retrieval import bm25, cosine, distinct, fuse

QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
REFUSAL = "I cannot find that"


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
    snippet: str = Field(description="Quote from the passage that supports the first sentence citing it.")
    text: str = Field(description="The full cited passage.")
    chunk_id: str


class Answer(BaseModel):
    answer: str
    refused: bool
    reason: str
    citations: list[Citation]
    index_version: str
    request_id: str = Field(description="Identifies this answer in the audit log and for feedback.")


def refusal(version, reason, request_id):
    return Answer(answer=REFUSAL, refused=True, reason=reason, citations=[], index_version=version,
                  request_id=request_id)


def normalize(text):
    """Words only: spacing, punctuation, quote-mark style and case do not matter."""
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def supported(quote, chunk):
    words = normalize(quote)
    return len(words.split()) >= 3 and f" {words} " in f" {normalize(chunk.text)} "


def cite(sentence: Sentence, allowed, scores, citations: dict):
    """The sentence with its citation numbers, or None if any citation is not backed by its passage."""
    numbers = []
    for support in sentence.citations:
        chunk = allowed.get(support.chunk_id)
        if not chunk or not supported(support.quote, chunk):
            return None
        if chunk.chunk_id not in citations:
            citations[chunk.chunk_id] = Citation(
                document=chunk.doc_id, title=chunk.document_title, version=chunk.version, effective=chunk.effective,
                section=chunk.section, page=chunk.page, score=scores[chunk.chunk_id], snippet=support.quote,
                text=chunk.text, chunk_id=chunk.chunk_id)
        number = list(citations).index(chunk.chunk_id) + 1
        if number not in numbers:
            numbers.append(number)
    text = re.sub(r"\s*\[\d+\]", "", sentence.text).strip()
    return f"{text} {''.join(f'[{n}]' for n in numbers)}" if numbers and text else None


class ArrayItems:
    """Complete objects of one top-level JSON array, released as soon as each has fully arrived."""
    SEPARATORS = re.compile(r"[\s,]*")

    def __init__(self, key):
        self.start = re.compile(r'"%s"\s*:\s*\[' % re.escape(key))
        self.buffer, self.position, self.decoder = "", None, json.JSONDecoder()

    def feed(self, text):
        self.buffer += text
        if self.position is None:
            match = self.start.search(self.buffer)
            if not match:
                return
            self.position = match.end()
        while True:
            i = self.SEPARATORS.match(self.buffer, self.position).end()
            if i >= len(self.buffer) or self.buffer[i] == "]":
                return
            try:
                item, self.position = self.decoder.raw_decode(self.buffer, i)
            except json.JSONDecodeError:
                return  # incomplete; wait for more text
            yield item


def query_text(question):
    return f"task: question answering | query: {question}"


def select(settings, provider, question, chunks, vectors, embedding, lexical_search=True):
    """BM25 and cosine top 5, RRF, rerank, near-duplicate drop and threshold.
    Returns the passages for the writer, the rerank scores and the trace. `lexical_search=False` is dense-only."""
    lexical = bm25(question, chunks.values(), settings.knowledge_bm25_k1, settings.knowledge_bm25_b) if lexical_search else []
    similarities = {cid: cosine(embedding, v) for cid, v in vectors.items()}
    semantic = sorted(similarities, key=lambda k: (-similarities[k], k))[:5]
    fused = fuse(lexical, semantic)
    candidates = [chunks[k] for k in fused]
    scores = provider.rank(question, candidates)
    ranked = distinct(sorted(candidates, key=lambda c: -scores[c.chunk_id]))
    allowed = {c.chunk_id: c for c in ranked if scores[c.chunk_id] >= settings.knowledge_rank_threshold}
    trace = {"bm25": lexical, "cosine": {k: similarities[k] for k in semantic}, "rrf": fused, "rerank": scores,
             "context": list(allowed)}
    return allowed, scores, trace


def retrieve(settings, provider, query):
    version, chunks, vectors = store.snapshot(settings, query.filters)
    trace = {"question": query.model_dump(mode="json"), "prompt": PROMPT,
             "embedding_model": settings.knowledge_embedding_model, "answer_model": settings.knowledge_answer_model,
             "rank_model": settings.knowledge_rank_model, "threshold": settings.knowledge_rank_threshold,
             "bm25_k1": settings.knowledge_bm25_k1, "bm25_b": settings.knowledge_bm25_b}
    if not chunks:
        return version, {}, {}, trace, "no_matching_passages"
    embedding, = provider.embed([query_text(query.question)])
    allowed, scores, ranking = select(settings, provider, query.question, chunks, vectors, embedding)
    trace.update(ranking)
    return version, allowed, scores, trace, None if allowed else "below_relevance_threshold"


def record(settings, actor, request_id, version, trace, **outcome):
    action = "knowledge.ask.error" if "error" in outcome else "knowledge.ask"
    with store.database(settings) as conn:
        store.audit(conn, actor, action, version, request_id, {**trace, **outcome})


def write(settings, provider, question, version, allowed, scores, trace, actor, request_id, reason=None, audit=True):
    """Yield ("sentence", text, citations) for each verified sentence, then ("answer", Answer, citations).
    Any unsupported sentence withdraws the whole answer; the client replaces what it has shown."""
    result, sentences, citations, draft = None, [], {}, []
    try:
        if reason:
            result = refusal(version, reason, request_id)
        else:
            items, stream = ArrayItems("sentences"), provider.draft(question, allowed.values())
            try:
                for fragment, served_model in stream:
                    trace["served_model"] = served_model
                    draft.append(fragment)
                    for item in items.feed(fragment):
                        try:
                            rendered = cite(Sentence.model_validate(item), allowed, scores, citations)
                        except ValidationError as exc:
                            raise Unavailable("Gemini returned an unreadable answer.") from exc
                        if rendered is None:
                            result = refusal(version, "unsupported_claim", request_id)
                            trace["rejected_sentence"] = item
                            break
                        sentences.append(rendered)
                        yield "sentence", rendered, list(citations.values())
                    if result:
                        break
            except Declined:
                result = refusal(version, "model_declined", request_id)
            finally:
                stream.close()
            if result is None:
                try:
                    complete = Draft.model_validate_json("".join(draft))
                except ValidationError as exc:
                    raise Unavailable("Gemini returned an incomplete answer.") from exc
                if len(complete.sentences) != len(sentences):
                    raise Unavailable("Gemini returned an incomplete answer.")
                result = (Answer(answer=" ".join(sentences), refused=False, reason="grounded",
                                 citations=list(citations.values()), index_version=version, request_id=request_id)
                          if sentences else refusal(version, "not_in_passages", request_id))
    except Unavailable as exc:
        if audit:
            record(settings, actor, request_id, version, {**trace, "draft": "".join(draft)}, error=str(exc))
        raise
    trace["draft"] = "".join(draft)
    if audit:
        record(settings, actor, request_id, version, trace, result=result.model_dump(mode="json"))
    yield "answer", result, result.citations


def compose(settings, provider, query, actor, request_id):
    """Run retrieval now, so its failures become ordinary HTTP errors, and return the answer events."""
    try:
        version, allowed, scores, trace, reason = retrieve(settings, provider, query)
    except Unavailable as exc:
        try:
            record(settings, actor, request_id, None, {"question": query.model_dump(mode="json")}, error=str(exc))
        except Unavailable:
            pass  # the database itself is the dependency that failed
        raise
    return write(settings, provider, query.question, version, allowed, scores, trace, actor, request_id, reason)


def ask(settings, provider, query, actor, request_id):
    *_, (_, answer, _) = compose(settings, provider, query, actor, request_id)
    return answer
