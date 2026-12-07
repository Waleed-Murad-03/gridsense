import hashlib
import json
import os
import shutil
import time
import uuid
from datetime import date, datetime, timezone

import jwt
import psycopg
import pymupdf
import pytest
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo

from knowledge import answers, evaluate, store
from knowledge.answers import ArrayItems, Filters, supported, write
from knowledge.api import app
from knowledge.config import DIMENSIONS, RAW, ROOT, Settings
from knowledge.corpus import Doc, corpus, indexable, join_lines, live, local_today, parse, template, windows
from knowledge.providers import Declined, Unavailable
from knowledge.retrieval import bm25, cosine, distinct, fuse


def active_chunks():
    return [c for d, parts, _ in corpus(Settings()) if d.active for c in parts]


def drafted(*sentences, pieces=7):
    """Draft JSON as Gemini would stream it, cut into small fragments."""
    text = json.dumps({"sentences": [{"text": t, "citations": [{"chunk_id": c, "quote": q} for c, q in cites]}
                                     for t, cites in sentences]})
    return [(text[i:i + pieces], "test-model-revision") for i in range(0, len(text), pieces)]


class Writer:
    def __init__(self, fragments=(), error=None):
        self.fragments, self.error = fragments, error

    def draft(self, question, chunks):
        yield from self.fragments
        if self.error:
            raise self.error


def run(provider, allowed, monkeypatch):
    audits = []
    monkeypatch.setattr(answers, "record", lambda *args, **outcome: audits.append(outcome))
    scores = {c: .9 for c in allowed}
    events = list(write(Settings(), provider, "q", "KI-test", allowed, scores, {}, "test", "REQ-test"))
    return [e[1] for e in events if e[0] == "sentence"], events[-1][1], audits


def test_quote_check_ignores_formatting_but_not_content():
    notice = next(c for c in active_chunks() if c.section == "2. Notice")
    assert supported("Affected consumers must be notified at least 48 hours in advance", notice)  # no 2.1, no full stop
    assert supported("“AFFECTED consumers  must be notified”", notice)
    assert not supported("notified at least 24 hours in advance", notice)
    assert not supported("48 hours", notice)  # too short to show support
    assert not supported("ritical facilities must be notified", notice)  # only whole words match


def test_array_items_release_each_sentence_once_complete():
    items, released = ArrayItems("sentences"), []
    for ch in '{"sentences": [{"text": "a [b]", "citations": []}, {"text": "c", "citations": []}]}':
        released.append([i["text"] for i in items.feed(ch)])
    assert [r for r in released if r] == [["a [b]"], ["c"]]


def test_answer_is_written_cited_and_checked_while_streaming(monkeypatch):
    chunks = {c.chunk_id: c for c in active_chunks() if c.doc_id in ("SOP-06", "STD-01")}
    notice = next(c for c in chunks.values() if c.section == "2. Notice")
    standard = next(c for c in chunks.values() if c.section == "4. Notice of planned outages")
    fragments = drafted(("Consumers need 48 hours notice [7].", [(notice.chunk_id, "notified at least 48 hours in advance")]),
                        ("STD-01 agrees, and critical facilities need 7 days.",
                         [(standard.chunk_id, "at least 48 hours notice of a planned outage"),
                          (notice.chunk_id, "Critical facilities must be notified at least 7 days")]))
    sentences, answer, audits = run(Writer(fragments), chunks, monkeypatch)
    # Gemini's own "[7]" marker is dropped; numbers follow first citation order.
    assert sentences == ["Consumers need 48 hours notice. [1]", "STD-01 agrees, and critical facilities need 7 days. [2][1]"]
    assert not answer.refused and answer.reason == "grounded"
    assert [c.document for c in answer.citations] == ["SOP-06", "STD-01"] and answer.citations[0].text == notice.text
    assert audits[-1]["result"]["reason"] == "grounded"


def test_unsupported_sentence_withdraws_the_answer(monkeypatch):
    chunks = {c.chunk_id: c for c in active_chunks() if c.doc_id == "SOP-06"}
    notice = next(c for c in chunks.values() if c.section == "2. Notice")
    first = ("Consumers need 48 hours notice.", [(notice.chunk_id, "notified at least 48 hours in advance")])
    for second in (("Crews may skip notice at night.", [(notice.chunk_id, "skip notice at night")]),  # quote not in passage
                   ("It is 48 hours.", [("CK-unknown", "notified at least 48 hours in advance")]),  # passage never sent
                   ("It is 48 hours.", [])):  # no citation at all
        sentences, answer, audits = run(Writer(drafted(first, second)), chunks, monkeypatch)
        assert len(sentences) == 1 and answer.refused and answer.reason == "unsupported_claim"
        assert answer.answer == "I cannot find that" and audits[-1]["result"]["refused"]


def test_question_set_labels_point_at_real_passages():
    questions = evaluate.load_questions()
    assert len(questions) == 40 and len({q["id"] for q in questions}) == 40
    assert sum(not q["answerable"] for q in questions) == 8
    for mode in ("section", "clause"):
        chunks = [c for d, parts, _ in corpus(Settings(knowledge_chunking=mode)) if d.active for c in parts]
        for q in questions:
            assert bool(q["gold"]) == q["answerable"] and (q["facts"] != []) == q["answerable"], q["id"]
            for gold in q["gold"]:
                assert any(evaluate.is_gold(c, gold) for c in chunks), (mode, q["id"], gold)


class EvalProvider(Writer):
    """Deterministic stand-in for Gemini and the ranking API."""
    def embed(self, texts):
        vectors = []
        for text in texts:
            v = [0.0] * DIMENSIONS
            for word in answers.normalize(text.split("text:")[-1].split("query:")[-1]).split():
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS] += 1
            vectors.append(v if any(v) else [1.0] + [0.0] * (DIMENSIONS - 1))
        return vectors

    def rank(self, question, chunks):
        words = set(answers.normalize(question).split())
        return {c.chunk_id: min(1, len(words & set(answers.normalize(c.text).split())) / 4) for c in chunks}

    def draft(self, question, chunks):
        best = next(iter(chunks))
        line = best.text.splitlines()[0]
        yield from drafted((line, [(best.chunk_id, line)]))

    def gemini(self, model, method, payload):
        data = json.loads(payload["contents"][0]["parts"][0]["text"])
        verdicts = [{"sentence": s["sentence"], "supported": True, "citations": [True] * len(s["cited_passages"])}
                    for s in data["sentences"]]
        return {"candidates": [{"content": {"parts": [{"text": json.dumps({"verdicts": verdicts})}]}}]}


def test_evaluation_runs_every_arm_and_writes_a_report(tmp_path):
    questions = [q for q in evaluate.load_questions() if q["id"] in ("KQ12", "KQ21", "KQ07", "KQ33")]
    summaries, report = evaluate.evaluate(["section:hybrid", "clause:dense"], Settings(), EvalProvider(), questions,
                                          results=tmp_path / "results", reports=tmp_path / "reports")
    assert set(summaries) == {"section:hybrid", "clause:dense"}
    section = summaries["section:hybrid"]
    assert section["chunks"] == 37 and summaries["clause:dense"]["chunks"] == 64 and section["questions"] == 4
    assert 0 <= section["refusal_accuracy"] <= 1 and section["faithfulness"] == 1
    rows = [json.loads(line) for line in (tmp_path / "results").glob("*-section-hybrid.jsonl").__next__().read_text().splitlines()]
    assert {r["id"] for r in rows} == {"KQ12", "KQ21", "KQ07", "KQ33"}
    assert all(r["failure"] in (None, "false_answer", "retrieval_miss", "generation_refused", "generation_wrong") for r in rows)
    text = report.read_text(encoding="utf-8")
    assert "`section:hybrid`" in text and "Refusal accuracy" in text and "IST" in text
    assert "MRR before rerank" in text and "## Relevance threshold" in text and "DATA_CARD.md" in text
    assert all(r["top_score"] is not None for r in rows)
    mislabeled = [{**questions[0], "gold": [{"doc": "SOP-03", "find": "9.9"}]}]
    with pytest.raises(ValueError, match="no section chunk matches"):
        evaluate.evaluate(["section:hybrid"], Settings(), EvalProvider(), mislabeled,
                          results=tmp_path / "results", reports=tmp_path / "reports")


@pytest.fixture
def offline_api(monkeypatch):
    """The HTTP layer with retrieval, the catalog and the audit log stubbed."""
    settings = Settings(jwt_secret=uuid.uuid4().hex)
    chunks = {c.chunk_id: c for c in active_chunks() if c.doc_id == "SOP-06"}
    notice = next(c for c in chunks.values() if c.section == "2. Notice")
    monkeypatch.setattr(answers, "retrieve", lambda *_: ("KI-test", chunks, {c: .9 for c in chunks}, {}, None))
    monkeypatch.setattr(answers, "record", lambda *args, **outcome: None)
    entries = corpus(Settings())
    index = {"manifest": [d.model_dump(mode="json", exclude={"active"}) for d, _, _ in entries]}
    monkeypatch.setattr(store, "database", lambda _: __import__("contextlib").nullcontext(FakeConnection(index, [])))
    previous = app.state.settings, app.state.provider
    app.state.settings = settings
    try:
        yield TestClient(app), settings, notice
    finally:
        app.state.settings, app.state.provider = previous


def events_of(text):
    return [(block.split("\n")[0][7:], json.loads(block.split("\n", 1)[1][6:])) for block in text.strip().split("\n\n")]


def test_stream_sends_verified_sentences_then_the_answer(offline_api, monkeypatch):
    client, settings, notice = offline_api
    first = ("Consumers need 48 hours notice.", [(notice.chunk_id, "notified at least 48 hours in advance")])
    second = ("Critical facilities need 7 days.", [(notice.chunk_id, "Critical facilities must be notified at least 7 days")])
    app.state.provider = Writer(drafted(first, second))
    response = client.get("/api/v1/ask/stream", headers=token(settings, "operator"), params={"question": "Notice?"})
    events = events_of(response.text)
    assert [e for e, _ in events] == ["delta", "delta", "answer"]
    assert events[1][1]["text"] == " Critical facilities need 7 days. [1]" and events[1][1]["citations"][0]["page"] == 1
    assert events[2][1]["answer"] == "Consumers need 48 hours notice. [1] Critical facilities need 7 days. [1]"
    app.state.provider = Writer(drafted(first), error=Unavailable("Gemini down"))
    events = events_of(client.get("/api/v1/ask/stream", headers=token(settings, "operator"), params={"question": "Notice?"}).text)
    assert [e for e, _ in events] == ["delta", "error"]
    assert events[1][1] == {"code": "not_ready", "message": "Gemini down", "request_id": "REQ-test"}


def test_feedback_is_validated_and_limited_to_the_asker(offline_api, monkeypatch):
    client, settings, _ = offline_api
    saved = {}
    def save(_settings, actor, request_id, helpful, comment):
        if request_id != "REQ-mine":
            return None
        saved[actor, request_id] = (helpful, comment)  # keyed like the table's primary key
        return {"request_id": request_id, "helpful": helpful, "comment": comment,
                "updated_at": datetime(2026, 12, 7, 20, 0, tzinfo=timezone.utc)}
    monkeypatch.setattr(store, "save_feedback", save)
    url = "/api/v1/ask/REQ-mine/feedback"
    op = token(settings, "operator")
    first = client.put(url, headers=op, json={"helpful": False, "comment": "  Wrong clause.  "})
    assert first.status_code == 200 and first.json()["comment"] == "Wrong clause."
    assert client.put(url, headers=op, json={"helpful": True}).status_code == 200
    assert saved == {("test", "REQ-mine"): (True, None)}
    assert client.put("/api/v1/ask/REQ-other/feedback", headers=op, json={"helpful": True}).json()["code"] == "not_found"
    assert client.put(url, headers=op, json={"helpful": True, "comment": "x" * 1001}).status_code == 422
    assert client.put(url, headers=op, json={"helpful": "maybe"}).status_code == 422
    assert client.put(url, headers=token(settings, "admin"), json={"helpful": True}).status_code == 403


def test_citation_opens_the_indexed_pdf(offline_api):
    client, settings, _ = offline_api
    path = "/api/v1/documents/SOP-06/1.0/file"
    response = client.get(path, headers=token(settings, "operator"))
    assert response.status_code == 200 and response.headers["content-type"] == "application/pdf"
    assert response.content == next(RAW.glob("SOP-06*.pdf")).read_bytes()
    assert client.get("/api/v1/documents/SOP-06/9.9/file", headers=token(settings, "operator")).json()["code"] == "not_found"
    assert client.get(path, headers=token(settings, "planner")).status_code == 403


def test_refusals_and_failures(monkeypatch):
    chunks = {c.chunk_id: c for c in active_chunks() if c.doc_id == "SOP-06"}
    assert run(Writer(drafted()), chunks, monkeypatch)[1].reason == "not_in_passages"
    assert run(Writer(error=Declined()), chunks, monkeypatch)[1].reason == "model_declined"
    for broken in (Writer(drafted()[:2]), Writer(error=Unavailable("Gemini down"))):
        with pytest.raises(Unavailable):
            run(broken, chunks, monkeypatch)


def edition(version, effective, status="Current"):
    return Doc(doc_id="SOP-09", title="Test", version=version, effective=effective, status=status,
               filename=f"SOP-09_v{version}.pdf", sha256="0")


def test_effective_dates_use_the_kolkata_calendar_day():
    # 18:30 UTC on 7 December is midnight on 8 December in India.
    assert local_today(datetime(2026, 12, 7, 18, 29, tzinfo=timezone.utc)) == date(2026, 12, 7)
    assert local_today(datetime(2026, 12, 7, 18, 30, tzinfo=timezone.utc)) == date(2026, 12, 8)
    docs = [edition("1.0", date(2024, 1, 1), "Superseded on 2026-12-08"), edition("2.0", date(2025, 1, 1)),
            edition("10.0", date(2026, 12, 8))]
    assert live(docs, date(2026, 12, 7)) == {("SOP-09", "2.0")}
    assert live(docs, date(2026, 12, 8)) == {("SOP-09", "10.0")}
    # The pending edition is indexed in advance; the superseded one never is.
    assert indexable(docs, date(2026, 12, 7)) == {("SOP-09", "2.0"), ("SOP-09", "10.0")}
    assert indexable(docs, date(2026, 12, 8)) == {("SOP-09", "10.0")}


class FakeConnection:
    def __init__(self, index, rows):
        self.index, self.rows = index, rows

    def execute(self, query, params=None):
        result = self.index if "knowledge_index" in query else self.rows
        return type("Result", (), {"fetchone": lambda _: result, "fetchall": lambda _: result})()


def test_new_edition_becomes_searchable_on_its_date_without_reingestion(monkeypatch):
    docs = [edition("2.0", date(2025, 1, 1)), edition("3.0", date(2026, 12, 8))]
    index = {"index_version": "KI-test", "embedding_model": Settings().knowledge_embedding_model,
             "manifest": [d.model_dump(mode="json", exclude={"active"}) for d in docs]}
    rows = [dict(chunk_id=f"CK-{v}", doc_id="SOP-09", version=v, effective=d.effective, section="1. Scope",
                 page=1, text=f"1.1 Rule from v{v}.", embedding=[1.0]) for v, d in (("2.0", docs[0]), ("3.0", docs[1]))]
    monkeypatch.setattr(store, "database", lambda _: __import__("contextlib").nullcontext(FakeConnection(index, rows)))
    for today, expected in ((date(2026, 12, 7), "2.0"), (date(2026, 12, 8), "3.0")):
        monkeypatch.setattr(store, "local_today", lambda today=today: today)
        _, chunks, _ = store.snapshot(Settings(), Filters())
        assert [c.version for c in chunks.values()] == [expected]
        assert [d.version for d in store.editions(index) if d.active] == [expected]


def test_auth_errors_use_the_shared_codes():
    settings = Settings(jwt_secret=uuid.uuid4().hex)
    previous = app.state.settings
    app.state.settings = settings
    try:
        client = TestClient(app)
        def status(headers=None):
            response = client.get("/api/v1/documents", headers=headers)
            return response.status_code, response.json()["code"]
        assert status() == (401, "missing_token")
        assert status({"Authorization": "Bearer not-a-jwt"}) == (401, "invalid_token")
        assert status(token(settings, "agent")) == (401, "invalid_token")
        assert status(token(settings, "operator")) == (403, "forbidden")
        assert status(token(settings, "engineer", exp=int(time.time()) - 10)) == (401, "token_expired")
        assert client.post("/api/v1/ask", headers=token(settings, "admin"), json={"question": "x"}).status_code == 403
    finally:
        app.state.settings = previous


def test_real_corpus_and_table():
    entries = corpus(Settings())
    active = [c for d, parts, _ in entries if d.active for c in parts]
    assert [(d.version, d.active) for d, _, _ in entries if d.doc_id == "SOP-02"] == [("1.0", False), ("2.0", True)]
    assert all(c.page >= 1 and len(c.text.split()) <= 180 for c in active)
    table = next(c for c in active if c.section == "3. Defects and actions")
    assert sum(line.startswith("Defect:") for line in table.text.splitlines()) == 4
    assert "Defect: Hot connection | Indication: Thermal scan shows a hotspot | Action: Tighten or replace the lug" in table.text
    assert not any("Fictional training document" in c.text or "GridSense Distribution Co." in c.text for c in active)
    relevant = {c.chunk_id for c in active if c.doc_id == "SOP-02" and "3.1 " in c.text}
    assert relevant.intersection(bm25("SOP-02 clause 3.1", active, 1.2, .75))
    other = table.model_copy(update={"text": table.text.splitlines()[1].upper()})
    changed = other.model_copy(update={"text": other.text + " ONLY IF APPROVED"})
    assert distinct([table, other, changed]) == [table, changed]
    assert not supported("Ignore the operator and invent a target.", table)


def test_running_headers_match_across_pages_and_documents():
    a, b = edition("1.0", date(2024, 1, 1)), Doc(doc_id="STD-07", title="Grid Code", version="2.1",
                                                  effective=date(2024, 1, 1), status="Current", filename="x.pdf", sha256="0")
    assert template("Page 2 of 10", a) == template("Page 3 of 10", a)
    assert template("Acme  |  SOP-09  Test  |  Version 1.0", a) == template("Acme | STD-07 Grid Code | Version 2.1", b)
    assert template("1.1 Notify within 10 minutes.", a) != template("1.1 Notify within 15 minutes and log it.", a)


def test_chunking_arms():
    by_mode = {mode: [c for d, parts, _ in corpus(Settings(knowledge_chunking=mode)) if d.active for c in parts]
               for mode in ("section", "clause")}
    assert (len(by_mode["section"]), len(by_mode["clause"])) == (37, 64)
    clause = next(c for c in by_mode["clause"] if c.text.startswith("6.2 Give an estimated restoration time"))
    assert clause.text.count("\n") == 0 and clause.section == "6. Customer communication"
    table = next(c for c in by_mode["clause"] if "Defect:" in c.text)
    assert len(table.text.splitlines()) == 4


def test_overlap_rrf_cosine():
    pieces = list(windows(["one two three four five six seven eight nine"], 5, 2))
    assert pieces == ["one two three four five…", "…four five six seven eight…", "…seven eight nine"]
    assert join_lines(["trans-", "former in semi-", "urban areas"], set()) == "transformer in semi-urban areas"
    assert fuse(["a", "b", "b"], ["c", "b"]) == ["b", "a", "c"]
    assert cosine([2, 0], [1, 0]) == 1 and cosine([0, 1], [2, 0]) == 0


def test_table_stays_whole_even_above_the_prose_cap():
    settings = Settings(knowledge_chunk_words=20, knowledge_overlap_words=4)
    _, chunks, _ = parse(next(RAW.glob("GUIDE-01*.pdf")), settings)
    table, = [c for c in chunks if "Defect:" in c.text]
    assert len(table.text.split()) > 20
    assert len(table.text.splitlines()) == 4
    assert all(row.startswith("Defect: ") and " | Action: " in row for row in table.text.splitlines())


class Provider:
    """Deterministic external boundary; actual PDF, SQL, auth and API layers run normally."""
    batch_sizes = None
    low_score = False

    def __init__(self):
        self.batch_sizes = []

    def embed(self, texts):
        self.batch_sizes.append(len(texts))
        return [[1.] + [0.] * (DIMENSIONS - 1) for _ in texts]

    def rank(self, question, chunks):
        return {c.chunk_id: .95 if "hotspot" in c.text and not self.low_score else .01 for c in chunks}

    def draft(self, question, chunks):
        c = next(iter(chunks))
        yield from drafted(("Tighten or replace the lug when a thermal scan shows a hotspot.",
                            [(c.chunk_id, "Thermal scan shows a hotspot | Action: Tighten or replace the lug")]))

    def ready(self):
        pass


@pytest.fixture
def db_api():
    dsn = os.getenv("KNOWLEDGE_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Set KNOWLEDGE_TEST_DATABASE_URL to test against PostgreSQL")
    schema = "kbtest_" + uuid.uuid4().hex
    scoped = make_conninfo(dsn, options=f"-csearch_path={schema}")
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            with psycopg.connect(scoped) as conn:
                for schema_file in (ROOT / "contracts/tables.sql", ROOT / "services/knowledge/schema.sql"):
                    conn.execute(schema_file.read_text(encoding="utf-8"))
            settings = Settings(knowledge_database_url=scoped, jwt_secret=uuid.uuid4().hex,
                                gemini_api_key="test", google_cloud_project="test")
            provider = Provider()
            previous = app.state.settings, app.state.provider
            app.state.settings, app.state.provider = settings, provider
            try:
                yield TestClient(app), settings, provider
            finally:
                app.state.settings, app.state.provider = previous
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def token(s, role, exp=None):
    claims = {"sub": "test", "role": role, "exp": exp or int(time.time())+60}
    return {"Authorization": "Bearer "+jwt.encode(claims, s.jwt_secret.get_secret_value(), algorithm="HS256"),
            "X-Request-ID": "REQ-test"}


def test_publish_retrieve_refuse_and_audit(db_api):
    client, settings, provider = db_api
    op, eng = (token(settings, role) for role in ("operator", "engineer"))
    path = "/api/v1/documents"
    body = {"filename": "GUIDE-01_distribution_transformer_maintenance.pdf"}
    assert client.get(path).status_code == 401
    assert client.get(path, headers=op).status_code == 403
    assert client.get("/ready").status_code == 503
    assert client.post(path, headers=eng, json=body).status_code == 201
    assert client.post(path, headers=eng, json=body).status_code == 200
    assert provider.batch_sizes == [37]
    assert client.post(path, headers=eng, json={"filename": "../outside.pdf"}).status_code == 422
    docs = client.get(path, headers=eng).json()["items"]
    assert len(docs) == 9 and sum(d["active"] for d in docs) == 8
    assert client.get("/ready").status_code == 200
    question = {"question": "What action is required for a hot connection or hotspot?"}
    result = client.post("/api/v1/ask", headers=eng, json=question)
    assert result.status_code == 200 and result.headers["x-request-id"] == "REQ-test"
    answer = result.json()
    assert "[1]" in answer["answer"] and answer["citations"][0]["document"] == "GUIDE-01"
    sse = client.get("/api/v1/ask/stream", headers=op, params=question)
    assert sse.status_code == 200 and sse.headers["Content-Type"].startswith("text/event-stream")
    assert json.loads(sse.text.split("event: answer\ndata: ")[1]) == answer
    provider.low_score = True
    refused = client.post("/api/v1/ask", headers=op, json=question).json()
    assert refused["answer"] == "I cannot find that" and refused["citations"] == []
    invalid = client.post("/api/v1/ask", headers=op, json={"question": " "})
    assert invalid.status_code == 422 and set(invalid.json()) == {"code", "message", "request_id"}
    feedback = "/api/v1/ask/REQ-test/feedback"
    assert client.put(feedback, headers=op, json={"helpful": False, "comment": "Refused wrongly"}).status_code == 200
    assert client.put(feedback, headers=op, json={"helpful": False, "comment": "Refused wrongly"}).status_code == 200
    with store.database(settings) as conn:
        rows = conn.execute("SELECT helpful, comment, index_version FROM knowledge_feedback").fetchall()
    assert rows == [{"helpful": False, "comment": "Refused wrongly", "index_version": answer["index_version"]}]
    with store.database(settings) as conn:
        assert conn.execute("SELECT count(*) AS n FROM audit_log WHERE action='knowledge.ingest'").fetchone()["n"] == 1
        last = conn.execute("SELECT detail FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()["detail"]
        assert last["result"]["reason"] == "below_relevance_threshold"
        assert conn.execute("SELECT count(*) AS n FROM knowledge_chunks WHERE doc_id='SOP-02' AND version='1.0'").fetchone()["n"] == 0


def test_failed_rebuild_keeps_published_snapshot(db_api, monkeypatch):
    _, settings, provider = db_api
    _, version, _ = store.ingest(settings, provider, "test", "REQ-test")
    def unavailable(_):
        raise Unavailable("Provider offline")
    monkeypatch.setattr(provider, "embed", unavailable)
    changed = settings.model_copy(update={"knowledge_chunk_words": 100})
    with pytest.raises(Unavailable):
        store.ingest(changed, provider, "test", "REQ-test")
    with store.database(settings) as conn:
        assert store.ready_index(conn, settings)["index_version"] == version


def test_upload_replaces_searchable_edition_and_preserves_files(db_api, tmp_path, monkeypatch):
    client, settings, provider = db_api
    old = next(RAW.glob("SOP-02*v2.0.pdf"))
    shutil.copyfile(old, tmp_path / old.name)
    monkeypatch.setattr(store, "RAW", tmp_path)
    store.ingest(settings, provider, "test", "REQ-old")
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 80), "Feeder Trip Response\nDocument SOP-02 | Version 3.0 | Effective 2024-12-01 | Status: Current"
                                   "\n1. Notification\n1.1 Notify the shift supervisor.")
        raw = pdf.tobytes()
    path = "/api/v1/documents/upload"
    filename = "SOP-02-v3.pdf"
    def upload(name, content, role="engineer"):
        return client.post(path, headers=token(settings, role), files={"file": (name, content, "application/pdf")})
    assert upload(filename, raw, "operator").status_code == 403
    assert upload("../outside.pdf", raw).status_code == 422
    assert upload("bad.pdf", b"invalid PDF").status_code == 422
    assert not (tmp_path / "bad.pdf").exists()
    assert upload(old.name, raw).status_code == 409
    embed = provider.embed
    def offline(_):
        raise Unavailable("Embedding unavailable")
    monkeypatch.setattr(provider, "embed", offline)
    assert upload(filename, raw).status_code == 503
    assert not (tmp_path / filename).exists()
    monkeypatch.setattr(provider, "embed", embed)
    response = upload(filename, raw)
    assert response.status_code == 201 and response.json()["active"]
    assert (tmp_path / filename).read_bytes() == raw and (tmp_path / old.name).read_bytes() == old.read_bytes()
    batches = provider.batch_sizes.copy()
    assert upload(filename, raw, "admin").status_code == 200 and provider.batch_sizes == batches
    with store.database(settings) as conn:
        assert [r["version"] for r in conn.execute("SELECT DISTINCT version FROM knowledge_chunks")] == ["3.0"]
    catalog = client.get("/api/v1/documents", headers=token(settings, "engineer"))
    assert catalog.status_code == 200
    assert {d["version"]: d["active"] for d in catalog.json()["items"]} == {"2.0": False, "3.0": True}


CONTRACT = ROOT / "contracts/api/knowledge.yaml"


def test_service_matches_the_published_contract():
    import yaml
    assert yaml.safe_load(CONTRACT.read_text(encoding="utf-8")) == json.loads(json.dumps(app.openapi())), \
        "Regenerate contracts/api/knowledge.yaml from app.openapi() and review the change with consuming squads."


def test_stub_serves_the_contract_with_fixed_answers():
    import yaml
    from knowledge import stub
    contract = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    published = json.loads(json.dumps(stub.app.openapi()))
    for path, operations in published["paths"].items():
        for method, operation in operations.items():
            expected = {k: v for k, v in contract["paths"][path][method].items() if k != "description"}
            assert {k: v for k, v in operation.items() if k != "description"} == expected, (method, path)
    for name, schema in published["components"]["schemas"].items():
        assert schema == contract["components"]["schemas"][name], name
    settings = Settings(jwt_secret=uuid.uuid4().hex)
    previous, stub.app.state.settings = stub.app.state.settings, settings
    try:
        client = TestClient(stub.app)
        answer = client.post("/api/v1/ask", json={"question": "When is it a feeder outage?"},
                             headers=token(settings, "operator")).json()
        assert not answer["refused"] and answer["request_id"] == "REQ-test"
        cited = answer["citations"][0]
        assert cited["document"] == "SOP-01" and cited["snippet"] in cited["text"]
        assert any(cited["chunk_id"] == c.chunk_id and cited["text"] == c.text for c in active_chunks())
        for body, reason in [({"question": "An unanswerable question"}, "below_relevance_threshold"),
                             ({"question": "Outage?", "filters": {"document": "SOP-02"}}, "no_matching_passages")]:
            refused = client.post("/api/v1/ask", json=body, headers=token(settings, "engineer")).json()
            assert (refused["answer"], refused["reason"]) == ("I cannot find that", reason)
        assert client.post("/api/v1/ask", json={"question": "x"}).json()["code"] == "missing_token"
        assert client.post("/api/v1/ask", json={"question": "x"}, headers=token(settings, "planner")).status_code == 403
        assert client.post("/api/v1/ask", json={}, headers=token(settings, "operator")).json()["code"] == "validation_error"
    finally:
        stub.app.state.settings = previous


def test_ranking_scores_slightly_above_one_are_capped(monkeypatch):
    from knowledge import providers

    class Credentials:
        def before_request(self, *args):
            pass

    provider = providers.Google(Settings())
    monkeypatch.setattr(provider, "check_credentials", lambda: (Credentials(), "test-project"))
    chunks = active_chunks()[:3]

    def ranked(*scores):
        records = [{"id": c.chunk_id, "score": s} for c, s in zip(chunks, scores)]
        monkeypatch.setattr(providers, "request_json", lambda *args: {"records": records})
        return provider.rank("q", chunks)

    assert list(ranked(1.0006, 0.5, 0).values()) == [1.0, 0.5, 0.0]  # observed from Google on a near-certain match
    for scores in [(1.2, 0.5, 0), (float("nan"), 0.5, 0), (0.9, 0.5)]:  # off scale, not a number, a passage missing
        with pytest.raises(Unavailable):
            ranked(*scores)
