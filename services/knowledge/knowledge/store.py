import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .config import DIMENSIONS, PIPELINE, RAW
from .corpus import Chunk, Doc, corpus, indexable, live, local_today
from .providers import Unavailable
from .retrieval import title


@contextmanager
def database(settings):
    conninfo = settings.knowledge_database_url
    password = {"password": settings.db_password.get_secret_value()} if settings.db_password and not conninfo else {}
    try:
        with psycopg.connect(conninfo.get_secret_value() if conninfo else "dbname=gridsense",
                             connect_timeout=4, row_factory=dict_row, **password) as conn:
            yield conn
    except psycopg.Error as exc:
        raise Unavailable("Knowledge database unavailable. Check connectivity and the knowledge schema.") from exc


def catalog(conn):
    return conn.execute("SELECT * FROM knowledge_index WHERE singleton").fetchone()


def editions(index, today=None):
    """The published catalog, with `active` decided on today's Asia/Kolkata date rather than at ingestion."""
    docs = [Doc(**d) for d in index["manifest"]] if index else []
    active = live(docs, today or local_today())
    for doc in docs:
        doc.active = (doc.doc_id, doc.version) in active
    return docs


def ready_index(conn, settings):
    index = catalog(conn)
    if not index:
        raise Unavailable("The knowledge index is empty. Run repository ingestion.")
    if index["embedding_model"] != settings.knowledge_embedding_model:
        raise Unavailable("The embedding model changed. Rebuild the knowledge index.")
    return index


def audit(conn, actor, action, version, request_id, detail):
    conn.execute("INSERT INTO audit_log(actor, action, object, request_id, detail) VALUES (%s,%s,%s,%s,%s)",
                 (actor, action, version, request_id, Jsonb(detail)))


def save_feedback(settings, actor, request_id, helpful, comment):
    """Upsert the actor's rating of their own answer. None if no such answer was given to this actor."""
    with database(settings) as conn:
        answer = conn.execute("SELECT object FROM audit_log WHERE action='knowledge.ask' AND request_id=%s AND actor=%s "
                              "ORDER BY id DESC LIMIT 1", (request_id, actor)).fetchone()
        if not answer:
            return None
        return conn.execute(
            """INSERT INTO knowledge_feedback(request_id, actor, helpful, comment, index_version) VALUES (%s,%s,%s,%s,%s)
               ON CONFLICT (request_id, actor) DO UPDATE SET helpful=excluded.helpful, comment=excluded.comment,
               updated_at=now() RETURNING request_id, helpful, comment, updated_at""",
            (request_id, actor, helpful, comment, answer["object"])).fetchone()


class FileConflict(ValueError):
    pass


def upload_target(name):
    # The server accepts a PDF basename on both Windows and POSIX.
    if (not name or name.startswith(".") or len(name) > 200 or not name.lower().endswith(".pdf")
            or any(ord(c) < 32 or c in '<>:"/\\|?*' for c in name) or PureWindowsPath(name).is_reserved()):
        raise ValueError("Supply a PDF filename without a drive, path or reserved characters.")
    return RAW / name


def publish_file(path, raw):
    # Make a complete PDF visible in one operation, without replacing an existing edition.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".staging", delete=False) as staged:
        temporary = Path(staged.name)
    try:
        temporary.write_bytes(raw)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
                raise FileConflict("This filename already exists. Use a new filename for the new edition.") from None
    finally:
        temporary.unlink(missing_ok=True)


def ingest(settings, provider, actor, request_id, selector=None, *, upload=None):
    with database(settings) as conn:
        # A transaction-scoped writer lock also prevents concurrent jobs embedding the same snapshot.
        conn.execute("SELECT pg_advisory_xact_lock(114792, 1)")
        today = local_today()
        additions = {}
        if upload is not None:
            path = upload_target(selector["filename"])
            if path.is_symlink() or (path.exists() and (not path.is_file() or path.read_bytes() != upload)):
                raise FileConflict("This filename already exists. Use a new filename for the new edition.")
            if not path.exists():
                additions[path] = upload
        entries = corpus(settings, directory=RAW, today=today, additions=additions)
        docs = [doc for doc, _, _ in entries]
        selected = None
        if selector:
            matches = [d for d in docs if all(getattr(d, k) == v for k, v in selector.items())]
            if len(matches) != 1:
                raise ValueError("Specify exactly one repository PDF by filename or title, version and effective date.")
            selected = matches[0]
        # `active` depends on the date, so it is decided when reading (see editions()), never stored.
        manifest = [d.model_dump(mode="json", exclude={"active"}) for d in docs]
        indexed = indexable(docs, today)
        signature = [PIPELINE, settings.knowledge_chunking, settings.knowledge_chunk_words, settings.knowledge_overlap_words,
                     settings.knowledge_embedding_model, DIMENSIONS, manifest, sorted(indexed)]
        version = "KI-" + hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
        previous = catalog(conn)
        if previous and previous["index_version"] == version:
            for path, raw in additions.items():
                publish_file(path, raw)
            return selected, version, False
        chunks = [chunk for doc, parts, _ in entries if (doc.doc_id, doc.version) in indexed for chunk in parts]
        vectors = provider.embed([f"title: {title(c)} | text: {c.text}" for c in chunks])
        conn.execute("DELETE FROM knowledge_chunks")
        with conn.cursor() as cursor:
            cursor.executemany("INSERT INTO knowledge_chunks(chunk_id,doc_id,version,effective,section,page,body,embedding) "
                               "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                               [(c.chunk_id, c.doc_id, c.version, c.effective, c.section, c.page, c.text, v)
                                for c, v in zip(chunks, vectors, strict=True)])
        conn.execute("""INSERT INTO knowledge_index(singleton,index_version,embedding_model,manifest)
                        VALUES(true,%s,%s,%s) ON CONFLICT(singleton) DO UPDATE SET
                        index_version=excluded.index_version, embedding_model=excluded.embedding_model,
                        manifest=excluded.manifest, indexed_at=now()""",
                     (version, settings.knowledge_embedding_model, Jsonb(manifest)))
        detail = {"chunks": len(chunks), "pipeline": PIPELINE, "chunking": settings.knowledge_chunking}
        if upload is not None:
            detail.update(filename=selected.filename, sha256=selected.sha256)
        audit(conn, actor, "knowledge.ingest", version, request_id, detail)
        for path, raw in additions.items():
            publish_file(path, raw)
        return selected, version, True


def snapshot(settings, filters):
    with database(settings) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        index = ready_index(conn, settings)
        rows = conn.execute("SELECT chunk_id,doc_id,version,effective,section,page,body AS text,embedding "
                            "FROM knowledge_chunks WHERE (%s::text IS NULL OR doc_id=%s) "
                            "AND (%s::text IS NULL OR section=%s) ORDER BY chunk_id",
                            (filters.document, filters.document, filters.section, filters.section)).fetchall()
    # Pending editions are indexed in advance and become searchable on their effective date.
    titles = {(d.doc_id, d.version): d.title for d in editions(index) if d.active}
    rows = [r for r in rows if (r["doc_id"], r["version"]) in titles]
    chunks = {r["chunk_id"]: Chunk(document_title=titles[r["doc_id"], r["version"]], **r) for r in rows}
    return index["index_version"], chunks, {r["chunk_id"]: r["embedding"] for r in rows}
