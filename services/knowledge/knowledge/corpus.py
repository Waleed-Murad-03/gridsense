"""Read the controlled PDF template. Preserve page-local sections and table headers."""
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pymupdf
from pydantic import BaseModel

from .config import RAW, REVIEW, Settings

META = re.compile(r"Document ([A-Z]+-\d+) \| Version (\d+(?:\.\d+)*) \| Effective ([\d-]+) \| Status: (.+)")
HEADING = re.compile(r"^\d+\.\s+")
CLAUSE = re.compile(r"^\d+(?:\.\d+)+\s")
# A printed date without a zone is an Indian calendar date (docs/data-rules.md).
LOCAL = ZoneInfo("Asia/Kolkata")


class Doc(BaseModel):
    doc_id: str
    title: str
    version: str
    effective: date
    status: str
    filename: str
    sha256: str
    active: bool = False


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    document_title: str
    version: str
    effective: date
    section: str
    page: int
    text: str


def clean(text: str) -> str:
    text = text.replace("\u00ad", "")
    return " ".join(text.split())


def join_lines(lines, vocabulary):
    # PDFs use both discretionary soft hyphens and literal, meaningful hyphens.
    text = "\n".join(lines).replace("\u00ad\n", "").replace("\u00ad", "")
    def repair(match):
        left, right = match.groups()
        compound = f"{left}-{right}"
        if compound.casefold() in vocabulary or left.casefold() in {"semi", "non", "re", "de", "pre", "post"}:
            return compound
        return left + right
    text = re.sub(r"([A-Za-z]+)-\n([a-z]+)", repair, text)
    return clean(text)


@dataclass(frozen=True)
class Table:
    text: str


def windows(units, limit, overlap):
    """Prefer whole clauses, splitting oversized clauses with a bounded word overlap."""
    parts = []
    for unit in units:
        if isinstance(unit, Table):
            if parts and len((" ".join(parts) + " " + unit.text).split()) > limit:
                yield "\n".join(parts)
                parts = []
            yield "\n".join([*parts, unit.text])
            parts = []
            continue
        incoming = unit.split()
        words = " ".join(parts).split()
        if words and len(words) + len(incoming) > limit:
            yield "\n".join(parts)
            keep = min(overlap, max(0, limit - min(limit, len(incoming))))
            tail = []
            for part in reversed(parts):
                if not keep:
                    break
                tokens = part.split()
                if len(tokens) > keep:
                    tail.append("…" + " ".join(tokens[-keep:]))
                    break
                tail.append(part)
                keep -= len(tokens)
            parts = list(reversed(tail))
        while len(incoming) > limit:
            yield " ".join(incoming[:limit]) + "…"
            incoming = incoming[limit - overlap:]
            incoming[0] = "…" + incoming[0]
        parts.append(" ".join(incoming))
    if parts:
        yield "\n".join(parts)


def page_items(page):
    tables = page.find_tables().tables
    boxes = [pymupdf.Rect(table.bbox) for table in tables]
    items = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            rect = pymupdf.Rect(line["bbox"])
            center = (rect.tl + rect.br) / 2
            if any(center in box for box in boxes):
                continue
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                margin = rect.y1 < page.rect.height * .07 or rect.y0 > page.rect.height * .93
                items.append((rect.y0, rect.x0, text, margin, False))
    for table in tables:
        headers, *rows = table.extract()
        if not rows or not all(headers):
            raise ValueError("A table needs a complete header row for reliable extraction")
        labelled_rows = []
        for row in rows:
            fields = [f"{clean(h)}: {clean(value or '')}" for h, value in zip(headers, row, strict=True)]
            labelled_rows.append(" | ".join(fields))
        items.append((table.bbox[1], table.bbox[0], "\n".join(labelled_rows), False, True))
    return sorted(items)


def read(path: Path, raw: bytes | None = None):
    """Page items, and the edition identity from the printed title and identity line."""
    raw = path.read_bytes() if raw is None else raw
    try:
        with pymupdf.open(stream=raw, filetype="pdf") as pdf:
            if not pdf.is_pdf or pdf.needs_pass:
                raise ValueError(f"{path.name}: an unencrypted PDF is required")
            pages = [page_items(p) for p in pdf]
    except pymupdf.FileDataError as exc:
        raise ValueError(f"{path.name}: unreadable PDF") from exc
    if not pages:
        raise ValueError(f"{path.name}: empty PDF")
    first = [item[2] for item in pages[0]]
    matches = [(i, META.fullmatch(t)) for i, t in enumerate(first) if META.fullmatch(t)]
    if len(matches) != 1 or matches[0][0] == 0:
        raise ValueError(f"{path.name}: expected one controlled document identity line below its title")
    i, match = matches[0]
    doc_id, version, effective, status = match.groups()
    if not re.match(r"^(current|superseded|withdrawn)\b", status, re.I):
        raise ValueError(f"{path.name}: unrecognised publication status")
    doc = Doc(doc_id=doc_id, title=first[i-1], version=version, effective=effective, status=status,
              filename=path.name, sha256=hashlib.sha256(raw).hexdigest())
    return doc, pages


def template(text: str, doc: Doc) -> str:
    """A margin line with the document's own title, ID and every number masked. The same running header
    or footer then matches across pages and across documents ("Page 1" and "Page 2" match too)."""
    for value in (doc.title, doc.doc_id):
        text = text.replace(value, "\0")
    return re.sub(r"\d+", "#", " ".join(text.split()).casefold())


def boilerplate(read_docs) -> set[str]:
    """Margin line patterns that occur on more than one page of the corpus."""
    counts = Counter(pattern for doc, pages in read_docs for page in pages
                     for pattern in {template(t, doc) for _, _, t, margin, _ in page if margin})
    return {pattern for pattern, n in counts.items() if n > 1}


def parse(path: Path, settings: Settings, raw: bytes | None = None):
    """One PDF on its own: running headers and footers are detected only across its own pages."""
    doc, pages = read(path, raw)
    return build(doc, pages, boilerplate([(doc, pages)]), settings)


def build(doc: Doc, pages, repeated: set[str], settings: Settings):
    vocabulary = {word.casefold() for page in pages for _, _, text, _, _ in page
                  for word in re.findall(r"[A-Za-z]+-[A-Za-z]+", text)}
    section = "Introduction"
    chunks, review = [], []
    for page_no, items in enumerate(pages, 1):
        paragraphs = []
        lines = []
        groups = []
        for _, _, text, margin, table in items:
            if margin and template(text, doc) in repeated:
                continue
            if text == doc.title or META.fullmatch(text):
                continue
            heading = HEADING.match(text)
            if heading or CLAUSE.match(text) or table:
                if lines:
                    paragraphs.append(join_lines(lines, vocabulary))
                    lines = []
            if heading:
                if paragraphs:
                    groups.append((section, paragraphs))
                section, paragraphs = text, []
            elif table:
                paragraphs.append(Table(text))
            else:
                lines.append(text)
        if lines:
            paragraphs.append(join_lines(lines, vocabulary))
        if paragraphs:
            groups.append((section, paragraphs))
        if not groups:
            raise ValueError(f"{doc.filename}: page {page_no} has no extractable body")
        for heading, units in groups:
            review_units = [u.text.replace("\n", "\n\n") if isinstance(u, Table) else u for u in units]
            review.append(f"## Page {page_no} · {heading}\n\n" + "\n\n".join(review_units))
            # A/B arms (docs/knowledge.md): one chunk per section, or one per clause or table.
            batches = [[unit] for unit in units] if settings.knowledge_chunking == "clause" else [units]
            for batch in batches:
                for body in windows(batch, settings.knowledge_chunk_words, settings.knowledge_overlap_words):
                    digest = hashlib.sha256(f"{doc.sha256}|{page_no}|{heading}|{len(chunks)}|{body}".encode()).hexdigest()
                    chunks.append(Chunk(chunk_id="CK-"+digest[:24], doc_id=doc.doc_id, document_title=doc.title,
                                        version=doc.version, effective=doc.effective, section=heading, page=page_no,
                                        text=body))
    return doc, chunks, "\n\n".join(review)


def local_today(now: datetime | None = None) -> date:
    return (now or datetime.now(timezone.utc)).astimezone(LOCAL).date()


def version_key(version: str) -> tuple[int, ...]:
    numeric = tuple(int(v) for v in version.split("."))
    while len(numeric) > 1 and numeric[-1] == 0:
        numeric = numeric[:-1]
    return numeric


def live(docs, today: date) -> set[tuple[str, str]]:
    """Per document ID, the highest current edition already in effect on `today`."""
    latest = {}
    for doc in docs:
        if doc.status.lower().startswith("current") and doc.effective <= today:
            if doc.doc_id not in latest or version_key(doc.version) > version_key(latest[doc.doc_id].version):
                latest[doc.doc_id] = doc
    return {(d.doc_id, d.version) for d in latest.values()}


def indexable(docs, today: date) -> set[tuple[str, str]]:
    """Live editions plus later current editions that take effect after `today`.
    Indexing pending editions lets the query path switch on the effective date without a re-ingest."""
    now_live = live(docs, today)
    floor = {doc_id: version_key(version) for doc_id, version in now_live}
    return now_live | {(d.doc_id, d.version) for d in docs
                       if d.status.lower().startswith("current") and d.effective > today
                       and version_key(d.version) > floor.get(d.doc_id, ())}


def corpus(settings, directory=RAW, today=None, additions=None):
    today = today or local_today()
    additions = additions or {}
    paths = {p for p in directory.iterdir() if p.suffix.lower() == ".pdf" and p.is_file()}
    read_docs = [read(path, additions.get(path)) for path in sorted(paths | additions.keys())]
    if not read_docs:
        raise ValueError("No repository PDFs found")
    repeated = boilerplate(read_docs)
    entries = [build(doc, pages, repeated, settings) for doc, pages in read_docs]
    identities = set()
    for doc, _, _ in entries:
        identity = (doc.doc_id, version_key(doc.version))
        if identity in identities:
            raise ValueError(f"Ambiguous edition of {doc.doc_id} v{doc.version}")
        identities.add(identity)
    active = live([doc for doc, _, _ in entries], today)
    for doc, _, _ in entries:
        doc.active = (doc.doc_id, doc.version) in active
    return entries


def write_review(settings):
    entries = corpus(settings)
    REVIEW.mkdir(parents=True, exist_ok=True)
    chunks = []
    for doc, parts, body in entries:
        dest = REVIEW / (Path(doc.filename).stem + ".md")
        dest.write_text(f"# {doc.title}\n\n{doc.doc_id} · v{doc.version} · {doc.effective} · {doc.status}\n\n{body}\n", encoding="utf-8")
        if doc.active:
            chunks.extend(p.model_dump_json() for p in parts)
    (REVIEW / "chunks.jsonl").write_text("\n".join(chunks)+"\n", encoding="utf-8")
    (REVIEW / "manifest.json").write_text(json.dumps([d.model_dump(mode="json") for d, _, _ in entries], indent=2)+"\n", encoding="utf-8")
    print(f"{len(entries)} editions, {sum(d.active for d, _, _ in entries)} active, {len(chunks)} searchable chunks. {REVIEW}")


if __name__ == "__main__":
    write_review(Settings())
