"""Exact retrieval for the small, version-filtered corpus."""
import math
import re
from collections import Counter

from .corpus import Chunk

TOKEN = re.compile(r"[^\W_]+(?:[.-][^\W_]+)*", re.UNICODE)


def terms(text):
    return TOKEN.findall(text.casefold())


def title(c):
    return f"{c.doc_id} {c.document_title} v{c.version} · {c.section}"


def bm25(question, chunks, k1, b):
    query = set(terms(question))
    counts = {c.chunk_id: Counter(terms(f"{title(c)} {c.text}")) for c in chunks}
    if not counts:
        return []
    avg = sum(row.total() for row in counts.values()) / len(counts)
    df = Counter(t for row in counts.values() for t in row if t in query)
    scores = {}
    for key, row in counts.items():
        score = 0
        for t in query.intersection(row):
            idf = math.log1p((len(counts) - df[t] + .5) / (df[t] + .5))
            score += idf * row[t] * (k1 + 1) / (row[t] + k1 * (1 - b + b * row.total() / avg))
        if score:
            scores[key] = score
    return sorted(scores, key=lambda key: (-scores[key], key))[:5]


def cosine(a, b):
    dot = sum(x*y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b)))


def fuse(*rankings):
    scores = Counter()
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (60 + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


def distinct(candidates: list[Chunk]):
    # Prefer the highest ranked source. Drop a passage only if its complete
    # clauses are already represented in this section of this edition.
    represented, results = {}, []
    for chunk in candidates:
        key = (chunk.doc_id, chunk.version, chunk.section)
        clauses = {" ".join(line.casefold().split()).rstrip(".") for line in chunk.text.splitlines()}
        seen = represented.setdefault(key, set())
        if not clauses.issubset(seen):
            seen.update(clauses)
            results.append(chunk)
    return results
