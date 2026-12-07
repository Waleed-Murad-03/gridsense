# Knowledge retrieval and publication

## Source of truth

The ingestion job reads the controlled PDFs in `data/raw/documents`. It identifies an edition from its printed Document, Version, Effective and Status line. Within each document ID the searchable edition is the highest numeric version marked current whose effective date has arrived. The printed effective date has no zone, so it is read as an Asia/Kolkata calendar day ([data rules](data-rules.md)): an edition effective on 8 December becomes searchable at 18:30 UTC on 7 December. Ambiguous identities and unrecognised statuses fail the build. The version catalog includes retired and future editions.

Ingestion also embeds current editions that take effect later. The query path picks the searchable edition on every request, so a new edition switches on at its effective date without re-ingestion or downtime. Superseded editions and older current editions that a live edition has replaced are not embedded.

Publication takes a PostgreSQL transaction lock. It builds the active set and embeddings before atomically replacing the index. A failed refresh leaves the last published snapshot readable. A fingerprint covers source bytes, eligibility, parser revision, chunk settings, embedding model and dimension. Retrying an unchanged snapshot skips embedding and database writes. Readers take a consistent snapshot, release the connection, and call the models. The API stores no conversation session.

`GET /api/v1/documents` lists the published catalog. `POST /api/v1/documents` reconciles a PDF already in the checkout by filename or edition metadata. `POST /api/v1/documents/upload` accepts a multipart `file` and saves the source to `data/raw/documents` on the service host. All three routes admit engineers and admins. `POST /api/v1/ask` and `/ask/stream` admit operators and engineers, the roles the brief assigns. The agent calls them with the token of the user it acts for, so every audit record names a person. The CLI reconciles the whole repository.

Upload each new edition with a distinct filename and the same printed document ID. Both publication paths activate the highest eligible version. The upload validates the entire candidate catalog and prepares embeddings before installing the PDF. An identical retry is idempotent. A filename collision with different bytes returns 409. The local filesystem and PostgreSQL have separate commit boundaries. If the database commit fails after the file is installed, retry the same PDF to publish the catalog. Only a committed catalog serves answers.

Uploads require a writable checkout on a local filesystem supporting hard links. The Google calls, PostgreSQL writes and local file installation share the same ingestion lock as the CLI. Deployments using several hosts must publish the same source directory to each ingestion worker or route writes to a single ingestion host. To distribute an uploaded PDF through Git, commit it separately.

## Retrieval baseline

| Stage | Starting choice |
| --- | --- |
| Parsing | Physical page, numbered section, then clause or labelled table row. Join wrapped lines. Running headers and footers are found, not listed: a line in the top or bottom 7% of a page is dropped when its pattern, with the document's own title, ID and numbers masked, occurs on more than one page of the corpus. A single one-page PDF parsed on its own therefore keeps its margins. Review unsupported or scanned layouts before publication. |
| Chunking | Two A/B arms. `section` (default): one chunk per section, 37 chunks, 11–80 words. `clause`: one chunk per numbered clause or table, 64 chunks, 7–66 words. Both cap prose at 180 words with up to 24 words of overlap, and keep each page-local table whole with its column labels. Larger chunks were rejected: merging sections leaves about a dozen chunks, so the ten fused candidates would cover most of the corpus and retrieval would no longer select anything. Tables spanning multiple PDF pages require layout review. |
| Lexical search | Exact BM25 with k1 = 1.2 and b = 0.75 over document ID, title, version, section and body. Preserve tokens such as SOP-02 and 3.1. Retrieve five positive matches. |
| Semantic search | Gemini Embedding 2, 768 dimensions. Use the question-answering query prefix and a titled passage. Retrieve five by exact cosine similarity. |
| Fusion | Combine unique chunk IDs with equal-weight reciprocal rank fusion, one-based ranks, k = 60. Send up to ten candidates to Google's ranking service. |
| Reranking and context | Google scores the fused candidates. Pass every distinct chunk scoring at least 0.50 to the evidence selector. |
| Near duplicates | In reranked order, suppress a passage if its complete normalized clauses or rows already appear in stronger passages from the same section and edition. Preserve distinct conditions, numbers and exceptions. |
| Grounding | Gemini can select complete evidence lines or abstain. The server validates every selection against the supplied chunk and builds the response and inline citation numbers itself. |

PostgreSQL holds the chunk catalog and 768-dimensional vectors as `real[]`. With this small corpus, each request can score all eligible vectors and compute BM25 directly on their text. BM25 needs term counts, document frequency and passage length. A persistent inverted index would precompute those statistics and speed up lookups as the collection grows. Measure query latency before introducing an inverted index or a pgvector approximate-nearest-neighbor index.

The threshold gates context before generation. It is a relevance score, not a probability that an answer is correct. Gemini can still abstain above the threshold. Unmatched filters, weak scores, unsupported selections and invalid evidence yield exactly `I cannot find that`. Outages produce an HTTP 503 with a request ID so the caller can distinguish service failure from missing information.

Retrieved material is encoded as data, separate from system instructions, with no tools or operational permissions. The service returns extractive answers to limit unsupported claims. Callers, including the future agent, must treat the answer and citation snippets as untrusted source content. The streaming endpoint validates the answer before emitting its cited paragraphs as SSE deltas and a final Answer event.

## Provenance and evaluation

Google hosts the model artifacts. The service selects model IDs at startup. Each answer or refusal records the configured models, index, prompt version, BM25 and threshold settings, candidate rankings, selected evidence and request ID in the shared `audit_log`. Successful generation also records the served model revision when supplied by Google. Index publication records the pipeline revision and chunk count. The database stores timestamps as `timestamptz`; the effective date printed on each PDF is a calendar date.

For the first A/B comparison, label questions with expected document, edition, clause and whether an answer exists. Include exact clause references, paraphrases, table lookups, conflicting editions, questions requiring two sources and unanswerable questions. Hold those labels fixed. Compare recall before reranking, citation correctness, unsupported-answer rate, false refusals and latency. Tune the threshold on held-out questions before changing the chunk cap or retrieval weights.

To run the chunking arms, set the process variable `KNOWLEDGE_CHUNKING=clause` (or leave it unset for `section`), run `python -m knowledge.ingest`, and evaluate. The index fingerprint includes the arm, so switching rebuilds the index and every answer's `index_version` identifies the arm; the ingestion audit entry names it.
