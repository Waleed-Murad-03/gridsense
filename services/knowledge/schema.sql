-- Private tables of the knowledge service; no other service reads them.
-- Apply once per database after the shared contracts/tables.sql. Safe to rerun.
CREATE TABLE IF NOT EXISTS knowledge_index (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    index_version text NOT NULL,
    embedding_model text NOT NULL,
    manifest jsonb NOT NULL,
    indexed_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    chunk_id text PRIMARY KEY,
    doc_id text NOT NULL,
    version text NOT NULL,
    effective date NOT NULL,
    section text NOT NULL,
    page integer NOT NULL CHECK (page >= 1),
    body text NOT NULL,
    embedding real[] NOT NULL CHECK (cardinality(embedding) = 768)
);
