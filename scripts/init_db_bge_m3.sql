-- ============================================================
--  pgvector schema for the MSME-SLM vector store — bge-m3 variant
--  Use this when EMBEDDINGS_PROVIDER=tei with OPEN_EMBED_MODEL=BAAI/bge-m3
--  (1024-dimensional embeddings). Set EMBED_DIM=1024 in .env to match.
-- ============================================================

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS msme_chunks (
    id           BIGSERIAL PRIMARY KEY,
    source_type  TEXT        NOT NULL,          -- 'database' | 'pdf' | 'web'
    source_id    TEXT        NOT NULL,          -- table.pk | filename | url
    chunk_index  INTEGER     NOT NULL DEFAULT 0,
    title        TEXT,
    content      TEXT        NOT NULL,
    metadata     JSONB       NOT NULL DEFAULT '{}'::jsonb,
    embedding    VECTOR(1024) NOT NULL,          -- bge-m3 = 1024 dims
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source_type, source_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_msme_chunks_embedding
    ON msme_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_msme_chunks_source
    ON msme_chunks (source_type);
