-- ============================================================
--  pgvector schema for the MSME-SLM vector store
--  Run once against the Azure Database for PostgreSQL instance.
--  On Azure, enable the extension via: az postgres flexible-server
--  parameter set  --name azure.extensions --value VECTOR  (then this CREATE works)
-- ============================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- NOTE: the VECTOR dimension MUST equal your embedding model's output size.
--   text-embedding-3-large -> 3072   (EMBED_DIM=3072)
--   text-embedding-3-small -> 1536   (EMBED_DIM=1536)
--   BAAI/bge-m3 (self-hosted)   -> 1024   (EMBED_DIM=1024)
-- If you switch embedding models, you must recreate this table with the new
-- dimension and re-run ingestion (old vectors are not convertible).
-- A ready-to-use 1024-dim variant is provided in scripts/init_db_bge_m3.sql.
CREATE TABLE IF NOT EXISTS msme_chunks (
    id           BIGSERIAL PRIMARY KEY,
    source_type  TEXT        NOT NULL,          -- 'database' | 'pdf' | 'web'
    source_id    TEXT        NOT NULL,          -- table.pk | filename | url
    chunk_index  INTEGER     NOT NULL DEFAULT 0,
    title        TEXT,
    content      TEXT        NOT NULL,
    metadata     JSONB       NOT NULL DEFAULT '{}'::jsonb,
    embedding    VECTOR(3072) NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source_type, source_id, chunk_index)
);

-- Approximate-nearest-neighbour index for cosine distance.
-- HNSW gives good recall/latency for read-heavy assistants.
CREATE INDEX IF NOT EXISTS idx_msme_chunks_embedding
    ON msme_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_msme_chunks_source
    ON msme_chunks (source_type);
