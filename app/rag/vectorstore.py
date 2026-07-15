"""pgvector-backed vector store on Azure Database for PostgreSQL.

Schema (see scripts/init_db.sql):
    id          BIGSERIAL PK
    source_type TEXT      -- 'database' | 'pdf' | 'web'
    source_id   TEXT      -- table.pk, filename, or URL
    title       TEXT
    content     TEXT
    metadata    JSONB
    embedding   VECTOR(<EMBED_DIM>)
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from config.settings import settings


def _connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.pg_conninfo)
    register_vector(conn)
    return conn


def upsert_chunks(rows: Iterable[Dict[str, Any]]) -> int:
    """Insert chunk rows. Each row: source_type, source_id, title, content,
    metadata (dict), embedding (list[float]).

    Uses ON CONFLICT on (source_type, source_id, chunk_index) to make
    re-ingestion idempotent.
    """
    rows = list(rows)
    if not rows:
        return 0
    table = settings.vector_table
    sql = f"""
        INSERT INTO {table}
            (source_type, source_id, chunk_index, title, content, metadata, embedding)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (source_type, source_id, chunk_index)
        DO UPDATE SET title = EXCLUDED.title,
                      content = EXCLUDED.content,
                      metadata = EXCLUDED.metadata,
                      embedding = EXCLUDED.embedding,
                      updated_at = now();
    """
    with _connect() as conn, conn.cursor() as cur:
        for r in rows:
            cur.execute(
                sql,
                (
                    r["source_type"],
                    r["source_id"],
                    r.get("chunk_index", 0),
                    r.get("title", ""),
                    r["content"],
                    Jsonb(r.get("metadata", {})),
                    r["embedding"],
                ),
            )
        conn.commit()
    return len(rows)


def similarity_search(
    query_embedding: List[float],
    top_k: Optional[int] = None,
    source_types: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Return top_k most similar chunks using cosine distance (<=>).

    similarity = 1 - cosine_distance, so higher is better.
    """
    top_k = top_k or settings.top_k
    table = settings.vector_table

    # Build params in the exact order the placeholders appear in the SQL:
    #   1) SELECT  ... 1 - (embedding <=> %s)
    #   2) WHERE   source_type = ANY(%s)   (optional)
    #   3) ORDER BY embedding <=> %s
    #   4) LIMIT %s
    where = ""
    exec_params: List[Any] = [query_embedding]
    if source_types:
        where = "WHERE source_type = ANY(%s)"
        exec_params.append(source_types)
    exec_params.extend([query_embedding, top_k])

    sql = f"""
        SELECT source_type, source_id, title, content, metadata,
               1 - (embedding <=> %s) AS similarity
        FROM {table}
        {where}
        ORDER BY embedding <=> %s
        LIMIT %s;
    """

    with _connect() as conn, conn.cursor() as cur:
        cur.execute(sql, exec_params)
        cols = [c.name for c in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def count() -> int:
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM {settings.vector_table};")
        return cur.fetchone()[0]
