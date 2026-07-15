"""Ingest rows from source MSME databases (PostgreSQL / MySQL).

Configure WHICH tables/columns to pull in `INGEST_QUERIES` below. Each query
must return a `source_id` (stable unique key) and a `content` column; any other
columns are stored as metadata.

This uses SQLAlchemy so the same code works for Postgres and MySQL.
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List

from sqlalchemy import create_engine, text

from config.logging_config import get_logger
from config.settings import settings

log = get_logger("msme-slm.ingest.db")

# ------------------------------------------------------------------
#  EDIT THIS: define what to pull from your MSME databases.
#  Keep each query returning at least: source_id, title, content.
#  Compose `content` as human-readable text so the model reads it well.
# ------------------------------------------------------------------
INGEST_QUERIES: List[Dict[str, str]] = [
    {
        "name": "schemes",
        "dsn_key": "src_pg_dsn",          # 'src_pg_dsn' or 'src_mysql_dsn'
        "sql": """
            SELECT
                s.scheme_id::text                              AS source_id,
                s.scheme_name                                  AS title,
                'Scheme: ' || s.scheme_name || E'\n' ||
                'Eligibility: ' || COALESCE(s.eligibility,'-') || E'\n' ||
                'Benefit: ' || COALESCE(s.benefit,'-') || E'\n' ||
                'Description: ' || COALESCE(s.description,'-') AS content,
                s.status                                       AS status,
                s.updated_at::text                             AS record_updated
            FROM schemes s
        """,
    },
    # Example second source (application statuses). Uncomment & adapt:
    # {
    #     "name": "applications",
    #     "dsn_key": "src_mysql_dsn",
    #     "sql": "SELECT app_no AS source_id, applicant_name AS title, "
    #            "CONCAT('Application ', app_no, ' by ', applicant_name, "
    #            "' for ', scheme_name, ' is ', status) AS content, status "
    #            "FROM applications",
    # },
]


def _engine(dsn_key: str):
    dsn = getattr(settings, dsn_key, "")
    if not dsn:
        raise ValueError(f"No DSN configured for '{dsn_key}' in .env")
    return create_engine(dsn, pool_pre_ping=True)


def iter_db_documents() -> Iterator[Dict[str, Any]]:
    """Yield {source_type, source_id, title, content, metadata} per DB row."""
    for q in INGEST_QUERIES:
        try:
            engine = _engine(q["dsn_key"])
        except ValueError as e:
            log.warning("Skipping query '%s': %s", q["name"], e)
            continue
        log.info("Ingesting DB query: %s", q["name"])
        with engine.connect() as conn:
            result = conn.execute(text(q["sql"]))
            cols = result.keys()
            for row in result:
                rec = dict(zip(cols, row))
                content = rec.pop("content", "") or ""
                source_id = str(rec.pop("source_id", ""))
                title = rec.pop("title", "") or ""
                if not content.strip():
                    continue
                yield {
                    "source_type": "database",
                    "source_id": f"{q['name']}:{source_id}",
                    "title": title,
                    "content": content,
                    "metadata": {"query": q["name"], **{k: str(v) for k, v in rec.items()}},
                }
