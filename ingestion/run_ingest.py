"""Orchestrate ingestion: pull documents -> chunk -> embed -> store in pgvector.

Usage:
    python -m ingestion.run_ingest --sources db pdf web
    python -m ingestion.run_ingest --sources pdf --pdf-dir data/raw/pdfs
    python -m ingestion.run_ingest --sources web           # uses SEED_URLS

Run this on a schedule (e.g. nightly) to keep the index fresh — the store is
idempotent (ON CONFLICT upsert), so re-running is safe.
"""
from __future__ import annotations

import argparse
from typing import Any, Dict, Iterator, List

from app.rag.embeddings import embed_texts
from app.rag.vectorstore import count, upsert_chunks
from config.logging_config import get_logger
from ingestion.chunker import chunk_text

log = get_logger("msme-slm.ingest")

_EMBED_BATCH = 128  # chunks embedded + written per batch


def _gather(sources: List[str], pdf_dir: str) -> Iterator[Dict[str, Any]]:
    if "db" in sources:
        from ingestion.db_connector import iter_db_documents

        yield from iter_db_documents()
    if "pdf" in sources:
        from ingestion.pdf_ingest import iter_pdf_documents

        yield from iter_pdf_documents(pdf_dir)
    if "web" in sources:
        from ingestion.web_crawler import crawl

        yield from crawl()


def _to_chunk_rows(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for idx, chunk in enumerate(chunk_text(doc["content"])):
        rows.append(
            {
                "source_type": doc["source_type"],
                "source_id": doc["source_id"],
                "chunk_index": idx,
                "title": doc.get("title", ""),
                "content": chunk,
                "metadata": doc.get("metadata", {}),
            }
        )
    return rows


def _flush(batch: List[Dict[str, Any]]) -> int:
    if not batch:
        return 0
    vectors = embed_texts([r["content"] for r in batch])
    for r, v in zip(batch, vectors):
        r["embedding"] = v
    return upsert_chunks(batch)


def main() -> None:
    parser = argparse.ArgumentParser(description="MSME-SLM ingestion")
    parser.add_argument(
        "--sources", nargs="+", default=["db", "pdf", "web"],
        choices=["db", "pdf", "web"],
    )
    parser.add_argument("--pdf-dir", default="data/raw/pdfs")
    args = parser.parse_args()

    log.info("Starting ingestion for sources: %s", args.sources)
    total_written = 0
    batch: List[Dict[str, Any]] = []

    for doc in _gather(args.sources, args.pdf_dir):
        batch.extend(_to_chunk_rows(doc))
        while len(batch) >= _EMBED_BATCH:
            total_written += _flush(batch[:_EMBED_BATCH])
            batch = batch[_EMBED_BATCH:]
            log.info("Written so far: %d chunks", total_written)

    total_written += _flush(batch)
    log.info("Ingestion complete. Wrote %d chunks this run. Index total: %d",
             total_written, count())


if __name__ == "__main__":
    main()
