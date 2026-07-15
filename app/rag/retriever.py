"""Retrieval: embed the query, search pgvector, filter by threshold."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.rag.embeddings import embed_query
from app.rag.vectorstore import similarity_search
from config.settings import settings


def retrieve(
    query: str,
    top_k: Optional[int] = None,
    source_types: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    q_emb = embed_query(query)
    hits = similarity_search(q_emb, top_k=top_k, source_types=source_types)
    # Drop weak matches so the model isn't fed irrelevant context.
    return [h for h in hits if h["similarity"] >= settings.min_similarity]


def build_context(hits: List[Dict[str, Any]]) -> str:
    """Assemble retrieved chunks into a numbered, citable context block."""
    parts: List[str] = []
    used = 0
    for i, h in enumerate(hits, 1):
        meta = h.get("metadata") or {}
        cite = meta.get("url") or meta.get("file") or h.get("source_id", "")
        block = (
            f"[{i}] Source: {h.get('title') or cite} ({h['source_type']})\n"
            f"Reference: {cite}\n"
            f"{h['content']}\n"
        )
        if used + len(block) > settings.max_context_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n---\n".join(parts)
