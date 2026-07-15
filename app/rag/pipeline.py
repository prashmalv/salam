"""End-to-end RAG orchestration: query -> retrieve -> generate."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.rag.generator import format_sources, generate
from app.rag.retriever import build_context, retrieve


def answer_question(
    question: str,
    top_k: Optional[int] = None,
    source_types: Optional[List[str]] = None,
) -> Dict[str, Any]:
    hits = retrieve(question, top_k=top_k, source_types=source_types)
    context = build_context(hits)
    answer = generate(question, context)
    return {
        "answer": answer,
        "sources": format_sources(hits),
        "retrieved": len(hits),
    }
