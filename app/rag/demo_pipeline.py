"""Offline demo pipeline: answer from the local knowledge base without any LLM.

It retrieves the most relevant curated passages and returns them as a grounded,
cited answer. This is EXTRACTIVE (it quotes official passages) — deliberately so:
for a showcase it never hallucinates, and it needs no Azure/GPU. When you flip
DEMO_MODE=false, app.rag.pipeline.answer_question (real Azure RAG) is used instead.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from app.rag.local_retriever import load_index
from config.settings import settings

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def _is_hindi(text: str) -> bool:
    return bool(_DEVANAGARI.search(text))


def _localize(hits: List, docs: List[Dict[str, Any]], hindi: bool) -> List:
    """Keep TF-IDF topic relevance, but swap each hit for the same-topic document
    in the query's language when one exists (so a Hindi query gets Hindi text
    about the *right* topic, not the wrong topic in Hindi)."""
    target = "hi" if hindi else "en"
    by_cat_lang = {(d.get("category"), d.get("language")): d for d in docs}
    out = []
    seen_cats = set()
    for doc, score in hits:
        cat = doc.get("category")
        if doc.get("language") != target:
            swap = by_cat_lang.get((cat, target))
            if swap is not None:
                doc = swap
        if cat in seen_cats:
            continue
        seen_cats.add(cat)
        out.append((doc, score))
    return out


def answer_question_demo(
    question: str, top_k: int | None = None, source_types: List[str] | None = None
) -> Dict[str, Any]:
    top_k = top_k or settings.top_k
    index = load_index(settings.demo_data_path)
    hits = index.search(question, top_k=max(6, top_k))
    hindi = _is_hindi(question)
    hits = _localize(hits, index.docs, hindi)

    if not hits:
        msg = (
            "मुझे इस विषय पर जानकारी नहीं मिली। कृपया आधिकारिक MSME पोर्टल देखें।"
            if hindi else
            "I couldn't find information on this in the knowledge base. "
            "Please check the official MSME portal."
        )
        return {"answer": msg, "sources": [], "retrieved": 0}

    # Use the top passage as the core answer; add a second if it's a close match.
    top_doc, top_score = hits[0]
    parts = [top_doc["content"]]
    used = [hits[0]]
    if len(hits) > 1 and hits[1][1] >= top_score * 0.6:
        parts.append(hits[1][0]["content"])
        used.append(hits[1])

    intro = ("आधिकारिक MSME स्रोतों के अनुसार:\n\n" if hindi
             else "Based on official MSME sources:\n\n")
    footer = ("\n\nकृपया कार्रवाई से पहले आधिकारिक अधिसूचना सत्यापित करें।"
              if hindi else
              "\n\nPlease verify with the official notification before acting.")
    # Add bracket citations matching the sources list order.
    body = "\n\n".join(f"{p} [{i+1}]" for i, p in enumerate(parts))
    answer = intro + body + footer

    sources = []
    for i, (doc, score) in enumerate(used, 1):
        sources.append(
            {
                "n": str(i),
                "title": doc.get("title", ""),
                "type": doc.get("category", "web"),
                "reference": doc.get("source", ""),
                "similarity": round(float(score), 3),
            }
        )
    return {"answer": answer, "sources": sources, "retrieved": len(used)}
