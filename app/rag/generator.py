"""Answer generation grounded on retrieved context (bilingual EN/HI)."""
from __future__ import annotations

from typing import Any, Dict, List

from tenacity import retry, stop_after_attempt, wait_exponential

from app.rag.llm_client import chat_model_name, get_chat_client

SYSTEM_PROMPT = """You are the MSME Department Assistant, an official-information helper for
the Ministry of Micro, Small and Medium Enterprises. You answer questions from
staff and applicants about schemes, registrations, application statuses, policies,
circulars and procedures.

RULES:
1. Answer ONLY from the provided CONTEXT. If the context does not contain the
   answer, say clearly that you don't have that information and suggest the
   relevant office/portal. Never invent scheme names, dates, amounts or eligibility.
2. Cite the sources you used with their bracket numbers, e.g. [1], [2].
3. Reply in the SAME language as the user's question. Support both English and
   Hindi (Devanagari), including Hinglish. Keep official terms accurate.
4. Be concise and precise. Use short paragraphs or a short list when it helps.
5. For legal/financial specifics (eligibility, subsidy amounts, deadlines),
   quote the source figure exactly and add: "Please verify with the official
   notification before acting."
"""

USER_TEMPLATE = """CONTEXT:
{context}

QUESTION:
{question}

Answer using only the context above, cite sources with [n], and reply in the
question's language."""


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=20))
def generate(question: str, context: str) -> str:
    client = get_chat_client()
    resp = client.chat.completions.create(
        model=chat_model_name(),
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(context=context or "(no context found)", question=question)},
        ],
    )
    return resp.choices[0].message.content or ""


def format_sources(hits: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out = []
    for i, h in enumerate(hits, 1):
        meta = h.get("metadata") or {}
        out.append(
            {
                "n": str(i),
                "title": h.get("title") or h.get("source_id", ""),
                "type": h["source_type"],
                "reference": meta.get("url") or meta.get("file") or h.get("source_id", ""),
                "similarity": round(float(h["similarity"]), 3),
            }
        )
    return out
