"""Embedding generation via Azure OpenAI, with batching + retries."""
from __future__ import annotations

from typing import List

from tenacity import retry, stop_after_attempt, wait_exponential

from app.rag.llm_client import embed_model_name, get_embed_client

_BATCH = 64  # embeddings endpoints accept many inputs per call; keep batches modest.


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=30))
def _embed_batch(texts: List[str]) -> List[List[float]]:
    client = get_embed_client()
    resp = client.embeddings.create(
        model=embed_model_name(),
        input=texts,
    )
    return [d.embedding for d in resp.data]


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of strings, returning one vector per input (order preserved)."""
    if not texts:
        return []
    out: List[List[float]] = []
    for i in range(0, len(texts), _BATCH):
        out.extend(_embed_batch(texts[i : i + _BATCH]))
    return out


def embed_query(text: str) -> List[float]:
    return _embed_batch([text])[0]
