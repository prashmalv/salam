"""Backward-compatible shim.

Historically this module exposed `get_client()`. The provider-aware clients now
live in `llm_client.py`. Kept so older imports keep working.
"""
from __future__ import annotations

from app.rag.llm_client import get_chat_client


def get_client():
    """Deprecated: use llm_client.get_chat_client / get_embed_client."""
    return get_chat_client()
