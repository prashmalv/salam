"""Text chunking shared by all ingestion sources."""
from __future__ import annotations

from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
    separators=["\n\n", "\n", ". ", "। ", " ", ""],  # includes Hindi danda
)


def chunk_text(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    return [c.strip() for c in _splitter.split_text(text) if c.strip()]
