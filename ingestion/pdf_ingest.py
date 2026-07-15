"""Ingest PDF documents (scheme booklets, notices, circulars, RTI responses).

Drop PDFs into data/raw/pdfs/ (or pass a directory to iter_pdf_documents).
Uses pdfplumber for better layout/table handling; falls back to pypdf.
"""
from __future__ import annotations

import glob
import os
from typing import Any, Dict, Iterator

from config.logging_config import get_logger

log = get_logger("msme-slm.ingest.pdf")

DEFAULT_PDF_DIR = os.path.join("data", "raw", "pdfs")


def _extract_text(path: str) -> str:
    text_parts = []
    try:
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                text_parts.append(page.extract_text() or "")
        return "\n".join(text_parts)
    except Exception as e:  # noqa: BLE001
        log.warning("pdfplumber failed on %s (%s); trying pypdf", path, e)

    try:
        from pypdf import PdfReader

        reader = PdfReader(path)
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception as e:  # noqa: BLE001
        log.error("Could not extract %s: %s", path, e)
        return ""


def iter_pdf_documents(pdf_dir: str = DEFAULT_PDF_DIR) -> Iterator[Dict[str, Any]]:
    paths = sorted(glob.glob(os.path.join(pdf_dir, "**", "*.pdf"), recursive=True))
    if not paths:
        log.warning("No PDFs found under %s", pdf_dir)
    for path in paths:
        log.info("Ingesting PDF: %s", path)
        text = _extract_text(path)
        if not text.strip():
            log.warning("Empty text (scanned PDF? enable OCR) — skipping %s", path)
            continue
        fname = os.path.basename(path)
        yield {
            "source_type": "pdf",
            "source_id": fname,
            "title": os.path.splitext(fname)[0],
            "content": text,
            "metadata": {"file": path},
        }
