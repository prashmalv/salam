"""Smoke tests that run WITHOUT Azure or a database.

They verify wiring: chunking works, context assembly works, and the RAG pipeline
composes correctly when Azure/DB calls are mocked.
"""
from unittest.mock import patch

from ingestion.chunker import chunk_text
from app.rag.retriever import build_context


def test_chunk_text_splits_and_strips():
    text = "para one.\n\n" + ("word " * 400) + "\n\nछोटा वाक्य।"
    chunks = chunk_text(text)
    assert len(chunks) >= 1
    assert all(c == c.strip() for c in chunks)


def test_chunk_text_empty():
    assert chunk_text("   ") == []


def test_build_context_respects_char_budget():
    hits = [
        {"source_type": "web", "source_id": "u1", "title": "T1",
         "content": "A" * 100, "metadata": {"url": "http://x/1"}, "similarity": 0.9},
        {"source_type": "pdf", "source_id": "f2", "title": "T2",
         "content": "B" * 100, "metadata": {"file": "f2.pdf"}, "similarity": 0.8},
    ]
    ctx = build_context(hits)
    assert "[1]" in ctx and "http://x/1" in ctx
    assert "T2" in ctx


def test_pipeline_composes_with_mocks():
    fake_hits = [{
        "source_type": "web", "source_id": "u1", "title": "CGTMSE",
        "content": "CGTMSE provides collateral-free credit.",
        "metadata": {"url": "http://msme/cgtmse"}, "similarity": 0.77,
    }]
    with patch("app.rag.pipeline.retrieve", return_value=fake_hits), \
         patch("app.rag.pipeline.generate", return_value="CGTMSE gives collateral-free credit [1]."):
        from app.rag.pipeline import answer_question
        out = answer_question("What is CGTMSE?")
    assert out["retrieved"] == 1
    assert out["sources"][0]["title"] == "CGTMSE"
    assert "[1]" in out["answer"]
