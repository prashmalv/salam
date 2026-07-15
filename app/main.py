"""FastAPI service exposing the MSME-SLM RAG assistant.

Endpoints:
    GET  /health   -> liveness + vector count
    POST /chat     -> ask a question, get a grounded, cited answer
"""
from __future__ import annotations

import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.rag.pipeline import answer_question
from config.logging_config import get_logger
from config.settings import settings

log = get_logger("msme-slm.api")

app = FastAPI(
    title="MSME Department SLM Assistant",
    description="Retrieval-Augmented assistant over MSME databases, documents and portals.",
    version="1.0.0",
)

_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, examples=["What is the eligibility for the CGTMSE scheme?"])
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    source_types: Optional[List[str]] = Field(
        default=None,
        description="Filter to any of: 'database', 'pdf', 'web'.",
    )


class Source(BaseModel):
    n: str
    title: str
    type: str
    reference: str
    similarity: float


class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    retrieved: int


@app.get("/health")
def health():
    if settings.demo_mode:
        from app.rag.local_retriever import load_index

        try:
            idx = load_index(settings.demo_data_path)
            return {"status": "ok", "mode": "demo", "indexed_chunks": len(idx.docs)}
        except Exception as e:  # noqa: BLE001
            return {"status": "degraded", "mode": "demo", "detail": str(e)}

    from app.rag.vectorstore import count

    try:
        n = count()
        return {"status": "ok", "mode": "production", "indexed_chunks": n}
    except Exception as e:  # noqa: BLE001
        log.warning("Health check DB error: %s", e)
        return {"status": "degraded", "mode": "production", "detail": "vector store unreachable"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        if settings.demo_mode:
            # Offline showcase: local retrieval over the curated MSME dataset.
            from app.rag.demo_pipeline import answer_question_demo

            return answer_question_demo(
                req.question, top_k=req.top_k, source_types=req.source_types
            )
        # Production: real Azure OpenAI + pgvector RAG.
        return answer_question(
            req.question, top_k=req.top_k, source_types=req.source_types
        )
    except Exception as e:  # noqa: BLE001
        log.exception("chat failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/", include_in_schema=False)
def home():
    """Serve the chat web UI."""
    index = os.path.join(_STATIC_DIR, "index.html")
    if os.path.exists(index):
        return FileResponse(index)
    raise HTTPException(status_code=404, detail="UI not found")


# Mount any additional static assets (css/js/images) under /static
if os.path.isdir(_STATIC_DIR):
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
