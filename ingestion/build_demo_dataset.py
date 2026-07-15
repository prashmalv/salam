"""Regenerate/expand the demo knowledge base by crawling public MSME sites.

This reuses the same polite crawler as production ingestion, but instead of
embedding into pgvector it writes plain text documents to
data/demo/msme_knowledge.json so the offline demo (TF-IDF) can serve them.

Usage:
    # crawl the seed list configured in ingestion/web_crawler.py (SEED_URLS)
    python -m ingestion.build_demo_dataset

    # or pass specific public pages:
    python -m ingestion.build_demo_dataset \
        --urls https://udyamregistration.gov.in/ https://zed.msme.gov.in/ \
        --max-pages 40

Only crawl public, authorised domains. Review the output JSON before using it in
any showcase — auto-extracted text can include navigation boilerplate.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import date
from typing import Any, Dict, List

from config.logging_config import get_logger
from ingestion.web_crawler import crawl

log = get_logger("msme-slm.build-demo")

OUT_PATH = os.path.join("data", "demo", "msme_knowledge.json")
MAX_CHARS = 1500  # keep each demo doc compact for readable extractive answers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", nargs="*", default=None, help="Seed URLs to crawl")
    ap.add_argument("--max-pages", type=int, default=40)
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--append", action="store_true",
                    help="Append to existing dataset instead of overwriting")
    args = ap.parse_args()

    docs: List[Dict[str, Any]] = []
    if args.append and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            docs = json.load(f).get("documents", [])

    seen_ids = {d["id"] for d in docs}
    for i, doc in enumerate(crawl(seeds=args.urls, max_pages=args.max_pages)):
        content = (doc["content"] or "").strip().replace("\n\n\n", "\n\n")
        if len(content) < 120:
            continue
        doc_id = f"web-{abs(hash(doc['source_id'])) % (10**8)}"
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)
        docs.append(
            {
                "id": doc_id,
                "title": doc.get("title", "")[:160],
                "category": "web",
                "language": "hi" if any("ऀ" <= c <= "ॿ" for c in content[:400]) else "en",
                "source": doc["metadata"].get("url", doc["source_id"]),
                "content": content[:MAX_CHARS],
            }
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    payload = {
        "_meta": {
            "description": "Demo knowledge base for MSME-SLM (crawled public MSME content).",
            "generated": date.today().isoformat(),
            "note": "Auto-generated. Review before showcase use.",
        },
        "documents": docs,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    log.info("Wrote %d documents -> %s", len(docs), args.out)


if __name__ == "__main__":
    main()
