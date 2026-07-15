"""Build an Azure OpenAI fine-tuning dataset (chat JSONL) from historical Q&A.

Fine-tuning teaches the model the MSME department's *tone, format and lexicon*
(official phrasing, bilingual EN/HI style, citation habits). It does NOT replace
RAG — keep RAG for facts that change. Only fine-tune once you have a few hundred
high-quality examples.

INPUT: a CSV with columns: question, answer  (optionally: language, context)
OUTPUT: train.jsonl + val.jsonl in finetune/datasets/, in the chat format:
    {"messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
    ]}

Usage:
    python -m finetune.prepare_dataset --input finetune/datasets/qa.csv --val-split 0.1
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List

import pandas as pd

from app.rag.generator import SYSTEM_PROMPT

OUT_DIR = os.path.join("finetune", "datasets")


def _example(row: Dict[str, str]) -> Dict:
    user = row["question"].strip()
    # If you captured the retrieved context used at answer time, include it so the
    # fine-tuned model learns to answer grounded on context (recommended).
    ctx = str(row.get("context", "")).strip()
    if ctx and ctx.lower() != "nan":
        user = f"CONTEXT:\n{ctx}\n\nQUESTION:\n{user}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": row["answer"].strip()},
        ]
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with question,answer[,context,language]")
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.input).dropna(subset=["question", "answer"])
    examples: List[Dict] = [_example(r) for _, r in df.iterrows()]
    random.Random(args.seed).shuffle(examples)

    n_val = max(1, int(len(examples) * args.val_split)) if len(examples) > 10 else 0
    val, train = examples[:n_val], examples[n_val:]

    os.makedirs(OUT_DIR, exist_ok=True)
    train_path = os.path.join(OUT_DIR, "train.jsonl")
    with open(train_path, "w", encoding="utf-8") as f:
        for ex in train:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Wrote {len(train)} training examples -> {train_path}")

    if val:
        val_path = os.path.join(OUT_DIR, "val.jsonl")
        with open(val_path, "w", encoding="utf-8") as f:
            for ex in val:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"Wrote {len(val)} validation examples -> {val_path}")


if __name__ == "__main__":
    main()
