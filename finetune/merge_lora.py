"""Merge a trained LoRA adapter into the base Mistral weights.

Produces a standalone model directory you can serve with vLLM without --enable-lora
(simpler ops, slightly faster). Requires enough disk/RAM to hold the 7B model.

Usage (GPU box):
    python -m finetune.merge_lora \
        --base mistralai/Mistral-7B-Instruct-v0.3 \
        --adapter finetune/adapters/mistral-msme \
        --out finetune/merged/mistral-msme
"""
from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print("Loading base model (fp16)...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.float16, device_map="cpu"
    )
    print("Applying adapter...")
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()

    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
    print(f"✅ Merged model saved to {args.out}")


if __name__ == "__main__":
    main()
