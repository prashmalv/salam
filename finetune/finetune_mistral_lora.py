"""QLoRA fine-tuning of Mistral-7B on MSME chat data.

Runs on a single GPU (>= 16 GB, e.g. Azure A10 24 GB or A100) using 4-bit
quantization. Produces a lightweight LoRA adapter you can either:
  (a) serve directly with vLLM (--enable-lora), or
  (b) merge into the base weights (see merge_lora.py) for a standalone model.

Input: the chat-format JSONL produced by finetune/prepare_dataset.py, i.e. lines of
  {"messages": [{"role": "system"...}, {"role":"user"...}, {"role":"assistant"...}]}

Usage (on the GPU box):
  pip install -r finetune/requirements-finetune.txt
  huggingface-cli login        # Mistral-7B-Instruct-v0.3 is Apache-2.0, ungated
  python -m finetune.finetune_mistral_lora \
      --train finetune/datasets/train.jsonl \
      --val   finetune/datasets/val.jsonl \
      --out   finetune/adapters/mistral-msme
"""
from __future__ import annotations

import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--train", default="finetune/datasets/train.jsonl")
    ap.add_argument("--val", default="")
    ap.add_argument("--out", default="finetune/adapters/mistral-msme")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq", type=int, default=2048)
    args = ap.parse_args()

    # 4-bit quantization (QLoRA) — fits Mistral-7B on a 16-24 GB GPU.
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    # LoRA adapters on attention + MLP projections.
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    data_files = {"train": args.train}
    if args.val:
        data_files["validation"] = args.val
    ds = load_dataset("json", data_files=data_files)

    def to_text(example):
        # Render the chat messages with Mistral's official chat template.
        example["text"] = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        return example

    ds = ds.map(to_text, remove_columns=ds["train"].column_names)

    sft_config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if args.val else "no",
        bf16=True,
        max_seq_length=args.max_seq,
        packing=False,
        dataset_text_field="text",
        gradient_checkpointing=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation"),
        peft_config=peft_config,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"\n✅ LoRA adapter saved to {args.out}")
    print("Serve it with vLLM:  --enable-lora --lora-modules msme=" + args.out)
    print("Or merge to standalone weights:  python -m finetune.merge_lora "
          f"--adapter {args.out} --out finetune/merged/mistral-msme")


if __name__ == "__main__":
    main()
