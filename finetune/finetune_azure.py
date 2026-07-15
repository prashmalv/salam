"""Run an Azure OpenAI fine-tuning job from prepared JSONL files.

Steps performed:
    1. Upload train (+ optional val) files.
    2. Create a fine-tuning job on a fine-tunable base (e.g. gpt-4o-mini).
    3. Poll until complete and print the resulting model name.

After it finishes, create a *deployment* of the fine-tuned model in Azure OpenAI
Studio, then set AZURE_OPENAI_CHAT_DEPLOYMENT to that deployment name.

Usage:
    python -m finetune.finetune_azure --base gpt-4o-mini-2024-07-18 \
        --train finetune/datasets/train.jsonl --val finetune/datasets/val.jsonl
"""
from __future__ import annotations

import argparse
import time

from app.rag.azure_client import get_client


def _upload(client, path: str):
    with open(path, "rb") as f:
        return client.files.create(file=f, purpose="fine-tune")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Fine-tunable base model, e.g. gpt-4o-mini-2024-07-18")
    ap.add_argument("--train", default="finetune/datasets/train.jsonl")
    ap.add_argument("--val", default="")
    args = ap.parse_args()

    client = get_client()

    print(f"Uploading training file {args.train} ...")
    train_file = _upload(client, args.train)
    val_file = _upload(client, args.val) if args.val else None

    print("Creating fine-tuning job ...")
    job = client.fine_tuning.jobs.create(
        model=args.base,
        training_file=train_file.id,
        validation_file=val_file.id if val_file else None,
    )
    print(f"Job created: {job.id}")

    # Poll
    terminal = {"succeeded", "failed", "cancelled"}
    while True:
        job = client.fine_tuning.jobs.retrieve(job.id)
        print(f"  status: {job.status}")
        if job.status in terminal:
            break
        time.sleep(30)

    if job.status == "succeeded":
        print("\n✅ Fine-tuning complete.")
        print(f"Fine-tuned model: {job.fine_tuned_model}")
        print("Next: deploy this model in Azure OpenAI Studio, then set "
              "AZURE_OPENAI_CHAT_DEPLOYMENT to the deployment name.")
    else:
        print(f"\n❌ Job ended with status: {job.status}")


if __name__ == "__main__":
    main()
