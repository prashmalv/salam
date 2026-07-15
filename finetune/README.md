# Fine-tuning the MSME-SLM

Fine-tuning is **optional** and layered on top of RAG. RAG handles changing facts
(application statuses, new schemes); fine-tuning teaches the model the department's
**voice, formatting, bilingual EN/HI style, and citation habits**.

Do this only after RAG is working and you have collected good examples.

## When it's worth it
- The base model's tone doesn't match official government phrasing.
- Heavy Hindi/Hinglish code-switching that the base model handles inconsistently.
- You want shorter, more standardized answer formats.

## When it's NOT worth it
- You just need more/better facts → improve ingestion & retrieval instead.
- You have < ~200 clean examples → collect more first.

## Workflow (Azure OpenAI path — matches your hosting)

1. **Collect data.** Export historical, human-approved Q&A into a CSV with columns
   `question,answer` (optionally `context,language`). Good sources: past RTI
   responses, help-desk transcripts, FAQ booklets, officer-reviewed answers.

2. **Build the dataset:**
   ```bash
   python -m finetune.prepare_dataset --input finetune/datasets/qa.csv --val-split 0.1
   ```

3. **Run the job** on a fine-tunable base (check current list in Azure OpenAI Studio;
   `gpt-4o-mini` is a common, cost-effective choice):
   ```bash
   python -m finetune.finetune_azure --base gpt-4o-mini-2024-07-18 \
       --train finetune/datasets/train.jsonl --val finetune/datasets/val.jsonl
   ```

4. **Deploy** the resulting fine-tuned model in Azure OpenAI Studio, then point the
   app at it:
   ```
   AZURE_OPENAI_CHAT_DEPLOYMENT=<your-finetuned-deployment-name>
   ```

5. **Evaluate** before rollout — compare fine-tuned vs base on a held-out set of
   real questions (accuracy, tone, hallucination rate). Only promote if it wins.

## Self-hosted Mistral-7B path (QLoRA) — this is your "we built an SLM" story

This is the fully on-premise option. You fine-tune the open Mistral-7B on MSME data
with QLoRA and serve it with vLLM inside your VNet. See
`infra/MISTRAL_SELF_HOST.md` for the full deployment guide; the fine-tuning steps:

1. **Build the dataset** (same as above):
   ```bash
   python -m finetune.prepare_dataset --input finetune/datasets/qa.csv --val-split 0.1
   ```

2. **Train the LoRA adapter** on the GPU box:
   ```bash
   pip install -r finetune/requirements-finetune.txt
   python -m finetune.finetune_mistral_lora \
       --train finetune/datasets/train.jsonl \
       --val   finetune/datasets/val.jsonl \
       --out   finetune/adapters/mistral-msme
   ```

3. **Serve it** — either load the adapter in vLLM (`--enable-lora`) or merge first:
   ```bash
   python -m finetune.merge_lora --adapter finetune/adapters/mistral-msme \
       --out finetune/merged/mistral-msme
   ```

4. **Point the app at it** (`.env`):
   ```
   LLM_PROVIDER=vllm
   VLLM_BASE_URL=http://vllm:8000/v1
   VLLM_CHAT_MODEL=mistralai/Mistral-7B-Instruct-v0.3   # or your merged path
   ```

The RAG code is model-agnostic: switching providers is a config change only —
ingestion, pgvector, retrieval and the web UI are unchanged.
```
