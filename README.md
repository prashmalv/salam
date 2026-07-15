# MSME Department SLM Assistant

A secure, department-only AI assistant for the Ministry of MSME. It answers
questions about schemes, registrations, application statuses, policies and
circulars — grounded on **your own databases, documents and portals** using
Retrieval-Augmented Generation (RAG), with an optional fine-tuning layer for tone
and bilingual (English + Hindi) style.

All inference runs through **Azure OpenAI inside your own tenant**. No data is sent
to third-party APIs, and your content is not used to train any external model.

## Architecture

```
[PostgreSQL/MySQL]  [PDFs/notices]  [MSME websites]
        │                │                │
        └──────── ingestion (chunk + embed) ────────┐
                                                     ▼
                                        [pgvector on Azure PostgreSQL]
                                                     │
                        user question ──► retrieve top-k context
                                                     │
                                        Azure OpenAI (chat) ──► grounded, cited answer
```

## Why RAG (and why fine-tuning is optional)
- **RAG** handles facts that change daily (application statuses, new schemes). The
  index is refreshed by re-running ingestion — no retraining needed.
- **Fine-tuning** only teaches *style/tone/lexicon*. Add it later, once RAG works
  and you have good example data. See `finetune/README.md`.

## Project layout
```
config/         settings + logging (single source of truth)
app/
  main.py       FastAPI service: /health, /chat
  rag/          azure_client, embeddings, vectorstore, retriever, generator, pipeline
ingestion/
  db_connector  pull rows from PostgreSQL/MySQL  (EDIT the queries here)
  pdf_ingest    extract text from PDFs (data/raw/pdfs/)
  web_crawler   polite same-domain crawler       (EDIT SEED_URLS here)
  chunker       shared text splitter (EN + HI aware)
  run_ingest    orchestrator: gather -> chunk -> embed -> pgvector
finetune/       Azure OpenAI fine-tuning: dataset prep + job runner (optional)
scripts/init_db.sql   pgvector schema
infra/          main.bicep (IaC) + AZURE_DEPLOYMENT.md (step-by-step)
tests/          smoke tests (no cloud needed)
```

## Demo mode (zero setup — for showcases)

The project ships with `DEMO_MODE=true` by default. In this mode `/chat` answers
from a curated, sourced MSME knowledge base (`data/demo/msme_knowledge.json`)
using a built-in, dependency-free retriever — **no Azure, no database, no GPU
needed**. Perfect for an initial showcase of the web UI.

```bash
pip install -r requirements.txt
uvicorn app.main:app --port 8000      # open http://localhost:8000/
```

Try: "What is CGTMSE eligibility?", "उद्यम पंजीकरण कैसे करें?",
"PMEGP subsidy kitni milti hai?". Every answer is grounded and cites its source.

To expand the demo data by crawling public MSME sites:
```bash
python -m ingestion.build_demo_dataset --urls https://zed.msme.gov.in/ --max-pages 40
```

Set `DEMO_MODE=false` in `.env` to switch to the real Azure OpenAI + pgvector RAG.

For how to position/market this as an "SLM" (honestly), see `docs/POSITIONING.md`.

## Quick start (local)

1. **Configure**
   ```bash
   cp .env.example .env      # fill in Azure OpenAI + Postgres values
   ```

2. **Run the vector DB + API locally**
   ```bash
   docker compose up --build
   # Chat web UI at  http://localhost:8000/
   # API docs at     http://localhost:8000/docs
   ```
   (For local dev the compose file runs a `pgvector/pgvector` container and
   applies `scripts/init_db.sql` automatically.)

3. **Point ingestion at your data**
   - Edit `ingestion/db_connector.py` → `INGEST_QUERIES` for your tables.
   - Put PDFs in `data/raw/pdfs/`.
   - Edit `ingestion/web_crawler.py` → `SEED_URLS` for portals to crawl.

4. **Ingest**
   ```bash
   pip install -r requirements.txt
   python -m ingestion.run_ingest --sources db pdf web
   ```

5. **Ask**
   ```bash
   curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
     -d '{"question":"What is the eligibility for CGTMSE?"}'
   ```

## Deploy to Azure
- **Hosted model path (Azure OpenAI):** see **`infra/AZURE_DEPLOYMENT.md`** —
  Azure OpenAI, PostgreSQL + pgvector, Container Apps, Managed Identity, scheduled
  ingestion, hardening checklist.
- **Self-hosted Mistral-7B path (true on-prem SLM):** see
  **`infra/MISTRAL_SELF_HOST.md`** — GPU VM, vLLM + bge-m3 serving, provider
  switch, QLoRA fine-tuning, security. This is what lets you truthfully say
  "a self-hosted 7B-parameter SLM".

Switching between the two is a config change only (`LLM_PROVIDER`,
`EMBEDDINGS_PROVIDER`) — the pipeline, UI and API are identical.

## What you must customize before real use
1. `ingestion/db_connector.py` — the SQL for YOUR MSME tables.
2. `ingestion/web_crawler.py` — the portals you're authorized to crawl.
3. `app/rag/generator.py` — `SYSTEM_PROMPT` if you want different behavior/tone.
4. `.env` — all endpoints, deployment names, and credentials.
5. Security hardening (Private Endpoints, Key Vault, Entra ID auth) — see the
   deployment guide's checklist.

## Testing
```bash
pip install -r requirements.txt
pytest -q            # smoke tests run without Azure or a database
```

## Notes on your original guide
Your RAG + fine-tuning plan was sound. Two adjustments made here:
- RAG is the primary system; fine-tuning is optional and layered on top.
- "Zero data leaves" is achieved via Azure OpenAI **in your tenant** + VNet
  isolation, rather than a self-hosted open model. The code is model-agnostic, so
  you can later swap in a self-hosted Llama-3/Mistral (served by vLLM) if policy
  requires — only the three files in `app/rag/` that talk to the model change.
```
