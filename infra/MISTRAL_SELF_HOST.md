# Self-hosting the MSME-SLM on Mistral-7B (Azure)

This is the **fully on-premise / data-sovereign** deployment: an actual open
7-billion-parameter model (Mistral-7B) running inside your own Azure VNet. Nothing
— not a single token — leaves the department network. This is what makes the
claim *"we built a 7B-parameter SLM"* truthful (see `docs/POSITIONING.md`).

The application is model-agnostic, so moving from Azure OpenAI to Mistral is a
**config change**, not a rewrite. Ingestion, pgvector, retrieval, the API and the
web UI are all unchanged.

```
                 ┌──────────────── your Azure VNet ─────────────────┐
   Web UI  ──►   │  API (Container App / VM)                        │
                 │        │  chat  ──► vLLM  : Mistral-7B  (GPU VM)  │
                 │        │  embed ──► TEI   : bge-m3      (GPU VM)  │
                 │        └─ retrieve ──► PostgreSQL + pgvector      │
                 └──────────────────────────────────────────────────┘
             No public egress. Private Endpoints + NSG only.
```

Why Mistral-7B: Apache-2.0 licence (no gating, commercial/government use OK),
strong quality for its size, ~14 GB in bf16 so it fits one mid-range GPU, and it's
first-class in vLLM. (Llama-3-8B or Phi-3 would drop in the same way.)

---

## Part 0 — What you'll stand up

Two moving parts beyond the app you already have:

1. **A GPU VM** running two OpenAI-compatible servers:
   - **vLLM** serving Mistral-7B for chat/generation (port 8000).
   - **HF Text-Embeddings-Inference (TEI)** serving `BAAI/bge-m3` for embeddings
     (port 8080) — multilingual, covers English + Hindi, 1024 dimensions.
2. **The same app**, with `LLM_PROVIDER=vllm` and `EMBEDDINGS_PROVIDER=tei`.

> Why a self-hosted embedding model too? For true "no data leaves" you must not
> call Azure OpenAI for embeddings either. bge-m3 is an excellent multilingual
> choice and runs comfortably next to Mistral on the same GPU.

---

## Part 1 — Pick and create the GPU VM

### GPU sizing
| Azure VM family | GPU | VRAM | Fits Mistral-7B? | Notes |
|-----------------|-----|------|------------------|-------|
| `Standard_NV36ads_A10_v5` | 1× A10 | 24 GB | ✅ bf16 + bge-m3 together | Best value for a single-model deployment |
| `Standard_NC24ads_A100_v4` | 1× A100 | 80 GB | ✅ lots of headroom | Higher throughput / concurrency |
| `Standard_NC4as_T4_v3` | 1× T4 | 16 GB | ⚠️ only with 4-bit/AWQ quant | Cheapest; use a quantized model |

Start with **A10 (NV/NC A10 v5)** unless you expect heavy concurrent load.

> GPU quota: new subscriptions often have 0 GPU cores. Request quota first:
> Azure Portal → *Quotas* → search the VM family → *Request increase*.

### Create it
```bash
RG=msme-slm-rg
LOC=eastus                     # or centralindia if data residency requires
VM=msme-gpu

az vm create -g $RG -n $VM -l $LOC \
  --image Ubuntu2204 \
  --size Standard_NV36ads_A10_v5 \
  --admin-username azureuser --generate-ssh-keys \
  --public-ip-address "" \                # no public IP — private only
  --vnet-name msme-vnet --subnet compute  # attach to your VNet
```
(If you don't have a VNet yet, create one, or drop `--vnet-name/--subnet` for a
quick test — but production must be VNet-only.)

### Install NVIDIA driver + container toolkit (on the VM)
```bash
ssh azureuser@<vm-private-ip>

# NVIDIA driver
sudo apt-get update && sudo apt-get install -y ubuntu-drivers-common
sudo ubuntu-drivers install
sudo reboot        # reconnect after reboot, verify:
nvidia-smi

# Docker + NVIDIA container toolkit
curl -fsSL https://get.docker.com | sh
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker

# sanity check GPU is visible inside containers
sudo docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
```

---

## Part 2 — Serve Mistral-7B (vLLM) + bge-m3 (TEI)

Copy `infra/vllm/docker-compose.gpu.yml` to the VM and start it:
```bash
# optional; Mistral-7B-Instruct-v0.3 is ungated so a token is usually not needed
export HF_TOKEN=hf_xxxxx
sudo docker compose -f docker-compose.gpu.yml up -d
sudo docker compose -f docker-compose.gpu.yml logs -f vllm   # wait for "Application startup complete"
```

First run downloads the model (~14 GB) into a cached volume. Then test both:
```bash
# chat (Mistral via vLLM)
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistralai/Mistral-7B-Instruct-v0.3",
  "messages": [{"role":"user","content":"Say hello in Hindi."}]
}'

# embeddings (bge-m3 via TEI)
curl http://localhost:8080/v1/embeddings -H 'Content-Type: application/json' -d '{
  "model": "BAAI/bge-m3", "input": "उद्यम पंजीकरण"
}' | head -c 200
```

---

## Part 3 — Point the app at Mistral

In the app's `.env`:
```ini
DEMO_MODE=false

LLM_PROVIDER=vllm
VLLM_BASE_URL=http://<gpu-vm-private-ip>:8000/v1
VLLM_CHAT_MODEL=mistralai/Mistral-7B-Instruct-v0.3

EMBEDDINGS_PROVIDER=tei
TEI_BASE_URL=http://<gpu-vm-private-ip>:8080/v1
OPEN_EMBED_MODEL=BAAI/bge-m3
EMBED_DIM=1024
```

Because bge-m3 is 1024-dim (not 3072), **recreate the vector table** with the
matching dimension, then re-ingest:
```bash
psql "host=<pg-host> dbname=msme_vectors user=msme_admin sslmode=require" \
     -f scripts/init_db_bge_m3.sql
python -m ingestion.run_ingest --sources db pdf web
```

Start the API and test — chat and embeddings now run entirely on your GPU VM:
```bash
uvicorn app.main:app --port 8000
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"question":"CGTMSE की पात्रता क्या है?"}'
```

---

## Part 4 — (Optional but recommended) Fine-tune Mistral on MSME data → shape C

This adapts Mistral's tone/lexicon to the department. Do it after RAG works and
you have a few hundred officer-approved Q&A pairs. Full steps in
`finetune/README.md`; in short, on the GPU box:
```bash
pip install -r finetune/requirements-finetune.txt
python -m finetune.prepare_dataset --input finetune/datasets/qa.csv --val-split 0.1
python -m finetune.finetune_mistral_lora \
    --train finetune/datasets/train.jsonl --val finetune/datasets/val.jsonl \
    --out finetune/adapters/mistral-msme
```
Then serve the adapter with vLLM (`--enable-lora --lora-modules msme=/adapters/mistral-msme`)
or merge it (`finetune/merge_lora.py`) and point `VLLM_CHAT_MODEL` at the merged path.
QLoRA (4-bit) trains on a single 24 GB A10; a few hundred to a few thousand
examples typically train in under an hour.

---

## Part 5 — Security hardening (government production)

- **No public IPs.** GPU VM, Postgres and the API all sit in the VNet; access the
  API through Private Endpoint / internal load balancer only.
- **NSG rules:** allow the API subnet to reach the GPU VM on 8000/8080 only; deny
  everything else. No inbound from the internet to the GPU VM.
- **Auth on the model servers:** run vLLM with `--api-key <secret>` and set
  `VLLM_API_KEY`; put the secret in Key Vault. (TEI similarly behind the NSG.)
- **API auth:** front `/chat` with Entra ID (Container Apps auth / APIM) so only
  authorised MSME staff can query.
- **Data residency:** deploy in an India region (e.g. `centralindia`) if required.
- **Model provenance:** pin exact model versions; keep a copy of weights in your
  own storage so you don't depend on external download at deploy time.
- **Audit:** log every question/answer + retrieved sources to an internal store.

---

## Part 6 — Sizing, cost & performance notes

- **Throughput:** vLLM batches requests continuously; one A10 comfortably serves
  a departmental workload. Scale by adding GPU VMs behind a load balancer.
- **Latency:** expect a few hundred ms to a couple of seconds per answer depending
  on output length and concurrency — far cheaper per query than a hosted 70B model.
- **Cost:** a single GPU VM is a fixed monthly cost (no per-token billing). To cut
  cost further, use a **quantized** model (AWQ/GPTQ) so it fits a cheaper T4:
  `--model TheBloke/Mistral-7B-Instruct-v0.2-AWQ --quantization awq`.
- **Keep the app + Postgres on cheap CPU compute;** only the model servers need
  the GPU.

---

## Quick reference — provider switch

| Setting | Azure OpenAI (shape A) | Self-hosted Mistral (shape B/C) |
|---------|------------------------|----------------------------------|
| `LLM_PROVIDER` | `azure` | `vllm` |
| `EMBEDDINGS_PROVIDER` | `azure` | `tei` |
| `EMBED_DIM` | 3072 (3-large) | 1024 (bge-m3) |
| Vector schema | `scripts/init_db.sql` | `scripts/init_db_bge_m3.sql` |
| "N-B parameter SLM" claim | ❌ | ✅ |
