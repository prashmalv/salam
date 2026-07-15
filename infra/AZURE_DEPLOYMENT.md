# Deploying MSME-SLM on Azure

This guide takes you from zero to a running, secured RAG assistant inside your own
Azure tenant. Nothing goes to third-party APIs — all inference runs through
**Azure OpenAI in your subscription**, and your data stays in your resources.

> Two paths below: **A) Quick console/CLI path** (fastest to a working demo) and
> **B) IaC path** using the provided `main.bicep` (repeatable, review-friendly for
> government change control). Do A once to understand the pieces, then use B for
> real environments.

---

## 0. Prerequisites

- An Azure subscription with **Azure OpenAI access approved** (apply via the Azure
  OpenAI request form if not already enabled for your tenant).
- `az` CLI installed and logged in: `az login`
- Docker installed (to build the API image).
- Decide a region that offers the models you need (e.g. `eastus`, `swedencentral`).

Set some shell variables:

```bash
RG=msme-slm-rg
LOC=eastus
PREFIX=msmeslm
az group create -n $RG -l $LOC
```

---

## Path A — Console/CLI (quickest)

### A1. Create Azure OpenAI + deploy models
```bash
az cognitiveservices account create \
  -n ${PREFIX}-openai -g $RG -l $LOC --kind OpenAI --sku S0 \
  --custom-domain ${PREFIX}-openai

# Chat model (generation)
az cognitiveservices account deployment create -g $RG -n ${PREFIX}-openai \
  --deployment-name gpt-4o-mini \
  --model-name gpt-4o-mini --model-version 2024-07-18 \
  --model-format OpenAI --sku-name GlobalStandard --sku-capacity 20

# Embedding model (retrieval)
az cognitiveservices account deployment create -g $RG -n ${PREFIX}-openai \
  --deployment-name text-embedding-3-large \
  --model-name text-embedding-3-large --model-version 1 \
  --model-format OpenAI --sku-name Standard --sku-capacity 50
```

### A2. Create PostgreSQL Flexible Server + enable pgvector
```bash
az postgres flexible-server create \
  -g $RG -n ${PREFIX}-pg -l $LOC \
  --admin-user msme_admin --admin-password '<STRONG-PASSWORD>' \
  --sku-name Standard_D2ds_v5 --tier GeneralPurpose \
  --version 16 --storage-size 32 --database-name msme_vectors

# Allow the vector extension, then restart
az postgres flexible-server parameter set \
  -g $RG -s ${PREFIX}-pg --name azure.extensions --value VECTOR
az postgres flexible-server restart -g $RG -n ${PREFIX}-pg
```

Then create the schema (from your machine, with psql):
```bash
PGPASSWORD='<STRONG-PASSWORD>' psql \
  "host=${PREFIX}-pg.postgres.database.azure.com port=5432 dbname=msme_vectors user=msme_admin sslmode=require" \
  -f scripts/init_db.sql
```

### A3. Build & push the API image
```bash
az acr create -g $RG -n ${PREFIX}acr --sku Standard --admin-enabled true
az acr build -r ${PREFIX}acr -t msme-slm:latest .
```

### A4. Deploy the API as a Container App
```bash
az containerapp env create -g $RG -n ${PREFIX}-cae -l $LOC

az containerapp create -g $RG -n ${PREFIX}-api \
  --environment ${PREFIX}-cae \
  --image ${PREFIX}acr.azurecr.io/msme-slm:latest \
  --registry-server ${PREFIX}acr.azurecr.io \
  --system-assigned \
  --ingress external --target-port 8000 \
  --min-replicas 1 --max-replicas 3 \
  --env-vars \
    AZURE_OPENAI_ENDPOINT=https://${PREFIX}-openai.openai.azure.com/ \
    USE_MANAGED_IDENTITY=true \
    AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4o-mini \
    AZURE_OPENAI_EMBED_DEPLOYMENT=text-embedding-3-large \
    EMBED_DIM=3072 \
    PGVECTOR_HOST=${PREFIX}-pg.postgres.database.azure.com \
    PGVECTOR_DB=msme_vectors \
    PGVECTOR_USER=msme_admin \
    PGVECTOR_PASSWORD='<STRONG-PASSWORD>' \
    PGVECTOR_SSLMODE=require
```

### A5. Grant the app permission to call Azure OpenAI (Managed Identity)
No keys in the app — assign a role to its identity instead:
```bash
APP_PRINCIPAL=$(az containerapp show -g $RG -n ${PREFIX}-api \
  --query identity.principalId -o tsv)
OPENAI_ID=$(az cognitiveservices account show -g $RG -n ${PREFIX}-openai \
  --query id -o tsv)

az role assignment create --assignee $APP_PRINCIPAL \
  --role "Cognitive Services OpenAI User" --scope $OPENAI_ID
```

### A6. Test
```bash
API_URL=$(az containerapp show -g $RG -n ${PREFIX}-api \
  --query properties.configuration.ingress.fqdn -o tsv)
curl https://$API_URL/health
curl -X POST https://$API_URL/chat -H 'Content-Type: application/json' \
  -d '{"question":"CGTMSE योजना की पात्रता क्या है?"}'
```
(Answers will be sparse until you run ingestion — see below.)

---

## Path B — Infrastructure as Code (Bicep)

```bash
az deployment group create -g $RG \
  --template-file infra/main.bicep \
  --parameters namePrefix=$PREFIX \
               pgAdminPassword='<STRONG-PASSWORD>' \
               containerImage=${PREFIX}acr.azurecr.io/msme-slm:latest
```
After deploy: run `scripts/init_db.sql` against the new Postgres (A2), and assign
the `Cognitive Services OpenAI User` role to the app identity (A5).

---

## Running ingestion (loading your data into the index)

Ingestion is a **batch job**, separate from the always-on API. Run it wherever it
can reach both your source MSME databases and Azure OpenAI.

Locally / from a jump box:
```bash
cp .env.example .env    # fill in real values
pip install -r requirements.txt
# databases + PDFs + websites
python -m ingestion.run_ingest --sources db pdf web
```

On Azure, run it as a **Container Apps Job** on a schedule (recommended, keeps the
index fresh nightly):
```bash
az containerapp job create -g $RG -n ${PREFIX}-ingest \
  --environment ${PREFIX}-cae \
  --image ${PREFIX}acr.azurecr.io/msme-slm:latest \
  --trigger-type Schedule --cron-expression "0 1 * * *" \
  --replica-timeout 3600 \
  --system-assigned \
  --command "python" "-m" "ingestion.run_ingest" "--sources" "db" "pdf" "web" \
  --env-vars <same env vars as the API, plus SRC_PG_DSN / SRC_MYSQL_DSN>
```
Grant this job the same `Cognitive Services OpenAI User` role (A5).

---

## Hardening checklist for a government production deployment

Do these before going live with real citizen/department data:

- **Network isolation:** Put Azure OpenAI and PostgreSQL behind **Private
  Endpoints**; set `publicNetworkAccess=Disabled`. Integrate the Container App
  environment with your **VNet**. Remove all public firewall rules on Postgres.
- **Secrets:** Store the DB password and any source DSNs in **Azure Key Vault**;
  reference them from the Container App. Prefer Managed Identity everywhere (the
  app already supports `USE_MANAGED_IDENTITY=true` for Azure OpenAI).
- **Access control:** Put the API behind **Entra ID auth** (Container Apps
  built-in auth / APIM) so only authorized MSME staff can call `/chat`.
- **Data residency:** Choose an India region if required (e.g. `centralindia`) and
  confirm the needed models are available there; otherwise pick the nearest
  compliant region.
- **Audit & monitoring:** Log Analytics is wired up; add alerts on errors and
  latency. Log questions/answers to an audit store if policy requires.
- **Content safety:** Azure OpenAI content filters are on by default; tune levels
  with your compliance team.
- **PII handling:** Be deliberate about which DB columns you ingest — avoid
  putting sensitive personal data into the vector index unless necessary and
  access-controlled.
- **Backups & HA:** Enable Postgres high availability and geo-redundant backups
  for production.

---

## Cost notes
- Azure OpenAI is billed per token (embeddings are cheap; chat is the main cost).
- PostgreSQL Flexible Server and Container Apps are the fixed monthly baseline.
- Embeddings are computed once per chunk at ingestion (cached in pgvector), so
  ongoing cost is dominated by chat generation, not retrieval.
```
