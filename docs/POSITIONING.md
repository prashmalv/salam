# Positioning the MSME-SLM — how to describe & market it (honestly)

This document helps you describe the product convincingly **and truthfully**. In a
government/PSU context, overstated technical claims (e.g. "we trained a 7-billion
parameter model from scratch") create audit and reputational risk. The good news:
a well-built domain SLM has plenty of genuinely impressive, defensible features —
you don't need to exaggerate.

---

## 1. First, decide what you are actually shipping

There are three honest product shapes. Pick one and describe *that*.

| Shape | What it is | Can you say "N-billion-parameter SLM"? |
|-------|-----------|----------------------------------------|
| **A. RAG on a hosted model** (current default: Azure OpenAI + retrieval) | A domain assistant that grounds a hosted model on your data | **No.** You didn't build the model. Say "domain-specialised assistant powered by an enterprise LLM, grounded on MSME data." |
| **B. RAG on a self-hosted open SLM** (Phi-3-mini 3.8B / Mistral-7B / Llama-3-8B, served by vLLM in your VNet) | You deploy and run an actual small language model on your infrastructure | **Yes — truthfully.** "A 3.8B / 7B / 8B-parameter SLM, self-hosted in the department's private cloud." |
| **C. Fine-tuned self-hosted SLM** (B + LoRA/QLoRA on MSME data) | You additionally adapt the open SLM's weights to MSME tone/lexicon | **Yes, and stronger.** "A domain-tuned N-billion-parameter SLM, fine-tuned on MSME corpora." |

> **To legitimately market "we built an SLM with X billion parameters," you must be
> on shape B or C.** The codebase is model-agnostic, so moving from A to B/C only
> changes the three files in `app/rag/` that talk to the model — everything else
> (ingestion, retrieval, UI, API) stays identical. See `finetune/README.md`.

### Recommended honest headline for each shape
- **A:** "MSME AI Assistant — an enterprise-grade, data-sovereign assistant that
  answers from official MSME databases, documents and portals, with citations."
- **B:** "MSME-SLM — a compact 7B-parameter Small Language Model, self-hosted
  inside the department's cloud, grounded on official MSME data. No data leaves
  the department network."
- **C:** "MSME-SLM — a domain-tuned 7B-parameter model, fine-tuned on MSME
  notices, policies and RTI responses, fully on-premise."

---

## 2. The feature story (works for all shapes)

Frame features around **outcomes the department cares about**, then back each with
the underlying capability.

1. **Domain-specialised, not generic.** Trained/grounded specifically on MSME
   schemes, circulars, Udyam data and portals — answers use the department's own
   terminology, not generic internet knowledge.
2. **Grounded & citable (no hallucinations by design).** Every answer is retrieved
   from source documents and shows its citations `[1][2]`, so officers can verify.
   *Capability:* Retrieval-Augmented Generation over a vector index.
3. **Data sovereignty / zero third-party leakage.** All processing stays inside the
   department's own Azure tenant / private cloud; no data goes to public AI APIs.
   *Capability (B/C):* self-hosted open model; *(A):* Azure OpenAI in-tenant, data
   not used to train any external model.
4. **Bilingual — English + Hindi (extensible to more Indian languages).** Handles
   Devanagari and code-switching (Hinglish).
5. **Always current.** Facts that change daily (application status, new schemes)
   are refreshed by re-indexing — no model retraining needed. Nightly ingestion
   keeps answers up to date.
6. **Small footprint / low cost (B/C).** A 4B-8B model runs on a single enterprise
   GPU — a fraction of the cost, latency and energy of a 70B+ model, which matters
   for on-prem government deployment.
7. **Governed & auditable.** Content filters, access control (Entra ID), full
   question/answer audit logs, and role-scoped data access.
8. **Multi-source.** One assistant over structured databases + PDF notices +
   crawled portals, unified.

---

## 3. What to publish on a "spec sheet" (and how to measure it)

Marketing lands when it has **numbers**. Here's a spec-sheet template — fill each
row from your own measurements, don't guess.

| Spec | Where the number comes from |
|------|------------------------------|
| Model & parameters | The base model you deploy (e.g. "Phi-3-mini, 3.8B params"). Only fill if shape B/C. |
| Context window | Base model's max context (e.g. 8K/128K tokens). |
| Languages supported | Test coverage (start: English, Hindi). |
| Knowledge sources indexed | Count from `/health` → `indexed_chunks`, plus # of DBs, PDFs, portals. |
| Retrieval accuracy (Top-k hit rate) | Build a 50-100 question test set with known correct sources; measure how often the right source is in top-k. |
| Answer faithfulness / hallucination rate | Human-rate a sample of answers: % fully supported by cited sources. |
| Median / p95 response latency | Measure end-to-end on your infra. |
| Data freshness | Ingestion cadence (e.g. "updated nightly"). |
| Cost per 1,000 queries | Azure billing (A) or GPU amortised cost (B/C). |
| Deployment | "On-prem / in-tenant, VNet-isolated, no public egress." |
| Availability | Uptime target once in production. |

> Create this test set early — it's both your **quality gate** and your **marketing
> evidence**. `tests/` is the place to grow it.

---

## 4. Positioning statements you can reuse

**One-liner (elevator):**
> "An MSME-specialised AI assistant that answers officers' and applicants'
> questions from the department's own data — accurately, bilingually, and with
> every answer backed by an official source — without any data leaving the
> department's network."

**For leadership / approvals (emphasise governance):**
> "Unlike public chatbots, MSME-SLM runs entirely within the department's secure
> cloud, cites official sources for every answer, and is auditable end-to-end —
> giving citizens faster, consistent, verifiable information while keeping
> government data confidential."

**For a demo audience (emphasise experience):**
> "Ask it anything about MSME schemes, registration or application status — in
> English or Hindi — and get an instant, sourced answer, just like ChatGPT, but
> trained on the department's own knowledge."

**Differentiator vs. a plain LLM/ChatGPT:**
> "A generic model guesses from the public internet and can't see your data.
> MSME-SLM answers only from official MSME sources, shows its citations, stays
> current daily, and never sends your data to a third party."

---

## 5. Claims to avoid (compliance guardrails)

- ❌ "We trained our own model from scratch" — unless you literally pre-trained one
  (you almost certainly won't; fine-tuning ≠ training from scratch).
- ❌ Stating a parameter count while on shape A (hosted API). Parameters describe
  *your* model; on A the model isn't yours.
- ❌ "100% accurate" / "never wrong." Say "grounded and citable; every answer is
  verifiable against its source."
- ❌ "Zero data leaves" on shape A without the caveat. Correct phrasing: "data
  stays within the department's Azure tenant and is not used to train external
  models." Full zero-egress is a property of shape B/C.
- ✅ Safe, strong claims: domain-specialised, source-cited, bilingual, in-tenant /
  on-prem, always current, auditable, cost-efficient.

---

## 6. Suggested path to a legitimate "we built an SLM" story

1. **Now:** run the demo (offline dataset) and, in parallel, wire real data via the
   Azure RAG path (shape A) to prove value quickly.
2. **Next:** stand up a self-hosted open SLM (Phi-3-mini or Mistral-7B) on an Azure
   GPU VM with vLLM, point the app at it → you are now shape **B** and can honestly
   say "N-billion-parameter SLM, self-hosted."
3. **Then:** collect a few hundred officer-approved Q&A pairs and LoRA-fine-tune the
   open SLM (`finetune/`) → shape **C**: "domain-tuned N-B SLM." This is your
   strongest, fully defensible marketing position.
