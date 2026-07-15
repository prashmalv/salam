"""Provider-aware model clients.

The rest of the app talks to chat + embedding models through this module, so
switching between Azure OpenAI and a self-hosted OpenAI-compatible endpoint
(vLLM for Mistral-7B, TEI for bge-m3) is purely a config change — no code edits
in the RAG pipeline.

Both AzureOpenAI and OpenAI clients expose the SAME interface
(`.chat.completions.create`, `.embeddings.create`), which is why vLLM's
OpenAI-compatible server drops in cleanly.
"""
from __future__ import annotations

from functools import lru_cache

from openai import AzureOpenAI, OpenAI

from config.settings import settings


def _azure_client() -> AzureOpenAI:
    if settings.use_managed_identity:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider

        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(),
            "https://cognitiveservices.azure.com/.default",
        )
        return AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_version=settings.azure_openai_api_version,
            azure_ad_token_provider=token_provider,
        )
    return AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )


# ---------------- Chat (generation) ----------------
@lru_cache
def get_chat_client():
    if settings.llm_provider == "azure":
        return _azure_client()
    # vLLM / any OpenAI-compatible server (Mistral-7B, etc.)
    return OpenAI(base_url=settings.vllm_base_url, api_key=settings.vllm_api_key)


def chat_model_name() -> str:
    if settings.llm_provider == "azure":
        return settings.azure_openai_chat_deployment
    return settings.vllm_chat_model


# ---------------- Embeddings (retrieval) ----------------
@lru_cache
def get_embed_client():
    if settings.embeddings_provider == "azure":
        return _azure_client()
    # HF Text-Embeddings-Inference or any OpenAI-compatible embeddings server.
    return OpenAI(base_url=settings.tei_base_url, api_key=settings.tei_api_key)


def embed_model_name() -> str:
    if settings.embeddings_provider == "azure":
        return settings.azure_openai_embed_deployment
    return settings.open_embed_model
