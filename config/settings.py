"""Central configuration, loaded from environment / .env.

All modules import `settings` from here so there is a single source of truth.
"""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Model providers ---
    # Chat provider:  'azure'  = Azure OpenAI  |  'vllm' = self-hosted OpenAI-
    #   compatible endpoint (e.g. Mistral-7B served by vLLM in your VNet).
    llm_provider: str = "azure"
    # Embeddings provider: 'azure' = Azure OpenAI  |  'tei' = self-hosted
    #   OpenAI-compatible embeddings (e.g. BAAI/bge-m3 served by HF TEI).
    embeddings_provider: str = "azure"

    # --- Azure OpenAI ---
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-08-01-preview"
    azure_openai_chat_deployment: str = "gpt-4o-mini"
    azure_openai_embed_deployment: str = "text-embedding-3-large"
    embed_dim: int = 3072
    use_managed_identity: bool = False

    # --- Self-hosted chat (vLLM / OpenAI-compatible), e.g. Mistral-7B ---
    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_api_key: str = "EMPTY"  # vLLM ignores it unless you set --api-key
    vllm_chat_model: str = "mistralai/Mistral-7B-Instruct-v0.3"

    # --- Self-hosted embeddings (HF Text-Embeddings-Inference / OpenAI-compat) ---
    tei_base_url: str = "http://localhost:8080/v1"
    tei_api_key: str = "EMPTY"
    open_embed_model: str = "BAAI/bge-m3"  # multilingual (EN + HI), 1024-dim

    # --- Vector store (pgvector) ---
    pgvector_host: str = "localhost"
    pgvector_port: int = 5432
    pgvector_db: str = "msme_vectors"
    pgvector_user: str = "postgres"
    pgvector_password: str = ""
    pgvector_sslmode: str = "prefer"
    vector_table: str = "msme_chunks"

    # --- Source databases ---
    src_pg_dsn: str = ""
    src_mysql_dsn: str = ""

    # --- Ingestion ---
    chunk_size: int = 800
    chunk_overlap: int = 120
    crawl_max_pages: int = 200
    crawl_delay_seconds: float = 1.0

    # --- Retrieval / generation ---
    top_k: int = 6
    min_similarity: float = 0.15
    max_context_chars: int = 8000

    # --- Demo mode (offline showcase, no Azure/DB needed) ---
    # When true, /chat answers from data/demo/msme_knowledge.json using a local
    # TF-IDF retriever. Flip to false to use the real Azure OpenAI + pgvector RAG.
    demo_mode: bool = True
    demo_data_path: str = "data/demo/msme_knowledge.json"

    # --- App ---
    log_level: str = "INFO"

    @property
    def pg_conninfo(self) -> str:
        """libpq connection string for the pgvector store."""
        return (
            f"host={self.pgvector_host} port={self.pgvector_port} "
            f"dbname={self.pgvector_db} user={self.pgvector_user} "
            f"password={self.pgvector_password} sslmode={self.pgvector_sslmode}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
