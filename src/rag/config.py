"""Application settings, loaded from environment variables and an optional .env file."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "rag-service"
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    # Provider switches: "closed" = hosted API, "local" = open-weight model you run yourself.
    llm_provider: Literal["closed", "local"] = "closed"
    embed_provider: Literal["closed", "local"] = "closed"
    rerank_provider: Literal["closed", "local", "none"] = "local"

    # LLM
    llm_model: str = "claude-sonnet-5-5"
    llm_base_url: str | None = (
        None  # local only: OpenAI-compatible server, e.g. http://ollama:11434/v1
    )
    llm_api_key: SecretStr | None = None  # local only; most local servers ignore it
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    llm_timeout_s: float = 60.0
    anthropic_api_key: SecretStr | None = None
    # Closed models offered to clients (UI/API). Only usable when ANTHROPIC_API_KEY is set.
    closed_llm_models: str = "claude-sonnet-5-5,claude-haiku-5-5,claude-opus-5-5"

    # Embeddings. Sparse BM25 is always local (fastembed) so hybrid search works in every mode.
    embed_model_closed: str = "text-embedding-3-large"
    embed_model_local: str = "BAAI/bge-large-en-v1.5"
    embed_dim: int = 1024  # requested output dimensions for closed OpenAI embedding models
    openai_api_key: SecretStr | None = None
    sparse_model: str = "Qdrant/bm25"
    embed_batch_size: int = 64

    # Reranker
    rerank_model_local: str = "BAAI/bge-reranker-v2-m3"
    rerank_model_closed: str = "rerank-v3.5"
    cohere_api_key: SecretStr | None = None
    rerank_top_n: int = 5

    # Vector store
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "documents"

    # Retrieval and agent-loop limits (hard caps keep latency and cost bounded)
    retrieval_top_k: int = 20
    max_queries: int = 3
    max_retrieval_attempts: int = 2
    max_generation_attempts: int = 2
    max_history_turns: int = 4

    # Ingestion
    chunk_size: int = 1000
    chunk_overlap: int = 150
    max_ingest_documents: int = 100
    max_ingest_chars: int = 2_000_000

    # LangGraph checkpoints (conversation memory). None = in-memory, lost on restart.
    database_url: str | None = None

    # API security: JSON object mapping API key -> tenant id, e.g. {"key-abc": "acme"}.
    api_keys_json: SecretStr = SecretStr("{}")
    max_query_chars: int = 2000

    @property
    def closed_models(self) -> list[str]:
        return [m.strip() for m in self.closed_llm_models.split(",") if m.strip()]

    @property
    def api_keys(self) -> dict[str, str]:
        return json.loads(self.api_keys_json.get_secret_value() or "{}")

    @model_validator(mode="after")
    def _validate(self) -> Settings:
        errors: list[str] = []
        if self.chunk_overlap >= self.chunk_size:
            errors.append("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        try:
            keys = json.loads(self.api_keys_json.get_secret_value() or "{}")
            if not isinstance(keys, dict):
                raise ValueError
        except (json.JSONDecodeError, ValueError):
            errors.append("API_KEYS_JSON must be a JSON object")
            keys = {}
        if self.llm_provider == "closed" and not self.anthropic_api_key:
            errors.append("LLM_PROVIDER=closed requires ANTHROPIC_API_KEY")
        if self.llm_provider == "local" and not self.llm_base_url:
            errors.append("LLM_PROVIDER=local requires LLM_BASE_URL")
        if self.embed_provider == "closed" and not self.openai_api_key:
            errors.append("EMBED_PROVIDER=closed requires OPENAI_API_KEY")
        if self.rerank_provider == "closed" and not self.cohere_api_key:
            errors.append("RERANK_PROVIDER=closed requires COHERE_API_KEY")
        if self.environment == "prod" and not keys:
            errors.append("ENVIRONMENT=prod requires API_KEYS_JSON")
        if errors:
            raise ValueError("; ".join(errors))
        return self


def reveal(secret: SecretStr | None) -> str | None:
    return secret.get_secret_value() if secret is not None else None


@lru_cache
def get_settings() -> Settings:
    return Settings()
