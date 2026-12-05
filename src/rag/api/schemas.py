"""HTTP request/response models (the public API contract)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryOptions(BaseModel):
    """Per-request overrides. Omitted fields use the server's configured defaults."""

    llm_provider: Literal["closed", "local"] | None = None
    llm_model: str | None = Field(default=None, min_length=1, max_length=200)
    llm_temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    llm_max_tokens: int | None = Field(default=None, ge=64, le=8192)
    retrieval_top_k: int | None = Field(default=None, ge=1, le=100)
    rerank_top_n: int | None = Field(default=None, ge=1, le=20)
    max_retrieval_attempts: int | None = Field(default=None, ge=1, le=5)
    max_generation_attempts: int | None = Field(default=None, ge=1, le=5)

    def overrides(self) -> dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    options: QueryOptions | None = None


class Citation(BaseModel):
    index: int
    source: str
    chunk_id: str
    snippet: str


class ContextChunk(BaseModel):
    chunk_id: str
    source: str
    text: str
    score: float


class QueryResponse(BaseModel):
    thread_id: str
    answer: str
    grounded: bool
    grounding_feedback: str
    citations: list[Citation]
    context: list[ContextChunk]
    trace: list[str]


class ModelOption(BaseModel):
    provider: Literal["closed", "local"]
    model: str


class ModelsResponse(BaseModel):
    default: ModelOption
    options: list[ModelOption]
    local_error: str | None = None


class DocumentIn(BaseModel):
    source: str = Field(min_length=1, max_length=512)
    text: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=1000)


class IngestResponse(BaseModel):
    documents_received: int
    documents_ingested: int
    documents_skipped: int
    chunks_written: int
