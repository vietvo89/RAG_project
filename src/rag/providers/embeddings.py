"""Dense and sparse embedding providers behind small protocols.

Dense: closed = OpenAI embeddings API, local = fastembed (default BAAI/bge-large-en-v1.5).
Sparse: always local BM25 via fastembed, so hybrid (dense + sparse) search works in every mode.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

from openai import AsyncOpenAI

from rag.config import Settings, reveal


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


class DenseEmbedder(Protocol):
    name: str
    dimension: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


class SparseEmbedder(Protocol):
    async def embed_documents(self, texts: list[str]) -> list[SparseVec]: ...
    async def embed_query(self, text: str) -> SparseVec: ...


class OpenAIEmbedder:
    def __init__(self, api_key: str | None, model: str, dimension: int) -> None:
        self._client = AsyncOpenAI(api_key=api_key, max_retries=3, timeout=30.0)
        self.name = model
        self.dimension = dimension

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        extra: dict[str, Any] = {}
        if self.name.startswith("text-embedding-3"):
            extra["dimensions"] = self.dimension  # only v3 models accept a dimensions override
        resp = await self._client.embeddings.create(model=self.name, input=texts, **extra)
        return [item.embedding for item in sorted(resp.data, key=lambda d: d.index)]

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]


class FastEmbedDense:
    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self.name = model_name
        self.dimension = TextEmbedding.get_embedding_size(model_name)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(lambda: [v.tolist() for v in self._model.embed(texts)])

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(lambda: next(iter(self._model.query_embed([text]))).tolist())


class FastEmbedSparse:
    def __init__(self, model_name: str) -> None:
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name=model_name)

    async def embed_documents(self, texts: list[str]) -> list[SparseVec]:
        if not texts:
            return []

        def run() -> list[SparseVec]:
            return [
                SparseVec(indices=e.indices.tolist(), values=e.values.tolist())
                for e in self._model.embed(texts)
            ]

        return await asyncio.to_thread(run)

    async def embed_query(self, text: str) -> SparseVec:
        def run() -> SparseVec:
            e = next(iter(self._model.query_embed([text])))
            return SparseVec(indices=e.indices.tolist(), values=e.values.tolist())

        return await asyncio.to_thread(run)


def build_embedders(settings: Settings) -> tuple[DenseEmbedder, SparseEmbedder]:
    if settings.embed_provider == "closed":
        dense: DenseEmbedder = OpenAIEmbedder(
            api_key=reveal(settings.openai_api_key),
            model=settings.embed_model_closed,
            dimension=settings.embed_dim,
        )
    else:
        dense = FastEmbedDense(settings.embed_model_local)
    return dense, FastEmbedSparse(settings.sparse_model)
