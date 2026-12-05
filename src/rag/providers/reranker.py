"""Reranker providers: local cross-encoder (fastembed), closed Cohere Rerank, or none."""

from __future__ import annotations

import asyncio
from typing import Protocol

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from rag.config import Settings, reveal


class Reranker(Protocol):
    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        """Return (document_index, score) pairs, best first, at most top_n long."""
        ...


class FastEmbedReranker:
    def __init__(self, model_name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name)

    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        scores = await asyncio.to_thread(lambda: list(self._model.rerank(query, documents)))
        ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
        return [(i, float(s)) for i, s in ranked[:top_n]]


class CohereReranker:
    URL = "https://api.cohere.com/v2/rerank"

    def __init__(self, api_key: str, model: str, timeout_s: float = 20.0) -> None:
        self._api_key = api_key
        self._model = model
        self._client = httpx.AsyncClient(timeout=timeout_s)

    @retry(
        retry=retry_if_exception_type(httpx.HTTPError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=0.5, max=4),
        reraise=True,
    )
    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        resp = await self._client.post(
            self.URL,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={"model": self._model, "query": query, "documents": documents, "top_n": top_n},
        )
        resp.raise_for_status()
        return [(r["index"], float(r["relevance_score"])) for r in resp.json()["results"]]

    async def aclose(self) -> None:
        await self._client.aclose()


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.rerank_provider == "none":
        return None
    if settings.rerank_provider == "closed":
        return CohereReranker(
            api_key=reveal(settings.cohere_api_key) or "", model=settings.rerank_model_closed
        )
    return FastEmbedReranker(settings.rerank_model_local)
