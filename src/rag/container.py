"""Dependency wiring: builds the shared components once per process (API or CLI)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from qdrant_client import AsyncQdrantClient

from rag.config import Settings, reveal
from rag.ingestion.pipeline import IngestionPipeline
from rag.providers.embeddings import build_embedders
from rag.providers.llm import build_chat_model
from rag.providers.reranker import Reranker, build_reranker
from rag.retrieval import HybridRetriever
from rag.store import VectorStore

log = logging.getLogger(__name__)
Closer = Callable[[], Awaitable[Any]]


@dataclass
class Components:
    settings: Settings
    llm: BaseChatModel
    store: VectorStore
    retriever: HybridRetriever
    reranker: Reranker | None
    ingestion: IngestionPipeline
    closers: list[Closer] = field(default_factory=list)

    async def close(self) -> None:
        for close in reversed(self.closers):
            try:
                await close()
            except Exception:
                log.exception("resource_close_failed")


async def build_components(settings: Settings) -> Components:
    client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=reveal(settings.qdrant_api_key),
        timeout=30,
    )
    closers: list[Closer] = [client.close]
    try:
        dense, sparse = build_embedders(settings)
        store = VectorStore(client, settings.qdrant_collection)
        await store.ensure_collection(dense_dim=dense.dimension, embed_model=dense.name)
        reranker = build_reranker(settings)
        if reranker is not None and hasattr(reranker, "aclose"):
            closers.append(reranker.aclose)  # type: ignore[attr-defined]
        llm = build_chat_model(settings)
    except Exception:
        for close in reversed(closers):
            await close()
        raise

    ingestion = IngestionPipeline(
        store=store,
        dense=dense,
        sparse=sparse,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        batch_size=settings.embed_batch_size,
    )
    retriever = HybridRetriever(store, dense, sparse, top_k=settings.retrieval_top_k)
    log.info(
        "components_ready",
        extra={
            "llm": f"{settings.llm_provider}:{settings.llm_model}",
            "embed": f"{settings.embed_provider}:{dense.name}",
            "rerank": settings.rerank_provider,
        },
    )
    return Components(
        settings=settings,
        llm=llm,
        store=store,
        retriever=retriever,
        reranker=reranker,
        ingestion=ingestion,
        closers=closers,
    )


async def build_checkpointer(settings: Settings, closers: list[Closer]) -> BaseCheckpointSaver:
    """Postgres checkpoints when DATABASE_URL is set (durable, multi-replica safe), else memory."""
    if not settings.database_url:
        log.warning("checkpointer_in_memory", extra={"hint": "set DATABASE_URL in production"})
        return MemorySaver()

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool(
        conninfo=settings.database_url,
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0},
        open=False,
    )
    await pool.open(wait=True)
    closers.append(pool.close)
    saver = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
    await saver.setup()
    return saver
