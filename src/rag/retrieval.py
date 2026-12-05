"""Hybrid retrieval: embed queries, search per query, fuse results across queries."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from rag.providers.embeddings import DenseEmbedder, SparseEmbedder
from rag.store import Hit, VectorStore

_RRF_K = 60


@dataclass(frozen=True)
class Candidate:
    chunk_id: str
    text: str
    source: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def merge_candidates(hit_lists: Iterable[Iterable[Hit]], limit: int) -> list[Candidate]:
    """Reciprocal Rank Fusion across the result lists produced by several query rewrites."""
    fused: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for hits in hit_lists:
        for rank, hit in enumerate(hits, start=1):
            fused[hit.id] = fused.get(hit.id, 0.0) + 1.0 / (_RRF_K + rank)
            payloads.setdefault(hit.id, hit.payload)
    ordered = sorted(fused, key=lambda cid: fused[cid], reverse=True)[:limit]
    return [
        Candidate(
            chunk_id=cid,
            text=str(payloads[cid].get("text", "")),
            source=str(payloads[cid].get("source", "")),
            score=fused[cid],
            metadata=dict(payloads[cid].get("metadata") or {}),
        )
        for cid in ordered
    ]


class HybridRetriever:
    def __init__(
        self, store: VectorStore, dense: DenseEmbedder, sparse: SparseEmbedder, top_k: int
    ) -> None:
        self._store = store
        self._dense = dense
        self._sparse = sparse
        self._top_k = top_k

    async def search(
        self, queries: list[str], tenant_id: str, limit: int | None = None
    ) -> list[Candidate]:
        queries = [q for q in queries if q.strip()]
        if not queries:
            return []
        k = limit or self._top_k
        dense_vecs, sparse_vecs = await asyncio.gather(
            asyncio.gather(*(self._dense.embed_query(q) for q in queries)),
            asyncio.gather(*(self._sparse.embed_query(q) for q in queries)),
        )
        hit_lists = await asyncio.gather(
            *(
                self._store.hybrid_search(d, s, tenant_id, limit=k, prefetch_limit=k)
                for d, s in zip(dense_vecs, sparse_vecs, strict=True)
            )
        )
        return merge_candidates(hit_lists, limit=k)
