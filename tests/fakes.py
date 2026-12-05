"""In-memory fakes for the external dependencies (vector DB, embedders, searcher)."""

from __future__ import annotations

import hashlib
from typing import Any

from rag.ingestion.pipeline import IngestionPipeline
from rag.providers.embeddings import SparseVec
from rag.retrieval import Candidate
from rag.store import ChunkPoint


def _digest_ints(text: str, n: int) -> list[int]:
    raw = hashlib.sha256(text.encode()).digest()
    return [raw[i % len(raw)] for i in range(n)]


class FakeDense:
    name = "fake-dense"
    dimension = 8

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[v / 255 for v in _digest_ints(t, self.dimension)] for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]


class FakeSparse:
    async def embed_documents(self, texts: list[str]) -> list[SparseVec]:
        return [
            SparseVec(indices=sorted({hash_word(w) for w in t.lower().split()}), values=[])
            for t in texts
        ]

    async def embed_query(self, text: str) -> SparseVec:
        return (await self.embed_documents([text]))[0]


def hash_word(word: str) -> int:
    return int(hashlib.md5(word.encode()).hexdigest()[:6], 16)


class FakeStore:
    """Implements the methods used by IngestionPipeline and the API, in memory."""

    def __init__(self) -> None:
        self.points: dict[str, ChunkPoint] = {}
        self.upserts = 0

    async def get_doc_hash(self, doc_id: str, tenant_id: str) -> str | None:
        for p in self.points.values():
            if p.payload["doc_id"] == doc_id and p.payload["tenant_id"] == tenant_id:
                return p.payload["doc_hash"]
        return None

    async def upsert(self, points: list[ChunkPoint]) -> None:
        self.upserts += len(points)
        for p in points:
            self.points[p.id] = p

    async def delete_stale(self, doc_id: str, tenant_id: str, keep_ids: list[str]) -> None:
        assert keep_ids, "must never delete a whole document"
        for pid in list(self.points):
            p = self.points[pid]
            if (
                p.payload["doc_id"] == doc_id
                and p.payload["tenant_id"] == tenant_id
                and pid not in keep_ids
            ):
                del self.points[pid]

    async def ping(self) -> bool:
        return True


class FakeRetriever:
    """Returns canned candidates and records calls, so graph tests can assert tenant scoping."""

    def __init__(self, candidates: list[dict[str, Any]]) -> None:
        self._candidates = candidates
        self.calls: list[tuple[list[str], str]] = []

    async def search(
        self, queries: list[str], tenant_id: str, limit: int | None = None
    ) -> list[Candidate]:
        self.calls.append((list(queries), tenant_id))
        return [Candidate(**c) for c in self._candidates]


def make_ingestion(store: FakeStore, chunk_size: int = 200, overlap: int = 20) -> IngestionPipeline:
    return IngestionPipeline(
        store=store,
        dense=FakeDense(),  # type: ignore[arg-type]
        sparse=FakeSparse(),  # type: ignore[arg-type]
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        batch_size=4,
    )


HANDBOOK_CANDIDATE = {
    "chunk_id": "c1",
    "text": "Employees receive 20 days of paid time off per year.",
    "source": "handbook.md",
    "score": 0.9,
    "metadata": {},
}
