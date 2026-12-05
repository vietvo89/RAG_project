"""Idempotent ingestion: unchanged documents are skipped, changed ones are replaced atomically
(upsert new chunks first, then delete stale ones, so readers never see an empty document)."""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from rag.ingestion.chunking import chunk_text
from rag.ingestion.loaders import SourceDocument
from rag.providers.embeddings import DenseEmbedder, SparseEmbedder, SparseVec
from rag.store import ChunkPoint

log = logging.getLogger(__name__)
_CHUNK_NAMESPACE = uuid.UUID("6f1c2a5e-6a1e-4d6e-9d0b-2f7c1d9a4b10")


class IngestionStore(Protocol):
    async def get_doc_hash(self, doc_id: str, tenant_id: str) -> str | None: ...
    async def upsert(self, points: list[ChunkPoint]) -> None: ...
    async def delete_stale(self, doc_id: str, tenant_id: str, keep_ids: list[str]) -> None: ...


@dataclass
class IngestReport:
    documents_received: int = 0
    documents_ingested: int = 0
    documents_skipped: int = 0
    chunks_written: int = 0


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_doc_id(tenant_id: str, source: str) -> str:
    return sha256(f"{tenant_id}\x1f{source}")[:32]


def _normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\x00", "").strip()


async def _in_batches[T](
    fn: Callable[[list[str]], Awaitable[list[T]]], items: list[str], size: int
) -> list[T]:
    out: list[T] = []
    for start in range(0, len(items), size):
        out.extend(await fn(items[start : start + size]))
    return out


class IngestionPipeline:
    def __init__(
        self,
        *,
        store: IngestionStore,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        chunk_size: int,
        chunk_overlap: int,
        batch_size: int,
    ) -> None:
        self._store = store
        self._dense = dense
        self._sparse = sparse
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._batch_size = batch_size

    async def ingest(self, documents: Sequence[SourceDocument]) -> IngestReport:
        report = IngestReport(documents_received=len(documents))
        for doc in documents:
            written = await self._ingest_one(doc)
            if written is None:
                report.documents_skipped += 1
            else:
                report.documents_ingested += 1
                report.chunks_written += written
        return report

    async def _ingest_one(self, doc: SourceDocument) -> int | None:
        """Returns the number of chunks written, or None if the document was unchanged/empty."""
        text = _normalize(doc.text)
        if not text:
            log.warning("empty_document_skipped", extra={"source": doc.source})
            return None

        doc_id = stable_doc_id(doc.tenant_id, doc.source)
        doc_hash = sha256(text + json.dumps(doc.metadata, sort_keys=True, default=str))
        if await self._store.get_doc_hash(doc_id, doc.tenant_id) == doc_hash:
            return None

        chunks = chunk_text(text, self._chunk_size, self._chunk_overlap)
        dense = await _in_batches(self._dense.embed_documents, chunks, self._batch_size)
        sparse: list[SparseVec] = await _in_batches(
            self._sparse.embed_documents, chunks, self._batch_size
        )

        points: list[ChunkPoint] = []
        for idx, (chunk, dvec, svec) in enumerate(zip(chunks, dense, sparse, strict=True)):
            point_id = str(uuid.uuid5(_CHUNK_NAMESPACE, f"{doc_id}:{idx}:{sha256(chunk)[:16]}"))
            payload: dict[str, Any] = {
                "tenant_id": doc.tenant_id,
                "doc_id": doc_id,
                "doc_hash": doc_hash,
                "chunk_index": idx,
                "source": doc.source,
                "text": chunk,
                "embed_model": self._dense.name,
                "metadata": doc.metadata,
            }
            points.append(ChunkPoint(id=point_id, dense=dvec, sparse=svec, payload=payload))

        await self._store.upsert(points)
        await self._store.delete_stale(doc_id, doc.tenant_id, [p.id for p in points])
        log.info(
            "document_ingested",
            extra={"source": doc.source, "chunks": len(points), "tenant_id": doc.tenant_id},
        )
        return len(points)
