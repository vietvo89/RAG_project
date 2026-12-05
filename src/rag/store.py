"""Qdrant vector store: collections, idempotent chunk writes, hybrid search, tenant isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from qdrant_client import AsyncQdrantClient, models

from rag.providers.embeddings import SparseVec

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"
_UPSERT_BATCH = 256


@dataclass(frozen=True)
class ChunkPoint:
    id: str
    dense: list[float]
    sparse: SparseVec
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Hit:
    id: str
    score: float
    payload: dict[str, Any]


class VectorStore:
    def __init__(self, client: AsyncQdrantClient, collection: str) -> None:
        self._client = client
        self._collection = collection

    async def ping(self) -> bool:
        try:
            await self._client.get_collections()
        except Exception:
            return False
        return True

    async def ensure_collection(self, dense_dim: int, embed_model: str) -> None:
        """Create the collection if needed; refuse to run against an incompatible embedder."""
        if not await self._client.collection_exists(self._collection):
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config={
                    DENSE_VECTOR: models.VectorParams(
                        size=dense_dim, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            for field_name in ("tenant_id", "doc_id"):
                await self._client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

        info = await self._client.get_collection(self._collection)
        vectors = info.config.params.vectors
        dense_params = vectors.get(DENSE_VECTOR) if isinstance(vectors, dict) else vectors
        if dense_params is None or dense_params.size is None:
            raise RuntimeError(
                f"Collection '{self._collection}' has no dense vector '{DENSE_VECTOR}'"
            )
        existing_dim = dense_params.size
        if existing_dim != dense_dim:
            raise RuntimeError(
                f"Collection '{self._collection}' has dense dim {existing_dim}, "
                f"but the configured embedder produces {dense_dim}. Re-index into a new collection."
            )

        sample, _ = await self._client.scroll(
            collection_name=self._collection, limit=1, with_payload=["embed_model"]
        )
        if (
            sample
            and sample[0].payload
            and sample[0].payload.get("embed_model")
            not in (
                None,
                embed_model,
            )
        ):
            raise RuntimeError(
                f"Collection '{self._collection}' was built with embedder "
                f"'{sample[0].payload.get('embed_model')}', not '{embed_model}'. Re-index required."
            )

    async def get_doc_hash(self, doc_id: str, tenant_id: str) -> str | None:
        points, _ = await self._client.scroll(
            collection_name=self._collection,
            scroll_filter=self._doc_filter(doc_id, tenant_id),
            limit=1,
            with_payload=["doc_hash"],
            with_vectors=False,
        )
        return points[0].payload.get("doc_hash") if points and points[0].payload else None

    async def upsert(self, points: list[ChunkPoint]) -> None:
        for start in range(0, len(points), _UPSERT_BATCH):
            batch = points[start : start + _UPSERT_BATCH]
            await self._client.upsert(
                collection_name=self._collection,
                points=[
                    models.PointStruct(
                        id=p.id,
                        vector={
                            DENSE_VECTOR: p.dense,
                            SPARSE_VECTOR: models.SparseVector(
                                indices=p.sparse.indices, values=p.sparse.values
                            ),
                        },
                        payload=p.payload,
                    )
                    for p in batch
                ],
                wait=True,
            )

    async def delete_stale(self, doc_id: str, tenant_id: str, keep_ids: list[str]) -> None:
        """Remove chunks of a document that are no longer part of its current version."""
        if not keep_ids:
            raise ValueError("keep_ids must not be empty; refusing to delete a whole document")
        flt = self._doc_filter(doc_id, tenant_id)
        ids: list[int | str | UUID] = list(keep_ids)
        flt.must_not = [models.HasIdCondition(has_id=ids)]
        await self._client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=flt),
            wait=True,
        )

    async def hybrid_search(
        self,
        dense: list[float],
        sparse: SparseVec,
        tenant_id: str,
        *,
        limit: int,
        prefetch_limit: int,
    ) -> list[Hit]:
        """Dense + sparse retrieval fused with Reciprocal Rank Fusion, scoped to one tenant."""
        flt = self._tenant_filter(tenant_id)
        prefetch = [
            models.Prefetch(query=dense, using=DENSE_VECTOR, filter=flt, limit=prefetch_limit)
        ]
        if sparse.indices:
            prefetch.append(
                models.Prefetch(
                    query=models.SparseVector(indices=sparse.indices, values=sparse.values),
                    using=SPARSE_VECTOR,
                    filter=flt,
                    limit=prefetch_limit,
                )
            )
        result = await self._client.query_points(
            collection_name=self._collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [
            Hit(id=str(p.id), score=float(p.score), payload=p.payload or {}) for p in result.points
        ]

    @staticmethod
    def _tenant_filter(tenant_id: str) -> models.Filter:
        return models.Filter(
            must=[models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))]
        )

    @classmethod
    def _doc_filter(cls, doc_id: str, tenant_id: str) -> models.Filter:
        flt = cls._tenant_filter(tenant_id)
        flt.must = [
            *(flt.must or []),
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
        ]
        return flt
