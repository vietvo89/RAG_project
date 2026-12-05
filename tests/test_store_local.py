"""Exercises the real Qdrant client logic against Qdrant's in-process engine (no server needed)."""

import warnings

import pytest
from qdrant_client import AsyncQdrantClient

from rag.providers.embeddings import SparseVec
from rag.store import ChunkPoint, VectorStore

ID1 = "00000000-0000-0000-0000-000000000001"
ID2 = "00000000-0000-0000-0000-000000000002"
ID3 = "00000000-0000-0000-0000-000000000003"


def _point(pid, dense, sparse, tenant, doc, text):
    return ChunkPoint(
        id=pid,
        dense=dense,
        sparse=SparseVec(indices=sparse, values=[1.0] * len(sparse)),
        payload={
            "tenant_id": tenant,
            "doc_id": doc,
            "doc_hash": f"hash-{doc}",
            "text": text,
            "source": f"{doc}.md",
            "embed_model": "m",
            "metadata": {},
        },
    )


@pytest.fixture
async def store():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # local mode ignores payload indexes by design
        client = AsyncQdrantClient(location=":memory:")
        vs = VectorStore(client, "test_docs")
        await vs.ensure_collection(dense_dim=4, embed_model="m")
        yield vs
    await client.close()


async def test_hybrid_search_is_tenant_scoped(store):
    await store.upsert(
        [
            _point(ID1, [1, 0, 0, 0], [1, 2], "a", "d1", "pto twenty days"),
            _point(ID2, [0, 1, 0, 0], [3], "a", "d1", "password length"),
            _point(ID3, [1, 0, 0, 0], [1], "b", "d2", "other tenant pto"),
        ]
    )
    hits = await store.hybrid_search(
        [1, 0, 0, 0], SparseVec([1], [1.0]), "a", limit=5, prefetch_limit=5
    )
    assert {h.payload["tenant_id"] for h in hits} == {"a"}
    assert ID3 not in {h.id for h in hits}


async def test_doc_hash_lookup_respects_tenant(store):
    await store.upsert([_point(ID1, [1, 0, 0, 0], [1], "a", "d1", "text")])
    assert await store.get_doc_hash("d1", "a") == "hash-d1"
    assert await store.get_doc_hash("d1", "b") is None


async def test_delete_stale_keeps_current_chunks_and_other_tenants(store):
    await store.upsert(
        [
            _point(ID1, [1, 0, 0, 0], [1], "a", "d1", "current"),
            _point(ID2, [0, 1, 0, 0], [2], "a", "d1", "stale"),
            _point(ID3, [1, 0, 0, 0], [1], "b", "d1", "same doc id, other tenant"),
        ]
    )
    await store.delete_stale("d1", "a", keep_ids=[ID1])
    remaining = {p.id for p in (await store._client.scroll("test_docs", limit=10))[0]}
    assert remaining == {ID1, ID3}


async def test_delete_stale_refuses_to_wipe_a_document(store):
    with pytest.raises(ValueError):
        await store.delete_stale("d1", "a", keep_ids=[])


async def test_ensure_collection_rejects_incompatible_embedder(store):
    # The embedder guard inspects existing data, so the collection must contain a point.
    await store.upsert([_point(ID1, [1, 0, 0, 0], [1], "a", "d1", "text")])
    with pytest.raises(RuntimeError, match="dense dim"):
        await store.ensure_collection(dense_dim=8, embed_model="m")
    with pytest.raises(RuntimeError, match="Re-index"):
        await store.ensure_collection(dense_dim=4, embed_model="other-model")
