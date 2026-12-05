import json

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag.api.main import create_app
from rag.container import Components
from tests.fakes import HANDBOOK_CANDIDATE, FakeRetriever, FakeStore, make_ingestion

AUTH = {"X-API-Key": "test-key"}


def _components(settings, responses):
    store = FakeStore()
    return Components(
        settings=settings,
        llm=FakeListChatModel(responses=responses),  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        retriever=FakeRetriever([HANDBOOK_CANDIDATE]),  # type: ignore[arg-type]
        reranker=None,
        ingestion=make_ingestion(store),
    )


def _happy_responses():
    return [
        json.dumps({"needs_retrieval": True}),
        json.dumps({"queries": ["pto"]}),
        json.dumps({"relevant": [1]}),
        "You get 20 days [1].",
        json.dumps({"grounded": True, "reason": "ok"}),
    ]


def test_health_and_auth_required(settings):
    app = create_app(settings, components=_components(settings, []))
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json() == {"status": "ready"}
        assert client.post("/v1/query", json={"question": "hi"}).status_code == 401
        bad = client.post("/v1/query", json={"question": "hi"}, headers={"X-API-Key": "nope"})
        assert bad.status_code == 401


def test_query_returns_answer_citations_and_trace(settings):
    app = create_app(settings, components=_components(settings, _happy_responses()))
    with TestClient(app) as client:
        resp = client.post("/v1/query", json={"question": "PTO?"}, headers=AUTH)
    body = resp.json()
    assert resp.status_code == 200
    assert body["grounded"] is True
    assert body["citations"][0]["source"] == "handbook.md"
    assert body["thread_id"] and "finalize" in body["trace"]


def test_query_validates_input_and_thread_id(settings):
    app = create_app(settings, components=_components(settings, []))
    with TestClient(app) as client:
        assert client.post("/v1/query", json={"question": ""}, headers=AUTH).status_code == 422
        bad_thread = client.post(
            "/v1/query", json={"question": "x", "thread_id": "../etc"}, headers=AUTH
        )
        assert bad_thread.status_code == 422


def test_stream_emits_node_events_then_result(settings):
    app = create_app(settings, components=_components(settings, _happy_responses()))
    with TestClient(app) as client:
        with client.stream(
            "POST", "/v1/query/stream", json={"question": "PTO?"}, headers=AUTH
        ) as r:
            text = "".join(r.iter_text())
    assert r.headers["content-type"].startswith("text/event-stream")
    assert (
        "event: node" in text
        and "event: result" in text
        and text.rstrip().endswith("event: done\ndata: {}")
    )


def test_ingest_is_tenant_scoped_and_idempotent(settings):
    components = _components(settings, [])
    app = create_app(settings, components=components)
    payload = {"documents": [{"source": "handbook.md", "text": "Employees get 20 days of PTO."}]}
    with TestClient(app) as client:
        first = client.post("/v1/ingest", json=payload, headers=AUTH).json()
        second = client.post("/v1/ingest", json=payload, headers=AUTH).json()
    assert first["documents_ingested"] == 1 and first["chunks_written"] >= 1
    assert second["documents_skipped"] == 1
    assert all(p.payload["tenant_id"] == "tenant-a" for p in components.store.points.values())


def test_metrics_endpoint_exposes_counters(settings):
    app = create_app(settings, components=_components(settings, _happy_responses()))
    with TestClient(app) as client:
        client.post("/v1/query", json={"question": "PTO?"}, headers=AUTH)
        text = client.get("/metrics").text
    assert "rag_queries_total" in text and "rag_query_latency_seconds" in text
