import json

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag.api.main import create_app
from rag.container import Components
from rag.graph.prompts import UNGROUNDED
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


def _fake_local_models(names):
    async def fetch():
        return list(names)

    return fetch


def _happy_responses():
    return [
        json.dumps({"needs_retrieval": True}),
        json.dumps({"queries": ["pto"]}),
        json.dumps({"relevant": [1]}),
        "You get 20 days [1].",
        json.dumps({"grounded": True, "reason": "ok"}),
    ]


def test_models_lists_local_models_and_default(settings):
    app = create_app(settings, components=_components(settings, []))
    with TestClient(app) as client:
        app.state.factory.fetch_local_models = _fake_local_models(["qwen2.5:7b-instruct"])
        body = client.get("/v1/models", headers=AUTH).json()
    assert body["default"]["provider"] == "local"
    assert {"provider": "local", "model": "qwen2.5:7b-instruct"} in body["options"]
    # No ANTHROPIC_API_KEY in the test settings, so no closed models are offered.
    assert all(o["provider"] == "local" for o in body["options"])
    assert body["local_error"] is None


def test_models_reports_unreachable_local_server(settings):
    app = create_app(settings, components=_components(settings, []))

    async def broken():
        raise ConnectionError("connection refused")

    with TestClient(app) as client:
        app.state.factory.fetch_local_models = broken
        body = client.get("/v1/models", headers=AUTH).json()
    assert body["options"] == []
    assert "connection refused" in body["local_error"]


def test_unknown_local_model_is_rejected_with_400(settings):
    app = create_app(settings, components=_components(settings, []))
    with TestClient(app) as client:
        app.state.factory.fetch_local_models = _fake_local_models(["qwen2.5:7b-instruct"])
        resp = client.post(
            "/v1/query",
            json={"question": "PTO?", "options": {"llm_model": "not-pulled:latest"}},
            headers=AUTH,
        )
    assert resp.status_code == 400
    assert "ollama pull not-pulled:latest" in resp.json()["detail"]


def test_closed_model_without_api_key_is_rejected(settings):
    app = create_app(settings, components=_components(settings, []))
    with TestClient(app) as client:
        resp = client.post(
            "/v1/query",
            json={
                "question": "PTO?",
                "options": {"llm_provider": "closed", "llm_model": "claude-sonnet-5-5"},
            },
            headers=AUTH,
        )
    assert resp.status_code == 400
    assert "ANTHROPIC_API_KEY" in resp.json()["detail"]


def test_option_bounds_are_validated(settings):
    app = create_app(settings, components=_components(settings, []))
    with TestClient(app) as client:
        resp = client.post(
            "/v1/query",
            json={"question": "PTO?", "options": {"llm_temperature": 3.0}},
            headers=AUTH,
        )
    assert resp.status_code == 422


def test_generation_override_takes_effect(settings):
    # With max_generation_attempts=1 the ungrounded answer is refused after a single generation.
    responses = [
        json.dumps({"needs_retrieval": True}),
        json.dumps({"queries": ["pto"]}),
        json.dumps({"relevant": [1]}),
        "PTO is unlimited [1].",
        json.dumps({"grounded": False, "reason": "not stated"}),
    ]
    app = create_app(settings, components=_components(settings, responses))
    with TestClient(app) as client:
        body = client.post(
            "/v1/query",
            json={"question": "Is PTO unlimited?", "options": {"max_generation_attempts": 1}},
            headers=AUTH,
        ).json()
    assert body["answer"] == UNGROUNDED
    assert body["trace"].count("generate") == 1


def test_query_returns_context_and_grounding_feedback(settings):
    app = create_app(settings, components=_components(settings, _happy_responses()))
    with TestClient(app) as client:
        body = client.post("/v1/query", json={"question": "PTO?"}, headers=AUTH).json()
    assert body["context"][0]["source"] == "handbook.md"
    assert body["context"][0]["text"].startswith("Employees receive")
    assert body["grounding_feedback"] == "ok"
