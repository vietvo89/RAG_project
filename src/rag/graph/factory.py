"""Per-request model and generation settings.

One compiled graph is built per distinct set of overrides and kept in a small LRU cache. Requests
that change nothing reuse the server's default graph. All graphs share one checkpointer, so a
conversation can continue with a different model mid-thread.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any

import httpx
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from rag.config import Settings
from rag.container import Components
from rag.graph.builder import build_graph
from rag.graph.nodes import GraphDeps
from rag.providers.llm import build_chat_model

log = logging.getLogger(__name__)

# Overrides that require a new chat model. Other overrides only change graph behaviour.
_MODEL_FIELDS = ("llm_provider", "llm_model", "llm_temperature", "llm_max_tokens")
_Key = tuple[tuple[str, Any], ...]


class ModelUnavailable(ValueError):
    """The requested model cannot be used. The message is safe to return to the client."""


class GraphFactory:
    def __init__(
        self,
        base: Settings,
        components: Components,
        checkpointer: BaseCheckpointSaver[Any],
        cache_size: int = 8,
    ) -> None:
        self._base = base
        self._components = components
        self._checkpointer = checkpointer
        self._cache_size = cache_size
        self._graphs: OrderedDict[_Key, CompiledStateGraph[Any, Any, Any, Any]] = OrderedDict()

    @property
    def base_settings(self) -> Settings:
        return self._base

    async def fetch_local_models(self) -> list[str]:
        """Ask the OpenAI-compatible server (Ollama, vLLM) which models it currently has."""
        if not self._base.llm_base_url:
            return []
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(self._base.llm_base_url.rstrip("/") + "/models")
            resp.raise_for_status()
        return sorted(str(m["id"]) for m in resp.json().get("data", []))

    async def available_models(self) -> tuple[list[dict[str, str]], str | None]:
        options: list[dict[str, str]] = []
        error: str | None = None
        try:
            options += [{"provider": "local", "model": m} for m in await self.fetch_local_models()]
        except Exception as exc:
            error = f"Cannot list local models at {self._base.llm_base_url}: {exc}"
            log.warning("local_models_unavailable", extra={"error": str(exc)})
        if self._base.anthropic_api_key:
            options += [{"provider": "closed", "model": m} for m in self._base.closed_models]
        return options, error

    async def get(self, overrides: dict[str, Any]) -> CompiledStateGraph[Any, Any, Any, Any]:
        key: _Key = tuple(sorted(overrides.items()))
        if key in self._graphs:
            self._graphs.move_to_end(key)
            return self._graphs[key]

        settings = self._base.model_copy(update=overrides)
        model_changed = any(getattr(settings, f) != getattr(self._base, f) for f in _MODEL_FIELDS)
        if model_changed:
            await self._validate_model(settings)
            llm = build_chat_model(settings)
        else:
            llm = self._components.llm

        graph = build_graph(
            GraphDeps(
                llm=llm,
                searcher=self._components.retriever,
                reranker=self._components.reranker,
                settings=settings,
            ),
            checkpointer=self._checkpointer,
        )
        self._graphs[key] = graph
        if len(self._graphs) > self._cache_size:
            self._graphs.popitem(last=False)
        return graph

    async def _validate_model(self, settings: Settings) -> None:
        model = settings.llm_model
        if settings.llm_provider == "closed":
            if not settings.anthropic_api_key:
                raise ModelUnavailable("Closed models need ANTHROPIC_API_KEY on the server.")
            if model not in self._base.closed_models:
                raise ModelUnavailable(f"'{model}' is not an enabled closed model.")
            return
        try:
            local = await self.fetch_local_models()
        except Exception as exc:
            raise ModelUnavailable(f"Local model server is unreachable: {exc}") from None
        if model not in local:
            raise ModelUnavailable(
                f"'{model}' is not available on the local server. "
                f"Pull it first (ollama pull {model})."
            )
