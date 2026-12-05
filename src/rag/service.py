"""Application service: the only place that talks to the compiled graph."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph


@dataclass
class AnswerResult:
    thread_id: str
    answer: str
    grounded: bool
    citations: list[dict[str, Any]]
    context: list[dict[str, Any]] = field(default_factory=list)
    grounding_feedback: str = ""
    trace: list[str] = field(default_factory=list)


class RagService:
    def __init__(self, graph: CompiledStateGraph[Any, Any, Any, Any]) -> None:
        self._graph = graph

    @staticmethod
    def _config(tenant_id: str, thread_id: str) -> RunnableConfig:
        # Namespace threads by tenant so a client can never read another tenant's conversation.
        return {
            "configurable": {"thread_id": f"{tenant_id}:{thread_id}"},
            "recursion_limit": 25,
        }

    @staticmethod
    def _turn_input(question: str, tenant_id: str) -> dict[str, Any]:
        return {
            "question": question,
            "tenant_id": tenant_id,
            "blocked": False,
            "needs_retrieval": True,
            "queries": [],
            "candidates": [],
            "relevant": [],
            "retrieval_attempts": 0,
            "retrieval_feedback": "",
            "generation_attempts": 0,
            "answer": "",
            "grounded": False,
            "grounding_feedback": "",
            "citations": [],
        }

    async def events(
        self, question: str, tenant_id: str, thread_id: str
    ) -> AsyncIterator[dict[str, Any]]:
        config = self._config(tenant_id, thread_id)
        async for update in self._graph.astream(
            self._turn_input(question, tenant_id), config=config, stream_mode="updates"
        ):
            for node in update:
                yield {"type": "node", "node": node}
        state = (await self._graph.aget_state(config)).values
        yield {
            "type": "result",
            "thread_id": thread_id,
            "answer": state.get("answer", ""),
            "grounded": bool(state.get("grounded", False)),
            "citations": state.get("citations", []),
            "context": state.get("relevant", []),
            "grounding_feedback": state.get("grounding_feedback", ""),
        }

    async def answer(self, question: str, tenant_id: str, thread_id: str) -> AnswerResult:
        trace: list[str] = []
        result: dict[str, Any] | None = None
        async for event in self.events(question, tenant_id, thread_id):
            if event["type"] == "node":
                trace.append(event["node"])
            elif event["type"] == "result":
                result = event
        if result is None:
            raise RuntimeError("graph produced no result")
        return AnswerResult(
            thread_id=thread_id,
            answer=result["answer"],
            grounded=result["grounded"],
            citations=result["citations"],
            context=result["context"],
            grounding_feedback=result["grounding_feedback"],
            trace=trace,
        )
