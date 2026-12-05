"""Graph nodes. Every LLM call has a deterministic fallback so malformed model output degrades the
answer instead of crashing the request."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel

from rag.config import Settings
from rag.graph.prompts import (
    FEEDBACK_BLOCK,
    GENERATE_SYSTEM,
    GENERATE_USER,
    GRADE_SYSTEM,
    GRADE_USER,
    GROUND_SYSTEM,
    GROUND_USER,
    NO_ANSWER,
    REFUSAL_BLOCKED,
    RETRY_BLOCK,
    REWRITE_SYSTEM,
    REWRITE_USER,
    ROUTE_SYSTEM,
    ROUTE_USER,
    UNGROUNDED,
)
from rag.graph.state import GraphState, Turn
from rag.guardrails import check_input
from rag.llm_utils import complete, parse_json
from rag.providers.reranker import Reranker
from rag.retrieval import Candidate

log = logging.getLogger(__name__)


class Searcher(Protocol):
    async def search(
        self, queries: list[str], tenant_id: str, limit: int | None = None
    ) -> list[Candidate]: ...


@dataclass(frozen=True)
class GraphDeps:
    llm: BaseChatModel
    searcher: Searcher
    reranker: Reranker | None
    settings: Settings


def _safe_json(text: str) -> Any:
    try:
        return parse_json(text)
    except ValueError:
        return None


def _history(turns: Sequence[Turn], max_turns: int) -> str:
    recent = list(turns)[-max_turns * 2 :]
    if not recent:
        return "(none)"
    label = {"user": "User", "assistant": "Assistant"}
    return "\n".join(f"{label.get(t['role'], t['role'])}: {t['content']}" for t in recent)


def _context(docs: Sequence[dict[str, Any]]) -> str:
    if not docs:
        return "(no documents)"
    return "\n\n".join(
        f"[{i}] (source: {d['source']})\n{d['text']}" for i, d in enumerate(docs, start=1)
    )


def _parse_queries(raw: str, fallback: str, limit: int) -> list[str]:
    data = _safe_json(raw)
    items = data.get("queries") if isinstance(data, dict) else data
    queries: list[str] = []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, str) and item.strip() and item.strip() not in queries:
                queries.append(item.strip())
    return queries[:limit] or [fallback]


def extract_citations(answer: str, docs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map [n] markers in the answer back to the documents they reference."""
    cited: list[int] = []
    for match in re.finditer(r"\[(\d+)\]", answer):
        n = int(match.group(1))
        if 1 <= n <= len(docs) and n not in cited:
            cited.append(n)
    return [
        {
            "index": n,
            "source": docs[n - 1]["source"],
            "chunk_id": docs[n - 1]["chunk_id"],
            "snippet": docs[n - 1]["text"][:300],
        }
        for n in cited
    ]


class RagNodes:
    def __init__(self, deps: GraphDeps) -> None:
        self._llm = deps.llm
        self._searcher = deps.searcher
        self._reranker = deps.reranker
        self._s = deps.settings

    async def guard_input(self, state: GraphState) -> dict[str, Any]:
        verdict = check_input(state["question"], self._s.max_query_chars)
        if verdict.allowed:
            return {"blocked": False}
        log.warning(
            "input_blocked", extra={"reason": verdict.reason, "tenant_id": state.get("tenant_id")}
        )
        return {"blocked": True, "answer": REFUSAL_BLOCKED}

    async def route(self, state: GraphState) -> dict[str, Any]:
        raw = await complete(
            self._llm,
            ROUTE_SYSTEM,
            ROUTE_USER.format(
                history=_history(state.get("turns", []), self._s.max_history_turns),
                question=state["question"],
            ),
        )
        needs = True  # fail open: when unsure, retrieve
        data = _safe_json(raw)
        if isinstance(data, dict) and isinstance(data.get("needs_retrieval"), bool):
            needs = data["needs_retrieval"]
        return {"needs_retrieval": needs, "relevant": []}

    async def rewrite(self, state: GraphState) -> dict[str, Any]:
        attempts = state.get("retrieval_attempts", 0) + 1
        previous = state.get("queries", []) if attempts > 1 else []
        retry_block = ""
        if previous:
            retry_block = RETRY_BLOCK.format(
                previous=", ".join(previous),
                feedback=state.get("retrieval_feedback") or "no relevant documents",
            )
        raw = await complete(
            self._llm,
            REWRITE_SYSTEM.format(max_queries=self._s.max_queries),
            REWRITE_USER.format(
                history=_history(state.get("turns", []), self._s.max_history_turns),
                question=state["question"],
                retry_block=retry_block,
            ),
        )
        queries = _parse_queries(raw, fallback=state["question"], limit=self._s.max_queries)
        return {"queries": queries, "retrieval_attempts": attempts}

    async def retrieve(self, state: GraphState) -> dict[str, Any]:
        hits = await self._searcher.search(
            state.get("queries", []), state["tenant_id"], limit=self._s.retrieval_top_k
        )
        return {"candidates": [asdict(c) for c in hits]}

    async def rerank(self, state: GraphState) -> dict[str, Any]:
        candidates = state.get("candidates", [])
        if not candidates:
            return {"candidates": []}
        if self._reranker is None:
            return {"candidates": candidates[: self._s.rerank_top_n]}
        ranked = await self._reranker.rerank(
            state["question"], [c["text"] for c in candidates], top_n=self._s.rerank_top_n
        )
        return {"candidates": [{**candidates[i], "score": score} for i, score in ranked]}

    async def grade(self, state: GraphState) -> dict[str, Any]:
        candidates = state.get("candidates", [])
        relevant: list[dict[str, Any]] = []
        if candidates:
            listing = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(candidates, 1))
            raw = await complete(
                self._llm,
                GRADE_SYSTEM,
                GRADE_USER.format(question=state["question"], documents=listing),
            )
            try:
                data = parse_json(raw)
                picked = {int(n) for n in data["relevant"]}
            except (ValueError, TypeError, KeyError):
                log.warning("grader_output_unparseable")  # fail open: keep everything
                picked = set(range(1, len(candidates) + 1))
            relevant = [c for i, c in enumerate(candidates, 1) if i in picked]

        update: dict[str, Any] = {"relevant": relevant}
        if not relevant:
            update["retrieval_feedback"] = "the retrieved documents were not relevant"
            if state.get("retrieval_attempts", 0) >= self._s.max_retrieval_attempts:
                update.update(answer=NO_ANSWER, citations=[])
        return update

    async def generate(self, state: GraphState) -> dict[str, Any]:
        docs = state.get("relevant", [])
        feedback = state.get("grounding_feedback", "")
        feedback_block = FEEDBACK_BLOCK.format(feedback=feedback) if feedback else ""
        answer = await complete(
            self._llm,
            GENERATE_SYSTEM,
            GENERATE_USER.format(
                history=_history(state.get("turns", []), self._s.max_history_turns),
                context=_context(docs),
                feedback_block=feedback_block,
                question=state["question"],
            ),
        )
        return {
            "answer": answer.strip(),
            "generation_attempts": state.get("generation_attempts", 0) + 1,
        }

    async def check_grounding(self, state: GraphState) -> dict[str, Any]:
        docs = state.get("relevant", [])
        if not docs:
            # Conversational answer with no retrieval: nothing to ground against.
            return {"grounded": True, "grounding_feedback": ""}
        raw = await complete(
            self._llm,
            GROUND_SYSTEM,
            GROUND_USER.format(context=_context(docs), answer=state.get("answer", "")),
        )
        data = _safe_json(raw)
        if isinstance(data, dict) and isinstance(data.get("grounded"), bool):
            return {
                "grounded": data["grounded"],
                "grounding_feedback": str(data.get("reason", "")),
            }
        # Conservative: an unverifiable answer is not a grounded answer.
        return {"grounded": False, "grounding_feedback": "verification output was unparseable"}

    async def finalize(self, state: GraphState) -> dict[str, Any]:
        docs = state.get("relevant", [])
        answer = state.get("answer") or NO_ANSWER
        if docs and not state.get("grounded", False) and not state.get("blocked", False):
            answer = UNGROUNDED
        citations = extract_citations(answer, docs) if docs else []
        return {
            "answer": answer,
            "citations": citations,
            "turns": [
                {"role": "user", "content": state["question"]},
                {"role": "assistant", "content": answer},
            ],
        }
