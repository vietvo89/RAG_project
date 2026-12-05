"""Graph state. Per-turn fields are reset by the service on every invocation; `turns` accumulates
and is persisted by the checkpointer, which gives multi-turn memory per thread."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class Turn(TypedDict):
    role: str
    content: str


class GraphState(TypedDict, total=False):
    question: str
    tenant_id: str
    turns: Annotated[list[Turn], operator.add]

    blocked: bool
    needs_retrieval: bool
    queries: list[str]
    retrieval_attempts: int
    retrieval_feedback: str
    candidates: list[dict[str, Any]]
    relevant: list[dict[str, Any]]

    answer: str
    generation_attempts: int
    grounded: bool
    grounding_feedback: str
    citations: list[dict[str, Any]]
