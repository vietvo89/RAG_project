"""Graph topology.

    START -> guard_input -> route -> [rewrite -> retrieve -> rerank -> grade] -> generate
                                                 ^          |                    |
                                                 +-- retry -+        check_grounding
                                                                       |        |
                                                       retry generate <        v
                                                                            finalize -> END

Loops are bounded by max_retrieval_attempts and max_generation_attempts.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag.graph.nodes import GraphDeps, RagNodes
from rag.graph.state import GraphState


def build_graph(
    deps: GraphDeps, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    nodes = RagNodes(deps)
    s = deps.settings

    def after_guard(state: GraphState) -> str:
        return "finalize" if state.get("blocked") else "route"

    def after_route(state: GraphState) -> str:
        return "rewrite" if state.get("needs_retrieval", True) else "generate"

    def after_grade(state: GraphState) -> str:
        if state.get("relevant"):
            return "generate"
        if state.get("retrieval_attempts", 0) < s.max_retrieval_attempts:
            return "rewrite"
        return "finalize"

    def after_grounding(state: GraphState) -> str:
        if state.get("grounded", False):
            return "finalize"
        if state.get("generation_attempts", 0) < s.max_generation_attempts:
            return "generate"
        return "finalize"

    graph: StateGraph[Any, Any, Any, Any] = StateGraph(GraphState)
    graph.add_node("guard_input", nodes.guard_input)
    graph.add_node("route", nodes.route)
    graph.add_node("rewrite", nodes.rewrite)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("rerank", nodes.rerank)
    graph.add_node("grade", nodes.grade)
    graph.add_node("generate", nodes.generate)
    graph.add_node("check_grounding", nodes.check_grounding)
    graph.add_node("finalize", nodes.finalize)

    graph.add_edge(START, "guard_input")
    graph.add_conditional_edges(
        "guard_input", after_guard, {"route": "route", "finalize": "finalize"}
    )
    graph.add_conditional_edges(
        "route", after_route, {"rewrite": "rewrite", "generate": "generate"}
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "grade")
    graph.add_conditional_edges(
        "grade",
        after_grade,
        {"generate": "generate", "rewrite": "rewrite", "finalize": "finalize"},
    )
    graph.add_edge("generate", "check_grounding")
    graph.add_conditional_edges(
        "check_grounding",
        after_grounding,
        {"finalize": "finalize", "generate": "generate"},
    )
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer, name="rag_agent")
