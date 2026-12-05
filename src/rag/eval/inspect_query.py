"""Debug one question end to end: shows every retrieved chunk, what the reranker and grader kept,
each generated answer, and the judge's verdict. Read-only; does not change any state.

Usage:
    python -m rag.eval.inspect_query "What is the main contribution of ...?" --tenant demo
    python -m rag.eval.inspect_query "..." --out debug.json   # also save everything as JSON
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from rag.config import get_settings
from rag.container import build_components
from rag.graph.builder import build_graph
from rag.graph.nodes import GraphDeps
from rag.service import RagService

SEP = "=" * 100


def _chunk_line(rank: int, c: dict[str, Any]) -> str:
    chunk_index = c.get("metadata", {}).get("chunk_index", "?")
    return (
        f"[{rank}] score={c.get('score', 0):.4f} source={c['source']} "
        f"chunk_index={chunk_index} chunk_id={c['chunk_id']}"
    )


def _print_chunks(title: str, chunks: list[dict[str, Any]]) -> None:
    print(f"\n{title} ({len(chunks)})")
    for rank, c in enumerate(chunks, start=1):
        print(f"\n--- {_chunk_line(rank, c)}")
        print(c["text"])


async def inspect(question: str, tenant: str, thread_id: str) -> dict[str, Any]:
    settings = get_settings()
    comps = await build_components(settings)
    graph = build_graph(
        GraphDeps(comps.llm, comps.retriever, comps.reranker, settings),
        checkpointer=MemorySaver(),
    )
    config = RagService._config(tenant, thread_id)
    record: dict[str, Any] = {"question": question, "tenant": tenant, "stages": []}
    try:
        # "updates" yields only what each node returned, so every stage is visible in order.
        async for update in graph.astream(
            RagService._turn_input(question, tenant), config=config, stream_mode="updates"
        ):
            for node, delta in update.items():
                record["stages"].append({"node": node, "output": delta})
                _print_stage(node, delta)
    finally:
        await comps.close()
    return record


def _print_stage(node: str, delta: dict[str, Any]) -> None:
    print(f"\n{SEP}\nSTAGE: {node}\n{SEP}")
    if node == "rewrite":
        print("queries:", json.dumps(delta.get("queries"), ensure_ascii=False))
    elif node == "route":
        print("needs_retrieval:", delta.get("needs_retrieval"))
    elif node == "retrieve":
        _print_chunks(
            "RETRIEVED (fused across queries, before rerank)", delta.get("candidates", [])
        )
    elif node == "rerank":
        _print_chunks("AFTER RERANK (sent to grader)", delta.get("candidates", []))
    elif node == "grade":
        _print_chunks("KEPT BY GRADER (sent to generation)", delta.get("relevant", []))
        if delta.get("retrieval_feedback"):
            print("retrieval_feedback:", delta["retrieval_feedback"])
    elif node == "generate":
        print("ANSWER:\n" + str(delta.get("answer", "")))
    elif node == "check_grounding":
        print("grounded:", delta.get("grounded"))
        print("judge reason:", delta.get("grounding_feedback"))
    elif node == "finalize":
        print("FINAL ANSWER:\n" + str(delta.get("answer", "")))
        print("citations:", json.dumps(delta.get("citations", []), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(delta, ensure_ascii=False, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect the RAG pipeline for one question.")
    parser.add_argument("question")
    parser.add_argument("--tenant", default="demo")
    parser.add_argument("--out", type=Path, help="also write the full record as JSON")
    args = parser.parse_args(argv)

    record = asyncio.run(inspect(args.question, args.tenant, thread_id="inspect"))
    if args.out:
        args.out.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str))
        print(f"\nSaved full record to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
