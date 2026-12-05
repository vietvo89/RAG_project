"""Evaluation harness with a CI gate.

Retrieval metric (always): hit@k = share of questions whose expected source appears in the top-k.
End-to-end metric (--e2e): share of answers containing every `must_contain` phrase, and grounded.

Usage: python -m rag.eval.run_eval --tenant demo --min-hit-rate 0.8 [--e2e]
Exit code 1 when a threshold is missed, so CI can gate on it.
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

DEFAULT_DATASET = Path(__file__).with_name("dataset.jsonl")


def load_dataset(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


async def run(dataset: list[dict[str, Any]], tenant: str, k: int, e2e: bool) -> dict[str, Any]:
    settings = get_settings()
    comps = await build_components(settings)
    service = (
        RagService(
            build_graph(
                GraphDeps(comps.llm, comps.retriever, comps.reranker, settings),
                checkpointer=MemorySaver(),
            )
        )
        if e2e
        else None
    )
    hits = 0
    e2e_pass = 0
    details: list[dict[str, Any]] = []
    try:
        for index, item in enumerate(dataset):
            candidates = await comps.retriever.search([item["question"]], tenant, limit=k)
            sources = [c.source for c in candidates]
            hit = any(item["expected_source"] in s for s in sources)
            hits += int(hit)
            row: dict[str, Any] = {"question": item["question"], "retrieval_hit": hit}
            if service is not None:
                # One thread per item so earlier questions cannot leak into later answers.
                result = await service.answer(item["question"], tenant, thread_id=f"eval-{index}")
                phrases = item.get("must_contain", [])
                ok = all(p.lower() in result.answer.lower() for p in phrases) and result.grounded
                e2e_pass += int(ok)
                row.update(answer=result.answer, e2e_pass=ok)
            details.append(row)
    finally:
        await comps.close()
    total = len(dataset) or 1
    return {
        "items": len(dataset),
        "hit_rate": round(hits / total, 3),
        "e2e_pass_rate": round(e2e_pass / total, 3) if e2e else None,
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answer quality.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--tenant", default="demo")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--e2e", action="store_true", help="also run the full agent (needs LLM)")
    parser.add_argument("--min-hit-rate", type=float, default=0.8)
    parser.add_argument("--min-e2e-rate", type=float, default=0.7)
    args = parser.parse_args(argv)

    report = asyncio.run(run(load_dataset(args.dataset), args.tenant, args.k, args.e2e))
    print(json.dumps(report, indent=2))
    failed = report["hit_rate"] < args.min_hit_rate
    if args.e2e and report["e2e_pass_rate"] < args.min_e2e_rate:
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
