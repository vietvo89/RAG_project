"""Command-line ingestion: python -m rag.ingestion.cli --tenant acme ./docs/*.md"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from rag.config import get_settings
from rag.container import build_components
from rag.ingestion.loaders import SourceDocument, iter_paths, load_file
from rag.logging_setup import configure_logging

log = logging.getLogger(__name__)


async def _run(paths: list[Path], tenant: str) -> int:
    settings = get_settings()
    components = await build_components(settings)
    try:
        documents: list[SourceDocument] = []
        failed = 0
        for path in iter_paths(paths):
            try:
                documents.append(load_file(path, tenant))
            except Exception:
                failed += 1
                log.exception("load_failed", extra={"path": str(path)})
        report = await components.ingestion.ingest(documents)
        print(json.dumps({**asdict(report), "load_failures": failed}, indent=2))
        return 1 if failed else 0
    finally:
        await components.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG index.")
    parser.add_argument("paths", nargs="+", type=Path, help="Files or directories to ingest")
    parser.add_argument("--tenant", required=True, help="Tenant that owns these documents")
    args = parser.parse_args(argv)
    configure_logging(get_settings().log_level)
    return asyncio.run(_run(args.paths, args.tenant))


if __name__ == "__main__":
    sys.exit(main())
