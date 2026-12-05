"""File loaders. Each supported file becomes a SourceDocument with a stable source identifier."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | PDF_SUFFIXES


@dataclass(frozen=True)
class SourceDocument:
    source: str
    text: str
    tenant_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


def iter_paths(paths: Iterable[Path]) -> Iterator[Path]:
    for path in paths:
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_SUFFIXES:
                    yield child
        elif path.is_file():
            yield path
        else:
            raise FileNotFoundError(path)


def load_file(path: Path, tenant_id: str) -> SourceDocument:
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        text = path.read_text(encoding="utf-8", errors="replace")
    elif suffix in PDF_SUFFIXES:
        from pypdf import PdfReader  # optional dependency: rag-service[pdf]

        reader = PdfReader(str(path))
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        raise ValueError(f"Unsupported file type: {path}")
    return SourceDocument(
        source=path.as_posix(),
        text=text,
        tenant_id=tenant_id,
        metadata={"filename": path.name, "suffix": suffix},
    )
