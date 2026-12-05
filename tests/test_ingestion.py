from rag.ingestion.chunking import chunk_text
from rag.ingestion.loaders import SourceDocument, iter_paths, load_file
from rag.ingestion.pipeline import stable_doc_id
from tests.fakes import FakeStore, make_ingestion

LONG = "\n\n".join(f"Section {i}. " + "Policy text sentence. " * 20 for i in range(6))


def _doc(text: str, tenant: str = "acme") -> SourceDocument:
    return SourceDocument(source="policies/pto.md", text=text, tenant_id=tenant)


async def test_first_ingest_writes_chunks_and_tags_tenant():
    store = FakeStore()
    report = await make_ingestion(store).ingest([_doc(LONG)])
    assert report.documents_ingested == 1 and report.chunks_written > 1
    assert len(store.points) == report.chunks_written
    assert all(p.payload["tenant_id"] == "acme" for p in store.points.values())


async def test_reingest_unchanged_document_is_a_noop():
    store = FakeStore()
    pipeline = make_ingestion(store)
    await pipeline.ingest([_doc(LONG)])
    before = store.upserts
    report = await pipeline.ingest([_doc(LONG)])
    assert report.documents_skipped == 1 and report.chunks_written == 0
    assert store.upserts == before


async def test_changed_document_replaces_stale_chunks():
    store = FakeStore()
    pipeline = make_ingestion(store)
    await pipeline.ingest([_doc(LONG)])
    shorter = "Only one short paragraph now."
    await pipeline.ingest([_doc(shorter)])
    assert len(store.points) == 1
    assert next(iter(store.points.values())).payload["text"] == shorter


async def test_same_source_in_two_tenants_is_isolated():
    store = FakeStore()
    pipeline = make_ingestion(store)
    await pipeline.ingest([_doc("Acme text", "acme"), _doc("Globex text", "globex")])
    assert len(store.points) == 2
    assert stable_doc_id("acme", "x") != stable_doc_id("globex", "x")


async def test_empty_document_is_skipped():
    report = await make_ingestion(FakeStore()).ingest([_doc("   \n  ")])
    assert report.documents_skipped == 1 and report.chunks_written == 0


def test_chunking_respects_size_and_drops_blank_chunks():
    chunks = chunk_text(LONG, chunk_size=200, chunk_overlap=20)
    assert all(0 < len(c) <= 200 for c in chunks)


def test_loader_reads_markdown_and_rejects_unknown_types(tmp_path):
    md = tmp_path / "a.md"
    md.write_text("# Title\nBody", encoding="utf-8")
    doc = load_file(md, "acme")
    assert "Body" in doc.text and doc.metadata["filename"] == "a.md"
    bad = tmp_path / "a.exe"
    bad.write_text("x")
    assert list(iter_paths([tmp_path])) == [md]
