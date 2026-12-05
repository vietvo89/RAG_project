# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Python 3.12. The project is `src/rag` (hatchling, `pyproject.toml`); tests live in `tests/`.

```bash
# Setup (either works; uv.lock is the pinned resolution the Dockerfile uses)
uv sync --all-extras                       # or: pip install -e ".[local,pdf]" pytest pytest-asyncio ruff mypy

make lint      # ruff check, ruff format --check, mypy src
make test      # uv run pytest -q
python -m pytest -q                        # same, inside an activated venv

# Single test
python -m pytest tests/test_graph.py::test_ungrounded_answer_is_replaced_after_regeneration -q
python -m pytest tests/test_api.py -q      # one file

make run       # uvicorn with --reload on :8000 (needs Qdrant and keys in .env)
make ingest TENANT=demo PATHS="data/sample"
python -m rag.eval.run_eval --tenant demo --min-hit-rate 0.8        # retrieval gate
python -m rag.eval.run_eval --tenant demo --e2e --min-e2e-rate 0.7  # needs a real LLM
docker compose up -d --build
```

Tests need no network, Docker, or API keys. They use `FakeListChatModel` and in-memory fakes
(`tests/fakes.py`), plus Qdrant's in-process `:memory:` mode for `tests/test_store_local.py`.

## Architecture: the big picture

**Composition root.** `rag.api.main.create_app` is the factory (`uvicorn ... --factory`). Its
lifespan builds `Components` via `rag.container.build_components` (Qdrant client, embedders,
reranker, LLM, `VectorStore`, `HybridRetriever`, `IngestionPipeline`) and the checkpointer via
`build_checkpointer`. Then it compiles the graph and stores a `RagService` on `app.state`. Tests
inject a prebuilt `Components` through the same factory, which skips the real construction. The
CLI (`rag.ingestion.cli`) and the eval harness reuse `build_components` directly.

**Provider switches are a config-driven factory.** `config.Settings` (pydantic-settings, reads
`.env`) has `llm_provider`, `embed_provider`, and `rerank_provider` switches. Its validator enforces
the keys each mode needs, so misconfiguration fails at startup. The factories live in
`providers/`: `build_chat_model`, `build_embedders` (dense is closed or local, sparse BM25 is always
local), `build_reranker` (returns `None` for `none`). Local providers import fastembed lazily.

**The agent is a LangGraph state machine.** Topology is in `graph/builder.py`, node logic in
`graph/nodes.py` (`RagNodes`, dependencies in `GraphDeps`), prompts in `graph/prompts.py`, and state
in `graph/state.py`. The path is:

`guard_input → route → rewrite → retrieve → rerank → grade → generate → check_grounding → finalize`

- `route` can skip retrieval entirely (`needs_retrieval=false`), which sends the flow straight to
  `generate`.
- `grade` loops back to `rewrite` while `retrieval_attempts < max_retrieval_attempts`. After that it
  refuses with `NO_ANSWER`.
- `check_grounding` loops back to `generate` while `generation_attempts < max_generation_attempts`.
  After that it replaces the answer with `UNGROUNDED`.

Both loop bounds are settings, read in `builder.py`. Every LLM-produced JSON has a fallback in
`nodes.py`. Grading fails open (keeps all candidates), and grounding fails closed (unparseable means
not grounded).

**Per-turn state vs. persisted state.** `RagService._turn_input` resets the per-turn fields on every
call (candidates, relevant, attempt counters, answer, grounded, and so on). The only accumulating
field is `turns`, which uses an `operator.add` reducer. `finalize` appends to it, and the
checkpointer persists it per thread. Any new per-turn field must also be added to `_turn_input`,
or it will carry stale values from the previous turn.

**Service vs. HTTP.** `rag/service.py` (`RagService`) is the only code that calls the compiled
graph. `events()` is an async generator over `stream_mode="updates"`, and `answer()` drains it into
an `AnswerResult` with a `trace` of node names. `api/routes.py` maps these to JSON or SSE
(`thread`, `node`, `result`, `done`, `error`). Routes stay thin; keep business logic out of them.

**Tenant isolation is enforced in three places.** The API key is resolved to a tenant by
`api/auth.py`, and the request body cannot override it. `RagService._config` prefixes the
LangGraph `thread_id` with the tenant, so threads cannot be shared across tenants. Every Qdrant
query carries a `tenant_id` filter (`VectorStore._tenant_filter`). Changing any of these three
needs a cross-tenant test.

**Ingestion is idempotent and replace-safe.** `ingestion/pipeline.py` derives `doc_id` from
`(tenant, source)`. It stores a `doc_hash` over text plus metadata, and it skips documents whose hash
is unchanged. Chunk point ids are `uuid5` over doc, index, and chunk hash. The write order is
upsert new points first, then `VectorStore.delete_stale` removes old ones, so a document is never
empty mid-update. `delete_stale` refuses an empty `keep_ids`, which would otherwise wipe the
document.

**Retrieval.** `retrieval.py` embeds each query (dense and sparse), runs `hybrid_search` per query
concurrently, and merges the result lists with Reciprocal Rank Fusion (`merge_candidates`). The
store-level fusion is also RRF (`models.FusionQuery`).

**Startup safety.** `VectorStore.ensure_collection` checks the dense vector dimension against the
configured embedder, and it compares `embed_model` in a sample point's payload. A mismatch raises,
so a collection built with one embedder cannot be silently queried with another. Switching embedders
means a new `QDRANT_COLLECTION`.

**Checkpointer.** `build_checkpointer` uses Postgres (`AsyncPostgresSaver`) when `DATABASE_URL` is
set, and `MemorySaver` otherwise. Tests always use `MemorySaver`.

## Gotchas

- **Model names must be in fastembed's supported list.** `BAAI/bge-m3` is not, and the default
  local embedder fails at startup. Check `TextEmbedding.list_supported_models()` before changing a
  default.
- **LangChain constructor kwargs are passed via `dict[str, Any]`** in `providers/llm.py`. Field
  aliases differ across `langchain-*` versions (`model` vs `model_name`, `max_tokens` vs
  `max_tokens_to_sample`), and this keeps mypy quiet. Keep that pattern when adding parameters.
- **Only `REWRITE_SYSTEM` goes through `str.format`.** Its JSON example is written with doubled
  braces. The other prompt constants are plain strings, so do not double their braces. Prompt prose
  is exempt from E501 via `per-file-ignores` in `pyproject.toml`.
- **`Settings(...)` in tests needs `_env_file=None`.** Otherwise a developer's `.env` leaks into
  tests. The `settings` fixture in `tests/conftest.py` already does this.
- **Qdrant local mode prints a payload-index warning** when the store is created. This is expected
  with `:memory:`.
- **The Dockerfile uses `uv sync --frozen`.** After any dependency change in `pyproject.toml`, run
  `uv lock` or the image build fails.
- **The eval harness uses one thread per question** (`eval-{index}`). Reusing a thread would leak
  conversation history from earlier items into later answers.
