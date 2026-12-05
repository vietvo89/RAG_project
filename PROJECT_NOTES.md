# RAG Project: Work Summary and Lessons

This note records what was built, what was decided and why, the problems we hit, and what is
still open. For how to run and use the system, see [README.md](README.md). For day-to-day
development guidance, see [CLAUDE.md](CLAUDE.md).

## 1. What was built

A local-first retrieval-augmented generation service for research papers.

- **Agent (LangGraph):** guard, route, rewrite, retrieve, rerank, grade, generate, judge grounding,
  finalize. Retrieval and generation loops are bounded.
- **Models:** LLM, embeddings, and reranker can each be closed (hosted) or local. The current setup
  is fully local: Ollama (`qwen2.5:7b-instruct`), fastembed (`BAAI/bge-large-en-v1.5`), and
  `BAAI/bge-reranker-v2-m3`.
- **Storage:** Qdrant holds dense and BM25 sparse vectors plus chunk text. Postgres for
  conversation memory is optional and currently off.
- **Access:** FastAPI (query, streaming, ingest, models, health, metrics), a CLI for ingestion, an
  evaluation harness, a single-question inspection script, and a Streamlit chat GUI.
- **Tests:** 40 unit and integration tests, all passing. Ruff and mypy are clean.

Current status: the system answers questions over the indexed papers. The Transformer-Squared test
question returned a grounded, correctly cited answer. Quality beyond that single question is not
yet measured.

## 2. Key decisions

| Decision | Reason |
|---|---|
| LangGraph for the agent | Explicit state, bounded loops, checkpointing, and streaming per node |
| Every model swappable, open or closed | You asked for local models, and closed APIs should stay available |
| Hybrid search (dense + BM25) with RRF | Dense alone misses exact terms such as model names and acronyms |
| Judge fails closed | An unverified answer is refused rather than shown as fact |
| Tenant from the API key, never the request | Prevents one client from reading another's documents or conversations |
| Upsert before delete on re-ingest | A document is never empty mid-update |
| Per-request model and settings | Lets the GUI compare models without restarting the server |
| Graph cache keyed by option set | Building a graph per request is wasteful; the cache is bounded |

## 3. Deviations from the original plan

These were agreed or discovered along the way. The README reflects the current state.

- **Embedding model:** `BAAI/bge-m3` (planned) was replaced with `BAAI/bge-large-en-v1.5`. fastembed
  does not support bge-m3, and the default would crash at startup. bge-large is English-only; for
  other languages, use `intfloat/multilingual-e5-large`, which needs query and passage prefixes that
  are not implemented yet.
- **Reranker:** `BAAI/bge-reranker-v2-m3` (the planned model, which fastembed supports) instead of
  the base variant.
- **Not built:** Redis caching and rate limiting, OpenTelemetry (LangSmith or Langfuse environment
  variables are documented instead), RAGAS (replaced by retrieval hit-rate and keyword checks),
  and the `make reindex` target (re-indexing means a new `QDRANT_COLLECTION`).
- **Added beyond the plan:** the inspection script, the model list and per-request options in the
  API, returning retrieved context and the judge's reason, and the Streamlit GUI.

## 4. Problems we hit and what they taught us

**Verify model names against the library before using them as defaults.** The `bge-m3` default
looked fine in code review and tests, because tests inject fake embedders. The real failure
appeared only when the model was loaded. Check `list_supported_models()` for every model name in
the config.

**Passing tests did not prove the Qdrant code worked.** The unit tests use an in-memory fake store,
so they do not exercise the real client. Qdrant's in-process `:memory:` mode fixed that, and it
caught a bug in one of our own tests: the embedder guard needs at least one point in the
collection to compare against. Keep at least one test that runs against the real client library.

**Judge refusals have two different causes.**
- `NO_ANSWER` ("could not find information") means retrieval or grading found nothing.
- `UNGROUNDED` ("not fully supported") means an answer was generated but the judge rejected it.

Which one you see tells you which part to tune. Retrieval settings do not fix `UNGROUNDED`. A
small judge model usually does. The trace and the retrieved-context view show which case it is.

**A small judge model causes false refusals.** Qwen2.5 7B is the weakest component. Structured
JSON output is sometimes malformed, and the code treats malformed output as "not grounded". That is
the intended safe default, but it means refusals rise with a weak judge. Measure with
`run_eval --e2e` before trusting a model.

**Match the setting to the failure before tuning.** Retrieval settings such as
`MAX_RETRIEVAL_ATTEMPTS` only help when retrieval finds nothing, so they cannot fix a judge
rejection. Diagnose from the trace before changing any setting.

**Settings are read at startup.** Editing `.env` does nothing until the API restarts. `--reload`
watches code files only. An old API process left running on port 8000 kept serving the previous
code after we changed the API, so check which process answers before debugging a "missing"
feature.

**Streamlit does not read `.env`.** It needs `RAG_API_URL` and `RAG_API_KEY` exported in the
shell, or values typed into the sidebar.

**Test settings must not read a real `.env`.** Construct `Settings(_env_file=None, ...)` in tests.
Otherwise a developer's keys and providers change test results.

**Prompt templates use `str.format`.** Only one template is formatted. Literal JSON braces in the
others would break formatting, so braces are doubled only where formatting is applied. Check this
whenever a prompt is edited.

**Type checkers and SDK aliases clash.** LangChain constructor parameter names vary between
versions (`model` vs `model_name`). Passing them through a typed dict satisfies mypy and works at
runtime. Verify constructor arguments by actually constructing the object.

**Docker needs group membership on Linux.** `permission denied` on the Docker socket means the
user is not in the `docker` group. Adding the user fixes it, but the group is effectively root
access, so only do this on a personal machine.

**Ollama version matters for the API.** The local server here is version 0.5.4. The OpenAI-compatible
endpoints and `/v1/models` work with it, but test any upgrade against the same models.

**Qdrant local mode ignores payload indexes.** It prints a warning. This is expected for
in-memory tests and does not affect the server.

### 4.1 Error and fix register

Every error we hit during the work, with the fix that resolved it or the fix to apply.

| # | Error or symptom | Cause | Fix |
|---|---|---|---|
| 1 | `pip install -e` failed: "Readme file does not exist" | `pyproject.toml` referenced a README that did not exist yet | Create the README before installing |
| 2 | mypy: wrong argument types for `ChatAnthropic` and `ChatOpenAI` | Field aliases differ between LangChain versions; `api_key` expects `SecretStr` | Pass constructor arguments through a typed dict, and verify by constructing the object |
| 3 | mypy: `Optional` vector params and `HasIdCondition` list type | Qdrant SDK types are stricter than the code | Explicit `None` checks; annotate ID lists as `list[int \| str \| UUID]` |
| 4 | `SecretStr` passed where a `str` was expected | Passing `reveal()` output to SDKs that take `SecretStr` | Pass the `SecretStr` object itself |
| 5 | Store guard test did not raise | Test collection was empty, so there was nothing to compare | Insert one point before testing the guard |
| 6 | `run_eval` answers leaked between questions | Every item reused the same conversation thread | One thread per item (`eval-{index}`) |
| 7 | A graph test assertion always passed | `assert x == a or x` is always true | Assert the exact expected value |
| 8 | Default local embedder crashed at startup | `BAAI/bge-m3` is not in fastembed's supported list | Use `BAAI/bge-large-en-v1.5`; check `list_supported_models()` |
| 9 | `uv` command not found, so `uv lock` failed | `uv` was installed only inside the venv | Run `.venv/bin/uv lock`, or install `uv` system-wide (`pip install uv`) |
| 10 | Docker: "permission denied ... docker.sock" | User not in the `docker` group | `sudo usermod -aG docker $USER`, then log out and back in |
| 11 | `docker compose config` failed: `.env` missing | `env_file: .env` requires the file to exist | Copy `.env.example` to `.env` before validating |
| 12 | Container could not reach Ollama at `localhost` | Inside Docker, `localhost` is the container itself | Override `LLM_BASE_URL=http://ollama:11434/v1` in the compose `environment` block |
| 13 | Chat answers refused with "could not produce a supported answer" | The 7B judge rejected correct answers, or produced malformed JSON (treated as not grounded) | Read the trace; try a larger judge model; raise generation attempts only if failures are random |
| 14 | Chat answers refused with "could not find information" | No chunk was judged relevant | Raise retrieval top-k; rephrase with the paper's terms |
| 15 | Config change had no effect | API reads `.env` only at startup, and `--reload` watches code only | Restart the API after editing `.env` |
| 16 | Old behavior still served after code changes | A previous API process still held port 8000 | Stop the old process and confirm which process answers before debugging |
| 17 | GUI could not find the API key or URL | Streamlit does not read `.env` | Export `RAG_API_URL` and `RAG_API_KEY` in the shell, or type them in the sidebar |
| 18 | `pkill -f` exited with code 144 | The pattern matched the shell's own command line | Stop processes by PID, found with `pgrep` on the exact command |
| 19 | PDF text came out with no content for some papers | Scanned PDFs have no text layer | Run OCR (for example `ocrmypdf`) before ingesting |
| 20 | PDF text from two-column layouts was out of order | Column text is extracted in the wrong sequence | Accept it for now, or use a layout-aware extractor |
| 21 | Tests picked up a developer's real `.env` | `Settings()` reads `.env` by default | Use `Settings(_env_file=None, ...)` in tests |
| 22 | Prompt formatting broke on literal JSON braces | Only one template goes through `str.format` | Double the braces in that template only |
| 23 | Ruff failures on long lines and unused variables | Style rules, not logic | Wrap lines; remove or use the variable; per-file ignore only for prose |
| 24 | Qdrant prints a payload-index warning | Local in-memory mode ignores payload indexes | Expected for tests; no action |
| 25 | Ollama `qwen2.5:7b-instruct` missing for a request | Model not pulled | `ollama pull qwen2.5:7b-instruct`; the API returns a 400 naming it |
| 26 | API or ingest failed to connect to Qdrant at `localhost:6333` | Qdrant container not running | `docker compose up -d qdrant`; confirm with `curl localhost:6333/collections` |
| 27 | `docker compose` failed: Docker daemon not reachable (not a permission error) | Docker service stopped | Start the service (`sudo systemctl start docker`), then retry |
| 28 | mypy: no matching `astream` overload in the inspection script | Config built as a plain dict, not the `RunnableConfig` type | Use the typed helper `RagService._config(...)` |
| 29 | mypy: `ModelOption(**o)` argument type error | Unpacking a `dict[str, str]` into a model with a `Literal` field | Use `ModelOption.model_validate(o)` |
| 30 | Risk: Docker build would fail after a dependency change | The Dockerfile installs with `uv sync --frozen`, which needs `uv.lock` to match `pyproject.toml` | Run `uv lock` after every dependency edit (done after adding Streamlit) |

## 5. Operating notes

- Start order: Docker (for Qdrant), `ollama serve`, the API, then the GUI.
- The first ingest downloads roughly 3.5 GB of models. Later runs are fast.
- Ingestion is idempotent. Unchanged files are skipped, and changed files replace their old chunks.
- Deleting the Docker volume (`docker compose down -v`) deletes all embeddings. Re-ingest after.
- Keep the API key out of version control. `.env` is already git-ignored. The current key
  `change-me-key` is a placeholder and should be replaced.
- Conversations are in memory unless `DATABASE_URL` is set, so they reset when the API restarts.

## 6. Open items

Ordered by how much they matter for a reliable demo:

1. **Measure answer quality on your own papers.** Write an evaluation file with questions and
   expected sources, then run `run_eval --e2e`. The bundled dataset covers the sample Acme
   documents only.
2. **Try a larger judge model** (`qwen2.5:14b-instruct`) and compare refusal rates. This is the
   most likely fix for `UNGROUNDED` refusals.
3. **Verify the GUI in a browser.** It has been checked for startup and against the live API only.
4. **Build the Docker image.** The Docker daemon was not reachable from our environment, so the
   Dockerfile and compose file are validated but not built.
5. **Test the Postgres conversation store.** Tests use the in-memory store only.
6. **Test closed-model paths** (Claude, OpenAI embeddings, Cohere rerank) with real keys. Only
   their configuration validation is tested.
7. **Consider a multilingual embedder** if papers are not in English.
8. **Add a CI workflow.** No CI configuration exists yet. The lint, test, and evaluation commands
   are ready to wire in.
9. **Add query prefixes for asymmetric embedders** if switching to e5 or similar models.
10. **Expose the judge's reason in the GUI for every refusal.** It is already shown for unverified
    answers. Adding a summary to the API logs would help batch debugging.

## 7. Where things are

| Need | Location |
|---|---|
| Run the system, GUI and terminal | [README.md](README.md) |
| Development rules and architecture | [CLAUDE.md](CLAUDE.md) |
| Environment settings | `.env` (from `.env.example`) |
| Inspect one question | `python -m rag.eval.inspect_query "..."` |
| Evaluate quality | `python -m rag.eval.run_eval --dataset FILE --e2e` |
| Papers to index | `papers/` |
