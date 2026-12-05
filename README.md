# Agentic RAG Service (LangGraph)

A retrieval-augmented generation service for research papers and documents. A LangGraph state
machine decides whether to retrieve, rewrites queries, runs hybrid search, reranks, grades
relevance, generates a cited answer, and verifies that the answer is grounded before returning it.

Every model component is switchable between a **closed** hosted API and an **open** local model:

| Component | `*_PROVIDER=closed` | `*_PROVIDER=local` |
|---|---|---|
| LLM (`LLM_PROVIDER`) | Anthropic Claude (`LLM_MODEL=claude-sonnet-5-5`) | Any OpenAI-compatible server: Ollama, vLLM, llama.cpp (`LLM_BASE_URL`) |
| Embeddings (`EMBED_PROVIDER`) | OpenAI `text-embedding-3-large` | `BAAI/bge-large-en-v1.5` via fastembed (CPU, 1024-dim) |
| Reranker (`RERANK_PROVIDER`) | Cohere Rerank v3.5 | `BAAI/bge-reranker-v2-m3` via fastembed, or `none` |
| Sparse (BM25) | always local (fastembed) | always local (fastembed) |

The three switches are independent. A closed LLM with local embeddings is a valid setup.

Contents:

1. [Architecture](#architecture): ingestion and query data flow, and the model used at each stage
2. [Setup](#setup)
3. [Path 1: test the system in the terminal](#path-1-test-the-system-in-the-terminal)
4. [Path 2: run the GUI demo](#path-2-run-the-gui-demo)
5. [API reference](#api-reference)
6. [Configuration reference](#configuration-reference)
7. [Troubleshooting](#troubleshooting)
8. [Development, operations, limitations](#development)

## Architecture

```
            Ingestion (CLI or POST /v1/ingest)
  files/JSON -> load -> normalize -> hash-skip -> chunk -> dense + BM25 embed
             -> Qdrant upsert (deterministic ids) -> delete stale chunks

```

### Query pipeline

Each question moves through the states below. The diagram shows the path and the loop bounds. The
table after it lists the model used at each stage.

```mermaid
flowchart TD
    Q(["Question + API key + thread_id"]) --> G["guard_input<br/>length limit, injection heuristics"]
    G -- blocked --> F["finalize<br/>citations, memory, fallback text"]
    G -- allowed --> R["route<br/>does this need the papers?"]
    R -- no --> GEN["generate<br/>cited answer"]
    R -- yes --> RW["rewrite<br/>up to MAX_QUERIES search queries"]
    RW --> RET["retrieve<br/>hybrid dense + BM25, RRF, tenant filter"]
    RET --> RR["rerank<br/>keep RERANK_TOP_N chunks"]
    RR --> GR["grade<br/>keep chunks relevant to the question"]
    GR -- relevant chunks --> GEN
    GR -- "none, retrieval attempts left" --> RW
    GR -- "none, attempts exhausted" --> F
    GEN --> CG["check_grounding<br/>judge: is every claim supported?"]
    CG -- grounded --> F
    CG -- "not grounded, generation attempts left" --> GEN
    CG -- "not grounded, attempts exhausted" --> F
    F --> OUT(["Answer, grounded flag, citations, context, trace"])
```

Loop bounds: `MAX_RETRIEVAL_ATTEMPTS` (default 2) limits the rewrite-retrieve-grade loop.
`MAX_GENERATION_ATTEMPTS` (default 2) limits the generate-judge loop. When a bound is reached, the
graph goes to `finalize`, which returns `NO_ANSWER` (nothing relevant found) or `UNGROUNDED` (the
judge rejected every attempt).

The state carried between nodes includes `question`, `tenant_id`, `needs_retrieval`, `queries`,
`candidates`, `relevant`, the two attempt counters, `answer`, `grounded`, `grounding_feedback`,
and `citations`. `turns` is the only field that persists across questions in the same thread.

### Models by stage

Closed and local columns show the default for each setting. Each `*_PROVIDER` switch is independent.

| Stage | What it does | Model or component | Closed (`*_PROVIDER=closed`) | Local (`*_PROVIDER=local`) | If it fails |
|---|---|---|---|---|---|
| guard_input | Length limit and prompt-injection heuristics | None (rule-based) | None | None | Blocked: refusal, no LLM call |
| route | Decides whether the question needs the papers | LLM | Claude (`LLM_MODEL`, default `claude-sonnet-5-5`) | Ollama (`LLM_MODEL`, default `qwen2.5:7b-instruct`) | Fails open: retrieves |
| rewrite | Writes up to `MAX_QUERIES` search queries | LLM | Same as route | Same as route | Uses the original question |
| retrieve, dense | Embeds the queries for vector search | Embedding model | OpenAI `text-embedding-3-large` (`EMBED_PROVIDER=closed`) | `BAAI/bge-large-en-v1.5` via fastembed, CPU (`EMBED_PROVIDER=local`) | Request fails with an error |
| retrieve, sparse | Keyword (BM25) search, fused with dense by RRF | BM25 via fastembed (`Qdrant/bm25`) | Local (always) | Local (always) | Request fails with an error |
| rerank | Re-scores candidates and keeps `RERANK_TOP_N` | Reranker | Cohere `rerank-v3.5` (`RERANK_PROVIDER=closed`) | `BAAI/bge-reranker-v2-m3` (`RERANK_PROVIDER=local`), or `none` | With `none`: the first `RERANK_TOP_N` candidates are kept |
| grade | Keeps the chunks relevant to the question | LLM | Same as route | Same as route | Fails open: keeps all candidates |
| generate | Writes the answer with `[n]` citations | LLM | Same as route | Same as route | Request fails with an error |
| check_grounding | Judge: is every claim supported by the chunks? | LLM (same model as generate) | Same as route | Same as route | Fails closed: unparseable output counts as not grounded |
| finalize | Citations, saves the turn, fallback text | None | None | None | Not applicable |
| Ingestion (load, chunk, embed) | Dense and BM25 vectors for each chunk | Same embedders as retrieve | Same as retrieve, dense | Same as retrieve, dense | Document is not indexed; the CLI report lists it |

The LLM stages (route, rewrite, grade, generate, check_grounding) all use the one model chosen with
`LLM_PROVIDER` and `LLM_MODEL`. The GUI model dropdown changes all of them for that question. A
small local model can fail the judge more often, so try a larger one first.

Key design points:

- **Tenant isolation:** the tenant comes from the API key, never from the request. Every Qdrant
  query carries a `tenant_id` filter, and conversation thread ids are namespaced by tenant.
- **Idempotent ingestion:** point ids are deterministic (`uuid5`). Unchanged documents are skipped
  by content hash. Changed documents are upserted before stale chunks are removed, so readers never
  see an empty document.
- **Bounded agent loops:** `MAX_RETRIEVAL_ATTEMPTS` and `MAX_GENERATION_ATTEMPTS` cap cost and
  latency. When the agent cannot find support, it refuses rather than guessing.
- **Fail-safe LLM parsing:** unparseable grader output keeps all candidates. Unparseable grounding
  output counts as not grounded.
- **Prompt-injection defense in depth:** input heuristics, retrieved text delimited as data, and an
  explicit instruction to ignore instructions inside documents.
- **Embedder safety:** the collection records the embedding model in each point's payload and the
  vector dimension in its config. Startup refuses to run against an incompatible index.

## Setup

These steps are needed for both paths below. Run every command from the project root,
`RAG_project/`, because the app reads `.env` from the current directory.

### 1. Python environment

Requires Python 3.12.

```bash
cd RAG_project
python3 -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -e ".[local,pdf,ui]"           # local embeddings, PDF reading, Streamlit GUI
```

The `local` extra downloads models on first use. Expect a large install (several hundred MB of
dependencies) and roughly 4 GB of model downloads the first time you ingest.

For the `make` shortcuts used later, install `uv` once with `pip install uv` (or the official
installer from astral.sh/uv). `make` runs commands through `uv run`.

### 2. Vector database (Qdrant)

Qdrant runs in Docker. Install Docker, then make sure your user can use it without `sudo`
(on Linux: `sudo usermod -aG docker $USER`, then log out and back in).

```bash
docker compose up -d qdrant
curl -s localhost:6333/collections         # {"result":{"collections":[]}, ...} means it is up
```

Qdrant stores its data in a Docker volume, so the collection survives `docker compose stop`.
Only `docker compose down -v` deletes it.

Postgres is optional. With `DATABASE_URL` empty, conversations are kept in memory and reset when
the API restarts. That is fine for a demo.

### 3. Local LLM (Ollama)

Install Ollama from ollama.com (the desktop app also runs the server), then:

```bash
ollama serve                               # skip if the desktop app is already running
ollama pull qwen2.5:7b-instruct            # about 4.7 GB, one-time download
ollama list                                # confirm the model is present
```

`qwen2.5:7b-instruct` needs about 6 GB of memory. On a CPU-only machine answers are slow but
work. A larger model usually improves answer quality: `ollama pull qwen2.5:14b-instruct`, then
set `LLM_MODEL` in `.env` to match.

### 4. Environment file (`.env`)

Create `.env` from the template if it doesn't exist, then edit it:

```bash
cp .env.example .env
```

The settings that matter for the local setup:

```bash
# Local-only setup (no hosted APIs)
LLM_PROVIDER=local
LLM_BASE_URL=http://localhost:11434/v1     # Ollama on this machine
LLM_MODEL=qwen2.5:7b-instruct
LLM_API_KEY=ollama                         # Ollama ignores this value
EMBED_PROVIDER=local
RERANK_PROVIDER=local

# Vector database running on this machine
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=documents

# API keys: the left side is the key you send, the right side is the tenant it belongs to
API_KEYS_JSON={"change-me-key":"demo"}
```

#### Creating your own API key

Replace the placeholder with a random key so it can't be guessed:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Put the output into `API_KEYS_JSON`, keeping the JSON format:

```bash
API_KEYS_JSON={"paste-your-random-key-here":"demo"}
```

The value after the colon is the tenant. Documents you ingest with `--tenant demo` are visible only
to that tenant. Restart the API after changing this file.

#### Enabling closed (hosted) models

Closed models are optional. Add your Anthropic key to `.env` to show Claude models in the GUI
dropdown:

```bash
ANTHROPIC_API_KEY=sk-ant-...
```

The default stays local, so nothing is sent to a hosted API until you pick a closed model
explicitly. Closed models need only the Anthropic key. For closed embeddings or reranking, also set
`OPENAI_API_KEY` and `COHERE_API_KEY`, and change `EMBED_PROVIDER` or `RERANK_PROVIDER`.

Changing the embedding provider changes the vector space. Use a new `QDRANT_COLLECTION` name and
re-ingest. Startup refuses to run against an index built with a different embedder.

### 5. Put your papers in the project

Create a `papers/` folder and copy the PDFs in. Subfolders are fine:

```
RAG_project/
└── papers/
    ├── attention-is-all-you-need.pdf
    └── survey/
        └── rag-survey.pdf
```

The loader reads `.pdf`, `.txt`, `.md`, and `.markdown`. Other files are ignored.

Scanned PDFs without a text layer are skipped as empty. Run OCR on them first, for example with
`ocrmypdf in.pdf out.pdf`.

## Path 1: test the system in the terminal

Use this path to check each stage before using the GUI. Open two terminals. Both need
`source .venv/bin/activate` and to be in the project root.

### Step 1: run the unit tests (no services needed)

```bash
python -m pytest -q
```

Expected: all tests pass. These tests use fake models and an in-memory vector store, so they do
not need Qdrant, Ollama, or internet access.

### Step 2: ingest your papers

```bash
python -m rag.ingestion.cli --tenant demo papers/
```

The command prints a JSON report:

```json
{"documents_received": 12, "documents_ingested": 12, "documents_skipped": 0,
 "chunks_written": 840, "load_failures": 0}
```

- The first run downloads the embedding model (about 1.3 GB) and the reranker (about 2.2 GB).
- Running it again skips unchanged files. Changed files are re-indexed.
- `load_failures` counts files that could not be read. The log line before the report names them.

Check that the data is in Qdrant:

```bash
curl -s localhost:6333/collections/documents | python3 -m json.tool | grep points_count
```

### Step 3: start the API

In terminal 1:

```bash
uvicorn rag.api.main:create_app --factory --port 8000
# or: make run
```

Wait for `Application startup complete`. The API fails at startup if Qdrant is unreachable or
the configuration is invalid, and the error message says what to fix.

### Step 4: call the API

In terminal 2, set the key once so the commands stay short:

```bash
export KEY=change-me-key                   # use the key from API_KEYS_JSON
```

Health and readiness:

```bash
curl -s localhost:8000/health              # {"status":"ok"}
curl -s localhost:8000/ready               # {"status":"ready"} means Qdrant is reachable
```

Models the API can use:

```bash
curl -s localhost:8000/v1/models -H "X-API-Key: $KEY" | python3 -m json.tool
```

A question:

```bash
curl -s localhost:8000/v1/query -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"question": "What is the main contribution of <paper title>?"}' | python3 -m json.tool
```

The response contains:

- `answer`: the generated text.
- `grounded`: `true` if the judge found every claim supported by the chunks.
- `grounding_feedback`: the judge's reason when it rejects an answer.
- `citations`: the source file and snippet for each `[n]` marker in the answer.
- `context`: the chunks the model actually saw. Compare this with your question to check retrieval.
- `trace`: the agent steps that ran, in order.

A follow-up question in the same conversation:

```bash
curl -s localhost:8000/v1/query -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"question": "Explain that more simply", "thread_id": "test-1"}' | python3 -m json.tool
```

Reusing `thread_id` keeps the conversation. Without it, each request starts fresh.

Per-request options (the same ones the GUI sends):

```bash
curl -s localhost:8000/v1/query -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"question": "...", "options": {"llm_model": "qwen2.5:7b-instruct",
       "retrieval_top_k": 30, "rerank_top_n": 8, "max_generation_attempts": 3}}'
```

Streaming, one line per agent step:

```bash
curl -N localhost:8000/v1/query/stream -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"question": "..."}'
```

Each event line is `event: node` (with the step name), then `event: result`, then `event: done`.

### Step 5: inspect one question in detail

This shows what each stage produced, using the same models and settings as the API. It is the
fastest way to find out why an answer was refused:

```bash
python -m rag.eval.inspect_query "YOUR QUESTION" --out debug.json
```

The output has one section per stage:

- **RETRIEVED:** every candidate chunk, with score, source file, and chunk index.
- **AFTER RERANK:** the chunks the reranker kept, in order.
- **KEPT BY GRADER:** the chunks sent to the answer model.
- **ANSWER:** each generated attempt.
- **Judge verdict:** `grounded` and the judge's reason.

`debug.json` holds the same information in full, including every chunk's text.

Reading the result:

- The right chunk is missing from RETRIEVED: raise `RETRIEVAL_TOP_K` or rephrase the question.
- The right chunk is in RETRIEVED but not after rerank: raise `RERANK_TOP_N`.
- The right chunk reaches the grader but the answer is still refused: the judge is too strict for
  this model. Try a larger model.

### Step 6: measure quality (optional)

The bundled dataset is for the sample Acme documents, so it does not apply to your papers. Write
your own file with one JSON object per line:

```jsonl
{"question": "What dataset does paper X evaluate on?", "expected_source": "paper-x.pdf", "must_contain": ["ImageNet"]}
{"question": "What is the main method in paper Y?", "expected_source": "paper-y.pdf", "must_contain": ["attention"]}
```

- `expected_source` is matched as a substring of the source path.
- `must_contain` lists phrases the answer must include (end-to-end check only).

Run:

```bash
# Retrieval only: is the right paper in the top 5?
python -m rag.eval.run_eval --dataset my_eval.jsonl --tenant demo --min-hit-rate 0.8

# Full agent: answers must contain the phrases and be grounded (uses the LLM)
python -m rag.eval.run_eval --dataset my_eval.jsonl --tenant demo --e2e --min-e2e-rate 0.7
```

The command prints the rates and a per-question breakdown. The exit code is non-zero when a
threshold is missed, which makes it usable in a CI job.

## Path 2: run the GUI demo

The GUI is a Streamlit chat page. It calls the API over HTTP, so the API must be running first.

### Step 1: start the API

Complete Path 1, Step 3 (keep that terminal open). The API must be started after you edit `.env`.

### Step 2: start the GUI

In a second terminal, from the project root:

```bash
source .venv/bin/activate
export RAG_API_URL=http://localhost:8000
export RAG_API_KEY=change-me-key           # the key from API_KEYS_JSON
streamlit run src/rag/ui/app.py
```

Streamlit prints a local URL. Open **http://localhost:8501** in your browser.

Streamlit does not read `.env`, so the two `export` lines are required. If you skip them, type the
values into the sidebar instead: the API URL field defaults to `http://localhost:8000`, and the
API key field is a password box. Type the key and press Enter.

If the sidebar shows "Cannot reach the API", the API is not running or the URL is wrong. If it shows
"API rejected the request (401)", the key does not match `API_KEYS_JSON`.

### Step 3: ask a question

The sidebar has the controls:

| Control | What it does | Starting value |
|---|---|---|
| **LLM** | Model used for this question. Local models come from Ollama. Closed models appear only with `ANTHROPIC_API_KEY` set. | Server default |
| **Temperature** | Randomness. 0 is deterministic, higher is more varied. | 0.0 |
| **Max output tokens** | Length limit for the answer. | 1024 |
| **Retrieval candidates (top-k)** | How many chunks the search returns before reranking. Raise it if the right paper is missing. | 20 |
| **Chunks given to the model (rerank top-n)** | How many reranked chunks reach the answer model. | 5 |
| **Max retrieval attempts** | Rewrite-and-search passes when no chunk is relevant. | 2 |
| **Max generation attempts** | Regenerations when the judge rejects an answer. | 2 |

Type a question in the box at the bottom and press Enter. Each answer shows:

- **Grounded** (green) when the judge found every claim supported by the sources. Otherwise an
  amber warning with the judge's reason.
- **Sources:** the file and snippet for each citation.
- **Retrieved context:** the exact chunks sent to the model. Open this when an answer looks wrong.
- **Agent steps:** the stages that ran.

![Streamlit GUI answering a question about the Transformer-Squared paper, with a grounded answer,
sources, and the model set to local qwen2.5:7b-instruct](assess/GUI_demo.png)

*Example: a grounded answer with citations, using the local `qwen2.5:7b-instruct` model.*

Use **New conversation** in the sidebar to start a fresh thread. Follow-up questions in the same
thread keep their context.

### Demo tips

- Start with a question that names one paper. Broad questions pull chunks from many papers, which
  makes answers less precise.
- For a comparison across papers, ask it directly: "How do the methods in paper A and paper B
  differ?"
- To show the refusal path, ask something the papers don't cover. The answer should say it could
  not find the information.
- If an answer is refused, open **Retrieved context** first. If the right chunk is absent,
  increase the top-k slider. If it is present, try a larger model or raise the generation
  attempts.

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness |
| GET | `/ready` | Readiness (vector store reachable) |
| GET | `/v1/models` | Models you can choose, plus the server default |
| POST | `/v1/query` | Answer with citations, context, and trace. Optional `options` and `thread_id`. |
| POST | `/v1/query/stream` | Same, as Server-Sent Events: `thread`, `node`, `result`, `done`, `error` |
| POST | `/v1/ingest` | Ingest JSON documents for the caller's tenant (idempotent) |
| GET | `/metrics` | Prometheus metrics |

Interactive documentation is at `http://localhost:8000/docs`. Enter the key in the `X-API-Key`
field there.

`options` fields (all optional): `llm_provider`, `llm_model`, `llm_temperature`, `llm_max_tokens`,
`retrieval_top_k`, `rerank_top_n`, `max_retrieval_attempts`, `max_generation_attempts`. Values out
of range return 422. A model that is not available returns 400 with the reason.

## Configuration reference

All settings are in `.env` (see `.env.example`). Notable ones:

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `closed` | `local` for Ollama or another OpenAI-compatible server |
| `LLM_MODEL` | `claude-sonnet-5-5` | Model name for the selected provider |
| `LLM_BASE_URL` | unset | Local server URL, for example `http://localhost:11434/v1` |
| `ANTHROPIC_API_KEY` | unset | Enables closed Claude models |
| `CLOSED_LLM_MODELS` | three Claude models | Closed models offered in the GUI |
| `EMBED_PROVIDER` / `RERANK_PROVIDER` | `closed` / `local` | Embedding and reranking backends |
| `RETRIEVAL_TOP_K` | 20 | Candidates per query before reranking |
| `RERANK_TOP_N` | 5 | Chunks passed to generation |
| `MAX_QUERIES` | 3 | Query rewrites per attempt |
| `MAX_RETRIEVAL_ATTEMPTS` | 2 | Rewrite-and-retrieve passes before refusing |
| `MAX_GENERATION_ATTEMPTS` | 2 | Regenerations allowed when grounding fails |
| `LLM_MAX_TOKENS` | 1024 | Answer length limit |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 150 | Characters |
| `QDRANT_COLLECTION` | `documents` | Change it when you change the embedder |
| `DATABASE_URL` | unset | Set it so conversations survive API restarts |
| `API_KEYS_JSON` | `{}` | Keys and tenants. Required when `ENVIRONMENT=prod`. |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `permission denied ... docker.sock` | Your user is not in the `docker` group. Run `sudo usermod -aG docker $USER`, then log out and back in. |
| API fails at startup mentioning Qdrant | Qdrant is not running. Run `docker compose up -d qdrant`. |
| `'<model>' is not available on the local server` | The model is not pulled. Run `ollama pull <model>`. |
| GUI says "Cannot reach the API" | The API is not running, or the URL is wrong. Check Path 1, Step 3. |
| GUI says "API rejected the request (401)" | The API key does not match a key in `API_KEYS_JSON`. |
| The GUI shows a local-models warning | Ollama is not running. Start it with `ollama serve`. |
| First ingest is very slow | Normal. The embedding and reranker models are downloading. |
| Answer says "I could not produce an answer that is fully supported" | The judge rejected every attempt. Open **Retrieved context** and the judge reason. See the troubleshooting notes below. |
| Answer says "I could not find information about this" | No chunk was judged relevant. The paper may not cover the topic, or the question needs different wording. |
| The API changes do not appear after editing `.env` | Restart the API. `.env` is read only at startup. |

Refusals have two causes:

- **"Not fully supported"** means the answer was generated from relevant chunks, but the judge
  decided a claim was not stated in them. A small model is the usual cause. Try a larger model,
  or raise the generation attempts.
- **"Could not find information"** means the search found no relevant chunk. Raise the top-k
  slider, or ask with the paper's own terms.

## Development

```bash
make lint      # ruff check, ruff format --check, mypy
make test      # pytest
make run       # API with auto-reload on port 8000
```

The tests use fake models and an in-memory vector store, so they need no Docker, Ollama, or API
keys. Qdrant's in-process mode is used for the vector store checks.

## Operations notes

- Run one API process per container. Qdrant and Postgres scale independently.
- Scrape `/metrics`. Key series: `rag_queries_total{status}`, `rag_query_latency_seconds`,
  `rag_ingested_chunks_total`.
- Logs are JSON on stdout. PII redaction helpers are in `rag/guardrails.py`.
- Tracing: set `LANGSMITH_TRACING=true` with `LANGSMITH_API_KEY`, or use Langfuse's LangChain
  callback. LangChain and LangGraph emit a span per node and per LLM call.
- Docker: `docker compose up -d --build` runs the API in a container with a health check.
  Documents are not mounted into that container by default, so ingest from the host (Path 1,
  Step 2) or add a `papers/` volume to `docker-compose.yml`.

## Limitations

- Rate limiting and response caching are not included. Put them at the gateway (for example Kong,
  Envoy, or nginx with `limit_req`), or add a Redis-backed limiter.
- Document deletion is not implemented in the API. Ingest with the same `source` to replace a
  document, or delete its points directly in Qdrant.
- The sample corpus is fictional. Evaluate on your own papers before relying on the thresholds.
- Local model quality varies. Grading and grounding rely on JSON output, and small models trigger
  more refusals. Compare models with `run_eval --e2e` before choosing one.
- The GUI has been checked for startup and against the live API, but not in a browser. Report any
  layout problems you see.
