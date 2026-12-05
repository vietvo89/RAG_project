.PHONY: install lint format test run up down ingest eval

install:
	uv sync --all-extras

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy src

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

test:
	uv run pytest -q

run:
	uv run uvicorn rag.api.main:create_app --factory --reload --port 8000

up:
	docker compose up -d --build

down:
	docker compose down

# make ingest TENANT=demo PATHS="data/sample"
ingest:
	uv run python -m rag.ingestion.cli --tenant $(TENANT) $(PATHS)

eval:
	uv run python -m rag.eval.run_eval --tenant demo --min-hit-rate 0.8
