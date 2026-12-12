.PHONY: install db-up db-down init ingest search ask serve test test-integration lint eval eval-full

PY ?= python

install:            ## Install with all extras into the current venv
	$(PY) -m pip install -e ".[all]"

db-up:              ## Start Postgres + pgvector in Docker
	docker compose up -d db

db-down:
	docker compose down

init:               ## Create tables and indexes
	rag init-db

ingest:             ## Index the sample corpus (idempotent)
	rag ingest data/sample --prune

search:             ## Retrieval only:  make search Q="refund window"
	rag search "$(Q)"

ask:                ## Full answer:     make ask Q="refund window"
	rag ask "$(Q)" --show-context

serve:
	uvicorn rag.api:app --reload --port 8000

test:               ## Unit + pipeline tests (no services needed)
	$(PY) -m pytest

test-integration:   ## Also run tests against the Docker Postgres (drops tables!)
	RAG_TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag $(PY) -m pytest

lint:
	ruff check . && ruff format --check . && mypy src

eval:               ## Retrieval metrics only (free)
	$(PY) eval/run_eval.py

eval-full:          ## Retrieval + generation + LLM-judged faithfulness
	$(PY) eval/run_eval.py --generate --judge
