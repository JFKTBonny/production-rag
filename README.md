# production-rag

A complete, production-grade **Retrieval-Augmented Generation** service, written to be *read*.
Every module explains not only what it does but **why**, and which failure it prevents.

- **Hybrid retrieval**: pgvector HNSW (meaning) + Postgres full-text (exact terms), fused with RRF
- **Cross-encoder reranking**, with a relevance floor so the system can honestly say "I don't know"
- **Structure-aware chunking** with heading paths and sentence-level overlap
- **Grounded generation with Claude**: numbered citations, validated before they reach the user
- **Incremental ingestion**: unchanged files are skipped, unchanged chunks reuse their vectors, deleted files are pruned
- **Evaluation harness**: hit@k, recall@k, MRR, abstention accuracy, citation precision, LLM-judged faithfulness
- **Operations**: FastAPI with auth, health and readiness checks, JSON logs with per-stage timings, Docker, CI
- **40 tests** for the RAG code (34 run with no services; 6 more need real Postgres + pgvector), plus 22 that keep the `prerequisites/` course consistent

---

## New to some of the Python here? Start with `prerequisites/`

[`prerequisites/`](prerequisites/README.md) is a hands-on course (12 modules, about 20 hours)
covering exactly the Python this codebase relies on: type hints and Protocols, dataclasses,
closures and decorators, generators and context managers, regex, NumPy for embeddings,
pydantic, logging, pytest, SQL and FastAPI. Each module has a lesson tied to specific repo
files, runnable examples, self-checking exercises built around small versions of the repo's
own components, and reference solutions.

```bash
python prerequisites/00_environment/check_env.py   # is your setup ready?
python prerequisites/run_checks.py                 # your progress across all modules
```

---

## Quickstart (5 minutes)

```bash
# 1. Install (Python 3.11+)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
cp .env.example .env              # then set ANTHROPIC_API_KEY

# 2. Start Postgres + pgvector and create the schema
docker compose up -d db
rag init-db

# 3. Index the sample corpus (a fictional company's policies and runbook)
rag ingest data/sample

# 4. Look at retrieval first, then ask for an answer
rag search "what do I do about error E-4012"
rag ask "How long do I have to get a refund on an annual plan?" --show-context

# 5. Measure
python eval/run_eval.py                    # retrieval metrics, free
python eval/run_eval.py --generate --judge # full evaluation

# 6. Serve
rag serve    # http://localhost:8000/docs
```

Example request:

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "Can I get a refund for egress charges?"}' | jq
```

Response shape (values are illustrative):

```json
{
  "request_id": "3f9c1a7e02b4",
  "answer": "No. Usage-based charges, including egress, are never refundable because the resources were consumed [1].",
  "answered": true,
  "citations": [
    {"number": 1, "source": "data/sample/refund-policy.md",
     "section": "Refund Policy > Exclusions", "snippet": "Usage-based charges (compute hours, egress, …"}
  ],
  "timings_ms": {"embed_query": 9.1, "vector_search": 3.4, "keyword_search": 1.9,
                 "rerank": 48.2, "retrieve": 63.0, "generate": 1410.6, "total": 1474.1}
}
```

---

## How a request flows

```
                 ┌────────────────────────── INGEST ──────────────────────────┐
 files ─► loaders.py ─► chunking.py ─► embeddings.py ─► store/postgres.py
          (clean text,   (sections,      (batch, reuse    (one transaction per
           headings)      sentences,      cached vectors)  document: swap atomically)
                          overlap)
                 └────────────────────────────────────────────────────────────┘

                 ┌────────────────────────── ANSWER ──────────────────────────┐
 question ─► embed ─► vector search (30) ─┐
         └──────────► keyword search (30) ─┴► RRF fusion ─► rerank top 20
                                                               │
                      drop low scores, cap per document, keep top 6
                                                               │
              none left? ─► abstain, no LLM call               ▼
                                         Claude with numbered sources
                                                               │
                         NO_ANSWER? ─► abstain    else validate [n] citations
                 └────────────────────────────────────────────────────────────┘
```

## Reading order

| # | File | What you'll learn |
|---|------|-------------------|
| 1 | `src/rag/pipeline.py` | How everything fits together; incremental ingestion; when to abstain |
| 2 | `src/rag/models.py` | The data contracts; content hashing; contextual chunk headers |
| 3 | `src/rag/ingestion/chunking.py` | Why chunking caps quality; the structure-aware algorithm |
| 4 | `src/rag/store/postgres.py` | Schema, HNSW and GIN indexes, atomic replace, OR-ed full-text queries |
| 5 | `src/rag/retrieval/fusion.py` | Why you can't add vector and keyword scores, and what RRF does instead |
| 6 | `src/rag/retrieval/rerank.py` | Bi-encoders vs cross-encoders; the retrieval funnel |
| 7 | `src/rag/generation/prompts.py` | A grounding prompt where every rule maps to a failure mode |
| 8 | `src/rag/generation/citations.py` | Never trusting the model's citations blindly |
| 9 | `eval/run_eval.py` + `src/rag/evaluation/metrics.py` | Measuring instead of guessing |
| 10 | `src/rag/api.py` | Serving: sync endpoints, auth, path-traversal guard, health vs readiness |

Then read the guides in `docs/`:

- [`docs/architecture.md`](docs/architecture.md): every design decision, the alternatives, and when to choose them
- [`docs/operations.md`](docs/operations.md): deploying, scaling, re-indexing, changing models, monitoring, security, cost
- [`docs/evaluation.md`](docs/evaluation.md): building a golden set, reading the metrics, a tuning playbook

## Project layout

```
src/rag/
  config.py              every tunable, typed and validated, overridable via RAG_* env vars
  models.py              Document, Chunk, RetrievedChunk, Citation, Answer
  observability.py       JSON logging, stage timers
  ingestion/             loaders (md, txt, html, pdf), chunking, token counting
  embeddings.py          Embedder protocol: local sentence-transformers or OpenAI
  store/                 VectorStore protocol, PostgresStore, InMemoryStore (tests)
  retrieval/             RRF fusion, cross-encoder reranker, HybridRetriever
  generation/            prompts, Claude client, citation validation
  evaluation/            metric functions
  pipeline.py            ingest + answer orchestration
  api.py / cli.py        FastAPI service / `rag` command
eval/                    golden set + evaluation runner
tests/                   unit, pipeline, API, and Postgres integration tests
data/sample/             a small demo corpus
docs/                    architecture, operations, evaluation guides
```

## Configuration

All settings live in `src/rag/config.py`, each with a comment explaining its effect. The ones you will touch first:

| Setting | Default | Turn it up when… | Turn it down when… |
|---|---|---|---|
| `RAG_CHUNK_SIZE_TOKENS` | 350 | answers need more surrounding context | retrieval returns chunks that are only partly relevant |
| `RAG_RETRIEVAL_CANDIDATES` | 30 | the right chunk exists but isn't found (low hit@k) | latency is too high |
| `RAG_MIN_RERANK_SCORE` | 0.05 | the system answers questions it should decline | it declines questions it could answer |
| `RAG_FINAL_TOP_K` | 6 | answers span many documents | answers get distracted or cost too much |
| `RAG_RERANK_ENABLED` | true | — | you need sub-50 ms retrieval on CPU |

Change one setting at a time and re-run `eval/run_eval.py` after each change.

## Testing

```bash
make test               # 56 tests (34 RAG + 22 course checks), ~5 s, no services or API keys
make test-integration   # +6 tests against Docker Postgres (drops the tables!)
```

The test-suite uses deterministic fakes (`tests/conftest.py`): a hashing embedder that
behaves like a real one (shared words → nearby vectors), an in-memory store with real
BM25, and a scripted generator.

## Licence

MIT. Use it, fork it, teach with it.
