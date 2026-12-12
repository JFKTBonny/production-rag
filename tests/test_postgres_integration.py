"""Integration tests against a real Postgres + pgvector.

Skipped unless RAG_TEST_DATABASE_URL is set, e.g.

    docker compose up -d db
    export RAG_TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag
    pytest tests/test_postgres_integration.py

WARNING: the tests drop and recreate the `documents` and `chunks` tables.
Point them at a throwaway database.
"""

import os

import numpy as np
import psycopg
import pytest

from conftest import DIM
from rag.ingestion import approx_token_count
from rag.pipeline import RAGPipeline
from rag.retrieval import HybridRetriever
from rag.store.postgres import PostgresStore

DSN = os.environ.get("RAG_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="RAG_TEST_DATABASE_URL not set")


@pytest.fixture
def store():
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents CASCADE")
    s = PostgresStore(DSN, DIM, hnsw_ef_search=40)
    s.init_schema()
    yield s
    s.close()


@pytest.fixture
def pg_pipeline(store, embedder, generator):
    retriever = HybridRetriever(store, embedder, candidates=20, top_k=4)
    return RAGPipeline(
        store=store,
        embedder=embedder,
        retriever=retriever,
        generator=generator,
        chunk_size_tokens=120,
        chunk_overlap_tokens=20,
        token_counter=approx_token_count,
    )


def test_ingest_search_and_reingest(pg_pipeline, store, sample_dir, embedder):
    report = pg_pipeline.ingest_path(sample_dir)
    assert len(report.indexed) == 3 and not report.errors
    assert store.stats() == {"documents": 3, "chunks": report.chunks_written}

    # Keyword search: generated tsvector + OR-ed tsquery + header weighting.
    kw = store.keyword_search("what does error E-4012 mean", 5)
    assert "E-4012" in kw[0].header

    # Vector search returns cosine similarity in [-1, 1], best first.
    q = embedder.embed_query("refund annual plan within 14 days")
    vec = store.vector_search(q, 5)
    assert vec[0].document_source.endswith("refund-policy.md")
    scores = [r.scores["vector"] for r in vec]
    assert scores == sorted(scores, reverse=True)

    # Unchanged corpus: nothing re-embedded.
    before = embedder.calls
    again = pg_pipeline.ingest_path(sample_dir)
    assert len(again.skipped) == 3 and embedder.calls == before


def test_filters(pg_pipeline, store, sample_dir, embedder):
    pg_pipeline.ingest_path(sample_dir)
    security = [s for s in store.list_sources() if s.endswith("security-policy.md")]
    q = embedder.embed_query("refund")
    assert all(
        r.document_source in security for r in store.vector_search(q, 5, {"sources": security})
    )
    md = store.keyword_search("refund", 5, {"metadata": {"file_type": "md"}})
    assert md
    assert store.keyword_search("refund", 5, {"metadata": {"file_type": "pdf"}}) == []


def test_cached_embeddings_round_trip(pg_pipeline, store, sample_dir):
    pg_pipeline.ingest_path(sample_dir)
    source = store.list_sources()[0]
    cache = store.cached_embeddings(source, "test-hashing-embedder")
    assert cache
    vec = next(iter(cache.values()))
    assert vec.dtype == np.float32 and vec.shape == (DIM,)
    assert store.cached_embeddings(source, "some-other-model") == {}


def test_delete_cascades(pg_pipeline, store, sample_dir):
    pg_pipeline.ingest_path(sample_dir)
    source = store.list_sources()[0]
    store.delete_document(source)
    assert source not in store.list_sources()
    assert all(r.document_source != source for r in store.keyword_search("the policy", 50))


def test_dimension_mismatch_fails_fast(store):
    with pytest.raises(RuntimeError, match="re-index"):
        PostgresStore(DSN, DIM + 1).init_schema()


def test_end_to_end_answer(pg_pipeline, sample_dir):
    pg_pipeline.ingest_path(sample_dir)
    answer = pg_pipeline.answer("How fast do card refunds arrive?")
    assert answer.answered and answer.citations
