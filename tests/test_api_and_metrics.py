import pytest
from fastapi.testclient import TestClient

from rag.api import app
from rag.config import Settings, get_settings
from rag.evaluation import citation_precision, hit_at_k, recall_at_k, reciprocal_rank


# ------------------------------------------------------------------ metrics
def test_retrieval_metrics():
    retrieved = ["a", "a", "b", "c"]  # duplicates collapse to document level
    assert hit_at_k(retrieved, ["c"], k=3) == 1.0
    assert hit_at_k(retrieved, ["c"], k=2) == 0.0
    assert recall_at_k(retrieved, ["a", "c", "z"], k=3) == pytest.approx(2 / 3)
    assert reciprocal_rank(retrieved, ["b"]) == 0.5
    assert reciprocal_rank(retrieved, ["z"]) == 0.0
    assert citation_precision(["a", "b"], ["a"]) == 0.5
    assert citation_precision([], ["a"]) is None


# ---------------------------------------------------------------------- api
@pytest.fixture
def client(pipeline, sample_dir):
    pipeline.ingest_path(sample_dir)
    app.state.pipeline = pipeline
    app.dependency_overrides[get_settings] = lambda: Settings(
        api_key="secret", ingest_root=str(sample_dir.parent), _env_file=None
    )
    # Not used as a context manager -> the lifespan (which needs Postgres) is skipped.
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_needs_no_auth(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["documents"] == 3


def test_query_requires_api_key(client):
    assert client.post("/query", json={"question": "refund?"}).status_code == 401


def test_query_returns_cited_answer(client):
    r = client.post(
        "/query",
        headers={"X-API-Key": "secret"},
        json={"question": "annual plan refund window", "include_contexts": True},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["answered"] is True
    assert body["citations"][0]["number"] == 1
    assert body["contexts"] and "scores" in body["contexts"][0]


def test_validation_rejects_empty_question(client):
    r = client.post("/query", headers={"X-API-Key": "secret"}, json={"question": ""})
    assert r.status_code == 422


def test_ingest_blocks_path_traversal(client):
    r = client.post("/ingest", headers={"X-API-Key": "secret"}, json={"path": "../../etc"})
    assert r.status_code == 400
