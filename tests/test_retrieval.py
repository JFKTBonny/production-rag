import pytest

from rag.models import RetrievedChunk
from rag.retrieval import reciprocal_rank_fusion
from rag.retrieval.retriever import HybridRetriever
from rag.store.postgres import build_or_tsquery


def rc(id_: str, source: str = "doc", **scores: float) -> RetrievedChunk:
    return RetrievedChunk(id=id_, document_source=source, text=id_, header="", scores=scores)


def test_rrf_rewards_agreement_between_retrievers():
    vector = [rc("a", vector=0.9), rc("b", vector=0.8), rc("c", vector=0.7)]
    keyword = [rc("c", keyword=0.5), rc("d", keyword=0.4), rc("a", keyword=0.1)]
    fused = reciprocal_rank_fusion({"vector": vector, "keyword": keyword}, k=60)
    ids = [c.id for c in fused]
    # a: 1/61 + 1/63, c: 1/63 + 1/61 -> tie, broken by id; both beat single-list b and d
    assert set(ids[:2]) == {"a", "c"}
    assert ids[:2] == ["a", "c"]
    a = fused[0]
    assert a.scores["vector"] == 0.9 and a.scores["keyword"] == 0.1
    assert a.scores["vector_rank"] == 1 and a.scores["keyword_rank"] == 3
    assert a.scores["rrf"] == pytest.approx(1 / 61 + 1 / 63)


def test_rrf_does_not_mutate_inputs():
    vector = [rc("a", vector=0.9)]
    reciprocal_rank_fusion({"vector": vector, "keyword": [rc("a", keyword=0.2)]})
    assert vector[0].scores == {"vector": 0.9}


def test_rrf_weights():
    fused = reciprocal_rank_fusion(
        {"vector": [rc("a")], "keyword": [rc("b")]}, weights={"keyword": 2.0}
    )
    assert fused[0].id == "b"


def test_selection_applies_threshold_and_per_source_cap():
    retriever = HybridRetriever(
        store=None, embedder=None, min_rerank_score=0.3, max_chunks_per_source=2
    )  # type: ignore[arg-type]
    ranked = [
        rc("1", "x", rerank=0.9),
        rc("2", "x", rerank=0.8),
        rc("3", "x", rerank=0.7),  # third from source x: dropped by cap
        rc("4", "y", rerank=0.6),
        rc("5", "z", rerank=0.1),  # below threshold
    ]
    assert [c.id for c in retriever._select(ranked, top_k=10)] == ["1", "2", "4"]


def test_or_tsquery_is_sanitised():
    assert build_or_tsquery("How long?! refunds; DROP TABLE x--") == (
        "how | long | refunds | drop | table"
    )
    # Single letters are noise for full-text search, numbers are kept.
    assert build_or_tsquery("E-4012 error") == "4012 | error"
    assert build_or_tsquery("?!") == ""
