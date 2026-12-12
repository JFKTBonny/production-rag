"""The full retrieval stage: hybrid search -> fusion -> rerank -> select.

    question
      |-- embed --> vector_search  (top N by meaning)   --\
      |                                                    >-- RRF fusion --> top M
      |-------- keyword_search     (top N by exact terms) --/                    |
                                                                  cross-encoder rerank
                                                                                 |
                                       drop below min score, cap per source, take top K

Each step narrows the candidate set while spending more compute per candidate.
That funnel shape is what lets a RAG system be both fast and accurate.
"""

from __future__ import annotations

import logging
from collections import Counter

from rag.embeddings import Embedder
from rag.models import RetrievedChunk
from rag.observability import stage_timer
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.retrieval.rerank import PassthroughReranker, Reranker
from rag.store.base import SearchFilters, VectorStore

log = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        *,
        candidates: int = 30,
        rrf_k: int = 60,
        rerank_pool: int = 20,
        min_rerank_score: float = 0.0,
        top_k: int = 6,
        max_chunks_per_source: int = 3,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker or PassthroughReranker()
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.rerank_pool = rerank_pool
        self.min_rerank_score = min_rerank_score
        self.top_k = top_k
        self.max_chunks_per_source = max_chunks_per_source

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: SearchFilters | None = None,
        timings: dict[str, float] | None = None,
    ) -> list[RetrievedChunk]:
        timings = timings if timings is not None else {}
        top_k = top_k or self.top_k

        with stage_timer(timings, "embed_query"):
            query_vector = self.embedder.embed_query(query)
        with stage_timer(timings, "vector_search"):
            dense = self.store.vector_search(query_vector, self.candidates, filters)
        with stage_timer(timings, "keyword_search"):
            sparse = self.store.keyword_search(query, self.candidates, filters)

        fused = reciprocal_rank_fusion({"vector": dense, "keyword": sparse}, k=self.rrf_k)

        with stage_timer(timings, "rerank"):
            reranked = self.reranker.rerank(query, fused[: self.rerank_pool])

        selected = self._select(reranked, top_k)
        log.debug(
            "retrieval",
            extra={
                "query": query,
                "dense": len(dense),
                "sparse": len(sparse),
                "fused": len(fused),
                "selected": [(c.id, round(c.score, 4)) for c in selected],
            },
        )
        return selected

    def _select(self, ranked: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Apply the relevance floor and the per-source diversity cap."""
        per_source: Counter[str] = Counter()
        out: list[RetrievedChunk] = []
        for chunk in ranked:
            if "rerank" in chunk.scores and chunk.scores["rerank"] < self.min_rerank_score:
                continue  # ranked list: everything after is lower, but keep it simple
            if per_source[chunk.document_source] >= self.max_chunks_per_source:
                continue
            per_source[chunk.document_source] += 1
            out.append(chunk)
            if len(out) >= top_k:
                break
        return out
