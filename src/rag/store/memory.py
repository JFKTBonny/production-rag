"""A dependency-free, in-memory VectorStore.

Used by the test-suite and handy in notebooks. It mirrors the behaviour of
PostgresStore closely enough that pipeline tests exercise real logic:
exact cosine search instead of HNSW, and textbook BM25 instead of Postgres
full-text ranking.

Not for production: nothing is persisted and search is O(n).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from rag.models import Chunk, Document, RetrievedChunk
from rag.store.base import SearchFilters

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _terms(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if len(t) > 2]


class InMemoryStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.documents: dict[str, tuple[Document, str]] = {}  # source -> (doc, model)
        self.chunks: dict[str, list[tuple[Chunk, np.ndarray, str]]] = {}

    def init_schema(self) -> None:
        pass

    def document_state(self, source: str) -> tuple[str, str] | None:
        if source not in self.documents:
            return None
        doc, model = self.documents[source]
        return doc.content_hash, model

    def cached_embeddings(self, source: str, embedding_model: str) -> dict[str, np.ndarray]:
        return {
            c.embedding_hash: v
            for c, v, model in self.chunks.get(source, [])
            if model == embedding_model
        }

    def replace_document(
        self,
        doc: Document,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
        embedding_model: str,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self.documents[doc.source] = (doc, embedding_model)
        self.chunks[doc.source] = [
            (c, np.asarray(v, dtype=np.float32), embedding_model)
            for c, v in zip(chunks, embeddings, strict=True)
        ]

    def delete_document(self, source: str) -> None:
        self.documents.pop(source, None)
        self.chunks.pop(source, None)

    def list_sources(self, prefix: str = "") -> list[str]:
        return sorted(s for s in self.documents if s.startswith(prefix))

    def stats(self) -> dict[str, int]:
        return {
            "documents": len(self.documents),
            "chunks": sum(len(v) for v in self.chunks.values()),
        }

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------ search
    def _candidates(self, filters: SearchFilters | None):
        for source, rows in self.chunks.items():
            if filters and filters.get("sources") and source not in filters["sources"]:
                continue
            for chunk, vec, _ in rows:
                wanted: dict[str, Any] = (filters.get("metadata") if filters else None) or {}
                if any(chunk.metadata.get(k) != v for k, v in wanted.items()):
                    continue
                yield chunk, vec

    @staticmethod
    def _to_retrieved(chunk: Chunk, name: str, score: float) -> RetrievedChunk:
        return RetrievedChunk(
            id=chunk.id,
            document_source=chunk.document_source,
            text=chunk.text,
            header=chunk.header,
            metadata=dict(chunk.metadata),
            scores={name: score},
        )

    def vector_search(
        self, query_vector: np.ndarray, k: int, filters: SearchFilters | None = None
    ) -> list[RetrievedChunk]:
        q = np.asarray(query_vector, dtype=np.float32)
        scored = [(float(np.dot(vec, q)), chunk) for chunk, vec in self._candidates(filters)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [self._to_retrieved(c, "vector", s) for s, c in scored[:k]]

    def keyword_search(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> list[RetrievedChunk]:
        """Okapi BM25 - the classic keyword-ranking formula.

        Rare terms (high IDF) dominate the score, which is exactly why keyword
        search is so good at identifiers like "E-4012" that appear in one place.
        """
        q_terms = set(_terms(query))
        if not q_terms:
            return []
        docs = [
            (chunk, Counter(_terms(chunk.embedding_text())))
            for chunk, _ in self._candidates(filters)
        ]
        if not docs:
            return []
        n = len(docs)
        avg_len = sum(sum(tf.values()) for _, tf in docs) / n
        df = Counter(t for _, tf in docs for t in q_terms if t in tf)
        k1, b = 1.2, 0.75
        scored = []
        for chunk, tf in docs:
            length = sum(tf.values())
            score = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                freq = tf[term]
                score += idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * length / avg_len))
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [self._to_retrieved(c, "keyword", s) for s, c in scored[:k]]
