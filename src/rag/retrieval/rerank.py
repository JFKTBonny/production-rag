"""Second-stage reranking with a cross-encoder.

Bi-encoders vs cross-encoders
-----------------------------
The embedding model is a *bi-encoder*: it embeds the question and each chunk
separately, so chunk vectors can be computed once and indexed. That is what
makes searching millions of chunks fast - but the model never sees the
question and the chunk together.

A *cross-encoder* reads (question, chunk) as one input and outputs a single
relevance score. It is far more accurate (it can notice that the chunk talks
about refunds for *monthly* plans while the question asks about *annual*
ones), but it must run once per candidate, at query time.

So we use both: cheap retrieval casts a wide net (~30-60 candidates), the
cross-encoder re-orders the top ~20, and only the best handful reach the LLM.
This is typically the single biggest quality upgrade after hybrid search.

The reranker score is also our best signal for *abstaining*: if even the best
candidate scores low, the corpus probably does not contain the answer.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Protocol

from rag.models import RetrievedChunk

log = logging.getLogger(__name__)


class Reranker(Protocol):
    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]: ...


class PassthroughReranker:
    """No-op: keeps fusion order. Use when latency matters more than quality,
    or to measure how much the cross-encoder actually buys you."""

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        return list(chunks)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 32, max_length: int = 512):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("reranking needs: pip install 'production-rag[local]'") from exc
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = CrossEncoder(model_name, max_length=max_length)

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        if not chunks:
            return []
        pairs = [(query, f"{c.header}\n{c.text}" if c.header else c.text) for c in chunks]
        raw = [float(s) for s in self._model.predict(pairs, batch_size=self.batch_size)]
        # Most single-label cross-encoders already apply a sigmoid. If we got
        # raw logits instead, squash them so thresholds are always in 0..1.
        if any(s < 0.0 or s > 1.0 for s in raw):
            raw = [_sigmoid(s) for s in raw]
        out = list(chunks)
        for chunk, score in zip(out, raw, strict=True):
            chunk.scores["rerank"] = score
        out.sort(key=lambda c: c.scores["rerank"], reverse=True)
        return out
