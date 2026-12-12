"""Reciprocal Rank Fusion (RRF): merge ranked lists from different retrievers.

The problem: vector search returns cosine similarities (~0.3-0.9), keyword
search returns ts_rank values (~0.0-0.5). They are not on the same scale, and
their distributions shift with every query. Adding or averaging them is
meaningless.

RRF sidesteps scores entirely and uses only *ranks*:

    rrf(d) = sum over retrievers r of  weight_r / (k + rank_r(d))

A document ranked #1 by one retriever and #3 by the other beats one ranked
#1 by only a single retriever. The constant k (60 in the original paper by
Cormack et al., 2009) damps the advantage of the very top positions so that
one retriever cannot dominate.

RRF is parameter-light, robust and hard to beat without training data, which
is why it is the default hybrid strategy in Elasticsearch, OpenSearch,
Weaviate, Qdrant and others.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from rag.models import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[RetrievedChunk]],
    k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[RetrievedChunk]:
    """Fuse several ranked lists into one, highest RRF score first.

    Each returned chunk keeps the original per-retriever scores, plus
    ``scores["rrf"]`` and ``scores["<name>_rank"]`` (1-based) for debugging.
    """
    fused: dict[str, RetrievedChunk] = {}
    for name, results in ranked_lists.items():
        weight = (weights or {}).get(name, 1.0)
        for rank, item in enumerate(results, start=1):
            entry = fused.get(item.id)
            if entry is None:
                entry = RetrievedChunk(
                    id=item.id,
                    document_source=item.document_source,
                    text=item.text,
                    header=item.header,
                    metadata=dict(item.metadata),
                    scores={"rrf": 0.0},
                )
                fused[item.id] = entry
            entry.scores.update(item.scores)
            entry.scores[f"{name}_rank"] = float(rank)
            entry.scores["rrf"] += weight / (k + rank)

    # Sort by RRF; break ties deterministically by id so results are stable.
    return sorted(fused.values(), key=lambda c: (-c.scores["rrf"], c.id))
