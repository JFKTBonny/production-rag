"""Evaluation metrics, as small pure functions so they are easy to trust.

Retrieval metrics are computed at the *document* level (did we retrieve a
chunk from the right source?) because that is what a golden set written by
humans can realistically label. Chunk-level labels break every time you change
the chunker.

hit@k     1 if any expected source appears in the top k, else 0.
          "Did the LLM get at least one useful document?"
recall@k  fraction of expected sources that appear in the top k.
          Matters for questions whose answer spans several documents.
MRR       1 / rank of the first relevant result (0 if none).
          Rewards putting the right document *first*.

Generation metrics:

abstention accuracy   for questions with no answer in the corpus, did the
                      system decline? For answerable ones, did it answer?
citation precision    fraction of cited sources that are expected sources.
                      Low precision = the model cites things that merely
                      look related.
"""

from __future__ import annotations

from collections.abc import Sequence


def _unique(seq: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(seq))


def hit_at_k(retrieved: Sequence[str], expected: Sequence[str], k: int) -> float:
    top = set(_unique(retrieved)[:k])
    return 1.0 if any(e in top for e in expected) else 0.0


def recall_at_k(retrieved: Sequence[str], expected: Sequence[str], k: int) -> float:
    if not expected:
        return 1.0
    top = set(_unique(retrieved)[:k])
    return sum(1 for e in set(expected) if e in top) / len(set(expected))


def reciprocal_rank(retrieved: Sequence[str], expected: Sequence[str]) -> float:
    wanted = set(expected)
    for rank, source in enumerate(_unique(retrieved), start=1):
        if source in wanted:
            return 1.0 / rank
    return 0.0


def citation_precision(cited: Sequence[str], expected: Sequence[str]) -> float | None:
    """None when nothing was cited (undefined, rather than a misleading 0 or 1)."""
    cited_set = set(cited)
    if not cited_set:
        return None
    return len(cited_set & set(expected)) / len(cited_set)


def mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None
