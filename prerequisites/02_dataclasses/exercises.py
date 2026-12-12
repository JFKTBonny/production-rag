"""Module 02 exercises: dataclasses.

Build simplified versions of the repo's Chunk and RetrievedChunk (see
src/rag/models.py, but try it yourself first).

    python prerequisites/02_dataclasses/exercises.py
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- 1
class Chunk:
    """Turn this into a frozen, slotted dataclass with fields, in this order:

        source: str
        index: int
        text: str
        title: str | None = None
        heading_path: tuple[str, ...] = ()
        metadata: dict = <a NEW empty dict per instance>

    Behaviour:
      - __post_init__ raises ValueError if index < 0 or text is empty/whitespace
      - property `header`: title and heading_path joined with " > ", skipping
        empty parts. title="Refunds", heading_path=("Annual",) -> "Refunds > Annual"
      - property `id`: first 16 hex chars of sha256(f"{source}|{index}|{text}")
      - method `embedding_text()`: f"{header}\\n\\n{text}" if header else text
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError


# ----------------------------------------------------------------------------- 2
class RetrievedChunk:
    """A MUTABLE dataclass (not frozen) with fields:

        id: str
        text: str
        scores: dict[str, float] = <new empty dict per instance>

    property `score`: the first score present among "rerank", "rrf", "vector",
    "keyword" (in that priority order), or 0.0 if none.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError


# ----------------------------------------------------------------------------- 3
def retitle(chunk: Chunk, new_title: str) -> Chunk:
    """Return a copy of `chunk` with a different title. Use dataclasses.replace."""
    raise NotImplementedError


def to_retrieved(chunk: Chunk, vector_score: float) -> RetrievedChunk:
    """Build a RetrievedChunk from a Chunk, with scores={"vector": vector_score}."""
    raise NotImplementedError


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
