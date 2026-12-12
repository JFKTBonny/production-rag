"""Module 02 reference solutions. Try the exercises first!"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import Any


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Chunk:
    source: str
    index: int
    text: str
    title: str | None = None
    heading_path: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"index must be >= 0, got {self.index}")
        if not self.text.strip():
            raise ValueError("text must not be empty")

    @property
    def header(self) -> str:
        return " > ".join(p for p in (self.title, *self.heading_path) if p)

    @property
    def id(self) -> str:
        return sha256(f"{self.source}|{self.index}|{self.text}")[:16]

    def embedding_text(self) -> str:
        return f"{self.header}\n\n{self.text}" if self.header else self.text


@dataclass(slots=True)
class RetrievedChunk:
    id: str
    text: str
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def score(self) -> float:
        for key in ("rerank", "rrf", "vector", "keyword"):
            if key in self.scores:
                return self.scores[key]
        return 0.0


def retitle(chunk: Chunk, new_title: str) -> Chunk:
    return replace(chunk, title=new_title)


def to_retrieved(chunk: Chunk, vector_score: float) -> RetrievedChunk:
    return RetrievedChunk(id=chunk.id, text=chunk.text, scores={"vector": vector_score})


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
