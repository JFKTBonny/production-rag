"""The data types that flow between pipeline stages.

Keeping these as small, explicit dataclasses (instead of passing dicts around)
gives every stage a clear contract and makes the code easy to test: a test can
build a ``Chunk`` by hand without touching a database or a model.

Identity and hashing
--------------------
Two hashes matter in a production RAG system:

* ``Document.content_hash`` - lets ingestion skip files that have not changed,
  which turns a nightly re-index of 50k files from hours into seconds.
* ``Chunk.embedding_hash`` - hash of the exact text that gets embedded. When a
  document *does* change, most of its chunks usually don't; reusing their
  stored vectors avoids paying to re-embed them.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Document:
    """One source file / page, already converted to clean text."""

    source: str  # stable identifier, e.g. "data/handbook/refunds.md" or a URL
    text: str
    title: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return sha256(self.text)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable unit of text, carrying where it came from."""

    document_source: str
    index: int  # position within the document (0-based)
    text: str
    token_count: int
    title: str | None = None
    heading_path: tuple[str, ...] = ()  # e.g. ("Refunds", "Enterprise plans")
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return sha256(f"{self.document_source}\x00{self.index}\x00{self.text}")[:32]

    @property
    def header(self) -> str:
        """Human-readable location: 'Doc title > Section > Subsection'."""
        return " > ".join(p for p in (self.title, *self.heading_path) if p)

    def embedding_text(self) -> str:
        """The text we actually embed and keyword-index.

        Prepending the document title and heading path ("contextual chunk
        headers") is one of the cheapest, most reliable retrieval wins: a chunk
        that says "Requests must be filed within 30 days" becomes findable by a
        question about *refunds* because its header says "Refund Policy".
        """
        return f"{self.header}\n\n{self.text}" if self.header else self.text

    @property
    def embedding_hash(self) -> str:
        return sha256(self.embedding_text())


@dataclass(slots=True)
class RetrievedChunk:
    """A chunk returned by retrieval, with the scores each stage assigned."""

    id: str
    document_source: str
    text: str
    header: str
    metadata: dict[str, Any] = field(default_factory=dict)
    # e.g. {"vector": 0.82, "keyword": 0.31, "rrf": 0.032, "rerank": 0.91}
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def score(self) -> float:
        """The most authoritative score available (later stages win)."""
        for key in ("rerank", "rrf", "vector", "keyword"):
            if key in self.scores:
                return self.scores[key]
        return 0.0


@dataclass(slots=True)
class Citation:
    number: int  # the [n] used in the answer text
    chunk_id: str
    source: str
    header: str
    snippet: str


@dataclass(slots=True)
class Answer:
    question: str
    text: str
    answered: bool  # False when the system abstained ("I don't know")
    citations: list[Citation]
    contexts: list[RetrievedChunk]
    timings_ms: dict[str, float]
    request_id: str
    usage: dict[str, int] = field(default_factory=dict)
