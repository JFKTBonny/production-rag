"""Module 01 exercises: type hints and Protocols.

Replace each `raise NotImplementedError` with your implementation, keeping the
signatures (including the type hints: the checks inspect some of them).

    python prerequisites/01_typing_and_protocols/exercises.py
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, Protocol, TypeVar, runtime_checkable

T = TypeVar("T")
Provider = Literal["local", "openai"]
TokenCounter = Callable[[str], int]


# ----------------------------------------------------------------------------- 1
def first_or_none(items: Sequence[T]) -> T | None:
    """Return the first item, or None if the sequence is empty."""
    raise NotImplementedError


# ----------------------------------------------------------------------------- 2
def parse_provider(value: str) -> Provider:
    """Normalise and validate an embedding provider name.

    - surrounding whitespace and case are ignored: " OpenAI " -> "openai"
    - anything other than "local" or "openai" raises ValueError
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 3
def count_all(texts: Sequence[str], counter: TokenCounter) -> list[int]:
    """Apply `counter` to every text and return the counts, in order."""
    raise NotImplementedError


def longest(texts: Sequence[str], counter: TokenCounter) -> str | None:
    """Return the text with the highest count (the first one on ties),
    or None when `texts` is empty."""
    raise NotImplementedError


# ----------------------------------------------------------------------------- 4
@runtime_checkable
class Embedder(Protocol):
    """The contract. Do not change this class."""

    model_name: str
    dim: int

    def embed_query(self, text: str) -> list[float]: ...


class VowelEmbedder:
    """Implement an Embedder WITHOUT inheriting from Embedder.

    - model_name = "vowels"
    - dim = 5
    - embed_query(text) returns the counts of a, e, i, o, u (case-insensitive)
      as floats, e.g. "Idea" -> [1.0, 1.0, 1.0, 0.0, 0.0]
    """

    def __init__(self) -> None:
        raise NotImplementedError


def embed_all(embedder: Embedder, texts: Sequence[str]) -> list[list[float]]:
    """Embed every text with any object satisfying the Embedder protocol.
    Raise TypeError if `embedder` does not satisfy it."""
    raise NotImplementedError


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
