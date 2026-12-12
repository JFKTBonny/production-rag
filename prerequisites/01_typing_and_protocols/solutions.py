"""Module 01 reference solutions. Try the exercises first!"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, Protocol, TypeVar, cast, runtime_checkable

T = TypeVar("T")
Provider = Literal["local", "openai"]
TokenCounter = Callable[[str], int]


def first_or_none(items: Sequence[T]) -> T | None:
    return items[0] if items else None


def parse_provider(value: str) -> Provider:
    normalized = value.strip().lower()
    if normalized not in ("local", "openai"):
        raise ValueError(f"unknown provider: {value!r} (expected 'local' or 'openai')")
    # cast() tells the type checker what we just proved; it does nothing at runtime.
    return cast(Provider, normalized)


def count_all(texts: Sequence[str], counter: TokenCounter) -> list[int]:
    return [counter(t) for t in texts]


def longest(texts: Sequence[str], counter: TokenCounter) -> str | None:
    if not texts:
        return None
    # max() returns the first maximal element, which gives first-wins on ties.
    return max(texts, key=counter)


@runtime_checkable
class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_query(self, text: str) -> list[float]: ...


class VowelEmbedder:
    def __init__(self) -> None:
        self.model_name = "vowels"
        self.dim = 5

    def embed_query(self, text: str) -> list[float]:
        lower = text.lower()
        return [float(lower.count(v)) for v in "aeiou"]


def embed_all(embedder: Embedder, texts: Sequence[str]) -> list[list[float]]:
    if not isinstance(embedder, Embedder):
        raise TypeError(f"{type(embedder).__name__} does not satisfy the Embedder protocol")
    return [embedder.embed_query(t) for t in texts]


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
