"""Runnable tour of type hints and Protocols.

python prerequisites/01_typing_and_protocols/examples.py
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Literal, Protocol, TypeVar, get_type_hints, runtime_checkable

# --- 1. Hints are not enforced at runtime -------------------------------------


def double(x: int) -> int:
    return x * 2


print("double('ab') =", double("ab"))  # type: ignore[arg-type]  -> 'abab', no error!

# --- 2. Accept broad types, return precise ones ---------------------------------


def total_length(texts: Iterable[str]) -> int:
    return sum(len(t) for t in texts)


print("list:", total_length(["ab", "cde"]))
print("tuple:", total_length(("ab", "cde")))
print("generator:", total_length(t.upper() for t in ["ab", "cde"]))

# --- 3. Type aliases and Callable ------------------------------------------------

TokenCounter = Callable[[str], int]


def by_words(text: str) -> int:
    return len(text.split())


def by_chars(text: str) -> int:
    return len(text) // 4


def budget_report(text: str, counters: dict[str, TokenCounter]) -> dict[str, int]:
    return {name: count(text) for name, count in counters.items()}


print(budget_report("one two three four", {"words": by_words, "chars/4": by_chars}))

# --- 4. Literal ------------------------------------------------------------------------

Provider = Literal["local", "openai"]


def describe(provider: Provider) -> str:
    return {"local": "runs on your CPU", "openai": "hosted API"}[provider]


print("local ->", describe("local"))

# --- 5. Protocols: structural typing ----------------------------------------------


@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed_query(self, text: str) -> list[float]: ...


class LengthEmbedder:  # note: does NOT inherit from Embedder
    dim = 2

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), float(text.count(" "))]


class NotAnEmbedder:
    def encode(self, text: str) -> list[float]:
        return []


def search(embedder: Embedder, query: str) -> list[float]:
    return embedder.embed_query(query)


print("LengthEmbedder is an Embedder?", isinstance(LengthEmbedder(), Embedder))
print("NotAnEmbedder is an Embedder?", isinstance(NotAnEmbedder(), Embedder))
print("search ->", search(LengthEmbedder(), "hello world"))

# --- 6. Generics -----------------------------------------------------------------

T = TypeVar("T")


def first_or_none(items: Sequence[T]) -> T | None:
    return items[0] if items else None


print("first_or_none([]) =", first_or_none([]))
print("first_or_none(['a','b']) =", first_or_none(["a", "b"]))

# --- 7. Annotations are inspectable data (pydantic and FastAPI rely on this) -----
print("hints of first_or_none:", get_type_hints(first_or_none, globals()))
