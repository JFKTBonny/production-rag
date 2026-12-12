"""Module 04 exercises: generators and context managers.

python prerequisites/04_iterators_generators_context_managers/exercises.py
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


# ----------------------------------------------------------------------------- 1
def batched(items: Iterable[T], size: int) -> Iterator[list[T]]:
    """Lazily yield lists of `size` items; the last batch may be shorter.

    Must work on infinite iterators (do not call list() on `items`!).
    Raise ValueError if size < 1 (it's fine if this only happens when
    iteration starts).

    batched([1, 2, 3, 4, 5], 2) -> [1, 2], [3, 4], [5]
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 2
def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield one parsed dict per non-blank line of a JSON-lines file.

    If a line is not valid JSON, raise ValueError with a message that contains
    the 1-based line number, e.g. "golden.jsonl:3: invalid JSON".
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 3
def stage_timer(timings: dict[str, float], stage: str):
    """A context manager (use @contextmanager) that stores the elapsed time of
    the block, in milliseconds, in timings[stage]. It must record the time even
    if the block raises, and must NOT swallow the exception."""
    raise NotImplementedError


# ----------------------------------------------------------------------------- 4
class Transaction:
    """A class-based context manager simulating a DB transaction.

    `log` is a list you append events to:
      - on enter: append "BEGIN" and return self
      - on normal exit: append "COMMIT"
      - on exception: append "ROLLBACK" and let the exception propagate
    Inside the block, callers use `tx.execute(sql)`, which appends sql to log.
    """

    def __init__(self, log: list[str]):
        raise NotImplementedError


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
