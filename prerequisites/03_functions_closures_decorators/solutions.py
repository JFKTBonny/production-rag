"""Module 03 reference solutions. Try the exercises first!"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable


def make_token_counter(chars_per_token: float) -> Callable[[str], int]:
    if chars_per_token <= 0:  # validate eagerly: fail where the mistake was made
        raise ValueError("chars_per_token must be > 0")

    def count(text: str) -> int:
        return math.ceil(len(text) / chars_per_token)

    return count


def make_call_counter() -> tuple[Callable[[], int], Callable[[], None]]:
    count = 0

    def tick() -> int:
        nonlocal count
        count += 1
        return count

    def reset() -> None:
        nonlocal count
        count = 0

    return tick, reset


def retry(times: int, exceptions: tuple[type[BaseException], ...] = (Exception,)):
    if times < 1:
        raise ValueError("times must be >= 1")

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == times:
                        raise
            raise AssertionError("unreachable")

        return wrapper

    return decorator


def count_calls(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return fn(*args, **kwargs)

    wrapper.calls = 0
    return wrapper


def search(query: str, *, top_k: int = 5) -> list[str]:
    return [f"{query}#{i}" for i in range(top_k)]


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
