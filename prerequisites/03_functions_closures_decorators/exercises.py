"""Module 03 exercises: closures, decorators and caching.

python prerequisites/03_functions_closures_decorators/exercises.py
"""

from __future__ import annotations

from collections.abc import Callable


# ----------------------------------------------------------------------------- 1
def make_token_counter(chars_per_token: float) -> Callable[[str], int]:
    """Return a function that estimates tokens as ceil(len(text) / chars_per_token).

    - The empty string counts as 0 tokens.
    - Raise ValueError immediately (when make_token_counter is called, not later)
      if chars_per_token <= 0.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 2
def make_call_counter() -> tuple[Callable[[], int], Callable[[], None]]:
    """Return two functions sharing private state (a closure, no globals):

    - tick()  -> increments an internal count and returns the new value
    - reset() -> sets the count back to 0
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 3
def retry(times: int, exceptions: tuple[type[BaseException], ...] = (Exception,)):
    """Decorator factory. The decorated function is called up to `times` times.

    - If it succeeds, return its result immediately.
    - If it raises one of `exceptions`, try again; after the last attempt,
      re-raise the last exception.
    - Other exceptions propagate immediately (no retry).
    - The wrapper must keep the original __name__ and __doc__ (functools.wraps).
    - Raise ValueError if times < 1.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 4
def count_calls(fn):
    """Decorator: the wrapped function gets an attribute `.calls` (starting at 0)
    that increases by one on every call. Keep __name__ with functools.wraps."""
    raise NotImplementedError


# ----------------------------------------------------------------------------- 5
def search(query: str, top_k: int = 5) -> list[str]:
    """Make `top_k` KEYWORD-ONLY (change the signature) and return
    [f"{query}#{i}" for i in range(top_k)].

    search("x", top_k=2) -> ["x#0", "x#1"];  search("x", 2) -> TypeError
    """
    raise NotImplementedError


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
