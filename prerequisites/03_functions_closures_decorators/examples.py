"""Runnable tour of closures, decorators and caching.

python prerequisites/03_functions_closures_decorators/examples.py
"""

from __future__ import annotations

import functools
import time
from functools import lru_cache, partial

# --- functions as values ----------------------------------------------------------


def by_words(text: str) -> int:
    return len(text.split())


def by_chars(text: str) -> int:
    return len(text) // 4


for counter in (by_words, by_chars):
    print(f"{counter.__name__:>8}: {counter('the quick brown fox jumps')}")

# --- keyword-only parameters ---------------------------------------------------------


def search(query: str, *, top_k: int = 5) -> str:
    return f"search({query!r}, top_k={top_k})"


print(search("refunds", top_k=3))
try:
    search("refunds", 3)  # type: ignore[misc]
except TypeError as exc:
    print("keyword-only enforced:", exc)

# --- closures ------------------------------------------------------------------------


def make_counter(chars_per_token: float):
    setup_cost = f"configured with {chars_per_token} chars/token"  # captured below

    def count(text: str) -> int:
        return round(len(text) / chars_per_token)

    count.description = setup_cost  # functions are objects: they can carry attributes
    return count


prose, code = make_counter(4.0), make_counter(3.0)
print("prose:", prose("x" * 400), "| code:", code("x" * 400), "|", prose.description)

# --- a decorator, with and without functools.wraps -------------------------------


def timed(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            print(f"  {fn.__name__} took {(time.perf_counter() - start) * 1000:.1f} ms")

    return wrapper


def naive(fn):
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


@timed
def slow_embed(n: int) -> int:
    """Pretend to embed n texts."""
    time.sleep(0.01)
    return n


@naive
def other() -> None:
    """Docs that get lost."""


slow_embed(3)
print("with wraps:", slow_embed.__name__, "|", slow_embed.__doc__)
print("without wraps:", other.__name__, "|", other.__doc__)

# --- a decorator factory (decorator with arguments) --------------------------------


def retry(times: int):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except ConnectionError as exc:
                    print(f"  attempt {attempt} failed: {exc}")
                    if attempt == times:
                        raise
            return None

        return wrapper

    return decorator


calls = {"n": 0}


@retry(times=3)
def flaky() -> str:
    calls["n"] += 1
    if calls["n"] < 3:
        raise ConnectionError("network blip")
    return "ok"


print("flaky() ->", flaky())

# --- lru_cache ------------------------------------------------------------------------


@lru_cache(maxsize=1)
def load_settings() -> dict:
    print("  (reading configuration... only once)")
    return {"top_k": 6}


s1, s2 = load_settings(), load_settings()
print("same object:", s1 is s2, "| cache:", load_settings.cache_info())

# --- partial --------------------------------------------------------------------------
short_search = partial(search, top_k=1)
print(short_search("e-4012"))
