"""Runnable tour of generators and context managers.

python prerequisites/04_iterators_generators_context_managers/examples.py
"""

from __future__ import annotations

import time
from contextlib import contextmanager, suppress
from itertools import chain, islice, pairwise

# --- generators are lazy -------------------------------------------------------------


def load_documents(names):
    for name in names:
        print(f"  loading {name}")
        yield f"<contents of {name}>"


gen = load_documents(["a.md", "b.md", "c.md"])
print("generator created, nothing loaded yet:", gen)
print("first:", next(gen))
print("rest:", list(gen))
print("again (exhausted):", list(gen))

# --- pipelines of generators -------------------------------------------------------


def numbers():
    n = 0
    while True:  # infinite! fine, because consumers only pull what they need
        yield n
        n += 1


evens = (n for n in numbers() if n % 2 == 0)
print("first 5 evens:", list(islice(evens, 5)))
print("chain:", list(chain("ab", [1, 2])))
print("pairwise:", list(pairwise([1, 2, 3, 4])))

# --- memory: list vs generator ---------------------------------------------------------
import sys

as_list = [i for i in range(1_000_000)]
as_gen = (i for i in range(1_000_000))
print(f"list: {sys.getsizeof(as_list):,} bytes | generator: {sys.getsizeof(as_gen)} bytes")

# --- a class-based context manager -------------------------------------------------


class FakeTransaction:
    def __init__(self, log: list[str]):
        self.log = log

    def __enter__(self):
        self.log.append("BEGIN")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.log.append("COMMIT" if exc_type is None else f"ROLLBACK ({exc})")
        return False  # never swallow exceptions


log: list[str] = []
with FakeTransaction(log):
    log.append("INSERT 1")
with suppress(ValueError), FakeTransaction(log):
    log.append("INSERT 2")
    raise ValueError("constraint violated")
print("transaction log:", log)

# --- @contextmanager -----------------------------------------------------------------------


@contextmanager
def stage_timer(timings: dict[str, float], stage: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = round((time.perf_counter() - start) * 1000, 1)


timings: dict[str, float] = {}
with stage_timer(timings, "embed"):
    time.sleep(0.02)
with suppress(RuntimeError), stage_timer(timings, "generate"):
    time.sleep(0.01)
    raise RuntimeError("LLM timeout")
print("timings (failed stage still recorded):", timings)
