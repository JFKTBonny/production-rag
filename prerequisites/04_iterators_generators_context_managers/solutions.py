"""Module 04 reference solutions. Try the exercises first!"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


def batched(items: Iterable[T], size: int) -> Iterator[list[T]]:
    if size < 1:
        raise ValueError("size must be >= 1")
    it = iter(items)  # one shared iterator: each islice continues where the last stopped
    while batch := list(islice(it, size)):
        yield batch


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:  # the file stays open only while iterating
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{Path(path).name}:{line_no}: invalid JSON ({exc})") from exc


@contextmanager
def stage_timer(timings: dict[str, float], stage: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = (time.perf_counter() - start) * 1000


class Transaction:
    def __init__(self, log: list[str]):
        self.log = log

    def __enter__(self) -> Transaction:
        self.log.append("BEGIN")
        return self

    def execute(self, sql: str) -> None:
        self.log.append(sql)

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.log.append("COMMIT" if exc_type is None else "ROLLBACK")
        return False


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
