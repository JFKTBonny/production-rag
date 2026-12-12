"""Module 08 exercises: exceptions and logging.

python prerequisites/08_errors_and_logging/exercises.py
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

log = logging.getLogger("prereq.exercises")


# ----------------------------------------------------------------------------- 1
class ConfigError(Exception):
    """Do not change. Raised for invalid configuration."""


def parse_int_setting(name: str, raw: str, minimum: int = 0) -> int:
    """Parse an integer setting.

    - Not an integer: raise ConfigError, CHAINED from the original ValueError
      (`raise ... from exc`), with a message containing `name` and `raw`.
    - Below `minimum`: raise ConfigError (message containing `name`).
    - Leading/trailing whitespace is allowed: " 42 " -> 42.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 2
def process_all(items: Iterable[T], fn: Callable[[T], R]) -> tuple[list[R], list[str]]:
    """Apply fn to every item, isolating failures.

    Returns (results, errors). For each item whose fn raises an `Exception`,
    append f"{item}: {exc}" to errors, log it with `log.exception(...)`,
    and continue. KeyboardInterrupt must NOT be caught.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 3
class JsonFormatter(logging.Formatter):
    """Format each record as ONE line of JSON containing:

    - "level": the level name, "logger": the logger name,
      "event": the formatted message (record.getMessage())
    - every custom field passed via `extra=` (attributes that a plain
      LogRecord doesn't have)
    - "exc": the formatted traceback text, only if record.exc_info is set
    Values that aren't JSON-serialisable must be converted with str().
    """

    def format(self, record: logging.LogRecord) -> str:
        raise NotImplementedError


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
