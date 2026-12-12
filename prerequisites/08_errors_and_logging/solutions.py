"""Module 08 reference solutions. Try the exercises first!"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from typing import Any, TypeVar

T = TypeVar("T")
R = TypeVar("R")

log = logging.getLogger("prereq.exercises")


class ConfigError(Exception):
    """Raised for invalid configuration."""


def parse_int_setting(name: str, raw: str, minimum: int = 0) -> int:
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


def process_all(items: Iterable[T], fn: Callable[[T], R]) -> tuple[list[R], list[str]]:
    results: list[R] = []
    errors: list[str] = []
    for item in items:
        try:
            results.append(fn(item))
        except Exception as exc:  # Exception, not BaseException: Ctrl-C still works
            log.exception("item failed", extra={"item": str(item)})
            errors.append(f"{item}: {exc}")
    return results, errors


# Attributes every LogRecord has. Anything else came from `extra=`.
_STANDARD_ATTRS = set(logging.LogRecord("x", 0, "x", 0, "x", None, None).__dict__) | {
    "message",
    "asctime",
    "taskName",
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS:
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
