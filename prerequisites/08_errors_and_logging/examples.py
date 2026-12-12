"""Runnable tour of exception handling and structured logging.

python prerequisites/08_errors_and_logging/examples.py
"""

from __future__ import annotations

import json
import logging
import sys
import traceback

# --- try / except / else / finally -----------------------------------------------------


def parse_top_k(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        print(f"  {raw!r}: not a number")
        return 6
    else:
        print(f"  {raw!r}: parsed")
        return value
    finally:
        print(f"  {raw!r}: finally always runs")


parse_top_k("8")
parse_top_k("eight")

# --- exception chaining ---------------------------------------------------------------------


class ConfigError(Exception):
    """Raised when configuration is invalid."""


def load_dim(raw: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"RAG_EMBEDDING_DIM must be an integer, got {raw!r}") from exc


try:
    load_dim("384d")
except ConfigError as exc:
    print("\ncaught:", exc)
    print("caused by:", repr(exc.__cause__))
    print("traceback shows both:")
    traceback.print_exception(exc, file=sys.stdout, limit=1)

# --- batch resilience: one failure doesn't stop the batch --------------------------------


def load(name: str) -> str:
    if name.endswith(".bin"):
        raise ValueError(f"unsupported file type: {name}")
    return name.upper()


loaded, errors = [], []
for name in ["a.md", "b.bin", "c.md"]:
    try:
        loaded.append(load(name))
    except Exception as exc:  # boundary: isolate per item, but RECORD the failure
        errors.append(f"{name}: {exc}")
print("\nloaded:", loaded, "| errors:", errors)

# --- logging: levels, per-module loggers, structured extras ----------------------------

_STANDARD = set(logging.LogRecord("x", 0, "x", 0, "x", None, None).__dict__) | {"message"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"level": record.levelname, "logger": record.name, "event": record.getMessage()}
        payload.update({k: v for k, v in record.__dict__.items() if k not in _STANDARD})
        return json.dumps(payload, default=str)


handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)

log = logging.getLogger("rag.pipeline")
print()
log.debug("not shown: level is INFO")
log.info("answer", extra={"request_id": "abc123", "answered": True, "timings_ms": {"total": 812.4}})
log.warning("answer has no citations", extra={"request_id": "abc124"})
try:
    1 / 0
except ZeroDivisionError:
    log.exception("failed to score chunk", extra={"chunk_id": "c9"})
