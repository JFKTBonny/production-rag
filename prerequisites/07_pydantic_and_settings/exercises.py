"""Module 07 exercises: pydantic and pydantic-settings.

python prerequisites/07_pydantic_and_settings/exercises.py
"""

from __future__ import annotations

from typing import Any

from pydantic import (
    BaseModel,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


# ----------------------------------------------------------------------------- 1
class SearchRequest:
    """Make this a pydantic BaseModel with:

    - query: str, required, 1..200 characters AFTER stripping surrounding
      whitespace (so "   " is invalid); the stored value is stripped
    - top_k: int, default 5, between 1 and 20 inclusive
    - sources: list[str], default a new empty list
    """

    def __init__(self, **kwargs: Any):
        raise NotImplementedError


# ----------------------------------------------------------------------------- 2
class AppSettings:
    """Make this a pydantic-settings BaseSettings reading env vars with the
    prefix "PREREQ_" (e.g. PREREQ_CHUNK_SIZE), ignoring unknown variables and
    NOT reading any .env file. Fields:

    - chunk_size: int = 350, must be >= 50
    - chunk_overlap: int = 50, must be >= 0
    - api_key: SecretStr | None = None
    - log_level: str = "INFO", stored UPPER-CASED, must be one of
      DEBUG, INFO, WARNING, ERROR (case-insensitive on input)

    Cross-field rule: chunk_overlap must be smaller than chunk_size.
    """

    def __init__(self, **kwargs: Any):
        raise NotImplementedError


# ----------------------------------------------------------------------------- 3
def validation_messages(model: type, data: dict[str, Any]) -> dict[str, str]:
    """Validate `data` against `model`. Return {} if valid; otherwise map each
    failing field name (the first element of the error 'loc', or "__root__" if
    the loc is empty) to its error message ('msg')."""
    raise NotImplementedError


def safe_dump(settings: Any) -> dict[str, Any]:
    """Return settings.model_dump() WITHOUT any field whose value is a SecretStr
    (so it can be written to a report or log safely)."""
    raise NotImplementedError


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
