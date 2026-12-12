"""Module 07 reference solutions. Try the exercises first!"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(5, ge=1, le=20)
    sources: list[str] = Field(default_factory=list)

    @field_validator("query")
    @classmethod
    def strip_and_check(cls, v: str) -> str:
        v = v.strip()
        if not 1 <= len(v) <= 200:
            raise ValueError("query must be 1-200 characters after stripping")
        return v


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PREREQ_", extra="ignore", env_file=None)

    chunk_size: int = Field(350, ge=50)
    chunk_overlap: int = Field(50, ge=0)
    api_key: SecretStr | None = None
    log_level: str = "INFO"

    @field_validator("log_level")
    @classmethod
    def valid_level(cls, v: str) -> str:
        v = v.upper()
        if v not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ValueError(f"invalid log level: {v}")
        return v

    @model_validator(mode="after")
    def overlap_smaller_than_size(self) -> AppSettings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


def validation_messages(model: type, data: dict[str, Any]) -> dict[str, str]:
    try:
        model(**data)
    except ValidationError as exc:
        return {str(e["loc"][0]) if e["loc"] else "__root__": e["msg"] for e in exc.errors()}
    return {}


def safe_dump(settings: Any) -> dict[str, Any]:
    return {k: v for k, v in settings.model_dump().items() if not isinstance(v, SecretStr)}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
