"""Runnable tour of pydantic and pydantic-settings.

python prerequisites/07_pydantic_and_settings/examples.py
"""

from __future__ import annotations

import os

from pydantic import BaseModel, Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=200)
    top_k: int = Field(5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def strip(cls, v: str) -> str:
        return v.strip()


print(QueryRequest(question="  refunds?  ", top_k="7"))  # coerced and stripped

try:
    QueryRequest(question="", top_k=99)
except ValidationError as exc:
    print(f"{exc.error_count()} errors:")
    for err in exc.errors():
        print(f"  {err['loc']}: {err['msg']}")

print("dump:", QueryRequest(question="x").model_dump())
print("schema keys:", list(QueryRequest.model_json_schema()["properties"]))


class Chunking(BaseModel):
    size: int
    overlap: int

    @model_validator(mode="after")
    def check(self) -> Chunking:
        if self.overlap >= self.size:
            raise ValueError("overlap must be smaller than size")
        return self


try:
    Chunking(size=100, overlap=100)
except ValidationError as exc:
    print("cross-field rule:", exc.errors()[0]["msg"])


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DEMO_", extra="ignore")
    top_k: int = 6
    api_key: SecretStr | None = None


os.environ["DEMO_TOP_K"] = "9"
os.environ["DEMO_API_KEY"] = "sk-very-secret"
s = Settings()
print("from env:", s)  # api_key is masked
print("explicit access:", s.api_key.get_secret_value() if s.api_key else None)
print("constructor beats env:", Settings(top_k=2).top_k)

os.environ["DEMO_TOP_K"] = "lots"
try:
    Settings()
except ValidationError as exc:
    print("bad env var fails fast:", exc.errors()[0]["msg"])
finally:
    del os.environ["DEMO_TOP_K"], os.environ["DEMO_API_KEY"]
