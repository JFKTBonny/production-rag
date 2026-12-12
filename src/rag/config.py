"""All runtime configuration, in one typed place.

Why a single Settings object?
-----------------------------
RAG quality is governed by a handful of numbers (chunk size, overlap, how many
candidates each retriever returns, how many chunks reach the LLM...). When
those numbers are scattered as defaults across modules, nobody can say which
configuration produced a given evaluation score. Keeping them here means:

* every knob is documented next to its default,
* every value can be overridden by an environment variable (``RAG_<NAME>``),
* the evaluation script can dump the exact settings it ran with.

Settings are validated at start-up, so a typo'd value fails fast instead of
silently degrading answers in production.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RAG_",
        extra="ignore",
    )

    # ------------------------------------------------------------------ storage
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    db_pool_min: int = Field(1, ge=1)
    db_pool_max: int = Field(10, ge=1)
    # HNSW search breadth. Higher = better recall, slower queries. Must be >=
    # the number of candidates you ask for, or pgvector silently returns fewer.
    hnsw_ef_search: int = Field(100, ge=10, le=1000)
    # pgvector >= 0.8: keep scanning the HNSW graph when a metadata filter
    # removes candidates, instead of returning too few rows.
    hnsw_iterative_scan: bool = True

    # --------------------------------------------------------------- embeddings
    embedding_provider: Literal["local", "openai"] = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(384, ge=8)
    embedding_batch_size: int = Field(64, ge=1)
    # Some models (BGE, E5...) are trained with an instruction prefix on the
    # *query* side only. Getting this wrong costs several points of recall.
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # ---------------------------------------------------------------- chunking
    # Budgets are in tokens (cl100k), not characters. Keep chunk_size below
    # the embedding model's max sequence length (bge-small: 512 word pieces),
    # leaving room for the contextual header we prepend to every chunk.
    chunk_size_tokens: int = Field(350, ge=50)
    chunk_overlap_tokens: int = Field(50, ge=0)

    # ---------------------------------------------------------------- retrieval
    # How many candidates EACH retriever (vector, keyword) returns before fusion.
    retrieval_candidates: int = Field(30, ge=1, le=500)
    # Reciprocal Rank Fusion constant. 60 is the value from the original paper
    # and is rarely worth tuning.
    rrf_k: int = Field(60, ge=1)
    # How many fused candidates go into the (expensive) cross-encoder.
    rerank_pool: int = Field(20, ge=1)
    rerank_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Chunks scoring below this (0..1 after the reranker) are dropped. Being
    # strict here is what lets the system say "I don't know" honestly.
    min_rerank_score: float = Field(0.05, ge=0.0, le=1.0)
    # Final number of chunks handed to the LLM.
    final_top_k: int = Field(6, ge=1, le=50)
    # Diversity guard: at most this many chunks from the same document.
    max_chunks_per_source: int = Field(3, ge=1)

    # --------------------------------------------------------------- generation
    llm_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = Field(1024, ge=64)
    # None = use the model's default. Set explicitly only if you measured a win.
    llm_temperature: float | None = None
    llm_timeout_s: float = Field(60.0, gt=0)

    # ------------------------------------------------------------------ secrets
    # Read from the conventional, un-prefixed variable names.
    anthropic_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("ANTHROPIC_API_KEY", "RAG_ANTHROPIC_API_KEY")
    )
    openai_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("OPENAI_API_KEY", "RAG_OPENAI_API_KEY")
    )

    # --------------------------------------------------------------------- api
    # If set, every request except health checks must send X-API-Key.
    api_key: SecretStr | None = None
    # The /ingest endpoint only reads files under this directory. Never let an
    # HTTP caller point the server at arbitrary paths on disk.
    ingest_root: str = "data"
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")
        if self.db_pool_min > self.db_pool_max:
            raise ValueError("db_pool_min must be <= db_pool_max")
        if self.hnsw_ef_search < self.retrieval_candidates:
            raise ValueError(
                "hnsw_ef_search must be >= retrieval_candidates, otherwise the vector "
                "index can return fewer rows than requested"
            )
        if self.embedding_provider == "openai" and self.embedding_query_prefix.startswith(
            "Represent this sentence"
        ):
            # The BGE instruction makes OpenAI embeddings slightly worse.
            self.embedding_query_prefix = ""
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (cached so .env is read once)."""
    return Settings()
