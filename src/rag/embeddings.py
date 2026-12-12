"""Embedding providers behind one small interface.

Every provider returns L2-normalised float32 numpy arrays. Normalising means
cosine similarity == dot product, and it makes scores comparable across
providers and over time.

Two rules that prevent the most common production incidents
-----------------------------------------------------------
1. **Validate the dimension at start-up.** If someone changes the model in
   config but not the database column, inserts fail at 3 a.m. - or worse, a
   model with the *same* dimension silently produces vectors that live in a
   different space from the ones already stored. We check the dimension here,
   and the store records which model produced each vector.
2. **Queries and documents may need different treatment.** Asymmetric models
   (BGE, E5, ...) expect an instruction prefix on queries only. That is why the
   interface has two methods instead of one.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from rag.config import Settings

log = logging.getLogger(__name__)


class EmbeddingConfigError(RuntimeError):
    pass


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


class LocalEmbedder:
    """sentence-transformers model running in-process (CPU or GPU).

    Good default for development and for data that must not leave your
    infrastructure. bge-small-en-v1.5 is ~130 MB and embeds a few hundred
    chunks per second on a laptop CPU.
    """

    def __init__(self, model_name: str, dim: int, batch_size: int = 64, query_prefix: str = ""):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingConfigError(
                "local embeddings need: pip install 'production-rag[local]'"
            ) from exc
        self.model_name = model_name
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self._model = SentenceTransformer(model_name)
        actual = self._model.get_sentence_embedding_dimension()
        if actual != dim:
            raise EmbeddingConfigError(
                f"{model_name} produces {actual}-d vectors but RAG_EMBEDDING_DIM={dim}"
            )
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([self.query_prefix + text])[0]


class OpenAIEmbedder:
    """Hosted embeddings (text-embedding-3-small / -large).

    Retries with exponential back-off on 429/5xx are handled by the SDK
    (``max_retries``). We batch requests to stay under per-request limits.
    """

    def __init__(
        self,
        model_name: str,
        dim: int,
        batch_size: int = 128,
        api_key: str | None = None,
        query_prefix: str = "",
    ):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise EmbeddingConfigError(
                "OpenAI embeddings need: pip install 'production-rag[openai]'"
            ) from exc
        self.model_name = model_name
        self.dim = dim
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self._client = OpenAI(api_key=api_key, max_retries=5, timeout=60)
        # text-embedding-3-* support native dimension reduction (Matryoshka).
        self._supports_dimensions = model_name.startswith("text-embedding-3")

    def _embed_batch(self, batch: list[str]) -> np.ndarray:
        kwargs: dict = {"model": self.model_name, "input": batch}
        if self._supports_dimensions:
            kwargs["dimensions"] = self.dim
        response = self._client.embeddings.create(**kwargs)
        rows = [d.embedding for d in sorted(response.data, key=lambda d: d.index)]
        vectors = np.asarray(rows, dtype=np.float32)
        if vectors.shape[1] != self.dim:
            raise EmbeddingConfigError(
                f"{self.model_name} returned {vectors.shape[1]}-d vectors, expected {self.dim}"
            )
        return l2_normalize(vectors)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # Empty strings are rejected by the API; they should never reach here,
        # but replace defensively rather than fail a whole batch.
        cleaned = [t if t.strip() else " " for t in texts]
        parts = [
            self._embed_batch(cleaned[i : i + self.batch_size])
            for i in range(0, len(cleaned), self.batch_size)
        ]
        return np.vstack(parts)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([self.query_prefix + text])[0]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "local":
        return LocalEmbedder(
            settings.embedding_model,
            settings.embedding_dim,
            settings.embedding_batch_size,
            settings.embedding_query_prefix,
        )
    if settings.embedding_provider == "openai":
        key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
        return OpenAIEmbedder(
            settings.embedding_model,
            settings.embedding_dim,
            settings.embedding_batch_size,
            key,
            settings.embedding_query_prefix,
        )
    raise EmbeddingConfigError(f"unknown embedding provider: {settings.embedding_provider}")
