"""The storage contract.

The pipeline depends on this Protocol, not on Postgres. That buys two things:

* tests run against ``InMemoryStore`` in milliseconds, with no database;
* swapping to another backend (Qdrant, OpenSearch, Elasticsearch, Vespa...)
  means implementing these methods, not rewriting the pipeline.

Note that the contract includes *keyword* search. Hybrid retrieval is not an
optional extra in production: pure vector search is reliably weak on exact
identifiers (error codes, SKUs, function names, people's names), which are
precisely what users type into a search box.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from rag.models import Chunk, Document, RetrievedChunk


class SearchFilters(dict[str, Any]):
    """Optional filters understood by every store.

    Supported keys:
      * ``sources``: list[str] - only these document sources
      * ``metadata``: dict - chunk metadata must contain these key/values
    """


class VectorStore(Protocol):
    def init_schema(self) -> None: ...

    def document_state(self, source: str) -> tuple[str, str] | None:
        """Return (content_hash, embedding_model) for a stored document."""
        ...

    def cached_embeddings(self, source: str, embedding_model: str) -> dict[str, np.ndarray]:
        """Map embedding_hash -> vector for chunks already stored for ``source``."""
        ...

    def replace_document(
        self,
        doc: Document,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
        embedding_model: str,
    ) -> None:
        """Atomically replace everything stored for ``doc.source``."""
        ...

    def delete_document(self, source: str) -> None: ...

    def list_sources(self, prefix: str = "") -> list[str]: ...

    def vector_search(
        self, query_vector: np.ndarray, k: int, filters: SearchFilters | None = None
    ) -> list[RetrievedChunk]: ...

    def keyword_search(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> list[RetrievedChunk]: ...

    def stats(self) -> dict[str, int]: ...

    def ping(self) -> bool: ...

    def close(self) -> None: ...
