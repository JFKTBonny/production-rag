"""Postgres + pgvector implementation of the VectorStore contract.

Why Postgres?
-------------
For most teams the best vector database is the database they already run.
One Postgres instance gives you:

* approximate nearest-neighbour search (pgvector HNSW index),
* keyword search with stemming and ranking (built-in tsvector / GIN index),
* transactions - a re-indexed document is swapped in atomically, so a query
  never sees half of the old version and half of the new one,
* backups, replication, access control and monitoring you already have.

Dedicated vector databases start to pay off at roughly tens of millions of
vectors or very high QPS; this class is the seam where you would swap one in.

Schema overview
---------------
documents(source PK, title, content_hash, embedding_model, metadata, ...)
chunks(id PK, document_source FK -> documents ON DELETE CASCADE,
       text, header, embedding vector(N), tsv tsvector GENERATED, ...)

The ``tsv`` column is *generated* by Postgres from the header (weight A) and
the text (weight B), so keyword search can never drift out of sync with the
stored text, and a match in a section title ranks above a match in the body.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from rag.models import Chunk, Document, RetrievedChunk
from rag.store.base import SearchFilters

log = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _schema_sql(dim: int) -> str:
    # `dim` is an int validated by Settings, so interpolating it is safe.
    return f"""
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE IF NOT EXISTS documents (
        source           TEXT PRIMARY KEY,
        title            TEXT,
        content_hash     TEXT NOT NULL,
        embedding_model  TEXT NOT NULL,
        chunk_count      INT  NOT NULL,
        metadata         JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        ingested_at      TIMESTAMPTZ NOT NULL DEFAULT now()
    );

    CREATE TABLE IF NOT EXISTS chunks (
        id               TEXT PRIMARY KEY,
        document_source  TEXT NOT NULL REFERENCES documents(source) ON DELETE CASCADE,
        chunk_index      INT  NOT NULL,
        text             TEXT NOT NULL,
        header           TEXT NOT NULL DEFAULT '',
        heading_path     TEXT[] NOT NULL DEFAULT '{{}}',
        token_count      INT  NOT NULL,
        metadata         JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        embedding        vector({dim}) NOT NULL,
        embedding_hash   TEXT NOT NULL,
        embedding_model  TEXT NOT NULL,
        tsv              tsvector GENERATED ALWAYS AS (
                             setweight(to_tsvector('english', coalesce(header, '')), 'A') ||
                             setweight(to_tsvector('english', text), 'B')
                         ) STORED
    );

    -- Approximate nearest neighbour index. Cosine ops because our vectors are
    -- normalised. m / ef_construction are pgvector defaults; raise them for
    -- better recall on large corpora at the cost of build time and memory.
    CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
        ON chunks USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64);

    CREATE INDEX IF NOT EXISTS chunks_tsv_gin        ON chunks USING gin (tsv);
    CREATE INDEX IF NOT EXISTS chunks_metadata_gin   ON chunks USING gin (metadata jsonb_path_ops);
    CREATE INDEX IF NOT EXISTS chunks_document_idx   ON chunks (document_source, chunk_index);
    """


def build_or_tsquery(query: str) -> str:
    """Turn a natural-language question into an OR-ed tsquery string.

    ``websearch_to_tsquery`` / ``plainto_tsquery`` AND every term together.
    That suits a search box, but for questions ("how many days do I have to
    ask for a refund") it means one unmatched word ("many") returns nothing.
    OR-ing the terms and letting ``ts_rank_cd`` reward chunks that match more
    of them works much better as a recall-oriented retriever. Only \\w+
    tokens survive, so the string is always safe to pass to to_tsquery.
    """
    terms = [t for t in _WORD_RE.findall(query.lower()) if len(t) > 1 or t.isdigit()]
    return " | ".join(dict.fromkeys(terms))  # de-duplicate, keep order


def _where(filters: SearchFilters | None, params: dict[str, Any]) -> str:
    clauses: list[str] = []
    if filters:
        if filters.get("sources"):
            clauses.append("document_source = ANY(%(f_sources)s)")
            params["f_sources"] = list(filters["sources"])
        if filters.get("metadata"):
            clauses.append("metadata @> %(f_metadata)s")
            params["f_metadata"] = Jsonb(filters["metadata"])
    return " AND ".join(clauses)


def _to_numpy(value: Any) -> np.ndarray:
    """pgvector returns numpy arrays in older releases and a ``Vector`` object
    (with ``.to_numpy()``) in newer ones. Accept both."""
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    return np.asarray(value, dtype=np.float32)


def _row_to_retrieved(row: Mapping[str, Any], score_name: str) -> RetrievedChunk:
    return RetrievedChunk(
        id=row["id"],
        document_source=row["document_source"],
        text=row["text"],
        header=row["header"],
        metadata=row["metadata"] or {},
        scores={score_name: float(row["score"])},
    )


class PostgresStore:
    def __init__(
        self,
        dsn: str,
        dim: int,
        pool_min: int = 1,
        pool_max: int = 10,
        hnsw_ef_search: int = 100,
        hnsw_iterative_scan: bool = True,
    ):
        self.dsn = dsn
        self.dim = dim
        self.hnsw_ef_search = hnsw_ef_search
        self._want_iterative_scan = hnsw_iterative_scan
        self._iterative_scan = False
        self._pool_args = (pool_min, pool_max)
        self._pool: ConnectionPool[psycopg.Connection[DictRow]] | None = None

    # ----------------------------------------------------------------- set-up
    def init_schema(self) -> None:
        """Create extension, tables and indexes (idempotent), then verify that
        the stored vector dimension matches the configured model."""
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            conn.execute(_schema_sql(self.dim))
            row = conn.execute(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = to_regclass('chunks') AND attname = 'embedding'"
            ).fetchone()
            if row and row[0] != f"vector({self.dim})":
                raise RuntimeError(
                    f"chunks.embedding is {row[0]} but the configured model produces "
                    f"vector({self.dim}). Changing embedding models needs a re-index: "
                    "see docs/operations.md 'Changing the embedding model'."
                )
            version = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
            major_minor = tuple(int(x) for x in version[0].split(".")[:2]) if version else (0, 0)
            self._iterative_scan = self._want_iterative_scan and major_minor >= (0, 8)
        log.info("schema ready", extra={"dim": self.dim, "pgvector": version and version[0]})

    @property
    def pool(self) -> ConnectionPool[psycopg.Connection[DictRow]]:
        if self._pool is None:

            def configure(conn: psycopg.Connection[DictRow]) -> None:
                register_vector(conn)  # teach psycopg the `vector` type <-> numpy
                conn.commit()

            self._pool = ConnectionPool(
                self.dsn,
                connection_class=psycopg.Connection[DictRow],
                min_size=self._pool_args[0],
                max_size=self._pool_args[1],
                kwargs={"row_factory": dict_row},
                configure=configure,
                open=True,
            )
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def ping(self) -> bool:
        try:
            with self.pool.connection() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception:
            log.exception("database ping failed")
            return False

    # -------------------------------------------------------------- ingestion
    def document_state(self, source: str) -> tuple[str, str] | None:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT content_hash, embedding_model FROM documents WHERE source = %s",
                (source,),
            ).fetchone()
        return (row["content_hash"], row["embedding_model"]) if row else None

    def cached_embeddings(self, source: str, embedding_model: str) -> dict[str, np.ndarray]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT embedding_hash, embedding FROM chunks "
                "WHERE document_source = %s AND embedding_model = %s",
                (source, embedding_model),
            ).fetchall()
        return {r["embedding_hash"]: _to_numpy(r["embedding"]) for r in rows}

    def replace_document(
        self,
        doc: Document,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
        embedding_model: str,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        with self.pool.connection() as conn, conn.transaction():
            conn.execute(
                """
                INSERT INTO documents
                    (source, title, content_hash, embedding_model, chunk_count, metadata)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (source) DO UPDATE SET
                    title = EXCLUDED.title,
                    content_hash = EXCLUDED.content_hash,
                    embedding_model = EXCLUDED.embedding_model,
                    chunk_count = EXCLUDED.chunk_count,
                    metadata = EXCLUDED.metadata,
                    ingested_at = now()
                """,
                (
                    doc.source,
                    doc.title,
                    doc.content_hash,
                    embedding_model,
                    len(chunks),
                    Jsonb(doc.metadata),
                ),
            )
            conn.execute("DELETE FROM chunks WHERE document_source = %s", (doc.source,))
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO chunks
                        (id, document_source, chunk_index, text, header, heading_path,
                         token_count, metadata, embedding, embedding_hash, embedding_model)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            c.id,
                            c.document_source,
                            c.index,
                            c.text,
                            c.header,
                            list(c.heading_path),
                            c.token_count,
                            Jsonb(c.metadata),
                            np.asarray(vec, dtype=np.float32),
                            c.embedding_hash,
                            embedding_model,
                        )
                        for c, vec in zip(chunks, embeddings, strict=True)
                    ],
                )

    def delete_document(self, source: str) -> None:
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM documents WHERE source = %s", (source,))

    def list_sources(self, prefix: str = "") -> list[str]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT source FROM documents WHERE starts_with(source, %s) ORDER BY source",
                (prefix,),
            ).fetchall()
        return [r["source"] for r in rows]

    def stats(self) -> dict[str, int]:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT (SELECT count(*) FROM documents) AS documents, "
                "(SELECT count(*) FROM chunks) AS chunks"
            ).fetchone()
        if row is None:  # unreachable: a scalar SELECT always returns one row
            return {"documents": 0, "chunks": 0}
        return {"documents": int(row["documents"]), "chunks": int(row["chunks"])}

    # -------------------------------------------------------------- retrieval
    def vector_search(
        self, query_vector: np.ndarray, k: int, filters: SearchFilters | None = None
    ) -> list[RetrievedChunk]:
        params: dict[str, Any] = {"q": np.asarray(query_vector, dtype=np.float32), "k": k}
        where = _where(filters, params)
        sql = f"""
            SELECT id, document_source, text, header, metadata,
                   1 - (embedding <=> %(q)s) AS score
            FROM chunks
            {"WHERE " + where if where else ""}
            ORDER BY embedding <=> %(q)s
            LIMIT %(k)s
        """
        with self.pool.connection() as conn, conn.transaction():
            # set_config(..., is_local => true) == SET LOCAL, but accepts bind
            # parameters and is scoped to this transaction only.
            conn.execute(
                "SELECT set_config('hnsw.ef_search', %s, true)", (str(self.hnsw_ef_search),)
            )
            if where and self._iterative_scan:
                conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_retrieved(r, "vector") for r in rows]

    def keyword_search(
        self, query: str, k: int, filters: SearchFilters | None = None
    ) -> list[RetrievedChunk]:
        tsquery = build_or_tsquery(query)
        if not tsquery:
            return []
        params: dict[str, Any] = {"tsq": tsquery, "k": k}
        where = _where(filters, params)
        sql = f"""
            SELECT id, document_source, text, header, metadata,
                   ts_rank_cd(tsv, q, 32) AS score  -- 32: normalise rank to 0..1
            FROM chunks, to_tsquery('english', %(tsq)s) AS q
            WHERE tsv @@ q {"AND " + where if where else ""}
            ORDER BY score DESC
            LIMIT %(k)s
        """
        with self.pool.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_retrieved(r, "keyword") for r in rows]
