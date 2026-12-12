"""Module 10 exercises: a tiny SQLite document store.

Every function receives an open sqlite3.Connection whose row_factory is
sqlite3.Row and which has foreign keys enabled. ALWAYS use parameters (?).

    python prerequisites/10_databases_with_sql/exercises.py
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence


# ----------------------------------------------------------------------------- 1
def create_schema(conn: sqlite3.Connection) -> None:
    """Create (if they don't exist):

    documents(source TEXT PRIMARY KEY, content_hash TEXT NOT NULL,
              chunk_count INTEGER NOT NULL)
    chunks(id TEXT PRIMARY KEY,
           document_source TEXT NOT NULL REFERENCES documents(source) ON DELETE CASCADE,
           chunk_index INTEGER NOT NULL,
           text TEXT NOT NULL)
    and an index on chunks(document_source).

    Calling it twice must not fail.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 2
def replace_document(
    conn: sqlite3.Connection, source: str, content_hash: str, chunk_texts: Sequence[str]
) -> None:
    """ATOMICALLY replace a document and its chunks:

    - upsert the documents row (content_hash and chunk_count = len(chunk_texts))
    - delete the document's old chunks
    - insert the new chunks with id f"{source}#{i}", chunk_index i
      (use executemany)

    If anything fails (e.g. a chunk text is None), NOTHING must change: the old
    document and chunks stay exactly as they were, and the exception propagates.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 3
def document_hash(conn: sqlite3.Connection, source: str) -> str | None:
    """Return the stored content_hash for `source`, or None."""
    raise NotImplementedError


def chunks_for(conn: sqlite3.Connection, source: str) -> list[str]:
    """Return the chunk texts of `source`, ordered by chunk_index."""
    raise NotImplementedError


def search(conn: sqlite3.Connection, term: str, limit: int = 5) -> list[tuple[str, int]]:
    """Case-insensitive substring search over chunk text.

    Return up to `limit` (document_source, chunk_index) pairs ordered by
    document_source then chunk_index. `term` is untrusted user input: it may
    contain quotes, % or _ - these must be matched LITERALLY.
    (Hint: LIKE ... ESCAPE '\\' and escape \\, % and _ in the term.)
    """
    raise NotImplementedError


def delete_document(conn: sqlite3.Connection, source: str) -> None:
    """Delete the document; its chunks must disappear via ON DELETE CASCADE
    (do not delete them explicitly). Commit the change."""
    raise NotImplementedError


def stats(conn: sqlite3.Connection) -> dict[str, int]:
    """Return {"documents": <count>, "chunks": <count>} with ONE query."""
    raise NotImplementedError


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
