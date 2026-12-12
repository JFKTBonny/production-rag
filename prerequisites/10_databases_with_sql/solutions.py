"""Module 10 reference solutions. Try the exercises first!"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    source        TEXT PRIMARY KEY,
    content_hash  TEXT NOT NULL,
    chunk_count   INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id               TEXT PRIMARY KEY,
    document_source  TEXT NOT NULL REFERENCES documents(source) ON DELETE CASCADE,
    chunk_index      INTEGER NOT NULL,
    text             TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_source);
"""


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def replace_document(
    conn: sqlite3.Connection, source: str, content_hash: str, chunk_texts: Sequence[str]
) -> None:
    with conn:  # one transaction: commit on success, roll back on any exception
        conn.execute(
            """
            INSERT INTO documents (source, content_hash, chunk_count) VALUES (?, ?, ?)
            ON CONFLICT (source) DO UPDATE SET
                content_hash = excluded.content_hash,
                chunk_count = excluded.chunk_count
            """,
            (source, content_hash, len(chunk_texts)),
        )
        conn.execute("DELETE FROM chunks WHERE document_source = ?", (source,))
        conn.executemany(
            "INSERT INTO chunks (id, document_source, chunk_index, text) VALUES (?, ?, ?, ?)",
            [(f"{source}#{i}", source, i, text) for i, text in enumerate(chunk_texts)],
        )


def document_hash(conn: sqlite3.Connection, source: str) -> str | None:
    row = conn.execute("SELECT content_hash FROM documents WHERE source = ?", (source,)).fetchone()
    return row["content_hash"] if row else None


def chunks_for(conn: sqlite3.Connection, source: str) -> list[str]:
    rows = conn.execute(
        "SELECT text FROM chunks WHERE document_source = ? ORDER BY chunk_index", (source,)
    ).fetchall()
    return [r["text"] for r in rows]


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def search(conn: sqlite3.Connection, term: str, limit: int = 5) -> list[tuple[str, int]]:
    rows = conn.execute(
        """
        SELECT document_source, chunk_index FROM chunks
        WHERE lower(text) LIKE '%' || lower(?) || '%' ESCAPE '\\'
        ORDER BY document_source, chunk_index
        LIMIT ?
        """,
        (_escape_like(term), limit),
    ).fetchall()
    return [(r["document_source"], r["chunk_index"]) for r in rows]


def delete_document(conn: sqlite3.Connection, source: str) -> None:
    with conn:
        conn.execute("DELETE FROM documents WHERE source = ?", (source,))


def stats(conn: sqlite3.Connection) -> dict[str, int]:
    row = conn.execute(
        "SELECT (SELECT count(*) FROM documents) AS documents, "
        "(SELECT count(*) FROM chunks) AS chunks"
    ).fetchone()
    return {"documents": row["documents"], "chunks": row["chunks"]}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
