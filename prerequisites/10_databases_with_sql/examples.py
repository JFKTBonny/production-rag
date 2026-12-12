"""Runnable tour of SQL from Python, using the built-in sqlite3.

python prerequisites/10_databases_with_sql/examples.py
"""

from __future__ import annotations

import sqlite3

conn = sqlite3.connect(":memory:")
conn.row_factory = sqlite3.Row
conn.execute("PRAGMA foreign_keys = ON")

conn.executescript(
    """
    CREATE TABLE documents (
        source TEXT PRIMARY KEY,
        content_hash TEXT NOT NULL
    );
    CREATE TABLE chunks (
        id TEXT PRIMARY KEY,
        document_source TEXT NOT NULL REFERENCES documents(source) ON DELETE CASCADE,
        chunk_index INTEGER NOT NULL,
        text TEXT NOT NULL
    );
    """
)

# --- parameters and executemany ---------------------------------------------------------
with conn:
    conn.execute("INSERT INTO documents VALUES (?, ?)", ("refunds.md", "h1"))
    conn.executemany(
        "INSERT INTO chunks VALUES (?, ?, ?, ?)",
        [
            ("c0", "refunds.md", 0, "Annual plans: 14 days."),
            ("c1", "refunds.md", 1, "Egress: never."),
        ],
    )
rows = conn.execute("SELECT id, text FROM chunks WHERE document_source = ?", ("refunds.md",))
print("rows as dicts:", [dict(r) for r in rows])

# --- SQL injection, demonstrated safely ------------------------------------------------------
evil = "nothing' OR '1'='1"
unsafe_sql = f"SELECT count(*) FROM chunks WHERE document_source = '{evil}'"
print("\nunsafe query text:", unsafe_sql)
print("unsafe result (matched EVERY row):", conn.execute(unsafe_sql).fetchone()[0])
safe = conn.execute("SELECT count(*) FROM chunks WHERE document_source = ?", (evil,))
print("parameterised result:", safe.fetchone()[0])

# --- upsert -----------------------------------------------------------------------------------
with conn:
    conn.execute(
        "INSERT INTO documents VALUES (?, ?) "
        "ON CONFLICT(source) DO UPDATE SET content_hash = excluded.content_hash",
        ("refunds.md", "h2"),
    )
print("\nafter upsert:", dict(conn.execute("SELECT * FROM documents").fetchone()))

# --- transaction rollback keeps old data -------------------------------------------------
try:
    with conn:
        conn.execute("DELETE FROM chunks WHERE document_source = ?", ("refunds.md",))
        conn.execute("INSERT INTO chunks VALUES (?, ?, ?, ?)", ("c9", "refunds.md", 0, None))
except sqlite3.IntegrityError as exc:
    print("\ninsert failed:", exc)
count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
print("chunks still present after rollback:", count)

# --- cascade -----------------------------------------------------------------------------------
with conn:
    conn.execute("DELETE FROM documents WHERE source = ?", ("refunds.md",))
print(
    "chunks after deleting the document (cascade):",
    conn.execute("SELECT count(*) FROM chunks").fetchone()[0],
)

# --- query plans: see whether an index is used -----------------------------------------------
conn.execute("CREATE INDEX chunks_doc_idx ON chunks (document_source)")
plan = conn.execute(
    "EXPLAIN QUERY PLAN SELECT * FROM chunks WHERE document_source = ?", ("x",)
).fetchall()
print("\nquery plan:", [r["detail"] for r in plan])
conn.close()
