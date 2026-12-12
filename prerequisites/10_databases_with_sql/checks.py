import sqlite3


def _conn(m):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    m.create_schema(conn)
    return conn


def _count(conn, table):
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]  # fixed names: safe


def check_schema(m):
    """create_schema creates both tables, the index, and is idempotent"""
    conn = _conn(m)
    m.create_schema(conn)  # second call must not fail
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    assert {"documents", "chunks"} <= names, names
    indexes = conn.execute("PRAGMA index_list('chunks')").fetchall()
    assert any(
        conn.execute(f"PRAGMA index_info('{i['name']}')").fetchone()["name"] == "document_source"
        for i in indexes
    ), "add an index on chunks(document_source)"
    try:
        conn.execute("INSERT INTO chunks VALUES ('x', 'missing.md', 0, 't')")
    except sqlite3.IntegrityError:
        pass
    else:
        raise AssertionError("chunks.document_source must REFERENCE documents(source)")


def check_replace_and_read(m):
    """replace_document stores the document and ordered chunks"""
    conn = _conn(m)
    m.replace_document(conn, "a.md", "h1", ["first", "second", "third"])
    assert m.document_hash(conn, "a.md") == "h1"
    assert m.document_hash(conn, "nope.md") is None
    assert m.chunks_for(conn, "a.md") == ["first", "second", "third"]
    row = conn.execute("SELECT chunk_count FROM documents WHERE source='a.md'").fetchone()
    assert row[0] == 3
    ids = [r[0] for r in conn.execute("SELECT id FROM chunks ORDER BY chunk_index")]
    assert ids == ["a.md#0", "a.md#1", "a.md#2"], ids


def check_replace_is_upsert(m):
    """replace_document replaces, never duplicates"""
    conn = _conn(m)
    m.replace_document(conn, "a.md", "h1", ["x", "y", "z"])
    m.replace_document(conn, "a.md", "h2", ["only"])
    assert m.document_hash(conn, "a.md") == "h2"
    assert m.chunks_for(conn, "a.md") == ["only"]
    assert _count(conn, "documents") == 1 and _count(conn, "chunks") == 1


def check_replace_is_atomic(m):
    """replace_document rolls everything back on failure"""
    conn = _conn(m)
    m.replace_document(conn, "a.md", "h1", ["old 1", "old 2"])
    try:
        m.replace_document(conn, "a.md", "h2", ["new 1", None, "new 3"])
    except sqlite3.IntegrityError:
        pass
    else:
        raise AssertionError("a None text must raise IntegrityError (NOT NULL)")
    assert m.document_hash(conn, "a.md") == "h1", "document row changed: not atomic"
    assert m.chunks_for(conn, "a.md") == ["old 1", "old 2"], "old chunks lost: use a transaction"


def check_injection_safe(m):
    """queries are parameterised (quotes in values are harmless)"""
    conn = _conn(m)
    evil = "it's'; DROP TABLE chunks; --"
    m.replace_document(conn, evil, "h", ["text with 'quotes'"])
    assert m.document_hash(conn, evil) == "h"
    assert m.chunks_for(conn, evil) == ["text with 'quotes'"]
    assert m.document_hash(conn, "x' OR '1'='1") is None
    assert _count(conn, "chunks") == 1


def check_search(m):
    """search is case-insensitive, ordered, limited and literal"""
    conn = _conn(m)
    m.replace_document(conn, "b.md", "h", ["Refunds: 100% within 14 days", "nothing here"])
    m.replace_document(conn, "a.md", "h", ["refund_policy v2", "REFUND again"])
    assert m.search(conn, "refund") == [("a.md", 0), ("a.md", 1), ("b.md", 0)]
    assert m.search(conn, "refund", limit=1) == [("a.md", 0)]
    assert m.search(conn, "100%") == [("b.md", 0)]
    assert m.search(conn, "%") == [("b.md", 0)], "% must match literally"
    assert m.search(conn, "d_p") == [("a.md", 0)]
    assert m.search(conn, "d_") == [("a.md", 0)], "_ must match literally"
    assert m.search(conn, "x' OR '1'='1") == []


def check_delete_cascades(m):
    """delete_document removes chunks through the cascade"""
    conn = _conn(m)
    m.replace_document(conn, "a.md", "h", ["1", "2"])
    m.replace_document(conn, "b.md", "h", ["3"])
    m.delete_document(conn, "a.md")
    assert m.document_hash(conn, "a.md") is None
    assert _count(conn, "chunks") == 1, "chunks of a.md should be gone (ON DELETE CASCADE)"


def check_stats(m):
    """stats counts documents and chunks"""
    conn = _conn(m)
    assert m.stats(conn) == {"documents": 0, "chunks": 0}
    m.replace_document(conn, "a.md", "h", ["1", "2"])
    m.replace_document(conn, "b.md", "h", ["3"])
    assert m.stats(conn) == {"documents": 2, "chunks": 3}


CHECKS = [
    check_schema,
    check_replace_and_read,
    check_replace_is_upsert,
    check_replace_is_atomic,
    check_injection_safe,
    check_search,
    check_delete_cascades,
    check_stats,
]
