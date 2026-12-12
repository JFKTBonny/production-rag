# 10 · Databases from Python: SQL, parameters, transactions

**Time:** 2.5 hours · **Needed for:** `store/postgres.py`, `tests/test_postgres_integration.py`

The repo stores everything in Postgres. This module teaches the concepts using **SQLite**,
which ships with Python, so the exercises need no server. Every idea carries over to Postgres
and psycopg directly; the differences are listed in section 7.

---

## 1. SQL in five minutes

```sql
CREATE TABLE documents (
    source        TEXT PRIMARY KEY,        -- unique identifier, indexed automatically
    content_hash  TEXT NOT NULL,           -- NOT NULL: the database rejects missing values
    chunk_count   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE chunks (
    id               TEXT PRIMARY KEY,
    document_source  TEXT NOT NULL REFERENCES documents(source) ON DELETE CASCADE,
    chunk_index      INTEGER NOT NULL,
    text             TEXT NOT NULL
);
CREATE INDEX chunks_document_idx ON chunks (document_source, chunk_index);

INSERT INTO documents (source, content_hash) VALUES ('a.md', 'abc');
SELECT source, chunk_count FROM documents WHERE source = 'a.md';
UPDATE documents SET chunk_count = 3 WHERE source = 'a.md';
DELETE FROM documents WHERE source = 'a.md';    -- CASCADE also deletes a.md's chunks
SELECT d.source, count(c.id) FROM documents d LEFT JOIN chunks c ON c.document_source = d.source
GROUP BY d.source ORDER BY d.source;
```

- **Primary key:** uniquely identifies a row.
- **Foreign key + `ON DELETE CASCADE`:** a chunk can't point to a missing document, and deleting a document deletes its chunks. `PostgresStore.delete_document` relies on this.
- **Index:** a lookup structure that makes `WHERE`, `ORDER BY` and joins fast. The repo's HNSW and GIN indexes are special kinds of index (for vectors and for full-text search).

## 2. Connecting and running queries

```python
import sqlite3

conn = sqlite3.connect(":memory:")  # or a file path
conn.row_factory = sqlite3.Row  # rows behave like dicts: row["source"]
conn.execute("PRAGMA foreign_keys = ON")  # SQLite-specific: enforce foreign keys

cur = conn.execute("SELECT source FROM documents WHERE chunk_count > ?", (0,))
cur.fetchone()  # first row or None
cur.fetchall()  # list of rows
```

## 3. Parameters: the one rule you must never break

**Never build SQL by inserting values into the string yourself:**

```python
source = "x'; DROP TABLE documents; --"
conn.execute(f"DELETE FROM chunks WHERE document_source = '{source}'")  # ☠ SQL injection
```

**Always pass values as parameters.** The driver sends them separately from the SQL, so a
value can never be interpreted as SQL:

```python
conn.execute("DELETE FROM chunks WHERE document_source = ?", (source,))  # ✔ SQLite: ?
conn.execute("DELETE FROM chunks WHERE document_source = %s", (source,))  # ✔ psycopg: %s
conn.execute("... WHERE source = %(src)s", {"src": source})  # ✔ psycopg, named
```

Note the trailing comma in `(source,)`: it makes a one-element tuple. `(source)` is just a
string in parentheses, and the driver would treat each character as a separate parameter.

Parameters can only stand in for **values**, not for table names, column names or SQL
keywords. When code must build SQL dynamically, it composes **fixed SQL fragments it
controls itself** and still passes every value as a parameter. Look at `_where()` in
`store/postgres.py`: it adds `"document_source = ANY(%(f_sources)s)"` (fixed text written
in the code) and puts the user's values into `params`. The one interpolated value in that
file is `vector({dim})`, which is an `int` validated by `Settings`, and the comment there says so.

## 4. Transactions: all or nothing

A **transaction** groups several statements so that they either **all** happen or **none**
do. Re-indexing a document is three steps:

1. upsert the document row
2. delete its old chunks
3. insert its new chunks

If step 3 fails halfway through and there's no transaction, the document has lost some of
its chunks and searches silently miss content. Inside a transaction, a failure **rolls back**
all three steps, and the old version stays intact.

```python
# sqlite3: `with conn:` commits on success and rolls back on an exception
with conn:
    conn.execute("INSERT ...")
    conn.execute("DELETE ...")
    conn.executemany("INSERT ...", rows)

# psycopg (the repo)
with self.pool.connection() as conn, conn.transaction():
    ...
```

Transactions also give **isolation**: other connections don't see your changes until you
commit. That's why a search running during a re-index sees the old version or the new one,
never a mix.

Note: `with sqlite3.connect(...) as conn` does **not** close the connection; it only manages
the transaction. Call `conn.close()` yourself, or use `contextlib.closing`.

## 5. Bulk operations and upserts

```python
rows = [(c.id, c.source, c.index, c.text) for c in chunks]
conn.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)", rows)  # one call, many rows
```

An **upsert** inserts a row, or updates it if the key already exists. Postgres and SQLite
(3.24+) share the syntax:

```sql
INSERT INTO documents (source, content_hash, chunk_count) VALUES (?, ?, ?)
ON CONFLICT (source) DO UPDATE SET
    content_hash = excluded.content_hash,      -- `excluded` = the row we tried to insert
    chunk_count  = excluded.chunk_count;
```

Upserts make ingestion **idempotent**: running it twice gives the same result as running it once.

## 6. Connection pools

Opening a database connection takes milliseconds: TCP, TLS, authentication, process start-up
on the server. A web server that opens one per request wastes that time on every request and
can exhaust the server's connection limit. A **pool** keeps a few connections open and lends
them out:

```python
pool = ConnectionPool(dsn, min_size=1, max_size=10)
with pool.connection() as conn:  # borrow...
    conn.execute("SELECT 1")
# ...returned to the pool here, not closed
```

Size the pool to your concurrency: about the number of threads that query at the same
time. Postgres also has a server-wide `max_connections`, and every API replica's pool counts
toward it.

## 7. SQLite vs Postgres/psycopg: what changes

| | `sqlite3` (this module) | `psycopg` 3 (the repo) |
|---|---|---|
| Placeholder | `?` or `:name` | `%s` or `%(name)s` |
| Dict-like rows | `conn.row_factory = sqlite3.Row` | `row_factory=dict_row` |
| Transaction block | `with conn:` | `with conn.transaction():` |
| Foreign keys | off by default (`PRAGMA foreign_keys = ON`) | always enforced |
| Types | loose ("type affinity") | strict: `INT`, `TEXT[]`, `JSONB`, `vector(384)`, … |
| Full-text search | FTS5 extension | `tsvector` / `tsquery` (built in) |
| Vector search | extensions (sqlite-vec) | pgvector |
| Concurrency | one writer at a time | many concurrent writers |

## 8. Reading the repo's SQL

With this module done, `store/postgres.py` should read naturally:

- `_schema_sql`: tables, a foreign key with `CASCADE`, a **generated column** (`tsv`) that Postgres computes from other columns, and four indexes
- `replace_document`: an upsert, a delete and `executemany`, inside one transaction
- `vector_search`: `ORDER BY embedding <=> %(q)s LIMIT %(k)s` (`<=>` is pgvector's cosine-distance operator) and `set_config(..., true)` to set an index parameter for this transaction only
- `keyword_search`: `to_tsquery` turns the query into search terms, `tsv @@ q` finds the matches, and `ts_rank_cd` ranks them

---

## Exercises

```bash
python prerequisites/10_databases_with_sql/examples.py
python prerequisites/10_databases_with_sql/exercises.py
```

You'll build a small SQLite version of the repo's document store, including atomic
replacement and the injection-proof queries.

## ✅ Check yourself

1. Why is `f"... WHERE source = '{source}'"` dangerous even if `source` comes from your own files?
2. What happens to a document's existing chunks if inserting its new chunks fails halfway, inside a transaction? And outside one?
3. Can a query parameter be a table name?
4. Why does the API use a connection pool instead of connecting on each request?

<details><summary>Answers</summary>

1. File names and content can contain quotes, which breaks the query or lets someone inject SQL. Only parameters are safe, whatever the source.
2. Inside a transaction, everything rolls back and the old chunks stay. Outside one, the old chunks are already deleted and only some of the new ones were inserted.
3. No. Parameters stand in for values only. Identifiers must come from fixed, trusted strings in your code.
4. Connecting is slow and the server's connection slots are limited. A pool reuses a few open connections.
</details>

**Further reading:** [sqlite3 docs](https://docs.python.org/3/library/sqlite3.html) ·
[psycopg 3: basic usage](https://www.psycopg.org/psycopg3/docs/basic/usage.html) ·
[PostgreSQL tutorial](https://www.postgresql.org/docs/current/tutorial.html)
