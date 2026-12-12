# Python libraries used in this project

Every library the code imports, what it is, why this project needs it, where it
is used, and one small, self-contained example.

Libraries are grouped by the job they do in the RAG pipeline. Third-party
packages come first (they are what `pip install` downloads); the standard
library modules (built into Python) are at the end.

| Install group | Command | What you get |
|---|---|---|
| core | `pip install -e .` | everything needed to ingest, search, answer and serve |
| `local` | `pip install -e ".[local]"` | local embedding + reranking models |
| `openai` | `pip install -e ".[openai]"` | hosted OpenAI embeddings |
| `loaders` | `pip install -e ".[loaders]"` | PDF and HTML support |
| `dev` | `pip install -e ".[dev]"` | tests, linting, type checking |

---

## 1. Configuration and data validation

### pydantic — data validation with type hints
**What it does:** you describe data as a class with type hints; pydantic checks
and converts incoming values, and raises a clear error when they are wrong.
**Why here:** validates every HTTP request body (`QueryRequest`, `SearchRequest`,
...) and every setting at start-up.
**Used in:** `src/rag/api.py`, `src/rag/config.py`

```python
from pydantic import BaseModel, Field, ValidationError

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)

print(QueryRequest(question="refund window?", top_k="5"))  # "5" is converted to 5

try:
    QueryRequest(question="", top_k=99)
except ValidationError as e:
    print(e)  # two errors: question too short, top_k greater than 20
```

### pydantic-settings — configuration from environment variables
**What it does:** a pydantic model whose fields are filled from environment
variables and `.env` files, with the same validation.
**Why here:** every tuning knob (`chunk_size_tokens`, `final_top_k`, ...) can be
overridden with `RAG_<NAME>` without touching code.
**Used in:** `src/rag/config.py`

```python
import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_")
    final_top_k: int = 6

os.environ["RAG_FINAL_TOP_K"] = "3"
print(Settings().final_top_k)  # 3  (read from the environment, converted to int)
```

---

## 2. Storage: Postgres + vectors

### psycopg (v3) — the PostgreSQL driver
**What it does:** connects Python to PostgreSQL and runs SQL with safe,
parameterised queries (values are never pasted into the SQL string, which
prevents SQL injection).
**Why here:** all documents, chunks, vectors and full-text indexes live in Postgres.
**Used in:** `src/rag/store/postgres.py`

```python
import psycopg
from psycopg.rows import dict_row

with psycopg.connect("postgresql://rag:rag@localhost:5432/rag", row_factory=dict_row) as conn:
    row = conn.execute(
        "SELECT count(*) AS n FROM documents WHERE source = %s",  # %s = bound parameter
        ("data/sample/refund-policy.md",),
    ).fetchone()
    print(row["n"])  # dict_row lets you use column names instead of positions
```

### psycopg-pool — a pool of reusable database connections
**What it does:** keeps a few connections open and lends them out, instead of
opening a new one (slow: network + authentication) for every request.
**Why here:** the API serves many concurrent requests; each borrows a connection
for a few milliseconds and returns it.
**Used in:** `src/rag/store/postgres.py`

```python
from psycopg_pool import ConnectionPool

pool = ConnectionPool("postgresql://rag:rag@localhost:5432/rag", min_size=1, max_size=10)
with pool.connection() as conn:   # borrowed here...
    conn.execute("SELECT 1")
# ...and returned to the pool here, still open for the next request
pool.close()
```

### pgvector — vector type support for psycopg
**What it does:** the `pgvector` Postgres extension adds a `vector` column type
and nearest-neighbour search operators (`<=>` = cosine distance). This Python
package teaches psycopg to send and receive those vectors as numpy arrays.
**Why here:** it is how semantic ("by meaning") search runs inside Postgres.
**Used in:** `src/rag/store/postgres.py`

```python
import numpy as np
import psycopg
from pgvector.psycopg import register_vector

with psycopg.connect("postgresql://rag:rag@localhost:5432/rag") as conn:
    register_vector(conn)                       # numpy <-> vector conversion
    query_vec = np.random.rand(384).astype(np.float32)
    rows = conn.execute(
        "SELECT id FROM chunks ORDER BY embedding <=> %s LIMIT 5",  # 5 closest chunks
        (query_vec,),
    ).fetchall()
```

### numpy — fast arrays and maths
**What it does:** efficient n-dimensional arrays and vectorised maths, much
faster than Python loops.
**Why here:** embeddings are arrays of floats; normalising them and computing
similarity are numpy operations.
**Used in:** `src/rag/embeddings.py`, `src/rag/pipeline.py`, `src/rag/store/*.py`

```python
import numpy as np

docs = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
query = np.array([0.8, 0.6], dtype=np.float32)

# For L2-normalised vectors, cosine similarity is just a dot product.
scores = docs @ query
print(scores, "best:", int(np.argmax(scores)))  # [0.8 0.96 0.6] best: 1
```

---

## 3. Embeddings, reranking and token counting

### sentence-transformers — local embedding and reranking models *(extra: `local`)*
**What it does:** downloads and runs Hugging Face models on your own CPU/GPU.
`SentenceTransformer` turns text into vectors (a *bi-encoder*); `CrossEncoder`
reads a (question, passage) pair together and scores relevance.
**Why here:** default embedder (`BAAI/bge-small-en-v1.5`) and reranker
(`cross-encoder/ms-marco-MiniLM-L-6-v2`); no API key needed.
**Used in:** `src/rag/embeddings.py`, `src/rag/retrieval/rerank.py`

```python
from sentence_transformers import CrossEncoder, SentenceTransformer

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
vecs = embedder.encode(["Refunds take 5 days.", "Rotate keys yearly."], normalize_embeddings=True)
print(vecs.shape)  # (2, 384)

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print(reranker.predict([("how long do refunds take?", "Refunds take 5 days."),
                        ("how long do refunds take?", "Rotate keys yearly.")]))
# the first pair gets a much higher score
```

### openai — hosted embeddings *(extra: `openai`, optional)*
**What it does:** the official client for OpenAI's API.
**Why here:** an alternative embedder (`text-embedding-3-small`/`-large`) when
you prefer a hosted model to a local one. Set `RAG_EMBEDDING_PROVIDER=openai`.
**Used in:** `src/rag/embeddings.py`

```python
from openai import OpenAI

client = OpenAI()  # reads OPENAI_API_KEY from the environment
resp = client.embeddings.create(model="text-embedding-3-small",
                                input=["Refunds take 5 days."], dimensions=384)
print(len(resp.data[0].embedding))  # 384
```

### tiktoken — fast tokenizer
**What it does:** splits text into the tokens language models actually count.
**Why here:** chunk sizes are budgeted in tokens, not characters, because model
limits are in tokens (and the ratio varies between prose, code and other
languages). If tiktoken is missing, the code falls back to "~4 chars per token".
**Used in:** `src/rag/ingestion/tokens.py`

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")
print(len(enc.encode("How long do I have to get a refund?")))  # 10
```

---

## 4. Generation

### anthropic — the Claude API client
**What it does:** the official client for Anthropic's Messages API, with
built-in retries (for rate limits and server errors) and timeouts.
**Why here:** Claude writes the final, cited answer from the retrieved chunks.
`eval/run_eval.py --judge` also uses it to grade faithfulness.
**Used in:** `src/rag/generation/generator.py`, `eval/run_eval.py`

```python
import anthropic

client = anthropic.Anthropic(max_retries=3, timeout=60)  # reads ANTHROPIC_API_KEY
response = client.messages.create(
    model="claude-sonnet-5-5",
    max_tokens=300,
    system="Answer using ONLY the sources. Cite them as [n].",
    messages=[{"role": "user", "content":
               '<source id="1">Refunds take 5 days.</source>\nHow long do refunds take?'}],
)
print(response.content[0].text)        # "Refunds take 5 days [1]."
print(response.usage.input_tokens)     # used for cost logging
```

---

## 5. Document loaders *(extra: `loaders`)*

### pypdf — read PDF files
**What it does:** pure-Python PDF reader: text extraction, metadata, pages.
**Why here:** lets `rag ingest` index PDFs. (Scanned PDFs have no text layer and
would need OCR, which is out of scope.)
**Used in:** `src/rag/ingestion/loaders.py`

```python
from pypdf import PdfReader

reader = PdfReader("handbook.pdf")
text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
print(len(reader.pages), reader.metadata.title if reader.metadata else None)
```

### beautifulsoup4 (`bs4`) — parse HTML
**What it does:** turns messy HTML into a tree you can search and edit.
**Why here:** strips boilerplate (`<nav>`, `<script>`, footers) and rewrites
`<h1>`–`<h6>` as Markdown headings so the chunker keeps the page structure.
**Used in:** `src/rag/ingestion/loaders.py`

```python
from bs4 import BeautifulSoup

html = "<nav>Menu</nav><h2>Refunds</h2><p>Refunds take 5 days.</p>"
soup = BeautifulSoup(html, "html.parser")
for tag in soup(["nav", "script"]):
    tag.decompose()                                   # remove boilerplate
for h in soup.find_all("h2"):
    h.replace_with(f"\n## {h.get_text()}\n")          # heading -> Markdown
print(soup.get_text().strip())                        # "## Refunds\nRefunds take 5 days."
```

---

## 6. Serving

### fastapi — the web API framework
**What it does:** builds HTTP APIs from plain functions with type hints;
validates requests with pydantic and generates interactive docs at `/docs`.
**Why here:** exposes `/query`, `/search`, `/ingest`, `/healthz`, `/readyz`.
**Used in:** `src/rag/api.py`, `tests/test_api_and_metrics.py`

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class Ask(BaseModel):
    question: str

@app.post("/query")
def query(req: Ask) -> dict[str, str]:  # body is validated against Ask automatically
    return {"answer": f"You asked: {req.question}"}
```

### uvicorn — the server that runs the app
**What it does:** an ASGI web server: it listens on a port and hands HTTP
requests to FastAPI. FastAPI defines *what* to do; uvicorn does the networking.
**Why here:** `rag serve` and the Docker image start the API with it.
**Used in:** `src/rag/cli.py`, `Dockerfile`

```python
import uvicorn

uvicorn.run("rag.api:app", host="0.0.0.0", port=8000)
# same as the shell command:  uvicorn rag.api:app --port 8000
```

---

## 7. Development tools *(extra: `dev`)*

### pytest — the test framework
**What it does:** finds `test_*` functions and runs them; plain `assert`
statements, fixtures for shared setup, and `parametrize` for many cases.
**Why here:** the 62 tests in `tests/` (plus the prerequisites course checks).
**Used in:** `tests/`, `prerequisites/`

```python
import pytest
from rag.evaluation.metrics import hit_at_k

@pytest.mark.parametrize("retrieved, expected", [
    (["a.md", "b.md"], 1.0),
    (["c.md", "d.md"], 0.0),
])
def test_hit_at_k(retrieved, expected):
    assert hit_at_k(retrieved, ["a.md"], k=2) == expected
```

### httpx — HTTP client (powers FastAPI's TestClient)
**What it does:** a modern HTTP client. You don't import it directly here, but
`fastapi.testclient.TestClient` requires it.
**Why here:** API tests call the endpoints in-process, without starting a server.
**Used in:** `tests/test_api_and_metrics.py` (through `TestClient`)

```python
from fastapi.testclient import TestClient
from myapp import app   # e.g. the FastAPI example above

client = TestClient(app)
r = client.post("/query", json={"question": "refunds?"})
assert r.status_code == 200
```

### ruff — linter and formatter
**What it does:** an extremely fast tool that finds bugs and style problems and
formats code consistently (replaces flake8, isort, black).
**Why here:** CI fails if code is not clean. Rules are configured in `pyproject.toml`.

```bash
ruff check .            # find problems (add --fix to auto-fix many)
ruff format .           # reformat code
```

### mypy — static type checker
**What it does:** reads type hints and reports mismatches *before* the code
runs (e.g. passing a `dict` where a `SearchFilters` is expected).
**Why here:** runs in CI (`mypy src`); uses the pydantic plugin so it
understands Settings models.

```bash
mypy src
```

### hatchling — the build backend
**What it does:** turns the project into an installable package, as declared
in `pyproject.toml` (`[build-system]`). You never import it.
**Why here:** makes `pip install -e .` work and creates the `rag` command
from `[project.scripts] rag = "rag.cli:main"`.

```bash
pip install -e ".[dev]"   # hatchling builds an editable install
rag --help                # the console command it generated
```

---

## 8. Python standard library (built in, nothing to install)

| Module | What it is for here | Where | Example |
|---|---|---|---|
| `__future__` (`annotations`) | Lets type hints refer to classes defined later and keeps them cheap at runtime | almost every file | `from __future__ import annotations` |
| `typing` | `Protocol` defines interfaces (`VectorStore`, `Embedder`) any class can satisfy without inheriting; `Any`, `Literal` | `store/base.py`, `embeddings.py`, `config.py` | `class Embedder(Protocol):`<br>`    def embed_query(self, text: str) -> np.ndarray: ...` |
| `dataclasses` | Small typed data classes (`Document`, `Chunk`, `Answer`) with less boilerplate | `models.py`, `pipeline.py` | `@dataclass(frozen=True, slots=True)`<br>`class Section: heading_path: tuple[str, ...]; text: str` |
| `collections` | `Counter` counts chunks per document for the diversity cap | `retrieval/retriever.py`, `store/memory.py` | `per_source = Counter(); per_source["a.md"] += 1` |
| `collections.abc` | Abstract types for hints: `Sequence`, `Mapping`, `Iterator`, `Callable` | many files | `def rerank(q: str, chunks: Sequence[RetrievedChunk]): ...` |
| `logging` | Structured logs; `observability.py` formats them as JSON lines | everywhere | `log = logging.getLogger(__name__); log.info("answer", extra={"request_id": rid})` |
| `re` | Regular expressions: Markdown headings, sentences, `[n]` citations | `chunking.py`, `citations.py`, `loaders.py` | `re.findall(r"\[(\d{1,3})\]", "Yes [1][3].")  # ['1', '3']` |
| `pathlib` | Object-oriented file paths; walking folders for ingestion | `loaders.py`, `pipeline.py`, `api.py` | `sorted(Path("data").rglob("*.md"))` |
| `hashlib` | SHA-256 hashes to skip unchanged documents and reuse embeddings | `models.py` | `hashlib.sha256(text.encode()).hexdigest()` |
| `uuid` | Random request ids that tie log lines to one answer | `pipeline.py` | `uuid.uuid4().hex[:12]  # '3f9c1a7e02b4'` |
| `secrets` | Constant-time API-key comparison (prevents timing attacks) | `api.py` | `secrets.compare_digest(sent_key, real_key)` |
| `json` | JSON log lines, CLI output, reading the golden eval set | `observability.py`, `cli.py`, `eval/run_eval.py` | `json.loads('{"question": "refunds?"}')` |
| `time` | High-resolution timers for per-stage latency | `observability.py`, `eval/run_eval.py` | `t0 = time.perf_counter(); ...; ms = (time.perf_counter() - t0) * 1000` |
| `datetime` | Timezone-aware timestamps (file modified time, eval reports) | `loaders.py`, `eval/run_eval.py` | `datetime.fromtimestamp(st_mtime, tz=UTC).isoformat()` |
| `contextlib` | `@contextmanager` builds `stage_timer`; `@asynccontextmanager` builds the API's start-up/shut-down hook | `observability.py`, `api.py` | `with stage_timer(timings, "rerank"): ...` |
| `functools` | `lru_cache` makes `get_settings()` a cached singleton (`.env` read once) | `config.py` | `@lru_cache(maxsize=1)`<br>`def get_settings(): return Settings()` |
| `argparse` | Command-line parsing for `rag ...` and `eval/run_eval.py` | `cli.py`, `eval/run_eval.py` | `p = argparse.ArgumentParser(); p.add_argument("--top-k", type=int)` |
| `math` | `ceil` for token estimates, `exp` for the sigmoid, `log` for BM25-like scoring | `tokens.py`, `rerank.py`, `store/memory.py` | `math.ceil(len(text) / 4)` |
| `sys` | Exit codes and writing to stdout/stderr | `cli.py`, `observability.py`, `eval/run_eval.py` | `sys.exit(1)` |
| `textwrap` | Shortening/indenting text for readable CLI output | `cli.py` | `textwrap.shorten(chunk_text, width=200)` |
| `os` | Reading the optional test database URL | `tests/test_postgres_integration.py` | `os.environ.get("RAG_TEST_DATABASE_URL")` |
| `shutil` | Copying sample files into a temporary folder in tests | `tests/test_pipeline.py` | `shutil.copytree("data/sample", tmp_path / "docs")` |
| `itertools` | `pairwise` to compare consecutive chunks (overlap tests) | `tests/test_chunking.py` | `list(pairwise([1, 2, 3]))  # [(1, 2), (2, 3)]` |

---

## How they fit together

```
 files ──pypdf / bs4──▶ text ──re + tiktoken──▶ chunks ──sentence-transformers / openai──▶ vectors (numpy)
                                                                                              │
                                                    psycopg + psycopg-pool + pgvector ◀───────┘
                                                              (Postgres)
 question ──fastapi + uvicorn──▶ hybrid search ──▶ CrossEncoder rerank ──▶ anthropic (Claude) ──▶ cited answer
                    ▲
       pydantic validates the request; pydantic-settings supplies every number
```
