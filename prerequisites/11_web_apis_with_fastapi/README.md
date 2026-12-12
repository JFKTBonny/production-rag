# 11 · Web APIs with FastAPI

**Time:** 2 hours · **Needed for:** `api.py`, `tests/test_api_and_metrics.py` · **Prerequisite:** module 07 (pydantic)

The repo serves RAG over HTTP with FastAPI. FastAPI builds on two things you already know:
**type hints** (module 01) and **pydantic models** (module 07). From your function signatures
it derives request validation, response serialisation and interactive documentation.

---

## 1. HTTP in one screen

A client sends a **request** (method, path, headers, optional body) and gets back a
**response** (status code, headers, body):

```
POST /query HTTP/1.1                    HTTP/1.1 200 OK
Content-Type: application/json          Content-Type: application/json
X-API-Key: secret
                                        {"answer": "...", "citations": [...]}
{"question": "refund window?"}
```

| Method | Meaning | Repo |
|---|---|---|
| `GET` | read; no body; safe to repeat | `/healthz`, `/readyz` |
| `POST` | perform an action or submit data | `/query`, `/search`, `/ingest` |
| `PUT` / `DELETE` | replace / delete a resource | — |

| Status | Meaning |
|---|---|
| 200 OK | success |
| 400 Bad Request | the request makes no sense (e.g. path traversal in `/ingest`) |
| 401 Unauthorized | missing or wrong credentials |
| 404 Not Found | the resource doesn't exist |
| 422 Unprocessable Entity | the body failed validation (FastAPI returns this automatically) |
| 500 Internal Server Error | a bug or unexpected failure: never leak details to the client |
| 503 Service Unavailable | a dependency is down (`/readyz` when the database is unreachable) |

## 2. A minimal app

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="mini-rag")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    top_k: int = Field(3, ge=1, le=20)


class Hit(BaseModel):
    name: str
    snippet: str


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search", response_model=list[Hit])
def search(req: SearchRequest) -> list[Hit]:  # body parsed and validated into req
    ...


@app.get("/documents/{name}")
def get_document(name: str):  # path parameter
    if name not in DOCS:
        raise HTTPException(status_code=404, detail="document not found")
    return {"name": name, "text": DOCS[name]}
```

```bash
uvicorn myapp:app --reload        # then open http://localhost:8000/docs
```

FastAPI decides where each parameter comes from using its type: a pydantic model is the
**body**, a name that appears in the path (`{name}`) is a **path parameter**, and any other
simple type (`int`, `str`) is a **query parameter** (`?limit=5`). An invalid body returns
**422** with details of every problem, without you writing any validation code.

`response_model` filters and validates the response, so an internal field you didn't
declare is never leaked.

## 3. Dependency injection with `Depends`

A **dependency** is a function whose return value FastAPI passes to your endpoint. It's
the same idea as pytest fixtures (module 09):

```python
from fastapi import Depends, Header, Request


def pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline  # created once, at start-up


def require_api_key(x_api_key: str | None = Header(None)) -> None:  # reads the X-API-Key header
    if not x_api_key or not secrets.compare_digest(x_api_key, EXPECTED):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


@app.post("/query", dependencies=[Depends(require_api_key)])  # run, ignore the result
def query(req: QueryRequest, p: RAGPipeline = Depends(pipeline)):  # run, inject the result
    ...
```

Why it matters:

- **Reuse:** authentication is written once and applied to many routes.
- **Testability:** `app.dependency_overrides[get_settings] = lambda: test_settings` replaces a dependency in tests. `tests/test_api_and_metrics.py` does exactly this.
- **`secrets.compare_digest`** compares strings in constant time, so an attacker can't learn the key from response timings.

## 4. Application state and lifespan

Expensive objects (ML models, database pools) must be created **once per process**, not
once per request. FastAPI's `lifespan` runs code at start-up and shutdown:

```python
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = RAGPipeline.from_settings(get_settings())  # start-up
    yield  # the app serves requests
    app.state.pipeline.close()  # shutdown


app = FastAPI(lifespan=lifespan)
```

This is the `@contextmanager` pattern from module 04, in its async form.

## 5. `def` vs `async def`: the rule that matters

FastAPI runs **`async def`** endpoints on the event loop, a single thread that switches
between requests whenever one `await`s. It runs plain **`def`** endpoints in a **thread pool**.

- If your endpoint calls **blocking** code (psycopg, sentence-transformers, the synchronous Anthropic client, `time.sleep`), use **`def`**. Blocking code inside `async def` freezes the event loop, and *every* request waits.
- Use `async def` only when everything inside it is awaitable (async database drivers, `httpx.AsyncClient`, `AsyncAnthropic`).

The repo's stack is synchronous, so all its endpoints are plain `def`. The docstring at the
top of `api.py` says so explicitly.

## 6. Security basics the repo applies

- **Validate input sizes:** `max_length=2000` on questions limits the cost and impact of malicious payloads.
- **Path traversal:** never join user input onto a file path without checking the result:

  ```python
  root = Path(settings.ingest_root).resolve()
  target = (root / user_path).resolve()  # resolves ".." and symlinks
  if not target.is_relative_to(root):  # did it escape the root?
      raise HTTPException(400, "path must be inside the ingest root")
  ```

- **Generic 500s:** the exception handler logs the full error but returns only `"internal error"`. Stack traces reveal internals to attackers.

## 7. Testing with `TestClient`

```python
from fastapi.testclient import TestClient

client = TestClient(app)  # no server needed (requires httpx)
r = client.post("/search", json={"query": "refund"}, headers={"X-API-Key": "k"})
assert r.status_code == 200
assert r.json()[0]["name"] == "refunds.md"
```

`TestClient(app)` used **without** `with` doesn't run the lifespan. The repo's API tests rely
on this: they put an in-memory pipeline into `app.state` instead of connecting to Postgres.

---

## Exercises

```bash
python prerequisites/11_web_apis_with_fastapi/examples.py      # starts nothing; uses TestClient
python prerequisites/11_web_apis_with_fastapi/exercises.py
```

You'll build `create_app()`, a small search API with validation, auth, a 404, and a
path-traversal guard. It's a scaled-down `api.py`.

## ✅ Check yourself

1. What status code does FastAPI return when the JSON body fails validation, and who writes that code?
2. Your endpoint calls `psycopg` synchronously. Should it be `def` or `async def`? Why?
3. Why load models in `lifespan` and not inside the endpoint?
4. How do the repo's API tests avoid needing Postgres?

<details><summary>Answers</summary>

1. 422. FastAPI generates it from the pydantic model, so you write no validation code.
2. `def`. FastAPI runs it in the thread pool; inside `async def` the blocking call would freeze the event loop.
3. Loading is slow and uses a lot of memory. Doing it once per process instead of once per request keeps requests fast.
4. They use `TestClient` without `with`, so the lifespan doesn't run, and they set `app.state.pipeline` to an in-memory pipeline themselves.
</details>

**Further reading:** [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/) ·
[Dependencies](https://fastapi.tiangolo.com/tutorial/dependencies/) ·
[Concurrency and async/await](https://fastapi.tiangolo.com/async/)
