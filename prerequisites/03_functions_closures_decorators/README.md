# 03 · Functions as values: closures, decorators, caching

**Time:** 1.5 hours · **Needed for:** `ingestion/tokens.py`, `config.py`, `api.py`, `store/postgres.py`

In Python, functions are ordinary objects. You can store them in variables, pass them to
other functions, return them from functions, and wrap them. The repo does all four.

---

## 1. Functions are values

```python
def by_words(text: str) -> int:
    return len(text.split())


count = by_words  # no parentheses: the function itself, not a call
count("a b c")  # 3
chunk_text(text, 350, 50, count=by_words)  # pass behaviour in as an argument
```

`chunk_text` doesn't care *how* tokens are counted. It accepts any `Callable[[str], int]`.
That's how the repo swaps tiktoken for an approximation in tests.

`lambda` creates a small anonymous function: `key=lambda c: c.scores["rerank"]`. Keep lambdas
to one simple expression; for anything more, define a named function.

## 2. Parameters: positional, keyword, keyword-only, `*args`, `**kwargs`

```python
def retrieve(self, query: str, *, top_k: int | None = None, filters=None): ...


#                              ^ everything after * must be passed by name

retriever.retrieve("refunds", top_k=5)  # ✔
retriever.retrieve("refunds", 5)  # TypeError: forced to be explicit
```

Keyword-only parameters make call sites readable and let you add or reorder options later
without breaking callers. The repo uses them throughout the pipeline.

```python
def log_event(event: str, *args, **kwargs):
    # args   -> tuple of extra positional arguments
    # kwargs -> dict of extra keyword arguments
    ...


kwargs = {"model": "x", "max_tokens": 100}
client.messages.create(**kwargs)  # unpack a dict into keyword arguments
```

`generator.py` builds `kwargs` step by step and adds `temperature` only when it's set, then
calls `create(**kwargs)`. This is a common pattern for optional API parameters.

## 3. Closures: functions that remember

A function defined inside another function can use the outer function's variables, even
after the outer function has returned. This is a **closure**:

```python
def default_token_counter():
    enc = tiktoken.get_encoding("cl100k_base")  # expensive: done ONCE

    def count(text: str) -> int:
        return len(enc.encode(text))  # `enc` is remembered

    return count


count = default_token_counter()
count("hello")  # reuses the same encoder on every call
```

This is the exact pattern in `src/rag/ingestion/tokens.py`. Closures give you
"configure once, call many times" without writing a class.

To **reassign** an outer variable (not just read it), declare it `nonlocal`:

```python
def make_counter():
    calls = 0

    def tick():
        nonlocal calls
        calls += 1
        return calls

    return tick
```

## 4. Decorators

A decorator is a function that takes a function and returns a replacement for it.
`@decorator` above a `def` is shorthand:

```python
@timed
def embed(texts): ...
# is exactly the same as
def embed(texts): ...


embed = timed(embed)
```

A complete decorator:

```python
import functools, time


def timed(fn):
    @functools.wraps(fn)  # keep fn's __name__, __doc__, signature
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            print(f"{fn.__name__} took {time.perf_counter() - start:.3f}s")

    return wrapper
```

**Always use `functools.wraps`.** Without it, every decorated function reports its name
as `wrapper`. That breaks logs, debugging, and frameworks that inspect signatures (FastAPI does).

### Decorators that take arguments

They need one more level of nesting. A *factory* returns the decorator:

```python
def retry(times: int, exceptions: tuple[type[BaseException], ...] = (Exception,)):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == times:
                        raise

        return wrapper

    return decorator


@retry(times=3, exceptions=(ConnectionError,))
def call_api(): ...
```

The Anthropic and OpenAI SDKs retry internally (`max_retries=`), which is why the repo
doesn't need its own retry decorator. You'll write one anyway, because you'll meet them everywhere.

### Decorators you'll see in the repo

| Decorator | Where | What it does |
|---|---|---|
| `@dataclass` | `models.py` | generates methods (module 02) |
| `@property` | `models.py` | turns a method into a computed attribute |
| `@classmethod` | `pipeline.py` (`from_settings`) | an alternative constructor: receives the class, not an instance |
| `@staticmethod` | `store/memory.py` | a plain function namespaced inside a class |
| `@lru_cache` | `config.py` (`get_settings`) | memoisation (below) |
| `@contextmanager` | `observability.py` | builds a context manager from a generator (module 04) |
| `@app.get(...)` | `api.py` | registers a route (module 11) |
| `@pytest.fixture` | `tests/conftest.py` | declares a test fixture (module 09) |

## 5. Caching with `functools.lru_cache`

```python
from functools import lru_cache


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # reads .env and the environment ONCE
```

The first call runs the function; later calls with the same arguments return the stored result.
Arguments must be **hashable** (no lists or dicts), because they form the cache key.
`get_settings.cache_clear()` resets the cache, which is useful in tests.

**Caution:** a cached function returns *the same object* every time. If a caller mutates
it, every other caller sees the change.

## 6. `functools.partial`

`partial` fixes some arguments of a function and returns a new callable:

```python
from functools import partial

chunk_small = partial(chunk_document, max_tokens=200, overlap_tokens=20)
chunk_small(doc)
```

---

## Exercises

```bash
python prerequisites/03_functions_closures_decorators/examples.py
python prerequisites/03_functions_closures_decorators/exercises.py
```

## ✅ Check yourself

1. What's the difference between `f` and `f()`?
2. Why does `default_token_counter()` return a function instead of counting directly?
3. What goes wrong if you forget `functools.wraps`?
4. Why can't you `@lru_cache` a function that takes a list argument?
5. In `def f(a, *, b)`, how must `b` be passed?

<details><summary>Answers</summary>

1. `f` is the function object; `f()` calls it and gives you its return value.
2. The expensive encoder is created once and captured by the closure, then reused on every call.
3. The wrapper replaces the function's name, docstring and signature, which hurts logs, debugging and introspection-based frameworks.
4. The cache key must be hashable, and lists aren't. Convert to a tuple first.
5. By keyword only: `f(1, b=2)`.
</details>

**Further reading:** [functools](https://docs.python.org/3/library/functools.html) ·
[Real Python: decorators primer](https://realpython.com/primer-on-python-decorators/)
