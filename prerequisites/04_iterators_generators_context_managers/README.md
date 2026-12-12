# 04 · Iterators, generators and context managers

**Time:** 1.5 hours · **Needed for:** `ingestion/loaders.py`, `observability.py`, `store/postgres.py`, `api.py`

Two ideas carry a lot of weight in production code:

- **Generators** let you process 100,000 files one at a time instead of loading all of them into memory.
- **Context managers** guarantee clean-up (closing connections, committing or rolling back, stopping timers) even when an exception is raised.

---

## 1. The iteration protocol

A `for` loop is shorthand for:

```python
it = iter(collection)  # ask for an iterator
while True:
    try:
        item = next(it)  # get the next item...
    except StopIteration:  # ...until it runs out
        break
    ...
```

- An **iterable** can produce an iterator (`list`, `dict`, `str`, `Path.rglob(...)`, a file).
- An **iterator** yields items **once**. When it's used up, it stays empty.

```python
it = iter([1, 2])
list(it)  # [1, 2]
list(it)  # []   <- exhausted. This is a classic bug: iterating the same generator twice.
```

## 2. Generators: lazy sequences

A function containing `yield` becomes a **generator function**. Calling it runs no code;
it returns a generator that runs the body step by step, as items are requested:

```python
def iter_documents(root):
    for path in sorted(root.rglob("*.md")):
        print("loading", path)  # runs only when the next item is requested
        yield load_file(path)


docs = iter_documents(Path("data"))  # nothing loaded yet
first = next(docs)  # loads exactly one file
```

This is the shape of `iter_documents` in `src/rag/ingestion/loaders.py`. The ingestion
loop handles one document at a time, so memory stays flat however large the corpus is.

### Generator expressions

```python
total = sum(len(d.text) for d in docs)  # lazy: no intermediate list
texts = [c.text for c in chunks]  # list comprehension: eager, builds a list
```

Use the lazy form when you consume the result exactly once. Use a list when you need
`len()`, indexing, or more than one pass.

### `yield from` and generator pipelines

```python
def read_lines(paths):
    for p in paths:
        yield from p.read_text().splitlines()  # delegate to another iterable


def non_empty(lines):
    return (l for l in lines if l.strip())


for line in non_empty(read_lines(paths)):
    ...  # each stage pulls from the previous one
```

## 3. `itertools`: the standard library for streams

| Function | Example | Used for |
|---|---|---|
| `islice(it, n)` | first n items of any iterator | previews, limits |
| `chain(a, b)` | a then b | merging sources |
| `pairwise(xs)` | (x0,x1), (x1,x2), … | checking chunk overlap (see `tests/test_chunking.py`) |
| `batched(xs, n)` (3.12+) | tuples of n items | batching embedding calls |
| `groupby(xs, key)` | runs of equal keys (sort first!) | grouping chunks by document |

Batching matters a lot in RAG. Embedding APIs and models are much faster when called with
64 texts at once than called 64 times with one text each. `OpenAIEmbedder.embed_documents`
slices its input into batches; in the exercises you'll write a lazy `batched`.

## 4. Context managers: guaranteed set-up and tear-down

```python
with open("a.txt") as f:  # __enter__ opens the file
    data = f.read()
# __exit__ closes it here, even if read() raised
```

Anything with `__enter__` and `__exit__` methods can be used with `with`:

```python
class Transaction:
    def __enter__(self):
        self.begin()
        return self  # bound by `as`

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.commit()
        else:
            self.rollback()
        return False  # False (or None) = let the exception propagate
```

`__exit__` receives the exception if one was raised. Returning `True` would *swallow* it,
which you almost never want.

In the repo, these lines

```python
with self.pool.connection() as conn, conn.transaction():
    conn.execute(...)  # several statements
```

borrow a connection from the pool, return it afterwards, and wrap the statements in a
transaction that commits on success and rolls back on any exception. That is what makes
`replace_document` atomic.

### `@contextmanager`: the easy way

Write a generator that yields once. The code before `yield` is `__enter__`, and the code
after it is `__exit__`. Put the code after `yield` in `finally`, so it runs even when an
exception happens:

```python
from contextlib import contextmanager
import time


@contextmanager
def stage_timer(timings: dict, stage: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = (time.perf_counter() - start) * 1000
```

This is `src/rag/observability.py` almost line for line. It records the timing even if
the stage fails, so failed stages still show up in latency metrics.

### Other context managers you'll meet

- `contextlib.suppress(FileNotFoundError)`: ignore one specific exception
- `contextlib.ExitStack`: manage a variable number of context managers
- `@asynccontextmanager`: the async version. FastAPI's `lifespan` in `api.py` uses it to load models at start-up and close the database pool at shutdown

---

## Exercises

```bash
python prerequisites/04_iterators_generators_context_managers/examples.py
python prerequisites/04_iterators_generators_context_managers/exercises.py
```

## ✅ Check yourself

1. You call `gen = iter_documents(path)` and then `list(gen)` twice. What does the second call return?
2. What does a generator function do when you call it?
3. Why does `stage_timer` write the timing inside `finally`?
4. What happens to the transaction in `with conn.transaction():` if the block raises?

<details><summary>Answers</summary>

1. `[]`. The generator was used up by the first `list()`.
2. Nothing runs yet. It returns a generator object, and the body runs as items are requested.
3. So the timing is recorded even when the timed block raises.
4. It is rolled back, and the exception continues to propagate.
</details>

**Further reading:** [Generators HOWTO](https://docs.python.org/3/howto/functional.html#generators) ·
[itertools](https://docs.python.org/3/library/itertools.html) ·
[contextlib](https://docs.python.org/3/library/contextlib.html)
