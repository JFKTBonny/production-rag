# 01 · Type hints and Protocols

**Time:** 1.5 hours · **Needed for:** reading every file · **Repo examples:** `store/base.py`, `embeddings.py`, `ingestion/tokens.py`

Type hints are annotations that describe what a function expects and returns. Python
**does not enforce them at runtime**. They are for readers, editors (autocomplete,
go-to-definition) and static checkers like `mypy`. In a codebase built from swappable
components, as this repo is, they are the documentation of each component's contract.

---

## 1. The basics

```python
def chunk_count(text: str, max_tokens: int = 350) -> int: ...


name: str = "bge-small"
scores: dict[str, float] = {}  # built-in generics: list[int], dict[str, X], tuple[int, ...]
heading_path: tuple[str, ...] = ()  # a tuple of any length, all str
pair: tuple[str, int] = ("a", 1)  # exactly two items
```

### Optional values: `X | None`

```python
def find(source: str) -> Document | None:  # may return None
    ...


doc = find("a.md")
doc.title  # mypy: error, doc might be None
if doc is not None:
    doc.title  # fine: the check "narrows" the type
```

`X | None` is the modern spelling of `Optional[X]`, and they mean the same thing. **Always
handle the `None` case.** `NoneType has no attribute ...` is one of the most common
production errors.

### `from __future__ import annotations`

Every file in the repo starts with this line. It makes Python store annotations as strings
instead of evaluating them when the function is defined. Two benefits:

- a class can refer to itself in its own methods (`def from_settings(...) -> RAGPipeline:`), and
- annotations cost nothing at import time.

## 2. Abstract collection types: accept broadly, return precisely

Import these from `collections.abc`:

| Type | Means "anything that…" | Accepts |
|---|---|---|
| `Iterable[T]` | can be looped over once | list, tuple, set, generator, file |
| `Iterator[T]` | is a one-shot stream (has `__next__`) | generator |
| `Sequence[T]` | has `len()` and indexing, read-only | list, tuple, str |
| `Mapping[K, V]` | is a read-only dict-like | dict, `MappingProxyType` |
| `Callable[[A, B], R]` | can be called with (A, B) and returns R | function, lambda, object with `__call__` |

The principle: **parameters should be as general as possible, and return types as
specific as possible.** For example:

```python
def embed_documents(self, texts: Sequence[str]) -> np.ndarray:  # takes a list OR a tuple
def reciprocal_rank_fusion(ranked_lists: Mapping[str, Sequence[RetrievedChunk]], ...) -> list[RetrievedChunk]:
```

## 3. Type aliases and `Literal`

```python
from collections.abc import Callable
from typing import Literal

TokenCounter = Callable[[str], int]  # a name for a type (ingestion/tokens.py)


def chunk_document(doc: Document, count: TokenCounter = approx_token_count): ...


Provider = Literal["local", "openai"]  # only these exact values (config.py)
```

## 4. Protocols: duck typing with a contract

Python has always used *duck typing*: if an object has an `embed_query` method, you can
call it, whatever its class. A `typing.Protocol` writes that expectation down:

```python
from typing import Protocol


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
```

Any class with those attributes and methods **is** an `Embedder`, *without inheriting
from it*. This is called **structural typing**. Compare it with an abstract base class (ABC):

| | `Protocol` (structural) | `ABC` (nominal) |
|---|---|---|
| Implementer must inherit? | No | Yes: `class X(Base)` |
| Works with classes you don't own? | Yes | No |
| Enforced at runtime? | No, unless `@runtime_checkable` + `isinstance` | Yes: instantiating an incomplete subclass raises `TypeError` |
| Used in this repo for | `Embedder`, `VectorStore`, `Reranker`, `Generator` | — |

**Why the repo relies on Protocols:** `RAGPipeline` is typed against `VectorStore`, so
`PostgresStore` (production), `InMemoryStore` (tests) and a future `QdrantStore` all fit,
and none of them inherits from anything. The test fakes in `tests/conftest.py`
(`HashingEmbedder`, `ScriptedGenerator`) satisfy the protocols just by having the right methods.

### `@runtime_checkable`

```python
from typing import Protocol, runtime_checkable


@runtime_checkable
class SupportsEmbed(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


isinstance(HashingEmbedder(), SupportsEmbed)  # True
```

Caveat: `isinstance` checks only that the *names* exist, not their signatures or return types.

## 5. Generics with `TypeVar`

When a function returns "the same type it was given", use a type variable:

```python
from typing import TypeVar

T = TypeVar("T")


def first_or_none(items: Sequence[T]) -> T | None:
    return items[0] if items else None


first_or_none([1, 2])  # inferred: int | None
first_or_none(["a"])  # inferred: str | None
```

(Python 3.12 adds the shorter syntax `def first_or_none[T](items: Sequence[T]) -> T | None`.
The repo supports 3.11, so it uses `TypeVar`.)

## 6. Checking with mypy

```bash
mypy src/rag/pipeline.py
```

mypy reads the annotations and reports mismatches *without running the code*: a `None`
case you forgot, a misspelled attribute, passing a `str` where an `int` is expected.
Use it in CI. Use `typing.reveal_type(x)` while learning, to ask mypy what it thinks `x` is.

## Common pitfalls

- **Believing hints validate data.** `def f(x: int)` accepts `"3"` at runtime. To validate external input (HTTP bodies, environment variables), use pydantic (module 07).
- **Mutable default arguments** such as `def f(x: list[str] = [])`. That list is shared between calls (see module 03).
- **Over-precise parameters.** Writing `list[str]` where `Sequence[str]` would do rejects tuples for no reason.
- **`Any` everywhere.** `Any` switches checking off. Use `object` if you really accept anything.

---

## Exercises

Open `exercises.py`, implement each function or class, and run:

```bash
python prerequisites/01_typing_and_protocols/exercises.py
```

Read `examples.py` first: `python prerequisites/01_typing_and_protocols/examples.py`.

## ✅ Check yourself

1. Will `def f(x: int) -> int: return x * 2` raise if called with `"ab"`? What does it return?
2. Why is `Sequence[str]` a better parameter type than `list[str]`?
3. `InMemoryStore` doesn't inherit from `VectorStore`. Why can the pipeline still use it?
4. What does `isinstance` with a `@runtime_checkable` Protocol actually check?

<details><summary>Answers</summary>

1. No. Hints aren't enforced at runtime, so it returns `"abab"`.
2. It accepts lists, tuples and other sequences. Callers aren't forced to convert their data.
3. Protocols are structural: having the right methods and attributes is enough.
4. Only that attributes and methods with those names exist, not their signatures or types.
</details>

**Further reading:** [typing docs](https://docs.python.org/3/library/typing.html) ·
[PEP 544: Protocols](https://peps.python.org/pep-0544/) ·
[mypy cheat sheet](https://mypy.readthedocs.io/en/stable/cheat_sheet_py3.html)
