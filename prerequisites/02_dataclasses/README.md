# 02 · Dataclasses: modelling your data

**Time:** 1 hour · **Needed for:** `models.py` (read it right after this module), `pipeline.py`

The repo moves data between stages as small typed objects (`Document`, `Chunk`,
`RetrievedChunk`, `Answer`), not as loose dicts. `@dataclass` writes the boilerplate for you.

---

## 1. What `@dataclass` generates

```python
from dataclasses import dataclass


@dataclass
class Citation:
    number: int
    source: str
    snippet: str = ""  # fields with defaults must come after fields without
```

From these annotated class attributes, Python generates:

- `__init__(self, number, source, snippet="")`
- `__repr__` → `Citation(number=1, source='a.md', snippet='')` (great for debugging)
- `__eq__` → two citations are equal if all their fields are equal

Compare this with writing it by hand: about 15 lines of error-prone code per class.

## 2. The mutable-default trap and `field(default_factory=...)`

```python
@dataclass
class Bad:
    tags: list[str] = []  # ValueError: mutable default <class 'list'> is not allowed
```

Python evaluates a default **once**, when the class is defined. A shared list would leak
between instances, so dataclasses refuse it. Use a *factory* that runs for each new instance:

```python
from dataclasses import field


@dataclass
class RetrievedChunk:
    id: str
    scores: dict[str, float] = field(default_factory=dict)  # fresh dict per instance
```

## 3. `frozen=True`: immutable values

```python
@dataclass(frozen=True)
class Chunk:
    text: str


c = Chunk("hi")
c.text = "bye"  # dataclasses.FrozenInstanceError
```

In the repo, `Document` and `Chunk` are frozen. A chunk's text and position *define its
identity* (its id is a hash of them), so changing them after creation would be a bug.
To "modify" a frozen object, make a modified copy:

```python
from dataclasses import replace

c2 = replace(c, text="bye")  # new object; c is unchanged
```

**Frozen is shallow:** a frozen dataclass holding a `dict` cannot reassign the attribute,
but the dict itself can still be mutated (`c.metadata["k"] = 1` works). That's why
`heading_path` is a `tuple`, not a `list`.

`RetrievedChunk` is deliberately **not** frozen: each retrieval stage adds a score to it
(`chunk.scores["rerank"] = 0.91`).

## 4. `slots=True`: less memory, no typos

```python
@dataclass(slots=True)
class P:
    x: int


p = P(1)
p.y = 2  # AttributeError: with slots, there is no per-instance __dict__
```

Slots save memory (useful when you hold 100,000 chunks) and turn attribute typos into errors.

## 5. Properties: computed attributes

```python
@dataclass(frozen=True, slots=True)
class Chunk:
    title: str | None
    heading_path: tuple[str, ...]
    text: str

    @property
    def header(self) -> str:
        return " > ".join(p for p in (self.title, *self.heading_path) if p)


chunk.header  # accessed like an attribute, computed on demand: no parentheses
```

Use a property when a value is **derived** from other fields. Storing it as well would mean
two copies that can disagree.

## 6. Validation with `__post_init__`

The generated `__init__` calls `__post_init__` at the end, if you define one:

```python
@dataclass(frozen=True)
class Chunk:
    index: int
    text: str

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("index must be >= 0")
```

Dataclasses **don't check types**: `Chunk(index="x", text=1)` is accepted. To validate
untrusted input such as HTTP bodies or configuration, use pydantic (module 07). Dataclasses
suit internal data that your own code creates.

## 7. Useful helpers

```python
from dataclasses import asdict, fields, replace

asdict(citation)                  # -> dict, recursively (handy for JSON)
[f.name for f in fields(Citation)]  # introspection
replace(chunk, text="new")        # copy with changes
@dataclass(order=True)            # also generate <, <=, >, >= (compares fields in order)
```

## 8. Dataclass vs the alternatives

| Choice | Use it when |
|---|---|
| `dict` | Truly dynamic keys (`scores`, `metadata`) |
| `NamedTuple` | A tiny immutable record that must also behave like a tuple |
| `@dataclass` | Internal data structures: this repo's default |
| pydantic `BaseModel` | Data arriving from outside that must be validated and parsed (API requests, settings) |

## 9. Hashing and identity in the repo

`Chunk.id` is computed by hashing (`hashlib.sha256`) the source, index and text. The same
input always gives the same id, so ids are **stable across runs**. That makes idempotent
re-ingestion possible: the same file produces the same chunk ids. You'll implement this pattern
in the exercises.

---

## Exercises

```bash
python prerequisites/02_dataclasses/examples.py
python prerequisites/02_dataclasses/exercises.py
```

You'll build simplified versions of the repo's `Chunk` and `RetrievedChunk`.

## ✅ Check yourself

1. Why does `tags: list[str] = []` fail in a dataclass, and what replaces it?
2. Can you change an item inside a dict field of a frozen dataclass?
3. Why is `RetrievedChunk` mutable but `Chunk` frozen?
4. When would you choose pydantic over a dataclass?

<details><summary>Answers</summary>

1. The default would be one list shared by every instance. Use `field(default_factory=list)`.
2. Yes. Frozen only stops attributes being reassigned; the dict object itself is still mutable.
3. Retrieval stages add scores to `RetrievedChunk` as it moves through the pipeline, while a `Chunk`'s content defines its identity.
4. When data comes from outside your program and has to be validated or parsed.
</details>

**Further reading:** [dataclasses docs](https://docs.python.org/3/library/dataclasses.html)
