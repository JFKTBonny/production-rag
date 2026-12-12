# 09 · Testing with pytest

**Time:** 2 hours · **Needed for:** `tests/` (all of it), working on the repo safely

The repo has 40 tests. 34 run in under a second, with no database, no models and no API
keys. That's possible because of three techniques this module teaches: **fixtures**,
**fakes**, and **dependency injection**.

---

## 1. pytest basics

```python
# tests/test_metrics.py   <- files named test_*.py, functions named test_*
from rag.evaluation import hit_at_k


def test_hit_at_k():
    assert hit_at_k(["a", "b"], ["b"], k=2) == 1.0
    assert hit_at_k(["a", "b"], ["b"], k=1) == 0.0
```

```bash
python -m pytest                      # everything under testpaths (see pyproject.toml)
python -m pytest tests/test_chunking.py -v        # one file, verbose
python -m pytest -k overlap           # only tests whose name contains "overlap"
python -m pytest -x                   # stop at the first failure
python -m pytest --lf                 # re-run only the tests that failed last time
```

Write plain `assert` statements. pytest rewrites them so a failure shows the values
involved, for example `assert 0.5 == 1.0`. You don't need `assertEqual`.

### Exceptions, floats and many cases

```python
import pytest


def test_overlap_must_be_smaller():
    with pytest.raises(ValueError, match="overlap"):  # the test passes only if this raises
        chunk_document(doc, max_tokens=50, overlap_tokens=50)


def test_rrf_score():
    assert fused[0].scores["rrf"] == pytest.approx(1 / 61 + 1 / 63)  # float tolerance


@pytest.mark.parametrize(
    "line, expected",
    [
        ("## Annual", (2, "Annual")),
        ("#NoSpace", None),
    ],
)
def test_parse_heading(line, expected):  # runs once per tuple
    assert parse_heading(line) == expected
```

Never compare floats with `==`. Use `pytest.approx`, or `np.testing.assert_allclose` for arrays.

## 2. Fixtures: reusable set-up

A fixture is a function that pytest calls to **provide** a value to any test that names it
as a parameter:

```python
@pytest.fixture
def embedder():
    return HashingEmbedder()

@pytest.fixture
def pipeline(embedder):               # fixtures can use other fixtures
    store = InMemoryStore(DIM)
    return RAGPipeline(store=store, embedder=embedder, ...)

def test_reingest_is_skipped(pipeline, embedder):   # pytest injects both, and it's the SAME embedder
    ...
```

- Fixtures in **`conftest.py`** are available to every test in that directory, without importing them. Read `tests/conftest.py` now.
- Each test gets **fresh** fixture values by default (function scope), so tests can't leak state into each other. Use `scope="session"` for expensive, read-only resources.
- **`yield` fixtures** have tear-down code that runs after the test, even if it failed:

```python
@pytest.fixture
def store():
    s = PostgresStore(DSN, DIM)
    s.init_schema()
    yield s  # the test runs here
    s.close()  # tear-down
```

### Built-in fixtures you'll use constantly

| Fixture | Gives you |
|---|---|
| `tmp_path` | a fresh temporary directory (`pathlib.Path`), deleted afterwards |
| `monkeypatch` | temporarily set environment variables or attributes, or change directory; undone automatically |
| `capsys` / `caplog` | captured stdout/stderr · captured log records |

```python
def test_prune(pipeline, sample_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # source ids are relative to the CWD
    monkeypatch.setenv("RAG_FINAL_TOP_K", "3")  # restored after the test
```

## 3. Fakes, stubs, mocks and dependency injection

To test the pipeline without a GPU, a database or an API key, you replace each dependency
with a stand-in:

| Kind | What it is | Repo example |
|---|---|---|
| **Fake** | A simple but *working* implementation | `InMemoryStore` (real BM25 and real cosine), `HashingEmbedder` |
| **Stub** | Returns canned answers | `ScriptedGenerator` (always replies with the same text) |
| **Mock** | Records calls so you can assert on them (`unittest.mock`) | `ScriptedGenerator.calls`, `HashingEmbedder.calls` do this by hand |

The repo prefers **fakes**. Tests that use them check *behaviour* ("re-ingesting an
unchanged document embeds nothing"), not implementation details ("method X was called
with argument Y"). Behaviour tests survive refactoring; implementation tests break on it.

All of this works because of **dependency injection**: `RAGPipeline` *receives* its store,
embedder and generator in its constructor instead of creating them itself. Compare:

```python
class Pipeline:                                   # hard to test
    def __init__(self):
        self.store = PostgresStore(os.environ["DB"])   # always a real database

class RAGPipeline:                                # easy to test (the repo's design)
    def __init__(self, *, store: VectorStore, embedder: Embedder, ...):
        self.store = store
```

`RAGPipeline.from_settings` is the single place that builds the real dependencies.

## 4. What makes a test valuable?

A test is valuable only if it **fails when the code is wrong**. A test that always passes
gives you false confidence.

**Mutation testing** puts this into practice: deliberately introduce a bug (a
"mutant"), for example change `<=` to `<` or delete a `.strip()`, and check whether some
test fails. If none does, the mutant "survived": you're missing a test. Tools like
`mutmut` automate this. In this module's exercise, the checker does it for you.

Checklist for each function you test:

- [ ] The typical case
- [ ] Boundaries: empty input, one item, exactly at the limit, one past the limit
- [ ] Invalid input: does it raise the *right* exception?
- [ ] Invariants: properties that always hold, such as "joining the chunks gives back the text" or "no chunk exceeds the budget"

## 5. Integration tests and skipping

Some things only a real dependency can check. `tests/test_postgres_integration.py` caught
a real bug that every fake missed: newer pgvector versions return a `Vector` object, not a
numpy array. Such tests run only when a database is available:

```python
DSN = os.environ.get("RAG_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="RAG_TEST_DATABASE_URL not set")
```

So the split is: fast fake-based tests on every save, and integration tests in CI (see
`.github/workflows/ci.yml`, which starts a Postgres service).

---

## Exercises: this module is different

You won't implement functions here. You'll **write tests**. `targets.py` contains two
functions, `normalize_whitespace` and `chunk_words`, plus several **buggy variants**
(mutants) of each. The checker runs your tests:

1. against the correct implementation: **all of your tests must pass**;
2. against each mutant: **at least one of your tests must fail.**

Open `exercises.py`, read the two example tests, then add your own until every mutant is
caught. The checker names the mutants that survived (the names are hints). Work out the
missing rule from the specification at the top of `targets.py`, and try not to read the
mutant code until you're done.

```bash
python prerequisites/09_testing_with_pytest/exercises.py
```

## ✅ Check yourself

1. How does a test function receive a fixture?
2. Why does each test get a fresh fixture value by default?
3. What makes `InMemoryStore` a *fake* rather than a mock?
4. Why is `RAGPipeline` easy to test while a class that builds its own `PostgresStore` isn't?

<details><summary>Answers</summary>

1. By naming it as a parameter. pytest matches the name and injects the value.
2. Isolation: a test can't leak state into the next one, so tests can run in any order.
3. It's a real, simplified working implementation of the contract. It isn't a recorder of calls.
4. Its dependencies are injected through the constructor, so a test can pass in fakes.
</details>

**Further reading:** [pytest: getting started](https://docs.pytest.org/en/stable/getting-started.html) ·
[How to use fixtures](https://docs.pytest.org/en/stable/how-to/fixtures.html) ·
[Martin Fowler: Mocks aren't stubs](https://martinfowler.com/articles/mocksArentStubs.html)
