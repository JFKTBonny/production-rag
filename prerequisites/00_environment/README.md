# 00 · Environment, packages and project layout

**Time:** 45 minutes · **No exercises:** run `check_env.py` instead · **Needed for:** everything

Before reading any code, you need to understand how a Python project is *installed*,
*laid out* and *imported*. Most "it works on my machine" problems come from this layer.

---

## 1. Virtual environments: one project, one set of packages

A **virtual environment** (venv) is a folder containing a private Python interpreter
and its own `site-packages`. Without one, every project on your machine shares one set of
installed packages, and upgrading a library for project A can break project B.

```bash
python3 -m venv .venv              # create (once per project)
source .venv/bin/activate          # activate (every new terminal); Windows: .venv\Scripts\activate
which python                       # -> /path/to/project/.venv/bin/python
python -m pip install --upgrade pip
deactivate                         # leave
```

Rules of thumb:

- **Always use `python -m pip`** rather than bare `pip`. This installs into the interpreter you are actually running.
- Never commit `.venv/`; it is in `.gitignore`.
- One venv per project. If it gets into a strange state, delete it and recreate it.

## 2. `pyproject.toml`: the project's identity card

Open `pyproject.toml` at the repo root and match it against this annotated excerpt:

```toml
[build-system]                 # HOW to build the package (hatchling is the build backend)
requires = ["hatchling>=1.24"]
build-backend = "hatchling.build"

[project]
name = "production-rag"        # distribution name (what pip sees)
requires-python = ">=3.11"     # pip refuses to install on older Pythons
dependencies = [ "pydantic>=2.7", ... ]   # always installed

[project.optional-dependencies]  # "extras": installed only on request
local = ["sentence-transformers>=3.0"]
dev = ["pytest>=8.0", ...]

[project.scripts]
rag = "rag.cli:main"           # creates a `rag` command that calls rag/cli.py::main()
```

Install the project in **editable mode** together with the extras you need:

```bash
python -m pip install -e ".[dev]"        # core + dev tools
python -m pip install -e ".[all]"        # everything
```

`-e` (editable) means Python imports the package *from your working copy*, so your edits
take effect without reinstalling. Quote `".[dev]"`: in zsh, square brackets are glob characters.

### Version specifiers

| Specifier | Meaning |
|---|---|
| `>=2.7` | 2.7 or newer (what this repo uses: flexible, good for apps under active development) |
| `~=2.7` | ≥2.7 and <3.0 ("compatible release") |
| `==2.7.1` | exactly this version. Pin like this in lock files for deployments, not in libraries |

## 3. The `src/` layout and why it exists

```
production-rag/
├── pyproject.toml
├── src/
│   └── rag/              <- the importable package is called `rag`
│       ├── __init__.py
│       ├── config.py      -> import rag.config
│       └── store/
│           ├── __init__.py
│           └── postgres.py  -> import rag.store.postgres
└── tests/
```

With the package under `src/`, you **cannot** accidentally import it from the current
directory. Python finds it only if it is properly installed. Your tests therefore exercise the
same thing users get, and a missing file in the package shows up immediately instead of
only after deployment.

## 4. How `import` finds things

When Python runs `import rag.config`, it searches each entry of `sys.path` in order:

1. the directory of the script you ran (or the current directory for `python -m` and the REPL),
2. entries from the `PYTHONPATH` environment variable,
3. the venv's `site-packages`, where `pip install -e .` places a pointer to `src/`.

```python
import sys

for p in sys.path:
    print(p)
```

Key facts:

- **A package is a directory with `__init__.py`.** Its code runs once, the first time anything in the package is imported.
- **Modules are cached in `sys.modules`.** Importing twice doesn't run the code twice.
- **Absolute imports everywhere:** this repo writes `from rag.models import Chunk`, never `from .models import Chunk`. Both work; absolute imports are easier to read.
- **`python -m rag.cli`** runs a module *as a script* while keeping package imports working. Running `python src/rag/cli.py` directly usually breaks imports.

### Re-exports and `__all__`

`src/rag/retrieval/__init__.py` does this:

```python
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.retrieval.retriever import HybridRetriever

__all__ = ["HybridRetriever", "reciprocal_rank_fusion"]
```

Callers can then write `from rag.retrieval import HybridRetriever` without knowing which
file defines it. `__all__` declares the public API and controls what
`from rag.retrieval import *` exports.

### Lazy imports

`src/rag/store/__init__.py` deliberately does **not** import `PostgresStore`, and
`pipeline.py` imports it *inside* a function:

```python
def from_settings(cls, settings, ...):
    from rag.store.postgres import PostgresStore   # imported only when called
```

This means the test-suite and the in-memory store work without `psycopg` installed, and
heavy libraries (PyTorch via sentence-transformers) load only when actually needed.
The trade-off: an `ImportError` appears later, at call time, so the repo wraps these
imports to raise a helpful message (see `embeddings.py`).

### Circular imports

If `a.py` imports `b.py`, and `b.py` imports `a.py` at module level, one of them sees a
half-initialised module and fails with `ImportError: cannot import name ...`. The cure is
a layered design: `models.py` imports nothing from the rest of the package, and each layer
imports only from layers below it. Look at the import lines at the top of each file in
`src/rag` and you'll see the layering.

## 5. `if __name__ == "__main__":`

Every module has a `__name__`. It equals `"__main__"` only when the file is run directly:

```python
def main() -> int: ...


if __name__ == "__main__":  # runs for `python file.py`, NOT for `import file`
    raise SystemExit(main())
```

Every exercise file in this course ends this way: running it executes its checks, while
importing it (as the course's own tests do) doesn't.

## 6. Environment variables and `.env`

Configuration and secrets come from the **environment**, never from code (see the
"twelve-factor app" methodology). The repo reads them with pydantic-settings (module 07):

```bash
export RAG_FINAL_TOP_K=8          # this shell session only
RAG_LOG_LEVEL=DEBUG rag search "x" # this one command only
```

`.env` is a local file of `KEY=value` lines that pydantic-settings loads for you. Commit
`.env.example`; never commit `.env`.

```python
import os

os.environ.get("RAG_FINAL_TOP_K")  # None if unset: always use .get for optional vars
```

## 7. Tools you'll see in the repo

| Tool | Command | Purpose |
|---|---|---|
| pytest | `python -m pytest` | run tests (module 09) |
| ruff | `ruff check .` / `ruff format .` | lint and format (configured in `pyproject.toml`) |
| mypy | `mypy src` | static type checking (module 01) |
| Docker Compose | `docker compose up -d db` | run Postgres locally (module 10) |

---

## ✅ Check yourself

Run:

```bash
python prerequisites/00_environment/check_env.py
```

Then answer without looking back:

1. Why do we run `python -m pip` instead of `pip`?
2. What does `-e` change about how the package is installed?
3. What problem does the `src/` layout prevent?
4. Why does `pipeline.py` import `PostgresStore` inside a function?
5. What prints when you `import` a file whose only top-level code is `if __name__ == "__main__": print("hi")`?

<details><summary>Answers</summary>

1. It guarantees the install goes into the interpreter you're running (your venv), not some other Python on your `PATH`.
2. Python imports the code straight from your working copy, so edits apply immediately without reinstalling.
3. Accidentally importing the package from the current directory instead of the installed version, which hides packaging bugs.
4. So that code that doesn't need Postgres (tests, the in-memory store) works without `psycopg` installed: a lazy import.
5. Nothing. `__name__` is the module's name, not `"__main__"`, when it is imported.
</details>

**Further reading:** [Python tutorial: modules](https://docs.python.org/3/tutorial/modules.html) ·
[venv](https://docs.python.org/3/library/venv.html) ·
[Packaging guide: pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)
