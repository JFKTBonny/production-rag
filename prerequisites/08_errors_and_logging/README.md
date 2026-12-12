# 08 · Exceptions and logging: failing well

**Time:** 1.5 hours · **Needed for:** `pipeline.py`, `ingestion/loaders.py`, `observability.py`, `api.py`

Production code isn't code that never fails. It's code that fails **predictably**, keeps
going where it safely can, and leaves enough evidence to diagnose the problem afterwards.

---

## 1. Exception basics

```python
try:
    doc = load_file(path)
except UnicodeDecodeError:  # catch the SPECIFIC exceptions you expect
    log.warning("bad encoding", extra={"path": str(path)})
except (FileNotFoundError, PermissionError) as exc:
    errors.append(f"{path}: {exc}")
else:
    index(doc)  # runs only if no exception was raised
finally:
    progress.update()  # runs no matter what
```

### The built-in hierarchy (the parts you'll use)

```
BaseException
 ├── KeyboardInterrupt, SystemExit      <- never catch these by accident
 └── Exception
      ├── ValueError        (right type, bad value: chunk_size=-1)
      ├── TypeError         (wrong type: len(5))
      ├── KeyError, IndexError (LookupError)
      ├── OSError           (FileNotFoundError, PermissionError, ConnectionError, TimeoutError)
      ├── RuntimeError      (generic "something is wrong at runtime")
      └── NotImplementedError (what the course's exercise stubs raise)
```

`except Exception:` catches everything you normally should catch while letting Ctrl-C
through. A bare `except:` also catches `KeyboardInterrupt`, so don't use it.

## 2. Catching broadly and why that's sometimes right

"Never catch `Exception`" is too strong a rule. The repo catches broadly in exactly one kind
of place: **at a boundary where one item must not take down the whole batch.**

```python
# pipeline.ingest_path: one bad document must not abort 10,000 others
for doc in iter_documents(path, errors=report.errors):
    try:
        status, computed, reused = self.ingest_document(doc)
    except Exception as exc:
        log.exception("failed to ingest document", extra={"source": doc.source})
        report.errors.append(f"{doc.source}: {exc}")
        continue
```

Three rules make this safe:

1. **Record the failure:** log it with the traceback and add it to the report.
2. **Surface it:** the CLI exits with status 1 if `report.errors` isn't empty, and pruning is skipped.
3. **Keep the scope narrow:** one `try` per item, not one around the whole loop.

What you must **never** do is swallow the error silently:

```python
try:
    index(doc)
except Exception:
    pass  # the document silently disappears from search. Weeks later, someone asks why
```

## 3. Raising well: custom exceptions and `raise ... from`

Custom exceptions let callers handle *your* failures specifically:

```python
class EmbeddingConfigError(RuntimeError):  # embeddings.py
    pass


raise EmbeddingConfigError(f"{model} produces {actual}-d vectors but RAG_EMBEDDING_DIM={dim}")
```

**A good error message says what was wrong, what was expected, and how to fix it.** Compare
`ValueError("bad dim")` with the message in `store/postgres.py`, which names both dimensions
and points to the re-index procedure in the docs.

When you translate one exception into another, **chain** them, so the original cause stays
visible in the traceback:

```python
try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise EmbeddingConfigError(
        "local embeddings need: pip install 'production-rag[local]'"
    ) from exc
```

`from exc` sets `__cause__`, and the traceback shows "The above exception was the direct
cause of…". Use `from None` only when the original error would genuinely confuse the reader.

### Fail fast

Validate inputs as early as possible: at start-up (`Settings` validation, the dimension
check in `init_schema`) or at the edge of the system (pydantic on API requests). An error
at start-up is cheap. The same error discovered in the middle of a nightly job is expensive.

## 4. Logging

`print` is for programs talking to a person. `logging` is for programs leaving a record:
it has levels, it can be routed to files or log collectors, and it can be switched on or off
per module without changing code.

```python
import logging

log = logging.getLogger(__name__)  # one logger per module, named after it ("rag.pipeline")

log.debug("retrieval details")  # development detail
log.info("ingest complete")  # normal, noteworthy events
log.warning("answer has no citations")  # something is off, but we carried on
log.error("database unreachable")  # an operation failed
log.exception("failed to load file")  # ERROR plus the current traceback: use inside `except`
```

Libraries and modules **only create loggers**. Exactly one place, the application's entry
point, **configures** where logs go (`configure_logging()` in `observability.py`, called
from `cli.py` and from `api.py`'s lifespan).

### Lazy formatting

```python
log.info("loaded %d chunks", n)  # formatted only if INFO is enabled
log.info(f"loaded {n} chunks")  # always formatted, even when INFO is off (minor cost)
```

### Structured logging

Free-text log lines are hard to search and aggregate. The repo logs an **event name** plus
**fields** through `extra=`:

```python
log.info("answer", extra={"request_id": rid, "answered": True, "timings_ms": timings})
```

`JsonFormatter` (in `observability.py`) emits each record as one JSON object:

```json
{"ts": 1765472345.12, "level": "INFO", "logger": "rag.pipeline", "event": "answer",
 "request_id": "3f9c1a7e02b4", "answered": true, "timings_ms": {"total": 1474.1}}
```

A log platform can then answer questions such as "p95 of `timings_ms.total` where
`answered=false`". How it works: anything passed in `extra=` becomes an attribute of the
`LogRecord`. The formatter compares the record's attributes with those every record has,
and the difference is your custom fields.

### What never goes into logs

Secrets (keys, tokens, passwords), and personal data unless your policy allows it.
`SecretStr` (module 07) protects you from the most common accident: logging a whole
settings object.

---

## Exercises

```bash
python prerequisites/08_errors_and_logging/examples.py
python prerequisites/08_errors_and_logging/exercises.py
```

## ✅ Check yourself

1. Why is `except Exception` acceptable in `ingest_path` but `except Exception: pass` never is?
2. What does `raise X from exc` add?
3. Why does only the entry point call `configure_logging()`?
4. How does a custom field passed through `extra=` end up in the JSON output?

<details><summary>Answers</summary>

1. It isolates one item at a batch boundary, and the failure is still logged, reported and turned into a non-zero exit code. `pass` hides the failure completely.
2. It chains the exceptions: the original error is kept as `__cause__` and shown in the traceback.
3. Configuring logging is a decision for the application. Libraries that configured it would fight each other and override the user's set-up.
4. It becomes an attribute of the `LogRecord`. The formatter copies every non-standard attribute into the JSON object.
</details>

**Further reading:** [Errors and exceptions tutorial](https://docs.python.org/3/tutorial/errors.html) ·
[Logging HOWTO](https://docs.python.org/3/howto/logging.html)
