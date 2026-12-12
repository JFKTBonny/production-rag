# Prerequisites: the Python you need before reading this repo

This folder is a short, hands-on course covering **the Python that the RAG codebase relies
on**. It doesn't try to teach Python from zero. It teaches exactly the language features,
libraries and habits that appear in `src/rag/`, and each lesson points to where the repo uses them.

**Who it's for:** you can write functions, loops, lists and dicts, and you've written a few
small scripts. If you don't know what a `for` loop or a `dict` is yet, do the
[official Python tutorial](https://docs.python.org/3/tutorial/) (sections 3–9) first.

**Time:** about 18–20 hours in total. Spread it over a week or two; don't try to do it all at once.

---

## How each module works

```
NN_topic/
├── README.md      the lesson: concepts, repo examples, pitfalls, self-check questions
├── examples.py    runnable demonstrations: run them, change them, break them
├── exercises.py   your work: implement the functions marked NotImplementedError
├── checks.py      automatic checks for your exercises (don't edit)
└── solutions.py   reference solutions: open only after an honest attempt
```

For each module:

1. **Read** `README.md`, and open the repo files it mentions alongside it.
2. **Run** `examples.py`, then change things and predict the output before running again.
3. **Solve** `exercises.py`, running it after each function:
   ```bash
   python prerequisites/02_dataclasses/exercises.py
   ```
   ```
     ✔ Chunk is a frozen, slotted dataclass with the right fields
     ✘ defaults: title None, heading_path (), metadata a fresh dict
         each instance needs its own dict
     … header joins title and heading path, skipping empty parts (not implemented yet)
   ```
4. **Answer** the "Check yourself" questions at the end of the lesson without looking back.
5. **Compare** your code with `solutions.py`. There's usually more than one good answer; read the comments for the *why*.

Track your overall progress:

```bash
python prerequisites/run_checks.py          # one line per module
python prerequisites/run_checks.py 06 -v    # details for one module
```

Start with module 00, which checks that your environment is ready:

```bash
python prerequisites/00_environment/check_env.py
```

---

## The roadmap

| # | Module | Time | You'll be able to… | Unlocks in the repo |
|---|---|---|---|---|
| 00 | [Environment & project layout](00_environment/README.md) | 0.75 h | install, import and run a `src/`-layout project | everything |
| 01 | [Type hints & Protocols](01_typing_and_protocols/README.md) | 1.5 h | read signatures; write structural interfaces | `store/base.py`, `embeddings.py`, every signature |
| 02 | [Dataclasses](02_dataclasses/README.md) | 1 h | model data with frozen and slotted dataclasses and properties | `models.py` |
| 03 | [Closures, decorators, caching](03_functions_closures_decorators/README.md) | 1.5 h | pass and return functions; write decorators | `ingestion/tokens.py`, `config.py`, `api.py` |
| 04 | [Generators & context managers](04_iterators_generators_context_managers/README.md) | 1.5 h | stream data lazily; guarantee clean-up | `ingestion/loaders.py`, `observability.py`, `store/postgres.py` |
| 05 | [Text, regex, files, hashing](05_text_regex_files/README.md) | 2 h | clean text, write regexes, walk directories, hash content | `ingestion/`, `generation/citations.py` |
| 06 | [NumPy for embeddings](06_numpy_for_embeddings/README.md) | 2 h | normalise vectors, compute cosine top-k, index arrays | `embeddings.py`, `pipeline.py`, `store/memory.py` |
| 07 | [Pydantic & settings](07_pydantic_and_settings/README.md) | 1.5 h | validate external data; configure from the environment | `config.py`, `api.py` |
| 08 | [Exceptions & logging](08_errors_and_logging/README.md) | 1.5 h | fail well; isolate batch errors; log structured JSON | `pipeline.py`, `observability.py` |
| 09 | [Testing with pytest](09_testing_with_pytest/README.md) | 2 h | write fixtures, fakes and tests that catch real bugs | `tests/` |
| 10 | [Databases & SQL](10_databases_with_sql/README.md) | 2.5 h | write safe parameterised SQL with transactions and upserts | `store/postgres.py` |
| 11 | [Web APIs with FastAPI](11_web_apis_with_fastapi/README.md) | 2 h | build validated, authenticated endpoints; test them | `api.py` |

The order matters. Later modules use earlier ones: 07 builds on 01 and 02, 09 uses
fixtures that echo 04, and 11 builds on 07.

### Already comfortable with some of this?

Take the **fast track**. For each module, skim the README's "Check yourself" questions. If you
can answer them all and `exercises.py` takes you under 15 minutes, move on. Modules **06, 09
and 10** are the ones experienced developers most often benefit from, even when the rest
feels familiar.

---

## Repo file → modules you need

Use this when a specific file in `src/rag/` doesn't make sense yet:

| Repo file | Modules |
|---|---|
| `config.py` | 01, 03 (`lru_cache`), 07 |
| `models.py` | 01, 02, 05 (hashing) |
| `observability.py` | 04 (`@contextmanager`), 08 |
| `ingestion/loaders.py` | 04 (generators), 05, 08 |
| `ingestion/chunking.py` | 01 (`Callable`), 02, 05 (regex) |
| `ingestion/tokens.py` | 03 (closures) |
| `embeddings.py` | 01 (Protocol), 06, 08 (`raise ... from`) |
| `store/base.py` | 01 (Protocol) |
| `store/postgres.py` | 04 (context managers), 05 (regex), 06, 10 |
| `store/memory.py` | 06 |
| `retrieval/fusion.py` | 02, 06 (RRF) |
| `retrieval/rerank.py`, `retriever.py` | 01, 06 |
| `generation/prompts.py`, `citations.py` | 05 (regex with `sub` and a function) |
| `generation/generator.py` | 01, 03 (`**kwargs`) |
| `pipeline.py` | 01, 02, 04, 06 (fancy indexing), 08 |
| `api.py` | 03, 04 (lifespan), 07, 11 |
| `cli.py` | 00 (entry points), 03 |
| `eval/run_eval.py` | 04 (JSON Lines), 05 |
| `tests/` | 09 |

---

## Ready for the main repo?

You're ready when you can tick all of these **without looking anything up**:

- [ ] `python prerequisites/run_checks.py` reports every module as **done**
- [ ] I can explain why `RAGPipeline` takes its store, embedder and generator as constructor arguments
- [ ] I can explain why `Chunk` is frozen and `RetrievedChunk` isn't
- [ ] I can explain why the dot product equals cosine similarity in this repo
- [ ] I can explain what happens to a document's chunks if `replace_document` fails halfway
- [ ] I can explain why `api.py` uses `def` and not `async def`
- [ ] I can read `tests/conftest.py` and say what each fixture provides and why it's a fake

Then go to the [main README](../README.md) and follow its **Reading order** table,
starting with `src/rag/pipeline.py`.

---

## Notes

- **The course has its own tests.** `prerequisites/test_solutions.py` runs in CI and confirms
  that every solution passes its checks and every untouched exercise reports "not started".
  It guarantees the course doesn't break as the repo evolves.
- **Got stuck?** Each check's message says what was expected. If you're still stuck after
  20 minutes, read only the relevant function in `solutions.py`, close it, and rewrite it
  from memory.
- **Want to reset an exercise?** `git checkout prerequisites/<module>/exercises.py`.
