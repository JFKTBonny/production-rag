# 07 · Pydantic: validating data and configuration

**Time:** 1.5 hours · **Needed for:** `config.py`, `api.py` · **Prerequisite:** modules 01 and 02

Type hints aren't enforced (module 01), and dataclasses don't validate (module 02). But
data that comes from **outside your program**, such as HTTP request bodies, environment
variables and JSON files, must be checked before you trust it. **Pydantic** uses your type
hints to *parse and validate* data at runtime.

---

## 1. `BaseModel`: validated data

```python
from pydantic import BaseModel, Field, ValidationError


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)  # ... means required
    top_k: int | None = Field(None, ge=1, le=20)  # optional, 1..20


QueryRequest(question="refunds?", top_k="5")  # top_k == 5: the string is coerced to int
QueryRequest(question="", top_k=99)  # raises ValidationError, listing BOTH problems
```

Pydantic **coerces** compatible values (`"5"` becomes `5`) and **rejects** invalid ones with
precise error messages that list every problem, not just the first. FastAPI (module 11)
turns those errors into HTTP 422 responses automatically. That's why `api.py` contains no
validation code of its own.

```python
try:
    QueryRequest(question="", top_k=99)
except ValidationError as exc:
    print(
        exc.errors()
    )  # [{'loc': ('question',), 'msg': 'String should have at least 1 character', ...}, ...]
```

### Useful `Field` constraints

| Constraint | Applies to |
|---|---|
| `min_length`, `max_length` | strings, lists |
| `ge`, `gt`, `le`, `lt` | numbers (≥, >, ≤, <) |
| `pattern=r"^INV-\d+$"` | strings matching a regex |
| `default_factory=list` | fresh mutable default (as in dataclasses) |
| `description="..."` | appears in the OpenAPI docs |

### Converting to and from dicts and JSON

```python
req.model_dump()  # -> dict
req.model_dump(exclude_none=True)  # drop None fields (used for filters in api.py)
req.model_dump_json()  # -> JSON string
QueryRequest.model_validate({"question": "x"})  # dict -> model
QueryRequest.model_json_schema()  # JSON Schema: what FastAPI publishes at /docs
```

## 2. Custom validators

```python
from pydantic import field_validator, model_validator


class QueryRequest(BaseModel):
    question: str

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:  # runs after the type check
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        return v  # the returned value is what gets stored


class ChunkingConfig(BaseModel):
    chunk_size: int
    chunk_overlap: int

    @model_validator(mode="after")  # runs once all fields are set:
    def overlap_smaller(self) -> "ChunkingConfig":  # for rules that involve SEVERAL fields
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self
```

`config.py` uses a `model_validator` to enforce rules that involve several fields: overlap
smaller than chunk size, pool minimum at or below the maximum, `ef_search` at least the
number of candidates.

## 3. `SecretStr`: keeping secrets out of logs

```python
from pydantic import SecretStr


class S(BaseModel):
    api_key: SecretStr


s = S(api_key="sk-123")
print(s)  # api_key=SecretStr('**********')
s.api_key.get_secret_value()  # 'sk-123': only when you explicitly ask for it
```

If someone logs the settings object or an exception message includes it, the key stays
hidden. `run_eval.py` also excludes secrets when it writes settings into reports.

## 4. `pydantic-settings`: configuration from the environment

`BaseSettings` is a `BaseModel` that fills its fields from **environment variables** and
**`.env` files**:

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    final_top_k: int = 6  # read from RAG_FINAL_TOP_K
    log_level: str = "INFO"  # read from RAG_LOG_LEVEL
```

```bash
RAG_FINAL_TOP_K=8 python -c "from rag.config import Settings; print(Settings().final_top_k)"   # 8
RAG_FINAL_TOP_K=abc ...   # ValidationError at start-up: fail fast, not at 3 a.m.
```

Priority, highest first: arguments passed to the constructor, then environment variables,
then the `.env` file, then the defaults in the class.

### Aliases for conventional variable names

API keys traditionally use their vendor's variable name without a prefix. `config.py`
accepts both forms:

```python
anthropic_api_key: SecretStr | None = Field(
    None, validation_alias=AliasChoices("ANTHROPIC_API_KEY", "RAG_ANTHROPIC_API_KEY")
)
```

### A settings singleton

```python
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
```

The environment is read once (module 03). In tests, either build `Settings(...)` directly
with explicit values (as `tests/test_api_and_metrics.py` does with `_env_file=None`, which
stops it reading your local `.env`) or call `get_settings.cache_clear()`.

## 5. Dataclass or BaseModel?

| | `@dataclass` | `BaseModel` |
|---|---|---|
| Validates types | No | Yes, and coerces |
| Speed | Faster | Fast (pydantic v2's core is written in Rust), but validation has a cost |
| Use for | Internal data your own code creates (`Chunk`, `Answer`) | External input (API bodies, settings, files) |

The repo follows this split: `models.py` uses dataclasses, while `config.py` and the
request and response schemas in `api.py` use pydantic.

---

## Exercises

```bash
python prerequisites/07_pydantic_and_settings/examples.py
python prerequisites/07_pydantic_and_settings/exercises.py
```

## ✅ Check yourself

1. What does `QueryRequest(question="x", top_k="3")` produce?
2. When do you need `model_validator` rather than `field_validator`?
3. What is printed if you `print()` a settings object holding a `SecretStr`?
4. Environment variables and `.env` both set `RAG_FINAL_TOP_K`. Which one wins?

<details><summary>Answers</summary>

1. A valid model with `top_k == 3` (an int): pydantic coerces the string.
2. When a rule involves more than one field.
3. `'**********'`: the value is masked.
4. The environment variable.
</details>

**Further reading:** [Pydantic docs: models](https://docs.pydantic.dev/latest/concepts/models/) ·
[Pydantic settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/)
