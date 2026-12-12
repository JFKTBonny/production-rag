import os
from contextlib import contextmanager

from pydantic import BaseModel, ValidationError
from pydantic_settings import BaseSettings


@contextmanager
def env(**values):
    """Temporarily set environment variables (what pytest's monkeypatch does)."""
    old = {k: os.environ.get(k) for k in values}
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _invalid(factory, **kwargs):
    try:
        factory(**kwargs)
    except ValidationError:
        return True
    return False


def check_search_request_valid(m):
    """SearchRequest parses, strips and coerces"""
    r = m.SearchRequest(query="  refunds  ", top_k="3")
    assert isinstance(r, BaseModel), "SearchRequest must subclass BaseModel"
    assert r.query == "refunds" and r.top_k == 3 and r.sources == []
    assert m.SearchRequest(query="x").top_k == 5
    a, b = m.SearchRequest(query="a"), m.SearchRequest(query="b")
    a.sources.append("x")
    assert b.sources == [], "use default_factory for sources"


def check_search_request_invalid(m):
    """SearchRequest rejects bad input"""
    for kwargs in (
        {"query": "   "},
        {"query": "x" * 201},
        {"query": "ok", "top_k": 0},
        {"query": "ok", "top_k": 21},
        {"top_k": 3},
    ):
        assert _invalid(m.SearchRequest, **kwargs), f"SearchRequest(**{kwargs}) should fail"
    assert not _invalid(m.SearchRequest, query="  " + "x" * 200 + "  "), "length is after strip"


def check_settings_defaults_and_env(m):
    """AppSettings reads PREREQ_* environment variables"""
    s = m.AppSettings()
    assert isinstance(s, BaseSettings), "AppSettings must subclass BaseSettings"
    assert (s.chunk_size, s.chunk_overlap, s.api_key, s.log_level) == (350, 50, None, "INFO")
    with env(PREREQ_CHUNK_SIZE="500", PREREQ_LOG_LEVEL="debug", PREREQ_API_KEY="sk-1"):
        s = m.AppSettings()
        assert s.chunk_size == 500 and s.log_level == "DEBUG"
        assert s.api_key.get_secret_value() == "sk-1"
        assert "sk-1" not in repr(s), "api_key must be a SecretStr"
    with env(PREREQ_UNKNOWN_THING="1"):
        m.AppSettings()  # extra variables must be ignored


def check_settings_validation(m):
    """AppSettings validates fields and the cross-field rule"""
    assert _invalid(m.AppSettings, chunk_size=10)
    assert _invalid(m.AppSettings, chunk_overlap=-1)
    assert _invalid(m.AppSettings, log_level="loud")
    assert _invalid(m.AppSettings, chunk_size=100, chunk_overlap=100)
    with env(PREREQ_CHUNK_OVERLAP="400"):
        assert _invalid(m.AppSettings), "overlap 400 >= size 350 must fail"


def check_validation_messages(m):
    """validation_messages maps fields to messages"""
    m.SearchRequest(query="ok")
    assert m.validation_messages(m.SearchRequest, {"query": "ok"}) == {}
    msgs = m.validation_messages(m.SearchRequest, {"query": "ok", "top_k": 50})
    assert list(msgs) == ["top_k"] and "20" in msgs["top_k"], msgs
    both = m.validation_messages(m.SearchRequest, {"top_k": "x"})
    assert set(both) == {"query", "top_k"}, both


def check_safe_dump(m):
    """safe_dump drops secrets"""
    s = m.AppSettings(api_key="sk-secret")
    dumped = m.safe_dump(s)
    assert "api_key" not in dumped and dumped["chunk_size"] == 350
    assert "sk-secret" not in str(dumped)


CHECKS = [
    check_search_request_valid,
    check_search_request_invalid,
    check_settings_defaults_and_env,
    check_settings_validation,
    check_validation_messages,
    check_safe_dump,
]
