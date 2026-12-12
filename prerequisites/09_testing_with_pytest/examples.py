"""Example tests: a tour of pytest features. This file IS a test file.

python prerequisites/09_testing_with_pytest/examples.py        # runs pytest on itself
python -m pytest prerequisites/09_testing_with_pytest/examples.py -v
"""

from __future__ import annotations

import json

import pytest

# --- 1. plain asserts, using the `impl` fixture from conftest.py --------------------


def test_normalize_converts_windows_line_endings(impl):
    assert impl.normalize_whitespace("a\r\nb") == "a\nb"


def test_chunk_words_basic(impl):
    assert impl.chunk_words("one two three four five", size=2) == [
        "one two",
        "three four",
        "five",
    ]


# --- 2. parametrize: one test function, many cases --------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  padded  ", "padded"),
        ("a    b", "a b"),
        ("", ""),
    ],
    ids=["strip", "collapse-spaces", "empty"],
)
def test_normalize_cases(impl, raw, expected):
    assert impl.normalize_whitespace(raw) == expected


# --- 3. expecting exceptions ---------------------------------------------------------


def test_chunk_words_rejects_zero_size(impl):
    with pytest.raises(ValueError, match="size"):
        impl.chunk_words("a b", size=0)


# --- 4. floats ---------------------------------------------------------------------------


def test_floats_need_approx():
    assert 0.1 + 0.2 != 0.3  # the classic
    assert pytest.approx(0.3) == 0.1 + 0.2


# --- 5. built-in fixtures: tmp_path and monkeypatch ---------------------------------------


def test_tmp_path_is_fresh_and_private(tmp_path):
    path = tmp_path / "golden.jsonl"
    path.write_text(json.dumps({"id": "q1"}) + "\n")
    assert json.loads(path.read_text()) == {"id": "q1"}


def test_monkeypatch_env(monkeypatch):
    import os

    monkeypatch.setenv("RAG_FINAL_TOP_K", "3")
    assert os.environ["RAG_FINAL_TOP_K"] == "3"  # undone automatically after the test


# --- 6. a yield fixture with tear-down ---------------------------------------------------

EVENTS: list[str] = []


@pytest.fixture
def connection():
    EVENTS.append("open")
    yield "fake-connection"
    EVENTS.append("close")  # runs even if the test fails


def test_uses_connection(connection):
    assert connection == "fake-connection"
    assert EVENTS[-1] == "open"


# --- 7. an invariant test: true for MANY inputs ------------------------------------------


@pytest.mark.parametrize("size", [1, 2, 3, 7])
def test_chunks_never_exceed_size(impl, size):
    text = " ".join(f"w{i}" for i in range(20))
    assert all(len(chunk.split()) <= size for chunk in impl.chunk_words(text, size))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
