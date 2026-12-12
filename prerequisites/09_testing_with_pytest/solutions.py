"""Module 09 reference solution: a test suite that kills every mutant.

Try the exercise first! Notice how each test maps to one rule of the
specification, plus boundaries and invalid inputs.
"""

from __future__ import annotations

import pytest

# ------------------------------------------------------------------ normalize_whitespace


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a\r\nb", "a\nb"),  # Windows line endings
        ("a\rb", "a\nb"),  # old Mac line endings
        ("a\u00a0b", "a b"),  # non-breaking space
        ("a \t  b", "a b"),  # mixed spaces and tabs
        ("a\t\tb", "a b"),  # tabs only
        ("  padded \n", "padded"),  # strip
        ("", ""),
    ],
)
def test_normalize_rules(impl, raw, expected):
    assert impl.normalize_whitespace(raw) == expected


def test_normalize_keeps_paragraph_breaks(impl):
    assert impl.normalize_whitespace("para one\n\npara two") == "para one\n\npara two"


def test_normalize_collapses_many_blank_lines(impl):
    assert impl.normalize_whitespace("a\n\n\n\n\nb") == "a\n\nb"


def test_normalize_single_newline_kept(impl):
    assert impl.normalize_whitespace("line1\nline2") == "line1\nline2"


# ------------------------------------------------------------------ chunk_words

TEN = " ".join(f"w{i}" for i in range(10))


def test_chunk_without_overlap(impl):
    assert impl.chunk_words(TEN, size=4) == ["w0 w1 w2 w3", "w4 w5 w6 w7", "w8 w9"]


def test_chunk_exact_multiple(impl):
    assert impl.chunk_words("a b c d", size=2) == ["a b", "c d"]


def test_chunk_with_overlap(impl):
    assert impl.chunk_words(TEN, size=4, overlap=1) == [
        "w0 w1 w2 w3",
        "w3 w4 w5 w6",
        "w6 w7 w8 w9",
    ]


def test_chunk_overlap_never_emits_overlap_only_chunk(impl):
    chunks = impl.chunk_words("a b c d e", size=3, overlap=1)
    assert chunks == ["a b c", "c d e"]


def test_chunk_shorter_than_size(impl):
    assert impl.chunk_words("only two", size=5) == ["only two"]


def test_chunk_empty_text(impl):
    assert impl.chunk_words("   ", size=3) == []


def test_every_word_survives(impl):
    chunks = impl.chunk_words(TEN, size=3, overlap=1)
    assert {w for c in chunks for w in c.split()} == set(TEN.split())


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-1, 0), (3, -1), (3, 3), (3, 5)])
def test_chunk_invalid_arguments(impl, size, overlap):
    with pytest.raises(ValueError):
        impl.chunk_words("a b c", size=size, overlap=overlap)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
