"""Code under test for module 09, plus deliberately buggy "mutants".

Do not edit. Your tests receive one implementation at a time through the
`impl` fixture; the checker swaps in each mutant and expects a test to fail.

SPECIFICATION
-------------
normalize_whitespace(text: str) -> str
    - converts "\\r\\n" and "\\r" to "\\n"
    - replaces non-breaking spaces ("\\u00a0") with normal spaces
    - collapses runs of spaces/tabs inside a line into ONE space
    - collapses 3 or more consecutive newlines into exactly 2
    - strips leading/trailing whitespace of the whole text

chunk_words(text: str, size: int, overlap: int = 0) -> list[str]
    - splits text into words (str.split()), groups them into chunks of
      `size` words joined by single spaces
    - each chunk after the first starts with the last `overlap` words of the
      previous chunk
    - returns [] for text with no words
    - raises ValueError if size < 1, overlap < 0, or overlap >= size
"""

from __future__ import annotations

import re
from types import SimpleNamespace


# ------------------------------------------------------------------ correct
def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_words(text: str, size: int, overlap: int = 0) -> list[str]:
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    words = text.split()
    chunks = []
    step = size - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


# ------------------------------------------------------------------ mutants
def _nw_keeps_cr(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _nw_ignores_nbsp(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _nw_ignores_tabs(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _nw_collapses_paragraphs(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)  # destroys paragraph breaks
    return text.strip()


def _cw_no_validation(text: str, size: int, overlap: int = 0) -> list[str]:
    words = text.split()
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + max(size, 1)]))
        if start + size >= len(words):
            break
    return chunks


def _cw_ignores_overlap(text: str, size: int, overlap: int = 0) -> list[str]:
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    words = text.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]


def _cw_drops_tail(text: str, size: int, overlap: int = 0) -> list[str]:
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    words = text.split()
    step = size - overlap
    return [
        " ".join(words[s : s + size]) for s in range(0, len(words), step) if s + size <= len(words)
    ]


def _cw_empty_chunk(text: str, size: int, overlap: int = 0) -> list[str]:
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    words = text.split()
    if not words:
        return [""]
    return chunk_words(text, size, overlap)


def _cw_redundant_tail(text: str, size: int, overlap: int = 0) -> list[str]:
    """Emits a final chunk made only of overlap words."""
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    words = text.split()
    step = size - overlap
    return [" ".join(words[s : s + size]) for s in range(0, len(words), step)]


IMPLEMENTATIONS = {
    "correct": SimpleNamespace(normalize_whitespace=normalize_whitespace, chunk_words=chunk_words),
    "mutant_nw_keeps_cr": SimpleNamespace(
        normalize_whitespace=_nw_keeps_cr, chunk_words=chunk_words
    ),
    "mutant_nw_ignores_nbsp": SimpleNamespace(
        normalize_whitespace=_nw_ignores_nbsp, chunk_words=chunk_words
    ),
    "mutant_nw_ignores_tabs": SimpleNamespace(
        normalize_whitespace=_nw_ignores_tabs, chunk_words=chunk_words
    ),
    "mutant_nw_collapses_paragraphs": SimpleNamespace(
        normalize_whitespace=_nw_collapses_paragraphs, chunk_words=chunk_words
    ),
    "mutant_cw_no_validation": SimpleNamespace(
        normalize_whitespace=normalize_whitespace, chunk_words=_cw_no_validation
    ),
    "mutant_cw_ignores_overlap": SimpleNamespace(
        normalize_whitespace=normalize_whitespace, chunk_words=_cw_ignores_overlap
    ),
    "mutant_cw_drops_tail": SimpleNamespace(
        normalize_whitespace=normalize_whitespace, chunk_words=_cw_drops_tail
    ),
    "mutant_cw_empty_chunk": SimpleNamespace(
        normalize_whitespace=normalize_whitespace, chunk_words=_cw_empty_chunk
    ),
    "mutant_cw_redundant_tail": SimpleNamespace(
        normalize_whitespace=normalize_whitespace, chunk_words=_cw_redundant_tail
    ),
}


def load(name: str) -> SimpleNamespace:
    return IMPLEMENTATIONS[name]
