"""Module 05 exercises: strings, regex, pathlib and hashing.

python prerequisites/05_text_regex_files/exercises.py
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


# ----------------------------------------------------------------------------- 1
def normalize_whitespace(text: str) -> str:
    """Clean text the way a loader would:
    - convert \\r\\n and \\r to \\n
    - replace non-breaking spaces (\\u00a0) with normal spaces
    - strip trailing spaces/tabs at the end of every line
    - collapse 3+ consecutive newlines into exactly 2
    - strip the whole result
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 2
def parse_heading(line: str) -> tuple[int, str] | None:
    """Parse a Markdown ATX heading.

    "## Annual plans"   -> (2, "Annual plans")
    "###  Spaced  "     -> (3, "Spaced")
    "#NoSpace"          -> None   (a space is required after the #s)
    "####### Too deep"  -> None   (max level is 6)
    "text # not"        -> None
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 3
def extract_citations(text: str, num_sources: int) -> tuple[str, list[int]]:
    """Find [n] citations.

    Returns (cleaned_text, valid_numbers) where:
    - valid_numbers: valid citation numbers in order of FIRST appearance,
      without duplicates. A number is valid if 1 <= n <= num_sources.
    - cleaned_text: the text with invalid citations removed (valid ones kept).

    extract_citations("A [2]. B [1][2]. C [9].", 2) -> ("A [2]. B [1][2]. C .", [2, 1])
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 4
def split_sentences(text: str) -> list[str]:
    """Split into sentences, LOSSLESSLY: "".join(result) == text.

    A sentence ends at . ! or ? followed by whitespace (the whitespace belongs
    to the sentence before it), or at the end of the text.
    "Pi is 3.14. Next!  Last" -> ["Pi is 3.14. ", "Next!  ", "Last"]
    Return [] for the empty string.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------- 5
def content_hash(text: str) -> str:
    """sha256 hex digest of the UTF-8 encoded text."""
    raise NotImplementedError


def find_documents(root: Path, suffixes: tuple[str, ...] = (".md", ".txt")) -> list[str]:
    """Return the POSIX-style paths (relative to root) of all files under root
    whose suffix is in `suffixes` (case-insensitive), sorted, skipping any file
    inside a directory whose name starts with "." (and dotfiles themselves).
    """
    raise NotImplementedError


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
