"""Module 09 exercise: write tests that catch every bug.

This file is a pytest test file. Write test functions below that take the
`impl` fixture (see conftest.py) and test impl.normalize_whitespace and
impl.chunk_words against the SPECIFICATION at the top of targets.py.

The checker:
  1. runs your tests on the correct implementation -> they must ALL pass;
  2. runs them on each buggy mutant -> at least one test must FAIL for each.

    python prerequisites/09_testing_with_pytest/exercises.py

Tips
  - Re-read the specification line by line: every rule is a test.
  - Cover boundaries: empty text, exactly `size` words, size+1 words.
  - Test invalid arguments with pytest.raises.
  - Look at examples.py for syntax (parametrize, raises, ...).
  - Try not to read the mutant code in targets.py until you are done!
"""

from __future__ import annotations

import pytest

# Write your tests below, e.g.
#
# def test_normalize_collapses_tabs(impl):
#     assert impl.normalize_whitespace("a\t\tb") == "a b"


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _runner import main

    raise SystemExit(main(__file__))
