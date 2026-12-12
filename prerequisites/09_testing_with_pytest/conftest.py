"""Fixtures shared by examples.py, exercises.py and solutions.py.

pytest discovers conftest.py automatically: tests in this folder can use the
`impl` fixture without importing anything. (See tests/conftest.py in the repo
for the same pattern at a larger scale.)
"""

from __future__ import annotations

import os

import pytest
import targets


@pytest.fixture
def impl():
    """The implementation under test: the correct one by default, or the mutant
    named in the PREREQ_IMPL environment variable (set by the checker)."""
    return targets.load(os.environ.get("PREREQ_IMPL", "correct"))
