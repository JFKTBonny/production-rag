"""Guards the course itself: every reference solution must pass every check,
and every untouched exercise file must import cleanly and report 'not started'.

Runs as part of the main test-suite (see testpaths in pyproject.toml).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from _runner import run_checks

MODULES = sorted(d for d in ROOT.iterdir() if (d / "checks.py").exists())


@pytest.mark.parametrize("module_dir", MODULES, ids=lambda d: d.name)
def test_solutions_pass_every_check(module_dir: Path) -> None:
    results = run_checks(module_dir / "solutions.py")
    failures = [f"{r.name}: {r.status} {r.message}" for r in results if r.status != "pass"]
    assert results and not failures, "\n".join(failures)


@pytest.mark.parametrize("module_dir", MODULES, ids=lambda d: d.name)
def test_exercises_start_as_not_started(module_dir: Path) -> None:
    results = run_checks(module_dir / "exercises.py")
    assert results
    # Every check must say "not implemented yet": a pass would mean the check
    # can't tell an empty stub from a solution, and a fail or error would
    # confuse a learner who hasn't started.
    wrong = [f"{r.name}: {r.status} {r.message}" for r in results if r.status != "todo"]
    assert not wrong, "\n".join(wrong)
