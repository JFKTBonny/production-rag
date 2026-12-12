"""Runs YOUR tests against the correct implementation and each mutant."""

import functools
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import targets

MUTANTS = [name for name in targets.IMPLEMENTATIONS if name != "correct"]
NO_TESTS_COLLECTED = 5


@functools.cache
def _run(test_file: str, impl: str) -> tuple[int, str]:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", test_file, "-q", "-p", "no:cacheprovider", "--no-header"],
        capture_output=True,
        text=True,
        env={**os.environ, "PREREQ_IMPL": impl},
        cwd=HERE,
        timeout=120,
    )
    return result.returncode, (result.stdout + result.stderr)[-1500:]


def check_passes_on_correct(m):
    """your tests all pass on the correct implementation"""
    code, out = _run(m.__file__, "correct")
    if code == NO_TESTS_COLLECTED:
        raise NotImplementedError
    assert code == 0, f"some tests fail on the CORRECT code (a test is wrong):\n{out}"


def _make_mutant_check(name):
    def check(m):
        code, out = _run(m.__file__, "correct")
        if code == NO_TESTS_COLLECTED:
            raise NotImplementedError
        assert code == 0, "fix the tests that fail on the correct implementation first"
        code, out = _run(m.__file__, name)
        if code == 0:
            raise AssertionError("mutant survived: no test failed. Add a test for this rule.")
        assert code == 1, f"unexpected pytest exit code {code}:\n{out}"

    check.__doc__ = f"your tests catch {name}"
    check.__name__ = f"check_{name}"
    return check


CHECKS = [check_passes_on_correct, *[_make_mutant_check(n) for n in MUTANTS]]
