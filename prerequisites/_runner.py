"""Tiny check runner shared by every module.

Each module folder contains:
    exercises.py   functions for you to implement (they raise NotImplementedError)
    checks.py      a CHECKS list of functions that take your module and assert things
    solutions.py   reference implementations (open only after trying!)

Run one module:   python prerequisites/02_dataclasses/exercises.py
Run them all:     python prerequisites/run_checks.py
"""

from __future__ import annotations

import importlib.util
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

GREEN, RED, YELLOW, DIM, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m"
if not sys.stdout.isatty():
    GREEN = RED = YELLOW = DIM = RESET = ""


@dataclass
class Result:
    name: str
    status: str  # "pass" | "fail" | "todo" | "error"
    message: str = ""


def load_module(path: Path, name: str | None = None) -> ModuleType:
    """Import a file by path. The folders start with digits, so they can't be
    imported with a normal `import` statement."""
    path = Path(path).resolve()
    name = name or f"prereq_{path.parent.name}_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # Make sibling files (e.g. targets.py) importable from the module.
    sys.path.insert(0, str(path.parent))
    try:
        sys.modules[name] = module  # needed by dataclasses / pydantic introspection
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def run_checks(target_file: Path) -> list[Result]:
    target_file = Path(target_file).resolve()
    checks = load_module(target_file.parent / "checks.py")
    try:
        module = load_module(target_file)
    except NotImplementedError:
        return [Result("import", "todo", "module raises NotImplementedError at import")]
    except Exception as exc:
        return [Result("import", "error", f"{type(exc).__name__}: {exc}")]

    results = []
    for check in checks.CHECKS:
        name = (check.__doc__ or check.__name__).strip().split("\n")[0]
        try:
            check(module)
        except NotImplementedError:
            results.append(Result(name, "todo"))
        except AssertionError as exc:
            results.append(Result(name, "fail", str(exc) or "assertion failed"))
        except Exception as exc:
            tb = traceback.extract_tb(exc.__traceback__)[-1]
            where = f"{Path(tb.filename).name}:{tb.lineno}"
            results.append(Result(name, "error", f"{type(exc).__name__}: {exc} ({where})"))
        else:
            results.append(Result(name, "pass"))
    return results


def report(results: list[Result]) -> int:
    icons = {
        "pass": f"{GREEN}✔{RESET}",
        "fail": f"{RED}✘{RESET}",
        "error": f"{RED}!{RESET}",
        "todo": f"{YELLOW}…{RESET}",
    }
    for r in results:
        line = f"  {icons[r.status]} {r.name}"
        if r.status == "todo":
            line += f" {DIM}(not implemented yet){RESET}"
        print(line)
        if r.message and r.status != "todo":
            print(f"      {DIM}{r.message}{RESET}")
    passed = sum(r.status == "pass" for r in results)
    print(f"\n  {passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


def main(target_file: str) -> int:
    path = Path(target_file)
    print(f"\n{path.parent.name} / {path.name}\n")
    return report(run_checks(path))
