"""Diagnose your development environment.

    python prerequisites/00_environment/check_env.py

Prints a report and exits 1 if something required is missing.
"""

from __future__ import annotations

import importlib
import os
import shutil
import sys

OK, BAD, WARN = "✔", "✘", "!"
problems = 0


def line(icon: str, label: str, detail: str = "") -> None:
    print(f"  {icon} {label:<38} {detail}")


def check(label: str, ok: bool, detail: str = "", required: bool = True) -> None:
    global problems
    if not ok and required:
        problems += 1
    line(OK if ok else (BAD if required else WARN), label, detail)


print("\nPython")
check(
    "version >= 3.11",
    sys.version_info >= (3, 11),
    sys.version.split()[0],
)
in_venv = sys.prefix != sys.base_prefix
check("running inside a virtual environment", in_venv, sys.prefix, required=False)
line(" ", "interpreter", sys.executable)

print("\nPackages (core: required by the repo and the course)")
for name in ["numpy", "pydantic", "pydantic_settings", "fastapi", "pytest", "httpx"]:
    try:
        mod = importlib.import_module(name)
        check(name, True, getattr(mod, "__version__", ""))
    except ImportError:
        check(name, False, 'missing -> python -m pip install -e ".[dev]"')

print("\nPackages (optional: needed to run the real pipeline)")
for name, extra in [
    ("psycopg", "core"),
    ("pgvector", "core"),
    ("anthropic", "core"),
    ("sentence_transformers", "local"),
]:
    try:
        importlib.import_module(name)
        check(name, True)
    except ImportError:
        check(name, False, f'pip install -e ".[{extra}]"', required=False)

print("\nThe repo's own package")
try:
    rag = importlib.import_module("rag")
    check("import rag", True, os.path.dirname(rag.__file__))
except ImportError:
    check("import rag", False, 'run: python -m pip install -e ".[dev]" from the repo root')

print("\nTools")
for tool in ["git", "docker", "ruff"]:
    path = shutil.which(tool)
    check(tool, path is not None, path or "not on PATH", required=False)

print()
if problems:
    print(f"{problems} required item(s) missing. Fix them before starting module 01.\n")
    sys.exit(1)
print("Environment ready. Start with prerequisites/01_typing_and_protocols/README.md\n")
