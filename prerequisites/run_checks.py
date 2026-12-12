"""Show your progress through the prerequisites.

python prerequisites/run_checks.py               # all modules, your exercises
python prerequisites/run_checks.py 06            # one module (prefix match)
python prerequisites/run_checks.py --verbose     # print every check
python prerequisites/run_checks.py --solutions   # run checks against the solutions
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _runner import GREEN, RED, RESET, YELLOW, report, run_checks

ROOT = Path(__file__).resolve().parent


def module_dirs(prefix: str = "") -> list[Path]:
    return sorted(
        d
        for d in ROOT.iterdir()
        if d.is_dir()
        and d.name[:2].isdigit()
        and d.name.startswith(prefix)
        and (d / "checks.py").exists()
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("module", nargs="?", default="", help="module number prefix, e.g. 06")
    ap.add_argument("--solutions", action="store_true")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()

    target = "solutions.py" if args.solutions else "exercises.py"
    total_pass = total = 0
    print(f"\nPrerequisites progress ({target})\n")
    for d in module_dirs(args.module):
        results = run_checks(d / target)
        passed = sum(r.status == "pass" for r in results)
        todo = sum(r.status == "todo" for r in results)
        total_pass += passed
        total += len(results)
        if passed == len(results):
            badge = f"{GREEN}done       {RESET}"
        elif todo == len(results):
            badge = f"{YELLOW}not started{RESET}"
        else:
            badge = f"{RED}in progress{RESET}"
        print(f"  {badge}  {passed:>2}/{len(results):<2}  {d.name}")
        if args.verbose or (args.module and passed != len(results)):
            report(results)
    print(f"\n  overall: {total_pass}/{total} checks passed\n")
    return 0 if total_pass == total else 1


if __name__ == "__main__":
    sys.exit(main())
