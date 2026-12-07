"""Mechanical verification harness for kernelfuzz (ruff, mypy, CPU pytest)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CHECKS: list[tuple[str, list[str]]] = [
    ("ruff check", [sys.executable, "-m", "ruff", "check", "."]),
    ("ruff format", [sys.executable, "-m", "ruff", "format", "--check", "."]),
    ("mypy", [sys.executable, "-m", "mypy", "src", "tests", "scripts"]),
    ("pytest (cpu)", [sys.executable, "-m", "pytest", "-m", "not gpu"]),
]


def main() -> int:
    failed: list[str] = []
    for name, cmd in CHECKS:
        print(f"==> {name}: {' '.join(cmd)}", flush=True)
        result = subprocess.run(cmd, cwd=ROOT, check=False)
        if result.returncode != 0:
            failed.append(name)

    if failed:
        print(f"\ndoctor FAILED: {', '.join(failed)}", file=sys.stderr)
        return 1

    print("\ndoctor PASSED: all checks green.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
