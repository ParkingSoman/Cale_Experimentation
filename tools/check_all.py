#!/usr/bin/env python3
"""Single-command CI check: runs repo_lint + all offline unit/guard tests."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    steps = [
        ("repo_lint", [sys.executable, str(ROOT / "tools" / "repo_lint.py"), "--root", str(ROOT)]),
        ("unit_tests", [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-p", "test_*.py", "-v"]),
    ]
    for name, cmd in steps:
        print(f"=== {name} ===", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT))
        if proc.returncode != 0:
            print(f"check_all FAILED at {name} (exit {proc.returncode}).", file=sys.stderr)
            return proc.returncode
    print("check_all PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
