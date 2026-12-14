#!/usr/bin/env python3
"""Context budget and archive-link hygiene gate for active Cale config files."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
LIMITS = {
    "GEMINI.md": 30,
    "WORKFLOW.md": 50,
    "CURRENT_FOCUS.md": 40,
}
FORBIDDEN_SUBSTR = "archive/"


def main() -> int:
    errors: list[str] = []
    total_lines = 0
    for rel_path, max_lines in LIMITS.items():
        path = ROOT / rel_path
        if not path.is_file():
            errors.append(f"MISSING: {rel_path}")
            continue
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        count = len(lines)
        total_lines += count
        has_forbidden = FORBIDDEN_SUBSTR in text
        status = "OK" if (count <= max_lines and not has_forbidden) else "FAIL"
        print(f"{status:4s} {rel_path:18s} {count:3d}/{max_lines:3d} lines  forbidden({FORBIDDEN_SUBSTR!r})={has_forbidden}")
        if count > max_lines:
            errors.append(f"LINE_CAP: {rel_path} has {count} lines (limit {max_lines})")
        if has_forbidden:
            errors.append(f"FORBIDDEN_REF: {rel_path} contains literal {FORBIDDEN_SUBSTR!r}")

    print(f"TOTAL active config lines: {total_lines} (budget sum: {sum(LIMITS.values())})")
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("PASS: All active config files within context budget and clean of archive links.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
