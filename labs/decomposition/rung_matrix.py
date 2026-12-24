"""Single-worker, resumable development matrix. Every result is a real Topia task."""

import argparse
from pathlib import Path
import subprocess
import sys
import json
from rung_math import HOME, RULES

HERE = Path(__file__).resolve().parent


def matrix():
    for cut in (50, 25, 75, 87.5, 96.875):
        for arm in ("direct", "delete", "sibling", "shuffled"):
            if arm == "shuffled" and cut > 50:
                continue
            for rule in RULES:
                yield (
                    f"{cut}-{rule}-{arm}",
                    ["rung_run.py", str(cut), rule, arm, "work"],
                )
        if cut in (25, 50):
            yield f"{cut}-recursive", ["rung_control.py", str(cut)]
    for mode in ("no-ple", "vocab", "cold"):
        yield f"96.875-blind-direct/{mode}", ["rung_cold.py", mode]


def reviewed(rows):
    # Summarize evidence without ranking by similarity or silently proposing a new method.
    sets = []
    for j in range(0, len(rows), 5):
        group = rows[j : j + 5]
        sets.append(
            dict(
                cases=[r["label"] for r in group],
                initial_failures=[
                    r["label"]
                    for r in group
                    if not r["result"]["turns"][0]["artifact_pass"]
                ],
                solved_after_revision=[
                    r["label"] for r in group if r["result"]["final"]
                ],
                loops=[
                    r["label"]
                    for r in group
                    if any(
                        t["close"] in ("cycle", "exchange_cycle")
                        for t in r["result"]["turns"]
                    )
                ],
                successful_execution_without_solution=[
                    r["label"]
                    for r in group
                    if not r["result"]["final"]
                    and any(t["successful_calls"] for t in r["result"]["turns"])
                ],
            )
        )
    return sets


def run(tasks, limit):
    results = []
    done = 0
    for label, cmd in matrix():
        dest = HOME / "runs" / label
        where = dest / "long/seed73"
        if (
            label.endswith("/cold")
            and not (dest.parent / "checkpoint/manifest.json").exists()
        ):
            print("Requires standalone export", label)
            continue
        missing = [i for i in tasks if not (where / f"G{i}.metrics.json").is_file()]
        if missing and done < limit:
            print("Running", label, missing, flush=True)
            subprocess.run(
                [sys.executable, "-Bu", *cmd, "--tasks", *map(str, missing)],
                cwd=HERE,
                check=True,
            )
            done += 1
        for i in tasks:
            p = where / f"G{i}.metrics.json"
            if p.is_file():
                results.append(
                    dict(label=f"{label}/G{i}", result=json.loads(p.read_text()))
                )
    summary = dict(
        finished=len(results),
        expected=len(list(matrix())) * len(tasks),
        groups=reviewed(results),
        rows=results,
    )
    out = HOME / ("development-" + "-".join(map(str, tasks)) + ".json")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(out)
    print(
        summary["finished"],
        "of",
        summary["expected"],
        "development task runs recorded",
        out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--tasks", type=int, choices=range(1, 7), nargs="+", default=[4, 6, 5, 3, 2, 1]
    )
    p.add_argument(
        "--models",
        type=int,
        default=5,
        help="Number of missing models to run. Use 0 for read-only collection.",
    )
    a = p.parse_args()
    run(a.tasks, a.models)
