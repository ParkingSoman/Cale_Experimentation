"""Multi-turn Topia work under exact eight-slot streaming. Use unchanged original task IDs."""

import time
from unittest.mock import patch
import gauntlet
from demand import LAB, BASE, cold, counters
from evidence import trace, gscore
from runtime import save, load, sha
from pathlib import Path


def selected(tasks, start=0):
    for i, task in enumerate(tasks, start):
        if not hasattr(task, "task_id") or i in (4, 6):
            yield i, task


def stress():
    path = LAB / "work"
    e = cold(8)
    parents = gscore(BASE / "reference/gauntlet")
    start = time.monotonic()
    prior = sorted(gscore(path))
    # Preserve original numbering used by follow-ups and all sandbox verification.
    with patch.object(gauntlet, "enumerate", selected, create=True):
        gauntlet.milestones(e, path)
    rows = gscore(path)
    if len(rows) != 2:
        raise ValueError("Missing stress task")
    comparison = {}
    for k, r in rows.items():
        p = parents[k]
        name = "answers.json" if k.startswith("G4") else "plan.json"
        src = Path(p["artifact"]) / "work" / name
        dst = Path(r["artifact"]) / "work" / name
        comparison[k] = dict(
            parent=p["passed"],
            passed=r["passed"],
            same=trace(r) == trace(p),
            equal_file=src.is_file() and dst.is_file() and sha(src) == sha(dst),
            artifact=str(dst),
            tokens=sum(map(len, trace(r))),
            longest_prompt=max(
                len(s["prompt_ids"]) for t in r["turns"] for s in t["steps"]
            ),
        )
    save(
        path / "review.json",
        dict(
            comparison=comparison,
            previous=prior,
            stats=e.stats(),
            counters=counters(e),
            elapsed=time.monotonic() - start,
        ),
    )
    print("stream stress", load(path / "review.json"), flush=True)
