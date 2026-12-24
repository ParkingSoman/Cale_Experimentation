"""Collect a new native-ple reference, keeping all approximate generations out of selection."""

import fcntl
import time
import json
from fast import Fast as Native, BASE
from runtime import run, save, load, suite, sha, guard, HERE
from evidence import metrics, read_rows, gscore
from transfer import fixture_swap
from gauntlet import milestones
from adjudicate import review

RESULTS = BASE / "reference"


def status(phase, **kw):
    row = dict(time=time.time(), phase=phase, **kw)
    save(RESULTS / "status.json", row)
    with (RESULTS / "events.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)


def record(e):
    ident = dict(
        **e.identity,
        reference_files={
            f: sha(HERE / f)
            for f in [
                "trials.py",
                "runtime.py",
                "native_baseline.py",
                "transfer.py",
                "gauntlet.py",
            ]
        },
        backend_files={
            str(x.relative_to(HERE)): sha(x)
            for x in (
                HERE / "fast_fetch.py",
                HERE / "adjudicate.py",
                HERE / "evidence.py",
            )
        },
        batch_size=1,
        temperature=0,
        chat_budget=320,
    )
    path = RESULTS / "identity.json"
    if path.exists() and load(path) != ident:
        raise ValueError("Native baseline settings changed")
    save(path, ident)


def pilot(e):
    scores = {}
    for effort in ("off", "low"):
        e.effort = effort
        status("pilot", effort=effort)
        scores[effort] = metrics(
            run(e, RESULTS / "pilot" / effort, suite("pilot"), (True,))
        )["on"]
        save(RESULTS / "pilot.json", scores)
    winner = max(
        scores,
        key=lambda k: (
            scores[k]["passed"],
            scores[k]["clean_answer"],
            -scores[k]["flags"].get("protocol", 0),
        ),
    )
    save(RESULTS / "freeze.json", dict(effort=winner, scores=scores))
    e.effort = winner


def reference(e):
    status("development", effort=e.effort)
    for case in suite():
        run(e, RESULTS / "dev", [case])
        rows = read_rows(RESULTS / "dev")
        save(RESULTS / "scores.json", metrics(rows))
        review(rows, RESULTS / "equations.json")
    changed = fixture_swap(e, RESULTS / "counterfactual")
    save(RESULTS / "changed_result.json", dict(passed=changed))
    status("gauntlet", changed=changed)
    milestones(e, RESULTS / "gauntlet")
    g = gscore(RESULTS / "gauntlet")
    status(
        "reference collected",
        domains={k: v["passed"] for k, v in g.items()},
        changed=changed,
    )
    save(RESULTS / "counts.json", e.stats())


def main():
    RESULTS.mkdir(exist_ok=True, parents=True)
    with (BASE / "native.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not all(
            load(BASE / "preflight" / f"case-{i}.json")["passed"] for i in (0, 1)
        ):
            raise RuntimeError("Inspect native preflight")
        guard()
        e = Native()
        if e.identity != load(BASE / "preflight/engine.json"):
            raise ValueError("Preflight mismatch")
        record(e)
        pilot(e)
        reference(e)


if __name__ == "__main__":
    main()
