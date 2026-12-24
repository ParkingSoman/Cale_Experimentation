"""Score the work, revisions, and tool outcomes. No comparison of model tokens."""

from pathlib import Path
from collections import Counter
import time
from unittest.mock import patch
from tree_run import evaluate, OUT, load, save, CONFIG, sha, repeated
from tree_crosscheck import math_check, summit
from gauntlet import gauntlet


def independent(task, attempt, part, i):
    fn = {4: math_check, 6: summit}.get(i)
    if fn is None:
        return None
    try:
        f = "problems.json" if i == 4 else "summit_constraints.json"
        expected = task.setup_files[f]
        if (attempt / "original" / f).read_text() != expected:
            return dict(exact=False, error="Task data changed before independent check")
        return fn(attempt, part)
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
    ) as exc:
        return dict(exact=False, error=str(exc))


def trajectory(folder, seed, i):
    task = gauntlet.build_six_domain_gauntlet(seed)[i - 1]
    path = folder / f"seed{seed}" / task.task_id / "result.json"
    record = load(path)
    root = Path(record["artifact"])
    turns = []
    for j, t in enumerate(record["turns"]):
        steps = t["steps"]
        calls = t["calls"]
        verdict = t["verdict"]
        finishes = [s["stop_reason"] for s in steps]
        other = independent(task, root, "work" if j else "original", i)
        # A valid delivered solution survives even if the closing text was cut off.
        success = bool(verdict["passed"] and (other is None or other["exact"]))
        tokens = sum(len(s["gen_ids"]) for s in steps)
        failures = [k for k, c in enumerate(calls) if not c["ok"]]
        turns.append(
            dict(
                artifact_pass=success,
                independent=other,
                tool_count=len(calls),
                tools=dict(Counter(c["tool"] for c in calls)),
                successful_calls=sum(bool(c["ok"]) for c in calls),
                invalid_calls=sum(bool(c.get("invalid")) for c in calls),
                failed_then_succeeded=any(
                    any(c["ok"] for c in calls[k + 1 :]) for k in failures
                ),
                parser_errors=sum(bool(s["errors"]) for s in steps),
                close=finishes[-1] if finishes else t.get("error", "no steps"),
                stopped=bool(
                    set(finishes) & {"cap_hit", "time", "cycle", "exchange_cycle"}
                ),
                tokens=tokens,
                prefill_s=sum(s["prefill_s"] for s in steps),
                decode_s=sum(s["decode_s"] for s in steps),
                tools_s=sum(c.get("seconds", 0) for c in calls),
            )
        )
    return dict(
        task=task.task_id,
        receipt=sha(path),
        turns=turns,
        both=len(turns) == 2 and all(r["artifact_pass"] for r in turns),
        final=len(turns) == 2 and turns[-1]["artifact_pass"],
        tokens=sum(r["tokens"] for r in turns),
        inference_s=sum(r["prefill_s"] + r["decode_s"] for r in turns),
    )


def long_work(engine, dest, tasks=(4,), seed=73, cap=16384):
    engine.effort = "low"
    folder = dest / "long"

    # Give extra per-call headroom within the verified native context.
    def progress(ids):
        if len(ids) % 1024 == 0:
            print("generated in current step", len(ids), flush=True)
        return repeated(ids)

    with patch.dict(CONFIG, cap=cap), patch("tree_run.repeated", progress):
        for i in tasks:
            root = folder / f"seed{seed}"
            start = time.monotonic()
            exists = (
                root
                / gauntlet.build_six_domain_gauntlet(seed)[i - 1].task_id
                / "result.json"
            ).exists()
            evaluate(
                engine,
                str(folder.relative_to(OUT)),
                seed=seed,
                tasks=(i,),
                until=float("inf"),
            )
            row = trajectory(folder, seed, i)
            if not exists:
                row["wall_s"] = time.monotonic() - start
            target = root / f"G{i}.metrics.json"
            if not target.exists():
                save(target, row)
            print("work", i, row, flush=True)
    engine.effort = "off"


if __name__ == "__main__":
    from rung_math import HOME

    for label in ("parent", "single256"):
        rows = [trajectory(OUT / label, 73, i) for i in range(1, 7)]
        save(HOME / f"{label}-long.json", rows)
        print(label, [(r["task"], r["both"], r["tokens"]) for r in rows])
