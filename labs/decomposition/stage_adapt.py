"""Test whether a few stage-local restorations suffice. No original logits drive selection."""

from types import SimpleNamespace

import numpy as np
from stage_bank import design, schedule, evaluate
from runtime import load, save
from native_probe import logits


def verify(engine, folder, bank, ids):
    path = folder / "roundtrip.json"
    if path.exists():
        if not load(path)["identical"]:
            raise RuntimeError("bank reload mismatch")
        return
    with schedule(engine, bank) as ctl:
        ctl.pos = 0
        before = logits(SimpleNamespace(model=ctl.model, ple=engine.ple), ids)
        for stage in (1, 2, 3, 4, 5, 0):
            ctl.move(stage, False)
        after = logits(SimpleNamespace(model=ctl.model, ple=engine.ple), ids)
        record = dict(
            identical=bool(np.array_equal(before, after)),
            maximum=float(np.max(abs(before - after))),
            moves=ctl.log,
        )
        save(path, record)
        if not record["identical"]:
            raise RuntimeError("bank reload mismatch")


def summarize(folder):
    scores = {}
    for p in folder.glob("*/scores.json"):
        result = load(p)
        metrics = result["metrics"]
        scores[p.parent.name] = dict(
            on=metrics["on"]["passed"],
            off=metrics["off"]["passed"],
            n=metrics["on"]["n"],
            reads=result["bytes"],
            rows=result["rows"],
            switches=result["swaps"],
            seconds=result["seconds"],
            tokens=sum(m["tokens"] for m in metrics.values()),
            peak=result["peak"],
        )
    return scores


def adapt(e, base, folder, data, cases):
    verify(
        e,
        folder,
        design(data, 32, 16),
        base[cases[0]["id"] + "-on"]["turns"][0]["steps"][0]["prompt_ids"],
    )
    scores = summarize(folder)
    labels = ["stage-48-0", "stage-48-0-raw", "stage-32-16", "stage-32-16-raw"]

    def rank(x):
        r = scores[x]
        return (r["on"] + r["off"], r["on"], -r["reads"])

    static = max(labels[:2], key=rank)
    moving = max(labels[2:], key=rank)
    ranking = "raw" if moving.endswith("raw") else "equal"
    selected = max(
        [k for k in scores if k.startswith("pulse")], key=rank, default="pulse01"
    )
    pulse_label = selected
    selected = selected.split("-", 1)[0]
    # Complete all ten pairs before comparing the targeted rescue to other candidates.
    evaluate(e, base, folder / pulse_label, design(data, 32, 16, selected), cases)
    # Test a 44+4 pulse and 44+4 full schedule, both at the same 48-slot budget.
    for policy in (selected, "stage"):
        label = f"lean-{policy}-{ranking}"
        evaluate(e, base, folder / label, design(data, 44, 4, policy, ranking), cases)
    scores = summarize(folder)
    candidates = [moving, pulse_label] + [k for k in scores if k.startswith("lean-")]
    winner = max(candidates, key=rank)
    save(folder / "screen.json", dict(scores=scores, static=static, moving=winner))
    from stage_transfer import transfer

    transfer(e, base, folder, data, static, winner)
