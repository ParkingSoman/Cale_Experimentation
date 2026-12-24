"""Reproduce the extra diagnostics on an existing screen without retuning."""

import json
import sys

import numpy as np

import probes as p
from audit import challenge_run
from demo import demo
from fetch import ROOT
from localization import foil_test
from measure import count, evaluate, load, save, summary
from race import load_scores, paired


def structural_control(model, tok, out, stats):
    """Engineering negative control only. Do not claim a core from unpurified slicing."""
    from compact import compact

    width = 224
    empty = np.zeros(stats["x2"].shape, dtype=bool)
    path = out / "structure_check"
    cs = p.sample("dev", 16)
    raw = evaluate(model, tok, cs, path / "raw.json")
    before = count(model)
    with compact(model, stats, empty, width) as (sub, _):
        after = count(model)
        result = evaluate(model, tok, cs, path / "thin.json")
    assert before == count(model) and after < before
    print("Unpurified width-only negative control", before, after, summary(result))
    save(
        path / "comparison.json",
        dict(parent=before, thin=after, width=width, metrics=paired(raw, result)),
    )


if __name__ == "__main__":
    size = sys.argv[1]
    out = ROOT / "out" / size
    selection = json.loads((out / "selection.json").read_text())
    stats = load_scores(out)
    model, tok = load(size)
    if not (out / "diagnosis/foils.json").exists():
        foil_test(model, tok, out)
    if not (out / "diagnosis/challenge/results.json").exists():
        challenge_run(model, tok, out, stats, selection)
    demo(size, rehearse=True, loaded=(model, tok))
    if size == "1":
        demo(size, rehearse=True, localized="twin:sci:Neon", loaded=(model, tok))
        structural_control(model, tok, out, stats)
