"""Failure analysis on development prompts alone. Never query the sealed split here."""

import numpy as np

import probes as p
from measure import evaluate, save, summary
from neuron import instrument
from race import masks, mxmask, paired


def diagnose(model, tok, out, stats, sel):
    key = sel["candidate"].split("_")[0]
    mask = masks(stats, key, sel["fraction"])
    path = out / "diagnosis"
    cases = p.sample("dev", 16)
    cases += [c for c in p.rows("dev") if c.group == "paraphrase"][:16]
    report = {}
    pairs = {}
    for tag, force, cs in [
        ("alternate", False, cases),
        ("prefix", True, [r for r in p.rows("dev") if r.group == "recall"]),
        ("illustration", False, p.DEMO),
    ]:
        raw = evaluate(model, tok, cs, path / (tag + "_parent.json"), force)
        with instrument(model, mask=mxmask(mask)):
            cut = evaluate(model, tok, cs, path / (tag + "_cut.json"), force)
        pairs[tag] = paired(raw, cut)
        print(tag, "parent", summary(raw), "cut", summary(cut))
    # Intrinsic/causal overlap at fixed budget. No selection on overlap.
    intrinsic = masks(stats, "x1", sel["fraction"])
    causal = masks(stats, "x2", sel["fraction"])
    observed = int(np.count_nonzero(intrinsic & causal))
    expected = float(intrinsic.sum() * causal.sum() / causal.size)
    report.update(
        comparisons=pairs,
        overlap=observed,
        random_expected=expected,
        candidate=sel["candidate"],
    )
    save(path / "diagnosis.json", report)
    # A small *discovery-only* localization test. It uses the fact being edited,
    # so cannot establish generalization and cannot enter the selection process.
    from localization import localize

    localize(model, tok, out)
    from localization import foil_test

    foil_test(model, tok, out)
    from audit import challenge_run

    challenge_run(model, tok, out, stats, sel)
    from demo import demo

    demo(out.name, rehearse=True, loaded=(model, tok))
