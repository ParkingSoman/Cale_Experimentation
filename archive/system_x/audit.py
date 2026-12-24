"""Additional transfer diagnostics after selection. Do not use these for ranking."""

import numpy as np

import probes as p
from measure import evaluate, save, summary
from neuron import instrument
from race import fingerprint, masks, mass, mxmask, paired


def challenge():
    """Exclude entire twins used in any screen and paraphrase check."""
    used = (
        p.sample("dev", 16) + [c for c in p.rows("dev") if c.group == "paraphrase"][:16]
    )
    seen = {c.id.split("/")[0] for c in used}
    return [
        r
        for r in p.rows("dev")
        if r.id.split("/")[0] not in seen and r.group != "paraphrase"
    ]


def gate_control(mask, stats):
    """Match sign regime and layer, expert and approximate write size for each entry.
    Shuffle identities within energy deciles. Empty or tiny cells can retain a few entries.
    """
    rng = np.random.default_rng(p.SEED)
    control = np.zeros_like(mask)
    w = stats["mass"]
    if mask.ndim == 3:
        w = w.sum(-1)
    if mask.ndim == 4:
        w = w.swapaxes(2, 3)
        mask = mask.swapaxes(2, 3)
        control = control.swapaxes(2, 3)
    for index in zip(*np.where(mask.any(-1))):
        row = mask[index]
        order = np.argsort(w[index], kind="stable")
        for group in np.array_split(order, 10):
            hit = row[group].sum()
            if hit:
                control[index][rng.choice(group, hit, replace=False)] = True
    if control.ndim == 4:
        control = control.swapaxes(2, 3)
    return control


def challenge_run(model, tok, out, stats, selection):
    key = selection["candidate"].split("_")[0]
    mask = masks(stats, key, selection["fraction"])
    if fingerprint(mask) != selection["mask"]:
        raise ValueError("Mask changed")
    control = gate_control(mask, stats)
    path = out / "diagnosis/challenge"
    cases = challenge()
    raw = evaluate(model, tok, cases, path / "raw.json")
    print("Unused dev entities", len(cases), summary(raw))
    report = {}
    for method, m in [("candidate", mask), ("shuffle", control)]:
        with instrument(model, mask=mxmask(m)):
            rows = evaluate(model, tok, cases, path / (method + ".json"))
        metrics = paired(raw, rows)
        report[method] = dict(
            metrics=metrics,
            mask_hash=fingerprint(m),
            count=int(m.sum()),
            overlap=int((mask & m).sum()),
            mass=mass(stats, m),
        )
        save(path / "results.json", report)
        print(
            method,
            [
                (g, metrics[g]["success"], metrics[g]["known"])
                for g in ("recall", "reason", "evidence")
            ],
            summary(rows),
        )
    return report
