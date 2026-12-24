"""Locked verification in a fresh process. Never run unless both development gates pass."""

import json

import numpy as np

import probes as p
from compact import WIDTHS, collect, compact
from fetch import ROOT
from measure import count, evaluate, load, save, summary
from neuron import instrument, parity
from race import (
    CONTROLS,
    criterion,
    fingerprint,
    load_scores,
    masks,
    mxmask,
    paired,
    passes,
)


def read(path):
    return json.loads(path.read_text())


def ready():
    freezes = []
    for size in ("1", "3"):
        out = ROOT / "out" / size
        sel = read(out / "selection.json")
        if not sel["qualifies"]:
            raise ValueError(f"{size}B failed discovery screen. Test remains sealed.")
        if (out / "sealed").exists():
            raise ValueError(f"{size}B already attempted")
        best = read(out / "compression/freeze.json")
        if best["width"] not in WIDTHS or not best["qualified"]:
            raise ValueError("No validated width")
        if read(out / "protocol.json")["signatures"]["test"] != p.signature(
            p.rows("test")
        ):
            raise ValueError("Test changed")
        freezes.append((sel["candidate"], sel["fraction"], best["width"], best["mode"]))
    if len(set(freezes)) != 1:
        raise ValueError("Replication must use the frozen discovery method and width")
    return freezes[0]


def control_stats(stats, key):
    # Keep largest importance values. Do not favor dropped channels on any control.
    cloned = stats.copy()
    if key == "random":
        v = np.random.default_rng(p.SEED).random(stats["x2"].shape)
    elif key == "reversed":
        v = stats["x2"]
    elif key == "magnitude":
        v = stats["magnitude"]
    elif key == "frequency":
        v = stats["sign_counts"][..., :2].sum(-1)
    else:
        raise ValueError(key)
    cloned.update(whole=v[None], magnitude=np.zeros_like(v))
    return cloned


def verify(size, freeze):
    key, fraction, width, mode = freeze
    out = ROOT / "out" / size
    stats = load_scores(out)
    mask = masks(stats, key.split("_")[0], fraction)
    if fingerprint(mask) != read(out / "selection.json")["mask"]:
        raise ValueError("Changed mask")
    model, tok = load(size)
    parity(model, tok, [c.question for c in p.DEMO])
    path = out / "sealed"
    path.mkdir(exist_ok=False)
    cases = p.rows("test")
    raw = evaluate(model, tok, cases, path / "raw.json")
    ref = evaluate(model, tok, cases, path / "raw_prefix.json", True)
    report = {}
    for method in ("candidate", *CONTROLS):
        stat = stats if method == "candidate" else control_stats(stats, method)
        excluded = mask if method == "candidate" else np.zeros(stats["x2"].shape, bool)
        cal = None if mode == "slice" else collect(model, tok, excluded)
        with compact(model, stat, excluded, width, mode, cal) as (sub, kept):
            stored = count(model)
            # Size comparison includes any surviving runtime gate metadata.
            metadata = 0 if not sub.any() else (sub.size + 7) // 8
            if stored != read(out / "compression/freeze.json")["params"]:
                raise AssertionError("Size mismatch")
            with instrument(model, mask=mxmask(sub)):
                live = evaluate(model, tok, cases, path / f"{method}.json")
                d = paired(raw, live)
                report[method] = d
                if method == "candidate":
                    prefix = paired(
                        ref, evaluate(model, tok, cases, path / "prefix.json", True)
                    )
                    audit = summary(
                        evaluate(model, tok, p.audit(), path / "binding.json")
                    )
                    size_info = dict(model_parameters=stored, extra_mask_bytes=metadata)
    d = report["candidate"]
    comparison = all(criterion(d) > criterion(report[c]) for c in CONTROLS)
    protected = [x for x in d["reason"]["lost"] if x.startswith("turn")]
    ok = (
        passes(d, final=True)
        and comparison
        and not protected
        and d["paraphrase"]["success"] >= 0.9 * max(1, d["paraphrase"]["known"])
        and prefix["recall"]["success"] >= 0.9 * max(1, prefix["recall"]["known"])
        and size_info["model_parameters"] * 2 + size_info["extra_mask_bytes"]
        < count(model) * 2
    )
    decision = {"pass": bool(ok), "beats_controls": comparison, **size_info}
    save(
        out / "sealed.json",
        dict(
            decision=decision,
            metrics=report,
            prefix=prefix,
            binding=audit,
            freeze=freeze,
        ),
    )
    return decision


if __name__ == "__main__":
    freeze = ready()
    results = [verify(size, freeze) for size in ("1", "3")]
    print("Replicated:", all(d["pass"] for d in results))
