"""One process per parent. Discovery and selection per size, with locked transfer."""

import argparse
import hashlib
import json
from importlib.metadata import version

import probes as p
from discover import discovery, run
from fetch import ROOT
from measure import BATCH, CAP, evaluate, load, save, summary
from neuron import parity
from race import load_scores, screen


def manifest(size):
    return dict(
        model=json.loads((ROOT / "weights" / size / "snapshot.json").read_text()),
        code={
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in ROOT.glob("*.py")
        },
        seed=p.SEED,
        system=p.SYSTEM,
        cap=CAP,
        batch=BATCH,
        versions={
            k: version(k) for k in ["mlx", "mlx-lm", "transformers", "numpy", "scipy"]
        },
        signatures={
            s: p.signature(p.rows(s)) for s in ("train", "dev", "test", "audit")
        },
    )


def experiment(size, ancestor=None):
    out = ROOT / "out" / size
    pin = manifest(size)
    save(out / "protocol.json", pin)
    model, tok = load(size)
    print("Sanity", parity(model, tok, [c.question for c in p.DEMO]))
    for key, cases in [("illustration", p.DEMO), ("qualify", p.sample("train", 24))]:
        parent = evaluate(model, tok, cases, out / (key + ".json"))
        print(key, summary(parent))
    if not (out / "scores.npz").exists():
        run(model, tok, out)
    if json.loads((out / "discovery.json").read_text())["signature"] != p.signature(
        discovery()
    ):
        raise ValueError("Stale ranking")
    stats = load_scores(out)
    selected = screen(model, tok, out, stats, ancestor)
    print("Screen", selected["candidate"], selected["qualifies"])
    if selected["qualifies"]:
        from compact import sweep

        sweep(model, tok, out, stats, selected)
    else:
        from diagnostics import diagnose

        diagnose(model, tok, out, stats, selected)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("size", choices=["1", "3"])
    a = ap.parse_args()
    ancestor = (
        json.loads((ROOT / "out/1/selection.json").read_text())
        if a.size == "3"
        else None
    )
    experiment(a.size, ancestor)
