"""Use training-only donor patches to measure where the selected heads have leverage."""

import json
import numpy as np
from head_capture import ROOT, locate
from head_groups import swaps
from head_search import screen
from kant_capture import (
    HERE,
    OUT,
    digest,
    inputs,
    check_identity,
    open_teacher,
    save_json,
)
from kant_pairs import KANT_AXES, build
from kant_metrics import SEED


def training_pairs(eng, axis):
    ps = [p for p in build("train", 1) if p.axis == axis]
    indices = []
    for i in range(4):
        # Preserve question pairs. Require alignment to avoid swapping unrelated positions.
        for j in range(8):
            idx = 32 * i + 4 * ((i * 3 + j) % 8) + 2 * (i % 2)
            rows = inputs(eng, ps[idx : idx + 2])
            if all(len(rows[k][0]) == len(rows[k + 1][0]) for k in [0, 2]):
                indices.extend([idx, idx + 1])
                break
    if len(indices) != 8:
        raise ValueError("Need all training domains")
    return indices, [ps[j] for j in indices]


def profile(metrics):
    # Amplitudes stay positive throughout. A 10% floor keeps all 40 layers active.
    gain = np.array(
        [max(metrics[str(i)]["mean_shift"], 0) for i in range(4)], np.float32
    )
    if gain.max() <= 0:
        return None
    return np.repeat(0.1 + 0.9 * gain / gain.max(), 10)


def main():
    eng = open_teacher()
    check_identity(eng)
    root = ROOT / "causal"
    root.mkdir(exist_ok=True)
    cfg = dict(
        checkpoint=digest(OUT / "checkpoint.json"),
        seed=SEED,
        code={
            p: digest(HERE / p)
            for p in (
                "head_groups.py",
                "head_search.py",
                "head_capture.py",
                "head_probe.py",
                "causal_heads.py",
            )
        },
    )
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("Changed code")
    save_json(path, cfg)
    for axis in KANT_AXES:
        name = f"{axis}_word_4"
        prior = ROOT / "sparse" / f"{name}.npz"
        data = dict(np.load(prior))
        meta = json.loads(prior.with_suffix(".json").read_text())
        indices, ps = training_pairs(eng, axis)
        arm = {
            str(i): data["mask"] & ((np.arange(40) // 10 == i)[:, None])
            for i in range(4)
        }
        f = root / f"{name}_bands.json"
        if not f.exists():
            result = swaps(eng, ps, arm)
            save_json(f, dict(indices=indices, source=digest(prior), **result))
        result = json.loads(f.read_text())
        print(axis, result["metrics"], flush=True)
        gain = profile(result["metrics"])
        if gain is None:
            continue
        data["scale"] *= gain
        dest = root / f"{name}.npz"
        if not dest.exists():
            np.savez(dest, **data)
        save_json(root / f"{name}.json", meta)
        dev = [p for p in build("dev", 1) if p.axis == axis]
        rows, sites = locate(eng, dev)
        for strength in [1.0, 1.75, 2.5]:
            pilot = root / f"{name}_pilot_{strength}.json"
            if pilot.exists():
                continue
            print(axis, strength, flush=True)
            report = screen(
                eng, dev, rows, np.asarray(sites)[:, 0], data, strength, meta["auroc"]
            )
            save_json(
                pilot,
                dict(
                    candidate=digest(dest),
                    axis=axis,
                    site="word",
                    strength=strength,
                    auroc=meta["auroc"],
                    **report,
                ),
            )


if __name__ == "__main__":
    main()
