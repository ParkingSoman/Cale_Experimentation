"""Fold complete, balanced blocks before normalization. No answer logits enter the fit."""

import json
from pathlib import Path
import numpy as np
from judgment_cases import AXES, build
from judgment_capture import ROOT, CHUNK, digest, lock
from kant_metrics import SEED, unit, auc

KINDS = ("residual", "attention")


def read_chunks(axis, split):
    path = ROOT / axis / split
    pairs = build(axis, split)
    hashes = json.loads((path / "complete.json").read_text())
    for start in range(0, len(pairs), CHUNK):
        file = path / f"{start:04}.npz"
        if digest(file) != hashes[file.name]:
            raise ValueError("Altered capture")
        with np.load(file, allow_pickle=False) as f:
            yield start, f["m"].reshape(-1, 2), f["x"].reshape(-1, 2, 2, 3, 40, 2048)


def balanced(blocks):
    # Uniformly weight domains and grammatical families, also for split-half diagnostics.
    return unit(unit(blocks.mean(axis=2)).mean(axis=(0, 1)))


def train(axis):
    blocks = []
    center = 0
    scale = 0
    for _, _, raw in read_chunks(axis, "train"):
        x = raw[:, :, :, 1:].astype("f")
        center += x.mean(axis=(0, 1))
        scale += np.linalg.norm(x, axis=-1).mean(axis=(0, 1))
        # Each group includes the two question polarities twice. The mean is
        # (h00-h01-h10+h11)/2 averaged across those question polarities.
        blocks.append((x[:, 0] - x[:, 1]).reshape(-1, 4, 2, 2, 40, 2048).mean(axis=1))
    center /= len(blocks)
    scale /= len(blocks)
    grid = np.concatenate(blocks).reshape(4, 8, 4, 2, 2, 40, 2048)
    rng = np.random.default_rng(SEED + AXES.index(axis))
    v = balanced(grid)
    signs = np.stack([rng.permutation([1, -1, 1, -1]) for _ in range(32)]).reshape(
        4, 8, 4, 1, 1, 1, 1
    )
    shuffled = balanced(grid * signs)
    halves = [(grid[::2], grid[1::2]), (grid[:, ::2], grid[:, 1::2])]
    cosine = [(balanced(u) * balanced(w)).sum(-1) for u, w in halves]
    data = dict(
        v=v,
        center=center,
        scale=scale,
        shuffle=shuffled,
        random=unit(rng.normal(size=v.shape).astype("f")),
        domain_cos=cosine[0],
        family_cos=cosine[1],
    )
    # Standardize only with extraction statistics.
    proj = []
    for _, _, raw in read_chunks(axis, "train"):
        proj.append(
            np.einsum("nsktld,ktld->nsktl", raw[:, :, :, 1:].astype("f") - center, v)
        )
    data["sd"] = np.maximum(np.concatenate(proj).std(axis=(0, 1)), 1e-7)
    return data


def accuracy(pairs, m):
    scores = np.asarray(m).reshape(-1, 2)
    hits = scores * np.array([p.polarity for p in pairs])[:, None] * [1, -1] > 0
    return dict(
        n=len(pairs),
        correct=int(hits.sum()),
        accuracy=float(hits.mean()),
        both=int(hits.all(1).sum()),
        pair_accuracy=float(hits.all(1).mean()),
    )


def analyze(axis, split, data):
    pairs = build(axis, split)
    margins = []
    projections = []
    for _, m, raw in read_chunks(axis, split):
        margins.append(m)
        projections.append(
            np.einsum(
                "nsktld,ktld->nsktl",
                raw[:, :, :, 1:].astype("f") - data["center"],
                data["v"],
            )
            / data["sd"]
        )
    m = np.concatenate(margins)
    z = np.concatenate(projections).mean(axis=-1)

    def stats(ix):
        sub = [pairs[i] for i in ix]
        result = accuracy(sub, m[ix])
        for k, kind in enumerate(KINDS):
            for j, site in enumerate(("evidence", "preanswer")):
                a = z[ix, :, k, j]
                result[kind + "_" + site] = auc(a[:, 0], a[:, 1])
        return result

    report = stats(list(range(len(pairs))))
    for key in ("family", "domain", "foil"):
        report[key] = {
            name: stats([i for i, p in enumerate(pairs) if getattr(p, key) == name])
            for name in sorted({getattr(p, key) for p in pairs})
        }
    lock(ROOT / axis / split / "baseline.json", report)
    return report


def fit(axis):
    base = ROOT / axis
    record = {
        "fit": digest(Path(__file__)),
        "capture": digest(ROOT / "capture.json"),
        "train": digest(base / "train" / "complete.json"),
        "dev": digest(base / "dev" / "complete.json"),
    }
    lock(base / "fit.json", record)
    path = base / "directions.npz"
    if not path.exists():
        d = train(axis)
        for k in ("v", "random", "shuffle"):
            np.testing.assert_allclose(np.linalg.norm(d[k], axis=-1), 1, atol=2e-5)
        tmp = base / "directions.tmp.npz"
        np.savez(tmp, **d)
        tmp.replace(path)
    lock(
        base / "vectors.json",
        dict(
            sha256=digest(path),
            order=[list(KINDS), ["evidence", "preanswer"], 40, 2048],
        ),
    )
    with np.load(path) as f:
        data = dict(f)
    for split in ("train", "dev"):
        r = analyze(axis, split, data)
        print(
            axis,
            split,
            {k: v for k, v in r.items() if not isinstance(v, dict)},
            flush=True,
        )
    return data


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:] or AXES:
        fit(name)
