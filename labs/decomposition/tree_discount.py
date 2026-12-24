"""Partial sensitivity analysis of the original selection. Only observed transfers are changed."""

from tree_global_audit import G, read
import json
import numpy as np


def inspect():
    with np.load(G / "masks.npz") as z:
        mask = z["tree"]
    score = np.stack([np.load(G / f"L{i}.npz")["score"] for i in range(40)])
    cutoff = float(score[mask].max())
    zero = discounted = crossed = 0
    example = {}
    for i in range(1, 40):
        if not mask[i].any():
            continue
        with np.load(G / f"edges{i}.npz") as r:
            src, beta = r["source"], r["beta"]
        with np.load(G / f"L{i}.npz") as r:
            raw = r["energy"] * r["residual"]
            cover = r["cover"]
        assert len(src) == mask[i].sum() and mask[i][tuple(src.T)].all()
        dead = src[(beta == 0).all(1)]
        idx = tuple(dead.T)
        zero += len(dead)
        discounted += int(np.sum(raw[idx] > score[i][idx]))
        crossed += int(np.sum(raw[idx] > cutoff))
        if i == 21:
            example = dict(
                before=float(raw[112, 71]),
                after=float(score[i, 112, 71]),
                coverage=float(cover[112, 71]),
                beta=beta[(src == [112, 71]).all(1)].tolist(),
            )
        score[i][idx] = raw[idx]
    ids = np.argsort(score.ravel(), kind="stable")[: mask.sum()]
    results = dict(
        cut=int(mask.sum()),
        outside_zero=int(mask[1:].sum()),
        zero=zero,
        discounted=discounted,
        crossed=crossed,
        replacements=int((~mask.ravel()[ids]).sum()),
        threshold=cutoff,
        example=example,
        mask=read(G / "selection.json")["sha"],
    )
    print(results)
    (G / "discount.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    inspect()
