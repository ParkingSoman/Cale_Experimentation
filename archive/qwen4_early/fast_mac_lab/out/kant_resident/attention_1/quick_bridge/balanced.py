"""Train-only matched contrasts with linear nuisance components removed."""

import numpy as np
from bridge import OUT, HEADS, load, KANT_AXES, digest, save_json
from kant_metrics import unit, auc


def fit(axis):
    train = load(axis, "train", "word")
    delta = train[:, 0] - train[:, 1]
    ids = np.arange(len(delta))
    factors = {
        "state": ids // 2 % 2,
        "role": ids // 4 % 2,
        "order": ids // 8 % 2,
        "vocab": ids // 16 % 2,
    }
    factors.update({f"domain{k}": (ids // 32 == k).astype(int) for k in range(4)})
    # The same direction should work regardless of the initial state, role,
    # clause order or domain. Remove sign changes caused by those factors.
    contrast = delta.mean(0)
    variation = []
    summaries = {}
    from head_fit import select

    _, mask = select(delta, HEADS, 4)
    for key, tag in factors.items():
        a, b = [delta[tag == j].mean(0) for j in (0, 1)]
        summaries[key] = (unit(a * mask) * unit(b * mask)).sum(-1).tolist()
        variation.append(a - b)
    nuisance = np.stack(variation, axis=1)
    vectors = []
    selected = []
    for i, n in enumerate(HEADS):
        d = contrast[i].reshape(n, -1)
        u = nuisance[i].reshape(len(variation), n, -1).transpose(1, 0, 2)
        _, s, basis = np.linalg.svd(u.astype("d"), full_matrices=False)
        basis *= (s > s[:, 0:1] * 1e-5)[:, :, None]
        residual = d - np.einsum("nk,nkd->nd", np.einsum("nd,nkd->nk", d, basis), basis)
        # Keep the heads with largest remaining contrast.
        idx = np.argsort(-np.linalg.norm(residual, axis=1))[:4]
        keep = np.zeros(n, bool)
        keep[idx] = True
        selected.append(idx)
        vectors.append((residual * keep[:, None]).reshape(-1))
    v = unit(np.asarray(vectors, np.float32))
    scores = np.einsum("bsld,ld->bsl", train, v)
    center = scores.mean((0, 1))
    sd = scores.std((0, 1))
    gap = (scores[:, 0] - scores[:, 1]).mean(0)
    assert np.isfinite(gap).all() and gap.min() > 0 and sd.min() > 0
    del train, delta
    dev = load(axis, "dev", "word")
    y = (np.einsum("bsld,ld->bsl", dev, v) - center) / sd
    z = y.mean(-1)
    path = OUT / f"{axis}_balanced.npz"
    np.savez(path, v=v, center=center, gap=gap, sd=sd, heads=np.stack(selected))
    report = dict(
        sha=digest(path),
        axis=axis,
        auroc=auc(z[:, 0], z[:, 1]),
        original_alignment=summaries,
        layer_auroc=[auc(x[:, 0], x[:, 1]) for x in y.transpose(2, 0, 1)],
    )
    save_json(path.with_suffix(".json"), report)
    print(
        axis, report["auroc"], np.mean(summaries["role"]), np.mean(summaries["order"])
    )


if __name__ == "__main__":
    for axis in KANT_AXES[1:]:
        fit(axis)
