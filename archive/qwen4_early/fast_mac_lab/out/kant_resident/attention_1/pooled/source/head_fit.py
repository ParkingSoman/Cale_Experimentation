"""Rank attention heads on training contrasts, then express their writes in model coordinates."""

import numpy as np
from head_capture import ROOT, SITES
from head_probe import bank
from kant_metrics import SEED, discrimination, unit
from kant_pairs import KANT_AXES


def site_indices(site):
    if site == "span":
        return [0, 1, 2, 3]
    if site == "pair":
        return [0, 1]
    return [SITES.index(site)]


def pool(z, site):
    return z[:, site_indices(site)].mean(axis=1, dtype=np.float32)


def load(axis, split, site):
    if split not in ("train", "dev"):
        raise ValueError("Only training and development")
    n = 128 if split == "train" else 32
    x = np.empty((n, 2, 40, 4096), np.float32)
    seen = []
    for k in range(n // 32):
        with np.load(ROOT / f"{axis}_{split}_{k}.npz") as f:
            index = f["indices"]
            x[index] = pool(f["z"], site).reshape(32, 2, 40, 4096)
            seen.extend(index.tolist())
    if sorted(seen) != list(range(n)) or not np.isfinite(x).all():
        raise ValueError("Invalid capture")
    return x


def select(delta, heads, top):
    # Consecutive examples are opposite wordings of the same scenario.
    # Normalize each polarity inside each domain before combining them.
    raw = delta.reshape(-1, 16, 2, *delta.shape[1:])

    # A domain with no contrast contributes zero. A zero pooled fit is invalid.
    def norm(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    blocks = norm(norm(raw.mean(axis=1)).sum(axis=1))
    selected = []
    for idx, n in enumerate(heads):
        h = blocks[:, idx].reshape(len(blocks), n, -1)
        # Sum of off-diagonal inner products across independent training domains.
        score = (h.sum(axis=0) ** 2).sum(-1) - (h * h).sum((0, 2))
        ids = np.argsort(-score)[:top]
        selected.append(np.repeat(np.isin(np.arange(n), ids), h.shape[-1]))
    mask = np.stack(selected)
    return unit(blocks.sum(0) * mask), mask


def project(eng, z):
    import mlx.core as mx

    if z.shape[-2:] != (40, 4096):
        raise ValueError("Wrong head shape")
    out = np.empty((*z.shape[:-1], 2048), np.float32)
    for idx, (block, key, _) in enumerate(bank(eng)):
        layer = getattr(block, key)
        a = mx.array(np.ascontiguousarray(z[..., idx, :].reshape(-1, 4096))).astype(
            eng.dtype
        )
        out[..., idx, :] = np.asarray(layer(a).astype(mx.float32)).reshape(
            *z.shape[:-2], 2048
        )
    return out


def fit_heads(eng, axis, site, top):
    z = load(axis, "train", site)
    diffs = z[:, 0] - z[:, 1]
    heads = [n for _, _, n in bank(eng)]
    seed = SEED + KANT_AXES.index(axis)
    rng = np.random.default_rng(seed)
    vector, mask = select(diffs, heads, top)
    halves = [
        select(diffs.reshape(4, 32, 40, -1)[j::2].reshape(64, 40, -1), heads, top)[0]
        for j in range(2)
    ]
    flips = np.concatenate([rng.permutation([1, -1] * 8) for _ in range(4)]).repeat(2)
    shuffle, _ = select(diffs * flips[:, None, None].astype("f"), heads, top)
    random = unit(rng.standard_normal(vector.shape).astype("f") * mask)
    v, a, b, control, shuffled = unit(
        project(eng, np.stack([vector, *halves, random, shuffle]))
    )
    x = project(eng, z)
    del z, diffs
    center = x.mean((0, 1))
    scores = np.einsum("nsld,ld->nsl", x - center, v)
    scale = np.abs((scores[:, 0] - scores[:, 1]).mean(0))
    if not np.all(scale > 0):
        raise ArithmeticError("No measurable contrast")
    data = dict(
        v=v,
        random=control,
        shuffle=shuffled,
        mask=mask,
        scale=scale,
        center=center,
        sd=np.maximum(scores.std((0, 1)), 1e-7),
        cosine=(a * b).sum(-1).clip(-1, 1),
    )
    del x
    dev = project(eng, load(axis, "dev", site))
    return data, discrimination(data, dev)
