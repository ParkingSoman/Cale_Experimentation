"""Counterfactual marginal cost of one channel with all siblings available."""

import mlx.core as mx
import tree_metal as m


def leave_one(gram):
    # The diagonal of the precision gives conditional residual. Remove the
    # regularizer on the held-out channel, while keeping it on its siblings.
    n = gram.shape[-1]
    eye = mx.broadcast_to(mx.eye(n), gram.shape)
    precision = m.solve(gram, eye)
    cost = 1 / mx.diagonal(precision, axis1=1, axis2=2) - 0.15
    return mx.maximum(cost, 0)


def conditional(
    gate, up, write, x, w, p, parent, readers, width, kind, one=False, force=None
):
    size, c, f, _, _ = m.stats(x @ m.tr(gate), x @ m.tr(up), w, p, gate @ m.tr(parent))
    gram = c * (1 + f) * 0.5
    idx = mx.broadcast_to(mx.arange(512)[None, :], size.shape)
    ladder = [width] if one else [t for t in m.WIDTHS if t >= width]
    hist = []
    assert force is None
    for target in ladder:
        energy = mx.sum(write**2, axis=-1) * mx.take_along_axis(size, idx, axis=1) ** 2
        if kind == "conditional":
            energy = energy * leave_one(m.both(gram, idx, idx))
        rank = mx.argsort(-energy, axis=1)
        keep = mx.sort(rank[:, :target], axis=1)
        drop = mx.sort(rank[:, target:], axis=1)
        ki = mx.take_along_axis(idx, keep, axis=1)
        di = mx.take_along_axis(idx, drop, axis=1)
        nxt = m.take(write, keep)
        if kind != "energy":
            coeff = m.solve(m.both(gram, ki, ki), m.both(gram, ki, di))
            lost = m.take(write, drop) * mx.take_along_axis(size, di, axis=1)[..., None]
            nxt = nxt + (coeff @ lost) / mx.take_along_axis(size, ki, axis=1)[..., None]
        write = nxt
        idx = ki
        hist.append(idx)
    return idx, write, hist


def audit():
    import numpy as np

    x = np.random.default_rng(41).normal(size=(3, 48, 12)).astype("f")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x[:, :, 3] = x[:, :, 7]
    gram = x.transpose(0, 2, 1) @ x
    predicted = np.asarray(leave_one(mx.array(gram)))
    actual = []
    for g in gram:
        row = []
        for j in range(len(g)):
            keep = np.arange(len(g)) != j
            v = g[j, keep]
            row.append(
                g[j, j]
                - v @ np.linalg.solve(g[keep][:, keep] + 0.15 * np.eye(len(v)), v)
            )
        actual.append(row)
    diff = np.max(abs(predicted - actual))
    print("All-but-one residual error", diff)
    assert diff < 1e-5


if __name__ == "__main__":
    audit()
