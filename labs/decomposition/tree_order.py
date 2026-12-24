"""Exact single-channel Schur updates under fixed dictionary states."""

import ctypes
import time
from pathlib import Path
import numpy as np

DIR = Path(__file__).resolve().parent / "out/neuron_tree/singletons"
LIB = ctypes.CDLL(str(DIR / "single.dylib"))
LIB.eliminate.restype = None
LIB.eliminate.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 9


def eliminate(h, u, b, w, r):
    m, n = r.shape
    assert all(a.shape == (m, n, n) for a in (h, u, b, w))
    data = [np.array(a, dtype="f", order="C", copy=True) for a in (h, u, b, w, r)]
    order = np.empty((m, n), dtype=np.int32)
    costs = np.empty((m, n), dtype="f")
    initial = np.empty_like(costs)
    coeff = np.zeros((m, n, n), dtype="f")
    output = [order, costs, initial, coeff]
    LIB.eliminate(n, m, 5, *[x.ctypes.data for x in data + output])
    assert all(np.isfinite(v).all() for v in output)
    assert np.all(np.sort(order) == np.arange(n))
    return output


def audit():
    rng = np.random.default_rng(117)
    for n in [9, 31, 64]:
        z = rng.normal(size=(2, 2 * n, n))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        # Extra rows represent off-route parent activity.
        z[:, : n // 3] = 0
        t = rng.normal(size=z.shape) * 0.015
        t[0] = 0
        d = rng.normal(size=(2, n, n + 9))
        k = z.transpose(0, 2, 1) @ z
        u = (z - t).transpose(0, 2, 1) @ z
        h = np.linalg.inv(k + 0.15 * np.eye(n))
        r = ((z - t) ** 2).sum(1)
        order, cost, initial, coef = eliminate(h, u, u @ h, d @ d.transpose(0, 2, 1), r)
        for e in range(2):
            live = list(range(n))
            for s, j in enumerate(order[e]):
                losses = []
                for i in live:
                    keep = [k for k in live if k != i]
                    a = z[e][:, keep]
                    target = z[e, :, i] - t[e, :, i]
                    v = np.linalg.solve(
                        a.T @ a + 0.15 * np.eye(len(keep)), a.T @ target
                    )
                    losses.append(np.sum((target - a @ v) ** 2) * np.sum(d[e, i] ** 2))
                    if i == j:
                        np.testing.assert_allclose(v, coef[e, s, keep], atol=1e-5)
                if s == 0:
                    np.testing.assert_allclose(initial[e], losses, rtol=2e-5)
                assert j == live[np.argmin(losses)]
                np.testing.assert_allclose(cost[e, s], min(losses), rtol=2e-5)
                d[e] += coef[e, s, :, None] * d[e, j]
                live.remove(j)
    print("Verified all steps against fresh direct solves", flush=True)
    z = np.broadcast_to(np.eye(512, dtype="f"), (20, 512, 512))
    start = time.monotonic()
    eliminate(z, z, z, z, np.ones((20, 512)))
    print("seconds per 20 experts", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    audit()
