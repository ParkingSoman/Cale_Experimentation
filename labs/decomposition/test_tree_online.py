"""Exhaustive selection test with evolving shared and routed parents."""

from collections import Counter, defaultdict
from types import SimpleNamespace
import heapq
import numpy as np
from tree_live import Bank, Run, ANCHOR, N
from tree_live_kernel import bounds


def test_entrant():
    # An initially excluded parent displaces the old winner after several
    # sub-threshold updates. No reverse edge to the child exists at first.
    ctx = object.__new__(Run)
    ctx.dynamic = True
    ctx.watches = {}
    ctx.reverse = defaultdict(set)
    ctx.stats = Counter()
    ctx.trace = []
    ctx.audit = []
    ctx.col = np.zeros((768, 2))
    ctx.col[:17, 0] = np.arange(17, 0, -1) / 1000
    ctx.gain = np.ones((2, 2))
    ctx.shift = np.zeros_like(ctx.col)
    ctx.versions = np.zeros(768, int)
    ctx.change = np.zeros(768)
    ctx.orient = np.ones(768)
    ctx.maximum = 0.0
    ctx.radius = 0.03
    ctx.top = np.broadcast_to(np.arange(17), (257, 1, 17))
    ctx.values = np.broadcast_to(ctx.col[:17, 0], (257, 1, 17))
    ctx.gnorm = np.ones((257, 1))
    ctx.data = SimpleNamespace(
        loader=SimpleNamespace(weight=lambda *args: np.array([1.0, 0.0]))
    )
    ctx.banks = {256: SimpleNamespace(cache={})}
    ctx.invalidated = set()
    assert ctx.topfour(256, 0)[0][0] == 0
    assert not ctx.reverse.get(23)
    for step in range(1, 11):
        ctx.add(np.array([23]), np.array([0.0021]), np.array([1.0, 0.0]))
        ids, score = ctx.topfour(256, 0)
        ref = (ctx.col + ctx.shift)[:, 0]
        np.testing.assert_array_equal(ids, np.argsort(-ref)[:4])
        np.testing.assert_allclose(score, ref[ids])
    assert ids[0] == 23 and ctx.versions[23] == 10
    assert ctx.stats["partial_refresh"] > 0


def test():
    rng = np.random.default_rng(979)
    width, dim = 13, 24
    keys = [0, 256, 512]
    raw = {k: rng.normal(size=(width, dim)) for k in keys}
    readers = {k: rng.normal(size=(width, dim)) for k in keys}
    current = {k: v.copy() for k, v in raw.items()}
    ctx = object.__new__(Run)
    ctx.dynamic = True
    ctx.trace = []
    ctx.audit = []
    ctx.stats = Counter()
    ctx.reverse = defaultdict(set)
    ctx.watches = {}
    ctx.col = rng.normal(size=(768 * 3, dim)) * 0.003
    ctx.top = np.zeros((513, width, 17), "i")
    ctx.values = np.zeros(ctx.top.shape)
    ctx.gain = rng.uniform(0.7, 1.2, (3, dim))
    ctx.gnorm = np.zeros((513, width))
    ctx.versions = np.zeros(3 * 768, int)
    ctx.banks = {}
    ctx.maximum = 0.0
    ctx.max_gram = 0.0
    ctx.shift = np.zeros_like(ctx.col)
    ctx.inherited = np.zeros_like(ctx.col)
    ctx.change = np.zeros(len(ctx.col))
    ctx.orient = np.ones(len(ctx.col))
    ctx.radius = 0.7
    ctx.slope = rng.uniform(-0.025, 0.025, (513, width))
    ctx.slope[0] = 0
    ctx.low = np.zeros((513, width))
    ctx.queue = []
    ctx.data = SimpleNamespace(
        history=rng.normal(size=(768 * 2, N)).astype("f2"),
        loader=SimpleNamespace(
            weight=lambda e, k, j: (raw if k == "down_proj" else readers)[e][j]
        ),
    )
    ref_col = ctx.col.copy()
    for e in keys:
        a = object.__new__(Bank)
        ctx.banks[e] = a
        a.ctx = ctx
        a.e = e
        a.s = rng.uniform(0.8, 1.5, width)
        a.live = np.ones(width, bool)
        a.rows = np.arange(7)
        a.z = rng.normal(size=(519, width)) * 0.05
        a.mu = rng.normal(size=width) * 0.003
        a.w = np.ascontiguousarray(
            ((raw[e] @ raw[e].T) * np.outer(a.s, a.s)).astype("f")
        )
        a.h = np.ascontiguousarray(np.linalg.inv(a.z.T @ a.z + 0.15 * np.eye(width)))
        a.coeffs = []
        a.past = []
        a.cache = {}
        a.penalty = np.zeros(width) if not e else np.ones(width) * 100.0
        a.bound = bounds(a.h, a.w, a.live, a.penalty)
        heapq.heappush(ctx.queue, (float(a.bound.min()), e))
        if e:
            rd = readers[e] * ctx.gain[e // 256]
            ctx.gnorm[e] = np.linalg.norm(rd, axis=1)
            score = rd @ ctx.col[: e // 256 * 768].T
            ctx.top[e] = np.argsort(-score, axis=1)[:, :17]
            ctx.values[e] = np.take_along_axis(score, ctx.top[e], axis=1)
    for i in range(32):
        best = None
        for e in keys:
            a = ctx.banks[e]
            for j in np.flatnonzero(a.live):
                sib = np.flatnonzero(a.live & (np.arange(width) != j))
                p = np.arange(4)
                beta = np.zeros(4)
                if e:
                    push = ref_col[: e // 256 * 768] @ (
                        readers[e][j] * ctx.gain[e // 256]
                    )
                    p = np.argsort(-push)[:4]
                    strength = np.maximum(push[p], 0.0)
                    beta = strength / strength.sum() * strength.max() * ctx.slope[e, j]
                parent = beta @ ctx.data.history[p].astype(float) / a.s[j]
                target = a.z[:, j] - np.r_[parent[ANCHOR], parent[a.rows]]
                y = a.z[:, sib]
                f = np.zeros(width)
                f[sib] = np.linalg.solve(
                    y.T @ y + 0.15 * np.eye(len(sib)), y.T @ target
                )
                err = target - y @ f[sib]
                parent[a.rows] = 0
                score = (err @ err + parent @ parent) * np.linalg.norm(
                    current[e][j] * a.s[j]
                ) ** 2
                if best is None or score < best[0]:
                    best = score, e, j, p, beta, f
        value, e, j, p, beta, f = best
        a = ctx.banks[e]
        write = current[e][j].copy()
        ref_col[p] += beta[:, None] * write
        macro = e // 256 * 768 + 512
        ref_col[macro] += (f @ a.mu - a.mu[j]) * a.s[j] * write
        current[e] += (f * a.s[j] / a.s)[:, None] * write
        ctx.choose()
        key, price, gotid, gotbeta, gotf = ctx.trace[-1]
        assert key == e * 512 + j, (i, key, e * 512 + j)
        np.testing.assert_allclose(price, value, rtol=2.0e-5)
        np.testing.assert_allclose(gotf, f, atol=1.0e-6)
        if e:
            assert np.array_equal(gotid, p)
            np.testing.assert_allclose(gotbeta, beta, atol=1.0e-7)
        np.testing.assert_allclose(ctx.col + ctx.shift, ref_col, atol=1.0e-7)
    print(
        "Brute-force global order, costs, parents, payments, coefficients and updated centroids verified.",
        ctx.stats,
    )
    assert ctx.stats["changed_four"] > 0


if __name__ == "__main__":
    test_entrant()
    test()
