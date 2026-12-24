"""Paired local tests on untouched rows and, separately, development-only language."""

import sys
import time
import numpy as np
from tree_math import (
    act,
    relationships,
    norm,
    unit,
    broadcast,
    collapse,
    broaden,
    spd,
    WIDTHS,
)
from tree_roots import lazy, matrix, array, OUT, worker, save, KEYS, admission
from runtime import load


def data(root, i):
    with np.load(root / f"L{i}.npz") as f:
        return {k: f[k].astype("f") if k != "ix" else f[k] for k in f.files}


def branches(root, i):
    z = data(root, i)
    with np.load(root / f"L{max(0, i - 1)}.npz") as before:
        z["prev"] = before["shared"].astype("f") if i else np.zeros_like(z["shared"])
    return z


def directions(net, i):
    layer = net.layers[i]
    prev = net.layers[max(i - 1, 0)].mlp.shared_expert
    p = array(matrix(prev.down_proj)).T.copy()
    gain = 1 + array(layer.mlp_hyper_connection.hc_norm.weight).reshape(4, -1).mean(0)
    p *= gain
    if i == 0:
        p.fill(0)
    readers = []
    for j in (i + 1, i + 4):
        if j >= 40:
            continue
        nxt = net.layers[j]
        a = nxt.mlp
        # Two kinds of future latch plus attention/DeltaNet, no fitted observations.
        q = nxt.linear_attn.in_proj_qkv if nxt.is_linear else nxt.self_attn.q_proj
        for m in (a.gate, a.shared_expert.gate_proj, q):
            w = array(matrix(m))
            w = w[np.linspace(0, len(w) - 1, 64).astype(int)]
            if m is a.gate:
                w = w - w.mean(0)
            readers.append(unit(w))
    return p, np.vstack(readers) if readers else None


def subset(z, e):
    r, c = np.where(z["ix"] == e)
    return z["x"][r], z["w"][r, c], z["prev"][r], z["shared"][r], r


def expert_weights(net, i, e):
    sw = net.layers[i].mlp.switch_mlp
    gate, up, down = [array(matrix(getattr(sw, k), e, e + 1))[0] for k in KEYS]
    return gate, up, down.T


def fit_inputs(x, r, prev, gate, up, p):
    g = x @ gate.T
    u = x @ up.T
    atlas = relationships(g, u, r, prev, gate @ p.T)
    return g, u, atlas


def pilot_one(net, i, e, z, diag, p, readers, widths):
    gate, up, write = expert_weights(net, i, e)
    mag = norm(gate) * norm(up) * norm(write)
    x0, r0, prev0, sh0, v = subset(z, e)
    test = np.arange(len(v)) % 5 == 4
    x, r, prev, shared = [a[~test] for a in (x0, r0, prev0, sh0)]
    g, u, at = fit_inputs(x, r, prev, gate, up, p)
    base = act(g, u) * r[:, None]
    sets = dict(unseen=[a[test] for a in (x0, r0, prev0, sh0)])
    oracle = None
    if diag is not None:
        xx, rr, pp, ss, vv = subset(diag, e)
        tr = vv < len(diag["x"]) // 2
        if tr.sum() > 3 and (~tr).sum() > 3:
            sets["diagnostic"] = [a[~tr] for a in (xx, rr, pp, ss)]
            oracle = fit_inputs(xx[tr], rr[tr], pp[tr], gate, up, p)[2]
    evals = {}
    for name, (xx, rr, pp, ss) in sets.items():
        gg, uu = xx @ gate.T, xx @ up.T
        a = act(gg, uu) * rr[:, None]
        evals[name] = (a, a @ write, pp, ss, xx, rr, gg, uu)
    out = []
    for width in widths:
        ids, w, hist = collapse(at, write, width)
        one = collapse(at, write, width, one=True)
        variants = {
            "family": (ids, w),
            "once": one[:2],
            "delete": (ids, write[ids]),
            "same_ids": collapse(at, write, width, "generic", forced=hist)[:2],
        }
        for method in ("magnitude", "energy", "shuffled", "reader", "weak", "q3"):
            variants[method] = collapse(
                at, write, width, method, readers=readers, mag=mag
            )[:2]
        if oracle is not None:
            variants["activation"] = collapse(
                oracle, write, width, "generic", forced=hist
            )[:2]
        for kind in ("broadcast", "split"):
            wk, dp, b = broadcast(at, ids, base, prev, write, kind)
            variants[kind] = (ids, wk, dp)
        # Route-complete shared channels are available without changing the router.
        # This is an optimistic per-expert diagnostic until aggregated over all experts.
        rem = base @ write - base[:, ids] @ w
        ss = shared / norm(shared, 0)
        delta = spd(ss.T @ ss, ss.T @ rem) / norm(shared, 0)[:, None]
        variants["shared_local"] = (ids, w, delta)
        gn, un = broaden(at, ids, g, u, (w, write), gate, up, x, r)
        variants["broaden"] = (ids, w)
        for group, (a, truth, pp, ss, xx, rr, gg, uu) in evals.items():
            if not len(a):
                continue
            ref2 = float((truth**2).sum())
            for label, model in variants.items():
                if label == "activation" and group != "diagnostic":
                    continue
                k, wk = model[:2]
                y = a[:, k] @ wk
                if label == "broaden":
                    y = (act(xx @ gn.T, xx @ un.T) * rr[:, None]) @ wk
                if len(model) > 2:
                    y += (ss if label == "shared_local" else pp) @ model[2]
                out.append(
                    dict(
                        layer=i,
                        expert=int(e),
                        width=width,
                        set=group,
                        method=label,
                        n=len(a),
                        fit=len(r),
                        ref2=ref2,
                        err2=float(((truth - y) ** 2).sum()),
                        overlap=float(len(np.intersect1d(k, ids)) / width),
                    )
                )
    return out


def summarize(rows):
    sums = {}
    for r in rows:
        k = f"{r['set']}/{r['width']}"
        v = sums.setdefault(k, {}).setdefault(r["method"], [0.0, 0.0])
        v[0] += r["err2"]
        v[1] += r["ref2"]
    return {
        k: {m: round(a / b, 6) for m, (a, b) in members.items() if b}
        for k, members in sums.items()
    }


def pilot(n, layers, count, diag_n):
    root = OUT / f"roots{n}"
    assert not load(root / "complete.json")["diagnostic"]
    net, _ = lazy()
    start = time.time()
    rows = []
    for i in layers:
        z = branches(root, i)
        diag = branches(OUT / f"diagnostic{diag_n}", i) if diag_n else None
        p, readers = directions(net, i)
        hist = np.bincount(z["ix"].ravel(), minlength=256)
        selected = np.argsort(hist, kind="stable")[
            np.arange(count) * 256 // count + 128 // count
        ]
        for e in selected:
            if hist[e] < 16:
                continue
            admission.check()
            result = pilot_one(net, i, int(e), z, diag, p, readers, WIDTHS)
            rows.extend(result)
            path = OUT / f"pilot-{n}-{diag_n}-{count}-{'_'.join(map(str, layers))}.json"
            save(
                path,
                dict(rows=rows, summary=summarize(rows), elapsed=time.time() - start),
            )
            print("expert", i, e, hist[e], round(time.time() - start, 1), flush=True)
    print(summarize(rows))


if __name__ == "__main__":
    with worker():
        pilot(
            int(sys.argv[1]),
            list(map(int, sys.argv[4:])),
            int(sys.argv[2]),
            int(sys.argv[3]),
        )
