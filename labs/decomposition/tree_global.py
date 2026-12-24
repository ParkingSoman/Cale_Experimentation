"""All-earlier ancestry, full sibling conditional residual, global channel budget."""

import sys
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
from tree_roots import OUT, worker, lazy, array, matrix, KEYS, save, sha
from tree_lineage import ROOT
from tree_pilot import branches
from tree_run import steady, load
import tree_metal as m
from tree_conditional import leave_one

G = OUT / "global"
TRI = np.triu_indices(512)
BUDGET = 524288


def parent(net, z, i, inherited=None):
    # Current shared channels and routed macro-parent columns are visible only
    # to subsequent layers. Keep each channel separate until the projection.
    p = matrix(net.layers[i].mlp.shared_expert.down_proj).T
    if inherited is not None:
        p = p + mx.array(inherited)
    cols = mx.concatenate([p, mx.array(z["centroids"])])
    r = np.zeros((len(z["x"]), 256), dtype="f")
    np.put_along_axis(r, z["ix"].astype("i"), z["w"], axis=1)
    h = np.column_stack([z["shared"], r])
    mu = mx.array(h.mean(0))
    row = (2 * np.arange(512) + 1) * len(h) // 1024
    signals = m.unit(mx.array(h[row].T))
    # Sign of the activation mean is carried twice for gauge invariance.
    # The product of RMS-normalized channels and their signed weight
    # orientation is the ancestor's temporal fingerprint.
    return cols * mu[:, None], signals * mx.sign(mu)[:, None]


def bank_stats(g, u, d, x, w, parent_w, signals, level, live=None):
    a = x @ gate_t(g)
    firing = (a * mx.sigmoid(a)) * (x @ gate_t(u)) * w[..., None]
    scale = m.norm(firing, 1)
    z = m.tr(firing / scale[:, None, :])
    c = z @ m.tr(z)
    e = scale**2 * mx.sum(d * d, axis=-1)
    common = m.unit(z[:, :, :512])
    if level:
        # Score every earlier shared neuron and routed macro-parent in the
        # original direction-sensitive units. Half precision for this long
        # product only. Scale up before rounding for low-amplitude channels.
        raw = (g.astype(mx.float16) @ parent_w.T).astype(mx.float32)
        top = mx.argmax(mx.abs(raw), axis=-1)
        gap = level - top.astype(mx.int32) // 768
        pos = m.unit(mx.maximum(raw, 0))
        neg = m.unit(mx.maximum(-raw, 0))
        # Keep continuous sibling links. A large number of voters sharing the
        # same trace should not count as independent predictions.
        fp = m.unit((pos.astype(mx.float16) @ signals).astype(mx.float32))
        fn = m.unit((neg.astype(mx.float16) @ signals).astype(mx.float32))
        fam = 0.5 * (fp @ m.tr(fp) + fn @ m.tr(fn))
        opener = mx.sum(common * fp, axis=-1)
        veto = mx.sum(common * fn, axis=-1)
        ov = mx.sum(fp * fn, axis=-1)
        # Two-feature ridge explanation of original firing by the positive
        # and veto branches. Full normalized predictor, including overlap.
        cover = (1.15 * (opener**2 + veto**2) - 2 * ov * opener * veto) / (
            1.15**2 - ov**2
        )
        cover = mx.clip(cover, 0, 1)
        k = c * (1 + fam) * 0.5
    else:
        gap = mx.zeros_like(e)
        top = mx.zeros_like(e)
        cover = mx.zeros_like(e)
        k = c
    if live is not None:
        # Zero rows form an independent diagonal block after regularization.
        # The surviving precision is identical to a physically sliced solve.
        k = k * live[:, :, None] * live[:, None, :]
    residual = leave_one(k)
    # Historical half-credit score, identical across repair arms.
    score = e * residual * (1 - 0.5 * cover)
    if live is not None:
        score = mx.where(live, score, 1e35)
    return e, residual, cover, gap, top, scale, score, k


def gate_t(a):
    return m.tr(a)


def scan(layers, cycle=None):
    net, _ = lazy()
    parent_w = []
    signals = []
    start = time.monotonic()
    G.mkdir(exist_ok=True, parents=True)
    assert not load(ROOT / "complete.json")["diagnostic"]
    header = dict(
        code=sha(Path(__file__)),
        inputs=sha(ROOT / "complete.json"),
        ceiling=None,
        budget=BUDGET,
    )
    if (G / "source.json").exists():
        assert header == load(G / "source.json")
    save(G / "source.json", header)
    report = []
    for i in range(layers):
        steady()
        z = branches(ROOT, i)
        t = time.monotonic()
        bank = net.layers[i].mlp.switch_mlp
        prior = cycle.bank(i) if cycle is not None else None
        file = G / f"L{i}.npz"
        if cycle is not None and not cycle.eligible(i):
            pass
        elif not file.exists():
            rows = m.routes(z)
            order = np.argsort([len(r) for r in rows], kind="stable")
            if i:
                gain = 1 + net.layers[i].mlp_hyper_connection.hc_norm.weight.astype(
                    mx.float32
                ).reshape(4, -1).mean(0)
                pw = (mx.concatenate(parent_w) * gain * 128).astype(mx.float16)
                h = mx.concatenate(signals).astype(mx.float16)
                mx.eval(pw, h)
            else:
                pw = h = None
            collected = []
            a = 0
            while a < 256:
                size = min(8, 256 - a)
                while size > 1 and len(rows[order[a + size - 1]]) * size > 14000:
                    size //= 2
                ids = order[a : a + size]
                x, w, _ = m.batch_inputs(z, rows, ids)
                ix = mx.array(ids.astype("i"))

                def deq(mod):
                    return mx.dequantize(
                        mod.weight[ix],
                        mod.scales[ix],
                        mod.biases[ix],
                        bits=mod.bits,
                        group_size=mod.group_size,
                        mode=mod.mode,
                    ).astype(mx.float32)

                gate, up, down = [deq(getattr(bank, k)) for k in KEYS]
                write = m.tr(down)
                live = None
                if prior is not None:
                    write = prior.inherit(ids, write)
                    live = mx.array(~prior.cut[ids])
                *values, k = bank_stats(gate, up, write, x, w, pw, h, i, live)
                k = k.astype(mx.float16)
                mx.eval(k, *values)
                collected.append([array(t) for t in values])
                a += size
            d = {
                key: np.concatenate(vals, axis=0)[np.argsort(order)]
                for key, vals in zip(
                    ("energy", "residual", "cover", "gap", "parent", "scale", "score"),
                    zip(*collected),
                )
            }
            assert all(np.isfinite(v).all() for v in d.values())
            np.savez(file, **d)
        else:
            with np.load(file) as f:
                d = dict(f)
        p, s = parent(net, z, i, None if cycle is None else cycle.shared(i))
        mx.eval(p, s)
        parent_w.append(p)
        signals.append(s)
        net.layers[i] = None
        mx.clear_cache()
        if cycle is not None and not cycle.eligible(i):
            continue
        r = dict(
            layer=i,
            median_energy=float(np.median(d["energy"])),
            mean_cover=float(d["cover"].mean()),
            residual=float(d["residual"].mean()),
            far=float((d["gap"] > 1).mean()),
            median_lag=float(np.median(d["gap"])),
            seconds=time.monotonic() - t,
        )
        print(
            "global",
            i,
            round(r["seconds"], 2),
            round(r["far"], 3),
            round(r["mean_cover"], 3),
            round(r["residual"], 3),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        report.append(r)
        save(G / "scan.json", report)
    if layers == 40 and cycle is None:
        select()


def global_mask(x, budget=BUDGET):
    # One network-wide marginal damage cutoff. No expert or layer quotas.
    best = np.argsort(x.ravel(), kind="stable")[:budget]
    mask = np.zeros(x.size, dtype=bool)
    mask[best] = True
    mask = mask.reshape(x.shape)
    assert mask.sum() == budget and x[mask].max() <= x[~mask].min()
    return mask


def select():
    keys = ("score", "energy", "gap", "residual", "cover")
    rows = []
    for i in range(40):
        with np.load(G / f"L{i}.npz") as f:
            rows.append({k: f[k] for k in keys})
    s, e, g, q, c = [np.stack([r[k] for r in rows]) for k in keys]
    tree = global_mask(s)
    energy = global_mask(e)
    siblings = global_mask(e * q)
    local = np.argsort(
        np.argsort(e, axis=-1, kind="stable"), axis=-1, kind="stable"
    ) < tree.sum(-1, keepdims=True)
    masks = dict(tree=tree, energy=energy, layer_energy=local, siblings=siblings)
    report = {}
    for name, a in masks.items():
        report[name] = dict(
            total=int(a.sum()),
            per_layer=a.sum((1, 2)).tolist(),
            experts=int((a.sum(-1) > 0).sum()),
            overlap=float(np.sum(tree & a) / tree.sum()),
            energy=float(e[a].sum() / e.sum()),
            mean_cover=float(c[a].mean()),
            mean_q=float(q[a].mean()),
            far=float((g[a] > 1).mean()),
        )
        print(name, report[name], flush=True)
    np.savez(G / "masks.npz", **masks)
    save(G / "selection.json", dict(arms=report, sha=sha(G / "masks.npz")))


if __name__ == "__main__":
    with worker():
        scan(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
