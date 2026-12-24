"""Full single-neuron proposal and exact remaining squared message under a fixed basis."""

import time
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
import tree_metal as m
from tree_parent import parents
from tree_pilot import branches
from tree_roots import lazy, KEYS, array, worker
from tree_run import steady, save, sha, load
from tree_lineage import ROOT
from tree_global import G
from tree_order import DIR, eliminate
from tree_cycle import STOP

N = 16384
TRI = np.triu_indices(512, 1)
ANCHORS = (2 * np.arange(512) + 1) * N // 1024


def inputs(z, rows, ids):
    x, w, _ = m.batch_inputs(z, rows, ids)
    pos = np.zeros(w.shape, dtype="i")
    pos[:, :512] = ANCHORS
    for a, e in enumerate(ids):
        pos[a, 512 : 512 + len(rows[e])] = rows[e] // 8
    return x, w, mx.array(pos)


def propose(gate, x, w, up, down, pos, drive, h, orientation, gram):
    g = x @ m.tr(gate)
    u = x @ m.tr(up)
    sig = mx.sigmoid(g)
    firing = g * sig * u * w[..., None]
    scale = m.norm(firing, 1)
    z = m.tr(firing / scale[:, None, :])
    count = gate.shape[0]
    if drive is None:
        top = mx.zeros((count, 512, 4), mx.int32)
        beta = mx.zeros(top.shape, mx.float32)
        target = z
        extra = 0
    else:
        sc = gate.astype(mx.float16) @ drive.T
        top = mx.argpartition(sc, kth=-4, axis=-1)[:, :, -4:].astype(mx.int32)
        values = mx.maximum(
            mx.take_along_axis(sc, top, axis=-1).astype(mx.float32) / 128, 0
        )
        shares = values / mx.maximum(values.sum(-1, keepdims=True), 1e-20)
        actual = (g[:, 512:] > 0) * sig[:, 512:] * u[:, 512:] * w[:, 512:, None]
        budget = actual.sum(1) / N * values.max(-1)
        basis = orientation[top]
        beta = mx.where(
            basis != 0, shares * budget[..., None] / mx.where(basis == 0, 1, basis), 0
        )
        normbeta = beta / scale[..., None]
        # A parent route is live on rows where this child's router is silent.
        # Price that cost over the full dictionary, plus the common expert prior.
        paid = 0
        for a in range(4):
            loc = top[:, :, a, None] * N + pos[:, None, :]
            paid = paid + h[loc].astype(mx.float32) * normbeta[:, :, a, None]
        paid = mx.where(w[:, None, :] > 0, paid, 0)
        target = z - paid
        pp = gram[top[:, :, :, None], top[:, :, None, :]]
        full = (normbeta[:, :, :, None] * pp * normbeta[:, :, None, :]).sum((2, 3))
        extra = mx.maximum(full - (paid[:, :, 512:] ** 2).sum(2), 0)
    k = z @ m.tr(z)
    cross = target @ m.tr(z)
    reference = (target**2).sum(2) + extra
    scaled = m.tr(down) * scale[..., None]
    energy = scaled @ m.tr(scaled)
    eye = mx.broadcast_to(mx.eye(512), k.shape)
    inv = m.solve(k, eye)
    inv = 0.5 * (inv + m.tr(inv))
    fit = cross @ inv
    result = (inv, cross, fit, energy, reference, scale, top, beta)
    mx.eval(*result)
    return tuple(array(a) for a in result)


def layer(net, i, z, pw, h, scale, gram):
    rows = m.routes(z)
    index = np.argsort([len(r) for r in rows], kind="stable")
    sw = net.layers[i].mlp.switch_mlp
    if i:
        gain = 1 + net.layers[i].mlp_hyper_connection.hc_norm.weight.astype(
            mx.float32
        ).reshape(4, -1).mean(0)
        drive = (mx.concatenate(pw) * gain * 128).astype(mx.float16)
        mx.eval(drive)
        hist = mx.array(h[: 768 * i].reshape(-1))
        orient = mx.array(scale[: 768 * i])
        pg = mx.array(gram[: 768 * i, : 768 * i].copy())
        mx.eval(hist, orient, pg)
    else:
        drive = hist = orient = pg = None
    begin = 0
    paths = []
    while begin < 256:
        size = min(8, 256 - begin)
        while size > 1 and (
            (len(rows[index[begin + size - 1]]) + 512) * size > 18000 or i * size > 192
        ):
            size //= 2
        ids = index[begin : begin + size]
        begin += size
        x, w, pos = inputs(z, rows, ids)
        ix = mx.array(ids.astype("i"))

        def unpack(mod):
            return mx.dequantize(
                mod.weight[ix],
                mod.scales[ix],
                mod.biases[ix],
                bits=mod.bits,
                group_size=mod.group_size,
                mode=mod.mode,
            ).astype(mx.float32)

        g, u, d = [unpack(getattr(sw, k)) for k in KEYS]
        inv, cross, fit, energy, ref, s, top, beta = propose(
            g, x, w, u, d, pos, drive, hist, orient, pg
        )
        order, cost, initial, coef = eliminate(inv, cross, fit, energy, ref)
        chronological = np.take_along_axis(coef, order[:, None, :], axis=2)
        tri = chronological[:, TRI[0], TRI[1]].astype("f2")
        assert np.isfinite(tri).all() and np.isfinite(beta).all()
        paths.append(
            [order.astype("u2"), cost, initial, s, top.astype("u2"), beta, tri]
        )
    data = {
        key: np.concatenate(vals)[np.argsort(index)]
        for key, vals in zip(
            ["order", "cost", "initial", "scale", "parent", "beta", "steps"],
            zip(*paths),
        )
    }
    dest = DIR / f"L{i}.npz"
    np.savez(dest, **data)
    # Check all old paid contributions from this layer, on the identical dictionary.
    match = None
    if i and (G / f"edges{i}.npz").exists():
        with np.load(G / f"edges{i}.npz") as f:
            e, j = f["source"].T
            p = f["parent"]
            b = f["beta"]
            q = data["parent"][e, j]
            a = data["beta"][e, j]
            old = np.take_along_axis(b, np.argsort(p, axis=-1), 1)
            new = np.take_along_axis(a, np.argsort(q, axis=-1), 1)
            match = dict(
                count=len(p),
                same_parents=int(np.all(np.sort(p, 1) == np.sort(q, 1), 1).sum()),
                old_paid=int((b != 0).any(1).sum()),
                now_paid=int((a != 0).any(1).sum()),
                relative=float(
                    np.linalg.norm(old - new) / max(np.linalg.norm(old), 1e-20)
                ),
            )
    rec = dict(
        sha=sha(dest),
        check=match,
        paid=int((data["beta"] != 0).any(2).sum()),
        min=float(data["initial"].min()),
        maximum=float(data["cost"].max()),
    )
    save(DIR / f"L{i}.json", rec)
    return rec


def run(depth):
    config = dict(
        code={
            name: sha(Path(name))
            for name in (
                "tree_single.py",
                "tree_single.cpp",
                "tree_order.py",
                "tree_parent.py",
                "tree_metal.py",
            )
        },
        binary=sha(DIR / "single.dylib"),
        roots=sha(ROOT / "complete.json"),
    )
    if (DIR / "config.json").exists():
        assert load(DIR / "config.json") == config
    save(DIR / "config.json", config)
    net, _ = lazy()
    history = np.empty((depth * 768, N), "f2")
    orientations = np.empty(depth * 768, "f")
    gram = np.empty((depth * 768, depth * 768), "f")
    pw = []
    start = time.monotonic()
    for i in range(depth):
        if time.time() >= STOP - 30:
            break
        steady()
        z = branches(ROOT, i)
        start_layer = time.monotonic()
        if not (DIR / f"L{i}.json").exists():
            result = layer(net, i, z, pw, history, orientations, gram)
        else:
            result = load(DIR / f"L{i}.json")
            assert result["sha"] == sha(DIR / f"L{i}.npz")
        col, act, sc = parents(net, z, i)
        mx.eval(col)
        pw.append(col)
        a, b = i * 768, (i + 1) * 768
        history[a:b] = act
        orientations[a:b] = sc
        if i + 1 < depth:
            left = mx.array(act).astype(mx.float32)
            for k in range(0, b, 3072):
                end = min(k + 3072, b)
                cross = left @ mx.array(history[k:end]).astype(mx.float32).T
                gram[a:b, k:end] = array(cross)
                gram[k:end, a:b] = array(cross).T
        print(
            "single",
            i,
            round(time.monotonic() - start_layer, 2),
            round(time.monotonic() - start, 2),
            result,
            flush=True,
        )
        net.layers[i] = None
        mx.clear_cache()


if __name__ == "__main__":
    with worker():
        run(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
