"""Two-resolution Qwen4 dependency graph, with a frozen linear projection per node.

The projection is an estimator: conditional mean directions and observed RMS
strengths replace a per-token attribution tensor. Measured route activity, signs
and skip lengths are kept separate from the resulting logical depths.
"""

import time
from pathlib import Path
import numpy as np
import mlx.core as mx
from tree_roots import array, lazy, matrix, KEYS
from tree_run import load, save, sha, steady, worker
from rung_math import HOME, unit, shares, forward_reverse
from rung_capture import data, CACHE, D

GRAPH = HOME / "graph"


def experts(bank, ids):
    s = mx.array(np.asarray(ids, dtype="i"))

    def get(mod):
        return mx.dequantize(
            mod.weight[s],
            mod.scales[s],
            mod.biases[s],
            group_size=mod.group_size,
            bits=mod.bits,
            mode=mod.mode,
        ).astype(mx.float32)

    return [get(getattr(bank, k)) for k in KEYS]


def observations(z):
    ids = z["ix"].astype("i").ravel()
    return np.split(
        np.argsort(ids, kind="stable"), np.cumsum(np.bincount(ids, minlength=256))[:-1]
    )


def activity(z, rows, bank, ids):
    """All real routes, padded using strictly zero weights."""
    n = max(1, max(len(rows[e]) for e in ids))
    loc = np.zeros((len(ids), n), "i")
    wt = np.zeros(loc.shape, "f")
    for k, e in enumerate(ids):
        r = rows[e]
        loc[k, : len(r)] = r // 8
        wt[k, : len(r)] = z["w"].ravel()[r]
    g, u, d = experts(bank, ids)
    x = mx.array(z["x"][loc])
    t = x @ mx.swapaxes(g, -1, -2)
    up = x @ mx.swapaxes(u, -1, -2)
    a = t * mx.sigmoid(t) * up
    return g, u, mx.swapaxes(d, -1, -2), t, up, a, mx.array(wt)[..., None]


def batches(rows):
    order = np.argsort(list(map(len, rows)), kind="stable")
    i = 0
    while i < len(rows):
        n = min(8, len(rows) - i)
        while n > 1 and n * len(rows[order[i + n - 1]]) > 16384:
            n //= 2
        yield order[i : i + n]
        i += n


def doors(g, u, t, v, a, w):
    # Local Euler split of signed SwiGLU firing into gate and message drive.
    # Keep positive and negative gate terms distinct through aggregation.
    sig = mx.sigmoid(t)
    y = a * w
    dg = y * sig * (1 + t * (1 - sig)) * v * w
    du = y * t * sig * w

    def project(weights, read):
        return (weights.sum(1)[:, None, :] @ read)[:, 0, :]

    return mx.stack(
        [project(dg * (t > 0), g), project(dg * (t <= 0), g), project(du, u)], 1
    )


def macro_inputs(layer, z):
    rows = observations(z)
    out = np.zeros((257, 3, D), "f")
    for ids in batches(rows):
        g, u, _, t, v, a, w = activity(z, rows, layer.mlp.switch_mlp, ids)
        out[ids] = array(doors(g, u, t, v, a, w))
    shared = layer.mlp.shared_expert
    s = mx.array(z["x"])[None]
    g, u = [matrix(getattr(shared, k))[None] for k in KEYS[:2]]
    t = s @ mx.swapaxes(g, -1, -2)
    v = s @ mx.swapaxes(u, -1, -2)
    weight = layer.mlp._shared_expert_scale(
        s.astype(
            layer.mlp.gate.weight.dtype
            if not hasattr(layer.mlp.gate, "scales")
            else layer.mlp.gate.scales.dtype
        )
    )
    out[-1] = array(doors(g, u, t, v, t * mx.sigmoid(t) * v, weight))[0]
    return out


def head_signatures(layer, z):
    # Include cross-word key/value paths, current query and memory controls.
    def weight(op):
        return array(matrix(op))

    if layer.is_linear:
        a = layer.linear_attn
        count = a.num_v_heads
        qkv = (
            weight(a.in_proj_qkv)
            * array(a.conv1d.weight.astype(mx.float32))
            .reshape(a.conv_dim, -1)
            .sum(1)[:, None]
        )
        q, k, v = np.split(qkv, [a.key_dim, 2 * a.key_dim])
        parts = [
            np.repeat(x.reshape(a.num_k_heads, -1, D), count // a.num_k_heads, 0)
            for x in (q, k)
        ]
        parts += [v, weight(a.in_proj_z), weight(a.in_proj_a), weight(a.in_proj_b)]
        out = weight(a.out_proj)
    else:
        a = layer.self_attn
        count = z["heads"].size // a.head_dim
        parts = [weight(a.q_proj)]
        for op in (a.k_proj, a.v_proj):
            kv = weight(op).reshape(-1, a.head_dim, D)
            parts.append(np.repeat(kv, count // len(kv), axis=0))
        out = weight(a.o_proj)
    d = np.concatenate([x.reshape(count, -1, D) for x in parts], axis=1)
    # Project the observed mean input through the complete bank of read doors.
    read = np.einsum("nhd,nh->nd", d, d @ (z["ax"] / len(z["x"])))
    out = out.T.reshape(count, -1, D)
    write = np.einsum("nhd,nh->nd", out, z["heads"].reshape(count, -1))
    energy = np.sum((out**2).sum(-1) * z["heads2"].reshape(count, -1), axis=1)
    return unit(read), unit(write) * np.sqrt(energy / len(z["x"]))[:, None]


def describe(i, layer, z):
    h, w = head_signatures(layer, z)
    read = macro_inputs(layer, z)
    router = array(matrix(layer.mlp.gate))
    router = unit(router - router.mean(0))
    empty = z["hits"] == 0
    read[:256, 0][empty] = router[empty]
    mass = np.r_[z["routed_e"], z["shared_e"]]
    m = (
        unit(np.vstack((z["routed"], z["shared"])))
        * np.sqrt(mass / len(z["x"]))[:, None]
    )
    raw = dict(head=h, hout=w, read=read, router=router, mout=m, root=z["root"])
    for k in ("again", "mgain", "ai", "mi", "ple"):
        if k in z:
            raw[k] = z[k] / len(z["x"])
    for k, v in raw.items():
        if not np.isfinite(v).all():
            raise ArithmeticError((i, k))
    return raw


def graph(descriptions):
    """Topological slabs. A router controls only its own expert, never writes twice."""
    p = []
    index = []
    output = []
    inputs = []

    def add(kind, i, read, write, probs=None):
        start = len(index)
        count = len(write)
        if probs is not None:
            p.append(probs.astype("f"))
        index.extend((kind, i, e) for e in range(count))
        inputs.extend(read)
        output.extend(write)
        return np.arange(start, start + count)

    root = descriptions[0]["root"]
    add(0, -1, [np.zeros((4, D), "f")], [np.tile(root, (4, 1))])

    def causal(read):
        # Explicitly retain the four-stream injection and read coordinates.
        z = np.asarray(output, dtype="f").reshape(len(output), -1)
        return read.reshape(-1, 4 * D) @ z.T

    for i, z in enumerate(descriptions):
        if "ple" in z:
            pr = np.zeros((1, len(index)), "f")
            pr[0, 0] = 1
            add(1, i, [np.zeros((4, D), "f")], [z["ple"]], pr)
        hr = z["head"][:, None, :] * z["again"]
        hw = z["hout"][:, None, :] * z["ai"][None, :, None]
        add(2, i, hr, hw, shares(causal(hr)))
        rr = z["router"][:, None, :] * z["mgain"]
        rp = shares(causal(rr))
        doors = z["read"]
        doors = doors / np.maximum(
            np.linalg.norm(doors, axis=(1, 2), keepdims=True), 1e-25
        )
        paths = doors[:, :, None, :] * z["mgain"]
        push = causal(paths).reshape(257, 3, -1)
        signed = push.sum(1)
        amount = np.abs(push).sum(1)
        # Attribute one gate share to the router, one each to gate and up.
        # Use the measured size of its centered router read, in the same coordinates.
        prices = np.abs(causal(rr)).sum(1)
        mids = add(3, i, rr, np.zeros_like(rr), rp)
        mask = np.zeros((257, len(index)), "f")
        mask[:, : amount.shape[1]] = amount
        mask[np.arange(256), mids] = prices
        mw = z["mout"][:, None, :] * z["mi"][None, :, None]
        add(4, i, paths.sum(1), mw, shares(mask))
        # Keep the strongest actual signed open and veto hypotheses for knockouts.
        prefix = np.asarray(index[: signed.shape[1]])
        prev = np.flatnonzero(prefix[:, 0] == 4)
        if len(prev):

            def extreme(s):
                return prev[np.argmax(s[:, prev], axis=1)]

            z["opener"] = extreme(push[:, 0])
            z["veto"] = extreme(-push[:, 0])
    d, v = forward_reverse(p, np.where(np.asarray(index)[:, 0] == 4, 512.0, 1.0))
    return dict(
        index=np.array(index, "i"),
        depth=d,
        value=v,
        read=np.asarray(inputs, "f"),
        write=np.asarray(output, "f"),
    ), p


def build():
    GRAPH.mkdir(exist_ok=True, parents=True)
    source = dict(trace=sha(CACHE / "complete.json"), code=sha(Path(__file__)))
    recipe = GRAPH / "recipe.json"
    if recipe.exists() and load(recipe) != source:
        raise ValueError("Stale graph")
    save(recipe, source)
    net, _ = lazy()
    desc = []
    tick = time.monotonic()
    for i in range(40):
        steady()
        path = GRAPH / f"L{i}.npz"
        if not path.with_suffix(".json").exists():
            z = data(i)
            np.savez(path, **describe(i, net.layers[i], z))
            save(path.with_suffix(".json"), {"hash": sha(path)})
            del z
        if sha(path) != load(path.with_suffix(".json"))["hash"]:
            raise ValueError(path)
        with np.load(path) as f:
            desc.append(dict(f))
        net.layers[i] = None
        mx.clear_cache()
        print("described", i, round(time.monotonic() - tick, 1), flush=True)
    del net
    info, edges = graph(desc)
    index = info["index"]
    np.savez(
        GRAPH / "graph.npz",
        **{k: info[k] for k in ("index", "depth", "value")},
        opener=np.stack([z["opener"] for z in desc[1:]]),
        veto=np.stack([z["veto"] for z in desc[1:]]),
    )
    report = []
    for i in range(40):
        m = (index[:, 0] == 4) & (index[:, 1] == i)
        report.append(
            dict(
                layer=i,
                depth=np.percentile(info["depth"][m], [0, 50, 100]).tolist(),
                value=np.percentile(info["value"][m], [0, 50, 100]).tolist(),
            )
        )
    save(
        GRAPH / "complete.json",
        dict(
            source=source,
            nodes=len(index),
            sha=sha(GRAPH / "graph.npz"),
            layers=report,
            root=float(info["value"][0]),
            share_error=max(float(abs(w.sum(1, dtype=float) - 1).max()) for w in edges),
        ),
    )
    print("graph", len(index), report[0], report[-1])


if __name__ == "__main__":
    with worker():
        build()
