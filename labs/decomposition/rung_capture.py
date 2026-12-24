"""One streaming native replay. Keep only the even-trail fit bank and held probes."""

import time
from pathlib import Path
import numpy as np
import mlx.core as mx
from tree_roots import lazy, array
from tree_run import load, save, sha, steady, worker, BASE
from rung_math import HOME
from runtime import guard

CACHE = HOME / "trace_batch"
D = 2048


def mix_gain(op, h):
    # Frozen-gate linear map from each individual injected stream to the mixed read.
    norm = op.hc_norm(h)
    linear = (
        op.input_inject_weight
        if "input_inject_weight" in op
        else op.input_mix_weight_down
    )
    a = linear(norm)[..., : op.hc_lowrank] / 4
    coeff = mx.sigmoid(op.input_mix_weight_up(a * mx.sigmoid(a)))
    streams = h.astype(mx.float32).reshape(-1, 4, D)
    rms = mx.rsqrt((streams**2).mean(-1, keepdims=True) + op.hc_norm.eps)
    return coeff.reshape(-1, 4, D) * op.hc_norm._scale().reshape(4, D) * rms / 4


def native(b, h, ids):
    pos = mx.broadcast_to(mx.arange(ids.shape[1])[None, None, :], (3, *ids.shape))
    return b(
        h, ids, mask=None if b.is_linear else "causal", cache=None, position_ids=pos
    )


def block(b, h, ids):
    """Mirror the pinned oMLX forward with materialized writes and native gates."""
    aop = b.attn_hyper_connection
    mop = b.mlp_hyper_connection
    extra = {}
    if "ple" in b:
        b.ple.ple_embedding.schedule_host_inputs(ids, None)
        inc = b.ple(h, ids, None, None if b.is_linear else "causal")
        extra["ple"] = inc
        h = h + inc
    a, ha, ia = aop(h)
    extra["ax"] = a
    extra["again"] = mix_gain(aop, ha)
    att = b.linear_attn if b.is_linear else b.self_attn
    key = "out_proj" if b.is_linear else "o_proj"
    old = att[key]

    def watch(v):
        extra["heads"] = v
        return old(v)

    att[key] = watch
    try:
        pos = mx.broadcast_to(mx.arange(ids.shape[1])[None, None, :], (3, *ids.shape))
        out = (
            att(a, mask=None, cache=None)
            if b.is_linear
            else att(a, mask="causal", cache=None, position_ids=pos)
        )
    finally:
        att[key] = old
    x, hx, ix = mop(ha, write=(out, ia))
    extra["mgain"] = mix_gain(mop, hx)
    extra["ai"] = ia
    extra["mi"] = ix
    extra["x"] = x
    sw = b.mlp.switch_mlp

    def capture(v, idx):
        z = sw(v, idx)
        extra["routed"] = z
        extra["idx"] = idx
        return z

    b.mlp["switch_mlp"] = capture
    try:
        y = b.mlp(x)
    finally:
        b.mlp["switch_mlp"] = sw
    p = mx.softmax(b.mlp.gate(x), axis=-1, precise=True)
    w = mx.take_along_axis(p, extra["idx"], axis=-1)
    if b.mlp.norm_topk_prob:
        w = w / w.sum(-1, keepdims=True)
    extra["prob"] = w
    extra["shared"] = b.mlp.shared_expert(x) * b.mlp._shared_expert_scale(x)
    result = hx + (y[..., None, :] * ix[..., None]).reshape(hx.shape)
    return result, extra


def summarize(extra):
    # Trail parity rather than token parity. Both halves contain both entry modes.
    a = {k: v[::2] for k, v in extra.items() if k not in ("mgain", "again")}
    x = a["x"]
    n = x.shape[0] * x.shape[1]
    ix = a["idx"].reshape(-1)
    r = a["routed"].reshape(-1, D).astype(mx.float32)
    wt = a["prob"].reshape(-1, 1)
    scatter = (mx.arange(256)[:, None] == ix[None, :]).astype(mx.float32)
    parts = dict(
        ax=a["ax"].astype(mx.float32).sum((0, 1)),
        routed=scatter @ (wt * r),
        hits=scatter.sum(-1),
        routed_e=scatter @ ((wt * r) ** 2).sum(-1),
        shared=a["shared"].astype(mx.float32).reshape(-1, D).sum(0),
        shared_e=mx.sum(a["shared"].astype(mx.float32) ** 2),
        heads=a["heads"].astype(mx.float32).sum((0, 1)),
        heads2=(a["heads"].astype(mx.float32) ** 2).sum((0, 1)),
    )
    for key in ("again", "mgain"):
        parts[key] = extra[key].reshape(-1, x.shape[1], 4, D)[::2].sum((0, 1))
    for key in ("ai", "mi"):
        parts[key] = a[key].astype(mx.float32).reshape(n, 4).sum(0)
    if "ple" in a:
        parts["ple"] = a["ple"].astype(mx.float32).reshape(n, 4, D).sum(0)
    return parts


def replay(depth=40):
    CACHE.mkdir(exist_ok=True, parents=True)
    tr = load(HOME / "trails.json")
    if tr["sha"] != sha(HOME / "ids.npy") or tr["recipe"]["weights"] != sha(
        BASE / "verified.json"
    ):
        raise ValueError("Unverified trail bank")
    ids = np.load(HOME / "ids.npy")
    assert ids.shape == (512, 128)
    spec = dict(
        source=sha(Path(__file__)), trails=tr["sha"], rows=int(ids.size // 2), batch=8
    )
    recipe = CACHE / "recipe.json"
    if recipe.exists() and load(recipe) != spec and any(CACHE.glob("L*.npz")):
        raise ValueError("Stale native trace")
    save(recipe, spec)
    t = time.monotonic()
    net, ple = lazy()
    h = mx.tile(net.embed_tokens(mx.array(ids)), (1, 1, 4))
    mx.eval(h)
    root = array(h[::2, :, :D].astype(mx.float32).mean((0, 1)))
    for i in range(depth):
        steady()
        b = net.layers[i]
        path = CACHE / f"L{i}.npz"
        receipt = path.with_suffix(".json")
        cached = (
            receipt.exists() and path.exists() and load(receipt)["hash"] == sha(path)
        )
        if not cached:
            guard(need=100 << 20, path=CACHE, reserve=2 << 30)
        nxt = []
        totals = {}
        chunks = []
        err = 0.0
        for j in range(0, len(ids), 8):
            z = mx.array(ids[j : j + 8])
            prev = h[j : j + 8]
            if cached:
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                y = native(b, prev, z)
                mx.eval(y)
            else:
                y, values = block(b, prev, z)
                if j == 0:
                    if "ple" in b:
                        b.ple.ple_embedding.schedule_host_inputs(z, None)
                    mx.eval(y, values["idx"])
                    ref = native(b, prev, z)
                    mx.eval(ref)
                    if "ple" in b:
                        b.ple.ple_embedding.schedule_host_inputs(z, None)
                    twin = native(b, prev, z)
                    mx.eval(twin)
                    same = float(mx.max(mx.abs(ref.astype(mx.float32) - twin)).item())
                    err = float(mx.max(mx.abs(ref.astype(mx.float32) - y)).item())
                    if err or same:
                        raise ValueError(("Replay mismatch", i, err, same))
                parts = summarize(values)
                totals = {k: totals.get(k, 0) + v for k, v in parts.items()}
                xx = values["x"][::2].astype(mx.float32).reshape(-1, D)
                groups = xx.reshape(-1, 64)
                s = mx.maximum(
                    mx.max(mx.abs(groups), axis=1, keepdims=True) / 127, 1e-12
                )
                q = mx.round(groups / s).astype(mx.int8)
                noise = mx.sum((q * s - groups) ** 2)
                # First odd pair of each group of 32 trails remains evaluation-only.
                dat = dict(
                    x=q.reshape(-1, D),
                    scale=s.reshape(-1, D // 64),
                    ix=values["idx"][::2].reshape(-1, 8),
                    w=values["prob"][::2].reshape(-1, 8),
                )
                if j % 32 == 0:
                    dat.update(
                        probe_x=values["x"][1:4:2].reshape(-1, D),
                        probe_ix=values["idx"][1:4:2].reshape(-1, 8),
                        probe_w=values["prob"][1:4:2].reshape(-1, 8),
                    )
                totals["noise"] = totals.get("noise", 0) + noise
                totals["energy"] = totals.get("energy", 0) + mx.sum(groups**2)
                mx.eval(y, *totals.values(), *dat.values())
                chunks.append(
                    {
                        k: array(v).astype(
                            "i1"
                            if k == "x"
                            else "u1"
                            if k.endswith("ix")
                            else "f2"
                            if k != "scale"
                            else "f"
                        )
                        for k, v in dat.items()
                    }
                )
                del values, parts, dat
            nxt.append(y)
        h = mx.concatenate(nxt)
        mx.eval(h)
        if not cached:
            data = {
                k: np.concatenate([c[k] for c in chunks if k in c]) for k in chunks[0]
            }
            data.update({k: array(v).copy() for k, v in totals.items()})
            data["root"] = root
            if not all(np.isfinite(v).all() for v in data.values()):
                raise ArithmeticError(i)
            route_error = float(np.max(abs(data["w"].astype("f").sum(1) - 1)))
            if route_error >= 0.03:
                raise ArithmeticError(("route sum", route_error))
            np.savez(path, **data)
            save(
                receipt,
                dict(
                    hash=sha(path),
                    max_error=err,
                    route_error=route_error,
                    cache_relative_mse=float(data["noise"] / data["energy"]),
                    minimum=int(data["hits"].min()),
                    unvisited=int((data["hits"] == 0).sum()),
                    ple_rows=int(ple.rows_read),
                ),
            )
            del data
        net.layers[i] = None
        del b, nxt, chunks, totals
        mx.clear_cache()
        print("replayed", i, round(time.monotonic() - t, 1), load(receipt), flush=True)
    if depth == 40:
        save(
            CACHE / "complete.json",
            dict(spec=spec, layers=[load(CACHE / f"L{i}.json") for i in range(depth)]),
        )


def data(i, probe=False):
    receipt = load(CACHE / f"L{i}.json")
    path = CACHE / f"L{i}.npz"
    if sha(path) != receipt["hash"]:
        raise ValueError("Stale capture")
    with np.load(path) as z:
        if probe:
            return {
                k: z["probe_" + k].astype("i" if k == "ix" else "f")
                for k in ("x", "w", "ix")
            }
        a = {k: z[k] for k in z.files if not k.startswith("probe")}
    a["x"] = (a["x"].reshape(-1, 64) * a.pop("scale").reshape(-1, 1)).reshape(-1, D)
    return a


if __name__ == "__main__":
    with worker():
        replay()
