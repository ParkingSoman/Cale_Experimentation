"""Global ragged channel selection. Labels, evaluation prompts, and answers are unavailable."""

from pathlib import Path
import time
import numpy as np
import mlx.core as mx
from tree_roots import lazy, array
from tree_run import worker, steady, sha, save, load
from tree_heap import merge
from rung_capture import data
from rung_graph import graph, GRAPH, activity, batches, observations
from rung_math import HOME, orders, BUDGETS, RULES

RANK = HOME / "rank"


def ancestry():
    if load(GRAPH / "complete.json")["sha"] != sha(GRAPH / "graph.npz"):
        raise ValueError("Graph mismatch")
    desc = []
    for i in range(40):
        f = GRAPH / f"L{i}.npz"
        if sha(f) != load(f.with_suffix(".json"))["hash"]:
            raise ValueError(f)
        with np.load(f) as z:
            desc.append(dict(z))
    info, blocks = graph(desc)
    with np.load(GRAPH / "graph.npz") as r:
        for k in r.files:
            if k in info:
                np.testing.assert_array_equal(info[k], r[k])
    return desc, info, blocks


def links(i, z, info, blocks):
    kind, level, _ = info["index"].T
    current = np.flatnonzero((kind == 4) & (level == i))
    # Conditional transfers only enter through these expert nodes.
    later = np.flatnonzero((level > i) & (kind >= 2))
    slab = np.zeros((len(current), len(level)), dtype="f")
    for p in blocks:
        start = p.shape[1]
        if start > current[-1]:
            slab[:, start : start + len(p)] = p[:, current].T
    credit = slab[:, later] * info["value"][later]
    np.testing.assert_allclose(
        credit.sum(1), info["value"][current] - 512, atol=1e-4, rtol=1e-5
    )
    out = np.einsum("ncd,c->nd", info["read"][later], z["mi"])
    # Reduce streams at the target, not at the writer.
    prev = np.flatnonzero((np.arange(len(kind)) < current[0]) & (kind != 3))
    emit = np.einsum("ncd,cd->nd", info["write"][prev], z["mgain"])
    routers = np.flatnonzero((kind == 3) & (level == i))
    local = next(p for p in blocks if p.shape[1] == current[0])
    return dict(
        prev=prev,
        emitted=mx.array(emit),
        prior=mx.array(info["depth"][prev].astype("f")),
        router=mx.array(info["depth"][routers].astype("f")),
        router_share=mx.array(local[np.arange(256), routers]),
        readers=mx.array(out),
        credit=mx.array(credit.astype("f")),
    )


def micro(weights, li, ids, scale):
    g, u, d = weights
    # Tile all past writers and all downstream readers. No cross-expert channel square.
    count, width, _ = g.shape
    rows = mx.array(ids.astype("i"))
    total = mx.zeros((count, width))
    dep = mx.zeros_like(total)
    val = mx.ones_like(total)

    def direction(w):
        return w / mx.maximum(mx.linalg.norm(w, axis=-1, keepdims=True), 1e-20)

    def project(x, y):
        # BF16 products use the source precision. Accumulate votes in float32.
        prod = x.reshape(-1, x.shape[-1]).astype(mx.bfloat16) @ y.astype(mx.bfloat16).T
        return prod.astype(mx.float32).reshape(count, width, -1)

    gate = direction(g)
    up = direction(u)
    for start in range(0, len(li["prev"]), 2048):
        sl = slice(start, start + 2048)
        h = li["emitted"][sl]
        drive = mx.abs(project(gate, h)) + mx.abs(project(up, h))
        total = total + drive.sum(-1)
        dep = dep + (drive @ li["prior"][sl])
        mx.eval(total, dep)
    r = li["router_share"][rows, None]
    depth = 1 + (1 - r) * dep / mx.maximum(total, 1e-25) + r * li["router"][rows, None]
    # Each downstream node votes once. Within a macro edge distribute that
    # exact vote among channels by RMS firing times projected read magnitude.
    for start in range(0, li["readers"].shape[0], 2048):
        sl = slice(start, start + 2048)
        power = mx.abs(project(d, li["readers"][sl])) * scale[..., None]
        denom = power.sum(1, keepdims=True)
        fraction = mx.where(denom > 0, power / mx.maximum(denom, 1e-30), 1 / width)
        val = val + (fraction * li["credit"][rows, None, sl]).sum(2)
        mx.eval(val)
    return depth, val


def sufficient(z, rows):
    # Never interpret absent observations as low importance. Require two effective
    # observations in each independent half of the fitting trajectories.
    safe = []
    for r in rows:
        w = z["w"].ravel()[r].astype(float)
        ok = True
        for f in (0, 1):
            a = w[((r // 8 // 128 // 2) % 2) == f] ** 2
            ok &= a.size >= 2 and a.sum() ** 2 >= 2 * (a @ a)
        safe.append(ok)
    return np.array(safe)


def rank_layer(layer, z, li):
    rows = observations(z)
    good = sufficient(z, rows)
    result = {
        k: np.empty((256, 512), "f")
        for k in ("value", "depth", "energy", "negative", "blind", "guided")
    }
    for rule in RULES:
        result[rule + "_order"] = np.empty((256, 512), "u2")
    for ids in batches(rows):
        g, u, d, t, up, a, w = activity(z, rows, layer.mlp.switch_mlp, ids)
        avg = mx.sum(a * w * w, axis=1, keepdims=True) / mx.maximum(
            (w * w).sum(1, keepdims=True), 1e-20
        )
        x = (a - avg) * w
        e = (a * w) ** 2
        scale = mx.sqrt(e.sum(1))
        depth, value = micro((g, u, d), li, ids, scale)
        result["value"][ids] = array(value)
        np.testing.assert_allclose(
            result["value"][ids].sum(1, dtype=float),
            512 + array(li["credit"])[ids].sum(1, dtype=float),
            rtol=5e-5,
        )
        result["depth"][ids] = array(depth)
        result["energy"][ids] = array(e.sum(1) * (d * d).sum(2))
        result["negative"][ids] = array(
            (e * (t < 0)).sum(1) / mx.maximum(e.sum(1), 1e-20)
        )
        # No calibration rows are invented for an unsupported family.
        good[ids] &= np.all(array(scale) > 0, axis=1)
        prices = orders(
            array(mx.swapaxes(x, 1, 2) @ x),
            array(d @ mx.swapaxes(d, 1, 2)),
            array(value),
        )
        for rule, (order, cost) in prices.items():
            result[rule][ids] = cost
            result[rule + "_order"][ids] = order
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ArithmeticError("bad prices")
    result["eligible"] = good
    return result


def masks():
    outputs = {}
    for rule in RULES:
        orders_ = []
        prices = []
        safe = []
        for i in range(40):
            path = RANK / f"L{i}.npz"
            if load(path.with_suffix(".json"))["hash"] != sha(path):
                raise ValueError(path)
            with np.load(path) as f:
                orders_.append(f[rule + "_order"])
                prices.append(f[rule])
                safe.append(f["eligible"])
        order = np.concatenate(orders_)
        cost = np.concatenate(prices)
        eligible = np.concatenate(safe)
        cost[~eligible] = np.inf
        capacity = int(eligible.sum()) * 512
        seq, price = merge(
            cost, order, min(capacity, int(order.size * max(BUDGETS) / 100))
        )
        assert np.isfinite(price).all() and len(np.unique(seq)) == len(seq)
        outputs[rule] = seq
        np.savez(RANK / f"{rule}.npz", seq=seq, prices=price)
    report = {}
    for cut in BUDGETS:
        k = int(order.size * cut / 100)
        if k > capacity:
            report[str(cut)] = dict(blocked_by_coverage=True, capacity=capacity)
            continue
        pick = {}
        stats = {}
        for rule in RULES:
            m = np.zeros(order.size, bool)
            m[outputs[rule][:k]] = True
            m = m.reshape(40, 256, 512)
            pick[rule] = m
            stats[rule] = dict(
                layers=m.sum((1, 2)).tolist(),
                empty=int(m.all(2).sum()),
                intact=int((~m.any(2)).sum()),
            )
        path = RANK / f"cut-{cut}.npz"
        np.savez_compressed(path, **pick)
        report[str(cut)] = dict(
            **stats,
            sha=sha(path),
            removed=k,
            overlap=int((pick["blind"] & pick["guided"]).sum()),
            text=35037607076 - k * 6144,
            ple=20480458752,
        )
        print("cut", cut, report[str(cut)]["overlap"] / k, flush=True)
    save(
        RANK / "masks.json",
        dict(capacity=capacity, report=report, recipe=sha(RANK / "recipe.json")),
    )


def build():
    RANK.mkdir(exist_ok=True, parents=True)
    recipe = RANK / "recipe.json"
    spec = dict(
        source=sha(Path(__file__)),
        kernel=sha(HOME / "order.dylib"),
        graph=sha(GRAPH / "complete.json"),
        algebra=sha(Path(__file__).with_name("rung_math.py")),
    )
    if recipe.exists() and load(recipe) != spec:
        raise ValueError("Stale ranking")
    save(recipe, spec)
    tick = time.monotonic()
    desc, info, p = ancestry()
    net, _ = lazy()
    for i in range(40):
        steady()
        f = RANK / f"L{i}.npz"
        if not f.with_suffix(".json").exists():
            li = links(i, desc[i], info, p)
            out = rank_layer(net.layers[i], data(i), li)
            np.savez(f, **out)
            save(
                f.with_suffix(".json"),
                dict(
                    hash=sha(f),
                    eligible=int(out["eligible"].sum()),
                    depth=np.percentile(out["depth"], [0, 50, 100]).tolist(),
                ),
            )
            del li, out
        net.layers[i] = None
        mx.clear_cache()
        print(
            "rank",
            i,
            round(time.monotonic() - tick, 1),
            load(f.with_suffix(".json")),
            flush=True,
        )
    masks()


if __name__ == "__main__":
    with worker():
        build()
