"""One graph-selected family. Full route history, signed residual, matched masks."""

from pathlib import Path
import numpy as np
from rung_prices import OUT, HOME, sha, cache_path
from tree_run import save, load, worker
from scipy.linalg import solve

G = HOME / "graph"


def routes(i):
    with np.load(cache_path(i)) as z:
        a = np.zeros((len(z["ix"]), 256), "f")
        a[np.arange(len(a))[:, None], z["ix"]] = z["w"]
    return a


def discover(mask):
    assert mask.sum() == 2621440
    assert sha(G / "graph.npz") == load(G / "complete.json")["sha"]
    with np.load(G / "graph.npz") as f:
        ix, depth, op, ve = [f[k] for k in ("index", "depth", "opener", "veto")]
    nodes = np.flatnonzero(ix[:, 0] == 4).reshape(40, 257)
    use = np.c_[~mask[1:].all(2), np.ones(39, bool)]
    votes = np.bincount(np.r_[op[use], ve[use]], minlength=len(ix))
    # The shared writer can broadcast unconditionally. Prefer a child with many
    # independent surviving listeners, with both missing and kept channels.
    ok = (ix[op[:, :256], 2] == 256) & mask[1:].any(2) & use[:, :256]
    targets = nodes[1:, :256][ok]
    child = targets[votes[targets].argmax()]
    _, i, e = ix[child]
    parent = op[i - 1, e]
    p = int(ix[parent, 1])
    read = np.zeros((40, 257), int)
    read[1:] = use * ((op == child).astype(int) - (ve == child).astype(int))
    first = int(np.nonzero(read)[0].min())
    assert p < i < first
    # True siblings under the same opener, anywhere causally before the first read.
    # Include retained channels of the target, plus the closest peers by co-routing.
    a = routes(i)[:, e].copy()
    peers = []
    for j in range(p + 1, first):
        v = np.flatnonzero((op[j - 1, :256] == parent) & use[j - 1, :256])
        if not len(v):
            continue
        r = routes(j)[:, v]
        cos = (a @ r) / np.maximum(np.linalg.norm(a) * np.linalg.norm(r, axis=0), 1e-15)
        for k, x in zip(v, cos):
            if (j, k) != (i, e) and x > 0:
                peers.append((float(x), int(j), int(k)))
    peers = sorted(peers, reverse=True)[:3]

    def ident(node):
        return [int(ix[node, 1]), int(ix[node, 2]), float(depth[node])]

    info = dict(
        parent=ident(parent),
        child=ident(child),
        peers=[ident(nodes[j, k]) + [score] for score, j, k in peers],
        open=int((read > 0).sum()),
        veto=int((read < 0).sum()),
        listeners=[
            [int(j), int(k), int(read[j, k])] for j, k in zip(*np.nonzero(read))
        ],
    )
    return info, read


def transfer(a, k, y, ridge):
    """y is the missing gated write in deleted-channel coordinates.
    Last column of k is route mass, an unpenalized conditional intercept.
    """

    def fit(x, t, d):
        return solve(x.T @ x + np.diag(d), x.T @ t, assume_a="pos")

    reg = np.maximum(np.sum(a * a, axis=0), 1e-15)
    beta = fit(a, y, reg)
    first = fit(k, y, ridge)
    residual = y - a @ beta
    final = fit(k, residual, ridge)
    return beta, first, final


def plan(mask, info, net):
    import mlx.core as mx
    from rung_stream import Stream
    from rung_graph import experts
    from tree_roots import paths, array
    from rung_cache import fitdata
    from tree_run import steady

    p, _, _ = info["parent"]
    i, e, _ = info["child"]
    group = [(i, e)] + [(j, k) for j, k, _, _ in info["peers"]]
    # Only regenerate absent fitting data up to the latest feature origin.
    source = Stream(net)
    features = {}
    for j in range(max(x[0] for x in group) + 1):
        b = net.layers[j]
        if j < source.stop:
            steady()
            z = source.step(j, b)
        elif j in {p, *[x[0] for x in group]}:
            z = fitdata(j)
        else:
            continue
        if j == p:
            h = mx.array(z["x"]).astype(b.mlp.switch_mlp.down_proj.scales.dtype)
            a = array(paths(b.mlp, h)[3].astype(mx.float32)).copy()
        for l, k in group:
            if l != j:
                continue
            row, s = np.where(z["ix"] == k)
            w = z["w"][row, s].astype("f")
            g, u, d = experts(b.mlp.switch_mlp, [k])
            x = mx.array(z["x"][row]).astype(mx.float32)
            gate = x @ g[0].T
            v = array((gate * mx.sigmoid(gate)) * (x @ u[0].T)) * w[:, None]
            features[j, k] = (row, w, v)
            if (j, k) == (i, e):
                down = array(d[0].T).copy()
    del source
    rows, w, v = features[i, e]
    drop = mask[i, e]
    y = np.zeros((len(a), drop.sum()), "f")
    y[rows] = v[:, drop]

    # A shared neuron's actual activation can predict a missing gated write.
    # Include off-route energy when selecting the correlated surviving writers.
    def strongest(z, ref, n):
        cov = z.T @ ref
        strength = (cov**2).sum(1) / np.maximum((z * z).sum(0), 1e-18)
        return np.argsort(-strength, kind="stable")[:n]

    cov = a[rows].T @ y[rows]
    parent_ids = np.argsort(
        -np.sum(cov**2, axis=1) / np.maximum((a * a).sum(0), 1e-18), kind="stable"
    )[:8]
    inputs = []
    live = []
    reg = []
    for j, k in group:
        row, weight, u = features[j, k]
        ids = np.flatnonzero(~mask[j, k])
        if (j, k) != (i, e):
            ids = ids[strongest(u[:, ids], y[row], 32)]
        z = np.zeros((len(a), len(ids)), "f")
        z[row] = u[:, ids]
        inputs.append(z)
        live.append((j, k, ids))
        centered = u - weight[:, None] * (
            (weight @ u) / np.maximum(weight @ weight, 1e-16)
        )
        reg.extend([max(float(np.sum(centered**2) / u.shape[1]), 1e-16)] * len(ids))
    intercept = np.zeros((len(a), 1), "f")
    intercept[rows, 0] = w
    x = np.column_stack(inputs + [intercept])
    selected = a[:, parent_ids]
    beta, twin, final = transfer(selected, x, y, np.r_[reg, 0.0])
    removed = down[drop]

    def updates(coeff):
        result = {}
        offset = 0
        for j, k, ids in live:
            result[j, k] = (
                ids,
                (coeff[offset : offset + len(ids)] @ removed).astype("f"),
            )
            offset += len(ids)
        return result, (coeff[-1] @ removed).astype("f")

    parent = np.zeros((a.shape[1], down.shape[1]), "f")
    parent[parent_ids] = beta @ removed
    trace = dict(
        parent_ids=parent_ids.tolist(),
        rows=len(rows),
        dropped=int(drop.sum()),
        siblings=x.shape[1] - 1,
        negative=int((final[:-1] < 0).sum()),
        positive=int((final[:-1] > 0).sum()),
        residual_refit_change=float(np.linalg.norm(final - twin)),
        offroute_fraction=float(
            1
            - np.linalg.norm((selected @ beta)[rows]) ** 2
            / np.linalg.norm(selected @ beta) ** 2
        ),
    )
    return parent, updates(twin), updates(final), trace


def apply_layer(b, h, ids, drop, delta, edits):
    import mlx.core as mx
    from tree_transport import SharedEdit, Projection
    from rung_capture import block
    from rung_graph import experts

    mlp = b.mlp
    sw = mlp.switch_mlp
    old = mlp.shared_expert.down_proj
    pruned = Projection(sw, drop)

    def edited(x, idx):
        out = pruned(x, idx)
        for k, channels, write, bias in edits:
            g, u, _ = experts(sw, [k])
            q = x.astype(mx.float32)
            rows = mx.array(channels.astype("i"))
            t = q @ g[0, rows].T
            h = t * mx.sigmoid(t) * (q @ u[0, rows].T)
            extra = h @ mx.array(write) + mx.array(bias)
            out = out + mx.where(
                (idx == k)[..., None], extra[..., None, :].astype(out.dtype), 0
            )
        return out

    mlp["switch_mlp"] = edited
    if delta is not None:
        mlp.shared_expert["down_proj"] = SharedEdit(old, mx.array(delta))
    try:
        h, s = block(b, h, ids)
        data = (s["idx"], s["prob"][..., None] * s["routed"])
        mx.eval(h, *data)
        return h, data
    finally:
        mlp["switch_mlp"] = sw
        mlp.shared_expert["down_proj"] = old


def distance(ref, trial, links, trigger):
    """Align live top-8 writes by expert ID, including gained and lost routes."""
    import mlx.core as mx

    ids, w = ref
    alt, t = trial
    pair = ids[..., None] == alt[..., None, :]
    aligned = mx.take_along_axis(t, mx.argmax(pair, axis=-1)[..., None], axis=-2)
    err = (
        (w - mx.where(pair.any(-1)[..., None], aligned, 0)).astype(mx.float32) ** 2
    ).sum(-1)
    new = (t.astype(mx.float32) ** 2).sum(-1) * (~pair.any(-2))
    power = (w.astype(mx.float32) ** 2).sum(-1)
    a = mx.array(links)[ids]
    c = mx.array(links)[alt]
    query = trigger[..., None]
    out = []
    for sign in (1, -1, 0):
        for active in (True, False):
            hit = (a == sign) & (query == active)
            extra = (c == sign) & (query == active)
            out.extend(
                [
                    (hit * err).sum() + (new * extra).sum(),
                    (hit * power).sum(),
                    hit.sum(),
                ]
            )
    return np.array(mx.stack(out).astype(mx.float32)).reshape(3, 2, 3).astype(float)


def verify(net, mask, info, read, coeff):
    import mlx.core as mx
    from tree_run import steady

    parent, twin, final, trace = coeff
    p = info["parent"][0]
    i, e = info["child"][:2]
    end = int(np.nonzero(read)[0].max())
    shuffled = np.random.default_rng(9700).permutation(parent)
    arms = dict(
        reference=(None, None),
        deletion=(None, None),
        siblings=(None, twin),
        fixed=(parent, twin),
        refit=(parent, final),
        shuffled=(shuffled, final),
    )
    # All controls execute the same quantized native tensors. Restore only the
    # target family's deleted activations for the reference. Never remap routes.
    trails = np.arange(1, 129, 2)
    ids = mx.array(np.load(HOME / "ids.npy")[trails])
    h = mx.tile(net.embed_tokens(ids), (1, 1, 4))
    mx.eval(h)
    states = dict.fromkeys(arms, h)
    del h
    result = {k: {} for k in arms}
    hits = []
    seen = set()
    for j in range(end + 1):
        b = net.layers[j]
        steady()
        upcoming = {k: [] for k in arms}
        for r in range(0, len(trails), 8):
            rows = slice(r, r + 8)
            for label, (d, pack) in arms.items():
                if j < p and label != "reference":
                    upcoming[label].append(upcoming["reference"][-1])
                    continue
                edits = []
                if pack is not None:
                    for (l, k), (ch, wr) in pack[0].items():
                        if l == j:
                            edits.append(
                                (k, ch, wr, pack[1] if (l, k) == (i, e) else 0.0)
                            )
                drop = mask[j].copy()
                if j == i and label == "reference":
                    drop[e] = False
                h, state = apply_layer(
                    b,
                    states[label][rows],
                    ids[rows],
                    drop,
                    d if j == p else None,
                    edits,
                )
                upcoming[label].append(h)
                if label == "reference":
                    ref = state
                    if j == i:
                        hits.append((ref[0] == e).any(-1))
                        mx.eval(hits[-1])
                    if read[j].any():
                        seen.update(
                            (j, int(k))
                            for k in np.unique(np.asarray(ref[0]))
                            if read[j, k]
                        )
                if j >= p:
                    trigger = (
                        hits[r // 8]
                        if j >= i
                        else mx.zeros(ids[rows].shape, dtype=mx.bool_)
                    )
                    bucket = result[label].setdefault(j, np.zeros((3, 2, 3)))
                    bucket += distance(ref, state, read[j], trigger)
        states = {
            k: mx.concatenate(v)
            for k, v in upcoming.items()
            if j >= p or k == "reference"
        }
        mx.eval(*states.values())
        if j < p:
            states = dict.fromkeys(arms, states["reference"])
        net.layers[j] = None
        mx.clear_cache()
        print("family replay", j, len(seen), flush=True)
    summary = {}
    for k, table in result.items():
        z = sum(table.values())
        related = z[:2].sum(0)
        summary[k] = dict(
            descendants=float(related[:, 0].sum()),
            on=float(related[0, 0]),
            off=float(related[1, 0]),
            unrelated=float(z[2, :, 0].sum()),
            normalized=float(related[:, 0].sum() / related[:, 1].sum()),
        )
    assert (
        not summary["reference"]["descendants"]
        and not summary["reference"]["unrelated"]
    )
    return dict(
        trails=trails.tolist(),
        triggers=int(mx.concatenate(hits).sum().item()),
        observed_links=len(seen),
        metrics=summary,
        breakdown={
            k: {str(j): v.tolist() for j, v in z.items()} for k, z in result.items()
        },
    )


def run(name):
    import gc
    import mlx.core as mx
    from tree_roots import lazy

    path = OUT / f"{name}.npz"
    assert sha(path) == load(path.with_suffix(".json"))["sha"]
    mask = np.load(path)["drop"]
    info, read = discover(mask)
    print({k: v for k, v in info.items() if k != "listeners"}, flush=True)
    recipe = dict(
        source=sha(Path(__file__)),
        mask=sha(path),
        graph=sha(G / "graph.npz"),
        family=info,
    )
    root = OUT / f"{name}-family"
    root.mkdir(exist_ok=True)
    net, ple = lazy()
    archive = root / "coefficients.npz"
    if (root / "fit.json").exists():
        r = load(root / "fit.json")
        assert r["recipe"] == recipe and r["hash"] == sha(archive)
        with np.load(archive) as z:

            def readout(k):
                return (
                    {
                        (j, e): (z[f"id{n}"], z[f"{k}{n}"])
                        for n, (j, e) in enumerate(r["keys"])
                    },
                    z[k],
                )

            coeff = (z["parent"], readout("twin"), readout("final"), r["trace"])
    else:
        coeff = plan(mask, info, net)
        parent, twin, final, trace = coeff
        t = dict(parent=parent, twin=twin[1], final=final[1])
        for n, key in enumerate(twin[0]):
            t[f"id{n}"], t[f"twin{n}"] = twin[0][key]
            t[f"final{n}"] = final[0][key][1]
        np.savez_compressed(archive, **t)
        save(
            root / "fit.json",
            dict(recipe=recipe, trace=trace, keys=list(twin[0]), hash=sha(archive)),
        )
    gc.collect()
    mx.clear_cache()
    print("fit", coeff[-1], flush=True)
    metrics = verify(net, mask, info, read, coeff)
    save(root / "held.json", dict(fit=sha(root / "fit.json"), **metrics))
    print(metrics["metrics"], flush=True)


if __name__ == "__main__":
    with worker():
        run("per-route")
