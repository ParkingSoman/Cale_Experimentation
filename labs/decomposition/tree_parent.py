"""Global split credit to actual earlier writes, then a signed same-expert residual solve."""

import time
import numpy as np
import mlx.core as mx
from scipy.sparse import coo_matrix
from tree_global import ROOT, G
from tree_metal import tr, norm, solve, routes, batch_inputs
from tree_roots import array, matrix, lazy, worker, KEYS, save, sha
from tree_pilot import branches
from tree_run import steady, load

CHUNK = 16


def parents(net, z, i, inherited=None):
    # One all-tree bank with 512 shared channels and 256 routed macro-parents per depth.
    w = matrix(net.layers[i].mlp.shared_expert.down_proj).T
    if inherited is not None:
        w = w + mx.array(inherited)
    cols = mx.concatenate([w, mx.array(z["centroids"])])
    r = np.zeros((len(z["x"]), 256), dtype="f")
    np.put_along_axis(r, z["ix"].astype("i"), z["w"], axis=1)
    h = np.column_stack([z["shared"], r])
    rms = np.sqrt((h * h).mean(0))
    oriented = rms * np.sign(h.mean(0))
    return cols * mx.array(oriented[:, None]), h.T.astype("f2"), oriented


def publish(i, outputs, mask, tag):
    groups = (mask.sum(-1) + CHUNK - 1) // CHUNK
    ng = max(int(groups.max()), 1)
    idx = np.zeros((256, ng), dtype="i")
    dst = np.argsort(~mask, kind="stable", axis=1)[:, : ng * CHUNK].astype("i")
    b = [np.zeros((1, 512, CHUNK), dtype="f2")]
    p = 1
    for e, n in enumerate(groups):
        if n:
            idx[e, :n] = np.arange(p, p + n)
            p += n
            b.append(outputs[e])
    path = G / f"{tag}{i}.npz"
    np.savez(path, blocks=np.concatenate(b), index=idx, channels=dst)
    return sha(path)


def layer(net, i, z, mask, pw, history, oriented, delta, prior=None):
    rows = routes(z)
    bank = net.layers[i].mlp.switch_mlp
    counts = mask.sum(1)
    width = (counts + CHUNK - 1) // CHUNK * CHUNK
    order = np.array(sorted(np.flatnonzero(counts), key=lambda e: len(rows[e])))
    channels = np.argsort(~mask, kind="stable", axis=1).astype("i")
    sib = {}
    full = {}
    if i:
        gain = 1 + net.layers[i].mlp_hyper_connection.hc_norm.weight.astype(
            mx.float32
        ).reshape(4, -1).mean(0)
        drive = (mx.concatenate(pw) * gain * 128).astype(mx.float16)
        mx.eval(drive)
    a = 0
    fixed = 0
    far = 0
    total = 0
    all_ids = []
    all_beta = []
    all_src = []
    while a < len(order):
        size = min(8, len(order) - a)
        while size > 1 and (
            len(rows[order[a + size - 1]]) * size > 14000
            or width[order[a : a + size]].max() * size * max(i, 1) > 40000
        ):
            size //= 2
        ids = order[a : a + size]
        a += size
        ix = mx.array(ids.astype("i"))
        x, w, _ = batch_inputs(z, rows, ids)

        def unq(mod):
            return mx.dequantize(
                mod.weight[ix],
                mod.scales[ix],
                mod.biases[ix],
                bits=mod.bits,
                group_size=mod.group_size,
                mode=mod.mode,
            ).astype(mx.float32)

        gate, up, down = [unq(getattr(bank, k)) for k in KEYS]
        g = x @ tr(gate)
        u = x @ tr(up)
        sig = mx.sigmoid(g)
        firing = g * sig * u * w[..., None]
        scale = norm(firing, 1)
        unit = firing / scale[:, None, :]
        n = int(width[ids].max())
        valid = np.arange(n)[None, :] < counts[ids, None]
        d = mx.array(channels[ids, :n])
        live = mx.array(~mask[ids] if prior is None else ~(mask[ids] | prior.cut[ids]))
        dd = mx.take_along_axis(scale, d, axis=1)
        zd = (
            mx.take_along_axis(unit, d[:, None, :], axis=2)
            * mx.array(valid)[:, None, :]
        )
        zk = unit * live[:, None, :]
        if i:
            # Match units before splitting. Select four positive, activation-scaled
            # parent pushes from EVERY preceding layer, including remote skips.
            query = mx.take_along_axis(gate, d[..., None], axis=1)
            sc = query.astype(mx.float16) @ drive.T
            top = mx.argpartition(sc, kth=-4, axis=-1)[:, :, -4:]
            val = mx.maximum(
                mx.take_along_axis(sc, top, axis=2).astype(mx.float32) / 128, 0
            )
            shares = val / mx.maximum(mx.sum(val, axis=-1, keepdims=True), 1e-20)
            # P(open) * mean(route * sigmoid * up | open) generalizes the
            # original ReLU p_fire factor to the gated product in signed units.
            actual = (
                (g[:, 512:, :] > 0) * sig[:, 512:, :] * u[:, 512:, :] * w[:, 512:, None]
            )
            slope = mx.take_along_axis(mx.sum(actual, axis=1) / len(z["x"]), d, axis=1)
            budget = slope * mx.max(val, axis=2) * mx.array(valid)
            coef = shares * budget[..., None]
            inherited = tr(down) if prior is None else prior.inherit(ids, tr(down))
            writes = mx.take_along_axis(inherited, d[..., None], axis=1)
            mx.eval(top, coef, writes)
            parent_ids = array(top).astype("i")
            amp = array(coef)
            basis = oriented[parent_ids]
            beta = np.divide(amp, basis, out=np.zeros_like(amp), where=basis != 0)
            assert np.isfinite(beta).all()
            pi = parent_ids[valid]
            bv = beta[valid]
            all_ids.append(pi)
            all_beta.append(bv)
            all_src.append(
                np.column_stack((np.repeat(ids, counts[ids]), channels[ids, :n][valid]))
            )
            nonzero = bv != 0
            total += int(nonzero.sum())
            far += int(((pi // 768 < i - 1) & nonzero).sum())
            fixed += int(nonzero.any(1).sum())
            if nonzero.any():
                # Accumulate the parent-side outgoing edit once. No old parent
                # output is subtracted, and no other layer has seen this edit yet.
                mat = coo_matrix(
                    (bv[nonzero], (pi[nonzero], np.where(nonzero)[0])),
                    shape=(i * 768, len(bv)),
                ).tocsr()
                touched = np.unique(pi[nonzero])
                delta[touched] += mat[touched] @ array(writes)[valid]
            # Subtract the actual predicted parent message in the sibling solve,
            # on identical rows and weighted units. No parent is credited twice.
            correction = np.zeros(zd.shape, dtype="f")
            anchors = (2 * np.arange(512) + 1) * len(z["x"]) // 1024
            for j, e in enumerate(ids):
                roots = np.concatenate([anchors, rows[e] // 8])
                k = int(counts[e])
                if len(rows[e]) == 0:
                    continue
                for v in range(4):
                    correction[j, : len(roots), :k] += (
                        history[parent_ids[j, :k, v][None, :], roots[:, None]]
                        * beta[j, None, :k, v]
                    )
            target = zd - mx.array(correction) / dd[:, None, :]
        else:
            target = zd
        rhs = tr(zk) @ mx.concatenate([zd, target], axis=-1)
        b = solve(tr(zk) @ zk, rhs)
        b = (
            b
            * mx.concatenate([dd, dd], axis=1)[:, None, :]
            / scale[:, :, None]
            * live[:, :, None]
        )
        out = array(b.astype(mx.float16))
        assert np.isfinite(out).all()
        for j, e in enumerate(ids):
            n1 = int(width[e])
            for off, dest in ((0, sib), (n, full)):
                dest[e] = (
                    out[j, :, off : off + n1]
                    .reshape(512, -1, CHUNK)
                    .transpose(1, 0, 2)
                    .copy()
                )
    if all_ids:
        np.savez(
            G / f"edges{i}.npz",
            source=np.concatenate(all_src),
            parent=np.concatenate(all_ids),
            beta=np.concatenate(all_beta),
        )
    if prior is not None:
        sib = prior.compose(mask, sib, "S")
        full = prior.compose(mask, full, "D")
        merged = mask | prior.cut
    else:
        merged = mask
    return dict(
        children=int(mask.sum()),
        cumulative=int(merged.sum()),
        supported=fixed,
        edges=total,
        remote=far,
        sibling=publish(i, sib, merged, "S"),
        dual=publish(i, full, merged, "D"),
    )


def fit(cycle=None):
    receipt = load(G / "selection.json")
    assert receipt["sha"] == sha(G / "masks.npz")
    with np.load(G / "masks.npz") as f:
        mask = f["tree"] if cycle is None else f["increment"]
    net, _ = lazy()
    n = load(ROOT / "complete.json")["n"]
    history = np.empty((40 * 768, n), dtype="f2")
    delta = np.zeros((40 * 768, 2048), dtype="f")
    scale = np.zeros(40 * 768, dtype="f")
    pw = []
    report = []
    start = time.monotonic()
    for i in range(40):
        steady()
        if cycle is not None and i >= cycle.depth:
            assert not mask[i].any()
            row = dict(
                children=0,
                cumulative=0,
                supported=0,
                edges=0,
                remote=0,
                sibling=publish(i, {}, mask[i], "S"),
                dual=publish(i, {}, mask[i], "D"),
            )
            report.append(row)
            net.layers[i] = None
            continue
        z = branches(ROOT, i)
        prior = None if cycle is None else cycle.bank(i)
        row = layer(net, i, z, mask[i], pw, history, scale, delta, prior)
        sl = slice(i * 768, (i + 1) * 768)
        cols, h, s = parents(net, z, i, None if cycle is None else cycle.shared(i))
        mx.eval(cols)
        pw.append(cols)
        history[sl] = h
        scale[sl] = s
        report.append(row)
        print(
            "broadcast",
            i,
            row["children"],
            row["supported"],
            row["remote"],
            round(time.monotonic() - start, 1),
            flush=True,
        )
        net.layers[i] = None
        mx.clear_cache()
    assert np.isfinite(delta).all()
    if cycle is not None:
        delta += cycle.delta.reshape(delta.shape)
    np.save(G / "delta.npy", delta.reshape(40, 768, 2048))
    save(
        G / "transport.json",
        dict(selection=receipt["sha"], layers=report, delta=sha(G / "delta.npy")),
    )


if __name__ == "__main__":
    with worker():
        fit()
