"""Compile sequential absorption exactly in chronological order. No reranking or text."""

import sys
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mlx.core as mx
from scipy.linalg import solve_triangular, solve
from scipy.sparse import coo_matrix
from tree_order import DIR
from tree_single import TRI, ROOT
from tree_pilot import branches
from tree_roots import lazy, KEYS, array, worker
from tree_run import steady, save, load, sha
import tree_parent
import tree_metal as m

TILE = 32
N = 512 // TILE


def compose(path, cut, scale, raw):
    # path[a,b] is the write that a hands to b when a goes first.
    transfer = np.eye(cut, dtype="f") - path[:cut, :cut]
    after = solve_triangular(
        transfer, path[:cut, cut:], unit_diagonal=True, check_finite=False
    )
    current = solve_triangular(
        transfer,
        raw * scale[:cut, None],
        trans="T",
        unit_diagonal=True,
        check_finite=False,
    )
    ratio = scale[:cut, None] / scale[None, cut:]
    return after.T * ratio.T, current / scale[:cut, None]


def tiles(dest, mask, blocks):
    idx = np.zeros((256, N, N), "u2")
    read = np.zeros((256, 512), "u2")
    write = np.zeros_like(read)
    chunk = [np.zeros((1, TILE, TILE), "f2")]
    start = 1
    for e in range(256):
        keep = np.flatnonzero(~mask[e])
        drop = np.flatnonzero(mask[e])
        read[e] = np.r_[keep, drop]
        write[e] = np.argsort(np.r_[drop, keep])
        if not len(drop) or not len(keep):
            continue
        b = blocks[e]
        assert b.shape == (len(keep), len(drop))
        a, c = (len(keep) + TILE - 1) // TILE, (len(drop) + TILE - 1) // TILE
        x = np.zeros((a * TILE, c * TILE), "f2")
        x[: len(keep), : len(drop)] = b
        assert np.isfinite(x).all()
        chunk.append(
            x.reshape(a, TILE, c, TILE).transpose(0, 2, 1, 3).reshape(-1, TILE, TILE)
        )
        idx[e, :a, :c] = np.arange(start, start + a * c).reshape(a, c)
        start += a * c
    np.savez(dest, index=idx, read=read, write=write, tiles=np.concatenate(chunk))
    return sha(dest)


def validate():
    rng = np.random.default_rng(41)
    for n in (1, 17, 511, 512):
        path = np.triu(rng.normal(size=(512, 512)).astype("f") * 0.02, 1)
        scale = np.exp(rng.normal(size=512)).astype("f")
        writes = rng.normal(size=(512, 16)).astype("f")
        x = scale[:, None] * writes
        for j in range(n):
            x[j + 1 :] += path[j, j + 1 :, None] * x[j]
        a, r = compose(path, n, scale, writes[:n])
        np.testing.assert_allclose(x[:n] / scale[:n, None], r, atol=2e-4, rtol=1e-4)
        np.testing.assert_allclose(
            x[n:] / scale[n:, None], writes[n:] + a @ writes[:n], atol=2e-4, rtol=1e-4
        )
    # Without ancestor transfers, repeated regularized elimination on a
    # fixed basis is the same linear map as a solve on all final survivors.
    z = rng.normal(size=(90, 60))
    c = z.T @ z
    w = rng.normal(size=(60, 12))
    y = w.copy()
    for i in range(38):
        y[i + 1 :] += (
            np.linalg.solve(c[i + 1 :, i + 1 :] + 0.15 * np.eye(59 - i), c[i + 1 :, i])[
                :, None
            ]
            * y[i]
        )
    final = (
        w[38:] + np.linalg.solve(c[38:, 38:] + 0.15 * np.eye(22), c[38:, :38]) @ w[:38]
    )
    np.testing.assert_allclose(y[38:], final, atol=1e-10)
    print("Transfer composition and sibling identity passed", flush=True)


def pack(labels):
    masks = {}
    for label in labels:
        folder = DIR / label
        assert sha(folder / "masks.npz") == load(folder / "selection.json")["sha"]
        with np.load(folder / "masks.npz") as f:
            masks[label] = f["tree"]
    net, _ = lazy()
    records = {k: [] for k in labels}
    deltas = {k: np.zeros((40 * 768, 2048), "f") for k in labels}
    queue = load(DIR / "queue.json")
    t = time.monotonic()
    for i in range(40):
        steady()
        file = DIR / f"L{i}.npz"
        assert sha(file) == queue["paths"][i]
        with np.load(file) as f:
            data = {k: f[k] for k in ("order", "scale", "steps", "parent", "beta")}
        z = branches(ROOT, i)
        bank = net.layers[i].mlp.switch_mlp
        rows = m.routes(z)
        dual = {k: {} for k in labels}
        sibling = {k: {} for k in labels}
        stats = {k: dict(paid=0, remote=0, edges=0, inherited=0) for k in labels}
        target = np.logical_or.reduce([masks[k][i].any(1) for k in labels])
        ordered = sorted(np.flatnonzero(target), key=lambda e: len(rows[e]))
        a = 0
        while a < len(ordered):
            size = min(8, len(ordered) - a)
            while size > 1 and len(rows[ordered[a + size - 1]]) * size > 14000:
                size //= 2
            ids = ordered[a : a + size]
            a += size
            ix = mx.array(np.array(ids, "i"))
            x, w, _ = m.batch_inputs(z, rows, ids)

            def unpack(mod):
                return mx.dequantize(
                    mod.weight[ix],
                    mod.scales[ix],
                    mod.biases[ix],
                    bits=mod.bits,
                    group_size=mod.group_size,
                    mode=mod.mode,
                ).astype(mx.float32)

            gate, up, down = [unpack(getattr(bank, k)) for k in KEYS]
            g = x @ m.tr(gate)
            firing = g * mx.sigmoid(g) * (x @ m.tr(up)) * w[..., None]
            unit = firing / mx.array(data["scale"][ids])[:, None, :]
            gram = m.tr(unit) @ unit
            mx.eval(gram, down)
            gram = array(gram)
            down = array(down)
            for j, e in enumerate(ids):
                order = data["order"][e].astype("i")
                path = np.zeros((512, 512), "f")
                path[TRI] = data["steps"][e]
                scale = data["scale"][e]
                for label in labels:
                    mask = masks[label][i, e]
                    n = int(mask.sum())
                    if not n:
                        continue
                    live = np.flatnonzero(~mask)
                    lost = np.flatnonzero(mask)
                    chosen = order[:n]
                    assert np.array_equal(np.sort(chosen), lost)
                    base = down[j][:, chosen].T
                    coef, current = compose(path, n, scale[order], base)
                    if n < 512:
                        dual[label][e] = coef[np.argsort(order[n:])][
                            :, np.argsort(chosen)
                        ]
                        k = gram[j][np.ix_(live, live)] + 0.15 * np.eye(
                            len(live), dtype="f"
                        )
                        rhs = gram[j][np.ix_(live, lost)]
                        sibling[label][e] = solve(
                            k, rhs, assume_a="pos", check_finite=False
                        ) * (scale[lost][None, :] / scale[live, None])
                    beta = data["beta"][e, chosen]
                    parent = data["parent"][e, chosen]
                    nonzero = beta != 0
                    st = stats[label]
                    st["inherited"] += int((np.abs(path[:n, :n]).sum(0) > 0).sum())
                    st["paid"] += int(nonzero.any(1).sum())
                    st["edges"] += int(nonzero.sum())
                    st["remote"] += int(((parent // 768 < i - 1) & nonzero).sum())
                    if nonzero.any():
                        p = parent[nonzero].astype("i")
                        assert p.max() < i * 768
                        touched, inv = np.unique(p, return_inverse=True)
                        mat = coo_matrix(
                            (beta[nonzero], (inv, np.where(nonzero)[0])),
                            shape=(len(touched), n),
                        ).tocsr()
                        deltas[label][touched] += mat @ current
        for label in labels:
            folder = DIR / label
            mask = masks[label][i]
            entry = dict(layer=i, children=int(mask.sum()), **stats[label])
            entry["dual"] = tiles(folder / f"D{i}.npz", mask, dual[label])
            entry["sibling"] = tiles(folder / f"S{i}.npz", mask, sibling[label])
            records[label].append(entry)
        print("pack", i, len(ordered), round(time.monotonic() - t, 1), flush=True)
        net.layers[i] = None
        mx.clear_cache()
    for label in labels:
        folder = DIR / label
        update = deltas[label].reshape(40, 768, 2048)
        assert np.isfinite(update).all()
        # Sparse rows are expanded only at inference.
        changed = np.where((update != 0).any(axis=2))
        np.savez(
            folder / "delta.npz",
            layer=changed[0],
            unit=changed[1],
            value=update[changed],
        )
        info = dict(
            selection=sha(folder / "masks.npz"),
            layers=records[label],
            delta=sha(folder / "delta.npz"),
            parent_norm=float(np.linalg.norm(update)),
            changed=len(changed[0]),
            queue=sha(DIR / "queue.json"),
            source=sha(Path(__file__)),
        )
        save(folder / "transport.json", info)
        save(
            folder / "complete.json",
            dict(
                transport=sha(folder / "transport.json"),
                selection=sha(folder / "selection.json"),
            ),
        )
        print("built", label, info["changed"], info["parent_norm"], flush=True)


def once():
    dest = DIR / "once-65536"
    with patch.object(tree_parent, "G", dest):
        tree_parent.fit()
    save(
        dest / "complete.json",
        dict(
            transport=sha(dest / "transport.json"),
            selection=sha(dest / "selection.json"),
        ),
    )


if __name__ == "__main__":
    validate()
    if len(sys.argv) > 1:
        with worker():
            if sys.argv[1] == "once":
                once()
            else:
                pack(sys.argv[1:])
