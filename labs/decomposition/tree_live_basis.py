"""Cache only immutable dictionary geometry. No precomputed removal sequence."""

import sys
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
from scipy.linalg.lapack import dpotrf, dpotri
import tree_metal as m
from tree_parent import parents
from tree_pilot import branches
from tree_roots import KEYS, array, lazy, worker
from tree_run import steady, save, load, sha, OUT
from tree_lineage import ROOT
from tree_cycle import STOP

LIVE = OUT / "live"
N = 16384
RIDGE = 0.15
ANCHOR = (2 * np.arange(512) + 1) * N // 1024
UPPER = np.triu_indices(512, 1)


def precision(z):
    feat = z.astype(float)
    gram = feat.T @ feat
    gram.flat[::513] += RIDGE
    chol, err = dpotrf(gram, lower=True, overwrite_a=True, clean=False)
    assert err == 0
    h, err = dpotri(chol, lower=True, overwrite_c=True)
    assert err == 0
    h[UPPER] = h.T[UPPER]
    return np.ascontiguousarray(h)


def residual(h):
    d = h.diagonal()
    return np.maximum(0, 1 / d - RIDGE * np.einsum("ij,ij->i", h, h) / (d * d))


def signal(g, u, w):
    sig = mx.sigmoid(g)
    y = g * sig * u * w[..., None]
    slope = ((g[:, 512:] > 0) * sig[:, 512:] * u[:, 512:] * w[:, 512:, None]).sum(1) / N
    # Avoid cancellation in very predictable gates. The stored feature rows
    # are float32, all dot products for pricing residuals use float64.
    return y, slope


def measures(feat, weights):
    norm = np.sqrt(np.maximum(np.einsum("ij,ij->j", feat, feat, dtype=float), 1e-20))
    z = (feat / norm).astype("f")
    h = precision(z)
    return (
        norm,
        residual(h),
        np.einsum("ij,ij->j", weights, weights, dtype=float) * norm**2,
    )


def run(depth):
    meta = dict(
        dict_sha=sha(ROOT / "complete.json"), program=sha(Path(__file__)), ridge=RIDGE
    )
    LIVE.mkdir(exist_ok=True)
    if (LIVE / "basis.json").exists():
        assert load(LIVE / "basis.json") == meta
    save(LIVE / "basis.json", meta)
    t = time.monotonic()
    net, _ = lazy()
    columns = []
    for i in range(depth):
        if time.time() > STOP - 30:
            break
        steady()
        tick = time.monotonic()
        z = branches(ROOT, i)
        bank = net.layers[i].mlp.switch_mlp
        gain = 1 + net.layers[i].mlp_hyper_connection.hc_norm.weight.astype(
            mx.float32
        ).reshape(4, -1).mean(0)
        file = LIVE / f"basis{i}.npz"
        done = LIVE / f"basis{i}.json"
        if not done.exists():
            drive = mx.concatenate(columns) if i else None
            rows = m.routes(z)
            order = np.argsort([len(r) for r in rows], kind="stable")
            a = 0
            batch = []
            while a < 256:
                size = min(8, 256 - a)
                while size > 1 and (
                    len(rows[order[a + size - 1]]) * size > 14000 or i * size > 128
                ):
                    size //= 2
                ids = order[a : a + size]
                a += size
                ix = mx.array(ids.astype("i"))
                x, w, _ = m.batch_inputs(z, rows, ids)

                def deq(mod):
                    return mx.dequantize(
                        mod.weight[ix],
                        mod.scales[ix],
                        mod.biases[ix],
                        bits=mod.bits,
                        group_size=mod.group_size,
                        mode=mod.mode,
                    ).astype(mx.float32)

                g, u, d = [deq(getattr(bank, k)) for k in KEYS]
                y, slope = signal(x @ m.tr(g), x @ m.tr(u), w)
                reader = g * gain
                gnorm = mx.sqrt((reader * reader).sum(-1))
                if i:
                    sc = reader @ drive.T
                    idx = mx.argpartition(sc, kth=-17, axis=-1)[:, :, -17:]
                    val = mx.take_along_axis(sc, idx, axis=-1)
                    rank = mx.argsort(-val, axis=-1)
                    top = mx.take_along_axis(idx, rank, axis=-1)
                    best = mx.take_along_axis(val, rank, axis=-1)
                else:
                    top = mx.zeros((size, 512, 17), mx.int32)
                    best = mx.zeros(top.shape)
                mx.eval(y, slope, d, top, best, gnorm)
                firing = array(y)
                writes = array(d)
                moments = [
                    measures(firing[j, : 512 + len(rows[e])], writes[j])
                    for j, e in enumerate(ids)
                ]
                norm, res, energy = [np.stack(v) for v in zip(*moments)]
                batch.append(
                    (
                        norm,
                        res,
                        energy,
                        array(slope),
                        array(gnorm),
                        array(top).astype("u2"),
                        array(best),
                    )
                )
            data = {
                k: np.concatenate(v)[np.argsort(order)]
                for k, v in zip(
                    ("s", "res", "energy", "slope", "gnorm", "top", "values"),
                    zip(*batch),
                )
            }
            col, _, orient = parents(net, z, i)
            mx.eval(col, gain)
            np.savez(file, **data, gain=array(gain), orient=orient, col=array(col))
            assert all(np.isfinite(v).all() for v in data.values())
            save(done, dict(sha=sha(file), seconds=time.monotonic() - tick))
        else:
            assert sha(file) == load(done)["sha"]
            with np.load(file) as x:
                col = mx.array(x["col"])
        columns.append(col)
        net.layers[i] = None
        mx.clear_cache()
        print(
            "geometry",
            i,
            round(time.monotonic() - tick, 2),
            round(time.monotonic() - t, 2),
            flush=True,
        )


if __name__ == "__main__":
    with worker():
        run(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
