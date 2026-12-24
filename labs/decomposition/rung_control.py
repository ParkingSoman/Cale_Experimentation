"""Repack the original recursive path at 25% or 50% using the same ragged kernel."""

import argparse
from pathlib import Path
import numpy as np
import mlx.core as mx
from tree_pack import compose, TRI, DIR, coo_matrix
from tree_roots import matrix, array
from tree_transport import SharedEdit
from tree_run import load, sha, worker, steady
from rung_math import HOME
from rung_pack import pack
from rung_run import freeze, resident, digest
from rung_long import long_work


def run(cut, tasks):
    root = DIR / f"rec-{5242880 * cut // 100}"
    assert load(root / "selection.json")["sha"] == sha(root / "masks.npz")
    with np.load(root / "masks.npz") as f:
        mask = f["tree"]
    queue = load(DIR / "queue.json")
    engine = resident()
    delta = np.zeros((40 * 768, 2048), "f")
    banks = []
    for i, layer in enumerate(engine.model.model.layers):
        steady()
        src = DIR / f"L{i}.npz"
        if sha(src) != queue["paths"][i]:
            raise ValueError(src)
        with np.load(src) as f:
            z = {k: f[k] for k in ("order", "scale", "steps", "parent", "beta")}
        sw = layer.mlp.switch_mlp
        down = array(matrix(sw.down_proj))
        out = np.empty((int((~mask[i]).sum()), 2048), "f")
        cursor = 0
        for e in range(256):
            order = z["order"][e].astype("i")
            n = int(mask[i, e].sum())
            ids = order[:n]
            assert np.array_equal(np.sort(ids), np.flatnonzero(mask[i, e]))
            w = down[e].T
            h = w[~mask[i, e]]
            if n:
                path = np.zeros((512, 512), "f")
                path[TRI] = z["steps"][e]
                transfer, updated = compose(path, n, z["scale"][e, order], w[ids])
                h += transfer[np.argsort(order[n:])] @ w[ids]
                beta = z["beta"][e, ids]
                active = beta != 0
                if active.any():
                    sources = z["parent"][e, ids][active].astype("i")
                    assert sources.max() < i * 768
                    rows, inv = np.unique(sources, return_inverse=True)
                    m = coo_matrix(
                        (beta[active], (inv, np.where(active)[0])), shape=(len(rows), n)
                    )
                    delta[rows] += m.tocsr() @ updated
            out[cursor : cursor + len(h)] = h
            cursor += len(h)
        assert cursor == len(out)
        layer.mlp["switch_mlp"] = pack(sw, mask[i], out, np.zeros((256, 2048), "f"))
        del sw, down, out, h, w, z
        mx.clear_cache()
        print("recursive", i, flush=True)
    for i, b in enumerate(engine.model.model.layers):
        op = b.mlp.switch_mlp
        change = mx.array(delta.reshape(40, 768, 2048)[i]).astype(mx.float16)
        op.tensors["bias"] = change[512:]
        shared = b.mlp.shared_expert
        shared["down_proj"] = SharedEdit(shared.down_proj, change[:512])
        banks.append(digest(dict(shared=change[:512], **op.tensors)))
    engine.identity.update(
        legacy=sha(root / "masks.npz"), banks=banks, code=sha(Path(__file__))
    )
    dest = HOME / "runs" / f"{cut}-recursive"
    freeze(dest, engine.identity)
    long_work(engine, dest, tasks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cut", type=int, choices=[25, 50])
    p.add_argument("--tasks", nargs="+", type=int, choices=range(1, 7), default=[4])
    a = p.parse_args()
    with worker():
        run(a.cut, a.tasks)
