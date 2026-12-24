"""Matched local replay. Propagate earlier per-child delta along a unit skip here only.
The full-model probe in tree_transport instead edits actual upstream blocks.
"""

import sys
import time
import numpy as np
import mlx.core as mx
from tree_transport import G, Projection, worker, OUT, save, check
from tree_roots import lazy, matrix, array
from tree_run import steady
from tree_replay import messages


def compare(layers, count):
    net, _ = lazy()
    with np.load(G / "masks.npz") as f:
        masks = dict(f)
    out = []
    t = time.monotonic()
    previous = []
    for i in range(max(layers) + 1):
        steady()
        sw = net.layers[i].mlp.switch_mlp
        with np.load(OUT / "diagnostic8192" / f"L{i}.npz") as f:
            z = {k: f[k][-count:] for k in ("x", "w", "ix", "shared")}
        if i in layers:
            base = messages(sw, z)
            ref = float((base**2).sum())
            row = dict(layer=i, n=count, ref2=ref)
            bias = np.zeros_like(base)
            if i and (G / f"edges{i}.npz").exists():
                with np.load(G / f"edges{i}.npz") as f:
                    src, p, coeff = f["source"], f["parent"], f["beta"]
                past = np.concatenate(previous, axis=0)
                # The direct broadcast is the same vector whether or not the
                # downstream recipient's expert happens to be selected here.
                for a in range(0, 256, 8):
                    sub = (src[:, 0] >= a) & (src[:, 0] < a + 8)
                    if not sub.any():
                        continue
                    e, j = src[sub].T
                    w = array(matrix(sw.down_proj, a, a + 8))[e - a, :, j]
                    b = (past[p[sub]] * coeff[sub, :, None]).sum(axis=1)
                    bias += b.T @ w
            for arm in ("dual", "sibling", "prune", "energy", "layer_energy"):
                mask = masks["tree" if arm in ("dual", "sibling", "prune") else arm][i]
                data = None
                if arm in ("dual", "sibling"):
                    with np.load(G / f"{arm[0].upper()}{i}.npz") as f:
                        data = dict(f)
                op = Projection(sw, mask, data)
                if arm == "dual":
                    row["audit"] = check(sw, op, i)
                op.down_proj = sw.down_proj
                y = messages(op, z)
                if arm == "dual":
                    y += bias
                row[arm] = float(((base - y) ** 2).sum()) / ref
            row["parent_signal"] = float((bias * bias).sum()) / ref
            print(
                "matched",
                i,
                *[
                    round(row[k], 8)
                    for k in (
                        "dual",
                        "sibling",
                        "prune",
                        "energy",
                        "layer_energy",
                        "parent_signal",
                    )
                ],
                round(time.monotonic() - t, 1),
                flush=True,
            )
            out.append(row)
            save(G / f"replay{count}.json", out)
        r = np.zeros((count, 256), dtype="f")
        np.put_along_axis(r, z["ix"].astype("i"), z["w"], axis=1)
        previous.append(np.column_stack([z["shared"], r]).T)
        net.layers[i] = None
        mx.clear_cache()


if __name__ == "__main__":
    with worker():
        compare(list(map(int, sys.argv[2:])) or range(40), int(sys.argv[1]))
