"""Replay actual routing with intact and rebuilt switch banks, keeping all other terms equal."""

import time
import sys
import numpy as np
import mlx.core as mx
from tree_roots import OUT, KEYS, array, lazy, save, worker
from tree_metal import fold_layer
from tree_trial import digest
from tree_run import steady


def messages(sw, z):
    blocks = []
    for j in range(0, len(z["x"]), 256):
        x, ix, w = [mx.array(z[key][j : j + 256, None, :]) for key in ("x", "ix", "w")]
        v = sw(x.astype(sw.down_proj.scales.dtype), ix.astype(mx.uint32))
        y = mx.sum(v.astype(mx.float32) * w[..., None], axis=-2)
        blocks.append(array(y[:, 0, :]))
    return np.vstack(blocks)


def measure(net, i, rows, methods, label, root=OUT / "roots32768"):
    sw = net.layers[i].mlp.switch_mlp
    original = [
        (m, {k: getattr(m, k) for k in ("weight", "scales", "biases", "bits")})
        for m in [getattr(sw, key) for key in KEYS]
    ]

    def reset():
        for m, d in original:
            for k, v in d.items():
                setattr(m, k, v)

    with np.load(OUT / "diagnostic8192" / f"L{i}.npz") as f:
        z = {k: f[k][4096:] for k in ("x", "w", "ix")}
    y = messages(sw, z)
    ref = None
    for width, kind, bits in methods:
        reset()
        steady()
        t = time.monotonic()
        forced = ref if kind in ("delete", "generic") else None
        h = fold_layer(
            net,
            i,
            root,
            width,
            kind.removesuffix("-once"),
            kind.endswith("-once"),
            forced,
            bits=bits,
        )
        if kind == "family":
            ref = h
        if forced is not None:
            assert all(np.array_equal(a, b) for a, b in zip(ref, h, strict=True))
        pred = messages(sw, z)
        base = (y * y).reshape(32, -1).sum(1)
        diff = ((y - pred) ** 2).reshape(32, -1).sum(1)
        row = dict(
            layer=i,
            kind=kind,
            bits=bits,
            width=width,
            rel=float(diff.sum() / base.sum()),
            median=float(np.median(diff / base)),
            norm=float(np.linalg.norm(pred) / np.linalg.norm(y)),
            elapsed=time.monotonic() - t,
            packed=digest(sw),
            base=base.tolist(),
            diff=diff.tolist(),
        )
        rows.append(row)
        print(
            "replay",
            i,
            kind,
            width,
            bits,
            round(row["rel"], 6),
            round(row["norm"], 6),
            round(row["elapsed"], 2),
            flush=True,
        )
        save(OUT / f"replay-{label}.json", rows)
        mx.clear_cache()
    reset()


if __name__ == "__main__":
    with worker():
        net, _ = lazy()
        label = sys.argv[1]
        rows = []
        choices = {
            "precision": [(512, "identity", b) for b in (3, 4, 6, 8)]
            + [
                (384, m, b)
                for b in (3, 4, 6, 8)
                for m in ("family", "delete", "generic")
            ],
            "ladder": [
                (w, m, 4)
                for w in (448, 384, 256, 128)
                for m in (
                    "family",
                    "delete",
                    "generic",
                    "family-once",
                    "shuffled",
                    "magnitude",
                    "reader",
                    "weak",
                )
            ],
        }
        for i in map(int, sys.argv[2:]):
            measure(net, i, rows, choices[label], label)
