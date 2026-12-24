"""Unequal-width SwitchGLU. Contiguous live rows, including partial boundary tiles."""

import numpy as np
import mlx.core as mx
from tree_roots import KEYS
from rung_capture import D

T = 64


class Packed:
    """One copy of each coefficient, route-conditioned intercept, no source lookup."""

    def __init__(self, tensors, formats):
        self.tensors = tensors
        self.formats = formats
        offsets = tensors["offsets"]
        starts = offsets[:-1]
        ends = offsets[1:]
        n = mx.max((ends + T - 1) // T - starts // T).item()
        n = max(int(n), 1)
        first = starts[:, None] // T
        slots = first + mx.arange(n)[None]
        pos = slots[..., None] * T + mx.arange(T)
        self.active = (pos >= starts[:, None, None]) & (pos < ends[:, None, None])
        self.tiles = mx.where(slots * T < ends[:, None], slots, 0).astype(mx.uint32)
        mx.eval(self.tiles, self.active, *tensors.values())

    def __call__(self, x, idx):
        if idx.size > 1024:
            # Limit the [routes, tiles, D] reduction workspace.
            flat = x.reshape(-1, D)
            ix = idx.reshape(-1, idx.shape[-1])
            vals = []
            for i in range(0, len(flat), 128):
                y = self(flat[i : i + 128], ix[i : i + 128])
                mx.eval(y)
                vals.append(y)
            return mx.concatenate(vals).reshape(*idx.shape, D)
        routes = idx.reshape(-1)
        rhs = self.tiles[routes]
        lhs = mx.broadcast_to(
            (mx.arange(idx.size, dtype=mx.uint32) // idx.shape[-1])[:, None], rhs.shape
        )

        def op(k, z, src):
            w, s, b = [
                self.tensors[k + "." + f] for f in ("weight", "scales", "biases")
            ]
            return mx.gather_qmm(
                z,
                w,
                s,
                b,
                lhs_indices=src,
                rhs_indices=rhs,
                transpose=True,
                **self.formats[k],
            ).squeeze(-2)

        flat = x.reshape(-1, 1, D)
        g = op(KEYS[0], flat, lhs)
        u = op(KEYS[1], flat, lhs)
        hidden = mx.where(self.active[routes], g * mx.sigmoid(g) * u, 0)
        y = op(
            KEYS[2],
            hidden.reshape(-1, 1, T),
            mx.arange(rhs.size, dtype=mx.uint32).reshape(rhs.shape),
        )
        z = y.astype(mx.float32).sum(1) + self.tensors["bias"][routes]
        return z.astype(x.dtype).reshape(*idx.shape, D)


def pack(sw, drop, down, bias, bits=4):
    """down [sum(widths),D] in increasing order of original expert/channel."""
    offsets = np.r_[0, (~drop).sum(1).cumsum()].astype("i")
    ids = np.flatnonzero(~drop)
    assert len(ids) == len(down) == offsets[-1] and tuple(bias.shape) == (len(drop), D)
    extra = max(T, ((len(ids) + T - 1) // T) * T) - len(ids)
    idx = mx.array(np.pad(ids, (0, extra)).astype("i"))
    out = {"offsets": mx.array(offsets), "bias": mx.array(bias).astype(mx.float16)}
    fmt = {}
    for k in KEYS[:2]:
        mod = getattr(sw, k)
        fmt[k] = dict(bits=mod.bits, group_size=mod.group_size, mode=mod.mode)
        for field in ("weight", "scales", "biases"):
            src = getattr(mod, field)
            out[k + "." + field] = src.reshape(-1, src.shape[-1])[idx].reshape(
                -1, T, src.shape[-1]
            )
    dtype = sw.down_proj.scales.dtype
    m = mx.array(down).astype(dtype)
    if extra:
        m = mx.concatenate([m, mx.zeros((extra, D), dtype)])
    fmt[KEYS[2]] = dict(bits=bits, group_size=T, mode="affine")
    q = mx.quantize(mx.swapaxes(m.reshape(-1, T, D), 1, 2), **fmt[KEYS[2]])
    for field, v in zip(("weight", "scales", "biases"), q, strict=True):
        out[KEYS[2] + "." + field] = v
    return Packed(out, fmt)


def check():
    """Compare grouped kernel with an independent dense read of serialized arrays."""
    from tree_roots import lazy, array
    from tree_run import worker

    with worker():
        net, _ = lazy()
        sw = net.layers[0].mlp.switch_mlp
        rng = np.random.default_rng(400)
        counts = [0, 1, 15, 64, 65, 510, 511, 512]
        drop = np.arange(512)[None, :] >= np.array(counts)[:, None]
        down = rng.normal(size=(sum(counts), D)).astype("f") * 0.01
        bias = rng.normal(size=(8, D)).astype("f") * 0.01
        op = pack(sw, drop, down, bias)
        mats = []
        for k in KEYS:
            parts = [op.tensors[k + "." + f] for f in ("weight", "scales", "biases")]
            m = mx.dequantize(*parts, **op.formats[k])
            if k == KEYS[2]:
                m = mx.swapaxes(m, 1, 2)
            mats.append(m.reshape(-1, D).astype(mx.float32))
        z = mx.array(rng.normal(size=(2, 2, D)).astype("f")).astype(
            sw.gate_proj.scales.dtype
        )
        ids = mx.array(
            np.array([rng.permutation(8) for _ in range(4)], dtype="i").reshape(2, 2, 8)
        )
        actual = op(z, ids)
        goal = []
        for i, k in enumerate(counts):
            start = sum(counts[:i])
            if k:
                g, u, d = [a[start : start + k] for a in mats]
                t = z @ g.T
                y = (t * mx.sigmoid(t) * (z @ u.T)) @ d
            else:
                y = mx.zeros_like(z)
            goal.append(y + op.tensors["bias"][i])
        goal = mx.take_along_axis(mx.stack(goal, axis=2), ids[..., None], axis=2)
        err = np.linalg.norm(array(actual) - array(goal)) / np.linalg.norm(array(goal))
        assert err < 0.02, err
        print("ragged packed relative error", err, op.formats)


if __name__ == "__main__":
    check()
