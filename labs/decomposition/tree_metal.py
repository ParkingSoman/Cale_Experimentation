"""Batched family construction, recursive folds and native MLX physical slicing."""

import time
import numpy as np
import mlx.core as mx
from tree_roots import KEYS
from tree_pilot import branches, directions
from tree_math import WIDTHS


def tr(x):
    return mx.swapaxes(x, -1, -2)


def norm(x, axis=-1):
    return mx.sqrt(mx.maximum(mx.sum(x * x, axis=axis), 1e-20))


def unit(x):
    return x / norm(x)[..., None]


def take(x, idx):
    return mx.take_along_axis(x, idx[..., None], axis=1)


def both(x, i, j):
    return mx.take_along_axis(take(x, i), j[:, None, :], axis=2)


def routes(z):
    # Preserve all route ids. A rare or silent expert must not divide by zero.
    i = z["ix"].ravel()
    order = np.argsort(i, kind="stable")
    counts = np.bincount(i, minlength=256)
    return np.split(order, np.cumsum(counts)[:-1])


def stats(g, u, w, p, drive):
    a = g * mx.sigmoid(g) * u * w[..., None]
    s = norm(a, 1)
    z = a / s[:, None, :]
    open_ = (g > 0).astype(mx.float32)
    pa = p * w[..., None]
    pos = mx.maximum((tr(open_) @ pa) * drive, 0)
    veto = mx.maximum(-((tr(1 - open_) @ pa) * drive), 0)
    shared = unit(pos) @ tr(unit(pos))
    family = (shared + unit(veto) @ tr(unit(veto))) * 0.5
    gp = unit(tr(mx.maximum(g, 0) * (w[..., None] > 0)))
    gn = unit(tr(mx.maximum(-g, 0) * (w[..., None] > 0)))
    opp = gp @ tr(gn)
    rival = shared * (opp + tr(opp)) * 0.5
    return s, tr(z) @ z, family, rival, z


def solve(kk, kd):
    # CPU LAPACK over small SPD blocks, all other work stays on Metal.
    return mx.linalg.solve(kk + mx.eye(kk.shape[-1]) * 0.15, kd, stream=mx.cpu)


def compile_batch(
    gate, up, write, x, w, p, parent, readers, width, kind, one=False, force=None
):
    """Weights are [experts,neurons,hidden]. No data from task evaluation here."""
    count, n, _ = gate.shape
    idx = mx.broadcast_to(mx.arange(n)[None, :], (count, n))
    mag = norm(gate) * norm(up) * norm(write)
    if kind == "magnitude":
        k = mx.sort(mx.argsort(-mag, axis=1)[:, :width], axis=1)
        return k, take(write, k), [k]
    g = x @ tr(gate)
    u = x @ tr(up)
    s, c, f, v, z = stats(g, u, w, p, gate @ tr(parent))
    if kind == "shuffled":
        rev = mx.roll(mx.arange(n), 1)
        f = f[:, rev][:, :, rev]
        v = v[:, rev][:, :, rev]
    gram = c if kind == "generic" else c * (1 + f) * 0.5
    red = (c * c * f + v * v) * (1 - mx.eye(n))
    if kind in ("weak", "q3"):
        a = z * ((g < 0) & (u < 0))
        q = tr(a) @ a
        if kind == "weak":
            a = z * ((g < 0) & (u >= 0))
            q = q + tr(a) @ a
        gram = gram + q
        weak = 1 + mx.diagonal(q, axis1=1, axis2=2)
    ladder = [width] if one else [t for t in WIDTHS if t >= width]
    history = []
    for stage, target in enumerate(ladder):
        size = mx.take_along_axis(s, idx, axis=1)
        y = size[..., None] * write
        e = mx.sum(y * y, axis=-1)
        if readers is not None and kind in ("reader", "ancestry"):
            effect = mx.sum((y @ tr(readers)) ** 2, axis=-1)
            e = mx.sqrt(e * effect)
        if kind in ("weak", "q3"):
            e = e * mx.take_along_axis(weak, idx, axis=1)
        cost = e / (1 + mx.sum(both(red, idx, idx), axis=-1))
        if force is not None:
            keep = mx.array(force[stage])
            belongs = mx.zeros((count, n), dtype=mx.float32)
            belongs = mx.put_along_axis(
                belongs, keep, mx.ones_like(keep).astype(mx.float32), axis=1
            )
            cost = mx.take_along_axis(belongs, idx, axis=1)
        rank = mx.argsort(-cost, axis=1)
        k = mx.sort(rank[:, :target], axis=1)
        d = mx.sort(rank[:, target:], axis=1)
        ki = mx.take_along_axis(idx, k, axis=1)
        di = mx.take_along_axis(idx, d, axis=1)
        if kind == "delete":
            write = take(write, k)
        else:
            coef = solve(both(gram, ki, ki), both(gram, ki, di))
            inc = coef @ take(y, d)
            write = take(write, k) + inc / mx.take_along_axis(s, ki, axis=1)[..., None]
        history.append(ki)
        idx = ki
    return idx, write, history


def batch_inputs(z, rows, ids):
    # At the singleton sink some experts have no route at all. Supply one
    # matrix-width of independent dictionary branches to every expert so
    # an unobserved expert is never dropped by ID or treated as a zero matrix.
    prior = min(512, len(z["w"]))
    a = prior + max(len(rows[e]) for e in ids)
    r = np.zeros((len(ids), a), dtype="i")
    w = np.zeros((len(ids), a), dtype="f")
    r[:, :prior] = (2 * np.arange(prior) + 1) * len(z["w"]) // (2 * prior)
    w[:, :prior] = 1 / z["w"].shape[-1]
    for j, e in enumerate(ids):
        h = rows[e]
        r[j, prior : prior + len(h)] = h // 8
        w[j, prior : prior + len(h)] = z["w"].ravel()[h]
    return mx.array(z["x"][r]), mx.array(w), mx.array(z["prev"][r])


def quantized(mod, w, bits=None):
    return mx.quantize(
        w.astype(mod.scales.dtype), mod.group_size, bits or mod.bits, mode=mod.mode
    )


def fold_layer(
    net,
    i,
    root,
    width,
    kind,
    one=False,
    reference=None,
    prefix=None,
    limit=256,
    bits=None,
):
    """Replace tensors in order. Never keep a full second model in memory."""
    t = time.monotonic()
    z = branches(root, i)
    parent, readers = directions(net, i)
    parent = mx.array(parent)
    readers = mx.array(readers) if readers is not None else None
    bank = net.layers[i].mlp.switch_mlp
    rows = routes(z)
    order = np.argsort([len(r) for r in rows], kind="stable")[:limit]
    history = []
    slices = []
    names = ("weight", "scales", "biases")
    pos = 0
    while pos < limit:
        count = min(8, limit - pos)
        while count > 1 and len(rows[order[pos + count - 1]]) * count > 14000:
            count //= 2
        experts = order[pos : pos + count]
        sel = mx.array(experts.astype("i"))
        x, w, p = batch_inputs(z, rows, experts)

        def unq(mod):
            return mx.dequantize(
                mod.weight[sel],
                mod.scales[sel],
                mod.biases[sel],
                group_size=mod.group_size,
                bits=mod.bits,
                mode=mod.mode,
            ).astype(mx.float32)

        gate, up, down = [unq(getattr(bank, k)) for k in KEYS]
        forced = [h[experts] for h in reference] if reference is not None else None
        if width == 512:
            k = mx.broadcast_to(mx.arange(512)[None, :], (count, 512))
            wr = tr(down)
            hist = [k]
        else:
            k, wr, hist = compile_batch(
                gate, up, tr(down), x, w, p, parent, readers, width, kind, one, forced
            )
        packed = [
            take(getattr(getattr(bank, key), field)[sel], k)
            for key in KEYS[:2]
            for field in names
        ]
        packed.extend(quantized(bank.down_proj, tr(wr), bits))
        mx.eval(*packed, *hist)
        if not all(bool(mx.all(mx.isfinite(v)).item()) for v in packed[-2:]):
            raise ArithmeticError("Nonfinite rebuilt weights")
        slices.append(packed)
        history.append([np.array(h).astype("i2") for h in hist])
        pos += count
    undo = mx.array(np.argsort(order).astype("i"))
    merged = [mx.concatenate(v, axis=0)[undo] for v in zip(*slices)]
    mx.eval(*merged)
    combined = [np.concatenate(v, axis=0)[np.argsort(order)] for v in zip(*history)]
    if prefix is not None:
        np.savez(prefix, **{f"w{h.shape[-1]}": h for h in combined})
    if limit == 256:
        for j, key in enumerate(KEYS):
            for field, v in zip(names, merged[j * 3 : j * 3 + 3]):
                setattr(getattr(bank, key), field, v)
        bank.down_proj.bits = bits or bank.down_proj.bits
        assert bank.down_proj.input_dims == width
        assert bank.gate_proj.output_dims == width
    print(
        "fold",
        i,
        width,
        kind,
        limit,
        round(time.monotonic() - t, 2),
        round(mx.get_active_memory() / 2**30, 2),
        flush=True,
    )
    return combined
