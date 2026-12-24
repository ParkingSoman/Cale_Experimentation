"""Structured, physical width reduction and two optional output-column repairs."""

from contextlib import contextmanager

import mlx.core as mx
import numpy as np
from scipy.linalg import cho_factor, cho_solve

import probes as p
from fetch import guard
from measure import count, encode, evaluate, save
from neuron import banks, instrument
from race import masks, mxmask, paired, passes

WIDTHS = (448, 384, 320, 256, 224, 192)


def fit(x, y):
    """Tikhonov correction. Solve on the smaller side, without an intercept."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    dual = len(x) < x.shape[1]
    gram = x @ x.T if dual else x.T @ x
    gram.flat[:: len(gram) + 1] += max(1e-9, 0.05 * np.trace(gram) / len(gram))
    solution = cho_solve(cho_factor(gram, lower=True), y if dual else x.T @ y)
    return (x.T @ solution if dual else solution).astype(np.float32)


def collect(model, tok, mask):
    # Keep only the last eight prompt positions. Ignore any neuron writes already
    # removed during purification, including in the target for the repair.
    per = [[] for _ in model.layers]
    for c in p.sample("train", 24):
        if c.group == "recall":
            continue
        with instrument(model, trace=[], mask=mxmask(mask)) as s:
            model(mx.array([encode(tok, c.question)]))
            mx.eval(s["trace"])
        for i, (idx, prob, g, u, a) in enumerate(s["trace"]):
            ids = np.asarray(idx[0, -8:])
            weights = np.asarray(prob[0, -8:])
            m = mask[i][ids]
            if mask.ndim == 4:
                code = np.asarray(
                    ((g < 0).astype(mx.int32) * 2 + (u < 0).astype(mx.int32))[0, -8:]
                )
                m = np.take_along_axis(m, code[..., None], axis=-1).squeeze(-1)
            act = np.asarray(a[0, -8:].astype(mx.float32))
            per[i].append((ids, weights, np.where(m, 0, act).astype(np.float32)))
    return [tuple(np.concatenate(z) for z in zip(*part)) for part in per]


def pick(stats, mask, width):
    value = stats["whole"].mean(0)
    value = value + np.median(value) * stats["magnitude"] / (
        stats["magnitude"].mean() + 1e-10
    )
    value = np.where(mask if mask.ndim == 3 else mask.all(-1), -1, value)
    return np.sort(np.argsort(-value, axis=-1, kind="stable")[..., :width], axis=-1)


def corrections(model, cal, keep, mode):
    """Residual of the removed surviving writes, aligned by token. Never use fact targets."""
    for i, b in enumerate(banks(model)):
        ids, probs, active = cal[i]
        c = keep.shape[1]
        width = keep.shape[2]
        down = b.switch_mlp.down_proj.weight
        if mode == "upstream" and i == 0:
            continue
        at = i - 1 if mode == "upstream" else i
        dst = np.zeros((c, down.shape[1], width), np.float32)
        pooled = np.zeros((len(ids), down.shape[1]), np.float32)
        for j in range(c):
            t, k = np.where(ids == j)
            if not len(t):
                continue
            cols = keep[i, j]
            orig = active[t, k]
            residual = orig.copy()
            residual[:, cols] = 0
            y = residual @ np.asarray(down[j].astype(mx.float32)).T
            if mode == "local":
                w = probs[t, k, None]
                dst[j] = fit(orig[:, cols] * w, y * w).T
            else:
                pooled[t] += probs[t, k, None] * y
        if mode == "upstream":
            prev, weights, acts = cal[at]
            # Each selected upstream expert predicts the same missing residual.
            # Its unchanged router weight blends the estimates once, not k times.
            for j in range(c):
                t, k = np.where(prev == j)
                if len(t):
                    w = weights[t, k, None]
                    dst[j] = fit(acts[t, k][:, keep[at, j]] * w, pooled[t] * w).T
        yield at, dst


@contextmanager
def compact(model, stats, mask, width, mode="slice", cal=None):
    if mode not in ("slice", "local", "upstream"):
        raise ValueError(mode)
    keep = pick(stats, mask, width)
    sub = np.take_along_axis(mask, keep if mask.ndim == 3 else keep[..., None], axis=2)
    saved = []
    layers = banks(model)
    # Compact only gate/up/down. Original tensors remain in RAM for paired verification.
    try:
        fixes = corrections(model, cal, keep, mode) if mode != "slice" else iter(())
        next_fix = next(fixes, None)
        for i, b in enumerate(layers):
            sw = b.switch_mlp
            saved.append(
                (sw, sw.gate_proj.weight, sw.up_proj.weight, sw.down_proj.weight)
            )
            e = mx.arange(keep.shape[1])[:, None]
            j = mx.array(keep[i].astype(np.int32))
            g = sw.gate_proj.weight[e, j]
            u = sw.up_proj.weight[e, j]
            d = sw.down_proj.weight.transpose(0, 2, 1)[e, j].transpose(0, 2, 1)
            if next_fix is not None and next_fix[0] == i:
                d = (d.astype(mx.float32) + mx.array(next_fix[1])).astype(d.dtype)
                next_fix = next(fixes, None)
            sw.gate_proj.weight = g
            sw.up_proj.weight = u
            sw.down_proj.weight = mx.contiguous(d)
            mx.eval(g, u, sw.down_proj.weight)
        yield sub, keep
    finally:
        for sw, g, u, d in saved:
            sw.gate_proj.weight = g
            sw.up_proj.weight = u
            sw.down_proj.weight = d


def sweep(model, tok, out, stats, selection):
    if not selection["qualifies"]:
        raise ValueError("Purification has not passed")
    mask = masks(stats, selection["candidate"].split("_")[0], selection["fraction"])
    path = out / "compression"
    cases = p.sample("dev", 16)
    baseline = evaluate(model, tok, cases, path / "raw.json")
    original = count(model)
    cal = collect(model, tok, mask)
    table = []
    frozen = None
    if selection["replication"]:
        import json

        parent = out.parent / "1" / "compression" / "freeze.json"
        if not parent.exists():
            return None
        frozen = json.loads(parent.read_text())
    for width in WIDTHS:
        if frozen and width != frozen["width"]:
            continue
        for mode in ("slice", "local", "upstream"):
            if frozen and mode != frozen["mode"]:
                continue
            guard()
            with compact(model, stats, mask, width, mode, cal) as (sub, keep):
                stored = count(model)
                with instrument(model, mask=mxmask(sub)):
                    result = evaluate(model, tok, cases, path / f"{mode}_{width}.json")
                d = paired(baseline, result)
                table.append(
                    dict(
                        mode=mode,
                        width=width,
                        params=stored,
                        ratio=original / stored,
                        mask_bytes=(sub.size + 7) // 8,
                        qualified=passes(d),
                        metrics=d,
                    )
                )
            assert count(model) == original
            save(path / "curve.json", table)
    candidates = [r for r in table if r["qualified"]]
    if candidates:
        best = min(candidates, key=lambda r: r["params"])
        save(path / "freeze.json", best)
        return best
    return None
