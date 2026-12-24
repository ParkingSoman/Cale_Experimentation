"""One streaming pass for channel geometry and one for paired causal hypotheses."""

import hashlib
import sys
import time
from collections import Counter

import mlx.core as mx
import numpy as np

import probes as p
from fetch import ROOT, dataset, guard
from measure import load, save
from neuron import banks, margin, parity, shape, trace


def discovery():
    cases = p.rows("train")
    mirrored = [
        r for r in cases if r.id.startswith("twin:") and r.group != "paraphrase"
    ]
    # No fabricated facts as negative targets on the non-paired questions.
    reasons = [r for r in cases if r.group == "reason" and r.family == "calculation"][
        ::2
    ]
    reasons += [r for r in cases if r.family == "syllogism_logic"][:8]
    return mirrored + reasons


def halves(cases):
    ids = {}
    counts = Counter()
    for c in cases:
        key = c.id.split("/")[0]
        if key not in ids:
            ids[key] = counts[c.family] % 2
            counts[c.family] += 1
        yield ids[key]


def score(rec, prot):
    """Ratio must be positive in both independent halves."""
    floors = [np.median(v[v > 0]) if (v > 0).any() else 1.0 for v in prot]
    return np.minimum(
        *[np.maximum(a, 0) / (b + f) for a, b, f in zip(rec, prot, floors)]
    )


def geometry(model):
    L, E, C = shape(model)
    norm = np.empty((L, E, C), np.float32)
    concentration = np.empty_like(norm)
    layers = banks(model)
    for i, b in enumerate(layers):
        d = b.switch_mlp.down_proj.weight.transpose(0, 2, 1).astype(mx.float32)
        norm[i] = np.asarray(mx.linalg.norm(d, axis=-1))
        # Next router projection is a structural reader proxy, not a causal edge.
        if i + 1 < L:
            w = layers[i + 1].router.layer.weight.astype(mx.float32)
        else:
            w = model.model.embed_tokens.weight[:: model.args.vocab_size // E][
                :E
            ].astype(mx.float32)
        power = mx.square(d @ (w / mx.linalg.norm(w, axis=-1, keepdims=True)).T)
        concentration[i] = np.asarray(
            mx.square(power / (power.sum(-1, keepdims=True) + 1e-20)).sum(-1)
        )
    return norm, concentration


def intrinsic(model, tok):
    # No prompts, answers or task labels are supplied to X1.
    path = dataset("wiki")
    lines = [line for line in path.read_text().splitlines() if len(line) > 500]
    ix = np.random.default_rng(p.SEED).choice(len(lines), 24, replace=False)
    L, E, C = shape(model)
    norm, reader = geometry(model)
    routes = np.zeros((L, E), np.int32)
    sign = np.zeros((L, E, C, 4), np.int32)
    abs_w = np.zeros_like(norm)
    sq = np.zeros_like(norm)
    opened = np.zeros_like(norm)
    fired = np.zeros_like(norm)
    gate_sum = np.zeros_like(norm)
    up_sum = np.zeros_like(norm)
    reg_mass = np.zeros_like(sign, dtype=np.float32)
    for j in ix:
        guard()
        ids = tok.encode(lines[j], add_special_tokens=False)[:96]
        for i, (idx, prob, g, u, v) in enumerate(trace(model, ids)):
            idx = np.asarray(idx).reshape(-1)
            routes[i] += np.bincount(idx, minlength=E).astype(np.int32)
            gate, up, a = [
                np.asarray(t.astype(mx.float32)).reshape(-1, C) for t in (g, u, v)
            ]
            bins = idx[:, None].astype(np.int32) * C + np.arange(C, dtype=np.int32)
            z = np.abs(a) * np.asarray(prob).reshape(-1, 1) * norm[i, idx]
            code = bins * 4 + 2 * (gate < 0) + (up < 0)
            sign[i] += (
                np.bincount(code.ravel(), minlength=E * C * 4)
                .reshape(E, C, 4)
                .astype(np.int32)
            )
            reg_mass[i] += np.bincount(
                code.ravel(), weights=z.ravel(), minlength=E * C * 4
            ).reshape(E, C, 4)
            for dest, vv in [
                (abs_w, z),
                (sq, z * z),
                (opened, gate > 0),
                (fired, a != 0),
                (gate_sum, gate),
                (up_sum, up),
            ]:
                dest[i] += np.bincount(
                    bins.ravel(), weights=vv.ravel(), minlength=E * C
                ).reshape(E, C)
    n = routes[..., None].clip(1)
    narrow = 1 - abs_w**2 / (sq * n + 1e-20)
    x1 = narrow * (1 - opened / n) * reader * (sq > 0)
    assert (sign.sum(-1) == routes[..., None]).all()
    return dict(
        x1=x1.astype(np.float32),
        routes=routes,
        sign_counts=sign,
        gate_sum=gate_sum,
        up_sum=up_sum,
        frequency=fired,
        magnitude=abs_w,
        mass=reg_mass,
        reader=reader,
        down_norm=norm,
        corpus_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
        line_ids=ix,
    )


def run(model, tok, out):
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    par = parity(model, tok, [c.question for c in p.DEMO])
    print("parity", par)
    cases = discovery()
    L, E, C = shape(model)
    rec = np.zeros((2, L, E, C, 4), np.float32)
    prot = np.zeros_like(rec)
    whole = np.zeros((2, L, E, C), np.float32)
    top = []
    details = []
    for j, (c, h) in enumerate(zip(cases, halves(cases))):
        if j % 10 == 0:
            guard()
            print(
                j,
                len(cases),
                round(time.monotonic() - start, 1),
                "s",
                round(mx.get_peak_memory() / 1e9, 2),
                "GB peak",
            )
        gap, grads = margin(model, tok, c)
        channel = grads.sum(-1)
        # Use only positive-margin facts. Never call a fact lost from this proxy alone.
        if c.group == "recall":
            if gap > 0:
                rec[h] += grads
                winners = np.argpartition(-channel.ravel(), 64)[:64]
                top.append([int(k) for k in winners if channel.ravel()[k] > 0])
        else:
            prot[h] += np.abs(grads)
            whole[h] += np.abs(channel)
        details.append(dict(id=c.id, half=h, group=c.group, margin=gap))
    x2 = score(rec.sum(-1), whole)
    x3 = score(rec, prot)
    print("consistent candidates", np.count_nonzero(x2), np.count_nonzero(x3))
    stats = intrinsic(model, tok)
    stats.update(x2=x2, x3=x3, recall=rec, protected=prot, whole=whole)
    save(
        out / "discovery.json",
        dict(
            parity=par,
            signature=p.signature(cases),
            rows=details,
            top=top,
            elapsed=time.monotonic() - start,
            peak=mx.get_peak_memory(),
        ),
    )
    scratch = out / "scores.partial.npz"
    np.savez_compressed(scratch, **stats)
    scratch.replace(out / "scores.npz")
    print("DONE", round(time.monotonic() - start, 1), flush=True)
    return stats


if __name__ == "__main__":
    size = sys.argv[1]
    run(*load(size), ROOT / "out" / size)
