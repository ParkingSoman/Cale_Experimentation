"""Matched next-token changes on real development trajectories. Never a pass criterion."""

from contextlib import contextmanager
import numpy as np
from runtime import guard, load, save
from search import probes, matched
from surgery import select
from replacement import trial


def logits(e, ids):
    import mlx.core as mx

    cache = e.model.make_cache()
    for start in range(0, len(ids) - 1, 512):
        block = ids[start : min(len(ids) - 1, start + 512)]
        e.model(mx.array([block]), cache=cache, logits_to_keep=1)
        mx.eval([c.state for c in cache])
    y = (
        e.model(mx.array([ids[-1:]]), cache=cache, logits_to_keep=1)
        .logits[0, -1]
        .astype(mx.float32)
    )
    if e.ple.rows_read < 1:
        raise ValueError("PLE inactive")
    return np.array(y - mx.logsumexp(y))


def screen(e, root, rows, data, base, scores, base_mode="compact"):
    seq = [r for r in probes(rows) if "-03-" in r[0]]
    root.mkdir(parents=True, exist_ok=True)

    # Identical prefix and cache schedule across arms, including earlier tool results.
    def measure(cut):
        with trial(e, cut, base_mode if cut == base else "compact"):
            for k, ids in seq:
                guard()
                yield k, logits(e, ids)

    ranked = [s for s in scores if s["method"] != "random"]

    def least(n):
        return min(
            (s for s in ranked if s["n"] == n), key=lambda s: max(s["stage_fraction"])
        )

    designs = [(f"best{n}", least(n)["cut"]) for n in (8, 16, 32, 64, 128)]
    designs.append(("matched", matched(data, designs[0][1], base)))
    designs.append(("uneven8", select(data, "balanced", 8, base, True)))
    results = {}
    reference = {}
    for label, cut in designs:
        dst = root / (label + ".json")
        if not dst.exists():
            if not reference:
                reference = dict(measure(base))
            changes = []
            for k, q in measure(cut):
                p = reference[k]
                delta = np.exp(p) * (p - q)
                if not np.isfinite(delta).all():
                    raise ValueError("nonfinite distance")
                changes.append(
                    dict(
                        case=k,
                        kl=float(delta.sum(dtype=np.float64)),
                        same=bool(p.argmax() == q.argmax()),
                    )
                )
            save(
                dst,
                dict(
                    cut=cut,
                    traces=changes,
                    changed=sum(not x["same"] for x in changes),
                    mean_kl=float(np.mean([x["kl"] for x in changes])),
                ),
            )
        item = load(dst)
        if item["cut"] != cut:
            raise ValueError("stale probe")
        results[label] = item
        print("probe", label, item["changed"], item["mean_kl"], flush=True)
    return results


@contextmanager
def structural(e, kind):
    """Exploratory changes only. Leave PLE, cache anchors and the accepted model intact."""
    import mlx.core as mx

    layers = e.model.layers
    i = 24
    layer = layers[i]
    if kind == "layer":

        class Skip(dict):
            is_linear = layer.is_linear

            def __call__(self, x, *args, write=None, defer_write=False, **kw):
                if defer_write and write is not None:
                    return (x, *write)
                if defer_write or write is not None:
                    raise ValueError("unexpected residual state")
                return x

        layers[i] = Skip()
        try:
            yield i
        finally:
            layers[i] = layer
        return
    if kind == "shared":
        obj, name = layer.mlp, "shared_expert"
        new = mx.zeros_like
    elif kind == "lowrank":
        obj, name = layer.mlp.shared_expert, "down_proj"
        w = obj.down_proj
        a = mx.dequantize(
            w.weight, w.scales, w.biases, group_size=w.group_size, bits=w.bits
        )
        u, s, v = np.linalg.svd(np.asarray(a.astype(mx.float32)), full_matrices=False)
        proj = mx.array((u[:, :64] * s[:64]) @ v[:64]).astype(a.dtype)

        def new(x):
            return x @ proj.T
    elif kind == "recurrent":
        obj, name = layer, "linear_attn"

        def new(x, **kw):
            return mx.zeros_like(x)
    elif kind == "conditional":
        obj, name = layer, "mlp"

        def new(x):
            return mx.zeros_like(x) if x.shape[1] == 1 else old(x)
    elif kind == "head":
        i = 27
        obj, name = layers[i].self_attn, "o_proj"
        w = obj.o_proj
        h = obj.head_dim
        weight = w.weight
        split = h * w.bits // 32 if hasattr(w, "bits") else h
        w.weight = mx.concatenate(
            [mx.zeros_like(weight[:, :split]), weight[:, split:]], axis=1
        )
        bias = getattr(w, "biases", None)
        if bias is not None:
            b = h // w.group_size
            w.biases = mx.concatenate([mx.zeros_like(bias[:, :b]), bias[:, b:]], axis=1)
        try:
            yield i
        finally:
            w.weight = weight
            if bias is not None:
                w.biases = bias
        return
    else:
        raise ValueError(kind)
    old = getattr(obj, name)
    import mlx.nn as nn

    class Branch(nn.Module):
        def __call__(self, x, **kw):
            return new(x, **kw)

    setattr(obj, name, Branch())
    try:
        yield i
    finally:
        setattr(obj, name, old)
