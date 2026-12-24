"""Global causal masks and a mathematically equivalent pre-down representation of the folded writes."""

import time
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from tree_run import engine, worker, save, load, sha, evaluate, OUT, END
from tree_global import G, ROOT

CHUNK = 16


class SharedEdit:
    """Preserve the parent and inject its inherited write at the native layer."""

    def __init__(self, original, delta):
        self.original = original
        self.delta = delta
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return self.original(x) + x @ self.delta.astype(x.dtype)


class Projection:
    def __init__(self, sw, cut, pack=None):
        self.sw = sw
        self.keep = mx.array(~cut)
        self.extra = None
        self.routing_bias = None
        if pack is not None:
            self.extra = (
                mx.array(pack["blocks"]).astype(sw.down_proj.scales.dtype),
                mx.array(pack["index"]).astype(mx.uint32),
                mx.array(pack["channels"]).astype(mx.uint32),
            )
            mx.eval(*self.extra)
        self.calls = 0

    def project(self, act, idx):
        y = act * self.keep[idx][..., None, :]
        if self.extra is None:
            return y
        b, index, channels = self.extra
        rhs = index[idx]
        lhs = mx.arange(idx.size, dtype=mx.uint32).reshape((*idx.shape, 1))
        # The extra 16-column groups at the end of short rows point to the
        # constant-zero block. Destination indices are unique even for padding.
        v = mx.gather_mm(
            y, b, lhs_indices=mx.broadcast_to(lhs, rhs.shape), rhs_indices=rhs
        )
        v = v.reshape((*idx.shape, 1, -1))
        return y + mx.put_along_axis(
            mx.zeros_like(y), channels[idx][..., None, :], v, axis=-1
        )

    def __call__(self, x, indices):
        from mlx_vlm.models.switch_layers import (
            _gather_sort,
            _scatter_unsort,
            DECODE_BLOCK_SIZE,
        )

        self.calls += 1
        if x.ndim == 3 and 1 < x.shape[1] <= DECODE_BLOCK_SIZE:
            return mx.concatenate(
                [
                    self(x[:, j : j + 1], indices[:, j : j + 1])
                    for j in range(x.shape[1])
                ],
                axis=1,
            )
        sw = self.sw
        x = mx.expand_dims(x, (-2, -3))
        sorted_ = indices.size >= 64
        idx = indices
        if sorted_:
            x, idx, inv = _gather_sort(x, indices)
        read = sw.up_proj(x, idx, sorted_indices=sorted_)
        gate = sw.gate_proj(x, idx, sorted_indices=sorted_)
        value = self.project(sw.activation(read, gate), idx)
        result = sw.down_proj(value, idx, sorted_indices=sorted_)
        if sorted_:
            result = _scatter_unsort(result, inv, indices.shape)
        value = result.squeeze(-2)
        if self.routing_bias is not None:
            value = value + self.routing_bias[indices].astype(value.dtype)
        return value


def check(sw, op, layer):
    null = Projection(sw, np.zeros((256, 512), bool))
    metric = []
    with np.load(ROOT / f"L{layer}.npz") as f:
        x = mx.array(f["x"][:128]).astype(sw.down_proj.scales.dtype)
        ix = mx.array(f["ix"][:128]).astype(mx.uint32)
    for n in (1, 3, 128):
        a = x[None, :n, :]
        idx = ix[None, :n, :]
        gold = sw(a, idx).astype(mx.float32)

        def loss(z):
            return float((mx.sum((gold - z) ** 2) / mx.sum(gold**2)).item())

        drift = loss(null(a, idx))
        assert drift < 1e-6, (layer, n, drift)
        changed = loss(op(a, idx))
        metric.append(dict(layer=layer, n=n, identity=drift, changed=changed))
    if op.extra is not None:
        # Compare grouped transport with directly multiplying unpacked coefficients.
        b, table, dest = [np.asarray(v.astype(mx.float32)) for v in op.extra]
        for shape in ((8,), (1, 5, 8)):
            rng = np.random.default_rng(341)
            ind = rng.integers(0, 256, size=shape, dtype=np.int32)
            v = rng.normal(size=shape + (1, 512)).astype("f")
            val = mx.array(v).astype(sw.down_proj.scales.dtype)
            y = np.asarray(op.project(val, mx.array(ind)).astype(mx.float32)).reshape(
                -1, 512
            )
            original = np.asarray(val.astype(mx.float32)).reshape(-1, 512)
            for j, e in enumerate(ind.ravel()):
                expected = original[j] * np.asarray(op.keep)[e]
                pred = np.einsum("d,ndk->nk", expected, b[table[e].astype(int)])
                expected[dest[e].astype(int)] += pred.ravel()
                assert np.linalg.norm(y[j] - expected) < 0.015 * max(
                    1.0, np.linalg.norm(expected)
                )
    return metric


def probe(e, reference=None):
    # The same eight held-out diagnostic blocks for each arm. No token
    # estimated here enters the mask, parent transfer, or sibling solution.
    ids = np.load(OUT / "diagnostic8192/roots.npy")[32::4]
    rows = []
    for j, tokens in enumerate(ids):
        x = mx.array(tokens[None, :-1])
        y = (
            e.model(x, cache=e.model.make_cache(), logits_to_keep=16)
            .logits[0]
            .astype(mx.float32)
        )
        p = y - mx.logsumexp(y, axis=-1, keepdims=True)
        if reference is None:
            rows.append(np.asarray(p))
        else:
            orig = mx.array(reference[j])
            target = mx.array(tokens[-16:])
            kl = mx.sum(mx.exp(orig) * (orig - p), axis=-1)
            agree = mx.argmax(p, axis=-1) == mx.argmax(orig, axis=-1)
            loss = -p[mx.arange(16), target]
            base = -orig[mx.arange(16), target]
            mx.eval(kl, agree, loss, base)
            rows.append(
                dict(
                    kl=float(kl.mean().item()),
                    hits=int(agree.sum().item()),
                    nll=float(loss.mean().item()),
                    parent=float(base.mean().item()),
                )
            )
    return rows


def run(arm):
    assert arm in ("dual", "sibling", "prune", "energy", "layer_energy")
    folder = OUT / f"global-{arm}"
    chosen = "tree" if arm in ("dual", "sibling", "prune") else arm
    selected = load(G / "selection.json")
    assert selected["sha"] == sha(G / "masks.npz")
    with np.load(G / "masks.npz") as f:
        mask = f[chosen]
    if arm in ("dual", "sibling"):
        pack = load(G / "transport.json")
        assert pack["selection"] == selected["sha"]
    if arm == "dual":
        assert sha(G / "delta.npy") == pack["delta"]
        delta = mx.array(np.load(G / "delta.npy")).astype(mx.float16)
        mx.eval(delta)
    shared = []
    e = engine("parent")
    reference = probe(e)
    mx.clear_cache()
    checks = []
    operators = []
    for i, layer in enumerate(e.model.model.layers):
        sw = layer.mlp.switch_mlp
        data = None
        if arm in ("dual", "sibling"):
            f = G / f"{arm[0].upper()}{i}.npz"
            assert sha(f) == pack["layers"][i][arm]
            with np.load(f) as record:
                data = dict(record)
        op = Projection(sw, mask[i], data)
        if i in (0, 4, 12, 15, 20, 28, 39):
            checks += check(sw, op, i)
        if arm == "dual":
            op.routing_bias = delta[i, 512:]
            src = layer.mlp.shared_expert
            addition = SharedEdit(src.down_proj, delta[i, :512])
            src["down_proj"] = addition
            shared.append(addition)
        operators.append(op)
        layer.mlp["switch_mlp"] = op
        mx.clear_cache()
    e.identity.update(
        global_mask=chosen,
        selection=selected["sha"],
        arm=arm,
        removed=int(mask.sum()),
        source=sha(Path(__file__)),
        transport=sha(G / "transport.json") if arm in ("dual", "sibling") else None,
    )
    save(folder / "checks.json", dict(rows=checks, model=e.identity, memory=e.stats()))
    print("checks", len(checks), e.stats(), flush=True)
    rows = probe(e, reference)
    del reference
    mx.clear_cache()
    save(folder / "probe.json", rows)
    print(
        "probe",
        arm,
        np.mean([r["kl"] for r in rows]),
        sum(r["hits"] for r in rows),
        e.stats(),
        flush=True,
    )
    for op in operators + shared:
        op.calls = 0
    evaluate(e, folder.name, until=min(END, time.time() + 600))
    calls = [o.calls for o in operators]
    save(folder / "calls.json", dict(switch=calls, shared=[c.calls for c in shared]))
    assert all(c.calls for c in shared)
    assert all(calls)


if __name__ == "__main__":
    with worker():
        run(sys.argv[1])
