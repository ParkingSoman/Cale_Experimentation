"""Propagate rows of the embedding matrix independently. No text or generated continuations."""

import sys
import time
from functools import partial
from unittest.mock import patch
import numpy as np
from tree_run import OUT, worker, save, sha, admission
from fast import backend, ROOT, BASE, load_model, verify
from runtime import guard

DEPTH = 40
DIM = 2048
ROWS = 32768
KEYS = ("gate_proj", "up_proj", "down_proj")


def lazy():
    cfg = verify()
    backend(ROOT)
    import mlx_vlm.utils as v

    with patch.object(
        v, "load_model_weights", partial(v.load_model_weights, lazy=True)
    ):
        model, ple = load_model(ROOT, cfg)
    return model.language_model.model, ple


def matrix(mod, start=None, end=None):
    import mlx.core as mx

    sl = slice(start, end)
    if not hasattr(mod, "scales"):
        return mod.weight[sl].astype(mx.float32)
    return mx.dequantize(
        mod.weight[sl],
        mod.scales[sl],
        mod.biases[sl],
        bits=mod.bits,
        group_size=mod.group_size,
        mode=mod.mode,
    ).astype(mx.float32)


def paths(mlp, x):
    import mlx.core as mx

    p = mx.softmax(mlp.gate(x), axis=-1, precise=True)
    ix = mx.argpartition(p, kth=-8, axis=-1)[..., -8:]
    w = mx.take_along_axis(p, ix, axis=-1)
    if mlp.norm_topk_prob:
        w = w / w.sum(axis=-1, keepdims=True)
    shared = mlp.shared_expert
    g = shared.gate_proj(x)
    a = g * mx.sigmoid(g) * shared.up_proj(x) * mlp._shared_expert_scale(x)
    return x, ix, w, a


def array(x):
    import mlx.core as mx

    if x.dtype == mx.bfloat16:
        x = x.astype(mx.float32)
    return np.asarray(x)


def step(block, h, ids):
    import mlx.core as mx

    m = block.mlp
    result = []

    def watch(x):
        result.extend(paths(m, x))
        return m(x)

    block["mlp"] = watch
    try:
        pos = mx.broadcast_to(
            mx.arange(ids.shape[1])[None, None, :], (3, 1, ids.shape[1])
        )
        mask = "causal" if not block.is_linear and ids.shape[1] > 1 else None
        y = block(h, ids, mask=mask, cache=None, position_ids=pos)
        mx.eval(y, *result)
        return y, result
    finally:
        block["mlp"] = m


def capture(n=ROWS, depth=DEPTH, diagnostic=False, batch=256, context=False):
    import mlx.core as mx
    from pathlib import Path

    t = time.monotonic()
    tag = "roots" if not diagnostic else "diagnostic"
    root = OUT / f"{tag}{n}"
    if (root / "complete.json").exists():
        raise FileExistsError(f"Finished capture at {root}")
    assert not (diagnostic and context)
    root.mkdir(exist_ok=True, parents=True)
    guard(need=n * (DIM + 512 + 16) * 2 * depth, path=root)
    net, ple = lazy()
    if diagnostic:
        from runtime import load_topia_tokenizer
        from trials import read

        tok = load_topia_tokenizer(ROOT)
        lines = read("discovery")
        text = [x["anchor"]["prompt"] for x in lines[::3]]
        ids = tok.tokenize_segment("\n".join(text), allow_special=False)
        assert len(ids) >= n and n % 128 == 0
        inputs = np.array(ids[:n], dtype=np.int32).reshape(-1, 128)
    else:
        # Stratified across the full frozen dictionary, one vertex per independent batch item.
        inputs = ((np.arange(n) * 248320 + 124160) // n).astype(np.int32)[:, None]
        if context:
            # A random permutation of dictionary rows, without a tokenizer.
            inputs = (
                np.random.default_rng(20261217)
                .permutation(inputs.ravel())
                .reshape(-1, 128)
            )
    meta = dict(
        n=n,
        depth=depth,
        diagnostic=diagnostic,
        source=sha(Path(__file__)),
        weights=sha(BASE / "verified.json"),
        batch=batch,
        context=context,
    )
    save(root / "settings.json", meta)
    np.save(root / "roots.npy", inputs)
    seq = inputs.shape[1]
    batch = max(1, batch // seq)
    h = mx.tile(net.embed_tokens(mx.array(inputs)), (1, 1, 4))
    mx.eval(h)
    for i in range(depth):
        admission.check()
        b = net.layers[i]
        xs = [
            np.empty((n, d), dtype=dt)
            for d, dt in [(DIM, "f2"), (8, "u1"), (8, "f2"), (512, "f2")]
        ]
        following = []
        if context:
            # Observe the true routed branch before scatter. We retain a conditional
            # mean write for each macro-parent, never a second full activation bank.
            accum = mx.zeros((256, DIM), mx.float32)
            hits = np.zeros(256, dtype=np.int64)
            switch = b.mlp.switch_mlp

            def watch_switch(x, ix):
                nonlocal accum
                v = switch(x, ix)
                idx = ix.reshape(-1)
                gather = (mx.arange(256)[:, None] == idx[None, :]).astype(mx.float32)
                accum = accum + gather @ v.reshape(-1, DIM).astype(mx.float32)
                return v

            b.mlp["switch_mlp"] = watch_switch
        for j in range(0, len(inputs), batch):
            ids = mx.array(inputs[j : j + batch])
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(ids, None)
            y, data = step(b, h[j : j + batch], ids)
            if context:
                mx.eval(accum)
                hits += np.bincount(array(data[1]).ravel(), minlength=256)
            for target, source in zip(xs, data, strict=True):
                target[j * seq : (j + batch) * seq] = array(source.flatten(0, 1))
            following.append(y)
        h = mx.concatenate(following, axis=0)
        mx.eval(h)
        assert all(np.isfinite(x).all() for x in xs)
        assert np.max(abs(xs[2].astype("f").sum(-1) - 1)) < 0.03
        count = np.bincount(xs[1].ravel(), minlength=256)
        extra = {}
        if context:
            b.mlp["switch_mlp"] = switch
            assert np.array_equal(hits, count)
            centroids = array(accum) / np.maximum(hits[:, None], 1)
            assert np.isfinite(centroids).all() and np.linalg.norm(centroids) > 0
            extra = dict(centroids=centroids.astype("f"))
            del switch, accum
        np.savez(root / f"L{i}.npz", x=xs[0], ix=xs[1], w=xs[2], shared=xs[3], **extra)
        net.layers[i] = None
        del b, following, xs, y, data
        mx.clear_cache()
        print(
            tag,
            i,
            np.percentile(count, [0, 25, 50, 100]),
            round(mx.get_active_memory() / 2**30, 2),
            round(time.monotonic() - t, 2),
            flush=True,
        )
    save(
        root / "complete.json",
        dict(**meta, peak=mx.get_peak_memory(), elapsed=time.monotonic() - t),
    )


if __name__ == "__main__":
    with worker():
        capture(
            int(sys.argv[1]),
            int(sys.argv[2]),
            len(sys.argv) > 3 and sys.argv[3] == "diagnostic",
            context=len(sys.argv) > 3 and sys.argv[3] == "context",
        )
