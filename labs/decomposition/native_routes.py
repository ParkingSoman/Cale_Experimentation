"""Adapter for the unpruned Qwen4 MLX-VLM switch blocks and the full resident expert bank."""

from contextlib import contextmanager
import numpy as np
from surgery import survivors, trajectory, EMPTY, DEPTH, N
from runtime import guard


@contextmanager
def intervene(eng, cut, observe=None):
    """Compaction before softmax. Remap selected expert IDs back to original rows."""
    import mlx.core as mx

    saved = []
    if eng.identity["resident_layers"] != 40:
        raise ValueError("Only resident oMLX blocks supported")
    try:
        for i, keep in enumerate(survivors(cut)):
            if not cut[i] and observe is None:
                continue
            layer = eng.model.layers[i].mlp
            switch = layer.switch_mlp
            gate = layer.gate
            old = [
                (gate, k, getattr(gate, k))
                for k in ("weight", "scales", "biases")
                if getattr(gate, k, None) is not None
            ]
            saved.extend(old)
            saved.append((layer, "switch_mlp", switch))
            ids = mx.array(keep, dtype=mx.uint32)
            if cut[i]:
                for obj, k, v in old:
                    setattr(obj, k, v[ids])

            def dispatch(x, indices, ids=ids, switch=switch, gate=gate, i=i):
                orig = ids[indices]
                y = switch(x, orig)
                if observe is not None:
                    observe(i, x, indices, y, ids, switch, gate)
                return y

            layer.switch_mlp = dispatch
        yield
    finally:
        for obj, key, value in reversed(saved):
            setattr(obj, key, value)


def staged_tokens(tok, step, follow):
    """Use just the most recent user or tool message. Exclude schemas and quoted histories."""
    ids, stages = trajectory(tok, step, follow)
    p = step["prompt_ids"]
    boundary = tok.control_id("<|im_start|>")
    messages = [j for j, t in enumerate(p) if t == boundary]
    if len(messages) >= 2:
        stages[: messages[-2]] = -1
        # The assistant header is neither user input nor tool output.
        last = messages[-1]
        stages[last : len(p)] = np.where(stages[last : len(p)] == 2, 2, -1)
    return ids, stages


def calibrate(eng, rows, path, base=EMPTY):
    """Single prompt replay. No generated token enters the selection corpus from confirmation."""
    import mlx.core as mx

    counts = np.zeros((6, DEPTH, N))
    mag = np.zeros_like(counts)
    damage = np.zeros_like(counts)
    interaction = np.zeros((DEPTH, N, N), dtype=np.float32)
    docs = np.zeros((DEPTH, N))
    internal = np.zeros_like(docs)
    external = np.zeros_like(docs)
    exposure = np.zeros_like(docs)
    rng = np.random.default_rng(411)

    def observe(i, x, indices, y, ids, switch, gate):
        subset = mx.array(sel)
        z = x[:, subset, :]
        chosen = indices[0, subset, :].astype(mx.uint32)
        logits = gate(z)[0].astype(mx.float32)
        mask = (
            mx.zeros_like(logits)
            .at[mx.arange(len(sel))[:, None], chosen]
            .add(-float("inf"))
        )
        ninth = mx.argmax(logits + mask, axis=-1)[:, None].astype(mx.uint32)
        nxt = switch(z, ids[ninth][None, :, :])[0]
        all_out = mx.concatenate([y[0, subset, :, :], nxt], axis=1).astype(mx.float32)
        all_ids = mx.concatenate([chosen, ninth], axis=1)
        weights = mx.softmax(mx.take_along_axis(logits, all_ids, axis=-1), axis=-1)
        parts = weights[:, :, None] * all_out
        full = mx.sum(parts[:, :8], axis=1) / mx.maximum(1 - weights[:, 8:], 1e-9)
        after = (mx.sum(parts, axis=1, keepdims=True) - parts[:, :8]) / mx.maximum(
            1 - weights[:, :8, None], 1e-9
        )
        norm = mx.linalg.norm(parts[:, :8], axis=-1) / mx.maximum(
            1 - weights[:, 8:], 1e-9
        )
        error = mx.linalg.norm(after - full[:, None, :], axis=-1)
        orig = ids[chosen]
        mx.eval(orig, norm, error)
        ix = np.asarray(orig)
        v = np.asarray(norm)
        key = (labels[:, None], i, ix)
        np.add.at(counts, key, 1)
        np.add.at(mag, key, v)
        np.add.at(damage, key, np.asarray(error))
        docs[i, np.unique(ix)] += 1
        np.add.at(exposure[i], np.asarray(ids[indices]).reshape(-1), 1)
        if row.get("case", {}).get("family") in {
            "math",
            "delegation",
            "recovery",
            "programming",
        }:
            if row.get("enabled"):
                np.add.at(external[i], ix, np.asarray(error))
            else:
                np.add.at(internal[i], ix[labels == 1], np.asarray(error)[labels == 1])
        np.add.at(
            interaction[i],
            (ix[:, :, None], ix[:, None, :]),
            v[:, :, None] * v[:, None, :],
        )

    with intervene(eng, base, observe):
        for key, row in rows.items():
            guard()
            for turn in row["turns"]:
                for k, s in enumerate(turn["steps"]):
                    ids, stages = staged_tokens(eng.tok, s, k > 0)
                    if (stages < 0).all():
                        continue
                    sel = np.concatenate(
                        [
                            rng.choice(idx, min(96, len(idx)), replace=False)
                            for j in range(6)
                            if len(idx := np.where(stages == j)[0])
                        ]
                    ).astype(np.int32)
                    labels = stages[sel]
                    out = eng.model(
                        mx.array([ids]), cache=eng.model.make_cache(), logits_to_keep=1
                    )
                    mx.eval(out.logits)
            print("native replay", key, flush=True)
    if not np.isfinite(damage).all() or not (counts.sum(axis=(0, 2)) > 0).all():
        raise RuntimeError("Missing layer evidence")
    for matrix in interaction:
        np.fill_diagonal(matrix, 0)
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(
        tmp,
        counts=counts,
        mag=mag,
        damage=damage,
        docs=docs,
        interaction=interaction,
        internal=internal,
        external=external,
        exposure=exposure,
    )
    tmp.replace(path)
