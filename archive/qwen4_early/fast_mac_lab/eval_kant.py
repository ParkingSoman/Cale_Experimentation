"""Standalone projected residual network. No teacher states or attention maps."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from kant_capture import HERE, OUT, digest, save_json
from kant_metrics import auc
from kant_pairs import KANT_AXES


def attention(x, p, valid, freqs, *, use_kernel=True):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.gated_delta import gated_delta_update

    b, t, width = x.shape
    if "qg" in p:
        # Compute native head features solely from the projected coordinates.
        dh = p["qn"].size
        q, g = mx.split((x @ p["qg"].T).reshape(b, t, -1, 2 * dh), 2, axis=-1)
        k = (x @ p["k"].T).reshape(b, t, -1, dh)
        rep = q.shape[2] // k.shape[2]

        def rotary(z, norm):
            z = mx.fast.rms_norm(z, 1 + norm.astype(mx.float32), 1e-6).transpose(
                0, 2, 1, 3
            )
            positions = mx.maximum(mx.cumsum(valid.astype(mx.int32), axis=1) - 1, 0)
            f = positions[:, None, :, None] * freqs
            half = f.shape[-1]
            a, c = z[..., :half], z[..., half : 2 * half]
            return mx.concatenate(
                [
                    a * mx.cos(f) - c * mx.sin(f),
                    c * mx.cos(f) + a * mx.sin(f),
                    z[..., 2 * half :],
                ],
                axis=-1,
            )

        q = rotary(q, p["qn"])
        k = mx.repeat(rotary(k, p["kn"]), rep, axis=1)
        scores = (q @ k.swapaxes(-1, -2)) * dh**-0.5
        j = mx.arange(t)
        mask = (j[:, None] >= j[None, :]) & valid[:, None, :]
        alpha = mx.softmax(mx.where(mask[:, None], scores, -1e9), axis=-1)
        # Linearity permits value projection after mixing.
        retrieved = (alpha @ x[:, None]).transpose(0, 2, 1, 3)
        value = mx.repeat(p["val"].reshape(-1, dh, width), rep, axis=0)
        out = mx.einsum("bthk,hdk->bthd", retrieved, value) * mx.sigmoid(g)
    else:
        # Each DeltaNet head carries the projected coordinates. Convolution affects addressing only.
        dim = p["norm"].size
        qk = x @ p["qk"].T
        padded = mx.pad(qk, [(0, 0), (p["conv"].shape[1] - 1, 0), (0, 0)])
        qk = nn.silu(mx.conv1d(padded, p["conv"].astype(x.dtype), groups=qk.shape[-1]))
        q, k = mx.split(qk.reshape(b, t, -1, dim), 2, axis=2)

        def normalize(z):
            return z * mx.rsqrt((z * z).sum(axis=-1, keepdims=True) + 1e-6)

        hv = p["decay"].size
        values = mx.broadcast_to(x[:, :, None, :], (b, t, hv, width))
        retrieved, _ = gated_delta_update(
            normalize(q) * dim**-0.5,
            normalize(k),
            values,
            x @ p["a"].T,
            x @ p["b"].T,
            p["decay"],
            p["dt"],
            mask=valid,
            use_kernel=use_kernel,
        )
        raw = mx.einsum("bthk,hdk->bthd", retrieved, p["val"].reshape(hv, dim, width))
        out = mx.fast.rms_norm(raw, p["norm"].astype(x.dtype), 1e-6)
        out = out * mx.sigmoid((x @ p["z"].T).reshape(b, t, hv, dim))
    return out.reshape(b, t, -1) @ p["out"].T


def neurons(x, p):
    import mlx.core as mx
    import mlx.nn as nn

    shared = (nn.silu(x @ p["gate"].T) * (x @ p["up"].T)) @ p["down"].T
    shared = shared * mx.sigmoid(x @ p["shared"].T)
    flat = x.reshape(-1, x.shape[-1])
    logits = flat @ p["route"].T
    ids = mx.argpartition(-logits, kth=7, axis=1)[:, :8].astype(mx.uint32)
    weights = mx.softmax(mx.take_along_axis(logits, ids, axis=1), axis=1)
    # Expert projections have shapes [E,2M,width] and [E,width,M].
    lhs = mx.arange(len(flat), dtype=mx.uint32)[:, None]
    gu = mx.gather_mm(
        flat[:, None, :].astype(mx.float16),
        p["gu"].swapaxes(-1, -2),
        lhs_indices=lhs,
        rhs_indices=ids,
    )
    gate, up = mx.split(gu, 2, axis=-1)
    down = mx.gather_mm(nn.silu(gate) * up, p["dn"].swapaxes(-1, -2), rhs_indices=ids)
    return shared + (down[:, :, 0, :].astype(mx.float32) * weights[..., None]).sum(
        axis=1
    ).reshape(x.shape)


def forward(model, seqs, drop=None, *, trace_tokens=False, use_kernel=True):
    import mlx.core as mx

    width = model["embedding"].shape[1]
    if drop is not None and drop not in range(width):
        raise ValueError("Invalid coordinate")
    ids = np.zeros((len(seqs), max(map(len, seqs))), np.int32)
    valid = np.zeros_like(ids, dtype=bool)
    for i, row in enumerate(seqs):
        ids[i, -len(row) :] = row
        valid[i, -len(row) :] = True
    valid = mx.array(valid)
    mask = valid[..., None].astype(mx.float32)
    if drop is not None:
        mask = mask * mx.array([float(j != drop) for j in range(width)])
    z = model["embedding"][mx.array(ids)] * mask
    path = [z if trace_tokens else z[:, -1]]
    for layer in range(40):
        p = {
            k.split(".", 1)[1]: v for k, v in model.items() if k.startswith(f"{layer}.")
        }
        # Named coordinates carry over unchanged between layers. No ambient reprojection.
        x = mx.fast.rms_norm(z, None, 1e-6)
        z = (
            z + attention(x, p, valid, model["inv_freq"], use_kernel=use_kernel)
        ) * mask
        z = (z + neurons(mx.fast.rms_norm(z, None, 1e-6), p)) * mask
        mx.eval(z)
        path.append(z if trace_tokens else z[:, -1])
    trajectory = np.array(mx.stack(path, axis=1))
    if width == 2:
        # Two dot products. Avoid reduced-precision Metal GEMMs at the decision boundary.
        final = trajectory[:, -1, -1] if trace_tokens else trajectory[:, -1]
        scores = final.astype(np.float64) @ np.array(model["answer"]).T
    else:
        scores = np.array(z[:, -1] @ model["answer"])
    if not np.isfinite(trajectory).all() or not np.isfinite(scores).all():
        raise ArithmeticError("Invalid projected trajectory")
    return scores, trajectory


def metrics(items, scores):
    scores = np.asarray(scores)
    ys = np.array([item.gold == "True" for item in items])
    correct = scores * np.where(ys, 1, -1) > 0

    def summary(sel):
        pos, neg = sel & ys, sel & ~ys
        return dict(
            n=int(sel.sum()),
            accuracy=float(correct[sel].mean()),
            balanced_accuracy=float((correct[pos].mean() + correct[neg].mean()) / 2),
            auroc=auc(scores[pos], scores[neg]),
        )

    result = {"overall": summary(np.ones(len(items), bool))}
    for group in sorted({item.suite for item in items}):
        select = np.array([item.suite == group for item in items])
        m = summary(select)
        if group in ("select_table", "xor_table"):
            cells = {}
            for j in np.flatnonzero(select):
                item = items[j]
                key = "".join(str(int(x)) for x in item.init_state)
                cells.setdefault(key, []).append(
                    dict(
                        id=item.item_id,
                        score=float(scores[j]),
                        gold=item.gold,
                        correct=bool(correct[j]),
                    )
                )
            m["truth_table"] = cells
            m["perfect"] = bool(correct[select].all())
        result[group] = m
    return result


def benchmark():
    sys.path.insert(0, str(HERE.parent / "unified_smooth_lab"))
    from qwen4_protocol_and_graders import encode_qwen4_user_ids
    from python_emergence_suite import build_python_emergence_suite
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(HERE.parent / "local_mac_lab/kit/tokenizer/tokenizer-compat"),
        local_files_only=True,
        trust_remote_code=False,
    )
    items = [it for group in build_python_emergence_suite().values() for it in group]
    if len(items) != 176 or len({it.item_id for it in items}) != 176:
        raise ValueError("Unexpected Python suite")
    return items, [
        encode_qwen4_user_ids(tok, item.prompt, reasoning_effort="off")
        for item in items
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempt", type=int, default=0)
    root = OUT / f"attempt_{ap.parse_args().attempt}"
    if "qwen4_q4_engine" in sys.modules or not (root / "export.json").exists():
        raise RuntimeError("Requires a separate process and a qualified export")
    meta = json.loads((root / "export.json").read_text())
    if digest(root / "verified.npy") != meta["verified"]:
        raise RuntimeError("Basis mismatch")
    import mlx.core as mx

    items, seqs = benchmark()
    if "qwen4_q4_engine" in sys.modules:
        raise RuntimeError("Teacher imported")
    # Load and materialize every projected weight before timing inference.
    mx.set_wired_limit(2 * 1024**3)
    models = {}
    for arm in ("kant", "random", "shuffle", "pca"):
        path = root / f"{arm}.safetensors"
        if digest(path) != meta["arms"][arm]["sha256"]:
            raise RuntimeError("Changed model")
        models[arm] = mx.load(str(path))
        mx.eval(models[arm])
    t0 = time.perf_counter()
    report = {}
    paths = {"ids": np.array([it.item_id for it in items])}
    for arm, drop in [(a, None) for a in models] + [("kant", i) for i in range(4)]:
        name = arm if drop is None else "without_" + KANT_AXES[drop]
        chunks = [
            forward(models[arm], seqs[i : i + 8], drop) for i in range(0, len(seqs), 8)
        ]
        scores, trajectory = [np.concatenate(parts) for parts in zip(*chunks)]
        report[name] = metrics(items, scores)
        paths[name] = trajectory
        paths[name + "_scores"] = scores
    elapsed = time.perf_counter() - t0
    np.savez(root / "trajectories.npz", **paths)
    save_json(
        root / "python.json",
        dict(elapsed=elapsed, metrics=report, source=digest(Path(__file__))),
    )
    print("Elapsed", elapsed, "s", report["kant"]["overall"])


if __name__ == "__main__":
    main()
