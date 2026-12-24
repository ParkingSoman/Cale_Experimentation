"""Sketch direct residual-path derivatives. No token IDs, targets or regression."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np

HERE = Path(__file__).resolve().parent
BB = HERE.parent / "kit/qwen4_backbone_1.81B_bf16.safetensors"
D, S = 2048, 4


def tensor(p, k, rows=None):
    with p.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        meta = json.loads(f.read(n))[k]
    kind = meta["dtype"]
    dt = {"BF16": "<u2", "F32": "<f4"}[kind]
    w = np.memmap(
        p,
        dtype=dt,
        mode="r",
        shape=tuple(meta["shape"]),
        offset=8 + n + meta["data_offsets"][0],
    )
    if rows is not None:
        w = w[rows]
    if kind == "BF16":
        return (w.astype(np.uint32) << 16).view(np.float32)
    return np.array(w)


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def hc(h, gain, down, up, cotangent):
    """Exact vector-Jacobian products through group RMS, dynamic mixing and mean."""
    s = h.shape[1]
    inv = (np.mean(h * h, axis=-1, keepdims=True) + 1e-6) ** (-0.5)
    unit = h * inv
    z = (unit * gain).reshape(len(h), -1)
    u = (z @ down.T) / s
    g = sig(u)
    m = sig((u * g) @ up.T)
    value = (m * z).reshape(h.shape).mean(1)
    c = np.broadcast_to(cotangent[:, None, :], h.shape).reshape(z.shape) / s
    du = ((z * c * m * (1 - m)) @ up) * (g + u * g * (1 - g))
    dx = (c * m + (du @ down) / s).reshape(h.shape) * gain
    return value, inv * (dx - unit * np.mean(unit * dx, axis=-1, keepdims=True))


def weight(i, k, rows=None):
    return tensor(BB, f"model.language_model.layers.{i}.{k}.weight", rows)


def reader(i, tag, h, c):
    def w(k):
        return weight(i, tag + "_hyper_connection." + k)

    return hc(
        h,
        1 + w("hc_norm").reshape(S, D),
        w("input_mix_weight_down"),
        w("input_mix_weight_up"),
        c,
    )[1]


def sketch(start, layers, seed, n=64):
    """Independent spherical states for each reader, equal total mass per branch.
    All earlier residual updates held fixed. This is only the direct path.
    """
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((n, S, D), dtype=np.float32)
    p = "mlp_hyper_connection."
    z = h / np.sqrt((h * h).mean(2, keepdims=True) + 1e-6)
    z = z.reshape(n, -1) * (1 + weight(start, p + "hc_norm"))
    inj = 2 * sig((z @ weight(start, p + "block_inject_weight").T) / S)
    rows = []
    for i in layers:
        if i % 4 == 3:
            attn = [
                ("self_attn.q_proj", 8192),
                ("self_attn.k_proj", 512),
                ("self_attn.v_proj", 512),
            ]
        else:
            attn = [
                ("linear_attn.in_proj_qkv", 8192),
                ("linear_attn.in_proj_z", 4096),
                ("linear_attn.in_proj_a", 32),
                ("linear_attn.in_proj_b", 32),
            ]
        for tag, blocks in [
            ("attn", attn),
            (
                "mlp",
                [
                    ("mlp.gate", 256),
                    ("mlp.shared_expert.gate_proj", 512),
                    ("mlp.shared_expert.up_proj", 512),
                ],
            ),
        ]:
            # Sample rows per block. Remove the router common mode.
            samples = []
            for (k, size), part in zip(
                blocks, np.array_split(np.arange(n), len(blocks))
            ):
                idx = rng.choice(size, len(part), replace=len(part) > size)
                c = weight(i, k, idx)
                if k == "mlp.gate":
                    c -= weight(i, k).mean(0)
                samples.append(
                    c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
                )
            x = rng.standard_normal((n, S, D), dtype=np.float32)
            grad = reader(i, tag, x, np.concatenate(samples))
            v = (grad * inj[:, :, None]).sum(1)
            rows.append(v / np.linalg.norm(v))
    return np.concatenate(rows)


def spectrum(x):
    e, u = np.linalg.eigh(x.T @ x)
    e = np.maximum(e[::-1], 0)
    return u[:, ::-1].copy(), np.cumsum(e) / e.sum()


def basis(start=12):
    path = HERE / "cache"
    path.mkdir(exist_ok=True)
    dest = path / f"basis{start}.npz"
    t = time.monotonic()
    train = sketch(start, range(start + 1, 40), 1609)
    q, frac = spectrum(train)
    rand = np.linalg.qr(np.random.default_rng(420).standard_normal((D, 128)))[0].astype(
        "f"
    )
    static = tensor(
        HERE.parents[1] / "purification_campaign/out/directions.safetensors",
        f"{start}.high",
    )
    bases = dict(high=q[:, :128], low=q[:, -128:], random=rand, static=static)
    # Independent random states and readout rows. Do NOT label this model accuracy.
    report = dict(
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        bb_mtime=BB.stat().st_mtime_ns,
        layer=start,
        r90=int(np.searchsorted(frac, 0.9) + 1),
        fitting_rows=len(train),
        rank128=float(frac[127]),
        validation={},
    )
    for lo, hi in [(start + 1, start + 2), (start + 2, start + 4), (start + 4, 40)]:
        x = sketch(start, range(lo, hi), 8740 + lo)
        report["validation"][f"{lo}-{hi - 1}"] = {
            k: float(np.sum((x @ v) ** 2) / np.sum(x * x)) for k, v in bases.items()
        }
    report["seconds"] = time.monotonic() - t
    np.savez(dest, **bases)
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    basis()
