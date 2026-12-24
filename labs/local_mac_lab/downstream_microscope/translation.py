"""Weight-only reduced-rank coordinates for the routed write. No model outputs used."""

from pathlib import Path
import numpy as np


def coordinates(cov, readers, rank):
    # If C=LL', the weighted loss is ||J(I-DE')L||_F^2.
    # Top right singular vectors of JL give D=LV, E=L^(-T)V.
    # This optimization uses a diagonal activity prior across native neurons.
    L = np.linalg.cholesky(cov)
    a = readers @ L
    vals, v = np.linalg.eigh(a.T @ a)
    v = v[:, ::-1][:, :rank].copy()
    encoder = np.linalg.solve(L.T, v)
    decoder = L @ v
    np.testing.assert_allclose(encoder.T @ decoder, np.eye(rank), atol=3e-5)
    return encoder, decoder, vals[::-1]


def prepare(start):
    import geometry as g
    import hashlib
    import json
    import time

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    t = time.monotonic()
    src = g.HERE.parents[1] / "purification_campaign/out"
    index = json.loads((src / "model.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{start}.mlp.experts."

    def shard(key):
        num = int(index[prefix + key].split("-")[1])
        file = src / "weights" / f"{num}.safetensors"
        digest = file.with_suffix(".sha256").read_text().strip()
        st = file.stat()
        verified = g.HERE / "cache" / f"{file.name}.verified"
        assert (
            verified.read_text()
            == f"{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{digest}"
        )
        return file

    gu = shard("gate_up_proj")
    w = shard("down_proj")
    c = np.zeros((g.D, g.D), dtype=np.float32)
    for i in range(0, 256, 2):
        cols = slice(i, i + 2)
        gate, up = np.split(g.tensor(gu, prefix + "gate_up_proj", cols), 2, axis=1)
        # Isotropic Gaussian moment E[(g.x)^2 (u.x)^2], linearizing SiLU.
        var = (gate**2).sum(2) * (up**2).sum(2) + 2 * (gate * up).sum(2) ** 2
        z = g.tensor(w, prefix + "down_proj", cols).transpose(0, 2, 1) * np.sqrt(
            var[:, :, None]
        )
        z = z.reshape(-1, g.D)
        c += z.T @ z
    c = c.astype(np.float64)
    J = g.sketch(start, range(start + 1, 40), 1609)
    e, d, vals = coordinates(c, J, 128)
    ev, p = np.linalg.eigh(c)
    p = p[:, ::-1][:, :128]
    dest = g.HERE / "cache" / f"coordinates{start}.npz"
    np.savez(
        dest,
        encoder=e.astype("f"),
        decoder=d.astype("f"),
        writer=p.astype("f"),
        source=sha(Path(__file__)),
        geometry=sha(Path(g.__file__)),
        shard_digest=w.with_suffix(".sha256").read_text().strip(),
    )
    print(
        "weighted and ordinary prior fractions",
        vals[:128].sum() / vals.sum(),
        ev[-128:].sum() / ev.sum(),
        "seconds",
        time.monotonic() - t,
        flush=True,
    )


def fold(x, router, weights, ref, bases, start):
    import microscope as m
    import mlx.core as mx
    import mlx.nn as nn

    q = np.load(m.CACHE / f"coordinates{start}.npz")
    assert q["source"] == m.sha(Path(__file__)) and q["geometry"] == m.sha(
        m.HERE / "geometry.py"
    )
    assert q["shard_digest"] == m.identity(start)[m.shard(m.keys(start)[1]).name]
    enc, dec, p = [mx.array(q[k]) for k in ("encoder", "decoder", "writer")]
    gu, w = weights
    flat = x.reshape(-1, m.D)
    ti, tw = m._topk_router_fp32(flat, router, 8)
    g, u = mx.split(
        mx.gather_mm(flat[:, None, None, :], gu.swapaxes(-1, -2), rhs_indices=ti),
        2,
        axis=-1,
    )
    act = nn.silu(g) * u
    mx.eval(act)

    def apply(e, d):
        # Fold into all 131072 write columns. No per-input access to the full
        # down bank in the compressed forward. E disappears after conversion.
        down = (e.T @ w.astype(m.F)).astype(m.BF)
        mx.eval(down)
        v = mx.gather_mm(act, down.swapaxes(-1, -2), rhs_indices=ti).squeeze(2)
        y = (
            mx.sum(v.astype(m.F) * tw[:, :, None], axis=1)
            @ d.astype(m.BF).astype(m.F).T
        )
        out = y.astype(m.BF).reshape(x.shape)
        mx.eval(out)
        return out

    results = dict(base=ref, identity=ref, zero=mx.zeros_like(ref))
    for name, e, d in [
        ("translated", enc, dec),
        ("writer", p, p),
        ("reader", bases["high"], bases["high"]),
        ("static", bases["static"], bases["static"]),
        ("random", bases["random"], bases["random"]),
    ]:
        results[name] = apply(e, d)
    for r in (16, 64):
        results[f"translated{r}"] = apply(enc[:, :r], dec[:, :r])
        results[f"writer{r}"] = apply(p[:, :r], p[:, :r])
    a = np.load(m.CACHE / f"aggregate{start}.npz")
    for name in ("stories_code", "chat_multi"):
        e, d, p = [mx.array(a[name + "_" + k]) for k in "EDP"]
        results[name] = apply(e, d)
        results[name + "_pca"] = apply(p, p)
    return results


if __name__ == "__main__":
    prepare(12)
