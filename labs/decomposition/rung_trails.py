"""Qwen4 adaptation of whole_tree/unified_tree_compiler.generate_natural_trails."""

from pathlib import Path
import time
import numpy as np
from scipy.stats import qmc
from tree_run import engine, steady, worker, save, sha, load, OUT, BASE

HOME = OUT / "rungs_v1"
N, T, B = 512, 128, 8


def quantiles(n=N, length=T):
    assert n % 4 == 0
    raw = qmc.Sobol(length + 1, scramble=False).random_base2(n.bit_length())[
        1 : n + 1, :length
    ]
    return (
        raw.reshape(4, n // 4, length).transpose(1, 0, 2).reshape(n, length).astype("f")
    )


def union():
    import mlx.core as mx

    HOME.mkdir(parents=True, exist_ok=True)
    meta = dict(
        source=sha(Path(__file__)),
        weights=sha(BASE / "verified.json"),
        n=N,
        length=T,
        batch=B,
    )
    rec = HOME / "trails.json"
    if rec.exists():
        r = load(rec)
        if r["recipe"] != meta or r["sha"] != sha(HOME / "ids.npy"):
            raise ValueError("Trail provenance mismatch")
        return
    e = engine("parent")
    model = e.model
    cfg = load(BASE / "weights/config.json")["text_config"]
    eos = cfg["eos_token_id"]

    def logits(ids, cache):
        return (
            model(ids[:, None], cache=cache, logits_to_keep=1)
            .logits[:, -1, :]
            .astype(mx.float32)
        )

    y = logits(mx.array([eos]), model.make_cache())
    y[:, eos] = -float("inf")
    reset = mx.argmax(y).item()
    norms = []
    for k in range(0, cfg["vocab_size"], 4096):
        em = model.model.embed_tokens(mx.arange(k, min(k + 4096, cfg["vocab_size"])))
        norms.append(np.asarray(mx.sum(em.astype(mx.float32) ** 2, axis=-1)))
    valid = np.flatnonzero(np.concatenate(norms) > 1e-16)
    starts = np.full(N, reset, "i")
    starts.reshape(-1, 4)[:, 2:] = valid[
        np.linspace(0, len(valid) - 1, N // 2).astype(int)
    ].reshape(-1, 2)
    u = quantiles()
    t = time.monotonic()
    chunks = []
    for lo in range(0, N, B):
        p = HOME / f"trails-{lo}.json"
        if not p.exists():
            steady()
            cache = model.make_cache()
            cur = mx.array(starts[lo : lo + B])
            draws = mx.array(u[lo : lo + B])
            rows = []
            for j in range(T):
                z = logits(cur, cache)
                z[:, eos] = mx.where(cur == eos, -float("inf"), z[:, eos])
                cdf = mx.cumsum(mx.softmax(z, axis=-1, precise=True), axis=-1)
                cdf[:, -1] = 1
                cur = mx.sum(cdf < draws[:, j : j + 1], axis=-1).astype(mx.int32)
                mx.eval(cur)
                rows.append(cur)
                if j % 32 == 31:
                    print(
                        lo, j + 1, round(time.monotonic() - t, 1), e.stats(), flush=True
                    )
                    steady()
            ids = np.asarray(mx.stack(rows, axis=1))
            del cache, rows, z, cdf
            if ids.min() < 0 or ids.max() >= cfg["vocab_size"]:
                raise ArithmeticError("Invalid draw")
            save(p, dict(recipe=meta, reset=reset, ids=ids.tolist()))
        part = load(p)
        if part["recipe"] != meta or part["reset"] != reset:
            raise ValueError(p)
        chunks.extend(part["ids"])
    ids = np.asarray(chunks, dtype="i")
    np.save(HOME / "ids.npy", ids)
    save(
        rec,
        dict(
            recipe=meta,
            reset=reset,
            unique=len(np.unique(ids)),
            eos=int((ids == eos).sum()),
            sha=sha(HOME / "ids.npy"),
            identity=e.identity,
        ),
    )
    print(load(rec))


if __name__ == "__main__":
    with worker():
        union()
