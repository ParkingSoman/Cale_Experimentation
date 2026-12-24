"""Local four-stream causal replay with a fixed weight-only basis."""

import argparse
import json
import time

import numpy as np
import mlx.core as mx
import microscope as m
from microscope import D, S, F, BF, CACHE, HERE, CAL, DEV


def norm(x):
    return mx.sqrt(mx.sum(x.astype(F) ** 2, axis=-1, keepdims=True))


def projection(y, q):
    return (y @ q) @ q.T


def transforms(y, bases, mode):
    v = y.astype(F)
    out = dict(base=y, identity=y, zero=mx.zeros_like(y))
    for k, q in bases.items():
        p = projection(v, q)
        if mode == "pulse":
            # Unit-matched signed perturbations, not equivalent to deleting a projection.
            scale = 0.25 * norm(v) / mx.maximum(norm(p), 1e-20)
            out[k] = (v - scale * p).astype(BF)
        else:
            out["keep_" + k] = p.astype(BF)
            out["drop_" + k] = (v - p).astype(BF)
    if mode == "subspace":
        q = bases["high"]
        out["axes"] = (
            v
            * mx.array(
                np.isin(
                    np.arange(D), np.argsort(-np.asarray(mx.sum(q * q, axis=1)))[:128]
                )
            )
        ).astype(BF)
    return out


def distance(x, count, b):
    v = x.astype(F).reshape(count, b, -1)
    return (norm(v - v[:1]) / mx.maximum(norm(v[:1]), 1e-12)).squeeze(-1)


def at(x, pos):
    return x[mx.arange(len(pos)), pos]


def stats(block, h, clean_delta, pos, final, count, b, mask, weights):
    # For the isolated direct path, add the realized L12 four-stream difference
    # to the clean residual at this depth. All intervening writes stay clean.
    skip = (at(h[:b], pos[:b]).astype(F)[None] + clean_delta).astype(BF)
    direct = block.attn_hc(skip.reshape(count * b, 1, -1))[0]
    a, x, y, state = m.attention(block, h)
    z, gate, shared, moe = m.mlp(block, a, weights)
    new = m.finish(a, gate, shared, moe)

    def dist(v):
        return distance(v, count, b)

    stream = at(new, pos).reshape(count * b, S, D)
    r = dict(
        direct=dist(direct),
        read=dist(at(x, pos)),
        attention=dist(at(y, pos)),
        later_attention=dist(at(y, final)),
        later_read=dist(at(x, final)),
        mlp=dist(at(z, pos)),
        shared=dist(at(shared, pos)),
        moe=dist(at(moe, pos)),
        later_residual=dist(at(new, final)),
    )
    for j in range(S):
        r[f"stream{j}"] = dist(stream[:, j])
    if state is not None:
        # Last recurrent state only comparable for rows without padding.
        r["state"] = dist(state)
    idx, _ = m._topk_router_fp32(at(z, pos), block.router_w, 8)
    idx = idx.reshape(count, b, 8)
    retained = mx.any(idx[:, :, :, None] == idx[:1, :, None, :], axis=3)
    r["router_swaps"] = 8 - mx.sum(retained, axis=2)
    before = mx.max(
        mx.abs(
            (new.astype(F).reshape(count, b, -1, S * D) - new[:b].astype(F)[None])
            * mask[None, :, :, None]
        )
    )
    mx.eval(new, r, before)
    if before.item() != 0:
        raise RuntimeError(f"Noncausal change before source {before.item()}")
    return new, r


def run(start, end, mode):
    m.guard()
    m.check(end)
    path = CACHE / f"basis{start}.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    assert (
        meta["source"] == m.sha(HERE / "geometry.py")
        and meta["bb_mtime"] == m.BB.stat().st_mtime_ns
    )
    bases = {k: mx.array(v) for k, v in np.load(path).items()}
    ids = m.prompts()
    prefix_path = CACHE / f"prefix-{start}-{m.cache_id(start, ids)}.safetensors"
    h = m.prefix(start, ids)[len(CAL) :]
    ids = ids[len(CAL) :]
    t = time.monotonic()
    block = m.layer(start)
    a = m.attention(block, h)[0]
    weights = m.bank(start)
    x, gate, sh, y = m.mlp(block, a, weights)
    mx.eval(x, gate, sh, y)
    b, length, _ = y.shape
    last = mx.array([len(s) - 1 for s in ids])
    # One isolated pulse ten positions before the decision, or edit every valid token.
    single = mode in ("pulse", "streams")
    source = last - 10 if single else last
    assert min(map(len, ids)) > 10
    valid = mx.arange(length)[None, :] <= last[:, None]
    affected = mx.arange(length)[None, :] == source[:, None] if single else valid
    before = (
        mx.arange(length)[None, :] < source[:, None] if single else mx.zeros_like(valid)
    )
    if mode == "native":
        from native import variants

        variants_y = variants(x, block.router_w, weights, y, bases["high"])
    elif mode == "translate":
        from translation import fold

        variants_y = fold(x, block.router_w, weights, y, bases, start)
    elif mode == "streams":
        variants_y = dict(base=y, identity=y, zero=mx.zeros_like(y))
    else:
        variants_y = transforms(y, bases, mode)
    del weights
    states = [
        m.finish(a, gate, sh, mx.where(affected[..., None], v, y))
        for v in variants_y.values()
    ]
    if mode == "streams":
        for j in range(S):
            select = (mx.arange(S) == j)[None, None, :, None]
            for k, mask in [("remove", select), ("only", ~select)]:
                states.append(
                    mx.where(
                        mask,
                        states[2].reshape(b, length, S, D),
                        states[0].reshape(b, length, S, D),
                    ).reshape(h.shape)
                )
                variants_y[f"{k}{j}"] = y
    names = list(variants_y)
    count = len(names)
    pos, final = mx.tile(source, count), mx.tile(last, count)
    h = mx.concatenate(states)
    del states
    delta = (
        at(h, pos).astype(F).reshape(count, b, -1) - at(h[:b], source).astype(F)[None]
    )
    energy = distance(at(mx.concatenate(list(variants_y.values())), pos), count, b)
    realized = norm(delta).squeeze(-1)
    fraction = realized / mx.maximum(realized[2:3], 1e-20)
    mx.eval(h, delta, energy, fraction)
    assert mx.array_equal(h[:b], h[b : 2 * b]).item()
    del variants_y, block, a, x, gate, sh, y
    report = dict(
        prefix=prefix_path.name,
        prefix_sha=m.sha(prefix_path),
        layer=start,
        end=end,
        mode=mode,
        ple=False,
        precision="BF16",
        dev=DEV,
        ids=ids,
        source=source.tolist(),
        basis=m.sha(path),
        shards=m.identity(end),
        scripts={p.name: m.sha(p) for p in HERE.glob("*.py")},
        seconds={},
        rows={k: dict(write=v, reads={}) for k, v in zip(names, energy.tolist())},
    )
    for name, values in zip(names, fraction.tolist()):
        report["rows"][name]["relative_injection"] = values
    for i in range(start + 1, end + 1):
        m.guard()
        block = m.layer(i)
        h, r = stats(block, h, delta, pos, final, count, b, before, m.bank(i))
        for key, v in r.items():
            values = v.tolist()
            if max(values[1]) != 0 or not np.all(np.isfinite(values)):
                raise RuntimeError(
                    f"Identity drift or invalid value L{i} {key}: {values[1]}"
                )
            for name, row in zip(names, values):
                if key == "state":
                    row = [v if len(s) == length else None for s, v in zip(ids, row)]
                report["rows"][name]["reads"].setdefault(str(i), {})[key] = row
        elapsed = time.monotonic() - t
        report["seconds"][str(i)] = elapsed
        print(
            i,
            round(elapsed, 2),
            "s",
            dict(
                zip(
                    names,
                    np.median(np.asarray(r["later_residual"]), axis=1)
                    .round(5)
                    .tolist(),
                )
            ),
            flush=True,
        )
        del block, r
    if end == 39:
        f = m.LazySafetensorsDict(m.BB)
        sd = {k: f[k] for k in f.keys() if "hyper_connection_mixer." in k}
        f._fp.close()
        mix = m.rt.MlxGatedResidual(
            sd, "model.language_model.hyper_connection_mixer.", S, D, 1e-6, False, BF
        )
        vec = mix(at(h, final)[:, None, :])[:, 0]
        head = m.read(m.BB, ["lm_head.weight"])["lm_head.weight"]
        logits = (vec @ head.T).astype(F).reshape(count, b, -1)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        kl = mx.sum(mx.exp(logp[:1]) * (logp[:1] - logp), axis=-1)
        top = mx.argmax(logits, axis=-1)
        assert mx.array_equal(logits[0], logits[1]).item()
        for k, div, token in zip(names, kl.tolist(), top.tolist()):
            report["rows"][k].update(kl=div, top=token)
    report["peak_gib"] = mx.get_peak_memory() / 2**30
    report["elapsed"] = time.monotonic() - t
    dest = HERE / f"L{start}_{mode}_to{end}.json"
    dest.write_text(json.dumps(report, allow_nan=False))
    print(dest, report["peak_gib"], "GiB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=12)
    ap.add_argument("--end", type=int, default=15)
    ap.add_argument(
        "--mode",
        choices=["pulse", "subspace", "streams", "native", "translate"],
        default="pulse",
    )
    args = ap.parse_args()
    run(args.start, args.end, args.mode)
