"""Measure intrinsic router demand in native dialog mode. Never supplies a task."""

from pathlib import Path
import numpy as np
from rung_prices import cache_path, OUT, merge50, save as mask_report, sha
from rung_relative import relative
from rung_trails import quantiles
from tree_run import BASE, save, worker, load, steady

ROOT = OUT / "protocol"
N, T, B = 64, 256, 8


def headers(tok):
    # Derive the three transitions from the pinned official tokenizer.
    # Strip any default system instruction, even the effort directive.
    seq = tok.encode_chat([dict(role="user", content="")], reasoning_effort="low")
    start = tok.control_id("<|im_start|>")
    end = tok.control_id("<|im_end|>")
    a, b = [i for i, t in enumerate(seq) if t == start][-2:]
    j = seq.index(end, a)
    assert seq[-1] == tok.control_id("<think>") and a < j < b
    return seq[a:j], seq[j:b], seq[b:]


def draw(tok, model, lo):
    import mlx.core as mx

    user, close, assistant = headers(tok)
    begin = len(user)
    ids = np.zeros((B, T), dtype="i")
    ids[:, :begin] = user
    draws = mx.array(quantiles(N, T)[lo : lo + B])
    cache = model.make_cache()
    cur = mx.array(ids[:, :begin])
    roles = np.zeros(B, "i")
    change = [[] for _ in range(B)]
    turns = 0
    for i in range(begin, T):
        z = model(cur, cache=cache, logits_to_keep=1).logits[:, -1].astype(mx.float32)
        cdf = mx.cumsum(mx.softmax(z, axis=-1, precise=True), axis=-1)
        cdf[:, -1] = 1
        next_token = np.asarray(mx.sum(cdf < draws[:, i : i + 1], axis=-1))
        for j, value in enumerate(next_token):
            pending = change[j]
            if not pending and value in tok.stop_ids:
                pending.extend(close + (user if roles[j] else assistant))
                roles[j] = 1 - roles[j]
                turns += 1
            ids[j, i] = pending.pop(0) if pending else value
        cur = mx.array(ids[:, i : i + 1])
    return dict(ids=ids.tolist(), transitions=turns)


def bank():
    import mlx.core as mx
    from tree_run import engine

    ROOT.mkdir(parents=True, exist_ok=True)
    recipe = dict(
        n=N, t=T, b=B, weights=sha(BASE / "verified.json"), source=sha(Path(__file__))
    )
    e = None
    batches = []
    for lo in range(0, N, B):
        path = ROOT / f"draw{lo}.json"
        if not path.exists():
            if e is None:
                e = engine("parent")
            steady()
            save(path, dict(recipe=recipe, **draw(e.tok, e.model, lo)))
        r = load(path)
        assert r["recipe"] == recipe
        batches.extend(r["ids"])
        print("native dialog", lo, r["transitions"], flush=True)
    if e is None:
        e = engine("parent")
    from rung_capture import block

    net = e.model.model
    x = mx.array(batches)
    hidden = mx.tile(net.embed_tokens(x), (1, 1, 4))
    result = []
    for i, b in enumerate(net.layers):
        steady()
        following = []
        total = np.zeros(256)
        for j in range(0, N, B):
            h, s = block(b, hidden[j : j + B], x[j : j + B])
            ix = s["idx"]
            w = s["prob"].astype(mx.float32)
            mx.eval(h, ix, w)
            total += np.bincount(
                np.asarray(ix).ravel(), np.asarray(w).ravel() ** 2, minlength=256
            )
            following.append(h)
        hidden = mx.concatenate(following)
        mx.eval(hidden)
        result.append(total)
    path = ROOT / "usage.npy"
    np.save(path, np.stack(result))
    save(path.with_suffix(".json"), dict(sha=sha(path), recipe=recipe))


def select():
    path = ROOT / "usage.npy"
    log = load(path.with_suffix(".json"))
    assert sha(path) == log["sha"]
    # Model-generated conversation estimates usage. Pool the broad native prior
    # at one equivalent trajectory to avoid treating missing samples as free.
    weights = np.load(path)
    factor = relative(False)
    for i, w in enumerate(weights):
        with np.load(cache_path(i)) as f:
            m = np.bincount(
                f["ix"].ravel(), f["w"].astype(float).ravel() ** 2, minlength=256
            )
        w = w + m * (w.sum() / m.sum()) / N
        factor[i] *= (w / w.mean())[:, None]
    name = "dialog"
    rec = mask_report(name, merge50("blind", factor))
    rec.update(usage=log)
    save(OUT / f"{name}.json", rec)


if __name__ == "__main__":
    with worker():
        bank()
        select()
