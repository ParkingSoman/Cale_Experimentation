"""Diagnostic donor swaps only. Never count a swap as evidence for a fixed direction."""

from contextlib import contextmanager
import numpy as np
from kant_capture import (
    OUT,
    inputs,
    open_teacher,
    check_identity,
    save_json,
    digest,
    HERE,
)
from kant_pairs import build, KANT_AXES
from qualify_kant import PILOT


def bank(eng):
    for layer in eng.layers:
        if layer.linear_attn is not None:
            yield layer.linear_attn, "out_proj", layer.linear_attn.num_v_heads
        else:
            yield layer.self_attn, "o_proj", layer.self_attn.num_heads


@contextmanager
def tap(eng, callback):
    original = []
    try:
        for l, (block, key, n) in enumerate(bank(eng)):
            proj = getattr(block, key)
            original.append((block, key, proj))

            def wrapped(z, l=l, proj=proj, n=n):
                return proj(callback(l, z, n))

            setattr(block, key, wrapped)
        yield
    finally:
        for block, key, proj in original:
            setattr(block, key, proj)


def first_diff(a, b):
    return next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)


def regions(rows):
    # One batch = two scenarios or one scenario asked in both directions.
    T = max(len(ids) for ids, _ in rows)
    masks = {
        k: np.zeros((4, T), bool)
        for k in ["evidence", "period", "subject", "question", "response", "final"]
    }
    for i, (ids, loc) in enumerate(rows):
        other, j = rows[i ^ 1]
        assert len(ids) == len(other) and loc == j
        pad = T - len(ids)
        start = pad + first_diff(ids, other)
        ask = pad + first_diff(ids, rows[i ^ 2][0])
        end = pad + loc
        stop = ask + 2
        assert start <= end < ask < stop < T
        for key, a, b in [
            ("evidence", start, end),
            ("period", end, end + 1),
            ("subject", end + 1, ask),
            ("question", ask, stop),
            ("response", stop, T - 1),
            ("final", T - 1, T),
        ]:
            masks[key][i, a:b] = True
    return masks


def forward(eng, rows, callback=None, labels=("Yes", "No")):
    ids = [x[0] for x in rows]

    def run():
        lg = eng.forward_logits_batched(ids, batch_size=4)["logits"]
        return (
            lg[:, eng.token_id_for_word(labels[0])]
            - lg[:, eng.token_id_for_word(labels[1])]
        )

    if callback is None:
        return run()
    with tap(eng, callback):
        return run()


def probe(eng, dev):
    import mlx.core as mx

    records = {}
    for start in (0, 2):
        rows = inputs(eng, dev[start : start + 2])
        masks = regions(rows)
        order = np.argsort([len(r[0]) for r in rows], kind="stable")
        donor = mx.array(np.argsort(order)[order ^ 1].astype(np.int32))
        clean = {}

        def capture(l, z, n):
            clean[l] = z
            return z

        baseline = forward(eng, rows, capture)
        assert len(clean) == 40 and np.array_equal(baseline, forward(eng, rows))
        records.setdefault("baseline", []).extend(baseline.tolist())
        for k, mask in masks.items():
            gate = mx.array(mask[order, ..., None])

            def swap(l, z, n):
                return mx.where(gate, clean[l][donor], z)

            values = forward(eng, rows, swap)
            records.setdefault(k, []).extend(values.tolist())
        clean.clear()
    for k, v in records.items():
        delta = (np.array(records["baseline"]) - np.array(v)) * np.tile(
            [1, -1, -1, 1], 2
        )
        print(
            k,
            round(delta.mean(), 2),
            int((delta > 0).sum()),
            np.round(delta, 1),
            flush=True,
        )
    return records


if __name__ == "__main__":
    eng = open_teacher()
    check_identity(eng)
    root = OUT / "head_probe"
    root.mkdir(exist_ok=True)
    for a in KANT_AXES[::-1]:
        print(a, flush=True)
        dev = [p for p in build("dev", 1) if p.axis == a]
        report = probe(eng, [dev[i] for i in PILOT[:4]])
        save_json(
            root / f"{a}.json",
            dict(
                src=digest(HERE / "head_probe.py"),
                indices=list(PILOT[:4]),
                margins=report,
            ),
        )
