"""Capture gated attention head writes before the resident output projections."""

import json
import numpy as np
from kant_capture import (
    OUT,
    HERE,
    inputs,
    digest,
    open_teacher,
    check_identity,
    save_json,
)
from kant_pairs import KANT_AXES, build
from head_probe import forward, bank

ROOT = OUT / "attention_1"
SITES = ("word", "following", "operation", "subject", "prompt")


def word_prefix(axis, body):
    if axis == KANT_AXES[0]:
        target = body.split(". ")[0][6:]
        return body.split(" the state of " + target)[0]
    if axis == KANT_AXES[1]:
        return body.rsplit(" is ", 1)[0]
    if axis == KANT_AXES[2]:
        return body.split(", the spare")[0]
    return (
        body.split("Record B lists ")[0]
        + "Record B lists "
        + body.split("Record B lists ")[1].split(",")[0]
    )


def locate(eng, pairs):
    rows = inputs(eng, pairs)
    sites = []
    for i, p in enumerate(pairs):
        for j, body in enumerate((p.positive, p.negative)):
            ids, end = rows[2 * i + j]
            offset = end + 1 - len(eng.tok.encode(body, add_special_tokens=False))

            def at(s):
                toks = list(eng.tok.encode(s, add_special_tokens=False))
                assert ids[offset : offset + len(toks)] == toks, s
                return offset + len(toks) - 1

            word = at(word_prefix(p.axis, body))
            subject = at(body + " " + p.question.rsplit(" ", 1)[0])
            assert word < end < subject < len(ids) - 1
            sites.append([word, word + 1, end, subject, len(ids) - 1])
    return rows, sites


def capture(eng, pairs):
    import mlx.core as mx

    rows, sites = locate(eng, pairs)
    order = np.argsort([len(r[0]) for r in rows], kind="stable")
    T = max(len(r[0]) for r in rows)
    ix = mx.array(
        np.array([[T - len(rows[i][0]) + t for t in sites[i]] for i in order], np.int32)
    )
    saved = []

    def record(l, z, n):
        assert l == len(saved) and z.shape[-1] == 4096
        saved.append(z[mx.arange(len(rows))[:, None], ix].astype(mx.float16))
        return z

    m = forward(eng, rows, record)
    assert len(saved) == 40
    return np.array(mx.stack(saved, axis=2))[np.argsort(order)], m


def main():
    eng = open_teacher()
    check_identity(eng)
    ROOT.mkdir(exist_ok=True)
    manifest = dict(
        heads=[n for _, _, n in bank(eng)],
        checkpoint=digest(OUT / "checkpoint.json"),
        sites=list(SITES),
        source={
            p: digest(HERE / p)
            for p in (
                "head_capture.py",
                "head_probe.py",
                "kant_pairs.py",
                "kant_capture.py",
            )
        },
    )
    path = ROOT / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Capture mismatch")
    save_json(path, manifest)
    for split in ("train", "dev"):
        pairs = build(split, 1)
        locate(eng, pairs)
    for k in range(4):
        for axis in KANT_AXES[::-1]:
            for split in ["train", "dev"] if k == 0 else ["train"]:
                ps = [p for p in build(split, 1) if p.axis == axis]
                rows = [
                    ps[j]
                    for j in range(len(ps))
                    if split == "dev" or (j // 4 % 8 // 2 + (j // 32)) % 4 == k
                ]
                assert len(rows) == 32
                dest = ROOT / f"{axis}_{split}_{k}.npz"
                if dest.exists():
                    continue
                records, margins = zip(
                    *(capture(eng, rows[i : i + 2]) for i in range(0, len(rows), 2))
                )
                tmp = dest.with_suffix(".tmp.npz")
                np.savez(
                    tmp,
                    z=np.concatenate(records),
                    margins=np.concatenate(margins),
                    indices=[ps.index(p) for p in rows],
                )
                tmp.replace(dest)
                del records
                print(axis, split, k, flush=True)


if __name__ == "__main__":
    main()
