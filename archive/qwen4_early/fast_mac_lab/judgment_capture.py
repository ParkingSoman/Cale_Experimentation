"""Frozen raw contrast sets. Capture residual and attention output in the same forward pass."""

from contextlib import contextmanager
from dataclasses import asdict
import json
import numpy as np
from kant_capture import HERE, OUT, digest, open_teacher, check_identity, save_json
from head_probe import bank
from judgment_cases import build, AXES

ROOT = OUT / "judgments_v2"
BATCH = 8
CHUNK = 16


def lock(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if record != json.loads(path.read_text()):
            raise ValueError(f"Changed experiment: {path}. Use a fresh version.")
    else:
        save_json(path, record)


def teacher():
    eng = open_teacher()
    check_identity(eng)
    lock(
        ROOT / "capture.json",
        dict(
            checkpoint=digest(OUT / "checkpoint.json"),
            batch=BATCH,
            source={
                n: digest(HERE / n)
                for n in ("judgment_cases.py", "judgment_capture.py", "head_probe.py")
            },
        ),
    )
    return eng


def endpos(tok, ids, text):
    t = list(tok.encode(text, add_special_tokens=False))
    hits = [
        i + len(t) - 1 for i in range(len(ids) - len(t) + 1) if ids[i : i + len(t)] == t
    ]
    if len(hits) != 1:
        raise ValueError(f"Cannot locate {text}")
    return hits[0]


def encode(eng, pairs):
    seq = []
    for r in pairs:
        for text, body in zip(r.texts(), (r.positive, r.negative)):
            ids = eng.encode_prompt(text)
            j = endpos(eng.tok, ids, body)
            f = endpos(eng.tok, ids, r.first) if r.first else j
            if not f <= j < len(ids) - 1:
                raise ValueError(r)
            seq.append((ids, [f, j, len(ids) - 1]))
    return seq


@contextmanager
def writes(eng, fn):
    originals = []
    try:
        for layer, (module, key, _) in enumerate(bank(eng)):
            proj = getattr(module, key)
            originals.append((module, key, proj))

            def wrap(x, layer=layer, project=proj):
                return fn(layer, project(x))

            setattr(module, key, wrap)
        yield
    finally:
        for mod, key, old in originals:
            setattr(mod, key, old)


def align(batch):
    lens = np.array([len(ids) for ids, _ in batch])
    order = np.argsort(lens, kind="stable")
    return order, (
        np.array([slots for _, slots in batch]) + lens.max() - lens[:, None]
    )[order].astype(np.int32)


def run(eng, seq, *, capture=False, edit=None):
    import mlx.core as mx

    result = []
    data = []
    t, f = [eng.token_id_for_word(s) for s in ("True", "False")]
    for offset in range(0, len(seq), BATCH):
        batch = seq[offset : offset + BATCH]
        order, pos = align(batch)
        n = len(order)
        bi = mx.arange(n)[:, None]
        j = mx.array(pos)
        records = [[], []]

        def collect(layer, x, kind):
            if capture:
                assert layer == len(records[kind])
                sel = x[bi, j]
                if kind == 0:
                    sel = sel.reshape(n, 3, 4, 2048).astype(mx.float32).mean(axis=2)
                sel = sel.astype(mx.float16)
                mx.eval(sel)
                records[kind].append(sel)
            if edit and edit[0] == kind:
                return edit[1](layer, x, bi[:, 0], j[:, 1])
            return x

        def hook(layer, h, lo, hi):
            if (lo, hi) != (0, n):
                raise ValueError("Unexpected batching")
            return collect(layer, h, 0)

        with writes(eng, lambda layer, h: collect(layer, h, 1)):
            logits = eng.forward_logits_batched(
                [s[0] for s in batch], batch_size=BATCH, hook_after_layer=hook
            )["logits"]
        result.extend((logits[:, t] - logits[:, f]).tolist())
        if capture:
            x = np.stack([np.asarray(mx.stack(v, axis=2)) for v in records], axis=1)[
                np.argsort(order)
            ]
            if x.shape != (n, 2, 3, 40, 2048) or not np.isfinite(x).all():
                raise ValueError("Capture failure")
            data.append(x)
    if not np.isfinite(result).all():
        raise ArithmeticError("Bad margin")
    return np.array(result), np.concatenate(data) if capture else None


def prepare(eng, axis, split):
    if split == "test" and not (ROOT / "selection.json").exists():
        raise RuntimeError("Sealed")
    pairs = build(axis, split)
    seq = encode(eng, pairs)
    path = ROOT / axis / split
    lock(
        path / "inputs.json",
        dict(pairs=[asdict(r) for r in pairs], sequences=[[x, pos] for x, pos in seq]),
    )
    return pairs, seq


def capture_set(eng, axis, split):
    pairs, seq = prepare(eng, axis, split)
    path = ROOT / axis / split
    for i in range(0, len(pairs), CHUNK):
        dest = path / f"{i:04}.npz"
        if dest.exists():
            continue
        m, x = run(eng, seq[i * 2 : 2 * (i + CHUNK)], capture=True)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, m=m, x=x)
        tmp.replace(dest)
        print(axis, split, i + CHUNK, "/", len(pairs), flush=True)
    lock(
        path / "complete.json", {f.name: digest(f) for f in sorted(path.glob("*.npz"))}
    )


if __name__ == "__main__":
    eng = teacher()
    for split in ("dev", "train"):
        for axis in AXES:
            capture_set(eng, axis, split)
