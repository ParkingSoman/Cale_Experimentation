"""Resumable prompt-end measurements. Discovery never consumes grades or gold responses."""

from lab import HERE, OUT, digest, load, save, source, sha
from corpus import FACULTIES, VARIANTS, rows
import numpy as np
from pathlib import Path
import time

MODES = ("anchor", *VARIANTS, "changed_retrieval")


def bundle(row):
    v = row["variants"]
    questions = [row["anchor"]["prompt"]] + [v[k]["prompt"] for k in VARIANTS]
    # The matched retrieval pair controls the *change* in answer identity.
    prefix, tail = v["retrieve"]["prompt"].split("answer on the card is ", 1)
    questions.append(
        prefix
        + "answer on the card is "
        + v["change"]["answers"][0]
        + "."
        + tail.split(".", 1)[1]
    )
    return questions


def balanced(split="discovery", pilot=True):
    data = rows(split, pilot)
    by = [[r for r in data if r["faculty"] == f] for f in FACULTIES]
    # Alternate the two open families within each faculty, even in short runs.
    by = [
        [
            r
            for pair in zip(
                items[: len(items) // 2], items[len(items) // 2 :], strict=True
            )
            for r in pair
        ]
        for items in by
    ]
    return [v for batch in zip(*by, strict=True) for v in batch]


def parent_run(path):
    result = load(path)
    if (
        result.get("provisional")
        and result.get("precision") == "nf4"
        and result.get("reference") in ("raw", "stable")
    ):
        return result
    if (
        not result.get("complete")
        or result.get("precision") not in ("bf16", "nf4")
        or not result.get("reference")
    ):
        raise ValueError("Complete the paired parent run first")
    return result


def capture(parent, split="discovery", count=0, batch=10, full=False, wait=False):
    from engine import Engine, Lane, mx

    ref = parent_run(parent)
    engine = Engine(ref["precision"], wait=wait)
    if ref["identity"] != engine.identity:
        raise ValueError("baseline weights or runtime changed")
    data = balanced(split, not full)
    data = data[: count or None]
    if len(data) % 10:
        raise ValueError("use balanced multiples of ten")
    key = digest(
        [
            source(HERE / "engine.py", HERE / "capture.py", HERE / "corpus.py"),
            engine.identity,
            sha(parent),
            split,
            batch,
            data,
        ]
    )
    folder = OUT / "captures" / key[:16]
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(
        key=key,
        split=split,
        identity=engine.identity,
        precision=engine.precision,
        provisional=ref.get("provisional", False),
        parent=ref["reference"],
        baseline=sha(parent),
        modes=MODES,
        files=[],
    )
    print("capture", folder, flush=True)
    for offset in range(0, len(data), batch):
        block = data[offset : offset + batch]
        path = folder / f"{offset:04}.npz"
        if not path.exists():
            ts = time.monotonic()
            lanes = [
                Lane(engine.tokens(text), ref["reference"])
                for r in block
                for text in bundle(r)
            ]
            engine.step(
                lanes,
                True,
                record=True,
                progress=True,
                logits=False,
                resume=path.with_suffix(".prefill.safetensors"),
            )
            arrays = {}
            for name in lanes[0].trace[0]:
                value = mx.stack(
                    [mx.stack([row[name] for row in t.trace]) for t in lanes]
                )
                value = np.asarray(value.astype(mx.float32))
                arrays[name] = value.reshape(
                    len(block), len(MODES), 40, *value.shape[2:]
                )
            with path.with_suffix(".tmp").open("wb") as out:
                np.savez(
                    out,
                    **arrays,
                    labels=[r["faculty"] for r in block],
                    families=[r["family"] for r in block],
                    cases=[r["id"] for r in block],
                    key=key,
                )
            path.with_suffix(".tmp").replace(path)
            print("saved", path, time.monotonic() - ts, flush=True)
            del lanes, arrays
        with np.load(path) as f:
            assert str(f["key"]) == key and f["cases"].tolist() == [
                r["id"] for r in block
            ]
        meta["files"].append([path.name, sha(path)])
        save(folder / "index.json", dict(meta, complete=offset + batch >= len(data)))
    return folder


def traces(folder, expected="discovery"):
    folder = Path(folder)
    meta = load(folder / "index.json")
    if (
        not meta["complete"]
        or meta["split"] != expected
        or tuple(meta["modes"]) != MODES
    ):
        raise ValueError("wrong capture partition or incomplete")
    for name, h in meta["files"]:
        path = folder / name
        if sha(path) != h:
            raise ValueError("corrupt capture")
        with np.load(path) as f:
            if str(f["key"]) != meta["key"]:
                raise ValueError("mixed capture")
            yield f
