"""Diagnostic only. Fixed single-token answer alternatives, paired premise reversal."""

from pathlib import Path
import argparse
import time
from lab import load, save, digest, source, HERE, OUT
from capture import balanced
from pack import bases
from evaluate_basis import check


class PromptCache:
    """Retain only current-layer recurrent state for single-pass scoring."""

    def __init__(self):
        self.layer = -1
        self.slot = {}

    def __getitem__(self, i):
        if i != self.layer:
            assert i == self.layer + 1
            self.layer = i
            self.slot = {}
        return self.slot


def questions():
    for j, r in enumerate(balanced("development")[:10]):
        pair = (r["anchor"], r["variants"]["change"])
        options = [v["answers"][0] for v in pair][:: 1 if j % 2 == 0 else -1]
        for k, v in enumerate(pair):
            prompt = v["prompt"].split(" Reply only")[0]
            prompt += f"\nA. {options[0]}\nB. {options[1]}\nReply A or B."
            yield dict(
                id=r["id"],
                faculty=r["faculty"],
                changed=bool(k),
                prompt=prompt,
                gold="AB"[options.index(v["answers"][0])],
            )


def summarize(rows, methods):
    res = {}
    for m in methods:
        ok = [r["results"][m]["pick"] == r["gold"] for r in rows]
        pairs = [ok[i] and ok[i + 1] for i in range(0, len(rows), 2)]
        res[m] = dict(
            correct=sum(ok),
            both=sum(pairs),
            both_faculties=[
                r["faculty"] for r, v in zip(rows[::2], pairs, strict=True) if v
            ],
            free_top1_is_choice=sum(r["results"][m]["choice_top1"] for r in rows),
        )
    return res


def run(root, width, batch):
    from engine import Engine, Lane, mx

    meta = load(root / "report.json")
    if meta["precision"] != "nf4":
        raise ValueError("requires NF4")
    methods = ["parent", "steering" if "fit" in meta else "shared", "pca", "random"]
    cases = list(questions())
    config = dict(
        basis=meta["key"],
        precision="nf4",
        methods=methods,
        width=width,
        batch=batch,
        cases=digest(cases),
        source=source(HERE / "choices.py", HERE / "engine.py", HERE / "pack.py"),
    )
    path = OUT / "choices" / (digest(config)[:16] + ".json")
    rows = load(path)["rows"] if path.is_file() else []
    if len(rows) == len(cases):
        return path
    engine = Engine("nf4")
    check(engine, meta)
    ids = [
        engine.tokenizer.tokenize_segment(word, allow_special=False)
        for word in ("A", "B")
    ]
    if [len(v) for v in ids] != [1, 1] or ids[0] == ids[1]:
        raise ValueError("choice tokenization")
    tokens = [v[0] for v in ids]
    qs = [None] + [bases(root, name, width) for name in methods[1:]]
    for start in range(len(rows), len(cases), batch * 2):
        block = cases[start : start + batch * 2]
        lanes = []
        for c in block:
            prompt = engine.tokens(c["prompt"])
            for q in qs:
                lane = Lane(prompt, meta["parent"], q)
                lane.cache = PromptCache()
                lanes.append(lane)
        t = time.monotonic()
        scores = engine.step(lanes, True, progress=True)
        abc = scores[:, mx.array(tokens)].tolist()
        top = mx.argmax(scores, axis=-1).tolist()
        for j, c in enumerate(block):
            results = {}
            for b, name in enumerate(methods):
                idx = j * len(methods) + b
                a, bval = abc[idx]
                results[name] = dict(
                    pick="A" if a > bval else "B" if bval > a else "tie",
                    margin_A_minus_B=a - bval,
                    choice_top1=top[idx] in tokens,
                )
            rows.append(dict(**c, results=results))
        save(
            path,
            dict(
                config=config,
                rows=rows,
                paired=summarize(rows, methods),
                complete=len(rows) == len(cases),
                last_batch_seconds=time.monotonic() - t,
            ),
        )
        print(path, len(rows), flush=True)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--width", type=int, default=1984)
    p.add_argument("--batch", type=int, default=5)
    print(run(**vars(p.parse_args())))
