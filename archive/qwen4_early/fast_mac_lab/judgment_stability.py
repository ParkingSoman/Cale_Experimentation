"""Supplement only. No answer text, future tokens or padding in evidence-only replay."""

import json
from pathlib import Path
import numpy as np
from judgment_capture import ROOT, AXES, teacher, run, lock, digest, endpos
from judgment_fit import KINDS, read_chunks
from kant_metrics import auc
from judgment_cases import build


def evaluate(eng, axis):
    base = ROOT / axis
    folder = base / "stability"
    pairs = build(axis, "dev")
    rows = json.loads((base / "dev/inputs.json").read_text())["sequences"]
    lock(
        folder / "manifest.json",
        dict(
            source=digest(Path(__file__)),
            vectors=digest(base / "directions.npz"),
            inputs=digest(base / "dev/inputs.json"),
        ),
    )
    with np.load(base / "directions.npz") as file:
        v, center, sd = [file[key][:, 0] for key in ("v", "center", "sd")]

    def project(raw):
        return (np.einsum("nktd,ktd->nkt", raw.astype("f") - center, v) / sd).mean(-1)

    # Deduplicate direct/reverse questions and retain only evidence tokens.
    seqs = {}
    for ids, (_, end, _) in rows:
        seqs.setdefault(tuple(ids[: end + 1]), len(seqs))
    unique = list(seqs)
    assert len(unique) == 128
    lengths = np.array(list(map(len, unique)))
    scores = np.empty((len(seqs), 2), float)
    for n in np.unique(lengths):
        ix = np.flatnonzero(lengths == n)
        file = folder / f"prefix_{n}.json"
        if not file.exists():
            batch = [(list(unique[i]), [n - 1] * 3) for i in ix]
            data = []
            for j in range(0, len(batch), 8):
                _, x = run(eng, batch[j : j + 8], capture=True)
                data.extend(project(x[:, :, 1]).tolist())
            lock(file, data)
        scores[ix] = json.loads(file.read_text())
    replay = np.stack(
        [scores[seqs[tuple(ids[: end + 1])]] for ids, (_, end, _) in rows]
    ).reshape(-1, 2, 2)
    natural = np.concatenate(
        [
            project(x.reshape(-1, 2, 3, 40, 2048)[:, :, 1])
            for _, _, x in read_chunks(axis, "dev")
        ]
    ).reshape(-1, 2, 2)
    np.testing.assert_array_equal(replay[::2], replay[1::2])
    report = {"distinct_bodies": len(seqs)}
    for k, kind in enumerate(KINDS):
        x = replay[::2, :, k]
        y = natural[::2, :, k]
        report[kind] = dict(
            original=auc(*y.T),
            no_padding=auc(*x.T),
            rank_changes=int(((x[:, 0] > x[:, 1]) != (y[:, 0] > y[:, 1])).sum()),
            raw_pairs=len(x),
            score_correlation=float(np.corrcoef(x.ravel(), y.ravel())[0, 1]),
            by_family={
                f: auc(*x[[r.family == f for r in pairs[::2]]].T)
                for f in sorted({r.family for r in pairs})
            },
        )
    lock(folder / "results.json", report)
    print(axis, report, flush=True)


def count_check(eng):
    # Same assertion pair in both worlds. One member makes all/none exhaustive.
    from sympy import symbols, And, Or
    from judgment_cases import relation

    cases = []
    for noun, col in zip(
        ("coin", "plate", "book", "candle", "mug", "sock", "vase", "ball"),
        ("red", "white", "green", "blue") * 2,
    ):
        for count in (1, 3):
            predicates = symbols(f"a:{count}")
            exact = relation(And(*predicates), ~Or(*predicates)) == "exact"
            intro = "The bag holds " + (
                f"exactly one {noun}." if count == 1 else f"exactly three {noun}s."
            )
            body = (
                intro
                + f" Claim A: Every {noun} in the bag is {col}. Claim B: No {noun} in the bag is {col}."
            )
            for q, truth in [
                ("Must one claim be true and the other false?", exact),
                ("Can both claims be false?", not exact),
            ]:
                text = body + " " + q + " Answer True or False."
                ids = eng.encode_prompt(text)
                pos = endpos(eng.tok, ids, body)
                cases.append((text, truth, (ids, [pos, pos, len(ids) - 1])))
    margins, raw = run(eng, [r[2] for r in cases], capture=True)
    with np.load(ROOT / AXES[1] / "directions.npz") as f:
        scores = (
            np.einsum(
                "nktd,ktd->nkt",
                raw[:, :, 1].astype("f") - f["center"][:, 0],
                f["v"][:, 0],
            )
            / f["sd"][:, 0]
        ).mean(-1)
    hits = margins * np.where([r[1] for r in cases], 1, -1) > 0
    report = dict(
        correct=int(hits.sum()),
        all_four=int(hits.reshape(-1, 4).all(1).sum()),
        n=len(hits),
        scores={
            name: auc(z.reshape(-1, 4)[:, :2].ravel(), z.reshape(-1, 4)[:, 2:].ravel())
            for name, z in zip(KINDS, scores.T)
        },
        rows=[
            dict(text=r[0], gold=r[1], margin=float(m), projection=s.tolist())
            for r, m, s in zip(cases, margins, scores)
        ],
    )
    lock(ROOT / "count_check.json", report)
    print({k: v for k, v in report.items() if k != "rows"})


if __name__ == "__main__":
    if not (ROOT / "selection.json").exists():
        raise RuntimeError("Freeze first")
    eng = teacher()
    for axis in AXES:
        evaluate(eng, axis)
    count_check(eng)
