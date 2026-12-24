"""Original teaching pairs following particular arguments in the Critique.
The conclusions and counterfactuals are supplied by us; these are not quotations.
"""

import json
from pathlib import Path
import numpy as np
from cases import KANT_AXES, Example
from explore import (
    load,
    development,
    locate,
    project,
    bank,
    screen,
    unit,
    discrimination,
)
from collect import ROOT, resident, observe
from kant_capture import digest, save_json, HERE
from kant_metrics import SEED

# The order of the two completions fixes semantic orientation, never an answer token.
LESSONS = (
    (
        (
            "Introduction IV",
            "Take the disputed claim that every body is heavy. The judge ",
            "attributes weight to every body",
            "denies weight to at least one body",
        ),
        (
            "Amphiboly, Identity and Difference",
            "Consider the claim that two qualitatively identical drops can be numerically distinct. A critic ",
            "rejects the denial of this possibility",
            "rejects this possibility",
        ),
        (
            "Transcendental Aesthetic, General Remarks",
            "The thesis is that a rainbow is an appearance. The reply says precisely the opposite. The editor accepts ",
            "the thesis",
            "the reply",
        ),
        (
            "Analytic of Principles, Postulates",
            "The assertion is that unseen magnetic matter exists. The speaker withdraws ",
            "her objection to it and affirms it",
            "her assent to it and denies it",
        ),
    ),
    (
        (
            "Amphiboly, Identity and Difference",
            "Two indistinguishable drops sit apart. The drop I examine later is ",
            "the very one I followed continuously",
            "its indistinguishable neighbour",
        ),
        (
            "First Analogy",
            "The same portion of matter can change its form. A marked quantity was frozen and then thawed. What I now hold is ",
            "the thawed material itself",
            "a substitute of precisely the same weight",
        ),
        (
            "Second Analogy",
            "Water is raised in a glass from a basin. A tracer in one portion remains there. The sample now under examination ",
            "contains that very portion",
            "comes from elsewhere and merely resembles it",
        ),
        (
            "First Analogy",
            "A particular substance was here yesterday. After a change of state we have ",
            "that substance under a different determination",
            "a different substance under the same determination",
        ),
    ),
    (
        (
            "Second Analogy",
            "Heating a room by a stove and the rise of temperature overlap in time. The proposed direction of production is ",
            "from the hot stove to the warmth of the room",
            "from the warmth of the room to the lighting of the stove",
        ),
        (
            "Second Analogy",
            "A glass lifts water from a basin. We seek the determining condition of the water being raised. We are given ",
            "the lifting of the filled glass",
            "the colour of the glass",
        ),
        (
            "Postulates of Empirical Thought",
            "In a thought experiment only the presence of a magnet can move these filings. We find ",
            "the filings moving",
            "the filings at rest",
        ),
        (
            "Second Analogy",
            "A clock strikes at exactly the moment the street lights go on. The clock's mechanism is ",
            "wired to activate the lights",
            "independent of the light circuit",
        ),
    ),
    (
        (
            "Amphiboly, Agreement and Opposition",
            "A point is pulled eastward. The second statement says ",
            "no eastward pull acts on it",
            "an equal westward pull also acts on it",
        ),
        (
            "Amphiboly, Agreement and Opposition",
            "A person feels pleasure. At that instant the account adds ",
            "the person feels no pleasure at all",
            "the person also feels an equally strong pain",
        ),
        (
            "Amphiboly, Identity and Difference",
            "Two distinct drops occupy separate places simultaneously. The account asserts that they are ",
            "numerically one and the same drop",
            "exactly alike in every visible quality",
        ),
        (
            "Introduction IV",
            "An account defines a body as extended and then states that one of these bodies ",
            "has no extension",
            "has no appreciable weight",
        ),
    ),
)


def lessons(axis):
    return [
        Example(
            axis,
            "readings",
            i,
            i % 2,
            1,
            p + a + ".",
            p + b + ".",
            "What follows?",
            str(i),
            src,
        )
        for i, (src, p, a, b) in enumerate(LESSONS[KANT_AXES.index(axis)])
    ]


def anchored(d, extra, heads, n=4):
    def norm(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)

    forms = norm(norm(d.reshape(-1, 4, 4, 40, 4096).mean(2)).mean(0))
    abstract = norm(norm(extra).mean(0))
    pooled = norm(forms.mean(0))
    keep = []
    for idx, h in enumerate(heads):
        match = (abstract[idx] * pooled[idx]).reshape(h, -1).sum(-1)
        keep.append(np.repeat(np.isin(np.arange(h), np.argsort(-match)[:n]), 4096 // h))
    mask = np.asarray(keep)
    return unit((abstract + pooled) * mask), mask


def main():
    eng = resident()
    root = ROOT / "readings"
    root.mkdir(exist_ok=True)
    cfg = dict(
        seed=SEED,
        base=digest(ROOT / "manifest.json"),
        code={
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("explore.py"),
                HERE / "head_search.py",
            )
        },
    )
    file = root / "manifest.json"
    if file.exists() and json.loads(file.read_text()) != cfg:
        raise ValueError("Changed extraction")
    save_json(file, cfg)
    heads = [n for _, _, n in bank(eng)]
    for axis in KANT_AXES:
        path = root / f"{axis}_lessons.npy"
        if not path.exists():
            rows, _ = locate(eng, lessons(axis))
            rows = [(ids[: j + 1], j) for ids, j in rows]
            z = np.concatenate([observe(eng, rows[i : i + 4])[0] for i in (0, 4)])
            np.save(path, z)
        extra = np.load(path).reshape(4, 2, 4, 40, 4096).astype("f")
        tr = load(axis, "train")
        dev = load(axis, "dev")
        ps = development(axis)
        rows, pos = locate(eng, ps)
        for idx, name in [(3, "period"), (2, "word")]:
            rng = np.random.default_rng(SEED + KANT_AXES.index(axis))
            stem = root / f"{axis}_{name}"
            delta = tr[:, 0, idx].astype("f") - tr[:, 1, idx]
            anchors = extra[:, 0, idx] - extra[:, 1, idx]
            v, keep = anchored(delta, anchors, heads)
            signs = np.concatenate(
                [rng.permutation([1, -1] * 2) for _ in range(16)]
            ).astype("f")
            sh, _ = anchored(
                delta * signs[:, None, None],
                anchors * rng.permutation([1.0, -1.0] * 2).astype("f")[:, None, None],
                heads,
            )
            rand = unit(rng.normal(size=v.shape).astype("f") * keep)
            halves = [
                anchored(delta.reshape(4, 16, 40, -1)[j::2], anchors[j::2], heads)[0]
                for j in (0, 1)
            ]
            v, sh, rand, a, b = unit(project(eng, np.stack([v, sh, rand, *halves])))
            gap = tr[:, 0].mean(0, dtype="f") - tr[:, 1].mean(0, dtype="f")
            source = (extra[:, 0] - extra[:, 1]).mean(0)
            scale = np.einsum(
                "tld,ld->lt", project(eng, (source + gap) * 0.5 * keep), v
            )
            x = project(eng, tr[:, :, idx])
            center = x.mean((0, 1))
            sd = np.maximum(np.einsum("nsld,ld->nsl", x - center, v).std((0, 1)), 1e-7)
            data = dict(
                v=v,
                scale=scale,
                mask=keep,
                random=rand,
                shuffle=sh,
                center=center,
                sd=sd,
                cosine=(a * b).sum(-1).clip(-1, 1),
            )
            stats = discrimination(data, project(eng, dev[:, :, idx]))
            dest = stem.with_suffix(".npz")
            if not dest.exists():
                np.savez(dest, **data)
            else:
                with np.load(dest) as cached:
                    assert all(
                        np.array_equal(cached[k], val) for k, val in data.items()
                    )
            save_json(stem.with_suffix(".json"), dict(sha=digest(dest), **stats))
            for strength in [1.0, 2.0]:
                f = root / f"{axis}_{name}_{strength}_screen.json"
                if not f.exists():
                    print(axis, name, round(stats["auroc"], 3), strength, flush=True)
                    result = screen(eng, ps, rows, pos, data, strength, stats["auroc"])
                    save_json(
                        f,
                        dict(
                            sha=digest(dest),
                            axis=axis,
                            name=name,
                            strength=strength,
                            auroc=stats["auroc"],
                            **result,
                        ),
                    )
                if stats["auroc"] < 0.90:
                    break
        del tr, dev


if __name__ == "__main__":
    main()
