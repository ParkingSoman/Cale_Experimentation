"""Produce item-level evidence and a Markdown comparison without a model judge."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .. import HYPERLAB_OUT
from .stretch import grade as grade_stretch

ROOT = Path(__file__).parent
OUT = HYPERLAB_OUT / "trace_study_v1"
SKILLS = ["python", "deduction", "falsification"]
ARMS = ["control", "python", "deduction", "falsification", "mixed"]
ORDER = (
    ["parent", "10b", "6b", "3b", "3bnative"]
    + ARMS
    + ["base", "replica", "py0", "py1", "py4", "py8", "py16"]
)


def read(p):
    return json.loads(p.read_text())


def paired(a, b):
    shared = sorted(a.keys() & b.keys())
    wins = [x for x in shared if a[x] and not b[x]]
    losses = [x for x in shared if b[x] and not a[x]]
    n = len(wins) + len(losses)
    prob = min(
        1.0,
        2
        * sum(math.comb(n, i) for i in range(min(len(wins), len(losses)) + 1))
        / (2**n),
    )
    return dict(shared=len(shared), wins=wins, losses=losses, exact_two_sided=prob)


def rate(rows):
    return f"{sum(x['ok'] for x in rows)}/{len(rows)}" if rows else "—"


def summarize(files):
    grades = {}
    for path in files:
        for n, rs in map(json.loads, path.read_text().splitlines()):
            assert n not in grades, f"Duplicate result {n}"
            grades[n] = rs
    ordered = [n for n in ORDER if n in grades]
    assert len(grades) == len(ordered)
    overlap = read(OUT / "overlap.json")
    screen = {n: [r for r in grades[n] if r["id"] not in overlap] for n in grades}
    tables = []

    def table(title, header, body):
        tables.extend(
            [
                "",
                "## " + title,
                "",
                " | ".join(header),
                " | ".join(["---"] * len(header)),
            ]
        )
        tables.extend(" | ".join(map(str, row)) for row in body)

    rows = []
    for n in ordered:
        rs = screen[n]
        rows.append(
            [
                n,
                *[rate([r for r in rs if r["skill"] == skill]) for skill in SKILLS],
                rate(rs),
                sum(r["stop"] != "eos" for r in rs),
            ]
        )
    table(
        "Screened cases",
        [
            "Checkpoint",
            "Python",
            "Deduction",
            "Counterexample",
            "All tested",
            "Unfinished",
        ],
        rows,
    )
    stages = []
    for n in ordered:
        py = [r for r in screen[n] if r["skill"] == "python"]
        complete = [r for r in py if r["detail"] != "unfinished"]
        parsed = [r for r in complete if r["detail"] != "syntax"]
        fn = [r for r in parsed if r["detail"] != "missing function"]
        stages.append(
            [n, len(py), len(complete), len(parsed), len(fn), sum(r["ok"] for r in fn)]
        )
    table(
        "Python completion and execution",
        [
            "Checkpoint",
            "Cases",
            "Final reply",
            "Parses",
            "Named function",
            "Base and extra tests",
        ],
        stages,
    )
    table(
        "Python breakdown",
        [
            "Checkpoint",
            "Original",
            "Rephrased",
            "Pack A",
            "Pack B",
            "All 24 including flagged",
        ],
        [
            [
                n,
                *[
                    rate(
                        [
                            r
                            for r in screen[n]
                            if r["skill"] == "python" and r[field] == v
                        ]
                    )
                    for field in ["cross", "pack"]
                    for v in [0, 1]
                ],
                rate([r for r in grades[n] if r["skill"] == "python"]),
            ]
            for n in ordered
        ],
    )
    table(
        "Logic transfer",
        [
            "Checkpoint",
            "Deduction in prose",
            "Deduction in code",
            "Refutation in prose",
            "Refutation in code",
        ],
        [
            [
                n,
                *[
                    rate(
                        [
                            r
                            for r in screen[n]
                            if r["skill"] == skill and r["cross"] == v
                        ]
                    )
                    for skill in SKILLS[1:]
                    for v in [0, 1]
                ],
            ]
            for n in ordered
            if len(grades[n]) == 72
        ],
    )
    stretch = {}
    extra = {r["id"]: r for r in read(ROOT / "stretch.json")}
    for n in ordered:
        path = OUT / f"stretch_{n}.json"
        if not path.exists():
            continue
        rows = read(path)
        assert len(rows) == len(extra) and set(r["id"] for r in rows) == set(extra)
        stretch[n] = []
        for row in rows:
            case = extra[row["id"]]
            assert case["prompt"] == row["prompt"]
            ok, v = grade_stretch(row, case)
            stretch[n].append(
                dict(
                    id=row["id"],
                    skill=case["skill"],
                    ok=ok,
                    detail=v,
                    stop=row["stop_reason"],
                )
            )
    if stretch:
        table(
            "Exploratory harder cases",
            ["Checkpoint", "Ordering", "Counterexamples", "Unfinished"],
            [
                [
                    n,
                    *[
                        rate([r for r in rs if r["skill"] == skill])
                        for skill in SKILLS[1:]
                    ],
                    sum(r["stop"] != "eos" for r in rs),
                ]
                for n, rs in stretch.items()
            ],
        )
    pairs = {}

    def results(n, skill):
        return {r["id"]: r["ok"] for r in screen[n] if r["skill"] == skill}

    for n in ordered:
        for baseline in [
            "control",
            "py0",
            "base",
            "parent",
            "10b",
            "python",
            "deduction",
            "falsification",
        ]:
            if n == baseline or baseline not in grades:
                continue
            for skill in SKILLS:
                p = paired(results(n, skill), results(baseline, skill))
                if p["shared"]:
                    pairs[f"{n} vs {baseline} on {skill}"] = p
    if "parent" in grades:
        table(
            "Teacher successes retained",
            ["Checkpoint", *SKILLS],
            [
                [
                    n,
                    *[
                        rate(
                            [
                                r
                                for r in screen[n]
                                if r["skill"] == s and results("parent", s).get(r["id"])
                            ]
                        )
                        for s in SKILLS
                    ],
                ]
                for n in ordered
            ],
        )
    speed = []
    for n in ordered:
        if n in ("3b", "3bnative"):
            continue
        code = OUT / f"code_{n}.json"
        batches = (
            [read(code)]
            if code.exists()
            else [read(OUT / f"test_{n}_{k}.json") for k in [0, 1]]
        )
        decode = sum(batch[0]["decode_s"] for batch in batches)
        prefill = sum(batch[0]["prefill_s"] for batch in batches)
        ntok = sum(r["n_gen"] for batch in batches for r in batch)
        speed.append(
            [
                n,
                len(batches[0]),
                ntok,
                round(prefill, 2),
                round(decode, 2),
                round(ntok / decode, 1),
            ]
        )
    table(
        "Studio batch throughput including unfinished responses",
        [
            "Checkpoint",
            "Batch",
            "Generated tokens",
            "Prefill s",
            "Decode s",
            "Aggregate decode tok/s",
        ],
        speed,
    )
    if "base" in grades:
        paired_rows = []
        for n in ordered:
            key = f"{n} vs base on python"
            if key in pairs:
                p = pairs[key]
                paired_rows.append(
                    [n, len(p["wins"]), len(p["losses"]), f"{p['exact_two_sided']:.4g}"]
                )
        table(
            "Matched Python cases against the same fit without extra selection data",
            ["Checkpoint", "Gains", "Losses", "Exploratory exact paired p"],
            paired_rows,
        )
    builds = {}
    masks = {}
    for n in ordered:
        if (OUT / f"build_{n}.json").exists():
            b = read(OUT / f"build_{n}.json")
            m = np.load(OUT / f"mask_{n}.npy")
            assert hashlib.sha256(m.tobytes()).hexdigest() == b["mask_sha256"]
            assert m.shape == (40, 256, 512) and ((~m).sum((1, 2)) == 32768).all()
            builds[n] = b
            masks[n] = m
    if builds:
        table(
            "Checkpoints",
            [
                "Selector",
                "Traces",
                "Positions",
                "Build s",
                "B params",
                "Packed GB",
                "Swaps from base",
            ],
            [
                [
                    n,
                    len(b["selection"]["ids"]),
                    sum(b["selection"]["counts"]),
                    b["build_s"],
                    b["total_B"],
                    round(b["bytes"] / 1e9, 3),
                    b["swapped"],
                ]
                for n, b in builds.items()
            ],
        )
        table(
            "Percent of selected channels shared",
            ["Selector", *masks],
            [
                [a, *[f"{np.sum(~ma & ~mb) / 1310720:.1%}" for mb in masks.values()]]
                for a, ma in masks.items()
            ],
        )
    if "python" in masks and "base" in masks:
        added = {n: (~m) & masks["base"] for n, m in masks.items()}
        room = masks["base"].sum(axis=2)
        ref = added["python"]
        overlap_rows = []
        for n, new in added.items():
            assert int(new.sum()) == builds[n]["swapped"]
            # Descriptive expectation if new channels were uniform inside each expert.
            expected = np.sum(ref.sum(2) * new.sum(2) / np.maximum(room, 1))
            overlap_rows.append(
                [n, int(new.sum()), int((new & ref).sum()), int(round(expected))]
            )
        table(
            "Channels added relative to base",
            [
                "Selector",
                "New channels",
                "Also added by Python",
                "Expected under uniform draws within each layer and expert",
            ],
            overlap_rows,
        )
    regs = []
    for n in ordered:
        path = OUT / f"regress_{n}.json"
        if path.exists():
            d = read(path)
            ev = d["ev"]
            v = d["v12_raw"]["rows"]
            x = d["x6_raw"]["rows"]

            def passed(items):
                return f"{sum(r['passed'] for r in items)}/{len(items)}"

            regs.append(
                [
                    n,
                    passed(v),
                    passed([r for r in x if not r["id"].startswith("X6")]),
                    passed(x),
                    ev["micro_total"],
                    ev["trivia"]["counts"]["CLEAN_ABSTENTION"],
                    ev["trivia"]["counts"]["LEAK"],
                ]
            )
    if regs:
        table(
            "Regression diagnostics",
            [
                "Selector",
                "V",
                "X1–5",
                "All X",
                "Micro",
                "Clean abstentions /6",
                "Leaks /6",
            ],
            regs,
        )
    title = (
        "# Trace selection results\n\nThe primary screen excludes "
        + ", ".join(sorted(overlap))
        + ". Missing batteries appear as dashes. The harder cases were designed after the original baselines ran. Raw model replies are in the study output folder."
    )
    (OUT / "comparison.md").write_text(title + "\n" + "\n".join(tables) + "\n")
    (OUT / "evidence.json").write_text(
        json.dumps(
            dict(
                screened=screen,
                all_cases=grades,
                paired=pairs,
                stretch=stretch,
                builds=builds,
            ),
            indent=2,
        )
    )
    print("\n".join(tables[: len(ordered) + 5]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    summarize(parser.parse_args().files)
