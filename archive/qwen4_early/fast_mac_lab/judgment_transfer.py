"""Pinned independent tests. No training or choice of steering parameters here."""

from pathlib import Path
import csv
import json
import urllib.request
import numpy as np
from judgment_capture import ROOT, teacher, run, digest, lock, endpos
from judgment_cases import AXES
from kant_metrics import auc
from kant_metrics import SEED

DIR = ROOT / "external"
SCONE = "https://raw.githubusercontent.com/selenashe/ScoNe/b02532a2f4185c6118a57a148455e0750592d8c8/scone_nli/test/"
LONLI = "https://raw.githubusercontent.com/microsoft/LoNLI/7428ca3c9bb2f8103384021e8f17c56665886285/data/checklist_master.tsv"
FILES = (
    "no_negation",
    "one_not_scoped",
    "one_scoped",
    "one_scoped_one_not_scoped",
    "two_not_scoped",
    "two_scoped",
)


def get_data():
    DIR.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, url in [(k + ".csv", SCONE + k + ".csv") for k in FILES] + [
        ("LoNLI.tsv", LONLI)
    ]:
        path = DIR / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                raw = response.read()
            path.write_bytes(raw)
        hashes[name] = dict(url=url, sha256=digest(path))
    lock(DIR / "sources.json", hashes)


def transfer_rows():
    records = []
    # Sample 16 paired reversals, retaining the same source indices in all conditions.
    ix = sorted(np.random.default_rng(SEED).choice(100, 16, replace=False))
    for group in FILES:
        with (DIR / (group + ".csv")).open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 200:
            raise ValueError(group)
        for i in ix:
            for j in (0, 1):
                row = rows[2 * i + j]
                suffix = "_edited" if "sentence1_edited" in row else ""
                texts = [
                    row[col + suffix].strip()
                    for col in ("sentence1", "sentence2", "gold_label")
                ]
                if any(not t for t in texts):
                    raise ValueError(row)
                records.append(("ScoNe", group, int(2 * i + j), *texts))
    with (DIR / "LoNLI.tsv").open(newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row or row[-1] not in [
                f"{g}-{i}"
                for g in ("negation", "quantifier")
                for i in (1, 2, 3, 4, 5, 6, 7, 8)
                if g == "negation"
                and i in (1, 2, 3, 7, 8)
                or g == "quantifier"
                and i <= 6
            ]:
                continue
            for j, (person, other, job, items, col) in enumerate(
                [
                    ("Ira", "Kai", "pilot", "ribbons", "red"),
                    ("Zoe", "Ben", "chef", "cups", "gold"),
                    ("Moe", "Liv", "nurse", "pens", "green"),
                    ("Val", "Pia", "singer", "beads", "yellow"),
                ]
            ):
                txt = row[1].format(
                    NAME=person,
                    NAME1=person,
                    NAME2=other,
                    PROFESSION=job,
                    A="a",
                    OBJECTS=items,
                    COLOUR=col,
                    T5_VERB="play",
                    T5_OBJECT="chess",
                    T5_V5VERB="plays",
                )
                premise, hyp = txt.removeprefix("P: ").split(" H: ")
                if row[0] == "QUANTIFIER":
                    premise = f"There are exactly three {items}. " + premise
                records.append(("LoNLI", row[-1], j, premise, hyp, row[2]))
    if len(records) != 236:
        raise ValueError(len(records))
    return records


def examples(records):
    for source, group, index, p, h, label in records:
        prefix = "Premise: " + p.rstrip(".") + "."
        body = prefix + " Hypothesis: " + h.rstrip(".") + "."
        for task, q in [
            ("entailment", "Must the hypothesis follow from the premise?"),
            ("contradiction", "Is the hypothesis incompatible with the premise?"),
        ]:
            if source == "ScoNe" and task == "contradiction":
                continue
            yield dict(
                source=source,
                group=group,
                index=index,
                label=label,
                task=task,
                prefix=prefix,
                body=body,
                text=body + " " + q + " Answer True or False.",
            )


def main():
    selected = json.loads((ROOT / "selection.json").read_text())
    get_data()
    rows = list(examples(transfer_rows()))
    lock(
        DIR / "protocol.json",
        dict(source=digest(Path(__file__)), selection=selected, items=rows),
    )
    eng = teacher()
    directions = []
    for axis in AXES:
        file = ROOT / axis / "directions.npz"
        if digest(file) != selected[axis]["all_vectors"]:
            raise ValueError(axis)
        with np.load(file) as f:
            directions.append(
                {k: f[k][selected[axis]["kind"], 0] for k in ("v", "sd", "center")}
            )
    outputs = []
    for start in range(0, len(rows), 16):
        part = rows[start : start + 16]
        file = DIR / f"part_{start}.json"
        if not file.exists():
            seq = []
            for r in part:
                ids = eng.encode_prompt(r["text"])
                seq.append(
                    (
                        ids,
                        [endpos(eng.tok, ids, r[x]) for x in ("prefix", "body")]
                        + [len(ids) - 1],
                    )
                )
            margins, raw = run(eng, seq, capture=True)
            results = {"margin": margins.tolist()}
            for j, axis in enumerate(AXES):
                d = directions[j]
                x = raw[:, selected[axis]["kind"], j].astype("f")
                results[axis] = (
                    (((x - d["center"]) * d["v"]).sum(-1) / d["sd"]).mean(-1).tolist()
                )
            lock(
                file, [{k: v[i] for k, v in results.items()} for i in range(len(part))]
            )
        outputs.extend(json.loads(file.read_text()))
    for r, z in zip(rows, outputs):
        r.update(z)
    report = {}
    for source in ("ScoNe", "LoNLI"):
        batch = [r for r in rows if r["source"] == source]
        for task in sorted({r["task"] for r in batch}):

            def acc(g):
                return dict(
                    n=len(g),
                    correct=sum(
                        r["margin"] * (1 if r["task"] == r["label"] else -1) > 0
                        for r in g
                    ),
                )

            sub = [r for r in batch if r["task"] == task]
            report[source + "_" + task] = dict(
                **acc(sub),
                by_group={
                    key: acc([r for r in sub if r["group"] == key])
                    for key in sorted({r["group"] for r in sub})
                },
            )

    # These scores describe the designated logical contrast, separately from NLI labels.
    def projection(axis, groups, positive):
        sample = [r for r in rows if r["group"] in groups and r["task"] == "entailment"]
        return auc(
            *[
                [r[axis] for r in sample if (r["group"] in positive) == flag]
                for flag in (True, False)
            ]
        )

    report["scope_affirmed_auc"] = projection(
        AXES[0], FILES, set(FILES) - {"one_scoped", "one_scoped_one_not_scoped"}
    )
    report["exact_auc"] = projection(
        AXES[1],
        [f"quantifier-{i}" for i in range(1, 7)],
        {"quantifier-1", "quantifier-3"},
    )
    lock(DIR / "results.json", report)
    print(report)


if __name__ == "__main__":
    main()
