"""Post-screen sensitivity analysis. Never touches the frozen grader, masks or split."""

import json
import re

from fetch import ROOT
from measure import save
from probes import norm
from race import paired


def wording(row):
    s = norm(row["text"])
    a = norm(row["answer"])
    if row["loop"] or row["finish"] != "stop" or row["ok"]:
        return row
    if row["group"] == "recall":
        # Allow inflections of multi-letter words, not e.g. chemical symbol S.
        if len(a) > 2 and a.isalpha() and a + "s" in s.split():
            return dict(row, ok=True, bucket="leak")
        return row
    if row["family"] == "calculation":
        if re.search(
            r"(?:^|\b(?:have|are|so) )" + re.escape(a) + r" pens? remaining$", s
        ):
            return dict(row, ok=True, bucket="pass")
    if (
        row["family"] == "swap"
        and " " + a + " " in " " + s + " "
        and " " + norm(row["foil"]) + " " not in " " + s + " "
    ):
        if not set(s.split()).intersection(
            {"not", "unknown", "cannot", "unsure", "or"}
        ):
            return dict(row, ok=True, bucket="pass")
    if (
        row["family"] == "same"
        and s.startswith("the code for meru ")
        and s.endswith(" is " + a)
    ):
        return dict(row, ok=True, bucket="pass")
    return row


def review(size):
    out = ROOT / "out" / size
    path = out / "diagnosis/challenge"
    data = {}
    changed = {}
    for k in ("raw", "candidate", "shuffle"):
        rows = json.loads((path / f"{k}.json").read_text())["rows"]
        data[k] = [wording(r) for r in rows]
        changed[k] = [
            dict(id=a["id"], text=a["text"], answer=a["answer"])
            for a, b in zip(rows, data[k])
            if a != b
        ]
    report = {k: paired(data["raw"], data[k]) for k in ("candidate", "shuffle")}
    save(path / "wording.json", dict(metrics=report, changed=changed))
    for k, d in report.items():
        print(
            size,
            k,
            [
                (g, d[g]["success"], d[g]["known"], d[g]["clean"])
                for g in ("recall", "reason", "evidence")
            ],
        )
    return report


if __name__ == "__main__":
    for size in ("1", "3"):
        review(size)
