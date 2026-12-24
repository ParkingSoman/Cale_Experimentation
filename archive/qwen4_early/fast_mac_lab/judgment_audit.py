"""Descriptive diagnostics from frozen development captures. Does not choose a direction."""

from collections import Counter
import re
import numpy as np
from judgment_capture import ROOT, AXES, lock
from judgment_fit import read_chunks, KINDS
from judgment_cases import build
from kant_metrics import auc


def overlap(pair):
    # Token overlap can solve binding controls even if neither sentence alone predicts the label.
    def words(t):
        return Counter(re.findall(r"\w+", t.lower()))

    first = words(pair.first.split("One report says ")[-1])
    out = []
    for body in (pair.positive, pair.negative):
        second = words(body[len(pair.first) :].removeprefix(" Another report says "))
        out.append(sum((first & second).values()) / sum((first | second).values()))
    return out


def audit(axis):
    pairs = build(axis, "dev")
    dirs = []
    for target in AXES:
        with np.load(ROOT / target / "directions.npz") as f:
            dirs.append(
                {k: f[k] for k in ("v", "center", "sd", "domain_cos", "family_cos")}
            )
    scores = []
    m = []
    first = []
    for _, margin, x in read_chunks(axis, "dev"):
        m.append(margin)
        raw = x[:, :, :, 1:].astype("f")
        scores.append(
            np.stack(
                [
                    np.einsum("nsktld,ktld->nsktl", raw - d["center"], d["v"]) / d["sd"]
                    for d in dirs
                ],
                axis=2,
            )
        )
        if axis == AXES[1]:
            first.append(
                np.max(
                    np.abs(x[:, 0, :, 0].astype("f") - x[:, 1, :, 0].astype("f")),
                    axis=(1, 2, 3),
                )
            )
    m = np.concatenate(m)
    z = np.concatenate(scores)
    index = AXES.index(axis)
    d = dirs[index]
    truth = np.array([p.polarity for p in pairs])[:, None] * [1, -1]
    hits = truth * m > 0
    family = np.array([p.family for p in pairs])
    by = {}
    for k, kind in enumerate(KINDS):
        for t, site in enumerate(("evidence", "preanswer")):
            proj = z[:, :, index, k, t]
            score = proj.mean(axis=-1)
            alt = z[:, :, 1 - index, k, t].mean(axis=-1)

            def summarize(ix):
                # Opposite questions use the same evidence. Count distinct inputs before the question.
                aa = score[ix]
                return dict(
                    pairs=int(ix.sum()),
                    auc=auc(*aa.T),
                    other_axis_auc=auc(*alt[ix].T),
                    positive_above_negative=int((aa[:, 0] > aa[:, 1]).sum()),
                    both_answers_correct=int(hits[ix].all(axis=1).sum()),
                    teacher_correct=int(hits[ix].sum()),
                )

            result = summarize(family != "")
            result.update(
                domain_cos=float(d["domain_cos"][k, t].mean()),
                family_cos=float(d["family_cos"][k, t].mean()),
                by_family={
                    name: summarize(family == name)
                    for name in sorted(set(family.tolist()))
                },
                layer_auc=[auc(*p.T) for p in proj.transpose(2, 0, 1)],
            )
            by[kind + "_" + site] = result
    report = dict(
        sites=by,
        example_rows=[
            dict(
                i=i, margin=m[i].tolist(), scores=z[i, :, index].mean(axis=-1).tolist()
            )
            for i in range(len(pairs))
        ],
    )
    if first:
        report["max_first_claim_delta"] = float(np.max(first))
        lexical = np.array([overlap(pair) for pair in pairs])
        report["lexical_overlap_auc"] = auc(*lexical.T)
        report["lexical_by_family"] = {
            name: auc(*lexical[family == name].T)
            for name in sorted(set(family.tolist()))
        }
    lock(ROOT / axis / "audit.json", report)
    return report


if __name__ == "__main__":
    for axis in AXES:
        r = audit(axis)
        print(axis, r.get("lexical_by_family"), r.get("max_first_claim_delta"))
        for k, v in r["sites"].items():
            print(
                k,
                {
                    key: w
                    for key, w in v.items()
                    if key not in ("by_family", "layer_auc")
                },
            )
