"""Recompute the recorded decisions without loading Qwen and generate the written diagnosis."""

import json
from pathlib import Path
import numpy as np
from judgment_capture import ROOT, AXES, digest, lock
from judgment_cases import build
from kant_pairs import unrelated
from kant_metrics import GATES, ARMS, score, rank_candidate, effect
from judgment_steer import metrics
from judgment_fit import accuracy
from judgment_line import passed


def read(path):
    return json.loads(path.read_text())


def verify(axis, choice, split):
    base = ROOT / axis
    folder = base / split
    ps = build(axis, split)
    for filename, sha in read(folder / "complete.json").items():
        if digest(folder / filename) != sha:
            raise ValueError(filename)
    for file, key in (
        ("candidate.npy", "candidate"),
        ("directions.npz", "all_vectors"),
        ("pilot.json", "pilot"),
    ):
        if digest(base / file) != choice[key]:
            raise ValueError(file)
    grid = read(base / "pilot.json")["grid"]
    if any(
        choice[key] != value for key, value in max(grid, key=rank_candidate).items()
    ):
        raise ValueError("Pilot selection")
    causal = folder / "causal"
    c = read(causal / "config.json")
    assert c["choice"] == choice
    ix = c["indices"]
    sub = [ps[i] for i in ix]
    m = {arm: np.array(read(causal / (arm + ".json"))) for arm in ARMS}
    collateral = {
        arm: np.array(read(base / "unrelated" / (arm + ".json")))
        for arm in ("clean", "plus", "minus", "remove")
    }
    raw = np.concatenate(
        [np.load(f)["m"] for f in sorted(folder.glob("*.npz"))]
    ).reshape(-1, 2)
    np.testing.assert_array_equal(raw[ix].ravel(), m["clean"])
    b = read(folder / "baseline.json")
    assert all(b[k] == v for k, v in accuracy(ps, raw).items())
    report = score(
        sub,
        dict(auroc=b[choice["source"] + "_evidence"]),
        m,
        collateral,
        [y for _, y in unrelated()],
    )
    report.update(metrics(sub, m))
    if report["worst_polarity"] < 0.75:
        report["failed"].append("polarity")
    result = read(causal / "results.json")
    assert all(result[k] == v for k, v in report.items())
    return result


def describe(axis, choice):
    base = ROOT / axis
    b = read(base / "dev/baseline.json")
    r = verify(axis, choice, "dev")
    a = read(base / "audit.json")
    stable = read(base / "stability/results.json")
    source = choice["source"]
    evidence = source + "_evidence"
    ps = build(axis, "dev")
    idx = read(base / "dev/causal/config.json")["indices"]
    arm = {
        key: read(base / "dev/causal" / (key + ".json")) for key in ("plus", "minus")
    }
    lines = [
        f"## {axis.title()}",
        "",
        f"Qwen answered {b['correct']}/256 correctly and got both answers right on {b['both']}/128 pairs. The development screen selected {source} at {choice['strength']:.0%} of the training norm. [Selected vector]({axis}/candidate.npy) · [All directions and controls]({axis}/directions.npz) · [Raw decisions]({axis}/dev/causal/results.json)",
        "",
        "| Capture | AUROC | Other axis AUROC | Domain split cosine | Family split cosine |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, s in a["sites"].items():
        lines.append(
            f"| {key.replace('_', ' ')} | {s['auc']:.3f} | {s['other_axis_auc']:.3f} | {s['domain_cos']:.3f} | {s['family_cos']:.3f} |"
        )
    z = stable[source]
    lines += [
        "",
        f"Without the question or padding, evidence AUROC was {z['no_padding']:.3f} on {2 * z['raw_pairs']} distinct bodies. The ordering of {z['rank_changes']}/{z['raw_pairs']} pairs changed from the direct-question batch. This sensitivity check uses the original frozen direction.",
        "",
        f"On {r['n_pairs']} development pairs the signed intervention succeeded on {r['directed']:.1%}. Direct and reversed question rates were {r['polarities'][0]:.1%} and {r['polarities'][1]:.1%}. Random units scored {r['random_directed']:.1%} and shuffled contrasts {r['shuffle_directed']:.1%}. The advantage was {100 * r['advantage']:+.1f} percentage points. Worst unrelated accuracy loss was {100 * r['unrelated_loss']:.1f} points. Exact restoration {'passed' if r['restored'] else 'failed'}.",
        "",
        "Failed checks include " + ", ".join(r["failed"]) + "."
        if r["failed"]
        else "All development checks passed.",
        "",
        "| Family | Qwen correct /32 | Both correct /16 | Evidence AUROC | Pre-answer AUROC | Directed | Pairs tested |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, v in b["family"].items():
        u = r["family"][key]
        lines.append(
            f"| {key.replace('_', ' ')} | {v['correct']} | {v['both']} | {v[evidence]:.3f} | {v[source + '_preanswer']:.3f} | {u['directed']:.1%} | {u['n']} |"
        )
    if axis == AXES[1]:
        lines += [
            "",
            f"Counting shared words between the claims gave {a['lexical_overlap_auc']:.3f} AUROC overall. It perfectly separates subject, time and respect items. In the forces family overlap ranks the examples in reverse. High scores on repeated wording alone do not establish logical generalization.",
        ]
    pilot = read(base / "pilot.json")
    late = max(pilot["preanswer"], key=lambda entry: entry["directed"])
    lines += [
        "",
        f"The highest late intervention success among the six pilot settings was {late['directed']:.1%} ({late['source']}, {late['strength']:.0%}). Its two wording rates were {late['polarities'][0]:.1%} and {late['polarities'][1]:.1%}. A shift toward a fixed output can score 50% overall.",
        "",
    ]
    fresh = [j for j, i in enumerate(idx) if i not in pilot["indices"]]
    all_margins = {
        key: np.asarray(read(base / "dev/causal" / (key + ".json"))).reshape(-1, 2)[
            fresh
        ]
        for key in ARMS
    }
    sub = [ps[idx[j]] for j in fresh]
    rates = [
        effect(sub, all_margins[prefix + "plus"], all_margins[prefix + "minus"])[0]
        for prefix in ("", "random_", "shuffle_")
    ]
    lines += [
        f"Excluding all pilot blocks leaves {len(fresh)} pairs. The selected vector achieved {rates[0]:.1%}, random units {rates[1]:.1%}, and shuffled contrasts {rates[2]:.1%}. Removing the measured component changed clean task accuracy from {r['accuracy']['clean']:.1%} to {r['accuracy']['remove']:.1%} across the entire checked panel."
    ]
    lines += [
        "",
        "### Worked example",
        "",
        "The first checked block uses the following alternatives.",
        "",
        ps[idx[0]].positive,
        "",
        ps[idx[0]].negative,
        "",
        "The projection is the mean of 40 standardized layer scores. The margin is the True logit minus the False logit. The last column subtracts negative steering from positive steering. A successful edit makes both shifts positive on the direct question and negative on its reversal.",
        "",
        "| Question | Side | Gold | Projection | Clean margin | Signed shift |",
        "|---|---|---|---:|---:|---:|",
    ]
    for j, i in enumerate(idx[:2]):
        row = a["example_rows"][i]
        for side in range(2):
            p = ps[i]
            gold = (p.polarity == 1) == (side == 0)
            lines.append(
                f"| {p.question} | {['First', 'Second'][side]} | {gold} | {row['scores'][side][choice['kind']][0]:+.4f} | {row['margin'][side]:+.4f} | {arm['plus'][2 * j + side] - arm['minus'][2 * j + side]:+.4f} |"
            )
    return lines + [""]


def main():
    choices = read(ROOT / "selection.json")
    assert read(ROOT / "protocol.json")["gates"] == GATES
    lines = [
        "# Judgment experiment v2",
        "",
        "The two candidate files each contain 40 layer-specific rows of 2,048 numbers. The evidence position precedes the question. AUROC measures separation. Only the intervention tests whether moving along a direction changes the answer as predicted. A pair counts as successful only if both members move correctly. Reverse questions share evidence with direct questions.",
        "",
    ]
    for axis in AXES:
        lines.extend(describe(axis, choices[axis]))
    e = read(ROOT / "external/results.json")
    count = read(ROOT / "count_check.json")
    lines += [
        "## Independent transfer",
        "",
        "| Inference question | Qwen correct |",
        "|---|---:|",
    ]
    for k, d in e.items():
        if isinstance(d, dict):
            lines.append(f"| {k.replace('_', ' ')} | {d['correct']}/{d['n']} |")
    lines += [
        "",
        f"On ScoNe the predication projection gave {e['scope_affirmed_auc']:.3f} AUROC for whether the main predicate was affirmed. On 24 quantified LoNLI examples the opposition projection gave {e['exact_auc']:.3f} AUROC for exact logical opposition. The original NLI scores above are separate. [Breakdown](external/results.json)",
        "",
        f"The same all/none claims were presented about one or three objects. Qwen got {count['correct']}/32 answers correct and {count['all_four']}/8 complete groups. Exact-opposition AUROC was {count['scores']['residual']:.3f} on residuals and {count['scores']['attention']:.3f} on attention writes. [Individual margins](count_check.json)",
        "",
    ]
    for axis in AXES:
        if (ROOT / axis / "test/causal/results.json").exists():
            verify(axis, choices[axis], "test")
    eligible = [axis for axis in AXES if passed(axis)]
    if not eligible:
        lines += [
            "Neither direction qualified for a standalone export. No independent one-dimensional reasoning or joint emergence result follows from these measurements.",
            "",
        ]
    path = ROOT / "REPORT.md"
    text = "\n".join(lines)
    if path.exists() and path.read_text() != text:
        raise ValueError("Frozen report changed")
    if not path.exists():
        path.write_text(text)
    lock(
        ROOT / "verification.json",
        dict(
            report=digest(path),
            verifier=digest(Path(__file__)),
            eligible=eligible,
            selection=digest(ROOT / "selection.json"),
        ),
    )
    print(path)


if __name__ == "__main__":
    main()
