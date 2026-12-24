"""Rebuild the human-readable results from saved paired H100 generations."""

from collections import Counter
import json
from pathlib import Path
from probes import DEV, CHECKS, DOMAINS, SUFFIX, grade, record
from blind import paired

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"


def load(key):
    return json.loads((OUT / (key + ".json")).read_text())


def audit(rows, parent):
    cases = (DEV + CHECKS)[: len(rows)]
    for r, (domain, q, gold) in zip(rows, cases, strict=True):
        if (r["domain"], r["messages"][-1]["content"], r["gold"]) != (
            domain,
            q + SUFFIX,
            gold,
        ):
            raise ValueError("Prompt mismatch")
        if grade(r["reply"], gold, r["status"] == "limit") != r["status"]:
            raise ValueError("Scoring mismatch")

    def compare(d=None):
        return paired(
            [
                (p["status"] == "pass", c["status"] == "pass")
                for p, c in zip(parent[:12], rows[:12], strict=True)
                if d is None or p["domain"] == d
            ]
        )

    return dict(
        primary=compare(),
        domains={d: compare(d) for d in DOMAINS},
        failures=dict(Counter(r["status"] for r in rows if r["status"] != "pass")),
        checks={r["domain"]: r["status"] for r in rows[12:]},
    )


def main():
    provenance = load("provenance")
    old = provenance["existing"]
    counts = {k: v["parameters"] for k, v in old.items()}
    counts.update(
        {f"trials/budget_{r['target']}B": r["params"] for r in load("ladder")}
    )
    keys = [
        "parent",
        "no_ple",
        "parent_vocab_only",
        "stage1n_1.0",
        "stage1n_0.5",
        "stage1n_0.0",
        "stage1n_plus_native",
        "stage1n_plus_sparse",
        "raw_plus_sparse",
        "shared_only_1.0",
        "shared_only_0.5",
        "stage1n_depth_only",
        "stage1n_vocab_only",
        "stage1n_vocab_depth",
        *old,
    ]
    keys += ["ple_" + k for k in load("recovery")]
    keys += ["trials/experts_only"] + [k for k in counts if k.startswith("trials/")]
    analysis = {}
    text = [
        "# H100 development results",
        "",
        "All scores below use open prompts. The 300-problem blind test remains sealed.",
        "Each primary score covers two items in each of six domains. The six secondary checks cover changed wording, changed facts, supplied evidence, abstention and two dialogue turns. A response that hits its token limit fails. Full responses and labels are linked in each row.",
        "",
        "## Direct answers with up to 64 tokens",
        "",
    ]
    text[2:2] = [
        "No model qualified for blind evaluation or deployment. The original scored 8/12, the purified Stage1N source scored 5/12, and the standalone 2,999,600,704-parameter reload scored 0/12. The best existing sub-3B checkpoint in this screen was U17D at 3/12.",
        "",
        "For example, the original answered 68 to the tray problem. Stage1N answered 86. The 3B extraction repeated the instruction and hit the limit. The original counterfactual computed 67 but included an explanation, so it failed strict format grading.",
        "",
    ]
    parent = load("parent")["rows"]

    def table(names, parent):
        text.extend(
            [
                "| Run | Parameters | Correct /12 | Checks /6 | Capped | Wins | Losses |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key in names:
            path = OUT / (key + ".json")
            if not path.exists():
                continue
            data = load(key)
            rows = data["rows"]
            if len(rows) not in (12, 18):
                continue
            result = analysis[key] = audit(rows, parent)
            a = result["primary"]
            checks = (
                str(sum(s == "pass" for s in result["checks"].values()))
                if len(rows) == 18
                else "—"
            )
            size = f"{counts[key]:,}" if key in counts else "—"
            label = key.split("/")[-1]
            text.append(
                f"| [{label}](out/{key}.json) | {size} | {a['candidate']} | {checks} | {result['failures'].get('limit', 0)} | {a['wins']} | {a['losses']} |"
            )
        text.append("")

    if (OUT / "stage1n_b1.json").exists():
        keys.insert(4, "stage1n_b1")
    if (OUT / "roundtrip_summary.json").exists():
        counts["roundtrip_3B"] = load("roundtrip_manifest")["total_real_bf16_params"]
        keys.append("roundtrip_3B")
    if (OUT / "raw_3B.json").exists():
        keys.append("raw_3B")
    table(keys, parent)
    text.extend(
        [
            "Wins and losses compare paired primary answers with the parent. Capped counts include secondary checks when present. Parameter counts for existing files come from tensor headers. Budget rows use the allocation ledger. An empty cell indicates a diagnostic intervention or an omitted check.",
            "",
            "## Selection and restoration",
            "",
            "The five layouts each retain 6,144 routed hidden channels per surviving layer. Router storage differs by up to 18 million parameters. The fixed 36-layer backbone consumes 1,712,449,088 parameters.",
            "",
            "| Experts × channels | Balanced | Frequency | Random |",
            "|---|---|---|---|",
        ]
    )
    trials = load("trials")["results"]
    for shape in ("256x24", "96x64", "48x128", "24x256", "12x512"):
        entries = []
        for mode in ("balanced", "frequency", "random"):
            vals = []
            for route in ("restricted", "original"):
                key = f"trials/{mode}_{shape}_{route}"
                a = analysis[key] = audit(load(key)["rows"], parent)
                vals.append(f"[{a['primary']['candidate']}](out/{key}.json)")
            entries.append(" / ".join(vals))
        text.append("| " + shape + " | " + " | ".join(entries) + " |")
    grid = [analysis["trials/" + r["arm"]] for r in trials[:30]]
    capped = sum(r["failures"].get("limit", 0) for r in grid)
    text.extend(
        [
            "",
            f"Across the 30 grid runs, {capped} of {len(grid) * len(DEV)} replies reached the token cap. Repeated questions across runs do not increase the number of independent problems.",
        ]
    )
    restorations = [r for r in trials if r["arm"].startswith("restore_")]
    for r in restorations:
        key = "trials/" + r["arm"]
        analysis[key] = audit(load(key)["rows"], parent)
    text.extend(
        [
            "",
            "Each cell shows the number correct under restricted routing followed by original routing with missing contributions zeroed. Including routers and the dense compatibility channel, these layouts store 3,072,509,504 to 3,090,499,136 parameters.",
            "All layouts tied. The first balanced layout supplied a deterministic tie break. All five group restorations also tied, so the first two groups were used for the individual-layer checks. The experiment did not identify sensitive layers. The solver therefore received equal sensitivities.",
            "",
            "See [all trials](out/trials.json), [restoration gains](out/sensitivity.json), [budget allocations](out/ladder.json) and [paired statistics](out/paired.json). The paired 95% Hoeffding bounds assume independent problems. These hand-selected items are correlated and too few to support population claims.",
            "",
            "## Five-iteration reviews",
            "",
            "| Through trial | Best correct in last five | Distinct sets of replies |",
            "|---|---:|---:|",
        ]
    )
    for i in range(5, len(trials) + 1, 5):
        key = f"review_{i:03}"
        review = load(key)
        text.append(
            f"| [{i}](out/{key}.json) | {review['score_range'][1]} | {review['unique_outputs']} |"
        )
    keys_extra = [
        "stage1r",
        "stage1r_no_dn",
        "stage1n_routed_only",
        "stage1n_dn_only",
        "stage1n_shared_dn",
    ]
    if any((OUT / (k + ".json")).exists() for k in keys_extra):
        text.extend(["## Alternative purification folds", ""])
        table(keys_extra, parent)
    controls = ["parent_b12", "parent_control", "parent_depth_only"]
    controls += [f"parent_experts_{n}" for n in (224, 128, 64, 12)]
    controls += [
        f"parent_channels_{shape}"
        for shape in ("256x24", "96x64", "48x128", "24x256", "12x512")
    ]
    if any((OUT / (k + ".json")).exists() for k in controls):
        text.extend(
            [
                "## Parent controls with the full n-gram table",
                "",
                "The batch and control checks repeat the original baseline. Depth skips layers 3, 16, 24 and 30. Each expert-only run preserves all 40 layers, native vocabulary and shared experts. Restricted routing selects survivors using the parent’s own calibration statistics.",
                "",
            ]
        )
        table(controls, parent)
    if (OUT / "boundary.json").exists():
        text.extend(
            [
                "",
                "## Whole experts on the 40-layer purified source",
                "",
                "The 256-expert control must reproduce all primary responses before the sweep proceeds. Each intervention keeps every channel in retained experts and changes no shared or attention weights.",
                "",
            ]
        )
        table(["boundary/" + r["key"] for r in load("boundary")], parent)
    if (OUT / "deliberate/parent.json").exists() and len(
        load("deliberate/parent")["rows"]
    ) == 12:
        text.extend(
            [
                "## High reasoning effort with up to 512 tokens",
                "",
                "Only complete runs are shown. Each item used an independent conversation and cache within a batch. Grading uses only the final response after the native thinking delimiter.",
                "",
            ]
        )
        table(
            [
                "deliberate/parent",
                "deliberate/stage1n",
                "deliberate/budget_3B",
                "deliberate/raw_no_ple",
                "deliberate/raw_3B",
            ],
            load("deliberate/parent")["rows"],
        )
    if (OUT / "roundtrip_summary.json").exists():
        d = load("roundtrip_summary")
        text.extend(
            [
                "## Diagnostic cold reload",
                "",
                f"The failed 3B configuration matched {d['n_identical']} of {d['n']} live response strings after serialization and reload. [Manifest](out/roundtrip_manifest.json) and [comparison](out/roundtrip_summary.json).",
                "",
            ]
        )
    record(OUT / "paired.json", analysis)
    (ROOT / "RESULTS.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
