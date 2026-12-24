"""Paired reviews and an auditable local report. No aggregate offsets a regression."""

from collections import Counter
from statistics import mean
import math
import json
import numpy as np
from runtime import OUT, save, load
from surgery import footprint, STAGES


def read_rows(folder):
    return {p.stem: load(p) for p in sorted(folder.glob("*-o*.json"))}


def trace(row):
    return [s["gen_ids"] for t in row["turns"] for s in t["steps"]]


def tokens(row):
    return sum(map(len, trace(row)))


def quality(row):
    return all(v["correct"] for v in row["verdict"]) and not set(row["flags"]) & {
        "protocol",
        "incomplete",
        "unsupported",
        "repeat",
    }


def metrics(rows):
    out = {}
    for arm in ("on", "off"):
        sample = [r for k, r in rows.items() if k.endswith("-" + arm)]
        n = len(sample)
        if not n:
            continue
        calls = [c for r in sample for t in r["turns"] for c in t["calls"]]
        p = sum(r["passed"] for r in sample)
        u = p / n
        den = 1 + 3.8416 / n
        center = (u + 1.9208 / n) / den
        half = 1.96 * math.sqrt((u * (1 - u) + 0.9604 / n) / n) / den
        out[arm] = dict(
            n=n,
            passed=p,
            clean_answer=sum(map(quality, sample)),
            wilson95=[center - half, center + half],
            flags=dict(Counter(f for r in sample for f in r["flags"])),
            calls=len(calls),
            executed=sum(c["ok"] for c in calls),
            tool_s=sum(c["seconds"] for c in calls),
            mean_s=mean(r["elapsed"] for r in sample),
            rss=max(r["peak_rss"] for r in sample),
            metal=max(r["metal_peak"] for r in sample),
            tokens=sum(map(tokens, sample)),
            prompt_tokens=sum(
                len(s["prompt_ids"])
                for r in sample
                for t in r["turns"]
                for s in t["steps"]
            ),
        )
    return out


def compare(parent, child):
    if set(parent) != set(child) or not child:
        raise ValueError("incomplete pairs")
    lost = []
    won = []
    new = {}
    recovered = []
    unrecovered = []
    changed = []
    for k, c in child.items():
        p = parent[k]
        if (
            json.dumps(p["case"], sort_keys=True)
            != json.dumps(c["case"], sort_keys=True)
            or p["effort"] != c["effort"]
        ):
            raise ValueError(k)
        if trace(p) != trace(c):
            changed.append(k)
        if k.endswith("-off"):
            if quality(p) and not quality(c):
                on = child[k[:-3] + "on"]
                # A correct delegated result is only a lead until blinded counterfactual replay.
                valid = (
                    on["passed"]
                    and c["case"]["policy"] == "free"
                    and any(
                        call["ok"] and call["tool"] == "calc"
                        for t in on["turns"]
                        for call in t["calls"]
                    )
                )
                (recovered if valid else unrecovered).append(k)
            continue
        if p["passed"] and not c["passed"] or quality(p) and not quality(c):
            lost.append(k)
        if not p["passed"] and c["passed"]:
            won.append(k)
        critical = set(c["flags"]) - set(p["flags"])
        if critical:
            new[k] = sorted(critical)
    return dict(
        lost=lost,
        won=won,
        new_failures=new,
        possible_delegation=recovered,
        unrecovered=unrecovered,
        changed=changed,
        eligible=not (lost or new or unrecovered or recovered),
    )


def gscore(folder):
    return {p.parent.name: load(p) for p in sorted(folder.glob("G*/result.json"))}


def gcheck(original, child):
    if len(original) != 6 or set(original) != set(child):
        return False
    for k, base in original.items():
        c = child[k]
        if len(c["turns"]) != 2 or len(base["turns"]) != 2:
            return False
        for a, b in zip(base["turns"], c["turns"]):
            if b.get("error") or a.get("error"):
                return False
            va, vb = a["verdict"], b["verdict"]
            if va["passed"] and not vb["passed"]:
                return False

            def checks(v):
                return {s.split(":")[0] for s in v["details"] if ": PASS" in s} | {
                    k for k, vv in v["supplement"].items() if vv
                }

            if checks(va) - checks(vb):
                return False
            if not any(s["errors"] for s in a["steps"]) and any(
                s["errors"] for s in b["steps"]
            ):
                return False
    return any(v["passed"] for v in child.values())


def report():
    base = footprint()
    results = []
    for file in sorted(OUT.glob("rounds/*/summary.json")):
        results.append(load(file))
    parent = metrics(read_rows(OUT / "parent"))
    primary = gscore(OUT / "gauntlet" / "parent")
    validated = [r for r in results if r["state"] == "validated"]
    lines = [
        "# Cale decomposition",
        "",
        "Scores below use the local quantized parent and frozen greedy decoding. Each point is a complete scenario, including any follow-up.",
        "",
        "| Candidate | State | Parameters | With tools | Without | Losses with tools | Tool calls | Seconds per task |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def row(label, state, n, m, loss):
        def score(arm):
            return f"{m[arm]['passed']}/{m[arm]['n']}" if arm in m else "pending"

        lines.append(
            f"| {label} | {state} | {n:,} | {score('on')} | {score('off')} | {loss} | {m.get('on', {}).get('calls', '')} | {m.get('on', {}).get('mean_s', 0):.2f} |"
        )

    row("Original", "reference", base["weights"], parent, "—")
    for r in results:
        row(
            r["name"],
            r["state"],
            r["parameters"],
            r["metrics"],
            len(r["paired"]["lost"]),
        )
    lines += ["", "## Qualification", ""]
    if validated:
        lines.append(
            "Smallest validated model is "
            + min(validated, key=lambda r: r["parameters"])["name"]
            + "."
        )
        lines.append(
            "Highest development pass count among validated models is "
            + max(validated, key=lambda r: r["metrics"]["on"]["passed"])["name"]
            + "."
        )
    else:
        lines.append(
            "No smaller checkpoint has qualified. Retain the original reference."
        )
    lines += [
        "",
        f"Parent gauntlet passes so far are {sum(b['passed'] for b in primary.values())} of {len(primary)} completed domains.",
        "",
    ]
    for k, v in primary.items():
        lines.append(
            f"- {k} {'passed' if v['passed'] else 'failed'} · [trajectory](gauntlet/parent/{k}/result.json)"
        )
    lines += [
        "",
        "## Evidence",
        "",
        "The paired files include exact case IDs for wins, losses, newly introduced failures and possible delegation. A successful call alone does not prove replacement. Confidence intervals are descriptive because prompts share templates.",
        "",
    ]
    for r in results:
        p = r["paired"]
        lines.append(
            f"- [{r['name']}](rounds/{r['name']}/summary.json) changed {len(p['changed'])} streams, gained {len(p['won'])} tasks, introduced {len(p['new_failures'])} new failure sets and left {len(p['unrecovered'])} internal losses unresolved. {len(p['possible_delegation'])} potential tool recoveries require independent confirmation."
        )
    lines += [
        "",
        "## Next experiment",
        "",
        "Investigate the first newly broken tool decision by restoring the affected expert subset. Recheck the same operation in new domains before claiming specialization."
        if results
        else "Complete the paired reference before evaluating cuts.",
    ]
    save(OUT / "scoreboard.json", dict(parent=parent, base=base, results=results))
    tmp = OUT / "report.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / "REPORT.md")


def map_stats(path, folder):
    with np.load(path) as d:
        summary = {}
        for k, name in enumerate(STAGES):
            a = d["damage"][k]
            summary[name] = dict(
                observations=int(d["counts"][k].sum()),
                highest_reroute_error=[
                    dict(
                        layer=int(i // 256), expert=int(i % 256), total=float(a.flat[i])
                    )
                    for i in np.argsort(-a.ravel())[:30]
                    if a.flat[i] > 0
                ],
            )
        save(folder / "roles.json", summary)


if __name__ == "__main__":
    report()
