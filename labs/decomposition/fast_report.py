"""Refreshable evidence index. Reads only finished records from the selected parent."""

from fast_fetch import BASE, REV, ID
from runtime import load, save
from evidence import metrics, read_rows, gscore
from fast_export import account


def report():
    ref = BASE / "reference"
    rows = read_rows(ref / "dev")
    totals = metrics(rows)
    g = gscore(ref / "gauntlet")
    size = account()
    candidates = {
        str(p.relative_to(BASE)): load(p)
        for p in sorted(BASE.glob("search/*/*/summary.json"))
    }
    validated = [k for k, v in candidates.items() if v["state"] == "validated"]
    lines = [
        "# Cale decomposition",
        "",
        f"[{ID}](https://huggingface.co/{ID}/tree/{REV}) with oMLX, singleton greedy text generation and native disk-backed PLE.",
        "",
        f"Language model {size['text']:,} parameters, plus {size['ple']:,} PLE coefficients. Estimated active text parameters {size['active_text_estimate']:,}. Whole checkpoint {size['tensor_bytes'] / 2**30:.2f} GiB including vision and MTP. Neither optional head is used.",
        "",
        "## Matched speed probes",
        "",
        "| Source | First token (s) | Generated tokens | Decode (tokens/s) | PLE rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for p in sorted((BASE / "preflight").glob("pilot-*.json")):
        test = load(p)
        for n in ("previous", "current"):
            s = test[n]
            lines.append(
                f"| [{p.stem.split('-')[-2]}](preflight/{p.name}) {'bounded 4-bit' if n == 'previous' else 'oMLX'} | {s['prefill_s']:.2f} | {len(s['gen_ids'])} | {s['batch_tok_per_s']:.2f} | {s['ple']['rows']} |"
            )
    lines += [
        "",
        "The two quantizations can produce different continuations. Very short generations have noisy decode rates.",
        "",
        "## Parent",
        "",
        "| Condition | Verified | Clean answer | 95% Wilson interval | Successful calls | Generated tokens | Seconds/task |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def row(label, m):
        lo, hi = m["wilson95"]
        lines.append(
            f"| {label} | {m['passed']}/{m['n']} | {m['clean_answer']} | {lo:.1%}–{hi:.1%} | {m['executed']}/{m['calls']} | {m['tokens']} | {m['mean_s']:.2f} |"
        )

    for mode in ("off", "low"):
        m = metrics(read_rows(ref / "pilot" / mode))
        if "on" in m:
            row("Pilot thinking " + mode, m["on"])
    for arm, m in totals.items():
        row("Development tools " + arm, m)
    lines += [
        "",
        "Only completed scenarios are counted. The intervals are descriptive because prompts share families. [Pilot](reference/pilot/) · [Development conversations](reference/dev/) · [Worker log](worker.log)",
        "",
        "## Sandbox work",
        "",
    ]
    for k, v in g.items():
        lines.append(
            f"- [{k}](reference/gauntlet/{k}/result.json) {'passed' if v['passed'] else 'failed'}"
        )
    if not g:
        lines.append("No completed domains yet.")
    lines += ["", "## Interventions", ""]
    for k, v in candidates.items():
        m = v["metrics"]["on"]
        pair = v["paired"]["original"]
        lines.append(
            f"- [{k}]({k}) · {v['state']} · {v['projected_text']:,} · {m['passed']}/{m['n']} with tools · losses {pair['lost']} · gains {pair['won']} · new failures {pair['new_failures']}"
        )
    if not validated:
        lines.append(
            "No smaller checkpoint has qualified. The original remains the reference."
        )
    else:
        lines.append(
            "Smallest validated system is "
            + min(validated, key=lambda k: candidates[k]["projected_text"])
        )
    save(
        BASE / "scoreboard.json",
        dict(size=size, reference=totals, results=candidates, validated=validated),
    )
    tmp = BASE / "REPORT.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(BASE / "REPORT.md")


if __name__ == "__main__":
    report()
