"""Refresh matched comparisons and the measured working-set frontier from saved dialogues."""

from fast_fetch import BASE
from runtime import load, save
from evidence import read_rows, metrics, trace
from fast_export import account

ROOT = BASE / "search/original"
F = ROOT / "frontier"
GIB = 2**30


def score(m):
    a, b = m["wilson95"]
    return f"{m['passed']}/{m['n']} ({a:.0%}–{b:.0%})"


def diff(a, b):
    return [k for k, v in b.items() if a[k]["passed"] and not v["passed"]]


def facts(folder, ref):
    rows = read_rows(folder / "dev")
    relevant = {k: ref[k] for k in rows}
    steps = [s for r in rows.values() for t in r["turns"] for s in t["steps"]]
    return dict(
        metrics=metrics(rows),
        original=metrics(relevant),
        lost=diff(ref, rows),
        gained=diff(rows, relevant),
        same=sum(trace(v) == trace(ref[k]) for k, v in rows.items()),
        decoded=sum(len(s["gen_ids"]) for s in steps),
        decode_s=sum(s["decode_s"] for s in steps),
        prefill_s=sum(s["prefill_s"] for s in steps),
        ple_rows=sum(s["ple"]["rows"] for s in steps),
        seconds=sum(r["elapsed"] for r in rows.values()),
        rss=max(r["peak_rss"] for r in rows.values()),
    )


def report():
    output = []

    def line(s=""):
        output.append(s)

    def link(p):
        return f"[{p.name}]({p.relative_to(BASE)}/)"

    ref = read_rows(BASE / "reference/dev")
    records = {}

    def record(path):
        data = facts(path, ref)
        records[str(path.relative_to(BASE))] = data
        return data

    size = account()
    line("# Decomposition and working memory")
    line()
    line(
        "Greedy low-effort native PLE. The same local parent supplies the original trajectories. Counts are paired development outcomes with descriptive 95% Wilson intervals. A short screen can reject a candidate. It cannot qualify one. The full parent and its sandbox evidence are in the [baseline report](REPORT.md)."
    )
    line()
    line("## Expert streaming")
    line()
    line(
        "Capacity is the number of physical slots per layer. Outside 8 allows unrestricted routing among all 256 experts. Outside 1 keeps 47 experts eligible and nominates one other from current gate values. Outside 3 uses 45 and three. Eight experts execute per token per layer. The cache can evict eligible rows. Pool limits mask eligibility while retaining the entire on-disk checkpoint. Read totals count requested expert bytes, including OS cache hits. They exclude PLE, activations and other traffic. MLX and process peaks overlap."
    )
    line()
    line(
        "| Trial | Cases | With tools | Without | Parent streams matched | MLX peak GiB | RSS peak GiB | GiB read | Tokens/s decode | Total s |"
    )
    line("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for p in sorted((F / "demand").glob("*/scores.json")):
        src = p.parent
        r = load(p)
        d = record(src)
        m = d["metrics"]
        group = ", ".join(sorted({k.split("-")[2] for k in read_rows(src / "dev")}))
        line(
            f"| {link(src)} | {group} | {score(m['on'])} | {score(m['off'])} | {d['same']}/{m['on']['n'] * 2} | {r['peak'] / GIB:.2f} | {d['rss'] / GIB:.2f} | {r['bytes'] / GIB:.1f} | {d['decoded'] / d['decode_s']:.2f} | {d['seconds']:.1f} |"
        )
    line()
    line(
        "The independent [initial six conversations](search/original/frontier/demand/slots8/) use a mix of arms from block 03. [Streamed sandbox results](search/original/frontier/demand/work/) preserve actual prompts and tool results. Tool responses can contain different undo IDs. Token identity is only interpretable for identical prompts."
    )
    line()
    line("## Causal stage changes")
    line()
    line(
        "The selector sees only the current input token, the presence of prior tool steps and fixed development rankings. Stage 0 reads the prompt, 1 computes, 2 follows the thinking delimiter, 3 follows the tool delimiter, 4 reads returned context and 5 writes the reply. The controller cannot know the next token. The union counts different expert identities across every stage, including inactive branches. These experiments start by packing the parent. Memory shown here measures generation after packing. Only the streaming path above starts cold without first loading the resident parent."
    )
    line()
    for subset in ["", "transfer"]:
        line("### " + ("Transfer on block 04" if subset else "Screen on block 02"))
        line()
        line(
            "| Trial | Slots/layer | Union | With tools | Without | Switches | Rows read | Read GiB | Switch s | MLX peak GiB |"
        )
        line("|---|---:|---:|---|---|---:|---:|---:|---:|---:|")
        for p in sorted((F / "stages" / subset).glob("*/scores.json")):
            src = p.parent
            d = record(src)
            m = d["metrics"]
            r = load(p)
            plan = load(src / "design.json")
            line(
                f"| {link(src)} | {plan['core'] + plan['extra']} | {plan['union']} | {score(m['on'])} | {score(m['off'])} | {r['swaps']} | {r['rows']} | {r['bytes'] / GIB:.2f} | {r['seconds']:.1f} | {r['peak'] / GIB:.2f} |"
            )
        line()
    line(
        "The first and second numbers in a stage label count core and variable slots. Raw ranks by summed estimated reroute damage. Equal ranks give every layer and stage equal weight. Rotated shifts the stage labels by one. Pulse changes eligibility only for the listed stages. Four-task pulses target known failures and are selected diagnostics. Read counts omit initial loading. A resumed run can start at the first bank again."
    )
    line()
    line("## Cumulative expert removals")
    line()
    line(
        "All comparisons below use the same ten block 03 dialogues with tools enabled and disabled. Longer screens are truncated here solely for comparability. Full outcomes and stricter critical flags are in each candidate summary. Active counts assume eight selected experts and include all surviving gate rows. Parameter estimates exclude the unchanged PLE and optional heads. The payload column estimates bytes saved by slicing the packed rows. A simulated change leaves the original files intact."
    )
    line()
    line(
        "| Trial | Text B | Active B | Saved GiB | With tools | Without | Lost strict passes | Gained |"
    )
    line("|---|---:|---:|---:|---|---|---|---|")
    for p in sorted(ROOT.glob("*/summary.json")):
        r = load(p)
        n = sum(map(len, r["cut"]))
        if n < 300:
            continue
        compact = r.get("mode", "compact") == "compact"
        active = size["active_text_estimate"] - 2048 * n * int(compact)
        src = p.parent
        record(src)
        sub = {k: v for k, v in read_rows(src / "dev").items() if "-03-" in k}
        if len(sub) != 20:
            continue
        m = metrics(sub)

        def short(keys):
            return ", ".join(k[11:] for k in keys) or "—"

        gain = diff(sub, {k: ref[k] for k in sub})
        line(
            f"| {link(src)} | {r['projected_text'] / 1e9:.3f} | {active / 1e9:.3f} | {n * (1376256 + 4096 * int(compact)) / GIB:.2f} | {score(m['on'])} | {score(m['off'])} | {short(diff(ref, sub))} | {short(gain)} |"
        )
    line()
    path = ROOT / "rescue128/specimen"
    if (path / "result.json").exists():
        d = record(path)
        m = d["metrics"]
        verdict = load(path / "result.json")
        fp = verdict["footprint"]
        line("## Physical 19.42B experiment")
        line()
        line(
            f"[Experimental weights]({path.relative_to(BASE)}/checkpoint/) and [raw results]({path.relative_to(BASE)}/result.json). The original is still the reference. The export contains {fp['text']:,} text parameters and {fp['all_parameters']:,} coefficients including PLE and optional heads. Active text estimate {fp['active_text_estimate']:,}. The model shards total {fp['tensor_bytes'] / GIB:.2f} GiB with shared files counted in full. MLX peaked at {verdict['stats']['peak'] / GIB:.2f} GiB. Measured decode {d['decoded'] / d['decode_s']:.1f} tokens/s across both arms."
        )
        line()
        line(
            f"Verified {score(m['on'])} with tools and {score(m['off'])} unaided. {len(verdict['cold_changes'])} earlier streams differed after export. The [stored tensor audit]({path.relative_to(BASE)}/audit.json) compares all retained payloads with the parent."
        )
        line()
        for k in sorted(d["gained"] + d["lost"]):
            line(
                f"- {'Gain' if k in d['gained'] else 'Loss'} [{k}]({path.relative_to(BASE)}/dev/{k}.json) vs [original](reference/dev/{k}.json)"
            )
        line()
        if (path / "stream.json").exists():
            t = load(path / "stream.json")
            line(
                f"[Eight-slot replay]({path.relative_to(BASE)}/stream.json) matched {t['n'] - len(t['changes'])}/{t['n']} resident streams from this export. MLX peaked at {t['stats']['peak'] / GIB:.2f} GiB."
            )
            line()
    line("## Timed repairs and compact per-token routing")
    line()
    line(
        "Nominated banks are physically compacted in memory. The pool size is averaged across layers. Anchors keep global attention layers full. Boundary keeps the first and last six full. Timed variants use 128 slots per layer. Their digits specify the stages that temporarily exchange rows. The losses used to choose a restoration remain development diagnostics."
    )
    line()
    line("| Branch | Block | With tools | Without | Streams matching original |")
    line("|---|---|---|---|---:|")
    for branch in ("nominated", "timed", "cascade"):
        for p in sorted((F / branch).rglob("scores.json")):
            src = p.parent
            d = record(src)
            m = d["metrics"]
            label = str(src.relative_to(F))
            block = ", ".join(sorted({k.split("-")[2] for k in read_rows(src / "dev")}))
            line(
                f"| [{label}]({src.relative_to(BASE)}/) | {block} | {score(m['on'])} | {score(m['off'])} | {d['same']}/{m['on']['n'] * 2} |"
            )
    line()
    line("## Structural and active-compute interventions")
    line()
    line(
        "Fan limits active experts per layer. Tie reuses a preceding layer’s gate and routed bank. Omit removes the routed write. All retain the shared branch. Early stops use four paired tasks. Projected parameter counts describe logical interventions. The underlying files are unchanged."
    )
    line()
    line("| Trial | Text B | Active B upper bound | With tools | Without |")
    line("|---|---:|---:|---|---|")
    for p in sorted((F / "radical").glob("*/scores.json")):
        r = load(p)
        m = record(p.parent)["metrics"]
        line(
            f"| {link(p.parent)} | {r['projected_text'] / 1e9:.3f} | {r['active_text_upper'] / 1e9:.3f} | {score(m['on'])} | {score(m['off'])} |"
        )
    line()
    line("## Evidence map")
    line()
    line(
        "[All strict gains, losses, uncertainty, PLE rows, resource costs and prompt counts](comparisons.json) · [Phase rankings](search/original/roles.json) · [Calibration arrays](search/original/stats.npz) · [Structural trials](search/original/frontier/structural/) · [Calculator extension](search/original/frontier/tools/) · [Outages and wrong values](search/original/frontier/dependency/) · [Geographic lookup](search/original/frontier/atlas/) · [Intervention ledger](search/ledger.jsonl)"
    )
    save(BASE / "comparisons.json", records)
    tmp = BASE / "FINDINGS.tmp"
    tmp.write_text("\n".join(output) + "\n")
    tmp.replace(BASE / "FINDINGS.md")


if __name__ == "__main__":
    report()
