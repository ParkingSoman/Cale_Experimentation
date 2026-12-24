"""Paired diagnostics. Historical rows never qualify a checkpoint."""

import re
from collections import Counter
from common import OUT, ROOT, load, save, sha
from measure import cases, provenance
from protocol_review import tool_status

TOOLS = {c["id"] for c in cases() if c.get("expect") in ("calc", "lookup")}
EXPECTED = {c["id"]: c["kind"] for c in cases()}


def vector(result):
    rows = result["rows"]
    names = {
        k
        for k, g in EXPECTED.items()
        if result["spec"].get("full", True) or g in ("probe", "trivia")
    }
    if set(rows) != names or any(r["kind"] != EXPECTED[k] for k, r in rows.items()):
        raise ValueError("incomplete or mismatched battery")
    v = {}
    for kind in sorted({r["kind"] for r in rows.values()}):
        group = [r for r in rows.values() if r["kind"] == kind]
        v[kind] = dict(
            total=len(group),
            passed=sum(r["ok"] for r in group),
            semantic=sum(r["semantic"] for r in group),
        )
    v["trivia_buckets"] = dict(
        Counter(r["abstention"] for r in rows.values() if r["kind"] == "trivia")
    )
    v["by_kind"] = {}
    for kind in sorted({r["kind"] for r in rows.values()}):
        group = [r for r in rows.values() if r["kind"] == kind]
        v["by_kind"][kind] = dict(
            repeated=sum(r["repetition"] >= 0.15 for r in group),
            capped=sum(not r["stopped"] for r in group),
            mean_rep4=sum(r["repetition"] for r in group) / len(group),
            protocol_valid=sum(r["protocol"] for r in group),
            exact=sum(r.get("exact", False) for r in group)
            if kind == "probe"
            else None,
        )
    v["loops"] = sum(r["repetition"] >= 0.15 for r in rows.values())
    v["capped"] = sum(not r["stopped"] for r in rows.values())
    v["malformed"] = sum(not r["protocol"] for r in rows.values())
    v["instruction"] = dict(
        assessed=sum(r["format"] is not None for r in rows.values()),
        compliant=sum(r["format"] is True for r in rows.values()),
    )
    v["tool_cases"] = {
        k: tool_status(r["protocol"], r["calls"], r["text"], k in TOOLS, r["semantic"])
        for k, r in rows.items()
        if r["kind"] in ("native", "fictional")
    }
    v["arithmetic_visible_despite_rejected_tool"] = [
        k
        for k, r in rows.items()
        if k in TOOLS
        and not r["ok"]
        and k.startswith(("TD2_", "TD5_"))
        and re.fullmatch(
            r"(?:[^=]+=\s*)?" + ("91" if k.startswith("TD2_") else "79"),
            r["text"].strip(" .*"),
        )
    ]
    return v


def compare(a, b):
    def solved(x):
        return {
            k for k, r in x["rows"].items() if r["kind"] == "probe" and r["semantic"]
        }

    s, t = solved(a), solved(b)
    return dict(gained=sorted(t - s), lost=sorted(s - t), net=len(t) - len(s))


def main():
    runs = {}
    sources = {}
    for f in sorted((OUT / "graded").glob("*.json")) + [
        OUT / n for n in ["u17d.json", "friday.json", "aimer_256x16_m5.json"]
    ]:
        if not f.is_file():
            continue
        d = load(f)
        try:
            stats = vector(d)
        except ValueError:
            print("pending", f.name, len(d["rows"]))
            continue
        runs[f.stem] = dict(backend=d["spec"]["backend"], source=sha(f), **stats)
        sources[f.stem] = d
    version = provenance()
    for name, result in sources.items():
        spec = result["spec"]
        if any(spec.get(k) != v for k, v in version.items()):
            raise ValueError(f"Incompatible evaluation settings in {name}")
        runs[name]["identity"] = spec
        if spec.get("backend") in ("live_h100", "live_m5"):
            e, c = spec.get("shape") or (256, 512)
            runs[name]["routed_weights"] = 3 * e * c * 2048 * 40
            runs[name]["router_weights"] = e * 2048 * 40
            runs[name]["vocabulary_weights"] = (
                2 * 2048 * (32768 if spec["small"] else 248320)
            )
            if name != "parent":
                anchor = load(OUT / "attested/aimer_256x16.receipt.json")["params"]
                runs[name]["equivalent_export_estimate"] = (
                    anchor
                    + (3 * (e * c - 4096) + e - 256) * 2048 * 40
                    + (0 if spec["small"] else (248320 - 32768) * 4096)
                )
    contrasts = []
    for before, after in [
        ("m5_base", "m5_shared"),
        ("m5_base", "m5_vocab"),
        ("m5_shared", "m5_shared_vocab"),
        ("m5_vocab", "m5_shared_vocab"),
        ("parent", "ple_off"),
        ("ple_off", "shared"),
        ("ple_off", "vocab"),
        ("shared", "shared_vocab"),
    ]:
        if before in runs and after in runs:
            contrasts.append(
                dict(
                    before=before,
                    after=after,
                    **compare(sources[before], sources[after]),
                )
            )
    for shape in ("256x16", "64x64", "32x128", "8x512"):
        e, c = shape.split("x")
        for ref in [
            "vocab",
            "full_vocab_" + shape,
            "random_" + shape,
            "reverse_" + shape,
            "shared_" + shape,
            "gram_" + shape,
        ]:
            key = "aimer_" + shape
            if key in runs and ref in runs:
                contrasts.append(
                    dict(before=ref, after=key, **compare(sources[ref], sources[key]))
                )
        for ref in ["expert_only_" + e, "channel_only_" + c]:
            key = "full_vocab_" + shape
            if ref in runs and key in runs:
                contrasts.append(
                    dict(before=ref, after=key, **compare(sources[ref], sources[key]))
                )
    for c in contrasts:
        a, b = (runs[c[t]] for t in ("before", "after"))
        c["trivia_shift"] = dict(Counter(b["trivia_buckets"]))
        for k, n in a["trivia_buckets"].items():
            c["trivia_shift"][k] = c["trivia_shift"].get(k, 0) - n
        if all("equivalent_export_estimate" in z for z in [a, b]):
            c["parameter_cost_estimate"] = (
                b["equivalent_export_estimate"] - a["equivalent_export_estimate"]
            )
    for c in contrasts:
        c["comparable_settings"] = all(
            runs[c["before"]]["identity"].get(k) == runs[c["after"]]["identity"].get(k)
            for k in [
                "batch",
                "backend",
                "configuration",
                "grader",
                "tokenizer",
                "runner",
            ]
        )
    parity = {}
    if "aimer_256x16_m5" in sources and "m5_base" in sources:
        cold = sources["aimer_256x16_m5"]
        live = sources["m5_base"]
        if any(cold["spec"][k] != v for k, v in live["spec"]["base"].items()):
            raise ValueError("checkpoint mismatch")
        if any(cold["spec"][k] != live["spec"][k] for k in ("runtime", "mlx")):
            raise ValueError("runtime mismatch")
        for key, r in live["rows"].items():
            q = cold["rows"][key]
            a, b = q["tokens"], r["tokens"]
            identical = a == b and q["stopped"] == r["stopped"]
            parity[key] = dict(
                same_input=q["remapped"] == r["remapped"],
                same_stream=identical,
                first_difference=None
                if identical
                else next(
                    (i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                    min(len(a), len(b)),
                ),
            )
    save(
        OUT / "scoreboard.json",
        dict(
            reviewer=sha(ROOT / "review.py"),
            protocol_review=sha(ROOT / "protocol_review.py"),
            cold_vs_batched_m5=parity,
            runs=runs,
            paired_semantics=contrasts,
        ),
    )
    for k, v in runs.items():
        print(k, v["probe"]["semantic"], v["trivia_buckets"], v["loops"], v["capped"])


if __name__ == "__main__":
    main()
