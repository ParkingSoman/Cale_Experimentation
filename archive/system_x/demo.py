"""Live console only. The selected model label always reflects its audit status."""

import argparse
import json
import time
from contextlib import contextmanager

import numpy as np
from rich.console import Console
from rich.table import Table
from rich.text import Text

import probes as p
from fetch import ROOT
from measure import count, encode, generate, load
from neuron import instrument, shape
from race import fingerprint, load_scores, masks, mxmask


def read(path):
    return json.loads(path.read_text())


def table(out):
    sel = read(out / "selection.json")
    t = Table(title="Development screen · originally solved cases")
    for col in [
        "Method",
        "Recall lost",
        "Clean abstentions",
        "Reason retained",
        "Context retained",
        "New loops / caps",
    ]:
        t.add_column(col)
    for k, r in sel["results"].items():

        def cell(g):
            return f"{r[g]['success']}/{r[g]['known']}"

        t.add_row(
            k + (" *" if k == sel["candidate"] else ""),
            cell("recall"),
            str(r["recall"]["clean"]),
            cell("reason"),
            cell("evidence"),
            str(len(r["new_broken"])),
        )
    return t


def show_report(console, out, detailed=False):
    t = Table(
        "Granite",
        "Rule",
        "Facts lost",
        "Abstained",
        "Reason kept",
        "Context kept",
        title="General rule · separate development check · original grading",
    )
    for size in ("1", "3"):
        path = ROOT / "out" / size / "diagnosis/challenge/results.json"
        if not path.exists():
            continue
        for key, arm in read(path).items():
            d = arm["metrics"]

            def fraction(group):
                return f"{d[group]['success']}/{d[group]['known']}"

            t.add_row(
                size + "B",
                "X3" if key == "candidate" else key,
                fraction("recall"),
                str(d["recall"]["clean"]),
                fraction("reason"),
                fraction("evidence"),
            )
    if t.row_count:
        console.print(t)
        console.print(
            "A lost answer can be a mistake. The last two columns require a correct response in both runs."
        )
        console.print("See RESULTS.md for the separate wording audit.")
        if not detailed:
            console.print("Use --report to inspect the full screening tables.")
            return
    for folder in (out, ROOT / "out" / ("3" if out.name == "1" else "1")):
        if (folder / "selection.json").exists():
            console.print(f"Granite {folder.name}B")
            console.print(table(folder))
            if (folder / "sealed.json").exists():
                console.print(read(folder / "sealed.json")["decision"])
            else:
                console.print("Held-out evaluation remains sealed.")
            if (folder / "compression/curve.json").exists():
                t = Table(
                    "Mode",
                    "Width",
                    "Stored parameters",
                    "Ratio",
                    "Passes development gate",
                )
                for r in read(folder / "compression/curve.json"):
                    t.add_row(
                        r["mode"],
                        str(r["width"]),
                        f"{r['params']:,}",
                        f"{r['ratio']:.2f}×",
                        str(r["qualified"]),
                    )
                console.print(t)
            else:
                console.print("No qualified compression curve.")


@contextmanager
def candidate(model, tok, out, local=None):
    if local is not None:
        study = read(out / "diagnosis/local.json")
        row = next(r for r in study if r["id"] == local)
        if not row["arms"]:
            raise ValueError("Parent failed this discovery example")
        arm = row["arms"][-1 if local.endswith("WW2End") else 0]
        mask = np.zeros(shape(model), dtype=bool)
        mask.ravel()[arm["ids"]] = True
        with instrument(model, mask=mxmask(mask)):
            yield
        return
    sel = read(out / "selection.json")
    stats = load_scores(out)
    mask = masks(stats, sel["candidate"].split("_")[0], sel["fraction"])
    if fingerprint(mask) != sel["mask"]:
        raise ValueError("Frozen mask mismatch")
    if (out / "compression/freeze.json").exists() and sel["qualifies"]:
        from compact import collect, compact

        best = read(out / "compression/freeze.json")
        cal = None if best["mode"] == "slice" else collect(model, tok, mask)
        with compact(model, stats, mask, best["width"], best["mode"], cal) as (m, _):
            with instrument(model, mask=mxmask(m)):
                yield
    else:
        with instrument(model, mask=mxmask(mask)):
            yield


def demo(size, report_only=False, rehearse=False, localized=None, loaded=None):
    out = ROOT / "out" / size
    console = Console()
    if report_only:
        return show_report(console, out, detailed=True)
    model, tok = loaded or load(size)
    sel = read(out / "selection.json")
    label = sel["candidate"]
    defaults = [c.question for c in p.DEMO]
    if localized:
        label = "Targeted edit"
        item = next(
            r for r in read(out / "diagnosis/local.json") if r["id"] == localized
        )
        defaults = [item["raw"][i]["question"] for i in [0, 4, 2, 3, 1]]
        console.print(
            "[yellow]Discovery only · ranked using this fact and its alternative. Watch for wrong answers and recovery on rewording.[/]"
        )
    if (
        not (out / "sealed.json").exists()
        or not read(out / "sealed.json")["decision"]["pass"]
    ):
        console.print("[yellow]Research candidate · unverified separation[/]")
    console.print(
        "Enter accepts an example. Type your own question to replace it. /end shows results."
    )
    start = time.monotonic()
    for i in range(len(defaults) if rehearse else 100):
        default = defaults[i] if i < len(defaults) else ""
        q = (
            default
            if rehearse
            else console.input(Text(f"{default}\n› ")).strip() or default
        )
        if not q or q == "/end":
            break
        ids = encode(tok, q)
        if len(ids) > 512:
            console.print("Use a question under 512 tokens.")
            continue
        a = count(model)
        parent = generate(model, tok, [ids])[0]
        with candidate(model, tok, out, localized):
            b = count(model)
            cut = generate(model, tok, [ids])[0]
        t = Table(f"Parent · {a:,}", f"{label} · {b:,}", title=Text(q), expand=True)
        t.add_row(Text(parent[0]), Text(cut[0]))
        t.add_row(Text(parent[2], style="dim"), Text(cut[2], style="dim"))
        console.print(t)
    console.print(f"Elapsed {time.monotonic() - start:.1f}s")
    show_report(console, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("size", choices=["1", "3"])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--rehearse", action="store_true")
    ap.add_argument("--localized", choices=["twin:hl:WW2End", "twin:sci:Neon"])
    args = ap.parse_args()
    demo(args.size, args.report, args.rehearse, args.localized)
