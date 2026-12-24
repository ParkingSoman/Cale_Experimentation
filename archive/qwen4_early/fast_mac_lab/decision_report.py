"""Build an offline table of measured interventions. No model execution."""

from pathlib import Path
import csv
import json
from html import escape

root = Path(__file__).resolve().parent / "out" / "decision_trace"


def read(name):
    return json.loads((root / (name + ".json")).read_text())


d = read("full")
n = read("neurons")
support = read("support")
direct = read("direct")
rows = read("dispatch_l03_shared")
seq = rows[-2]["ids"]
assert d["base"] == d["repeat"] == n["base"]
assert (
    len(seq) == len(rows[-1]["ids"])
    and sum(x != y for x, y in zip(seq, rows[-1]["ids"])) == 1
)
for r in rows[:-2]:
    prefix = r["ids"] + r["gen_ids"]
    assert seq[: len(prefix)] == prefix
assert len(n["tests"]) == 40 and len(support) == 8
ref = d["base"]["margin"]


def impact(r):
    return ref - r["margin"]


def token(s):
    return escape(str(s).replace("\n", "↵"))


def cell(r):
    delta = impact(r)
    color = "#178474" if delta >= 0 else "#bd6540"
    return f"""<td title="A minus B after removal {r["margin"]:.3f} · P(A) {r["pA"]:.2%}">
      <span class="val">{delta:+.2f}</span> <span class="bar"><i style="width:{min(abs(delta) * 7, 100):.2f}%;background:{color}"></i></span>
      <b>{token(r["top"])}</b></td>"""


summary = []
lines = []
for i in range(40):
    c = n["candidates"][i]
    t = next(x for x in n["tests"] if x["layer"] == i)
    branches = {
        "routed": d[f"moe_{i}"],
        "attention_or_memory": d[f"attn_{i}"],
        "neuron": t["neuron"],
        "random": t["random_neuron"],
    }
    rec = {**c, "unique_experts": d["distinct_experts"][i]}
    for name, r in branches.items():
        rec.update(
            {
                name + "_push_to_B": impact(r),
                name + "_top": r["top"],
                name + "_pA": r["pA"],
            }
        )
    summary.append(rec)
    label = "Attn" if i % 4 == 3 else "ΔNet"
    lines.append(f"""<tr><th>{i:02}</th><td>{label}</td>{cell(branches["routed"])}{cell(branches["attention_or_memory"])}
       <td>{c["expert"]} / {c["neuron"]}</td>{cell(t["neuron"])}<td>{c["random_neuron"]}</td>{cell(t["random_neuron"])}</tr>""")
with (root / "effects.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=summary[0])
    w.writeheader()
    w.writerows(summary)
dialog = ""
for i, r in enumerate(rows):
    question = r["ask"] or "Calculator returned 1073"
    if i == len(rows) - 1:
        question = "Alternative final turn · " + question
    dialog += f"<p><b>{escape(question)}</b></p><pre>{escape(r['text'])}</pre><small>{r['stop_reason']} · {r['n_gen']} tokens</small>"
smaller = ""
for key, r in support.items():
    smaller += f"""<tr><th>{key.replace("frequent", "Frequent ").replace("random", "Random ")}</th>
       <td>{r["route_fraction"]:.1%}</td><td>{token(r["decision"]["top"])}</td>
       <td>{token(r["control"]["top"])}</td><td>{r["executed"] or "Failed"}</td></tr>"""

panels = []


def bar(x, scale):
    color = "#ad513b" if x > 0 else "#1761a0"
    return f'<td><span class="val">{x:+.3f}</span>&nbsp; <span class="bar"><i style="width:{min(abs(x) / scale * 100, 100):.2f}%;background:{color}"></i></span></td>'


for key, v in direct.items():
    tag = {
        "decision": "Dispatch · 1,080",
        "control": "Control · 1,060",
        "calculator": "Calculator request",
        "product": "Tool result",
        "policy": "Policy",
        "loss": "Loss",
        "correction": "Correction",
    }[key]
    left, right = map(token, v["tokens"])
    table = ""
    maximum = max(
        abs(row[col])
        for row in v["layers"]
        for col in ("attention", "routed", "shared", "total")
    )
    for row in v["layers"]:
        i = row["layer"]
        table += (
            f"<tr><th>{i:02}</th><td>{'Attention' if i % 4 == 3 else 'DeltaNet'}</td>"
            + "".join(
                bar(row[col], maximum)
                for col in ("attention", "routed", "shared", "total")
            )
            + "</tr>"
        )
    neurons = "".join(
        f"<tr><th>{L:02}</th><td>{ex}</td><td>{j}</td>{bar(val, abs(v['largest'][0][3]))}</tr>"
        for L, ex, j, val in v["largest"]
    )
    panels.append(f"""<details {"open" if key == "decision" else ""}><summary>{tag} &nbsp; · &nbsp; {left} over {right} &nbsp; {v["actual"]:+.3f}</summary>
    <p>The first {v["count50"]:,} neurons by absolute contribution account for half of the absolute neuron scores. The top 100 account for {v["top100_share"]:.2%}. Positive scores favor <b style="color:#ad513b">{left}</b>, negative scores favor <b style="color:#1761a0">{right}</b>.</p>
    <p>Embedding {v["embedding"]:+.4f} &nbsp; · &nbsp; Embedding plus layer writes {v["projected"]:+.4f} &nbsp; · &nbsp; Final readout difference {v["readout_rounding"]:+.4f} &nbsp; · &nbsp; Recorded logit gap {v["actual"]:+.4f}. Separate neuron and head projections plus embedding give {v["raw_parts"]:+.4f} before rounding corrections.</p>
    <div class="grid"><section><table><thead><tr><th>Layer</th><th>Type</th><th>Memory / attn</th><th>Routed</th><th>Shared</th><th>Net</th></tr></thead>{table}</table></section>
    <section><table><thead><tr><th>Layer</th><th>Expert</th><th>Neuron</th><th>Direct score</th></tr></thead>{neurons}</table></section></div></details>""")
with (root / "direct_layers.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "left", "right", *direct["decision"]["layers"][0]])
    for key, v in direct.items():
        for rec in v["layers"]:
            w.writerow([key, *v["tokens"], *rec.values()])
page = f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Qwen4 • Dispatch decision</title>
<style>
body{{font:15px/1.55 -apple-system,BlinkMacSystemFont,sans-serif;margin:4vw auto;padding:0 3vw;color:#173340;max-width:1180px}}
h1{{font-size:clamp(27px,4vw,45px);letter-spacing:-1px;line-height:1.1}}h2{{margin-top:2rem}}
p,pre{{max-width:850px}}pre{{white-space:pre-wrap;background:#f1f5f5;padding:1rem}}
table{{font-size:13px;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}}
td,th{{text-align:left;padding:6px 5px;border-bottom:1px solid #dee7ea}}
thead th{{background:#173340;color:white;position:sticky;top:0;z-index:1}}
tr:hover{{background:#f3f7ef}}section{{overflow:auto;max-height:80vh}}
.bar{{display:inline-block;width:68px;background:#eff3f7;vertical-align:middle}}.bar i{{display:block;height:9px}}
.val{{display:inline-block;width:44px;text-align:right}}small,summary{{color:#126b60;font-weight:bold}}
details{{margin:2em 0}}summary{{cursor:pointer}}td b{{display:inline-block;max-width:88px;overflow:hidden;vertical-align:middle}}
.grid{{display:grid;gap:1.25rem;grid-template-columns:minmax(0,2fr) minmax(0,1fr)}}.grid .val{{width:55px}}.grid section{{max-height:470px}}@media(max-width:960px){{.grid{{display:block}}.grid section{{margin-bottom:1rem}}}}
</style><small>CALE &nbsp; / &nbsp; QWEN4-35B-A3B &nbsp; / &nbsp; ONE MULTI-TURN CASE</small>
<h1>Which parts moved the ferry decision?</h1>
<p>With 1,073 sensors the model chose red (A) under both minimums. At 1,060 that was correct. At 1,080 it should have switched to blue (B). This trace measures the error at 1,080. The correct calculator call ran before the discussion.</p>
<p>Local Apple M5, 4-bit backbone and 3-bit routed experts. PLE disabled with shared expert scaling in layers 0–3. Stage 1N was unavailable. Two intermediate generations reached their caps. No training or regression.</p>
<h2>Direct contributions on the unmodified run</h2>
<p>Open a turn to see the 40 layers and the 40 strongest individual neuron contributions. The final two decisions compare A against B. Earlier turns compare the generated first token against its closest competitor, which can reflect formatting. The score projects each write through the four final stream gates and normalization observed on that run. Earlier context enters through attention and recurrent memory. A direct contribution only measures what reaches this particular readout.</p>
<p>Net includes the rounded residual updates. Individual channel projections can differ slightly due to low precision. Scores of opposite signs cancel. Counts exclude attention and memory. IDs start at zero.</p>
{"".join(panels)}
<h2>Can fewer experts reproduce the behavior?</h2>
<p>{sum(d["distinct_experts"]):,} of 10,240 layer-specific experts fired during the {len(seq):,}-token replay. Each mask keeps a fixed number per layer using this very prompt or a seeded random ordering. Suppressed experts contribute zero without renormalizing. The decision replays the saved conversation. The calculator call is generated afresh.</p>
<section><table><thead><tr><th>Kept per layer</th><th>Original selections covered</th><th>1,080 · expect B</th><th>1,060 · expect A</th><th>Calculator</th></tr></thead>{smaller}</table></section>
<details><summary>Separate check · effect of each removal</summary>
<p>Each number shows how far the removal moved the model toward B over A, in logit units. <b style="color:#178474">Green favors B</b> relative to baseline. <b style="color:#bd6540">Orange favors A.</b> A shift greater than {ref:.2f} puts B ahead of A. The bold token is the actual first choice across the whole vocabulary. A switch to prose alone tells us little about the answer.</p>
<p>Each test removes one branch or one routed hidden channel wherever it appears in the full sequence. Rows are zero-based. The candidate has the highest activation RMS in that layer. The control is a random different channel in the same expert. Hover over a cell for the resulting margin and A probability. All effects include downstream rerouting and cannot be summed.</p>
<section><table><thead><tr><th>Layer</th><th>Type</th><th>Routed experts</th><th>Attention / memory</th><th>Expert / neuron</th><th>Single neuron</th><th>Control ID</th><th>Control effect</th></tr></thead>{"".join(lines)}</table></section>
</details><details><summary>Read the conversation and alternative last turn</summary>{dialog}</details>
</html>"""
(root / "index.html").write_text(page)
for col in ("routed", "attention_or_memory", "neuron", "random"):
    print(
        col,
        "changed",
        sum(r[col + "_top"] != "A" for r in summary),
        "to B",
        sum(r[col + "_top"] == "B" for r in summary),
    )
    print(
        [
            (
                r["layer"],
                r["expert"],
                r["neuron"],
                r[col + "_push_to_B"],
                r[col + "_top"],
            )
            for r in sorted(summary, key=lambda r: -abs(r[col + "_push_to_B"]))[:5]
        ]
    )
