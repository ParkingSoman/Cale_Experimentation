"""Pure-CPU fMRI Overlap Atlas & Interactive Offline Tasting Board Generator (`atlas_viewer.py`).

Reads all saved masks, build manifests, Micro-Jev results, specialist grades, and verbatim
generations from `smorgasbord_v1/` and outputs:
  - `atlas.json`       : Pairwise Jaccard overlap, 40L depth fingerprints, live expert counts
  - `SUMMARY.md`       : Clean plain-English + quantitative Markdown report
  - `smorgasbord.html` : Self-contained interactive offline Tasting Board!
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from . import SMORG_OUT
from .algebra import compute_overlap_atlas
from .eval_suites import CLEAN_JEV_TASKS, extract_final_reply, get_specialist_eval_suite, grade_specialist_row


def load_all_artifacts(out_dir: Path = SMORG_OUT) -> Dict[str, Any]:
    builds: Dict[str, Any] = {}
    for p in sorted((out_dir / "builds").glob("*.json")) if (out_dir / "builds").exists() else []:
        d = json.loads(p.read_text(encoding="utf-8"))
        builds[d["name"]] = d

    # Re-grade directly from raw `evals/*.json` with strict EOS + closed `</think>` audit!
    grades: Dict[str, Dict[str, Any]] = {}
    samples: Dict[str, Dict[str, List[Dict[str, str]]]] = {}
    for p in sorted((out_dir / "evals").glob("*.json")) if (out_dir / "evals").exists() else []:
        stem = p.stem
        if "__" not in stem:
            continue
        model_name, suite_name = stem.split("__", 1)
        rows = json.loads(p.read_text(encoding="utf-8"))
        samples.setdefault(model_name, {})[suite_name] = [
            {
                "id": str(r.get("id", "")),
                "prompt": str(r.get("prompt", ""))[:260],
                "reply": extract_final_reply(str(r.get("text", "")))[:900],
                "stop": str(r.get("stop_reason", "")),
            }
            for r in rows[:6]
        ]
        try:
            suite_items = {it["id"]: it for it in get_specialist_eval_suite(suite_name)}
        except ValueError:
            continue
        strict_pass = raw_pass = loops = closed = 0
        graded_items = []
        for r in rows:
            it = suite_items.get(r.get("id"))
            if it is None:
                continue
            g = grade_specialist_row(suite_name, it, r, strict=True)
            strict_pass += int(g["strict_passed"])
            raw_pass += int(g["raw_passed"])
            closed += int(g["closed_think"])
            loops += int(r.get("stop_reason") == "repeat_ngram_loop")
            graded_items.append({"id": r["id"], "stop_reason": r.get("stop_reason"), **g})
        n = len(graded_items)
        grades.setdefault(model_name, {})[suite_name] = {
            "passed": strict_pass,
            "raw_passed": raw_pass,
            "loops": loops,
            "closed_think": closed,
            "total": n,
            "pct": round(100.0 * strict_pass / max(n, 1), 1),
            "raw_pct": round(100.0 * raw_pass / max(n, 1), 1),
            "loop_pct": round(100.0 * loops / max(n, 1), 1),
            "items": graded_items,
        }

    # Load clean audited Micro-Jev tasks (`jev_chess` excluded from headline reports due to English cues)
    jev: Dict[str, Dict[str, Any]] = {}
    for p in sorted((out_dir / "jev").glob("*.json")) if (out_dir / "jev").exists() else []:
        stem = p.stem
        if "__" not in stem:
            continue
        model_name, task_name = stem.split("__", 1)
        if task_name not in CLEAN_JEV_TASKS or "chess" in model_name:
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        jev.setdefault(model_name, {})[task_name] = {
            "metrics": d["metrics"],
            "choices": d["choices"],
            "sample_preds": d.get("predictions", [])[:12],
        }

    # Load masks for fMRI overlap atlas
    masks: Dict[str, np.ndarray] = {}
    if (out_dir / "masks").exists():
        for p in sorted((out_dir / "masks").glob("mask_*.npy")):
            mname = p.stem.replace("mask_", "", 1)
            masks[mname] = np.load(p)
    atlas = compute_overlap_atlas(masks) if masks else {"names": [], "jaccard_pct": {}, "shared_pct": {}, "layer_profiles": {}, "expert_stats": {}}

    audit = {}
    if (out_dir / "audit.json").exists():
        audit = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))

    return dict(builds=builds, grades=grades, jev=jev, samples=samples, atlas=atlas, audit=audit)


def write_summary_md(data: Dict[str, Any], out_path: Path) -> None:
    lines: List[str] = [
        "# Accordion Smorgasbord — Strictly Audited Results",
        "",
        f"> **Audit Standards:** Zero-overlap audit `n_collisions = {data.get('audit', {}).get('n_collisions', 'N/A')}` across "
        f"`{data.get('audit', {}).get('n_donor_banks', 'N/A')}` donor banks and "
        f"`{data.get('audit', {}).get('n_eval_items', 'N/A')}` held-out eval items. "
        "All generative scores below require **strict `eos` + closed `</think>`** (unclosed loops fail). "
        "`jev_chess` is excluded from Micro-Jev tables because its prompts contained English commentary cues.",
        "",
        "## 1. Specialist & Accordion Eval Matrix (Strict `eos` + Closed `</think>`)",
        "",
    ]
    all_suites = sorted({s for m in data["grades"].values() for s in m.keys()})
    if all_suites:
        hdr = "| Model | Params | Keep% | Fit | " + " | ".join(all_suites) + " |"
        sep = "|---|---:|---:|---|" + "|".join(["---:"] * len(all_suites)) + "|"
        lines.extend([hdr, sep])
        for mname in sorted(data["grades"].keys()):
            b = data["builds"].get(mname, {})
            params = "35.0B" if mname == "parent" else f"{b.get('total_B', '?')}B"
            kp = "100%" if mname == "parent" else f"{b.get('keep_pct', '?')}%"
            fm = "teacher" if mname == "parent" else str(b.get("fit_mode", "?"))
            cells = []
            for s in all_suites:
                g = data["grades"][mname].get(s)
                cells.append(f"{g['passed']}/{g['total']} ({g['pct']}%)" if g else "—")
            lines.append(f"| `{mname}` | {params} | {kp} | `{fm}` | " + " | ".join(cells) + " |")
        lines.append("")

    all_jev = sorted({t for m in data["jev"].values() for t in m.keys()})
    if all_jev:
        lines.extend(["## 2. 99.5%-Deleted Micro-Jev Typed-Decision Results", ""])
        hdr = "| Model | Keep% | Fit | " + " | ".join(all_jev) + " |"
        sep = "|---|---:|---|" + "|".join(["---:"] * len(all_jev)) + "|"
        lines.extend([hdr, sep])
        for mname in sorted(data["jev"].keys()):
            b = data["builds"].get(mname, {})
            kp = "100%" if mname == "parent" else f"{b.get('keep_pct', '?')}%"
            fm = "teacher" if mname == "parent" else str(b.get("fit_mode", "?"))
            cells = []
            for t in all_jev:
                j = data["jev"][mname].get(t)
                if j:
                    mt = j["metrics"]
                    au = f" / AUC {mt['auroc']:.2f}" if mt.get("auroc") is not None else ""
                    cal = f" (cal {mt['cal_accuracy']*100:.1f}%)" if mt.get("cal_accuracy") else ""
                    cells.append(f"**{mt['accuracy']*100:.1f}%**{cal}{au} ({mt.get('single_p50_ms', '?')}ms)")
                else:
                    cells.append("—")
            lines.append(f"| `{mname}` | {kp} | `{fm}` | " + " | ".join(cells) + " |")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_interactive_html(data: Dict[str, Any], out_path: Path) -> None:
    payload_json = json.dumps(data).replace("</", "<\\/")
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Accordion Smorgasbord — Programmable Capability Extraction</title>
<style>
  :root {{ --bg:#0b0f17; --card:#131a26; --border:#243045; --fg:#e8eef9; --muted:#8fa3bf; --acc:#5eead4; --acc2:#f59e0b; --acc3:#a78bfa; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif; background:var(--bg); color:var(--fg); line-height:1.45; }}
  header {{ padding:24px 32px; border-bottom:1px solid var(--border); background:linear-gradient(120deg,#111827,#0f172a 60%,#1e1b4b); }}
  h1 {{ margin:0 0 6px; font-size:26px; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:14px; }}
  .tabs {{ display:flex; gap:8px; padding:14px 32px; border-bottom:1px solid var(--border); flex-wrap:wrap; background:#0e1420; position:sticky; top:0; z-index:10; }}
  .tab {{ padding:8px 14px; border-radius:8px; border:1px solid var(--border); background:var(--card); color:var(--muted); cursor:pointer; font-size:13px; font-weight:600; }}
  .tab.active {{ color:#0b0f17; background:var(--acc); border-color:var(--acc); }}
  main {{ padding:24px 32px; max-width:1440px; margin:0 auto; }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:18px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; position:sticky; top:0; background:var(--card); }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; background:#1e293b; color:var(--acc); }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:16px; }}
  pre {{ background:#090d14; padding:12px; border-radius:8px; overflow-x:auto; white-space:pre-wrap; font-size:12px; border:1px solid var(--border); max-height:320px; }}
  select, input[type=range] {{ background:#0b1220; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; }}
  .bar-wrap {{ width:100%; background:#090d14; height:10px; border-radius:6px; overflow:hidden; margin-top:4px; }}
  .bar {{ height:100%; background:linear-gradient(90deg,var(--acc),var(--acc3)); }}
  .heat {{ text-align:center; font-weight:600; border-radius:4px; }}
</style>
</head>
<body>
<header>
  <h1>Accordion Smorgasbord — One 35B Parent, Infinite Programmable Models</h1>
  <div class="sub">Zero gradient training &middot; Downstream pullback neuron selection &middot; 100% &rarr; 12.5% (6B) &rarr; 1% &rarr; 0.5% (99.5% deleted Micro-Jev) &rarr; 0% bare backbone</div>
</header>
<div class="tabs">
  <button class="tab active" onclick="showTab('matrix',this)">Specialist Matrix</button>
  <button class="tab" onclick="showTab('jev',this)">99.5%-Cut Micro-Jev</button>
  <button class="tab" onclick="showTab('samples',this)">Side-by-Side Verbatim Samples</button>
  <button class="tab" onclick="showTab('atlas',this)">fMRI Neuron Overlap Atlas</button>
</div>
<main>
  <section id="tab-matrix" class="panel active"><div class="card" id="matrix-box"></div></section>
  <section id="tab-jev" class="panel"><div class="card" id="jev-box"></div><div class="card" id="jev-detail"></div></section>
  <section id="tab-samples" class="panel">
    <div class="card">
      <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin-bottom:14px;">
        <label>Suite: <select id="sel-suite" onchange="renderSamples()"></select></label>
        <label>Model A: <select id="sel-ma" onchange="renderSamples()"></select></label>
        <label>Model B: <select id="sel-mb" onchange="renderSamples()"></select></label>
      </div>
      <div id="samples-box"></div>
    </div>
  </section>
  <section id="tab-atlas" class="panel"><div class="card" id="atlas-box"></div></section>
</main>
<script>
const DATA = {payload_json};
function esc(s){{return String(s??'').replace(/[&<>]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[c]));}}
function showTab(id, btn){{
  document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
  document.getElementById('tab-'+id).classList.add('active');
  btn.classList.add('active');
}}
function renderMatrix(){{
  const suites = [...new Set(Object.values(DATA.grades).flatMap(o=>Object.keys(o)))].sort();
  const models = Object.keys(DATA.grades).sort();
  let h = '<h2>Specialist & Accordion Scores</h2><div style="overflow-x:auto"><table><thead><tr><th>Model</th><th class="num">Params</th><th class="num">Keep %</th><th>Fit</th>';
  suites.forEach(s=>h+='<th class="num">'+esc(s)+'</th>');
  h+='</tr></thead><tbody>';
  models.forEach(m=>{{
    const b = DATA.builds[m]||{{}};
    const params = m==='parent' ? '35.0B' : (b.total_B?b.total_B+'B':'—');
    const kp = m==='parent' ? '100%' : (b.keep_pct!=null?b.keep_pct+'%':'—');
    const fm = m==='parent' ? 'teacher' : (b.fit_mode||'—');
    h+=`<tr><td><b>${{esc(m)}}</b></td><td class="num">${{params}}</td><td class="num">${{kp}}</td><td><span class="pill">${{esc(fm)}}</span></td>`;
    suites.forEach(s=>{{
      const g = DATA.grades[m][s];
      if(!g){{ h+='<td class="num" style="color:var(--muted)">—</td>'; return; }}
      const bg = `rgba(94,234,212,${{(g.pct/100)*0.32}})`;
      h+=`<td class="num" style="background:${{bg}}"><b>${{g.passed}}/${{g.total}}</b> <span style="color:var(--muted)">(${{g.pct}}%)</span></td>`;
    }});
    h+='</tr>';
  }});
  h+='</tbody></table></div>';
  document.getElementById('matrix-box').innerHTML = h;
}}
function renderJev(){{
  const tasks = [...new Set(Object.values(DATA.jev).flatMap(o=>Object.keys(o)))].sort();
  const models = Object.keys(DATA.jev).sort();
  let h = '<h2>Single-Pass System-1 Typed Decisions (0 Decode Tokens)</h2><div style="overflow-x:auto"><table><thead><tr><th>Model</th><th class="num">Keep %</th><th>Fit</th>';
  tasks.forEach(t=>h+='<th class="num">'+esc(t)+'</th>');
  h+='</tr></thead><tbody>';
  models.forEach(m=>{{
    const b = DATA.builds[m]||{{}};
    const kp = m==='parent' ? '100%' : (b.keep_pct!=null?b.keep_pct+'%':'—');
    const fm = m==='parent' ? 'teacher' : (b.fit_mode||'—');
    h+=`<tr><td><b>${{esc(m)}}</b></td><td class="num">${{kp}}</td><td><span class="pill">${{esc(fm)}}</span></td>`;
    tasks.forEach(t=>{{
      const j = DATA.jev[m][t];
      if(!j){{ h+='<td class="num" style="color:var(--muted)">—</td>'; return; }}
      const mt = j.metrics;
      const pct = (mt.accuracy*100).toFixed(1);
      const bg = `rgba(167,139,250,${{mt.accuracy*0.35}})`;
      const auc = mt.auroc!=null ? ` · AUC ${{mt.auroc.toFixed(2)}}` : '';
      h+=`<td class="num" style="background:${{bg}}"><b>${{pct}}%</b>${{auc}}<br><span style="font-size:11px;color:var(--muted)">Brier ${{mt.brier}} · ${{mt.single_p50_ms||'?'}}ms</span></td>`;
    }});
    h+='</tr>';
  }});
  h+='</tbody></table></div>';
  document.getElementById('jev-box').innerHTML = h;
  // Show sample calibrated probabilities from the first 0.5% Jev model
  const sampleM = models.find(m=>m.includes('0p5')||m.includes('jev')) || models[0];
  if(sampleM){{
    let d = `<h3>Calibrated Sample Decisions (${{esc(sampleM)}})</h3><div class="grid2">`;
    Object.entries(DATA.jev[sampleM]).forEach(([t, obj])=>{{
      d+=`<div class="card"><b>${{esc(t)}}</b>`;
      (obj.sample_preds||[]).slice(0,5).forEach(pr=>{{
        const topP = Math.max(...Object.values(pr.probs));
        const col = pr.correct ? '#5eead4' : '#fb7185';
        d+=`<div style="margin-top:8px;font-size:12px;"><code>${{esc(pr.raw.slice(0,95))}}</code><br><span style="color:${{col}}">Pred: <b>${{esc(pr.pred)}}</b> (${{(topP*100).toFixed(1)}}%)</span> · Gold: ${{esc(pr.gold)}}<div class="bar-wrap"><div class="bar" style="width:${{(topP*100).toFixed(1)}}%"></div></div></div>`;
      }});
      d+='</div>';
    }});
    d+='</div>';
    document.getElementById('jev-detail').innerHTML = d;
  }}
}}
function initSamples(){{
  const suites = [...new Set(Object.values(DATA.samples).flatMap(o=>Object.keys(o)))].sort();
  const models = Object.keys(DATA.samples).sort();
  const ss = document.getElementById('sel-suite');
  const ma = document.getElementById('sel-ma');
  const mb = document.getElementById('sel-mb');
  suites.forEach(s=>ss.add(new Option(s,s)));
  models.forEach(m=>{{ ma.add(new Option(m,m)); mb.add(new Option(m,m)); }});
  if(models.length>1) mb.selectedIndex = 1;
  renderSamples();
}}
function renderSamples(){{
  const s = document.getElementById('sel-suite').value;
  const a = document.getElementById('sel-ma').value;
  const b = document.getElementById('sel-mb').value;
  const ra = (DATA.samples[a]||{{}})[s]||[];
  const rb = (DATA.samples[b]||{{}})[s]||[];
  const mapB = Object.fromEntries(rb.map(x=>[x.id,x]));
  let h = '';
  ra.forEach(it=>{{
    const ob = mapB[it.id]||{{reply:'(not evaluated)',stop:''}};
    h+=`<div class="card"><div style="font-size:12px;color:var(--muted);margin-bottom:8px;"><b>${{esc(it.id)}}</b> — ${{esc(it.prompt)}}</div><div class="grid2"><div><b>${{esc(a)}}</b> (${{esc(it.stop)}})<pre>${{esc(it.reply)}}</pre></div><div><b>${{esc(b)}}</b> (${{esc(ob.stop)}})<pre>${{esc(ob.reply)}}</pre></div></div></div>`;
  }});
  document.getElementById('samples-box').innerHTML = h || '<p style="color:var(--muted)">No overlapping transcripts for that model/suite pair.</p>';
}}
function renderAtlas(){{
  const names = (DATA.atlas&&DATA.atlas.names)||[];
  if(!names.length){{ document.getElementById('atlas-box').innerHTML='<p>No masks yet.</p>'; return; }}
  let h = '<h2>fMRI Cross-Capability Neuron Overlap (Jaccard %)</h2><div style="overflow-x:auto"><table><thead><tr><th>Mask</th><th class="num">Keep %</th><th class="num">Live Exp/L</th>';
  names.forEach(n=>h+='<th class="num" style="font-size:11px">'+esc(n)+'</th>');
  h+='</tr></thead><tbody>';
  names.forEach(a=>{{
    const st = DATA.atlas.expert_stats[a];
    h+=`<tr><td><b>${{esc(a)}}</b></td><td class="num">${{st.kept_pct}}%</td><td class="num">${{st.mean_live_experts}}</td>`;
    names.forEach(b=>{{
      const v = DATA.atlas.jaccard_pct[a][b];
      const bg = `rgba(245,158,11,${{Math.min(1,v/100)*0.45}})`;
      h+=`<td class="num heat" style="background:${{bg}}">${{v.toFixed(1)}}</td>`;
    }});
    h+='</tr>';
  }});
  h+='</tbody></table></div>';
  document.getElementById('atlas-box').innerHTML = h;
}}
renderMatrix(); renderJev(); initSamples(); renderAtlas();
</script>
</body></html>"""
    out_path.write_text(page, encoding="utf-8")


def build_atlas_and_report(out_dir: Path = SMORG_OUT) -> Path:
    data = load_all_artifacts(out_dir)
    (out_dir / "atlas.json").write_text(json.dumps(data["atlas"], indent=2), encoding="utf-8")
    write_summary_md(data, out_dir / "SUMMARY.md")
    html_p = out_dir / "smorgasbord.html"
    write_interactive_html(data, html_p)
    print(f"[Atlas] Wrote {out_dir / 'SUMMARY.md'} and {html_p}", flush=True)
    return html_p


if __name__ == "__main__":
    build_atlas_and_report()
