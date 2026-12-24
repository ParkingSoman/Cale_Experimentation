#!/usr/bin/env python3
"""
Interactive HTML Shape Viewer for Residual-Stream Coiled-Manifold Observatory
=============================================================================
Zero external CDN dependencies — generates a self-contained interactive HTML report
with a 3D drag-to-rotate Geodesic Isomap coil viewer, layer-by-layer Intrinsic vs.
Extrinsic Dimension curves, Curved vs. Flat Normal-Bundle separation, Single-Trajectory
Frenet Curvature/Torsion plots, Entity Shockwave & Reflex Clash timelines, and the
PLE=ON Pure-Lookup Calibration Ruler.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Residual-Stream Coiled-Manifold Observatory — Qwen4-35B-A3B</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #171a23;
    --border: #272c3c;
    --text: #e8ecf4;
    --muted: #93a0b8;
    --arith: #38bdf8;
    --ob: #34d399;
    --triv: #f97316;
    --inst: #f43f5e;
    --spat: #a78bfa;
    --py: #22d3ee;
    --clash: #fbbf24;
    --gold: #fde047;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }
  .wrap { max-width: 1320px; margin: 0 auto; }
  h1 { font-size: 26px; margin: 0 0 6px 0; font-weight: 700; }
  h2 { font-size: 18px; margin: 0 0 10px 0; font-weight: 650; color: #f8fafc; }
  p.sub { color: var(--muted); margin: 0 0 20px 0; font-size: 14px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 18px; margin-bottom: 18px; }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 18px;
  }
  .full { grid-column: 1 / -1; }
  .kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .kpi .lbl { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .val { font-size: 22px; font-weight: 700; margin-top: 4px; }
  .kpi .hint { font-size: 12px; color: var(--muted); margin-top: 3px; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 10px; font-size: 13px; }
  select, button {
    background: #1f2433; color: var(--text); border: 1px solid #353d54;
    border-radius: 8px; padding: 6px 10px; font-size: 13px; cursor: pointer;
  }
  button.active { background: #2563eb; border-color: #3b82f6; }
  .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--muted); margin-top: 8px; }
  .leg-item { display: inline-flex; align-items: center; gap: 6px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  canvas { width: 100%; border-radius: 10px; background: #0c0e14; display: block; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .note { font-size: 12.5px; color: var(--muted); margin-top: 8px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Residual-Stream Coiled-Manifold Observatory</h1>
  <p class="sub" id="subtitle">Loading observatory data...</p>

  <div class="kpi-row" id="kpis"></div>

  <div class="grid">
    <div class="card">
      <h2>1. Intrinsic vs. Extrinsic Dimension Across Depth (L=0..R)</h2>
      <div class="controls">
        <label>Token Position:
          <select id="idPosSel">
            <option value="by_family_last">Final Answer Token (t_last)</option>
            <option value="by_family_ent">Entity / Anchor Token (t_ent)</option>
          </select>
        </label>
        <label>Metric:
          <select id="idMetSel">
            <option value="id_local_pr">Local Tangent Dim (Grid-Safe PR)</option>
            <option value="id_local_d90">Local Tangent Dim (Grid-Safe d90)</option>
            <option value="id_twonn">Intrinsic Dim (TwoNN)</option>
            <option value="id_lb10">Intrinsic Dim (Levina-Bickel k=10)</option>
            <option value="ed_90">Extrinsic Flat Dim (ED_90)</option>
            <option value="ed_pr">Extrinsic Flat Dim (ED_PR)</option>
          </select>
        </label>
      </div>
      <canvas id="cId" height="290"></canvas>
      <div class="legend" id="legId"></div>
      <div class="note">Compare low intrinsic dimension (~5–20D human scale) against high ambient linear ED_90: a big gap means the manifold is tightly coiled.</div>
    </div>

    <div class="card">
      <h2>2. 3D Unrolled Geodesic Manifold — Matched 1900..1963 Triad</h2>
      <div class="controls">
        <label>Layer: <select id="triLayerSel"></select></label>
        <span style="color:var(--muted)">Drag to rotate 3D coil</span>
      </div>
      <canvas id="c3d" height="290" style="cursor:grab"></canvas>
      <div class="legend">
        <span class="leg-item"><span class="dot" style="background:var(--arith)"></span>Arithmetic (1900..1963)</span>
        <span class="leg-item"><span class="dot" style="background:var(--ob)"></span>Open-Book (1900..1963)</span>
        <span class="leg-item"><span class="dot" style="background:var(--triv)"></span>Memorized History (1900..1963)</span>
        <span class="leg-item"><span class="dot" style="background:var(--gold)"></span>1945 Markers</span>
      </div>
      <div class="note" id="triStats"></div>
    </div>

    <div class="card">
      <h2>3. Curved Local-Chart vs. Flat Subspace Normal-Bundle AUROC</h2>
      <div class="controls">
        <label>Position:
          <select id="cvfPosSel">
            <option value="last_pos">Final Token (t_last)</option>
            <option value="ent_pos">Entity Token (t_ent)</option>
          </select>
        </label>
        <label>Layer: <select id="cvfLayerSel"></select></label>
        <label>Target vs Held-Out Reasoning:
          <select id="cvfTgtSel">
            <option value="trivia_year_cloud">Memorized Years (1900..1963)</option>
            <option value="pure_instinct_reflex">Pure Instinct Reflex</option>
            <option value="ent_trivia">Entity Trivia</option>
            <option value="reflex_clash">Reflex Override Clash</option>
          </select>
        </label>
      </div>
      <canvas id="cCvf" height="280"></canvas>
      <div class="legend">
        <span class="leg-item"><span class="dot" style="background:#38bdf8"></span>Curved Local d-D Chart (solid)</span>
        <span class="leg-item"><span class="dot" style="background:#94a3b8"></span>Flat Global d-D Subspace (dashed)</span>
      </div>
      <div class="note">If Curved AUROC rises sharply above Flat AUROC at d=4..16, coiling is what flat linear cuts missed.</div>
    </div>

    <div class="card">
      <h2>4. Zero-Text Single-Trajectory Shape (Curvature / Torsion / Osc Dim)</h2>
      <div class="controls">
        <label>Position:
          <select id="frPosSel">
            <option value="last_pos">Final Token (t_last)</option>
            <option value="ent_pos">Entity Token (t_ent)</option>
          </select>
        </label>
        <label>Invariant:
          <select id="frMetSel">
            <option value="curvature_by_layer">Turning Angle / Curvature (deg)</option>
            <option value="torsion_by_layer">Osculating Plane Twist / Torsion (deg)</option>
            <option value="osc_dim_by_layer">Local Osculating Dimension (w=5)</option>
            <option value="speed_by_layer">Layer Step Speed ||dh||</option>
            <option value="hc_cos_by_layer">4-Stream Unordered Coherence (cos)</option>
          </select>
        </label>
      </div>
      <canvas id="cFr" height="280"></canvas>
      <div class="legend" id="legFr"></div>
      <div class="note">100% zero-text, zero-label geometry computed on each individual trajectory independently.</div>
    </div>

    <div class="card">
      <h2>5. Entity Shockwave (Always-On Frame Subtracted) &amp; PLE Lookup Ruler</h2>
      <canvas id="cShock" height="270"></canvas>
      <div class="legend">
        <span class="leg-item"><span class="dot" style="background:var(--triv)"></span>Entity Shockwave Rel Norm (t_ent)</span>
        <span class="leg-item"><span class="dot" style="background:var(--inst)"></span>Entity Shockwave Rel Norm (t_last)</span>
        <span class="leg-item"><span class="dot" style="background:var(--clash)"></span>Reflex Clash - Congruent Divergence</span>
        <span class="leg-item"><span class="dot" style="background:#38bdf8"></span>cos(PLE Lookup Ruler, Surviving Shockwave)</span>
      </div>
      <div class="note" id="shockNote"></div>
    </div>

    <div class="card">
      <h2>6. Family Accuracy, Coiling Ratio &amp; Year-Order Geodesic Continuity</h2>
      <div style="max-height:310px; overflow:auto;">
        <table id="famTable"></table>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;

const COLORS = {
  arith_year_coil: "#38bdf8",
  openbook_year_coil: "#34d399",
  trivia_year_cloud: "#f97316",
  spatial_grid: "#a78bfa",
  python_trace: "#22d3ee",
  pure_instinct_reflex: "#f43f5e",
  reflex_clash: "#fbbf24",
  ent_trivia: "#fb923c",
  ent_fict_twin: "#60a5fa",
  ALL_REASONING: "#38bdf8",
  ALL_INSTINCT_TRIVIA: "#f43f5e",
};

function setupCanvas(id) {
  const c = document.getElementById(id);
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth || 560;
  const h = parseInt(c.getAttribute("height"), 10) || 280;
  c.width = w * dpr;
  c.height = h * dpr;
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { c, ctx, w, h };
}

function drawLineChart(canvasId, xs, seriesList, yLabel, yMinFixed=null, yMaxFixed=null) {
  const { ctx, w, h } = setupCanvas(canvasId);
  const pad = { l: 48, r: 16, t: 16, b: 30 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  let ymin = yMinFixed !== null ? yMinFixed : Infinity;
  let ymax = yMaxFixed !== null ? yMaxFixed : -Infinity;
  for (const s of seriesList) {
    for (const v of s.ys) {
      if (v === null || v === undefined || Number.isNaN(v)) continue;
      if (yMinFixed === null) ymin = Math.min(ymin, v);
      if (yMaxFixed === null) ymax = Math.max(ymax, v);
    }
  }
  if (!Number.isFinite(ymin) || !Number.isFinite(ymax) || ymax <= ymin) { ymin = 0; ymax = 1; }
  const margin = (ymax - ymin) * 0.08;
  if (yMinFixed === null) ymin = Math.max(0, ymin - margin);
  if (yMaxFixed === null) ymax = ymax + margin;

  // Grid
  ctx.strokeStyle = "#232838"; ctx.lineWidth = 1;
  ctx.fillStyle = "#8a96ad"; ctx.font = "11px sans-serif";
  for (let i = 0; i <= 4; i++) {
    const t = i / 4;
    const y = pad.t + ph * (1 - t);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    const val = ymin + t * (ymax - ymin);
    ctx.fillText(val.toFixed(val >= 10 ? 1 : 2), 6, y + 4);
  }
  const nX = Math.max(1, xs.length - 1);
  const xStep = Math.max(1, Math.floor(xs.length / 8));
  for (let i = 0; i < xs.length; i += xStep) {
    const x = pad.l + (i / nX) * pw;
    ctx.fillText(String(xs[i]), x - 6, h - 8);
  }

  for (const s of seriesList) {
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2.1;
    if (s.dashed) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < s.ys.length; i++) {
      const v = s.ys[i];
      if (v === null || v === undefined || Number.isNaN(v)) continue;
      const x = pad.l + (i / Math.max(1, s.ys.length - 1)) * pw;
      const y = pad.t + ph * (1 - (v - ymin) / (ymax - ymin));
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }
}

// Header & KPIs
document.getElementById("subtitle").textContent =
  `Phase: ${DATA.phase} | ${DATA.n_prompts} prompts | R=${DATA.R} layers, D=${DATA.D} | Elapsed ${DATA.elapsed_s}s | Peak VRAM ${DATA.peak_vram_gib || 0} GiB | det=${DATA.det_err ?? DATA.smoke_det_err}`;

const aLast = DATA.analyzer_a_intrinsic_and_coiling.by_family_last;
const midL = Math.floor((DATA.R + 1) / 2);
const rIdMid = aLast.ALL_REASONING ? aLast.ALL_REASONING.id_local_pr[midL] : 0;
const rEdMid = aLast.ALL_REASONING ? aLast.ALL_REASONING.ed_90[midL] : 0;
const tIdMid = aLast.ALL_INSTINCT_TRIVIA ? aLast.ALL_INSTINCT_TRIVIA.id_local_pr[midL] : 0;
const arithCoil = aLast.arith_year_coil ? aLast.arith_year_coil.coil_ratio.slice(-1)[0] : 1;
const trivCoil = aLast.trivia_year_cloud ? aLast.trivia_year_cloud.coil_ratio.slice(-1)[0] : 1;
const hx = DATA.synthetic_helix_check || {};

const kpiList = [
  { lbl: "Reasoning Local Tangent ID (L_mid)", val: `${rIdMid}D`, hint: `Flat ED_90 = ${rEdMid}D (Coiled!)` },
  { lbl: "Instinct/Trivia Local ID (L_mid)", val: `${tIdMid}D`, hint: `Compared vs Reasoning ${rIdMid}D` },
  { lbl: "Year-Triad Coiling (L_fin)", val: `Arith ${arithCoil}×`, hint: `Trivia Years ${trivCoil}×` },
  { lbl: "Synthetic 1D Helix Unit Test", val: hx.PASS ? "PASS" : "N/A", hint: hx.PASS ? `LocPR=${hx.helix_id_local_pr_grid} TwoNN=${hx.helix_id_twonn_rand} vs ED90=${hx.helix_ed_90}` : "" },
];
document.getElementById("kpis").innerHTML = kpiList.map(k =>
  `<div class="kpi"><div class="lbl">${k.lbl}</div><div class="val">${k.val}</div><div class="hint">${k.hint}</div></div>`
).join("");

// Chart 1: Intrinsic vs Extrinsic Dim
const idFams = ["arith_year_coil", "openbook_year_coil", "trivia_year_cloud", "spatial_grid", "python_trace", "pure_instinct_reflex"];
document.getElementById("legId").innerHTML = idFams.map(f =>
  `<span class="leg-item"><span class="dot" style="background:${COLORS[f]}"></span>${f}</span>`
).join("");
function renderIdChart() {
  const pos = document.getElementById("idPosSel").value;
  const met = document.getElementById("idMetSel").value;
  const src = DATA.analyzer_a_intrinsic_and_coiling[pos] || {};
  const xs = DATA.analyzer_a_intrinsic_and_coiling.layers.map(l => "L" + l);
  const series = idFams.filter(f => src[f]).map(f => ({ name: f, color: COLORS[f], ys: src[f][met] }));
  drawLineChart("cId", xs, series, met);
}
document.getElementById("idPosSel").onchange = renderIdChart;
document.getElementById("idMetSel").onchange = renderIdChart;
renderIdChart();

// Chart 2: Interactive 3D Geodesic Isomap Viewer
const triMap = DATA.analyzer_a_intrinsic_and_coiling.year_triad_3d || {};
const triSel = document.getElementById("triLayerSel");
Object.keys(triMap).forEach(k => { const o = document.createElement("option"); o.value = k; o.textContent = k; triSel.appendChild(o); });
if (triSel.options.length > 0) triSel.selectedIndex = triSel.options.length - 1;
let rotY = 0.6, rotX = 0.35, dragging = false, lx = 0, ly = 0;

function render3D() {
  const { c, ctx, w, h } = setupCanvas("c3d");
  const entry = triMap[triSel.value];
  if (!entry || !entry.coords || !entry.coords.length) return;
  document.getElementById("triStats").textContent =
    `${triSel.value}: Joint Coiling Ratio = ${entry.coil_ratio}× | Isomap PR = ${entry.iso_pr} | Diffusion Map PR = ${entry.diff_pr}`;

  const pts = entry.coords;
  let maxR = 1e-6;
  for (const p of pts) maxR = Math.max(maxR, Math.hypot(p[0], p[1], p[2]));
  const scale = Math.min(w, h) * 0.38 / maxR;
  const cy = Math.cos(rotY), sy = Math.sin(rotY), cx = Math.cos(rotX), sx = Math.sin(rotX);

  const proj = pts.map((p, i) => {
    const x1 = p[0] * cy - p[2] * sy;
    const z1 = p[0] * sy + p[2] * cy;
    const y2 = p[1] * cx - z1 * sx;
    const z2 = p[1] * sx + z1 * cx;
    const persp = 1 / (1 + 0.12 * (z2 / maxR));
    return { x: w / 2 + x1 * scale * persp, y: h / 2 - y2 * scale * persp, z: z2, m: entry.meta[i], i };
  });

  // Connect consecutive years for Arith and OpenBook to visually reveal the 1D coil!
  for (const fam of ["arith_year_coil", "openbook_year_coil"]) {
    const fpts = proj.filter(p => p.m.family === fam).sort((a, b) => a.m.year - b.m.year);
    if (fpts.length > 1) {
      ctx.strokeStyle = COLORS[fam] + "66";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      fpts.forEach((p, idx) => idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
      ctx.stroke();
    }
  }

  proj.sort((a, b) => a.z - b.z);
  for (const p of proj) {
    const is1945 = p.m.family === "marker_1945" || p.m.year === 1945;
    ctx.fillStyle = p.m.family === "marker_1945" ? "#fde047" : (COLORS[p.m.family] || "#fff");
    const r = p.m.family === "marker_1945" ? 6.5 : (p.m.year === 1945 ? 5.0 : 3.4);
    ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI * 2); ctx.fill();
    if (is1945) {
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.2; ctx.stroke();
    }
  }
}
const c3dEl = document.getElementById("c3d");
c3dEl.onmousedown = e => { dragging = true; lx = e.clientX; ly = e.clientY; c3dEl.style.cursor = "grabbing"; };
window.onmouseup = () => { dragging = false; c3dEl.style.cursor = "grab"; };
window.onmousemove = e => {
  if (!dragging) return;
  rotY += (e.clientX - lx) * 0.01;
  rotX = Math.max(-1.4, Math.min(1.4, rotX + (e.clientY - ly) * 0.01));
  lx = e.clientX; ly = e.clientY;
  render3D();
};
triSel.onchange = render3D;
render3D();

// Chart 3: Curved vs Flat Normal-Bundle AUROC
const cvfLayers = DATA.analyzer_b_curved_vs_flat_normal.milestone_layers || [];
const cvfLSel = document.getElementById("cvfLayerSel");
cvfLayers.forEach(l => { const o = document.createElement("option"); o.value = "L" + l; o.textContent = "L" + l; cvfLSel.appendChild(o); });
if (cvfLSel.options.length > 0) cvfLSel.selectedIndex = Math.floor(cvfLSel.options.length / 2);

function renderCvf() {
  const pos = document.getElementById("cvfPosSel").value;
  const lt = cvfLSel.value;
  const tgt = document.getElementById("cvfTgtSel").value;
  const block = (DATA.analyzer_b_curved_vs_flat_normal[pos] || {})[lt];
  if (!block) return;
  const dims = block.dims || [];
  const xs = dims.map(d => "d=" + d);
  const yC = dims.map(d => ((block.by_dim["d" + d].auroc_vs_heldout_R || {})[tgt] || {}).curved ?? 0.5);
  const yF = dims.map(d => ((block.by_dim["d" + d].auroc_vs_heldout_R || {})[tgt] || {}).flat ?? 0.5);
  drawLineChart("cCvf", xs, [
    { name: "Curved", color: "#38bdf8", ys: yC, width: 2.6 },
    { name: "Flat", color: "#94a3b8", ys: yF, dashed: true, width: 2.0 },
  ], "AUROC", 0.35, 1.0);
}
document.getElementById("cvfPosSel").onchange = renderCvf;
cvfLSel.onchange = renderCvf;
document.getElementById("cvfTgtSel").onchange = renderCvf;
renderCvf();

// Chart 4: Zero-Text Frenet Single-Trajectory Shape
const frFams = ["ALL_REASONING", "ALL_INSTINCT_TRIVIA", "arith_year_coil", "trivia_year_cloud", "pure_instinct_reflex"];
document.getElementById("legFr").innerHTML = frFams.map(f =>
  `<span class="leg-item"><span class="dot" style="background:${COLORS[f]}"></span>${f}</span>`
).join("");
function renderFr() {
  const pos = document.getElementById("frPosSel").value;
  const met = document.getElementById("frMetSel").value;
  const src = (DATA.analyzer_c_frenet_single_trajectory[pos] || {}).by_family || {};
  const series = frFams.filter(f => src[f] && src[f][met]).map(f => ({
    name: f, color: COLORS[f], ys: src[f][met], width: f.startsWith("ALL_") ? 2.6 : 1.5
  }));
  const len = series.length ? series[0].ys.length : 1;
  const xs = Array.from({ length: len }, (_, i) => "L" + i);
  drawLineChart("cFr", xs, series, met);
}
document.getElementById("frPosSel").onchange = renderFr;
document.getElementById("frMetSel").onchange = renderFr;
renderFr();

// Chart 5: Entity Shockwave & PLE Ruler
const ad = DATA.analyzer_d_entity_shockwave_and_clash || {};
const ae = DATA.analyzer_e_ple_lookup_ruler || {};
if (ad.shock_rel_norm_ent) {
  const xs = DATA.analyzer_a_intrinsic_and_coiling.layers.map(l => "L" + l);
  const series = [
    { name: "shock_ent", color: "#f97316", ys: ad.shock_rel_norm_ent, width: 2.4 },
    { name: "shock_last", color: "#f43f5e", ys: ad.shock_rel_norm_last, width: 2.4 },
  ];
  if (ad.reflex_clash_vs_congruent && ad.reflex_clash_vs_congruent.rel_divergence_by_layer) {
    series.push({ name: "clash", color: "#fbbf24", ys: ad.reflex_clash_vs_congruent.rel_divergence_by_layer, width: 2.0 });
  }
  if (ae.enabled && ae.cos_ple_ruler_vs_surviving_shock_last && ae.cos_ple_ruler_vs_surviving_shock_last.length) {
    series.push({ name: "cos_ple", color: "#38bdf8", ys: ae.cos_ple_ruler_vs_surviving_shock_last, dashed: true, width: 2.2 });
  }
  drawLineChart("cShock", xs, series, "Rel Norm / Cosine", 0.0, 1.0);
  const peakEnt = Math.max(...ad.shock_rel_norm_ent);
  const peakLast = Math.max(...ad.shock_rel_norm_last);
  const cosFin = (ae.enabled && ae.cos_ple_ruler_vs_surviving_shock_last) ? ae.cos_ple_ruler_vs_surviving_shock_last.slice(-1)[0] : "N/A";
  document.getElementById("shockNote").textContent =
    `Peak entity-token shockwave = ${(peakEnt*100).toFixed(1)}% of stream norm | Peak final-token shockwave = ${(peakLast*100).toFixed(1)}% | Final-layer cos(PLE lookup ruler, surviving shockwave) = ${cosFin}`;
}

// Table 6: Family Summary
const accs = DATA.family_accuracy_ple_off || {};
const rows = Object.keys(accs).map(fam => {
  const a = accs[fam];
  const m = aLast[fam] || {};
  const idFin = m.id_twonn ? m.id_twonn.slice(-1)[0] : "-";
  const edFin = m.ed_90 ? m.ed_90.slice(-1)[0] : "-";
  const coil = m.coil_ratio ? m.coil_ratio.slice(-1)[0] : "-";
  const spG = m.spearman_geo_order ? m.spearman_geo_order.slice(-1)[0] : "-";
  const pleD = (ae.enabled && ae.ple_acc_delta && ae.ple_acc_delta[fam]) ? ae.ple_acc_delta[fam].delta : "-";
  return `<tr>
    <td><span class="dot" style="background:${COLORS[fam] || '#94a3b8'};margin-right:6px"></span>${fam}</td>
    <td class="num">${a.n}</td>
    <td class="num">${(a.tok0_acc*100).toFixed(1)}%</td>
    <td class="num">${pleD === "-" ? "-" : (pleD >= 0 ? "+" : "") + (pleD*100).toFixed(1) + "%"}</td>
    <td class="num">${idFin}</td>
    <td class="num">${edFin}</td>
    <td class="num">${coil}</td>
    <td class="num">${spG}</td>
  </tr>`;
}).join("");
document.getElementById("famTable").innerHTML = `
  <thead><tr>
    <th>Family</th><th class="num">N</th><th class="num">Acc (OFF)</th><th class="num">ΔAcc (PLE)</th>
    <th class="num">ID_TwoNN</th><th class="num">ED_90</th><th class="num">Coil</th><th class="num">GeoOrder</th>
  </tr></thead>
  <tbody>${rows}</tbody>`;
</script>
</body>
</html>
"""


def render_report(input_json: Path, output_html: Path) -> None:
    data = json.loads(input_json.read_text(encoding="utf-8"))
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(data))
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")
    print(f"[render_manifold_report] Wrote {output_html} ({output_html.stat().st_size / 1024:.1f} KB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render interactive HTML visual report for Residual-Stream Observatory")
    ap.add_argument("--input", type=str, default=str(SCRIPT_DIR / "out" / "residual_manifold_observatory_bf16.json"))
    ap.add_argument("--output", type=str, default=str(SCRIPT_DIR / "out" / "residual_manifold_report.html"))
    ap.add_argument("--smoke", action="store_true", help="Render from `_smoke_residual_manifold.json`")
    args = ap.parse_args()
    if args.smoke:
        in_p = SCRIPT_DIR / "out" / "_smoke_residual_manifold.json"
        out_p = SCRIPT_DIR / "out" / "_smoke_residual_manifold_report.html"
    else:
        in_p = Path(args.input)
        out_p = Path(args.output)
    render_report(in_p, out_p)


if __name__ == "__main__":
    main()
