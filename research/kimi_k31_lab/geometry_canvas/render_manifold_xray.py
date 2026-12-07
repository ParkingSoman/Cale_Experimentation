#!/usr/bin/env python3
"""Blind Network-Native Manifold X-Ray Visualizer (`render_manifold_xray.py`).

Imports ONLY `canvas_api.load_canvas()` plus blind Phase-2 outputs (`manifold_fields.npz`,
`manifold_topology_report.json`, `locked_core_blueprint.npz`, `locked_core_manifest.json`).
ZERO human storage boxes, ZERO task silos, ZERO exam labels.

Renders 3 publication-clean plain-English figures under `out/geometry_canvas/`:
  1. `fig1_manifold_topology.png`: Continuous Tree Rung phase transition (Paths vs.
     Bookmarks vs. Hybrids vs. Prickly Encyclopedia Clouds) + 2D Coherence-vs-Cloud map.
  2. `fig2_helicopter_knife_edge.png`: Unforced `0% -> Core` Helicopter Blades curve
     showing smooth compositional capture, root-to-tip causal current, Bookmark coverage,
     frontier crossover Knife-Edge, and post-edge Cloud explosion.
  3. `fig3_bookmark_path_mesh.png`: Cross-rung Bookmark-to-Path causal coupling profile
     and organic mass anatomy inside the locked Native Core vs. Rejected Clouds.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CANVAS_DIR = Path(__file__).resolve().parent
if str(CANVAS_DIR) not in sys.path:
    sys.path.insert(0, str(CANVAS_DIR))

from canvas_api import load_canvas  # noqa: E402

OUT_DIR = CANVAS_DIR.parent / "out" / "geometry_canvas"


def render_all(out_dir: Path = OUT_DIR) -> None:
    t0 = time.perf_counter()
    canvas = load_canvas()
    fields = np.load(out_dir / "manifold_fields.npz")
    blueprint = np.load(out_dir / "locked_core_blueprint.npz")
    with open(out_dir / "manifold_topology_report.json") as f:
        topo_rep = json.load(f)
    with open(out_dir / "locked_core_manifest.json") as f:
        core_man = json.load(f)

    plt.rcParams.update({
        "figure.facecolor": "#0E1117",
        "axes.facecolor": "#161B22",
        "axes.edgecolor": "#30363D",
        "axes.labelcolor": "#E6EDF3",
        "text.color": "#E6EDF3",
        "xtick.color": "#9DA7B3",
        "ytick.color": "#9DA7B3",
        "grid.color": "#262C36",
        "font.size": 10,
    })

    # -------------------------------------------------------------------------
    # Figure 1: Continuous Tree Rung Phase Transition & Coherence vs. Cloud Map
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)

    # Panel A: Continuous Tree Rung decile phase transition
    prof = topo_rep["continuous_tree_rung_profile"]
    r_mid = [0.5 * (p["rung_range"][0] + p["rung_range"][1]) for p in prof]
    pure_m = [p["pure_path_mass_B"] for p in prof]
    hyb_m = [p["hybrid_mass_B"] for p in prof]
    cld_m = [p["cloud_mass_B"] for p in prof]
    coh_m = [p["mean_compositional_coherence"] for p in prof]
    prc_m = [p["mean_cloud_prickliness"] for p in prof]

    ax = axes[0]
    ax.plot(r_mid, pure_m, "-o", color="#2EE59D", lw=2.5, label="Pure Compositional Paths (B)")
    ax.plot(r_mid, hyb_m, "-s", color="#F2B84B", lw=2.2, label="Path+Cloud Hybrids (to Shear, B)")
    ax.plot(r_mid, cld_m, "-^", color="#FF5C77", lw=2.5, label="Prickly Encyclopedia Clouds (B)")
    ax.axvline(15.96, color="#8B949E", ls="--", lw=1.4, label="Geometric Phase Transition (Rung ~16)")
    ax.fill_between(r_mid, 0, pure_m, color="#2EE59D", alpha=0.12)
    ax.fill_between(r_mid, 0, cld_m, color="#FF5C77", alpha=0.12)
    ax.set_title("Blind Phase Transition Along Continuous Tree Rungs", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Continuous Tree Rung (Root -> Terminal Decision)")
    ax.set_ylabel("Parameter Mass per Rung Band (Billions)")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper left", frameon=True, facecolor="#0E1117", edgecolor="#30363D", fontsize=8.5)

    # Panel B: 2D Coherence vs. Cloud Prickliness scatter (deterministic stride sample of active nodes)
    ax = axes[1]
    active = canvas.flow_amplitude > 1e-8
    coh = fields["compositional_coherence"]
    cld = fields["cloud_prickliness"]
    reg = fields["regime"]
    act_idx = np.flatnonzero(active)
    # Deterministic stride subsample (~14,000 points) for crisp scatter
    step = max(1, act_idx.size // 14000)
    sub = act_idx[::step]
    palette = {
        1: ("#2EE59D", "Pure Compositional Path"),
        2: ("#4DA6FF", "Active Temporal Bookmark"),
        3: ("#F2B84B", "Overgrown Path+Cloud Hybrid"),
        4: ("#A371F7", "Universal Flat Carrier"),
        5: ("#FF5C77", "Prickly Encyclopedia Cloud"),
        6: ("#484F58", "Ambient Background"),
    }
    for code in (6, 4, 5, 3, 1, 2):
        m = reg[sub] == code
        if np.any(m):
            c_hex, lbl = palette[code]
            sz = 10 if code == 2 else (5 if code in (1, 3) else 3.5)
            al = 0.78 if code in (1, 2, 3) else 0.35
            ax.scatter(coh[sub[m]], cld[sub[m]], s=sz, c=c_hex, alpha=al, label=lbl, edgecolors="none")
    ax.plot([0.1, 0.85], [0.1, 0.85], ls="--", color="#E6EDF3", alpha=0.55, lw=1.2, label="Path = Cloud Diagonal")
    ax.set_title("Network's Own Geometry: Smooth Paths vs. Prickly Clouds", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Compositional Coherence (Smooth Multi-Rung Path)")
    ax.set_ylabel("Cloud Prickliness (Localized Spike + Cul-de-Sac)")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower left", frameon=True, facecolor="#0E1117", edgecolor="#30363D", fontsize=8, markerscale=1.8)

    fig.suptitle(
        "Phase 2 Blind Manifold Topology (690,400 Nodes | Zero Labels | Zero Human Boxes)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "fig1_manifold_topology.png", dpi=160)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Unforced 0% -> Core Helicopter Blades Curve & Knife-Edge
    # -------------------------------------------------------------------------
    curve = core_man["helicopter_curve"]
    fc = core_man["native_core_frontier_crossover"]
    sp = core_man["max_separation_peak"]

    xs = [r["active_node_frac"] * 100.0 for r in curve]
    sm_v = [r["smooth_comp_var_ret"] * 100.0 for r in curve]
    cc_v = [r["causal_current_ret"] * 100.0 for r in curve]
    bk_v = [r["bookmark_anchor_ret"] * 100.0 for r in curve]
    mn_v = [r["min_rung_band_current_ret"] * 100.0 for r in curve]
    f_coh = [r["frontier_coherence"] for r in curve]
    f_cld = [r["frontier_prickliness"] for r in curve]
    m_pure = [r["mass_by_regime_B"]["pure_path"] for r in curve]
    m_bk = [r["mass_by_regime_B"]["active_bookmark"] for r in curve]
    m_hyb = [r["mass_by_regime_B"]["hybrid_to_shear"] for r in curve]
    m_cld = [r["mass_by_regime_B"]["prickly_cloud"] for r in curve]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)

    # Panel A: Completeness & Frontier Crossover
    ax = axes[0]
    ax.plot(xs, sm_v, "-o", color="#2EE59D", lw=2.4, ms=3.5, label="Smooth Compositional Variance (%)")
    ax.plot(xs, bk_v, "-s", color="#4DA6FF", lw=2.2, ms=3.2, label="Active Temporal Bookmarks (%)")
    ax.plot(xs, cc_v, "-^", color="#F2B84B", lw=2.2, ms=3.5, label="Root-to-Tip Causal Current (%)")
    ax.plot(xs, mn_v, "--", color="#D2A8FF", lw=1.8, label="Min Tree-Rung Band Current (%)")
    ax.axvline(sp["active_node_frac"] * 100.0, color="#4DA6FF", ls=":", lw=1.6,
               label=f"Max Separation Peak ({sp['core_mass_B']:.0f}B)")
    ax.axvline(fc["active_node_frac"] * 100.0, color="#FF5C77", ls="--", lw=1.8,
               label=f"Unforced Knife-Edge ({fc['core_mass_B']:.0f}B)")
    ax.set_title("Helicopter Blades (0% -> 100% Active): Intrinsic Completeness", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Active Manifold Grown Outward (%)")
    ax.set_ylabel("Intrinsic Signal Captured (%)")
    ax.set_ylim(-2, 104)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower right", frameon=True, facecolor="#0E1117", edgecolor="#30363D", fontsize=8.2)

    # Panel B: Regime Mass Accumulation & Post-Edge Cloud Explosion
    ax = axes[1]
    ax.plot(xs, m_pure, "-o", color="#2EE59D", lw=2.4, ms=3.5, label="Pure Compositional Paths (B)")
    ax.plot(xs, m_bk, "-s", color="#4DA6FF", lw=2.0, ms=3.2, label="Active Temporal Bookmarks (B)")
    ax.plot(xs, m_hyb, "-d", color="#F2B84B", lw=2.0, ms=3.2, label="Hybrids Flagged for Micro-Shear (B)")
    ax.plot(xs, m_cld, "-^", color="#FF5C77", lw=2.6, ms=3.8, label="Prickly Encyclopedia Clouds (B)")
    ax.axvline(fc["active_node_frac"] * 100.0, color="#FF5C77", ls="--", lw=1.8,
               label="Frontier Crossover (Paths Done -> Clouds Explode!)")
    ax.axvspan(fc["active_node_frac"] * 100.0, 100.0, color="#FF5C77", alpha=0.08)
    ax.set_title("Why the Knife-Edge Is Real: Paths Saturate, Then Clouds Explode 15x", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Active Manifold Grown Outward (%)")
    ax.set_ylabel("Accumulated Parameter Mass (Billions)")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper left", frameon=True, facecolor="#0E1117", edgecolor="#30363D", fontsize=8.2)

    fig.suptitle(
        f"Unforced Unified Helicopter Blades Walk | Native Knife-Edge = {fc['core_mass_B']:.1f}B "
        f"({fc['pct_total_2772B']:.1f}% of 2.77T, Zero Forced Quota)",
        fontsize=13, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "fig2_helicopter_knife_edge.png", dpi=160)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: Bookmark-to-Path Causal Mesh & Organic Mass Breakdown
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)

    # Panel A: Bookmark coupling & causal persistence along continuous Tree Rungs
    rung = canvas.tree_rung
    bk_c = fields["bookmark_coupling"]
    pers = fields["path_persistence"]
    anchors = canvas.temporal_anchors(0.05) & active
    bins = np.linspace(float(rung[active].min()), float(rung[active].max()), 25)
    mids = 0.5 * (bins[:-1] + bins[1:])
    bk_span_curve = []
    bk_coup_curve = []
    pers_curve = []
    for i in range(len(mids)):
        mb = anchors & (rung >= bins[i]) & (rung < bins[i + 1])
        ma = active & (rung >= bins[i]) & (rung < bins[i + 1])
        bk_span_curve.append(float(canvas.bookmark_span[mb].mean()) if np.any(mb) else 0.0)
        bk_coup_curve.append(float(bk_c[mb].mean()) if np.any(mb) else 0.0)
        pers_curve.append(float(pers[ma].mean()) if np.any(ma) else 0.0)

    ax = axes[0]
    ax.plot(mids, bk_coup_curve, "-o", color="#4DA6FF", lw=2.3, label="Bookmark -> Path Coupling Strength")
    ax.plot(mids, bk_span_curve, "-s", color="#2EE59D", lw=2.0, label="Temporal Bookmark Reach (Span)")
    ax.plot(mids, pers_curve, "-^", color="#F2B84B", lw=2.0, label="Root-to-Tip Causal Persistence")
    ax.axvline(15.96, color="#8B949E", ls="--", lw=1.4, label="Cloud Phase Transition (~Rung 16)")
    ax.set_title("Temporal Bookmarks Anchor Mid-Manifold Reasoning Paths", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Continuous Tree Rung")
    ax.set_ylabel("Mean Intrinsic Coupling / Span")
    ax.set_ylim(-0.02, 1.25)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower right", frameon=True, facecolor="#0E1117", edgecolor="#30363D", fontsize=8.5)

    # Panel B: Full 2.77T Mass Anatomy (Silent vs. Rejected Clouds vs. Locked Native Core)
    ax = axes[1]
    native_mask = blueprint["native_core_mask"]
    shear_m = blueprint["native_hybrid_shear_mask"]
    pure_m_mask = blueprint["native_pure_path_mask"]
    bk_m_mask = blueprint["native_bookmark_mask"]
    car_m_mask = blueprint["native_carrier_mask"]
    amb_in = native_mask & (~(pure_m_mask | bk_m_mask | shear_m | car_m_mask))
    silent_m = ~active
    rejected_active = active & (~native_mask)

    labels = [
        "Silent / Zero-Flow\n(Rejected)",
        "Active Clouds & Ambient\n(Rejected)",
        "Native Core:\nAmbient + Edge Margin",
        "Native Core:\nPure Paths",
        "Native Core:\nHybrids (Phase 3 Shear)",
        "Native Core:\nActive Bookmarks",
        "Native Core:\nFlat Carriers",
    ]
    vals = [
        canvas.total_mass_billions(silent_m),
        canvas.total_mass_billions(rejected_active),
        canvas.total_mass_billions(amb_in),
        canvas.total_mass_billions(pure_m_mask),
        canvas.total_mass_billions(shear_m),
        canvas.total_mass_billions(bk_m_mask),
        canvas.total_mass_billions(car_m_mask),
    ]
    colors = ["#30363D", "#FF5C77", "#6E7681", "#2EE59D", "#F2B84B", "#4DA6FF", "#A371F7"]
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1], edgecolor="#0E1117")
    for bar, v in zip(bars, vals[::-1]):
        ax.text(v + 25, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}B ({100.0*v/2771.8:.1f}%)",
                va="center", fontsize=8.8, fontweight="bold", color="#E6EDF3")
    ax.set_xlim(0, max(vals) * 1.32)
    ax.set_title("2.77T Mass Anatomy: Blind Native Core vs. Rejected Bloat", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Parameter Mass (Billions)")
    ax.grid(True, axis="x", alpha=0.35)

    fig.suptitle(
        "Unified Bookmark-Path Mesh & Blind Native Core Blueprint (SHA-256 Locked)",
        fontsize=13, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "fig3_bookmark_path_mesh.png", dpi=160)
    plt.close(fig)

    dt = time.perf_counter() - t0
    print(f"[render_manifold_xray OK] rendered 3 figures in {dt:.2f}s -> {out_dir}")


if __name__ == "__main__":
    render_all()
