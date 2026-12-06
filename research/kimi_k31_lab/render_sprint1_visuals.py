#!/usr/bin/env python3
"""Render clean, plain-English Sprint-1 figures for the Kimi K3.1 Pro (2.8T) 4-Ring Anatomy Report.

Figures produced in `research/kimi_k31_lab/out/`:
  1. `fig1_moe_collapse_and_energy.png`:
     - Panel A: Always-On Shared Experts vs. Routed Experts energy share across all 6 Rings.
     - Panel B: MoE Expert Concentration Curves (how many of 896 experts cover 50/80/90/95/99/100%
       of Ring 1A Pure Abstract Reasoning vs. Ring 1B Open-Book vs. Ring 2 Math vs. Ring 3 Coding
       vs. Ring 4 Encyclopedia Trivia).
  2. `fig2_four_ring_onion_heatmaps.png`:
     - Side-by-side 6x6 Half-A vs. Half-B Cross-Ring Separation matrices (centered across rings) for:
       (a) Routed Experts (`82,432`), (b) Attention Heads (`8,928`), (c) Always-On Shared Switches (`565,248`).
  3. `fig3_depth_and_pure_weight_map.png`:
     - Panel A: 92-Layer Depth Profile (Stage-1 Pure-Weight Router Effective Rank & Output-Dictionary
       Specificity vs. Stage-2 Live Ring-1 vs. Ring-4 Divergence & Effective Expert Count).
     - Panel B: Out-of-Sample Pure-Weight Stage-1 AUROC vs. Real Split-Half Ceiling predicting
       Trivia vs. Abstract Reasoning experts & heads with ZERO forward passes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RING_LABELS = [
    "Ring 1A\nAbstract",
    "Ring 1B\nOpen-Book",
    "Ring 2\nMath",
    "Ring 3\nCoding Craft",
    "Ring 4\nTrivia",
    "Control\nGrammar",
]
RING_KEYS = [
    "ring1a_abstract",
    "ring1b_openbook",
    "ring2_math",
    "ring3_coding_craft",
    "ring4_encyclopedia",
    "control_everyday",
]
PALETTE = ["#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#64748B"]


def render_all(s1_json_path: Path, s2_json_path: Path, out_dir: Path) -> None:
    s1 = json.loads(s1_json_path.read_text(encoding="utf-8"))
    s2 = json.loads(s2_json_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "figure.facecolor": "white",
    })

    # -------------------------------------------------------------------------
    # Figure 1: Shared vs. Routed Energy Split + MoE Expert Concentration Curves
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)

    es = s2["energy_split_by_ring"]
    sh_all = [es[k]["all_tokens"]["shared_share_of_mlp_pct"] for k in RING_KEYS]
    sh_fin = [es[k]["final_answer_token"]["shared_share_of_mlp_pct"] for k in RING_KEYS]
    x = np.arange(len(RING_KEYS))
    w = 0.36
    b1 = ax1.bar(x - w / 2, sh_all, width=w, color="#2563EB", label="All prompt words")
    b2 = ax1.bar(x + w / 2, sh_fin, width=w, color="#F59E0B", label="Answer-predicting word")
    ax1.set_xticks(x)
    ax1.set_xticklabels(RING_LABELS, fontsize=9.5)
    ax1.set_ylabel("Always-On Shared Experts Share of MLP Output (%)")
    ax1.set_ylim(0, max(55.0, max(sh_all + sh_fin) * 1.25))
    ax1.set_title("A. Always-On Spine vs. Routed Experts Power Split")
    ax1.legend(frameon=True, facecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    conc = s2["moe_concentration_final_answer_token"]
    fracs = [50, 80, 90, 95, 99, 100]
    fkeys = ["cover_50pct_mean", "cover_80pct_mean", "cover_90pct_mean", "cover_95pct_mean", "cover_99pct_mean", "nonzero_100pct_mean"]
    for ri, (rk, rl, col) in enumerate(zip(RING_KEYS, RING_LABELS, PALETTE)):
        ys = [conc[rk][fk] for fk in fkeys]
        ax2.plot(fracs, ys, marker="o", linewidth=2.2, color=col, label=rl.replace("\n", " "))
    ax2.axhline(16, color="#0F172A", linestyle="--", linewidth=1.2, alpha=0.7, label="Top-16 active per word")
    ax2.set_xlabel("Cumulative Routing Weight Captured (%)")
    ax2.set_ylabel("Mean Experts Needed per Layer (out of 896)")
    ax2.set_title("B. How Many Experts Does Each Ring Use? (Answer Word)")
    ax2.legend(fontsize=8.5, frameon=True, facecolor="white", ncol=2)

    fig.suptitle("Kimi K3.1 Pro (2.8T): Always-On Spine Power Split & MoE Concentration by Ring", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig1_moe_collapse_and_energy.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: 4-Ring Nested Onion 6x6 Overlap Heatmaps (Routed vs Heads vs Shared)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=160)
    panels = [
        ("Routed Experts (82,432)\nHalf-A vs Half-B Centered Cosine", s2["cross_ring_overlap_routed_experts_final_centered"]["halfA_vs_halfB_cosine"]),
        ("Attention Heads (8,928)\nHalf-A vs Half-B Centered Cosine", s2["cross_ring_overlap_heads_final_centered"]["halfA_vs_halfB_cosine"]),
        ("Always-On Shared Switches (565k)\nHalf-A vs Half-B Centered Cosine", s2["cross_ring_overlap_shared_switches_final_centered"]["halfA_vs_halfB_cosine"]),
    ]
    for ax, (title, mat_list) in zip(axes, panels):
        mat = np.asarray(mat_list, dtype=np.float64)
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.6, vmax=0.8)
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels(RING_LABELS, fontsize=8.5, rotation=22, ha="right")
        ax.set_yticklabels(RING_LABELS, fontsize=8.5)
        ax.set_title(title, fontsize=11)
        ax.grid(False)
        for i in range(6):
            for j in range(6):
                v = mat[i, j]
                tc = "white" if abs(v) > 0.42 else "#0F172A"
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", color=tc, fontsize=8.5, fontweight=("bold" if i == j else "normal"))
    fig.subplots_adjust(left=0.06, right=0.90, top=0.84, bottom=0.17, wspace=0.30)
    cbar_ax = fig.add_axes([0.92, 0.17, 0.016, 0.67])
    fig.colorbar(im, cax=cbar_ax, label="Centered Cosine (Half A vs. Half B)")
    fig.suptitle("The 4-Ring Nested Onion Test: Which Organs Separate Abstract Reasoning From Coding & Trivia?", fontsize=14, fontweight="bold", y=0.97)
    fig.savefig(out_dir / "fig2_four_ring_onion_heatmaps.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: 92-Layer Depth Profile + Stage-1 Pure-Weight Out-of-Sample Grading
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=160)

    dp = s2["depth_profile"]
    layers = [x["layer"] for x in dp]
    s1_map = {x["layer"]: x for x in s1["layer_summaries"] if "router_erank" in x}
    r_erank = [s1_map[l]["router_erank"] for l in layers if l in s1_map]
    eff_r1 = [x["eff_exp_fin_r1"] for x in dp]
    eff_r4 = [x["eff_exp_fin_r4"] for x in dp]
    cos_14 = [x["cos_fin_r1_vs_r4"] for x in dp]

    ax1.plot(layers, r_erank, color="#94A3B8", linewidth=1.8, linestyle="--", label="Stage-1 Pure-Weight Router Rank (0 text)")
    ax1.plot(layers, eff_r1, color="#2563EB", linewidth=2.0, label="Live Effective Experts: Ring 1 (Abstract+OpenBook)")
    ax1.plot(layers, eff_r4, color="#EF4444", linewidth=2.0, label="Live Effective Experts: Ring 4 (Trivia)")
    ax1.set_xlabel("Kimi K3.1 Pro Layer (1..92)")
    ax1.set_ylabel("Effective Rank / Effective Expert Count (out of 896)")
    ax1.set_title("A. 92-Layer Depth Anatomy: Low-Rank Early -> High-Rank Late")
    ax1.legend(fontsize=8.5, frameon=True, facecolor="white", loc="upper left")

    ax1_r = ax1.twinx()
    ax1_r.plot(layers, cos_14, color="#10B981", linewidth=1.6, alpha=0.85, label="Ring-1 vs Ring-4 Routing Overlap (right axis)")
    ax1_r.set_ylabel("Ring-1 vs. Ring-4 Routing Overlap (Cosine)", color="#059669")
    ax1_r.set_ylim(0, 1.05)
    ax1_r.grid(False)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, fontsize=8.0, frameon=True, facecolor="white", loc="center left")

    # Panel B: Stage-1 Out-of-Sample Pure-Weight AUROC vs Real Split-Half Oracle
    sg = s2.get("stage1_pure_weight_out_of_sample_grade", {})
    if sg:
        rf = sg["routers_r4_trivia_vs_r1a_abstract"]["pure_weight_features"]
        hf = sg["heads_r4_trivia_vs_r1a_abstract"]["pure_weight_features"]
        r_or = sg["routers_r4_trivia_vs_r1a_abstract"]["split_half_oracle_auroc"]
        h_or = sg["heads_r4_trivia_vs_r1a_abstract"]["split_half_oracle_auroc"]

        labels = [
            "Router:\nOut-Dict Cos",
            "Router:\nIn-Dict Cos",
            "Router:\nShared-Up Align",
            "Router:\nLatent Capture",
            "Router:\ne_bias",
            "Head:\nWrite Beam Rank",
            "Head:\nOut-Dict Cos",
            "Head:\nQK Self-Align",
        ]
        raw_vals = [
            rf["lm_top16_cos"]["auroc_r4_vs_r1a_halfB"],
            rf["emb_top16_cos"]["auroc_r4_vs_r1a_halfB"],
            rf["shared_up_capture"]["auroc_r4_vs_r1a_halfB"],
            rf["latent_down_capture"]["auroc_r4_vs_r1a_halfB"],
            rf["e_bias"]["auroc_r4_vs_r1a_halfB"],
            hf["o_erank"]["auroc_r4_vs_r1a_halfB"],
            hf["o_lm_top16_cos"]["auroc_r4_vs_r1a_halfB"],
            hf["qk_self_align"]["auroc_r4_vs_r1a_halfB"],
        ]
        # Plot oriented separation max(a, 1-a) and annotate raw direction (+/-)
        oriented = [max(v, 1.0 - v) for v in raw_vals]
        cols = ["#2563EB"] * 5 + ["#0EA5E9"] * 3
        yp = np.arange(len(labels))
        bars = ax2.barh(yp, oriented, color=cols, alpha=0.88)
        ax2.axvline(0.5, color="#64748B", linestyle=":", linewidth=1.2)
        ax2.axvline(r_or, color="#EF4444", linestyle="--", linewidth=1.4, label=f"Router Split-Half Ceiling ({r_or:.3f})")
        ax2.axvline(h_or, color="#10B981", linestyle="-.", linewidth=1.4, label=f"Head Split-Half Ceiling ({h_or:.3f})")
        ax2.set_yticks(yp)
        ax2.set_yticklabels(labels, fontsize=9)
        ax2.set_xlim(0.45, 1.02)
        ax2.set_xlabel("Out-of-Sample Separation AUROC (Disjoint Half B)")
        ax2.set_title("B. Zero-Text Stage-1 Pure Weights Predicting Trivia vs. Abstract")
        ax2.legend(fontsize=8.5, loc="lower right", frameon=True, facecolor="white")
        for bar, ov, rv in zip(bars, oriented, raw_vals):
            sign = "+" if rv >= 0.5 else "-"
            ax2.text(ov + 0.008, bar.get_y() + bar.get_height() / 2, f"{ov:.3f} ({sign})", va="center", fontsize=8.5)

    fig.suptitle("Kimi K3.1 Pro (2.8T): Depth Anatomy & Zero-Text Pure-Weight Predictive Power", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig3_depth_and_pure_weight_map.png", bbox_inches="tight")
    plt.close(fig)
    print("Rendered all 3 Sprint-1 figures cleanly in", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1_json", default="research/kimi_k31_lab/out/stage1_static_spine_xray.json")
    ap.add_argument("--s2_json", default="research/kimi_k31_lab/out/stage2_four_ring_anatomy.json")
    ap.add_argument("--out_dir", default="research/kimi_k31_lab/out")
    args = ap.parse_args()
    render_all(Path(args.s1_json), Path(args.s2_json), Path(args.out_dir))
