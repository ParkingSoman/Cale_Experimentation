#!/usr/bin/env python3
"""Render 3 plain-English geometric figures directly from `unified_principle_results.json`."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "out" / "geometry_lab"


def main() -> None:
    with open(OUT_DIR / "unified_principle_results.json") as f:
        res = json.load(f)

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.3,
    })

    # =========================================================================
    # FIG 1: 0% -> Core Knife-Edge Walk + Unified Core vs. 1-Domain Silos
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=160)
    curve = res["exp2_zero_to_core_walk"]["helicopter_connected_curve"]
    xs = [100.0 * r["keep_frac"] for r in curve]
    intr = [100.0 * r["intrinsic_half_a_ans_flow"] for r in curve]
    cf = [100.0 * r["blind_b_twin_cf_ans"] for r in curve]
    triv = [100.0 * r["blind_b_twin_triv_ans"] for r in curve]
    fdisp = [100.0 * r["frontier_thought_dispersion"] for r in curve]

    ax1.plot(xs, intr, "-o", color="#1f77b4", lw=2.4, ms=5, label="Intrinsic Flow Retained (Half A, 0 labels)")
    ax1.plot(xs, cf, "-s", color="#2ca02c", lw=2.2, ms=4.5, label="Blind Half-B Counterfactual Override")
    ax1.plot(xs, triv, "--^", color="#d62728", lw=1.9, ms=4.5, alpha=0.85, label="Blind Half-B Closed-Book Trivia")
    ax1.plot(xs, fdisp, ":D", color="#9467bd", lw=2.2, ms=4.5, label="Boundary Smoothness (Frontier Thought Spread)")
    ax1.axvspan(1.0, 5.0, color="#ffeb99", alpha=0.35, label="Organic Knife-Edge Zone (1%–5% of 82k)")
    ax1.set_xscale("log")
    ax1.set_xticks([0.1, 0.5, 1, 2, 5, 10, 25, 50, 100])
    ax1.set_xticklabels(["0.1%", "0.5%", "1%", "2%", "5%", "10%", "25%", "50%", "100%"])
    ax1.set_xlabel("Branches Grown From 0% -> 100% (No Layer Boxes)")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("A. 0% -> Core Connected Walk & Knife-Edge Cliff")
    ax1.set_ylim(-2, 105)
    ax1.legend(loc="center right", fontsize=8.5, framealpha=0.92)

    # Panel B: Exp 3 Unified Core vs. Every Single 1-Domain Silo!
    exp3 = res["exp3_unified_core_vs_domain_silos"]
    u = exp3["universal_core_ge5rings"]
    silos = exp3["per_ring_narrow_silos"]
    labels_pretty = {
        "ring1a_abstract": "Abstract-only",
        "ring1b_openbook": "OpenBook-only",
        "ring1c_tools_json": "Tools-only",
        "ring2a_math_cot": "Math-only",
        "ring2b_code_trace": "Code-only",
        "ring3_coding_craft": "Craft-only",
        "ring4_encyclopedia": "Trivia-only",
        "ring5_multilingual": "Multiling-only",
        "ring6_chat_longctx": "Chat-only",
    }
    ax2.scatter(
        [u["half_a_kurtosis_median"]],
        [u["half_a_thought_dispersion_mean"]],
        s=360,
        color="#1f77b4",
        edgecolor="black",
        linewidth=1.5,
        zorder=5,
        label=f"Unified Core ({u['count']:,} br = {u['pct_of_active']}% active, {100*u['half_b_ans_mass_share']:.1f}% mass!)",
    )
    ax2.annotate(
        f"UNIFIED CORE\n({u['count']:,} branches)\n52.9% of ALL flow",
        xy=(u["half_a_kurtosis_median"], u["half_a_thought_dispersion_mean"]),
        xytext=(6.5, 0.86),
        fontsize=9.5,
        fontweight="bold",
        color="#124e78",
        arrowprops=dict(arrowstyle="->", color="#124e78", lw=1.3),
    )
    label_offsets = {
        "ring1a_abstract": (1.12, 0.032),
        "ring1b_openbook": (1.10, 0.015),
        "ring1c_tools_json": (0.60, -0.055),
        "ring2a_math_cot": (1.12, -0.040),
        "ring2b_code_trace": (0.72, 0.035),
        "ring3_coding_craft": (1.12, 0.020),
        "ring4_encyclopedia": (1.10, 0.030),
        "ring5_multilingual": (1.12, -0.038),
        "ring6_chat_longctx": (1.12, 0.008),
    }
    for k, prof in silos.items():
        if prof.get("count", 0) == 0:
            continue
        is_know = k in ("ring3_coding_craft", "ring4_encyclopedia")
        c = "#d62728" if is_know else "#ff7f0e"
        ax2.scatter(
            [prof["half_a_kurtosis_median"]],
            [prof["half_a_thought_dispersion_mean"]],
            s=max(45, prof["count"] / 25.0),
            color=c,
            alpha=0.82,
            edgecolor="black",
            linewidth=0.7,
        )
        dx, dy = label_offsets.get(k, (1.10, 0.015))
        ax2.text(
            prof["half_a_kurtosis_median"] * dx,
            prof["half_a_thought_dispersion_mean"] + dy,
            labels_pretty.get(k, k),
            fontsize=8.3,
            color="#222222",
        )
    ax2.set_xscale("log")
    ax2.set_xlim(2.0, 1200.0)
    ax2.set_ylim(0.10, 1.04)
    ax2.set_xlabel("Median Prompt Spikiness / Kurtosis (Log Scale — Higher = Pricklier)")
    ax2.set_ylabel("Thought-Sphere Spread (Higher = Universal Across Thoughts)")
    ax2.set_title("B. Every Narrow 1-Domain Silo Looks Like a Spiky Cloud")
    ax2.scatter([], [], s=80, color="#ff7f0e", edgecolor="black", label="1-Domain Reasoning/Lang Silos")
    ax2.scatter([], [], s=80, color="#d62728", edgecolor="black", label="1-Domain Trivia/Craft Silos")
    ax2.legend(loc="upper right", fontsize=8.4, framealpha=0.94)

    fig.suptitle("Kimi K3.1 Pro (2.78T): 0% -> Core Walk & Proof That Domain Silos Are Spiky Clouds", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig1_zero_to_core_knife_edge.png")
    plt.close(fig)

    # =========================================================================
    # FIG 2: Zero-Label Unified Law Shootout + Pure Geometric Bookmark Census
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)
    sh = res["exp1_unified_law_shootout"]
    orc_auc = res["oracle_ceilings"]["branch_fin_top20_auroc"]
    items = [
        ("Universal Highway Only\n(Flow + Spread + Breadth)", sh["U1_unified_highway_flow_ans"]["auroc_fin_active_top20"], "#7f7f7f"),
        ("Prompt Breadth Only\n(Zero Labels)", sh["L3_prompt_breadth_ans"]["auroc_fin_active_top20"], "#5c8ab8"),
        ("Smoothness (-Kurtosis)\n(Zero Labels)", sh["L5_smoothness_neg_kurtosis_ans"]["auroc_fin_active_top20"], "#4682b4"),
        ("Pure Static Anti-Spike\n(0 Prompts, Weights Only!)", sh["L10_static_pure_weight_anti_cloud"]["auroc_fin_active_top20"], "#2ca02c"),
        ("Length-Invariant SVD1\n(Zero Labels, len_corr=0)", sh["L11_len_invariant_svd1_ans"]["auroc_fin_active_top20"], "#17becf"),
        ("UNIFIED GEOMETRIC LAW\n(Highway + Anti-Spike + SVD1)", sh["U2_unified_highway_anti_spike_svd1"]["auroc_fin_active_top20"], "#1f77b4"),
    ]
    y_pos = np.arange(len(items))
    vals = [100.0 * x[1] for x in items]
    cols = [x[2] for x in items]
    bars = ax1.barh(y_pos, vals, color=cols, edgecolor="black", linewidth=0.8, height=0.62)
    ax1.axvline(100.0 * orc_auc, color="#d62728", ls="--", lw=2.0, label=f"Supervised Half-A->B Ceiling ({100*orc_auc:.1f}%)")
    ax1.axvline(50.0, color="#999999", ls=":", lw=1.2, label="Random Coin Flip (50.0%)")
    for b, v in zip(bars, vals):
        if v > 82.0:
            ax1.text(v - 1.2, b.get_y() + b.get_height() / 2.0, f"{v:.1f}%", va="center", ha="right", color="white", fontsize=9.8, fontweight="bold")
        else:
            ax1.text(v + 0.9, b.get_y() + b.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=9.5, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in items], fontsize=9.0)
    ax1.set_xlim(45, 96)
    ax1.set_xlabel("Blind Half-B Active-Branch Separation AUROC (%)")
    ax1.set_title("A. One Unified Label-Free Law Hits 97% of Ceiling")
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    # Panel B: Pure Geometric Head Mechanics & Deep-vs-Shallow Bookmark Alignment
    bm = res["exp5_bookmarks_and_deep_reasoning"]
    cen = bm["head_mechanics_census"]
    dvs = bm["deep_vs_shallow_bookmarks_test"]
    cats = [
        "DSA Pos-0\nSinks (>50%)",
        "Low-Energy\n(<25% med)",
        "KDA Long\nRet (>0.90)",
        "KDA Fast\n(<0.50)",
        "Remaining\nActive",
    ]
    n_rem = max(0, cen["total_heads"] - cen["dsa_sink_gt50pct"] - cen["kda_long_retention_gt90"] - cen["kda_fast_local_lt50"])
    counts = [cen["dsa_sink_gt50pct"], cen["low_energy_lt25pct_median"], cen["kda_long_retention_gt90"], cen["kda_fast_local_lt50"], n_rem]
    bcols = ["#d62728", "#ff9896", "#2ca02c", "#17becf", "#1f77b4"]
    x2 = np.arange(len(cats))
    b2 = ax2.bar(x2, counts, color=bcols, edgecolor="black", linewidth=0.8, width=0.6)
    for bar, cnt in zip(b2, counts):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, cnt + 120, f"{cnt:,}", ha="center", fontsize=9.2, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylabel("Number of Attention Heads (Total = 8,928 = 36.2B)")
    ax2.set_ylim(0, max(counts) * 1.18)
    ax2.set_title("B. 8,928 Attention Heads: Pure Geometric Mechanics")
    ax2.text(
        0.03,
        0.93,
        f"Deep vs. Short Abstract Alignment (Blind Half B):\n"
        f"  • Head profile correlation: {dvs['deep_vs_abstract_head_spearman']:.3f}\n"
        f"  • Top-10% Deep branches already in Abstract top-20%: {100*dvs['deep_top10_branches_already_in_abstract_top20']:.1f}%\n"
        f"  • Deep-vs-Abstract > Deep-vs-Trivia branch corr: {dvs['deep_vs_abstract_branch_spearman']:.3f} vs {dvs['deep_vs_trivia_branch_spearman']:.3f}",
        transform=ax2.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    fig.suptitle("Kimi K3.1 Pro (2.78T): Zero-Label Unified Geometry Law & Attention Bookmark Census", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig2_unified_law_and_bookmarks.png")
    plt.close(fig)

    # =========================================================================
    # FIG 3: MoE Dissolution + True Organic Parameter Size Anatomy (Path to <30B)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=160)
    moe = res["exp4_moe_dissolution"]["moe_dissolution_curve"]
    m_x = [100.0 * r["keep_frac"] for r in moe]
    duty_ans = [100.0 * r["duty_cycle_ans_mean"] for r in moe]
    jacc_ans = [100.0 * r["cross_ring_jaccard_ans"] for r in moe]
    jacc_all = [100.0 * r["cross_ring_jaccard_all"] for r in moe]
    w_ret = [100.0 * r["weight_retained_reas_ans"] for r in moe]

    ax1.plot(m_x, duty_ans, "-o", color="#1f77b4", lw=2.4, ms=5.5, label="Mean Branch Duty Cycle (% prompts firing)")
    ax1.plot(m_x, jacc_ans, "-s", color="#2ca02c", lw=2.3, ms=5.0, label="Cross-Ring Overlap (Abstract vs Math vs Code, Ans)")
    ax1.plot(m_x, jacc_all, "--^", color="#17becf", lw=1.9, ms=4.5, label="Cross-Ring Overlap (All Tokens)")
    ax1.plot(m_x, w_ret, ":D", color="#ff7f0e", lw=2.0, ms=4.5, label="Reasoning Answer-Step Weight Retained")
    ax1.set_xscale("log")
    ax1.set_xticks([0.5, 1, 2, 5, 10, 25, 100])
    ax1.set_xticklabels(["0.5%\n(4.5/st)", "1%\n(9/st)", "2%\n(18/st)", "5%\n(45/st)", "10%\n(90/st)", "25%", "100%\n(896/st)"])
    ax1.set_xlabel("Core Size (% of Routed Branches Kept From 0% -> 100%)")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("A. MoE Dissolution: Core Branches Turn Mostly Always-On")
    ax1.set_ylim(-2, 105)
    ax1.legend(loc="center right", fontsize=8.3, framealpha=0.92)

    # Panel B: Organic Size Anatomy (Breaking the 57B Spine & 33M Brick Illusions)
    sz = res["exp6_unified_size_anatomy"]
    env = sz["organic_whole_brick_envelopes_B"]
    proj = sz["projected_with_inside_expert_micro_switch_carving_untested_until_stage4"]
    bar_labels = [
        "Untouched Kimi\n(100%)",
        "Prior Session\n(Sacred 57B Spine\n+ 95% Ans Experts)",
        "Prior Session\n(Sacred 57B Spine\n+ 80% Ans Experts)",
        "Unified Whole-Brick\n(2% Br + 50% H/Sh)",
        "Unified Whole-Brick\n(1% Br + 25% H/Sh)",
        "Projected Micro-Switch\n(20% Inside 2% Core\n— Test Live Stage 4!)",
    ]
    bar_vals = [
        2779.5,
        350.5,
        190.2,
        env["knife_edge_2pct_branches_plus_50pct_heads_50pct_shared"]["total_B"],
        env["tight_1pct_branches_plus_25pct_heads_25pct_shared"]["total_B"],
        proj["if_20pct_switches_kept_inside_2pct_core_plus_25pct_heads_shared"],
    ]
    bar_cols = ["#999999", "#d62728", "#ff7f0e", "#1f77b4", "#17becf", "#2ca02c"]
    y3 = np.arange(len(bar_labels))
    b3 = ax2.barh(y3, bar_vals, color=bar_cols, edgecolor="black", linewidth=0.8, height=0.6)
    ax2.axvline(30.0, color="#2ca02c", ls="--", lw=2.0, label="< 30B Laptop Target")
    ax2.set_xscale("log")
    ax2.set_xlim(10, 9500)
    for b, v in zip(b3, bar_vals):
        ax2.text(v * 1.12, b.get_y() + b.get_height() / 2.0, f"{v:.1f}B", va="center", fontsize=9.5, fontweight="bold")
    ax2.set_yticks(y3)
    ax2.set_yticklabels(bar_labels, fontsize=8.5)
    ax2.set_xlabel("Total Model Parameters (Billions, Log Scale)")
    ax2.set_title("B. Breaking the 57B Spine & 33M Brick Illusions")
    ax2.legend(loc="lower right", fontsize=8.8, framealpha=0.92)

    fig.suptitle("Kimi K3.1 Pro (2.78T): MoE Dissolution & Organic Path Toward < 30B Laptop Core", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig3_moe_dissolution_and_size_anatomy.png")
    plt.close(fig)

    print("Saved 3 figures to", OUT_DIR)


if __name__ == "__main__":
    main()
