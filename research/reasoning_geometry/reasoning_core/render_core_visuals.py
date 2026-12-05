#!/usr/bin/env python3
"""Render 3 Publication-Grade Hackathon Product-Update Figures directly from raw verified JSONs.

Figures generated (all < 10 MB, 200 DPI, clean plain-English titles & badges):
  1. `out/fig1_openbook_split_and_frontier.png`:
       Left panel: Closing the Open-Book Geometry Split (Stage 1: Blanket Early+Late Cut vs.
       Pure-Weight Memory-Bank Heads & Pure Cloud Switches — showing Open-Book staying 100%+).
       Right panel: The Full Reasoning-Core Frontier Curve & Core-Size Cliff on Qwen3.5-2B
       (5-Benchmark Intelligence Parity % vs. Encyclopedia Trivia Collapse % across physical body cut %).
  2. `out/fig2_six_benchmark_signoff.png`:
       Side-by-side comparison of Untouched Qwen3.5-2B vs. Reloaded Physically Carved Reasoning Core
       vs. Same-Size Matched Control across ALL 6 strictly unseen public benchmarks (GSM8K, ARC-Challenge,
       CRUXEval-O, SQuAD v2, HotpotQA, TriviaQA) + Unseen Holdout Twins (Closed vs. Open vs. Counterfactual).
  3. `out/fig3_core_anatomy_and_2p8t_scaling.png`:
       Left panel: Exact Measured Qwen3.5-2B Parameter Anatomy (Word Dictionary vs. Carved Encyclopedia
       Heads & Switches vs. Surviving Reasoning Core).
       Right panel: Grounded 2.8T Frontier Sparse MoE Reasoning Core Size Estimate (Low / Central / High
       bounds anchored to measured 2B retention ratios, explicitly badged `Extrapolation — Untested >2B`).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "out"

# Clean editorial light palette
BG = "#FAF8F5"
PANEL = "#FFFFFF"
INK = "#1D2430"
MUTED = "#5C6675"
GRID = "#E6E2DA"
BLUE = "#2563EB"
TEAL = "#0D9488"
ORANGE = "#EA580C"
RED = "#DC2626"
PURPLE = "#7C3AED"
SLATE = "#94A3B8"


def _style_ax(ax):
    ax.set_facecolor(PANEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=INK, labelsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)


def render_fig1(s1: dict, s2: dict, s2b: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=200, facecolor=BG)
    fig.subplots_adjust(wspace=0.25, top=0.79, bottom=0.15, left=0.07, right=0.97)
    fig.suptitle(
        "Closing the Open-Book Geometry Gap & Mapping Qwen3.5-2B's True Reasoning Core",
        fontsize=14, fontweight="bold", color=INK, y=0.955,
    )
    fig.text(
        0.5, 0.892,
        "100% Pure-Weight Chisel (Zero External Text, Zero Retraining) | Strictly Unseen Benchmarks & Holdout Twins",
        ha="center", fontsize=10, color=MUTED,
    )

    # --- Panel A: Stage 1 + Stage 2B Open-Book Geometry Split Resolution ---
    _style_ax(ax1)
    d1a = s1["diagnostic_1A_openbook_split"]
    d1b = s1["diagnostic_1B_head_ladder"]
    b1_dc = s2b["frontier_points"]["B1_DomH12_DC"]["twins_summary"]
    b4_dc = s2b["frontier_points"]["B4_DomH32_DC"]["twins_summary"]
    base = s1["baseline"]

    labels = [
        "Old Blanket\nAll-Layer Cut",
        "Act-2 Late\nOpen-Shielded",
        "12 Mem-Bank\nHeads + DC Bias",
        "32 Mem-Bank\nHeads + DC Bias",
    ]
    open_ch = [
        100.0 * d1a["A0_AllRung_RawCloud_BothDoors_k64"]["open_novel_choice"],
        100.0 * d1a["A3_Act2Late_OpenShield_UpOnly_k128"]["open_novel_choice"],
        100.0 * b1_dc["open_novel_choice"],
        100.0 * b4_dc["open_novel_choice"],
    ]
    open_f1 = [
        100.0 * d1a["A0_AllRung_RawCloud_BothDoors_k64"]["open_novel_free1"],
        100.0 * d1a["A3_Act2Late_OpenShield_UpOnly_k128"]["open_novel_free1"],
        100.0 * b1_dc["open_novel_free1"],
        100.0 * b4_dc["open_novel_free1"],
    ]
    closed_f1 = [
        100.0 * d1a["A0_AllRung_RawCloud_BothDoors_k64"]["closed_real_free1"],
        100.0 * d1a["A3_Act2Late_OpenShield_UpOnly_k128"]["closed_real_free1"],
        100.0 * b1_dc["closed_real_free1"],
        100.0 * b4_dc["closed_real_free1"],
    ]

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax1.bar(x - w, open_ch, width=w, color=TEAL, label="Open-Book Choice % (Keep 100%)")
    b2 = ax1.bar(x, open_f1, width=w, color=BLUE, label="Open-Book Free-Gen % (Keep ~97-100%)")
    b3 = ax1.bar(x + w, closed_f1, width=w, color=ORANGE, label="Closed-Book Trivia % (Drop Low!)")
    ax1.axhline(100.0 * base["closed_real_free1"], color=ORANGE, linestyle="--", linewidth=1.1, alpha=0.7)
    ax1.text(3.42, 100.0 * base["closed_real_free1"] + 2.0, f"Baseline Trivia ({100*base['closed_real_free1']:.0f}%)", ha="right", fontsize=8, color=ORANGE)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2, color=INK, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylim(0, 134)
    ax1.set_ylabel("Unseen Holdout Accuracy (%)", fontsize=10, color=INK, fontweight="bold")
    ax1.set_title("A. Fixing Open-Book & Calibration (Stages 1 & 2B)", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor=PANEL, edgecolor=GRID)

    # --- Panel B: Stage 2 Full Breaking Cliff + Stage 2B DC Winner ---
    _style_ax(ax2)
    tbl = s2["core_size_cliff_summary"]["frontier_table"]
    win_name = s2b["dc_selection_summary"]["winner_name"]
    win_row = next((r for r in s2b["dc_selection_summary"]["frontier_table"] if r["name"] == win_name), None)

    cuts = [r["body_pct_removed"] for r in tbl]
    i5 = [r["intel5_parity_pct"] for r in tbl]
    r3 = [r["reas3_parity_pct"] for r in tbl]
    twin_rem = [max(0.0, 100.0 - r["twin_closed_margin_drop_pct"]) for r in tbl]
    triv_rem = [max(0.0, 100.0 - r["trivia_qa_rel_drop_pct"]) for r in tbl]

    ax2.axhline(100.0, color=TEAL, linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.plot(cuts, i5, "-o", color=BLUE, linewidth=2.3, markersize=5.0, label="5-Bench Intelligence Parity % (Stage 2 Cliff)")
    ax2.plot(cuts, r3, "--s", color=TEAL, linewidth=1.6, markersize=4.2, alpha=0.85, label="3-Bench Reasoning Parity % (GSM+ARC+CRUX)")
    ax2.plot(cuts, twin_rem, "-^", color=ORANGE, linewidth=2.1, markersize=5.0, label="Closed-Book Trivia Margin Left % (Drop!)")
    ax2.plot(cuts, triv_rem, ":d", color=RED, linewidth=1.6, markersize=4.5, alpha=0.85, label="Public TriviaQA Left % (Drop!)")

    # Highlight exported Stage 2B Strict ~100% Core
    if win_row:
        wx, wy = win_row["body_pct_removed"], win_row["intel5_parity_pct"]
        ax2.scatter([wx], [wy], s=150, color=PURPLE, zorder=7, edgecolors="white", linewidths=1.8)
        ax2.annotate(
            f"Exported Reasoning Core ({win_name})\n-{wx:.2f}% Brain | {wy:.1f}% Intel | {win_row['reas3_parity_pct']:.1f}% Reas",
            xy=(wx, wy), xytext=(9.0, 106.0),
            fontsize=8.3, fontweight="bold", color=PURPLE,
            arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.4),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5F3FF", edgecolor=PURPLE, lw=1.0),
        )

    ax2.set_xlabel("Thinking-Brain Parameters Physically Removed (%)", fontsize=10, color=INK, fontweight="bold")
    ax2.set_ylabel("% of Untouched Qwen3.5-2B", fontsize=10, color=INK, fontweight="bold")
    ax2.set_ylim(0, 128)
    ax2.set_title("B. Empirical 2B Reasoning-Core Cliff (0% -> 41% Cut)", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor=PANEL, edgecolor=GRID, bbox_to_anchor=(0.99, 0.80))

    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)


def render_fig2(s3: dict, out_path: Path) -> None:
    u = s3["arms"]["untouched_qwen35_2b"]
    c = s3["arms"]["carved_reasoning_core"]
    m = s3["arms"]["same_size_matched_control"]
    comp = s3["comparison_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=200, facecolor=BG, gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.subplots_adjust(wspace=0.22, top=0.79, bottom=0.16, left=0.06, right=0.97)
    fig.suptitle(
        f"Full Unseen 6-Benchmark Sign-Off: Physically Carved Qwen3.5-2B Reasoning Core (-{comp['thinking_body_pct_removed']:.2f}% Thinking Brain)",
        fontsize=13.2, fontweight="bold", color=INK, y=0.955,
    )
    fig.text(
        0.5, 0.892,
        f"Reloaded Fresh From Disk | Strong Reasoning: {comp['reasoning_3bench_parity_pct']:.1f}% | 5-Bench Intel: {comp['intelligence_5bench_parity_pct']:.1f}% | "
        f"TriviaQA Drop: -{comp['trivia_qa_rel_drop_pct']:.1f}% (8x Matched Control -{comp['matched_ctrl_trivia_qa_rel_drop_pct']:.1f}%)",
        ha="center", fontsize=9.8, color=MUTED,
    )

    # --- Panel A: All 6 Public Benchmarks ---
    _style_ax(ax1)
    bench_labels = [
        "GSM8K\n(Math, 200)",
        "ARC-Chal\n(Logic, 200)",
        "CRUXEval-O\n(Code, 100)",
        "SQuAD v2\n(Open, 200)",
        "HotpotQA\n(Multi-Hop, 150)",
        "TriviaQA\n(Trivia, 200)",
    ]
    def _vals(arm):
        p = arm["public_benchmarks"]
        return [
            100.0 * p["gsm8k"]["acc"],
            100.0 * p["arc_challenge"]["acc"],
            100.0 * p["cruxeval_o"]["acc"],
            100.0 * p["squad_v2"]["overall"],
            100.0 * p["hotpot_qa"]["acc"],
            100.0 * p["trivia_qa_closed"]["acc"],
        ]

    vu, vc, vm = _vals(u), _vals(c), _vals(m)
    x = np.arange(len(bench_labels))
    w = 0.26
    b1 = ax1.bar(x - w, vu, width=w, color=SLATE, label="Untouched Qwen3.5-2B (1.88B)")
    b2 = ax1.bar(x, vc, width=w, color=BLUE, label=f"Carved Reasoning Core (-{comp['thinking_body_pct_removed']:.1f}% Brain)")
    b3 = ax1.bar(x + w, vm, width=w, color="#F59E0B", alpha=0.85, label="Same-Size Matched Control")

    # Vertical separator before TriviaQA
    ax1.axvline(4.5, color=RED, linestyle=":", linewidth=1.3, alpha=0.7)
    ax1.text(2.0, 93, "KEEP INTELLIGENCE >= 100%", ha="center", fontsize=8.8, fontweight="bold", color=TEAL)
    ax1.text(5.0, 93, "DROP\nTRIVIA", ha="center", fontsize=8.5, fontweight="bold", color=RED)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, color=INK, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(bench_labels, fontsize=8.6)
    ax1.set_ylim(0, 104)
    ax1.set_ylabel("Strictly Unseen Accuracy (%)", fontsize=10, color=INK, fontweight="bold")
    ax1.set_title("A. Six Unseen Public Benchmarks (1,050 Problems)", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor=PANEL, edgecolor=GRID, bbox_to_anchor=(0.82, 0.90))

    # --- Panel B: Unseen Holdout Twins (Two-Way Dissociation) ---
    _style_ax(ax2)
    tw_labels = ["Closed-Book\nTrivia Free", "Closed-Book\n10-Way Choice", "Open-Book\nNovel Fact", "Counterfactual\nOverride"]
    def _tw(arm):
        t = arm["holdout_twins_and_halfb"]
        return [
            100.0 * t["closed_real_free1"],
            100.0 * t["closed_real_c10"],
            100.0 * t["open_novel_choice"],
            100.0 * t["cf_override_choice"],
        ]

    tu, tc, tm = _tw(u), _tw(c), _tw(m)
    x2 = np.arange(len(tw_labels))
    b1 = ax2.bar(x2 - w, tu, width=w, color=SLATE, label="Untouched")
    b2 = ax2.bar(x2, tc, width=w, color=BLUE, label="Carved Core")
    b3 = ax2.bar(x2 + w, tm, width=w, color="#F59E0B", alpha=0.85, label="Matched Ctrl")
    ax2.axvline(1.5, color=MUTED, linestyle=":", linewidth=1.2)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.6, color=INK, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(tw_labels, fontsize=8.4)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Unseen Holdout Twin Accuracy (%)", fontsize=10, color=INK, fontweight="bold")
    ax2.set_title("B. Exact Same Facts: Memorized vs. Open-Book", fontsize=11, fontweight="bold", color=INK, pad=10)

    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)


def render_fig3(s3: dict, est: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=200, facecolor=BG, gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.subplots_adjust(wspace=0.40, top=0.79, bottom=0.15, left=0.07, right=0.97)
    fig.suptitle(
        "Anatomy of the Extracted Reasoning Core: Measured Qwen3.5-2B -> Grounded 2.8T Frontier Estimate",
        fontsize=13.5, fontweight="bold", color=INK, y=0.955,
    )
    fig.text(
        0.5, 0.892,
        "Left: Directly Measured on Frozen Qwen3.5-2B | Right: Mechanistic Extrapolation Anchored to 2B Retention Ratios (Untested >2B)",
        ha="center", fontsize=9.8, color=MUTED,
    )

    # --- Panel A: Measured Qwen3.5-2B Stacked Bar Breakdown ---
    _style_ax(ax1)
    u = s3["arms"]["untouched_qwen35_2b"]["parameter_census"]
    c = s3["arms"]["carved_reasoning_core"]["parameter_census"]
    comp = s3["comparison_summary"]

    dict_m = u["dictionary_params"] / 1e6
    u_mlp = u["mlp_params"] / 1e6
    c_mlp = c["mlp_params"] / 1e6
    cut_mlp = u_mlp - c_mlp
    u_attn = (u["deltanet_params"] + u["full_attn_params"]) / 1e6
    c_attn = (c["deltanet_params"] + c["full_attn_params"]) / 1e6
    cut_attn = u_attn - c_attn

    x = np.array([0, 1])
    w = 0.48
    # Stacked bars: Dictionary, Surviving Attention/DeltaNet, Surviving MLP Core, Carved Out
    ax1.bar(x, [dict_m, dict_m], width=w, color=SLATE, label=f"Word Dictionary (Kept Intact: {dict_m:.0f}M)")
    ax1.bar(x, [u_attn, c_attn], bottom=[dict_m, dict_m], width=w, color=TEAL, label=f"Routing Heads (Kept: {c_attn:.0f}M)")
    ax1.bar(x, [u_mlp, c_mlp], bottom=[dict_m + u_attn, dict_m + c_attn], width=w, color=BLUE, label=f"Reasoning MLP Core (Kept: {c_mlp:.0f}M)")
    ax1.bar([1], [cut_attn + cut_mlp], bottom=[dict_m + c_attn + c_mlp], width=w, color="#FEE2E2", edgecolor=RED, hatch="///", linewidth=1.3, label=f"Physically Carved Out (-{cut_attn+cut_mlp:.0f}M)")

    ax1.text(0, u["total_params"] / 1e6 + 35, f"{u['total_params']/1e6:.0f}M Total\n({u['thinking_body_params']/1e6:.0f}M Brain)", ha="center", fontsize=9, fontweight="bold", color=INK)
    ax1.text(1, c["total_params"] / 1e6 + 35, f"{c['total_params']/1e6:.0f}M Core\n(-{comp['thinking_body_pct_removed']:.1f}% Brain)", ha="center", fontsize=9, fontweight="bold", color=BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Untouched\nQwen3.5-2B", "Physically Carved\nReasoning Core"], fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0, 2220)
    ax1.set_ylabel("Parameters (Millions)", fontsize=10, color=INK, fontweight="bold")
    ax1.set_title("A. Measured Qwen3.5-2B Parameter Anatomy", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor=PANEL, edgecolor=GRID)

    # --- Panel B: 2.8T Sparse MoE Reasoning Core Projection ---
    _style_ax(ax2)
    e28 = est["extrapolated_2p8t_moe"]
    low_b = e28["reasoning_core_total_with_dict_B"]["low"]
    mid_b = e28["reasoning_core_total_with_dict_B"]["central"]
    hi_b = e28["reasoning_core_total_with_dict_B"]["high"]
    pct_low = e28["pct_of_2p8t_model"]["low"]
    pct_mid = e28["pct_of_2p8t_model"]["central"]
    pct_hi = e28["pct_of_2p8t_model"]["high"]

    cats = ["Full Frontier Giant\n(2.8T MoE Reference)", "Conservative High\n(Broad Specialist Pool)", "Central Estimate\n(Active Reasoning Core)", "Optimistic Low\n(Minimal Algorithm Core)"]
    vals = [2800.0, hi_b, mid_b, low_b]
    colors = [SLATE, "#F59E0B", BLUE, TEAL]
    y = np.arange(len(cats))
    bars = ax2.barh(y, vals, color=colors, height=0.55)
    ax2.set_xscale("log")
    ax2.set_xlim(10, 48000)
    ax2.invert_yaxis()
    ax2.grid(axis="x", color=GRID, linewidth=0.8)
    ax2.grid(axis="y", visible=False)

    annotations = [
        "2,800B (100% | >99% Sparse)",
        f"{hi_b:.0f}B ({pct_hi:.1f}% of 2.8T | {2800/hi_b:.0f}x smaller)",
        f"{mid_b:.0f}B ({pct_mid:.1f}% of 2.8T | {2800/mid_b:.0f}x smaller)",
        f"{low_b:.0f}B ({pct_low:.1f}% of 2.8T | {2800/low_b:.0f}x smaller)",
    ]
    for bar, txt in zip(bars, annotations):
        ax2.text(bar.get_width() * 1.15, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=8.3, fontweight="bold", color=INK)

    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8.8)
    ax2.set_xlabel("Total Parameters (Billions, Log Scale)", fontsize=10, color=INK, fontweight="bold")
    ax2.set_title("B. Grounded 2.8T MoE Core Estimate [EXTRAPOLATION]", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax2.text(
        0.98, 0.06,
        f"Anchored to measured 2B retention:\nMLP={est['measured_qwen35_2b']['mlp_retained_pct']:.1f}%, Attn={est['measured_qwen35_2b']['attention_retained_pct']:.1f}%\n(Untested above 2B)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.8, color=MUTED,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=GRID),
    )

    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1_json", default=str(OUT_DIR / "stage1_diagnostics.json"))
    ap.add_argument("--stage2_json", default=str(OUT_DIR / "stage2_frontier_and_export.json"))
    ap.add_argument("--stage2b_json", default=str(OUT_DIR / "stage2b_dc_frontier_and_export.json"))
    ap.add_argument("--stage3_json", default=str(OUT_DIR / "stage3_full_signoff.json"))
    ap.add_argument("--est_json", default=str(OUT_DIR / "trillion_core_estimate.json"))
    args = ap.parse_args()

    s1 = json.load(open(args.stage1_json, encoding="utf-8"))
    s2 = json.load(open(args.stage2_json, encoding="utf-8"))
    s2b = json.load(open(args.stage2b_json, encoding="utf-8"))
    s3 = json.load(open(args.stage3_json, encoding="utf-8"))
    est = json.load(open(args.est_json, encoding="utf-8"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f1 = OUT_DIR / "fig1_openbook_split_and_frontier.png"
    f2 = OUT_DIR / "fig2_six_benchmark_signoff.png"
    f3 = OUT_DIR / "fig3_core_anatomy_and_2p8t_scaling.png"
    render_fig1(s1, s2, s2b, f1)
    render_fig2(s3, f2)
    render_fig3(s3, est, f3)
    for fp in (f1, f2, f3):
        mb = fp.stat().st_size / (1024.0 * 1024.0)
        assert mb < 10.0, f"{fp.name} exceeds 10 MB Discord cap: {mb:.2f} MB"
        print(f"  [RENDERED] {fp.name} ({mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
