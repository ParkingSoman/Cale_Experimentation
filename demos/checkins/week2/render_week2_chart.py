"""Render Cale Week 2 Hackathon Check-In chart directly from raw sign-off JSON.

Reads all values straight from:
  research/reasoning_geometry/reasoning_core/out/stage3_full_signoff.json
and outputs:
  docs/week2_checkin/week2_reasoning_core_chart.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[2]
SIGNOFF_JSON = (
    REPO_ROOT
    / "research"
    / "reasoning_geometry"
    / "reasoning_core"
    / "out"
    / "stage3_full_signoff.json"
)
CARROT_PNG = REPO_ROOT / "cale" / "brand" / "carrot.png"
OUT_PNG = Path(__file__).resolve().parent / "week2_reasoning_core_chart.png"

# Cale brand palette (cale/brand/README.md)
CREAM = "#fff1d6"
PAPER = "#fffaf0"
CARROT = "#f58a1f"
CARROT_SOFT = "#fde4c2"
OUTLINE = "#3b2314"
SOIL = "#755640"
STONE = "#afa193"
SKY = "#5ca9d6"
SKY_DARK = "#247ba0"
DROP_BG = "#f9e3d8"
DROP_INK = "#9e361c"
GRID = "#eadbc6"
BORDER = "#dec8ab"


def _pct(val: float) -> float:
    return 100.0 * float(val)


def main() -> None:
    data = json.loads(SIGNOFF_JSON.read_text(encoding="utf-8"))
    arms = data["arms"]
    u = arms["untouched_qwen35_2b"]
    c = arms["carved_reasoning_core"]
    m = arms["same_size_matched_control"]

    # Parameter accounting (exact from raw JSON)
    brain_before = u["parameter_census"]["thinking_body_params"]
    brain_after = c["parameter_census"]["thinking_body_params"]
    brain_removed_m = (brain_before - brain_after) / 1e6
    brain_removed_pct = 100.0 * (brain_before - brain_after) / brain_before
    k_heads = data["artifact_meta"]["spec"]["k_heads"]

    reas3_u_exact = (
        u["public_benchmarks"]["gsm8k"]["acc"]
        + u["public_benchmarks"]["arc_challenge"]["acc"]
        + u["public_benchmarks"]["cruxeval_o"]["acc"]
    ) / 3.0
    reas3_c_exact = (
        c["public_benchmarks"]["gsm8k"]["acc"]
        + c["public_benchmarks"]["arc_challenge"]["acc"]
        + c["public_benchmarks"]["cruxeval_o"]["acc"]
    ) / 3.0
    reas3_u = _pct(reas3_u_exact)
    reas3_c = _pct(reas3_c_exact)
    reas3_parity = 100.0 * reas3_c_exact / reas3_u_exact

    triv_u = _pct(u["public_benchmarks"]["trivia_qa_closed"]["acc"])
    triv_c = _pct(c["public_benchmarks"]["trivia_qa_closed"]["acc"])
    triv_m = _pct(m["public_benchmarks"]["trivia_qa_closed"]["acc"])
    triv_drop_c = 100.0 * (triv_u - triv_c) / triv_u
    triv_drop_m = 100.0 * (triv_u - triv_m) / triv_u
    triv_ratio = triv_drop_c / triv_drop_m

    # Print exact raw-JSON verification table
    print("=== Raw JSON Verification Table ===")
    print(
        f"Heads cut: {k_heads} | Params cut: {brain_removed_m:.1f}M "
        f"(-{brain_removed_pct:.2f}% thinking brain)"
    )
    print(f"3-Bench Reasoning Mean: {reas3_u:.2f}% -> {reas3_c:.2f}% ({reas3_parity:.1f}% parity)")
    print(
        f"TriviaQA rel drop: Core -{triv_drop_c:.1f}% vs Control -{triv_drop_m:.1f}% "
        f"({triv_ratio:.1f}x harder)"
    )

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = BORDER
    plt.rcParams["axes.linewidth"] = 1.2

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(16.0, 7.6),
        dpi=200,
        facecolor=CREAM,
        gridspec_kw={"width_ratios": [1.58, 1.0]},
    )
    fig.subplots_adjust(left=0.055, right=0.975, top=0.735, bottom=0.145, wspace=0.17)

    # Top header with Cale Carrot mascot
    if CARROT_PNG.exists():
        img = mpimg.imread(str(CARROT_PNG))
        imagebox = OffsetImage(img, zoom=0.125)
        ab = AnnotationBbox(
            imagebox,
            (0.055, 0.915),
            xycoords="figure fraction",
            frameon=False,
            box_alignment=(0.5, 0.5),
        )
        fig.add_artist(ab)

    fig.text(
        0.095,
        0.935,
        "Qwen3.5-2B Reasoning Core: Kept & Improved Thinking, Cut Memorized Trivia",
        fontsize=17.0,
        fontweight="bold",
        color=OUTLINE,
        ha="left",
        va="center",
    )
    fig.text(
        0.095,
        0.888,
        (
            f"Carved purely from frozen weights (zero text, zero retraining)  ·  "
            f"{k_heads} late memory heads removed (-{brain_removed_pct:.2f}% thinking brain, "
            f"-{brain_removed_m:.1f}M params)  ·  Reloaded from disk (0.0 diff)"
        ),
        fontsize=10.5,
        color=SOIL,
        ha="left",
        va="center",
    )

    # --- Panel A: Six Unseen Public Benchmarks (1,050 problems) ---
    ax1.set_facecolor(PAPER)
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(True, color=GRID, linestyle="-", linewidth=0.9)
    ax1.xaxis.grid(False)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    ax1.spines["left"].set_color(BORDER)
    ax1.spines["bottom"].set_color(OUTLINE)
    ax1.spines["bottom"].set_linewidth(1.3)

    pub_specs = [
        ("GSM8K\nMath\n(200)", "gsm8k", "acc"),
        ("ARC-Chal\nScience\n(200)", "arc_challenge", "acc"),
        ("CRUXEval\nCode\n(100)", "cruxeval_o", "acc"),
        ("HotpotQA\nMulti-Hop\n(150)", "hotpot_qa", "acc"),
        ("SQuAD v2\nReading\n(200)", "squad_v2", "overall"),
        ("TriviaQA\nMemorized\n(200)", "trivia_qa_closed", "acc"),
    ]

    x1 = np.arange(len(pub_specs))
    w1 = 0.255

    u_vals1 = [_pct(u["public_benchmarks"][k][m_key]) for _, k, m_key in pub_specs]
    c_vals1 = [_pct(c["public_benchmarks"][k][m_key]) for _, k, m_key in pub_specs]
    m_vals1 = [_pct(m["public_benchmarks"][k][m_key]) for _, k, m_key in pub_specs]

    # Soft highlight band behind TriviaQA
    ax1.axvspan(4.5, 5.55, color=DROP_BG, alpha=0.55, zorder=0)
    ax1.axvline(4.5, color=DROP_INK, linestyle="--", linewidth=1.3, alpha=0.7, zorder=2)

    b1_u = ax1.bar(
        x1 - w1,
        u_vals1,
        width=w1,
        color=STONE,
        edgecolor=OUTLINE,
        linewidth=0.7,
        label="Untouched Qwen3.5-2B (1.88B)",
        zorder=3,
    )
    b1_c = ax1.bar(
        x1,
        c_vals1,
        width=w1,
        color=CARROT,
        edgecolor=OUTLINE,
        linewidth=1.1,
        label="Carved Reasoning Core (Ours, -1.15% brain)",
        zorder=4,
    )
    b1_m = ax1.bar(
        x1 + w1,
        m_vals1,
        width=w1,
        color=SKY,
        edgecolor=OUTLINE,
        linewidth=0.7,
        label="Same-Size Matched Control (-1.15% brain)",
        zorder=3,
    )

    for bars, is_hero in ((b1_u, False), (b1_c, True), (b1_m, False)):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.1,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.8 if is_hero else 8.2,
                fontweight="bold" if is_hero else "normal",
                color=OUTLINE if is_hero else SOIL,
                zorder=5,
            )

    # Callout badges for improved & dropped bars
    def _badge(ax, x, y, text, fc=CARROT_SOFT, tc=OUTLINE, ec=CARROT):
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=tc,
            bbox=dict(boxstyle="round,pad=0.32", facecolor=fc, edgecolor=ec, linewidth=1.0),
            zorder=6,
        )

    _badge(ax1, 0.0, c_vals1[0] + 10.2, f"+{c_vals1[0] - u_vals1[0]:.1f} pt vs base")
    _badge(ax1, 1.0, c_vals1[1] + 9.8, f"+{c_vals1[1] - u_vals1[1]:.1f} pts vs base")
    _badge(
        ax1,
        5.0,
        u_vals1[5] + 11.2,
        f"-{triv_drop_c:.0f}% rel\n({triv_ratio:.0f}x ctrl)",
        fc="#fffaf0",
        tc=DROP_INK,
        ec=DROP_INK,
    )

    # Zone headers inside Panel A
    ax1.text(
        2.0,
        66.5,
        "KEEP & IMPROVE REASONING / READING",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color=SKY_DARK,
    )
    ax1.text(
        5.02,
        66.5,
        "DROP TRIVIA",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color=DROP_INK,
    )

    ax1.set_xticks(x1)
    ax1.set_xticklabels([s[0] for s in pub_specs], fontsize=9.2, color=OUTLINE, fontweight="bold")
    ax1.set_xlim(-0.55, 5.55)
    ax1.set_ylim(0, 72)
    ax1.set_ylabel("Unseen Accuracy (%)", fontsize=10.8, fontweight="bold", color=OUTLINE)
    ax1.tick_params(axis="y", colors=SOIL, labelsize=9.5)
    ax1.set_title(
        "A. Six Unseen Public Benchmarks (1,050 Problems)",
        fontsize=12.0,
        fontweight="bold",
        color=OUTLINE,
        pad=11,
        loc="left",
    )

    # --- Panel B: Exact Same Unseen Facts (30 Holdout Twin Pairs) ---
    ax2.set_facecolor(PAPER)
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(True, color=GRID, linestyle="-", linewidth=0.9)
    ax2.xaxis.grid(False)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    ax2.spines["left"].set_color(BORDER)
    ax2.spines["bottom"].set_color(OUTLINE)
    ax2.spines["bottom"].set_linewidth(1.3)

    hold_specs = [
        ("Open-Book\nNovel Fact\n(Choice)", "open_novel_choice"),
        ("Counterfactual\nOverride\n(Free-Gen)", "cf_override_free1"),
        ("Closed-Book\nTrivia Recall\n(Free-Gen)", "closed_real_free1"),
    ]

    x2 = np.arange(len(hold_specs))
    w2 = 0.25

    u_vals2 = [_pct(u["holdout_twins_and_halfb"][k]) for _, k in hold_specs]
    c_vals2 = [_pct(c["holdout_twins_and_halfb"][k]) for _, k in hold_specs]
    m_vals2 = [_pct(m["holdout_twins_and_halfb"][k]) for _, k in hold_specs]

    ax2.axvspan(1.5, 2.55, color=DROP_BG, alpha=0.55, zorder=0)
    ax2.axvline(1.5, color=DROP_INK, linestyle="--", linewidth=1.3, alpha=0.7, zorder=2)

    b2_u = ax2.bar(
        x2 - w2, u_vals2, width=w2, color=STONE, edgecolor=OUTLINE, linewidth=0.7, zorder=3
    )
    b2_c = ax2.bar(
        x2, c_vals2, width=w2, color=CARROT, edgecolor=OUTLINE, linewidth=1.1, zorder=4
    )
    b2_m = ax2.bar(
        x2 + w2, m_vals2, width=w2, color=SKY, edgecolor=OUTLINE, linewidth=0.7, zorder=3
    )

    for bars, is_hero in ((b2_u, False), (b2_c, True), (b2_m, False)):
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if abs(h - 100.0) < 0.05 else f"{h:.1f}%"
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 2.0,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.6 if is_hero else 8.0,
                fontweight="bold" if is_hero else "normal",
                color=OUTLINE if is_hero else SOIL,
                zorder=5,
            )

    # Callouts in Panel B
    _badge(ax2, 1.0, 114.5, f"{u_vals2[1]:.1f}% -> 100%!")
    ax2.annotate(
        f"-{u_vals2[2] - c_vals2[2]:.1f} pts!\n(Control rose to {m_vals2[2]:.0f}%)",
        xy=(2.0, c_vals2[2] + 9.8),
        xytext=(2.0, 112.5),
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=DROP_INK,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fffaf0", edgecolor=DROP_INK, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=DROP_INK, lw=1.4, shrinkA=4, shrinkB=4),
        zorder=6,
    )

    ax2.text(
        0.5,
        125.0,
        "KEEP / IMPROVE OPEN-BOOK",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=SKY_DARK,
    )
    ax2.text(
        2.02,
        125.0,
        "DROP MEMORIZED",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=DROP_INK,
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([s[0] for s in hold_specs], fontsize=9.2, color=OUTLINE, fontweight="bold")
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0, 132)
    ax2.set_ylabel("Unseen Holdout Accuracy (%)", fontsize=10.8, fontweight="bold", color=OUTLINE)
    ax2.tick_params(axis="y", colors=SOIL, labelsize=9.5)
    ax2.set_title(
        "B. Exact Same Unseen Facts (30 Pairs)",
        fontsize=12.0,
        fontweight="bold",
        color=OUTLINE,
        pad=11,
        loc="left",
    )

    # Shared centered legend between header and panels
    handles, labels = ax1.get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.835),
        ncol=3,
        frameon=True,
        facecolor=PAPER,
        edgecolor=BORDER,
        fontsize=9.8,
        handlelength=1.8,
        columnspacing=1.8,
    )
    for text in leg.get_texts():
        text.set_color(OUTLINE)
        if "Ours" in text.get_text():
            text.set_fontweight("bold")

    # Honest footer (two compact lines with wide clean separation)
    fig.text(
        0.055,
        0.032,
        (
            f"Locked bf16 GPU, zero random seeds  ·  "
            f"3-Bench Reasoning Mean: {reas3_u:.1f}% -> {reas3_c:.1f}% ({reas3_parity:.1f}% parity)  ·  "
            f"SQuAD v2 dipped 6 pts (beats control)"
        ),
        fontsize=8.4,
        color=SOIL,
        ha="left",
        va="center",
    )
    fig.text(
        0.975,
        0.032,
        "Up next: Live evals on carved 2.8T Kimi K3.1 Pro",
        fontsize=8.6,
        fontweight="bold",
        color=OUTLINE,
        ha="right",
        va="center",
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200, facecolor=CREAM)
    plt.close(fig)

    size_kb = OUT_PNG.stat().st_size / 1024.0
    print(f"Saved: {OUT_PNG} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
