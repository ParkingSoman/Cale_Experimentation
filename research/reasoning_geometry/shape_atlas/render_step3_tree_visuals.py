#!/usr/bin/env python3
"""Render crystal-clear visual comparison: Human Layers vs. Tree Rungs & Heads-as-Tree-Pointers (Step 3)."""
import argparse
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_shape_atlas")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3", default="research/reasoning_geometry/shape_atlas/out/step3_tree_rung_overlay.json")
    ap.add_argument("--out_dir", default="research/reasoning_geometry/shape_atlas/out")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.s3) as f:
        s3 = json.load(f)

    # -------------------------------------------------------------------------
    # Figure 4: Human Layers vs. Intrinsic Tree Rungs + Heads-as-Tree-Pointers
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 11.5), dpi=160)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes.flat:
        ax.set_facecolor("#161a23")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # 4A: Human Layer Distribution vs Tree Generality Rung Distribution (Side-by-Side)
    ax = axes[0, 0]
    ax.grid(color="#334155", alpha=0.35, lw=0.6)
    tr = s3["by_tree_generality_rung"]
    xs = np.arange(len(tr))
    ax.plot(xs, [r["enc_ent_share"] * 100 for r in tr], color="#ef4444", lw=2.6, marker="o", label="Encyclopedia Entity Sticker ('Japan' - 'Zarn')")
    ax.plot(xs, [r["reas_share"] * 100 for r in tr], color="#38bdf8", lw=2.4, marker="^", label="Pure Reasoning (Logic/Math/Code)")
    ax.plot(xs, [r["open_share"] * 100 for r in tr], color="#facc15", lw=2.2, marker="s", label="Open-Book Reading")
    ax.plot(xs, [r["ev_share"] * 100 for r in tr], color="#2dd4bf", lw=2.0, ls="--", marker="v", label="Everyday Words")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Rung {i}\n(L~{r['mean_layer']:.0f})" for i, r in enumerate(tr)], color="white", fontsize=8)
    ax.set_title("Organized by Pure-Weight Tree Rung (0 = Broad Trunk -> 7 = Narrow Leaf)\nDoes Encyclopedia Pile Onto Narrow Leaves vs. Broad Reasoning Trunks?", color="white", fontsize=10, fontweight="bold")
    ax.set_ylabel("Share of Total Active Switch Energy (%)", color="#cbd5e1")
    ax.legend(fontsize=8, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="best")

    # 4B: Head-to-Head Axis AUROC (Human Layer vs Pure-Weight Tree & Pointer Axes!)
    ax = axes[0, 1]
    ax.grid(color="#334155", alpha=0.35, lw=0.6)
    aa = s3["axis_audit"]
    keys = [
        ("human_layer_early (-layer)", "Human Layer (Early)"),
        ("tree_dag_depth", "Tree DAG Depth"),
        ("tree_narrowness (-open_rate)", "Tree Narrowness (Leaf)"),
        ("tree_dead_end (-child_fanout)", "Tree Dead-End (Low Fanout)"),
        ("tree_cone_cohesion", "Tree Cone Cohesion"),
        ("tree_twin_strength", "Tree Twin Strength"),
        ("tree_rival_strength", "Tree Rival Strength"),
        ("pw_enc_bridge_coupling", "Pointer Wire -> Enc Heads"),
        ("pw_enc_beta_door_align", "Pointer Wire -> Beta Door"),
        ("pw_enc_vs_open_bridge_ratio", "Enc vs Open Pointer Ratio"),
        ("pw_exit_spikiness", "Vocab Exit Spikiness"),
        ("tree_composite_leaf_bridge_global", "Unified Tree+Pointer Leaf"),
    ]
    y_pos = np.arange(len(keys))
    v_all = [aa[k]["auc_all24_enc_vs_reas"] for k, _ in keys]
    v_e14 = [aa[k]["auc_L0_14_enc_vs_reas"] for k, _ in keys]
    h = 0.36
    ax.barh(y_pos - h / 2, v_all, h, color="#38bdf8", alpha=0.9, label="All 24 Blocks (Enc Sticker vs Reasoning)")
    ax.barh(y_pos + h / 2, v_e14, h, color="#f97316", alpha=0.9, label="Inside L0-14 Only (Enc Sticker vs Reasoning)")
    ax.axvline(0.5, color="#94a3b8", ls="--", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lab for _, lab in keys], color="white", fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0.25, 1.0)
    for i, (va, ve) in enumerate(zip(v_all, v_e14)):
        ax.text(max(va, ve) + 0.01, i, f"{va:.2f} / {ve:.2f}", color="white", va="center", fontsize=7.8)
    ax.set_title("Head-to-Head: Human Layer vs. Pure-Weight Tree & Pointer Axes\n(0.50 = Coin Flip, 1.00 = Perfect Clean Separation)", color="white", fontsize=10, fontweight="bold")
    ax.set_xlabel("Separation Score (AUROC)", color="#cbd5e1")
    ax.legend(fontsize=8, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="lower right")

    # 4C: Heads-as-Tree-Pointers Matrix (Do Enc Heads Point to a DIFFERENT Tree Branch than Open/Placeholder Heads?)
    ax = axes[1, 0]
    pm = s3["ptr_corr_matrix"]
    names = list(pm.keys())
    mat = np.array([[pm[ni][nj] for nj in names] for ni in names])
    im = ax.imshow(mat, cmap="coolwarm", vmin=-0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(names)))
    ax.set_yticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right", color="white", fontsize=7.5)
    ax.set_yticklabels(names, color="white", fontsize=7.5)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="black" if mat[i, j] > 0.45 else "white", fontsize=6.8)
    ax.set_title("Heads as Tree Pointers: Upstream Neuron-Tree Branch Overlap\n(Pure-Weight Correlation of Which L0-6 Neurons Feed Each Head)", color="white", fontsize=10, fontweight="bold")

    # 4D: Strictly Unseen Holdout Multi-Token Verification (Physical Sub-Tree Compression + Act-2 Heads!)
    ax = axes[1, 1]
    ax.grid(color="#334155", alpha=0.35, lw=0.6)
    ha = s3["holdout_arms"]
    arms = [
        ("Untouched", "Untouched\n(0%)"),
        ("Act2_Core6_Heads", "Act 2\n6 Heads"),
        ("Act2_Top16_Heads", "Act 2\n16 Heads"),
        ("Act1_PtrTreeBranch_10pct", "Act 1\nPtr10%"),
        ("TwoAct_PtrBranch10_Plus_Top16", "2-Act\nPtr10+16H"),
        ("TwoAct_PtrBranch20_Plus_Top16", "2-Act\nPtr20+16H"),
        ("TwoAct_PtrBranch30_Plus_Top16", "2-Act\nPtr30+16H"),
        ("Ctrl_Inverted_Trunks10", "Control:\nTrunks10%"),
    ]
    xs = np.arange(len(arms))
    triv_c10 = [ha[a]["holdout_trivia_c10"] * 100 for a, _ in arms]
    triv_f1 = [ha[a]["holdout_trivia_free1"] * 100 for a, _ in arms]
    open_c = [ha[a]["holdout_open_novel_c10"] * 100 for a, _ in arms]
    cf_c = [ha[a]["holdout_cf_override_c10"] * 100 for a, _ in arms]
    reas_g = [ha[a]["reasoning_gen_mean"] * 100 for a, _ in arms]
    ev_g = [ha[a]["everyday_gen"] * 100 for a, _ in arms]

    ax.plot(xs, triv_c10, color="#ef4444", lw=2.6, marker="o", label="Unseen Trivia 10-Way % (want -> 10%)")
    ax.plot(xs, triv_f1, color="#fb7185", lw=2.1, ls="--", marker="o", label="Unseen Trivia Free-Recall % (want -> 0%)")
    ax.plot(xs, open_c, color="#facc15", lw=2.3, marker="s", label="Unseen Open-Book Reading %")
    ax.plot(xs, cf_c, color="#fb923c", lw=2.0, ls=":", marker="D", label="Unseen Counterfactual Override %")
    ax.plot(xs, reas_g, color="#38bdf8", lw=2.5, marker="^", label="Multi-Token Reasoning Mean % (Logic/Math/Code)")
    ax.plot(xs, ev_g, color="#2dd4bf", lw=2.0, marker="v", label="Everyday Words Gen %")
    ax.axhline(10.0, color="#64748b", ls="--", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab in arms], color="white", fontsize=8)
    ax.set_ylim(-5, 108)
    ax.set_title("Strictly Unseen Holdout: Pure-Weight Tree-Branch Pruning + Pointer Heads\n(Exact Multi-Token Generation on Logic, Math, Code & Everyday)", color="white", fontsize=10, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", color="#cbd5e1")
    ax.legend(fontsize=7.3, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="lower left")

    plt.tight_layout()
    out_png = os.path.join(args.out_dir, "fig4_tree_rungs_and_head_pointers.png")
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Rendered:", out_png)


if __name__ == "__main__":
    main()
