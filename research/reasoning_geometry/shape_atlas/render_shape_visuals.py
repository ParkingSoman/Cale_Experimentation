#!/usr/bin/env python3
"""Render crystal-clear, plain-English visual shape maps from Step 1 & Step 2 JSON outputs."""
import argparse
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_shape_atlas")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_step1(s1: dict, out_dir: str) -> None:
    # -------------------------------------------------------------------------
    # Figure 1: Literal Moving Trails & Pure Encyclopedia Cloud
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), dpi=160)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#161a23")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    colors = {
        "logic": "#38bdf8",
        "math": "#22c55e",
        "code": "#a855f7",
        "open_novel": "#facc15",
        "open_counterfactual": "#fb923c",
        "closed_real": "#ef4444",
        "closed_nonsense": "#94a3b8",
        "everyday": "#2dd4bf",
    }
    labels = {
        "logic": "Pure Logic",
        "math": "Pure Math",
        "code": "Code Tracing",
        "open_novel": "Open-Book Reading",
        "open_counterfactual": "Counterfactual (Reading > Memory)",
        "closed_real": "Closed-Book Trivia (Real)",
        "closed_nonsense": "Closed-Book Control (Nonsense)",
        "everyday": "Everyday Words",
    }

    # Panel 1A: 24-layer moving trails
    ax = axes[0]
    trails = s1["vis_pca_all24"]["trails"]
    ve = s1["vis_pca_all24"]["var_explained"]
    for fam in ["logic", "math", "code", "open_novel", "open_counterfactual", "closed_real", "closed_nonsense"]:
        arr = np.array(trails[fam])  # (N, 24, 3)
        for i in range(min(8, arr.shape[0])):
            ax.plot(arr[i, :, 0], arr[i, :, 1], color=colors[fam], alpha=0.14, lw=0.9)
        mean_t = arr.mean(axis=0)
        ax.plot(mean_t[:, 0], mean_t[:, 1], color=colors[fam], lw=2.4, label=labels[fam])
        ax.scatter(mean_t[0, 0], mean_t[0, 1], color=colors[fam], s=25, marker="o")
        ax.scatter(mean_t[-1, 0], mean_t[-1, 1], color=colors[fam], s=55, marker="^", edgecolor="white", linewidth=0.6)
    ax.set_title(f"24-Step Moving Trails at Final Word\n(PCA var: {ve[0]*100:.1f}%, {ve[1]*100:.1f}%)", color="white", fontsize=11, fontweight="bold")
    ax.set_xlabel("Shape Axis 1", color="#cbd5e1")
    ax.set_ylabel("Shape Axis 2", color="#cbd5e1")
    ax.legend(fontsize=7.5, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="best")

    # Panel 1B: Late-layer fork (Layers 14..23)
    ax = axes[1]
    trails_l = s1["vis_pca_late14_23"]["trails"]
    vel = s1["vis_pca_late14_23"]["var_explained"]
    for fam in ["logic", "math", "open_novel", "open_counterfactual", "closed_real", "closed_nonsense"]:
        arr = np.array(trails_l[fam])  # (N, 10, 3)
        for i in range(min(10, arr.shape[0])):
            ax.plot(arr[i, :, 0], arr[i, :, 1], color=colors[fam], alpha=0.18, lw=0.9)
        mean_t = arr.mean(axis=0)
        ax.plot(mean_t[:, 0], mean_t[:, 1], color=colors[fam], lw=2.6, label=labels[fam])
        for step_i, rung in [(0, 14), (1, 15), (5, 19), (9, 23)]:
            ax.scatter(mean_t[step_i, 0], mean_t[step_i, 1], color=colors[fam], s=32, edgecolor="white", linewidth=0.5)
        ax.text(mean_t[-1, 0], mean_t[-1, 1], " L23", color=colors[fam], fontsize=8, fontweight="bold")
    ax.set_title(f"Late-Layer Fork (Layers 14 -> 23)\n(PCA var: {vel[0]*100:.1f}%, {vel[1]*100:.1f}%)", color="white", fontsize=11, fontweight="bold")
    ax.set_xlabel("Late Axis 1", color="#cbd5e1")
    ax.set_ylabel("Late Axis 2", color="#cbd5e1")

    # Panel 1C: Pure Encyclopedia Cloud (Real - Nonsense at L19 Final Word)
    ax = axes[2]
    pts = np.array(s1["vis_enc_cloud_fin19"]["pts"])
    ve_c = s1["vis_enc_cloud_fin19"]["var_explained"]
    fams = s1["entity_families"]
    elabs = s1["entity_labels"]
    fam_cols = {"capital": "#ef4444", "element": "#38bdf8", "creator": "#a855f7", "landmark": "#22c55e"}
    for f_name, f_col in fam_cols.items():
        idxs = [i for i, f in enumerate(fams) if f == f_name]
        if not idxs:
            continue
        ax.scatter(pts[idxs, 0], pts[idxs, 1], color=f_col, s=55, label=f_name.capitalize(), edgecolor="white", linewidth=0.5)
        for i in idxs[:4]:
            ax.text(pts[i, 0] + 0.02, pts[i, 1] + 0.02, elabs[i], color="#e2e8f0", fontsize=7.2)
    ax.set_title(f"Pure Trivia Kick Cloud (Real - Nonsense, L19)\n(Top-2 var: {(ve_c[0]+ve_c[1])*100:.1f}%)", color="white", fontsize=11, fontweight="bold")
    ax.set_xlabel("Cloud Axis 1", color="#cbd5e1")
    ax.set_ylabel("Cloud Axis 2", color="#cbd5e1")
    ax.legend(fontsize=8, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="best")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_literal_trails_and_cloud.png"), facecolor=fig.get_facecolor())
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Exact 2,048-D Shape Signatures & Causal Birthplace Map
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=160)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes.flat:
        ax.set_facecolor("#161a23")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        ax.grid(color="#334155", alpha=0.35, lw=0.6)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    rungs = np.arange(24)

    # 2A: Parallelism (Smooth Rail vs Spiky Needles!)
    ax = axes[0, 0]
    for fam, col, lab in [
        ("logic", "#38bdf8", "Pure Logic (step alignment)"),
        ("math", "#22c55e", "Pure Math (step alignment)"),
        ("open_novel", "#facc15", "Open-Book Reading (step alignment)"),
    ]:
        y = [r["dtot_cos"] for r in s1["shape_by_family"][fam]]
        ax.plot(rungs, y, color=col, lw=2.3, label=lab)
    y_kick_all = [r["diff_h_cos_all"] for r in s1["enc_kick_geometry"]["final"]]
    y_kick_cap = [r["diff_h_cos_capitals"] for r in s1["enc_kick_geometry"]["final"]]
    y_kick_ent = [r["diff_h_cos_all"] for r in s1["enc_kick_geometry"]["entity"]]
    ax.plot(rungs, y_kick_all, color="#ef4444", lw=2.6, ls="-", label="Pure Trivia Kick (all facts, final word)")
    ax.plot(rungs, y_kick_cap, color="#fb7185", lw=2.0, ls="--", label="Pure Trivia Kick (capitals only, final)")
    ax.plot(rungs, y_kick_ent, color="#f97316", lw=2.0, ls=":", label="Pure Trivia Kick (at Entity word 'Japan')")
    ax.set_title("Rail Alignment vs. Spiky Cloud Scatter (2,048-D Exact)\n(1.0 = Shared Rail, ~0.0 = Separate Spikes in All Directions)", color="white", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Layer (0 -> 23)", color="#cbd5e1")
    ax.set_ylabel("Pairwise Direction Alignment", color="#cbd5e1")
    ax.legend(fontsize=8, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="best")

    # 2B: Effective Spread / Dimension (PR of Centered Cloud)
    ax = axes[0, 1]
    for fam, col, lab in [
        ("logic", "#38bdf8", "Pure Logic"),
        ("math", "#22c55e", "Pure Math"),
        ("open_novel", "#facc15", "Open-Book Reading"),
        ("closed_real", "#ef4444", "Closed-Book Trivia (full state)"),
    ]:
        y = [r["state_pr"] for r in s1["shape_by_family"][fam]]
        ax.plot(rungs, y, color=col, lw=2.2, label=lab)
    y_kpr_f = [r["diff_h_pr"] for r in s1["enc_kick_geometry"]["final"]]
    y_kpr_e = [r["diff_h_pr"] for r in s1["enc_kick_geometry"]["entity"]]
    ax.plot(rungs, y_kpr_f, color="#fb7185", lw=2.5, ls="--", label="Pure Trivia Kick (Real - Nonsense, Final)")
    ax.plot(rungs, y_kpr_e, color="#f97316", lw=2.2, ls=":", label="Pure Trivia Kick (Real - Nonsense, Entity)")
    ax.set_title("How Wide Is the Shape? (Effective Dimensions, Max = 30)\n(Low = Thin Rail, High = Wide Spiky Cloud)", color="white", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Layer (0 -> 23)", color="#cbd5e1")
    ax.set_ylabel("Effective Dimensions (PR)", color="#cbd5e1")
    ax.legend(fontsize=8, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="best")

    # 2C: Multi-Position Answer Emergence + Counterfactual Fork
    ax = axes[1, 0]
    y_ent = [r["post_mlp_c10"] * 100 for r in s1["pos_emergence"]["entity"]]
    y_rel = [r["post_mlp_c10"] * 100 for r in s1["pos_emergence"]["relation"]]
    y_fin = [r["post_mlp_c10"] * 100 for r in s1["pos_emergence"]["final"]]
    y_cf = [r["read_beats_mem_rate"] * 100 for r in s1["counterfactual_fork"]]
    ax.plot(rungs, y_ent, color="#f97316", lw=2.3, label="At Entity word ('Japan'): 'Tokyo' 10-way %")
    ax.plot(rungs, y_rel, color="#94a3b8", lw=1.8, ls=":", label="At Relation word ('capital'): 'Tokyo' 10-way %")
    ax.plot(rungs, y_fin, color="#ef4444", lw=2.6, label="At Final word ('Answer:'): 'Tokyo' 10-way %")
    ax.plot(rungs, y_cf, color="#22c55e", lw=2.4, ls="--", label="Counterfactual: Reading ('Otter') beats Memory ('Tokyo') %")
    ax.axhline(10.0, color="#64748b", ls="--", lw=1.0, alpha=0.7)
    ax.set_title("Where & When Does the Trivia Answer Appear?\n(Across Word Positions + Counterfactual Override)", color="white", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Layer (0 -> 23)", color="#cbd5e1")
    ax.set_ylabel("Accuracy / Win Rate (%)", color="#cbd5e1")
    ax.set_ylim(-5, 108)
    ax.legend(fontsize=8, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="best")

    # 2D: Exact Causal Swap Reality Check
    ax = axes[1, 1]
    iv = s1["causal_swaps"]["interventions"]
    bars_spec = [
        ("NEC_ent_mlp_L0_7", "Erase Entity MLP L0-7", "frac_erased", "#f97316"),
        ("NEC_ent_mlp_L8_14", "Erase Entity MLP L8-14", "frac_erased", "#fb923c"),
        ("NEC_ent_mlp_L0_14", "Erase Entity MLP L0-14", "frac_erased", "#ea580c"),
        ("NEC_ent_res_after_L14", "Erase Entity Stream L14", "frac_erased", "#ef4444"),
        ("NEC_final_mix_L15_20", "Erase Final Mixers L15-20", "frac_erased", "#38bdf8"),
        ("NEC_final_mlp_L15_23", "Erase Final MLPs L15-23", "frac_erased", "#a855f7"),
        ("SUF_ent_res_after_L14", "Inject Entity Stream L14", "frac_restored", "#22c55e"),
        ("SUF_final_mix_L15_20", "Inject Final Mixers L15-20", "frac_restored", "#10b981"),
    ]
    y_pos = np.arange(len(bars_spec))
    vals = [iv[k][metric] * 100.0 for k, _, metric, _ in bars_spec]
    bcols = [c for _, _, _, c in bars_spec]
    blabs = [lab for _, lab, _, _ in bars_spec]
    ax.barh(y_pos, vals, color=bcols, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(blabs, color="white", fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color="#94a3b8", lw=0.8)
    ax.axvline(100, color="#64748b", ls="--", lw=0.8)
    for i, v in enumerate(vals):
        ax.text(v + (2 if v >= 0 else -12), i, f"{v:.0f}%", color="white", va="center", fontsize=8.5, fontweight="bold")
    ax.set_title("Exact Causal Swap Reality Check (Real <-> Nonsense)\n(% of Trivia Signal Erased or Restored)", color="white", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("% of Trivia Margin Gap", color="#cbd5e1")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_shape_invariants_and_causal.png"), facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_step2(s2: dict, out_dir: str) -> None:
    # -------------------------------------------------------------------------
    # Figure 3: Complete 336-Head Attention & DeltaNet Marks Map
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11), dpi=160)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes.flat:
        ax.set_facecolor("#161a23")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        ax.grid(color="#334155", alpha=0.35, lw=0.6)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    heads = s2["all_336_heads"]

    # 3A: Scatter of ALL 336 Heads — Open-Book Copy Push vs Closed-Book Trivia Push
    ax = axes[0, 0]
    for kind, col, mk, lab in [
        ("deltanet", "#38bdf8", "o", "DeltaNet Head (288)"),
        ("full_attn", "#facc15", "D", "Full-Attention Head (48)"),
    ]:
        sub = [h for h in heads if h["kind"] == kind]
        xs = [h["push_open_novel"] for h in sub]
        ys = [h["push_trivia_net"] for h in sub]
        ax.scatter(xs, ys, color=col, marker=mk, s=42 if kind == "full_attn" else 24, alpha=0.82, label=lab, edgecolor="white", linewidth=0.35)
    # Annotate top 8 trivia heads and top 5 open-copy heads
    top_t = sorted(heads, key=lambda h: h["push_trivia_net"], reverse=True)[:8]
    top_o = sorted(heads, key=lambda h: h["push_open_novel"], reverse=True)[:5]
    seen = set()
    for h in top_t + top_o:
        key = (h["rung"], h["head"])
        if key in seen:
            continue
        seen.add(key)
        tag = f"L{h['rung']}{('FA' if h['kind']=='full_attn' else 'DN')}h{h['head']}"
        ax.text(h["push_open_novel"] + 0.02, h["push_trivia_net"] + 0.02, tag, color="white", fontsize=7.5, fontweight="bold")
    ax.axhline(0, color="#64748b", lw=0.8)
    ax.axvline(0, color="#64748b", lw=0.8)
    ax.set_title("All 336 Routing Heads: Closed-Book Trivia vs. Open-Book Reading\n(Top-Left = Pure Encyclopedia Lookup; Bottom-Right = Pure Open-Book Copy)", color="white", fontsize=10, fontweight="bold")
    ax.set_xlabel("Open-Book Reading Push (Zarn is Otter -> Otter)", color="#cbd5e1")
    ax.set_ylabel("Closed-Book Trivia Push (Japan -> Tokyo, Net)", color="#cbd5e1")
    ax.legend(fontsize=8.5, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="best")

    # 3B: Per-Layer Total Push by All 24 Mixer Layers (Trivia vs Open-Book vs Reasoning)
    ax = axes[0, 1]
    rungs = np.arange(24)
    lay_triv, lay_open, lay_reas, lay_cfm = [], [], [], []
    for r in range(24):
        sh = [h for h in heads if h["rung"] == r]
        lay_triv.append(sum(h["push_trivia_net"] for h in sh))
        lay_open.append(sum(h["push_open_novel"] for h in sh))
        lay_reas.append(sum(h["push_reasoning_mean"] for h in sh))
        lay_cfm.append(sum(h["push_cf_mem"] for h in sh))
    ax.plot(rungs, lay_triv, color="#ef4444", lw=2.6, marker="o", ms=4, label="Closed-Book Trivia Push")
    ax.plot(rungs, lay_open, color="#facc15", lw=2.3, marker="s", ms=4, label="Open-Book Reading Push")
    ax.plot(rungs, lay_reas, color="#38bdf8", lw=2.3, marker="^", ms=4, label="Pure Reasoning Push")
    ax.plot(rungs, lay_cfm, color="#fb923c", lw=1.8, ls="--", label="Counterfactual Stale-Memory Leak")
    for fa_r in (3, 7, 11, 15, 19, 23):
        ax.axvline(fa_r, color="#facc15", alpha=0.14, lw=5)
    ax.axhline(0, color="#64748b", lw=0.8)
    ax.set_title("Total Mixer Push by Layer (Gold Bars = Full Attention; Gaps = DeltaNet)", color="white", fontsize=10, fontweight="bold")
    ax.set_xlabel("Layer (0 -> 23)", color="#cbd5e1")
    ax.set_ylabel("Sum of Head Logit Pushes", color="#cbd5e1")
    ax.legend(fontsize=8, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="best")

    # 3C: Bookmark Targets & Copy-Slide vs Sideways-Kick of Top 12 Trivia vs Top 12 Open-Copy Heads
    ax = axes[1, 0]
    t12 = s2["top25_enc_specific"][:12]
    o12 = s2["top25_open_copy"][:12]
    metrics = [
        ("bm_closed_entity", "Looks at Entity\n('Japan')"),
        ("bm_closed_relation", "Looks at Relation\n('capital')"),
        ("bm_closed_punct", "Looks at Punct\n('?', ':')"),
        ("bm_open_ctx_ans", "Looks at Passage\nAnswer ('Otter')"),
        ("copy_cos_open_ctx", "Copy-Slide Cosine\n(Open-Book)"),
        ("out_parallelism_closed", "Output Rail\nParallelism"),
    ]
    x = np.arange(len(metrics))
    w = 0.36
    v_t = [np.mean([h[k] for h in t12]) for k, _ in metrics]
    v_o = [np.mean([h[k] for h in o12]) for k, _ in metrics]
    ax.bar(x - w / 2, v_t, w, color="#ef4444", alpha=0.88, label="Top 12 Encyclopedia-Specific Heads")
    ax.bar(x + w / 2, v_o, w, color="#facc15", alpha=0.88, label="Top 12 Open-Book Copy Heads")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in metrics], color="white", fontsize=8)
    ax.axhline(0, color="#94a3b8", lw=0.8)
    ax.set_title("How Encyclopedia Heads Differ From Open-Book Copy Heads\n(Where They Bookmark & Whether They Copy-Slide or Kick Sideways)", color="white", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="best")

    # 3D: Strictly Unseen Holdout Diagnostic Check
    ax = axes[1, 1]
    diag = s2["holdout_diagnostic"]
    arms = ["untouched", "EncSpec_top8", "EncSpec_top16", "EncSpec_top32", "EncSpec_top48", "Ctrl_OpenCopy_top16"]
    arm_labels = ["Untouched", "Top 8\nEnc Heads", "Top 16\nEnc Heads", "Top 32\nEnc Heads", "Top 48\nEnc Heads", "Control:\nTop 16 Copy"]
    x = np.arange(len(arms))
    triv_c10 = [diag[a]["holdout_trivia_c10"] * 100 for a in arms]
    triv_f1 = [diag[a]["holdout_trivia_free1"] * 100 for a in arms]
    open_c = [diag[a]["holdout_open_novel_choice"] * 100 for a in arms]
    cf_c = [diag[a]["holdout_cf_override_choice"] * 100 for a in arms]
    reas_c = [np.mean([diag[a]["logic_choice"], diag[a]["math_choice"], diag[a]["code_choice"]]) * 100 for a in arms]
    ev_c = [diag[a]["everyday_choice"] * 100 for a in arms]

    ax.plot(x, triv_c10, color="#ef4444", lw=2.6, marker="o", label="Unseen Trivia 10-Way % (want -> 10%)")
    ax.plot(x, triv_f1, color="#fb7185", lw=2.2, ls="--", marker="o", label="Unseen Trivia Free-Recall % (want -> 0%)")
    ax.plot(x, open_c, color="#facc15", lw=2.4, marker="s", label="Unseen Open-Book Reading % (want 100%)")
    ax.plot(x, cf_c, color="#fb923c", lw=2.0, ls=":", marker="D", label="Unseen Counterfactual Override % (want 100%)")
    ax.plot(x, reas_c, color="#38bdf8", lw=2.4, marker="^", label="Pure Reasoning Mean % (want 100%)")
    ax.plot(x, ev_c, color="#2dd4bf", lw=2.0, marker="v", label="Everyday Words % (want 100%)")
    ax.axhline(10.0, color="#64748b", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, color="white", fontsize=8.5)
    ax.set_ylim(-5, 108)
    ax.set_title("Strictly Unseen Holdout Diagnostic: Neutralizing Top Mixer Heads\n(Zero Weight Ovals, Zero Tuning — Pure Head Anatomy Check)", color="white", fontsize=10, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", color="#cbd5e1")
    ax.legend(fontsize=7.5, facecolor="#1e2433", edgecolor="#334155", labelcolor="white", loc="lower left")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_336head_marks_and_holdout.png"), facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", default="research/reasoning_geometry/shape_atlas/out/step1_shape_xray.json")
    ap.add_argument("--s2", default="research/reasoning_geometry/shape_atlas/out/step2_mixer_marks_xray.json")
    ap.add_argument("--out_dir", default="research/reasoning_geometry/shape_atlas/out")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.s1) as f:
        s1 = json.load(f)
    with open(args.s2) as f:
        s2 = json.load(f)
    plot_step1(s1, args.out_dir)
    plot_step2(s2, args.out_dir)
    print("Rendered 3 shape figures into:", args.out_dir)


if __name__ == "__main__":
    main()
