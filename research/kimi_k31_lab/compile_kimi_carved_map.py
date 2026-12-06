#!/usr/bin/env python3
"""Full 93-Layer Pure-Weight Carved Atlas for `Kimi K3.1 Pro` (2.8T MoE) — Runs Locally in < 5s!

Analyzes ALL 8,928 attention heads (36.1B params), ALL 82,432 MoE router doors (2,723B params),
and ALL 565,248 Always-On Shared-Expert switches (12.2B params) purely from frozen weights
(`stage1_heads.npz`, `stage1_routers.npz`, `stage1_shared_switches.npz`, ZERO forward passes!)
to map Kimi K3.1 Pro's natural structural organs, self-carving boundaries, and redundancy pockets:

  1. Attention Spine Organ Map (`8,928` heads = `6,624` KDA + `2,304` Gated DSA):
       - Control-Bus Spine hubs (low writing beam width `o_erank` + low reading beam width `v_erank`),
       - Open-Book / Self-Anchor / Placeholder pointers (high `qk_self_align`, high `v_erank`),
       - Late Associative Memory-Bank head candidates (high `o_lm_top16_cos` + `o_lm_kurt`),
       - KDA Memory-Horizon spectrum (`exp(A_log)` & `dt_bias`: short local syntax vs long horizon),
       - Block-12 AttnRes periodicity check (do narrow Control-Bus hubs repeat at Layers 12, 24, 36, ...?).
  2. Macro-MoE Router Atlas (`82,432` routed experts across `92` MoE layers):
       - Natural redundancy pockets (router twin cosine > 0.60, 0.70, 0.80, 0.90),
       - Two-population test: Dictionary-pinned Cloud routers (`lm_top16_cos` / `lm_kurt` / `emb_top16_cos`)
         vs. Shared-Expert Sibling routers (`shared_gate_capture` / `shared_up_capture`),
       - Exact depth profile of Act-1 (early input-word pinning) vs. Act-2 (late output-word pinning)
         and the exact layer where the message-door (`shared_up`) vs. decision-door (`shared_gate`) flip occurs!
  3. Always-On Shared-Expert Switch Atlas (`565,248` switches across `92` layers):
       - Door asymmetry (`||W_up|| / ||W_gate||`, `cos(W_gate, W_up)`) and output-dictionary exit sharpness
         (`lm_top16_cos`, `lm_kurt`) across depth — testing whether the `12.2B` Always-On Shared Experts
         are 100% pure abstract backbone OR also contain late Act-2 associative-exit memory pockets!

Outputs:
  - `research/kimi_k31_lab/out/kimi_93layer_carved_atlas.json`
  - `research/kimi_k31_lab/out/fig0_93layer_pure_weight_atlas.png`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _midrank_pct(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    order = np.argsort(x, kind="mergesort")
    s = x[order]
    n = len(x)
    r = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s[j] == s[i]:
            j += 1
        r[order[i:j]] = (0.5 * (i + j - 1) + 0.5) / n
        i = j
    return r


def compile_atlas(out_dir: Path) -> Dict[str, Any]:
    h = np.load(out_dir / "stage1_heads.npz")
    r = np.load(out_dir / "stage1_routers.npz")
    s = np.load(out_dir / "stage1_shared_switches.npz")
    s1_json = json.loads((out_dir / "stage1_static_spine_xray.json").read_text(encoding="utf-8"))

    # =========================================================================
    # 1. ATTENTION SPINE ORGAN MAP (8,928 HEADS: 93 x 96)
    # =========================================================================
    o_er = h["o_erank"]          # [93, 96]
    v_er = h["v_erank"]          # [93, 96]
    qk = h["qk_self_align"]      # [93, 96]
    o_lm = h["o_lm_top16_cos"]   # [93, 96]
    o_lk = h["o_lm_kurt"]        # [93, 96]
    v_em = h["v_emb_top16_cos"]  # [93, 96]
    is_dsa = h["is_dsa"]         # [93, 96]
    kda_a = h["kda_exp_alog"]    # [93, 96] (NaN on DSA)
    h2h = h["prev_h2h_in_max"]   # [93, 96]

    # Pure-weight continuous organ scores (zero arbitrary constants: equal-weight rank averages!)
    ctrl_bus_score = 0.5 * (1.0 - _midrank_pct(o_er)) + 0.5 * (1.0 - _midrank_pct(v_er))
    mem_bank_score = 0.5 * _midrank_pct(o_lm) + 0.5 * _midrank_pct(o_lk)
    self_anchor_score = _midrank_pct(qk)

    ctrl_bus_2d = ctrl_bus_score.reshape(93, 96)
    mem_bank_2d = mem_bank_score.reshape(93, 96)

    # Check AttnRes block-12 boundary enrichment of narrow heads (o_erank < 40)
    narrow_mask = (o_er < 40.0)
    narrow_by_layer = narrow_mask.sum(axis=1)
    top_narrow_layers = sorted(
        [(int(l), int(narrow_by_layer[l]), round(float(o_er[l].min()), 2), "DSA" if int(is_dsa[l, 0]) else "KDA")
         for l in range(93) if narrow_by_layer[l] > 0],
        key=lambda x: (-x[1], x[2]),
    )

    # Late Memory-Bank head candidates (high o_lm_top16_cos AND o_lm_kurt)
    flat_mem_order = np.argsort(-mem_bank_score)
    top_mem_heads = []
    for idx in flat_mem_order[:25]:
        l, hid = divmod(int(idx), 96)
        top_mem_heads.append({
            "head": f"L{l:02d}_h{hid:02d}",
            "kind": "DSA" if int(is_dsa[l, hid]) else "KDA",
            "o_lm_top16_cos": round(float(o_lm[l, hid]), 4),
            "o_lm_kurt": round(float(o_lk[l, hid]), 1),
            "o_erank": round(float(o_er[l, hid]), 2),
            "qk_self": round(float(qk[l, hid]), 4),
        })

    # Memory-Bank head density by depth thirds (Early 0..30, Mid 31..61, Late 62..92)
    mem_p95_thr = float(np.quantile(mem_bank_score, 0.95))  # top 5% = 446 heads
    mem_top5_mask = (mem_bank_2d >= mem_p95_thr)
    head_anatomy = {
        "total_heads": 8928,
        "kda_heads": int((is_dsa == 0).sum()),
        "dsa_heads": int((is_dsa == 1).sum()),
        "narrow_beam_heads_o_erank_lt_40": int(narrow_mask.sum()),
        "narrow_beam_heads_o_erank_lt_20": int((o_er < 20.0).sum()),
        "top_narrow_hub_layers": top_narrow_layers[:12],
        "top5pct_memory_bank_heads_by_depth": {
            "early_0_30": int(mem_top5_mask[:31].sum()),
            "mid_31_61": int(mem_top5_mask[31:62].sum()),
            "late_62_92": int(mem_top5_mask[62:].sum()),
            "kda_share_pct": round(100.0 * float((mem_top5_mask & (is_dsa == 0)).sum()) / max(1, int(mem_top5_mask.sum())), 1),
            "dsa_share_pct": round(100.0 * float((mem_top5_mask & (is_dsa == 1)).sum()) / max(1, int(mem_top5_mask.sum())), 1),
        },
        "kda_vs_dsa_medians": {
            "kda_o_erank_med": round(float(np.median(o_er[is_dsa == 0])), 2),
            "dsa_o_erank_med": round(float(np.median(o_er[is_dsa == 1])), 2),
            "kda_qk_self_med": round(float(np.median(qk[is_dsa == 0])), 4),
            "dsa_qk_self_med": round(float(np.median(qk[is_dsa == 1])), 4),
            "kda_o_lm_med": round(float(np.median(o_lm[is_dsa == 0])), 4),
            "dsa_o_lm_med": round(float(np.median(o_lm[is_dsa == 1])), 4),
        },
        "top20_memory_bank_head_candidates": top_mem_heads[:20],
    }

    # =========================================================================
    # 2. MACRO-MOE ROUTER ATLAS (82,432 EXPERTS: Layers 1..92 x 896)
    # =========================================================================
    r_twin = r["top1_twin_cos"][1:]        # [92, 896]
    r_emb = r["emb_top16_cos"][1:]         # [92, 896]
    r_lm = r["lm_top16_cos"][1:]           # [92, 896]
    r_lk = r["lm_kurt"][1:]                # [92, 896]
    r_lat = r["latent_down_capture"][1:]   # [92, 896]
    r_shg = r["shared_gate_capture"][1:]   # [92, 896]
    r_shu = r["shared_up_capture"][1:]     # [92, 896]
    r_bias = r["e_bias"][1:]               # [92, 896]
    r_norm = r["norm"][1:]                 # [92, 896]

    # Exact redundancy census across all 82,432 routers
    redundancy_census = {
        "total_routed_experts": int(r_twin.size),
        "twin_cos_gt_0.50_pct": round(100.0 * float((r_twin > 0.50).mean()), 2),
        "twin_cos_gt_0.60_pct": round(100.0 * float((r_twin > 0.60).mean()), 2),
        "twin_cos_gt_0.70_pct": round(100.0 * float((r_twin > 0.70).mean()), 2),
        "twin_cos_gt_0.80_pct": round(100.0 * float((r_twin > 0.80).mean()), 2),
        "twin_cos_gt_0.90_pct": round(100.0 * float((r_twin > 0.90).mean()), 2),
        "by_depth_twin_cos_gt_0.60_pct": {
            "early_1_30": round(100.0 * float((r_twin[:30] > 0.60).mean()), 2),
            "mid_31_61": round(100.0 * float((r_twin[30:61] > 0.60).mean()), 2),
            "late_62_92": round(100.0 * float((r_twin[61:] > 0.60).mean()), 2),
        },
    }

    # Output-dictionary-pinned Act-2 Cloud Experts (r_lm > 0.15, 0.20, 0.25)
    dict_pinning = {
        "lm_top16_gt_0.15_count": int((r_lm > 0.15).sum()),
        "lm_top16_gt_0.20_count": int((r_lm > 0.20).sum()),
        "lm_top16_gt_0.25_count": int((r_lm > 0.25).sum()),
        "lm_top16_gt_0.15_by_depth": {
            "early_1_30": int((r_lm[:30] > 0.15).sum()),
            "mid_31_61": int((r_lm[30:61] > 0.15).sum()),
            "late_62_92": int((r_lm[61:] > 0.15).sum()),
        },
        "emb_top16_gt_0.10_by_depth": {
            "early_1_30": int((r_emb[:30] > 0.10).sum()),
            "mid_31_61": int((r_emb[30:61] > 0.10).sum()),
            "late_62_92": int((r_emb[61:] > 0.10).sum()),
        },
    }

    # Check the giant Layer-91/92 shared_up_capture spike: which layers have sh_up >> sh_gate?
    sh_up_med_by_layer = np.median(r_shu, axis=1)
    sh_gate_med_by_layer = np.median(r_shg, axis=1)
    sh_up_mean_by_layer = np.mean(r_shu, axis=1)
    sh_gate_mean_by_layer = np.mean(r_shg, axis=1)
    spike_layers = [
        {
            "layer": int(m + 1),
            "sh_up_mean": round(float(sh_up_mean_by_layer[m]), 2),
            "sh_up_median": round(float(sh_up_med_by_layer[m]), 2),
            "sh_up_max": round(float(r_shu[m].max()), 1),
            "sh_gate_mean": round(float(sh_gate_mean_by_layer[m]), 2),
            "lm_max": round(float(r_lm[m].max()), 4),
        }
        for m in np.argsort(-sh_up_mean_by_layer)[:10]
    ]

    # =========================================================================
    # 3. ALWAYS-ON SHARED-EXPERT SWITCH ATLAS (565,248 SWITCHES: 92 x 6,144)
    # =========================================================================
    sw_ratio = s["door_ratio_up_over_gate"][1:]   # [92, 6144]
    sw_cos = s["door_cos_gate_up"][1:]            # [92, 6144]
    sw_dnorm = s["down_norm"][1:]                 # [92, 6144]
    sw_lm = s["lm_top16_cos"][1:]                 # [92, 6144]
    sw_lk = s["lm_kurt"][1:]                      # [92, 6144]

    # Test Qwen3.5-2B Act-2 exit-sharpness law inside Kimi's 12.2B Always-On Shared Experts!
    sw_lm_p95 = float(np.quantile(sw_lm, 0.95))
    sw_sharp_mask = (sw_lm >= sw_lm_p95)  # top 5% = 28,262 sharpest dictionary-exit shared switches
    shared_switch_anatomy = {
        "total_shared_switches": int(sw_lm.size),
        "door_ratio_quantiles_p10_p50_p90": [round(float(x), 4) for x in np.quantile(sw_ratio, [0.10, 0.50, 0.90])],
        "door_cos_quantiles_p10_p50_p90": [round(float(x), 4) for x in np.quantile(sw_cos, [0.10, 0.50, 0.90])],
        "lm_top16_cos_by_depth_mean": {
            "early_1_30": round(float(sw_lm[:30].mean()), 4),
            "mid_31_61": round(float(sw_lm[30:61].mean()), 4),
            "late_62_92": round(float(sw_lm[61:].mean()), 4),
        },
        "lm_top16_cos_by_depth_p99": {
            "early_1_30": round(float(np.quantile(sw_lm[:30], 0.99)), 4),
            "mid_31_61": round(float(np.quantile(sw_lm[30:61], 0.99)), 4),
            "late_62_92": round(float(np.quantile(sw_lm[61:], 0.99)), 4),
        },
        "top5pct_sharp_exit_switches_by_depth": {
            "early_1_30": int(sw_sharp_mask[:30].sum()),
            "mid_31_61": int(sw_sharp_mask[30:61].sum()),
            "late_62_92": int(sw_sharp_mask[61:].sum()),
        },
        "corr_door_ratio_vs_lm_exit_late62_92": round(float(np.corrcoef(sw_ratio[61:].reshape(-1), sw_lm[61:].reshape(-1))[0, 1]), 4),
        "corr_door_cos_vs_lm_exit_late62_92": round(float(np.corrcoef(sw_cos[61:].reshape(-1), sw_lm[61:].reshape(-1))[0, 1]), 4),
        "corr_down_norm_vs_lm_exit_late62_92": round(float(np.corrcoef(sw_dnorm[61:].reshape(-1), sw_lm[61:].reshape(-1))[0, 1]), 4),
    }

    # =========================================================================
    # 4. RENDER 4-PANEL PURE-WEIGHT 93-LAYER ATLAS VISUAL
    # =========================================================================
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6), dpi=160)
    ls = [x for x in s1_json["layer_summaries"] if "router_erank" in x]
    layers = [x["layer"] for x in ls]

    # Panel A: 92-Layer Router Effective Rank + Twin Cosine + Block-12 AttnRes lines
    ax = axes[0, 0]
    ax.plot(layers, [x["router_erank"] for x in ls], color="#2563EB", lw=2.2, label="Router Effective Rank (of 896)")
    for b in range(12, 93, 12):
        ax.axvline(b, color="#94A3B8", ls=":", lw=1.0, alpha=0.7)
    ax.set_xlabel("MoE Layer (1..92)  [dotted = 12-layer AttnRes block boundary]")
    ax.set_ylabel("Effective Directions (out of 896)")
    ax.set_title("A. MoE Router Collapse Early/Mid vs. Explosion Late (82,432 Experts)")
    ax2 = ax.twinx()
    ax2.plot(layers, [x["router_top1_twin_cos_mean"] for x in ls], color="#F59E0B", lw=1.8, alpha=0.85, label="Mean Closest-Twin Cos")
    ax2.set_ylabel("Mean Closest-Twin Cosine", color="#D97706")
    ax2.grid(False)
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, fontsize=8.5, loc="upper left", frameon=True, facecolor="white")

    # Panel B: Act-1 Input-Word Pinning vs. Act-2 Output-Word Pinning (Routers & Shared Switches)
    ax = axes[0, 1]
    ax.plot(layers, np.quantile(r_emb, 0.99, axis=1), color="#0EA5E9", lw=2.0, label="Routed Experts: Input-Word Pinning (p99)")
    ax.plot(layers, np.quantile(r_lm, 0.99, axis=1), color="#EF4444", lw=2.2, label="Routed Experts: Output-Word Pinning (p99)")
    ax.plot(layers, np.quantile(sw_lm, 0.99, axis=1), color="#10B981", lw=2.0, ls="--", label="Shared Experts: Output-Word Pinning (p99)")
    for b in range(12, 93, 12):
        ax.axvline(b, color="#94A3B8", ls=":", lw=1.0, alpha=0.7)
    ax.set_xlabel("MoE Layer (1..92)")
    ax.set_ylabel("99th-Percentile Dictionary Cosine")
    ax.set_title("B. Two-Act Pure-Weight Law: Early Input Words -> Late Output Clouds")
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    # Panel C: Attention Spine Organ Map (93 Layers x 96 Heads) — Narrow Control-Bus & Late Memory-Bank
    ax = axes[1, 0]
    all_l = np.arange(93)
    ax.bar(all_l, narrow_by_layer, color="#2563EB", alpha=0.85, label="Narrow Control-Bus Heads (beam < 40)")
    ax.bar(all_l, mem_top5_mask.sum(axis=1), bottom=narrow_by_layer, color="#EF4444", alpha=0.75, label="Top-5% Output-Sharp Memory-Bank Heads")
    for b in range(12, 93, 12):
        ax.axvline(b, color="#475569", ls=":", lw=1.0, alpha=0.6)
    ax.set_xlabel("Layer (0..92)")
    ax.set_ylabel("Head Count (out of 96 per layer)")
    ax.set_title("C. 8,928-Head Attention Spine: Layer-12 Control Hub & Late Memory Heads")
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    # Panel D: Router-to-Shared-Expert Door Alignment (Decision Gate vs. Message Up Door)
    ax = axes[1, 1]
    ax.plot(layers, sh_gate_med_by_layer, color="#2563EB", lw=2.0, label="Median Router -> Shared Decision Door")
    ax.plot(layers, sh_up_med_by_layer, color="#EF4444", lw=2.0, label="Median Router -> Shared Message Door")
    ax.axhline(1.0, color="#64748B", ls="--", lw=1.2, label="Random isotropic baseline (1.0x)")
    ax.set_yscale("log")
    ax.set_xlabel("MoE Layer (1..92)")
    ax.set_ylabel("Enrichment Over Random (log scale)")
    ax.set_title("D. How Routed Experts Couple to Always-On Shared Expert Doors")
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    fig.suptitle("Kimi K3.1 Pro (2.8T) — Complete 93-Layer Pure-Weight Structural Atlas (Zero Forward Passes)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "fig0_93layer_pure_weight_atlas.png", bbox_inches="tight")
    plt.close(fig)

    atlas = {
        "attention_spine_8928_heads": head_anatomy,
        "moe_routers_82432_experts": {
            "redundancy_census": redundancy_census,
            "dictionary_pinning": dict_pinning,
            "top10_shared_up_spike_layers": spike_layers,
        },
        "shared_experts_565248_switches": shared_switch_anatomy,
    }
    (out_dir / "kimi_93layer_carved_atlas.json").write_text(json.dumps(atlas, indent=2), encoding="utf-8")
    return atlas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="research/kimi_k31_lab/out")
    args = ap.parse_args()
    res = compile_atlas(Path(args.out_dir))
    print(json.dumps(res, indent=2))
