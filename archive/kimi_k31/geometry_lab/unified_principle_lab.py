#!/usr/bin/env python3
"""Zero-Silo, Zero-Label Unified Geometry Lab for Kimi K3.1 Pro (2.78T).

Runs 100% locally on CPU in seconds using ONLY undifferentiated `Half A` (720 prompts,
zero ring/domain/entity labels) for discovery, then grades EVERY geometric law completely
blind on `Half B` (720 prompts, including 40 matched Counterfactual-vs-Trivia twins).
`Holdout` (360 prompts) is NEVER touched.

Six core geometric experiments:
  1. Single Unified Geometric Law Shootout (Thought-Sphere Dispersion, Prompt Breadth,
     Undifferentiated Graph Flow Continuity, Thinking-vs-Reading Funnel, Static Weights).
  2. 0% -> Core "Helicopter Blades" Connected Path Walk & Intrinsic Knife-Edge Detection.
  3. Falsifiable Test: One Unified Domain-Invariant Core vs. Domain-Specific Silos
     (are "code-only" / "math-only" / "chat-only" branches real paths or domain clouds?).
  4. MoE Dissolution Check (does MoE collapse into an always-on core once clouds vanish?).
  5. Pure Geometric Attention Bookmarks + "Deep Reasoning = Reasoning + Bookmarks" test.
  6. Unified Organic Parameter Anatomy across Heads (36.2B), Shared Switches (12.2B),
     and Routed Branches (2,722.7B) — breaking the "untouchable 57B spine" illusion.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from atlas_loader import (  # noqa: E402
    BlindEvalView,
    DiscoveryView,
    KimiUnifiedAtlas,
    N_BRANCHES_PER_STEP,
    N_HEADS_PER_STEP,
    N_SHARED_PER_STEP,
    N_STEPS_ALL,
    N_STEPS_MOE,
    PARAMS_LATENT_DOORWAYS,
    PARAMS_PER_ROUTED_BRANCH,
    PARAMS_WORD_DICT,
    auroc_exact,
    rank_standardize,
    set_exact_determinism,
    spearman_exact,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "out" / "geometry_lab"


# =============================================================================
# 1. Pure Undifferentiated Geometric Primitives (Strictly Half A, Zero Labels!)
# =============================================================================
def compute_thought_dispersion(
    act: np.ndarray,      # [P, ..., U] non-negative prompt activities on Half A
    h_unit: np.ndarray,   # [P, D] unit-normalized h_final on Half A
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact pure-geometric prompt-manifold invariants for any unit array.

    For each unit u with non-negative prompt profile x_u in R^P:
      - `mean_mass`:   mean_p x_{u,p}
      - `eff_breadth`: (sum_p x)^2 / (P * sum_p x^2) in [0, 1]  (1 = fires evenly everywhere)
      - `kurtosis`:    mean(x^4) / mean(x^2)^2                  (high = prickly spike!)
      - `d_thought`:   1 - || sum_p (x_{u,p} / sum x_u) * z_p ||^2 in [0, 1]
                       (high = fires across maximally distant thoughts; low = narrow topic/fact cloud!)
    Note: units that never fire (`sum x <= eps`) get `d_thought = 0.0`, `eff_breadth = 0.0`.
    """
    P = act.shape[0]
    orig_shape = act.shape[1:]
    X = act.reshape(P, -1).astype(np.float64)  # [P, N]
    N = X.shape[1]

    s1 = X.sum(axis=0)
    s2 = (X * X).sum(axis=0)
    s4 = ((X * X) ** 2).sum(axis=0)

    mean_mass = s1 / float(P)
    eff_breadth = np.where(s2 > eps, (s1 * s1) / (float(P) * np.maximum(s2, eps)), 0.0)
    m2 = s2 / float(P)
    m4 = s4 / float(P)
    kurtosis = np.where(m2 > eps, m4 / np.maximum(m2 * m2, eps), float(P))

    # Exact weighted centroid norm^2 in Kimi's 7168D thought sphere without allocating [N, D] at once
    # || (X^T @ Z) / s1 ||^2 computed in clean column chunks -> fast & tiny RAM!
    Z = h_unit.astype(np.float32)  # [P, 7168]
    d_thought = np.zeros(N, dtype=np.float64)
    chunk = 4096
    for st in range(0, N, chunk):
        ed = min(N, st + chunk)
        Xc = X[:, st:ed].astype(np.float32)  # [P, C]
        s1c = s1[st:ed]
        # Normalized weights Wc [C, P]
        inv_s1 = np.where(s1c > eps, 1.0 / np.maximum(s1c, eps), 0.0).astype(np.float32)
        Wc = (Xc * inv_s1[None, :]).T  # [C, P]
        centroids = Wc @ Z  # [C, 7168]
        norm2 = np.sum(centroids.astype(np.float64) ** 2, axis=1)
        active = s1c > eps
        # Note: because prompts in Z share a slight global mean direction, we also compute
        # centered thought-sphere dispersion separately below; raw sphere dispersion stays in [0, 1].
        d_thought[st:ed] = np.where(active, np.clip(1.0 - norm2, 0.0, 1.0), 0.0)

    return (
        mean_mass.reshape(orig_shape),
        eff_breadth.reshape(orig_shape),
        kurtosis.reshape(orig_shape),
        d_thought.reshape(orig_shape),
    )


def compute_centered_thought_dispersion(
    act: np.ndarray,      # [P, ..., U]
    h_centered_unit: np.ndarray,  # [P, D] mean-centered then unit-normalized h_final on Half A
    eps: float = 1e-12,
) -> np.ndarray:
    """Thought-sphere dispersion AFTER centering out the shared prompt mean (removes global prompt DC!)."""
    _, _, _, d_c = compute_thought_dispersion(act, h_centered_unit, eps=eps)
    return d_c


def build_undifferentiated_branch_graph(
    W_all: np.ndarray,   # [P, 92, 896] Half A undifferentiated all-tokens
    W_ans: np.ndarray,   # [P, 92, 896] Half A undifferentiated answer-step
) -> Dict[str, Any]:
    """Build 100% label-free step-to-step transition & co-firing graph from Half A trajectories.

    Returns forward/backward multi-hop highway flow centrality, local transition entropy,
    intrinsic continuous graph depth, and top-K edges for the 0% -> Core connected walk.
    """
    P, S, E = W_all.shape
    # Combine answer-step thinking + all-token reading cleanly (50/50 normalized per prompt)
    # and also track answer-step-only transition flow separately!
    top_k = 16
    trans_idx_ans = np.zeros((S - 1, E, top_k), dtype=np.uint16)
    trans_val_ans = np.zeros((S - 1, E, top_k), dtype=np.float32)
    trans_idx_all = np.zeros((S - 1, E, top_k), dtype=np.uint16)
    trans_val_all = np.zeros((S - 1, E, top_k), dtype=np.float32)

    out_deg_ans = np.zeros((S, E), dtype=np.float64)
    in_deg_ans = np.zeros((S, E), dtype=np.float64)
    out_ent_ans = np.zeros((S, E), dtype=np.float64)
    in_ent_ans = np.zeros((S, E), dtype=np.float64)

    out_deg_all = np.zeros((S, E), dtype=np.float64)
    in_deg_all = np.zeros((S, E), dtype=np.float64)
    out_ent_all = np.zeros((S, E), dtype=np.float64)

    # Forward-backward multi-step highway flow continuity (exact Markov flow along 92 steps)
    fwd_flow_ans = np.zeros((S, E), dtype=np.float64)
    bwd_flow_ans = np.zeros((S, E), dtype=np.float64)
    fwd_flow_all = np.zeros((S, E), dtype=np.float64)
    bwd_flow_all = np.zeros((S, E), dtype=np.float64)

    # Initialize forward mass from actual step-0 undifferentiated activity
    fwd_flow_ans[0] = W_ans[:, 0, :].sum(axis=0)
    fwd_flow_ans[0] /= max(fwd_flow_ans[0].sum(), 1e-12)
    fwd_flow_all[0] = W_all[:, 0, :].sum(axis=0)
    fwd_flow_all[0] /= max(fwd_flow_all[0].sum(), 1e-12)

    T_ans_list: List[np.ndarray] = []
    T_all_list: List[np.ndarray] = []

    for s in range(S - 1):
        # T[i, j] = sum_p W[p, s, i] * W[p, s+1, j]
        Ta = (W_ans[:, s, :].T @ W_ans[:, s + 1, :]).astype(np.float64)  # [E, E]
        Tl = (W_all[:, s, :].T @ W_all[:, s + 1, :]).astype(np.float64)  # [E, E]
        T_ans_list.append(Ta)
        T_all_list.append(Tl)

        rs_a = Ta.sum(axis=1)
        cs_a = Ta.sum(axis=0)
        out_deg_ans[s] = rs_a
        in_deg_ans[s + 1] = cs_a

        rs_l = Tl.sum(axis=1)
        cs_l = Tl.sum(axis=0)
        out_deg_all[s] = rs_l
        in_deg_all[s + 1] = cs_l

        # Normalized transition entropy (high = feeds many downstream branches = main highway;
        # low = narrow 1-to-1 clique/sub-forest lock-in!)
        pa = np.divide(Ta, np.maximum(rs_a[:, None], 1e-12))
        out_ent_ans[s] = -np.sum(np.where(pa > 1e-12, pa * np.log(np.maximum(pa, 1e-12)), 0.0), axis=1)
        pa_in = np.divide(Ta, np.maximum(cs_a[None, :], 1e-12))
        in_ent_ans[s + 1] = -np.sum(np.where(pa_in > 1e-12, pa_in * np.log(np.maximum(pa_in, 1e-12)), 0.0), axis=0)

        pl = np.divide(Tl, np.maximum(rs_l[:, None], 1e-12))
        out_ent_all[s] = -np.sum(np.where(pl > 1e-12, pl * np.log(np.maximum(pl, 1e-12)), 0.0), axis=1)

        # Forward Markov propagation along highway
        nxt_a = fwd_flow_ans[s] @ pa
        fwd_flow_ans[s + 1] = nxt_a / max(nxt_a.sum(), 1e-12)
        nxt_l = fwd_flow_all[s] @ pl
        fwd_flow_all[s + 1] = nxt_l / max(nxt_l.sum(), 1e-12)

        # Store top-k edges for fast 0% -> Core connected walk
        idx_a = np.argpartition(-Ta, top_k, axis=1)[:, :top_k]
        val_a = np.take_along_axis(Ta, idx_a, axis=1)
        ord_a = np.argsort(-val_a, axis=1)
        trans_idx_ans[s] = np.take_along_axis(idx_a, ord_a, axis=1).astype(np.uint16)
        trans_val_ans[s] = np.take_along_axis(val_a, ord_a, axis=1).astype(np.float32)

        idx_l = np.argpartition(-Tl, top_k, axis=1)[:, :top_k]
        val_l = np.take_along_axis(Tl, idx_l, axis=1)
        ord_l = np.argsort(-val_l, axis=1)
        trans_idx_all[s] = np.take_along_axis(idx_l, ord_l, axis=1).astype(np.uint16)
        trans_val_all[s] = np.take_along_axis(val_l, ord_l, axis=1).astype(np.float32)

    # Backward Markov propagation from terminal step S-1 -> 0
    bwd_flow_ans[S - 1] = W_ans[:, S - 1, :].sum(axis=0)
    bwd_flow_ans[S - 1] /= max(bwd_flow_ans[S - 1].sum(), 1e-12)
    bwd_flow_all[S - 1] = W_all[:, S - 1, :].sum(axis=0)
    bwd_flow_all[S - 1] /= max(bwd_flow_all[S - 1].sum(), 1e-12)

    for s in range(S - 2, -1, -1):
        Ta = T_ans_list[s]
        cs_a = np.maximum(Ta.sum(axis=0), 1e-12)
        pb_a = Ta / cs_a[None, :]  # columns sum to 1
        prv_a = pb_a @ bwd_flow_ans[s + 1]
        bwd_flow_ans[s] = prv_a / max(prv_a.sum(), 1e-12)

        Tl = T_all_list[s]
        cs_l = np.maximum(Tl.sum(axis=0), 1e-12)
        pb_l = Tl / cs_l[None, :]
        prv_l = pb_l @ bwd_flow_all[s + 1]
        bwd_flow_all[s] = prv_l / max(prv_l.sum(), 1e-12)

    # Through-highway flow = geometric mean of forward arrival & backward continuation!
    # Dead-end clouds have low backward continuation; entry-only bursts have low forward continuity.
    thru_flow_ans = np.sqrt(np.maximum(fwd_flow_ans * bwd_flow_ans, 0.0))
    thru_flow_all = np.sqrt(np.maximum(fwd_flow_all * bwd_flow_all, 0.0))

    # Spectral leading highway eigenvector per step (co-firing cohesion across undifferentiated prompts)
    cofire_lead_ans = np.zeros((S, E), dtype=np.float64)
    cofire_lead_all = np.zeros((S, E), dtype=np.float64)
    for s in range(S):
        # Power iteration on W^T W (exact leading right singular vector, positive by Perron-Frobenius!)
        Xa = W_ans[:, s, :].astype(np.float64)
        v = Xa.mean(axis=0)
        vn = np.linalg.norm(v)
        if vn > 1e-12:
            v = v / vn
            for _ in range(15):
                u = Xa @ v
                v = Xa.T @ u
                vn = np.linalg.norm(v)
                if vn > 1e-12:
                    v = v / vn
            cofire_lead_ans[s] = np.abs(v)

        Xl = W_all[:, s, :].astype(np.float64)
        v = Xl.mean(axis=0)
        vn = np.linalg.norm(v)
        if vn > 1e-12:
            v = v / vn
            for _ in range(15):
                u = Xl @ v
                v = Xl.T @ u
                vn = np.linalg.norm(v)
                if vn > 1e-12:
                    v = v / vn
            cofire_lead_all[s] = np.abs(v)

    return {
        "trans_idx_ans": trans_idx_ans,
        "trans_val_ans": trans_val_ans,
        "trans_idx_all": trans_idx_all,
        "trans_val_all": trans_val_all,
        "thru_flow_ans": thru_flow_ans,
        "thru_flow_all": thru_flow_all,
        "out_ent_ans": out_ent_ans,
        "in_ent_ans": in_ent_ans,
        "out_ent_all": out_ent_all,
        "cofire_lead_ans": cofire_lead_ans,
        "cofire_lead_all": cofire_lead_all,
    }


# =============================================================================
# 2. Blind Half-B Grading Rulers (NEVER Seen During Discovery!)
# =============================================================================
def build_blind_rulers(blind: BlindEvalView) -> Dict[str, Any]:
    """Compute exact Half-B ground-truth preference targets & Half-A->Half-B oracle ceilings."""
    # Rings:
    # 0: ring1a_abstract, 1: ring1b_openbook, 2: ring1c_tools_json,
    # 3: ring2a_math_cot, 4: ring2b_code_trace, 5: ring3_coding_craft,
    # 6: ring4_encyclopedia, 7: ring5_multilingual, 8: ring6_chat_longctx
    REAS = [0, 1, 2, 3, 4]
    KNOW = [5, 6]

    def _pref(cat_arr: np.ndarray) -> np.ndarray:
        """Exact log-ratio Reasoning vs Knowledge preference on [..., 9, U] array."""
        # Normalize each ring to sum=1 per step so prompt length never biases comparison
        rn = cat_arr / np.maximum(cat_arr.sum(axis=-1, keepdims=True), 1e-12)
        r_m = rn[..., REAS, :].mean(axis=-2)
        k_m = rn[..., KNOW, :].mean(axis=-2)
        eps = 1e-6
        return np.log((r_m + eps) / (k_m + eps))

    # 1. Routed branches [92, 896]
    b_exp_all_pref = _pref(blind.cat_exp_w_all)
    b_exp_fin_pref = _pref(blind.cat_exp_w_fin)
    a_exp_all_pref = _pref(blind.oracle_half_a_cat_exp_w_all)
    a_exp_fin_pref = _pref(blind.oracle_half_a_cat_exp_w_fin)

    # Pure Matched Twin-Swap ruler on the 40 Half-B Counterfactual (ring1b) vs Trivia (ring4) pairs!
    cf_idx = np.array([p[0] for p in blind.twin_pairs], dtype=np.int32)
    tr_idx = np.array([p[1] for p in blind.twin_pairs], dtype=np.int32)
    eps_t = 1e-5
    b_exp_twin_ans_pref = np.log(
        (blind.branch_ans[cf_idx].mean(axis=0) + eps_t)
        / (blind.branch_ans[tr_idx].mean(axis=0) + eps_t)
    )
    b_exp_twin_all_pref = np.log(
        (blind.branch_all[cf_idx].mean(axis=0) + eps_t)
        / (blind.branch_all[tr_idx].mean(axis=0) + eps_t)
    )

    # 2. Universal Cross-Ring Consistency ruler on Half B:
    # A unit that fires consistently across ALL 5 reasoning rings AND does NOT collapse on counterfactuals
    # vs. a unit that fires ONLY in 1 narrow ring (whether trivia, craft, or single-domain jargon)!
    rn_b_all = blind.cat_exp_w_all / np.maximum(blind.cat_exp_w_all.sum(axis=-1, keepdims=True), 1e-12)
    rn_b_fin = blind.cat_exp_w_fin / np.maximum(blind.cat_exp_w_fin.sum(axis=-1, keepdims=True), 1e-12)
    # Cross-ring participation across the 9 rings on Half B (how many of the 9 rings share this branch?)
    s1_9 = rn_b_fin.sum(axis=1)
    s2_9 = (rn_b_fin ** 2).sum(axis=1)
    b_exp_ring_breadth_fin = np.where(s2_9 > 1e-18, (s1_9 * s1_9) / np.maximum(s2_9, 1e-18), 0.0)  # in [0, 9]

    # 3. Attention heads [93, 96]
    b_head_all_pref = _pref(blind.head_ring_all)
    b_head_fin_pref = _pref(blind.head_ring_fin)
    a_head_all_pref = _pref(blind.oracle_half_a_head_ring_all)
    a_head_fin_pref = _pref(blind.oracle_half_a_head_ring_fin)
    b_head_twin_ans_pref = np.log(
        (blind.head_ans[cf_idx].mean(axis=0) + eps_t)
        / (blind.head_ans[tr_idx].mean(axis=0) + eps_t)
    )

    # 4. Shared switches [92, 6144]
    b_sh_all_pref = _pref(blind.shared_ring_all)
    b_sh_fin_pref = _pref(blind.shared_ring_fin)
    a_sh_all_pref = _pref(blind.oracle_half_a_shared_ring_all)
    a_sh_fin_pref = _pref(blind.oracle_half_a_shared_ring_fin)

    # Compute exact Half-A -> Half-B supervised oracle ceilings!
    def _top_vs_bot_auroc(score: np.ndarray, target: np.ndarray, q: float = 0.20) -> float:
        s = score.reshape(-1)
        t = target.reshape(-1)
        hi = np.quantile(t, 1.0 - q)
        lo = np.quantile(t, q)
        mask = (t >= hi) | (t <= lo)
        return auroc_exact(s[mask], t[mask] >= hi)

    return {
        "b_exp_all_pref": b_exp_all_pref,
        "b_exp_fin_pref": b_exp_fin_pref,
        "b_exp_twin_ans_pref": b_exp_twin_ans_pref,
        "b_exp_twin_all_pref": b_exp_twin_all_pref,
        "b_exp_ring_breadth_fin": b_exp_ring_breadth_fin,
        "b_head_all_pref": b_head_all_pref,
        "b_head_fin_pref": b_head_fin_pref,
        "b_head_twin_ans_pref": b_head_twin_ans_pref,
        "b_sh_all_pref": b_sh_all_pref,
        "b_sh_fin_pref": b_sh_fin_pref,
        "oracle_ceilings": {
            "branch_all_spearman": round(spearman_exact(a_exp_all_pref, b_exp_all_pref), 4),
            "branch_fin_spearman": round(spearman_exact(a_exp_fin_pref, b_exp_fin_pref), 4),
            "branch_all_top20_auroc": round(_top_vs_bot_auroc(a_exp_all_pref, b_exp_all_pref), 4),
            "branch_fin_top20_auroc": round(_top_vs_bot_auroc(a_exp_fin_pref, b_exp_fin_pref), 4),
            "head_all_spearman": round(spearman_exact(a_head_all_pref, b_head_all_pref), 4),
            "head_fin_spearman": round(spearman_exact(a_head_fin_pref, b_head_fin_pref), 4),
            "shared_all_spearman": round(spearman_exact(a_sh_all_pref, b_sh_all_pref), 4),
            "shared_fin_spearman": round(spearman_exact(a_sh_fin_pref, b_sh_fin_pref), 4),
        },
        "a_exp_all_pref": a_exp_all_pref,
        "a_exp_fin_pref": a_exp_fin_pref,
        "a_head_fin_pref": a_head_fin_pref,
        "a_sh_fin_pref": a_sh_fin_pref,
        "rn_b_all": rn_b_all,
        "rn_b_fin": rn_b_fin,
        "cf_idx": cf_idx,
        "tr_idx": tr_idx,
    }


def _grade_law_on_branches(
    score: np.ndarray,
    rulers: Dict[str, Any],
    active_mask_fin: np.ndarray,
) -> Dict[str, Any]:
    """Grade one label-free branch score [92, 896] blindly on Half B."""
    s = np.asarray(score, dtype=np.float64)
    # 1. All 82,432 branches
    sp_all = spearman_exact(s, rulers["b_exp_all_pref"])
    sp_fin = spearman_exact(s, rulers["b_exp_fin_pref"])
    sp_twin_ans = spearman_exact(s, rulers["b_exp_twin_ans_pref"])
    sp_ring_br = spearman_exact(s, rulers["b_exp_ring_breadth_fin"])

    # 2. Active answer-step branches only (excludes dead zero-count branches that tie at 0!)
    m = active_mask_fin
    sp_fin_act = spearman_exact(s[m], rulers["b_exp_fin_pref"][m])
    sp_twin_act = spearman_exact(s[m], rulers["b_exp_twin_ans_pref"][m])

    # 3. Top-20% vs Bottom-20% Reasoning vs Knowledge AUROC (on all & active)
    def _auroc_q(sc: np.ndarray, tgt: np.ndarray, q: float = 0.20) -> float:
        hi = np.quantile(tgt, 1.0 - q)
        lo = np.quantile(tgt, q)
        mk = (tgt >= hi) | (tgt <= lo)
        return auroc_exact(sc[mk], tgt[mk] >= hi)

    auc_all = _auroc_q(s.reshape(-1), rulers["b_exp_all_pref"].reshape(-1))
    auc_fin_act = _auroc_q(s[m], rulers["b_exp_fin_pref"][m])
    auc_twin_act = _auroc_q(s[m], rulers["b_exp_twin_ans_pref"][m])

    # 4. Blind Half-B mass separation when keeping top-K% of ALL 82,432 branches globally (NO layer boxes!)
    flat_s = s.reshape(-1)
    order = np.argsort(-flat_s, kind="mergesort")
    tot = flat_s.size
    keep_5pct = np.zeros(tot, dtype=bool)
    keep_5pct[order[: int(round(0.05 * tot))]] = True
    k5 = keep_5pct.reshape(N_STEPS_MOE, N_BRANCHES_PER_STEP)

    rn_fin = rulers["rn_b_fin"]  # [92, 9, 896] normalized per step & ring
    rn_all = rulers["rn_b_all"]
    reas_fin_5 = float(rn_fin[:, [0, 1, 2, 3, 4], :][:, :, :].sum(axis=-1).mean())  # = 1.0
    _ = reas_fin_5
    # Retained routing mass on Half B at global 5% kept (4,122 branches = ~136B routed)
    ret_reas_fin_5 = float(np.sum(rn_fin[:, [0, 1, 2, 3, 4], :] * k5[:, None, :]) / (N_STEPS_MOE * 5))
    ret_know_fin_5 = float(np.sum(rn_fin[:, [5, 6], :] * k5[:, None, :]) / (N_STEPS_MOE * 2))
    ret_reas_all_5 = float(np.sum(rn_all[:, [0, 1, 2, 3, 4], :] * k5[:, None, :]) / (N_STEPS_MOE * 5))
    ret_know_all_5 = float(np.sum(rn_all[:, [5, 6], :] * k5[:, None, :]) / (N_STEPS_MOE * 2))

    # Also at global 1% kept (824 branches = ~27.2B routed -> straight inside <30B zone!)
    keep_1pct = np.zeros(tot, dtype=bool)
    keep_1pct[order[: int(round(0.01 * tot))]] = True
    k1 = keep_1pct.reshape(N_STEPS_MOE, N_BRANCHES_PER_STEP)
    ret_reas_fin_1 = float(np.sum(rn_fin[:, [0, 1, 2, 3, 4], :] * k1[:, None, :]) / (N_STEPS_MOE * 5))
    ret_know_fin_1 = float(np.sum(rn_fin[:, [5, 6], :] * k1[:, None, :]) / (N_STEPS_MOE * 2))

    return {
        "spearman_all": round(sp_all, 4),
        "spearman_fin_all82k": round(sp_fin, 4),
        "spearman_fin_active": round(sp_fin_act, 4),
        "spearman_twin_ans_active": round(sp_twin_act, 4),
        "spearman_ring_breadth_9rings": round(sp_ring_br, 4),
        "auroc_all_top20": round(auc_all, 4),
        "auroc_fin_active_top20": round(auc_fin_act, 4),
        "auroc_twin_active_top20": round(auc_twin_act, 4),
        "global_1pct_ret_reas_fin": round(ret_reas_fin_1, 4),
        "global_1pct_ret_know_fin": round(ret_know_fin_1, 4),
        "global_5pct_ret_reas_fin": round(ret_reas_fin_5, 4),
        "global_5pct_ret_know_fin": round(ret_know_fin_5, 4),
        "global_5pct_ret_reas_all": round(ret_reas_all_5, 4),
        "global_5pct_ret_know_all": round(ret_know_all_5, 4),
    }


# =============================================================================
# 3. 0% -> Core "Helicopter Blades" Connected Walk & Knife-Edge Curve
# =============================================================================
def run_zero_to_core_walk(
    disc: DiscoveryView,
    blind: BlindEvalView,
    rulers: Dict[str, Any],
    unified_branch_score: np.ndarray,   # [92, 896] pure undifferentiated score
    d_thought_centered: np.ndarray,     # [92, 896] pure thought-sphere dispersion
    kurt_ans: np.ndarray,               # [92, 896] prompt spikiness
    graph: Dict[str, Any],
) -> Dict[str, Any]:
    """Start at 0% empty and grow outward strictly by ONE global unified priority (NO layer quotas!).

    Also runs a strictly Graph-Connected Helicopter-Blades walk seeded from the top 0.1%
    highest-flow universal trunk and expanding along strongest undifferentiated step-to-step
    transition edges, checking whether graph-connected growth beats or matches global growth!
    """
    S, E = N_STEPS_MOE, N_BRANCHES_PER_STEP
    tot = S * E
    rn_fin = rulers["rn_b_fin"]  # [92, 9, 896]
    rn_all = rulers["rn_b_all"]
    cf_ans = blind.branch_ans[rulers["cf_idx"]]  # [40, 92, 896]
    tr_ans = blind.branch_ans[rulers["tr_idx"]]  # [40, 92, 896]

    # Global zero-layer-box ranking from 0% -> 100%
    global_order = np.argsort(-unified_branch_score.reshape(-1), kind="mergesort")

    # Graph-connected Helicopter-Blades order:
    # Seed top-1 node per step on the universal trunk (92 seed nodes = 0.11%), then greedily
    # expand along the highest (transition_flow * unified_score) frontier!
    # For blazing <0.3s execution in pure Python/NumPy, compute each node's connected-path
    # affinity via 4 hops of bidirectional diffusion on the undifferentiated transition graph!
    t_idx = graph["trans_idx_ans"]  # [91, 896, 16]
    t_val = graph["trans_val_ans"]  # [91, 896, 16]
    # Seed from top 0.5% purest universal trunk nodes (zero labels!)
    seed_thresh = np.quantile(unified_branch_score, 0.995)
    seed_pot = np.where(unified_branch_score >= seed_thresh, np.maximum(unified_branch_score, 0.0) + 1.0, 0.0)
    pot = seed_pot.copy()
    for _ in range(6):
        nxt = seed_pot.copy()
        for s in range(S - 1):
            # Forward pull from s -> s+1 and backward pull from s+1 -> s along top-16 edges
            w = t_val[s]  # [896, 16]
            ws = np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            wn = w / ws
            # Forward scatter into s+1
            src_mass = pot[s][:, None] * wn  # [896, 16]
            np.add.at(nxt[s + 1], t_idx[s].reshape(-1), src_mass.reshape(-1))
            # Backward gather from s+1 into s
            dst_pot = pot[s + 1][t_idx[s]]  # [896, 16]
            nxt[s] += (wn * dst_pot).sum(axis=1)
        # Normalize per step to prevent exponential drift across 92 steps
        step_max = np.maximum(nxt.max(axis=1, keepdims=True), 1e-12)
        pot = nxt / step_max
    # Connected Helicopter-Blades priority: path reachability from trunk * local universal geometry
    heli_score = 0.5 * rank_standardize(pot) + 0.5 * rank_standardize(unified_branch_score)
    heli_order = np.argsort(-heli_score.reshape(-1), kind="mergesort")

    # Evaluate both curves across fine logarithmic fractions from 0% -> 100%
    fracs = [0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.0]

    def _trace_curve(order: np.ndarray) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        prev_k = 0
        mask_flat = np.zeros(tot, dtype=bool)
        h_a_ans = disc.branch_ans  # [720, 92, 896] intrinsic Half-A flow!
        h_a_all = disc.branch_all
        tot_a_ans = float(h_a_ans.sum())
        tot_a_all = float(h_a_all.sum())
        d_flat = d_thought_centered.reshape(-1)
        k_flat = kurt_ans.reshape(-1)

        for fr in fracs:
            k_keep = max(1, int(round(fr * tot)))
            new_slice = order[prev_k:k_keep]
            mask_flat[new_slice] = True
            prev_k = k_keep
            m2d = mask_flat.reshape(S, E)

            # Intrinsic Half-A metrics (ZERO labels!): flow retained & frontier prickliness
            intr_ans_ret = float((h_a_ans * m2d[None, :, :]).sum() / max(tot_a_ans, 1e-12))
            intr_all_ret = float((h_a_all * m2d[None, :, :]).sum() / max(tot_a_all, 1e-12))
            frontier_disp = float(d_flat[new_slice].mean()) if new_slice.size > 0 else 0.0
            frontier_kurt = float(np.median(k_flat[new_slice])) if new_slice.size > 0 else 0.0

            # Blind Half-B per-ring retained answer-step & all-token routing weight
            ring_ret_fin = {
                blind.rings[r]: round(float((rn_fin[:, r, :] * m2d).sum() / S), 4)
                for r in range(9)
            }
            reas_fin = float(np.mean([ring_ret_fin[blind.rings[r]] for r in [0, 1, 2, 3, 4]]))
            know_fin = float(np.mean([ring_ret_fin[blind.rings[r]] for r in [5, 6]]))
            reas_all = float((rn_all[:, [0, 1, 2, 3, 4], :] * m2d[:, None, :]).sum() / (S * 5))
            know_all = float((rn_all[:, [5, 6], :] * m2d[:, None, :]).sum() / (S * 2))

            # Blind Half-B matched Counterfactual vs Trivia twin retention
            cf_ret = float((cf_ans * m2d[None, :, :]).sum() / max(cf_ans.sum(), 1e-12))
            tr_ret = float((tr_ans * m2d[None, :, :]).sum() / max(tr_ans.sum(), 1e-12))

            # Per-depth-band distribution (purely diagnostic — zero layer quotas were used!)
            k_early = float(m2d[:30].sum() / 30.0)
            k_mid = float(m2d[30:61].sum() / 31.0)
            k_late = float(m2d[61:].sum() / 31.0)

            rows.append({
                "keep_frac": fr,
                "n_branches": k_keep,
                "avg_per_step": round(k_keep / float(S), 2),
                "routed_params_B": round(k_keep * PARAMS_PER_ROUTED_BRANCH / 1e9, 2),
                "early_mid_late_avg": [round(k_early, 1), round(k_mid, 1), round(k_late, 1)],
                "intrinsic_half_a_ans_flow": round(intr_ans_ret, 4),
                "intrinsic_half_a_all_flow": round(intr_all_ret, 4),
                "frontier_thought_dispersion": round(frontier_disp, 4),
                "frontier_median_kurtosis": round(frontier_kurt, 2),
                "blind_b_reas_fin": round(reas_fin, 4),
                "blind_b_know_fin": round(know_fin, 4),
                "blind_b_reas_all": round(reas_all, 4),
                "blind_b_know_all": round(know_all, 4),
                "blind_b_twin_cf_ans": round(cf_ret, 4),
                "blind_b_twin_triv_ans": round(tr_ret, 4),
                "blind_b_per_ring_fin": ring_ret_fin,
            })
        return rows

    global_curve = _trace_curve(global_order)
    heli_curve = _trace_curve(heli_order)

    # Detect intrinsic Knife-Edge (maximum marginal intrinsic flow per parameter BEFORE frontier dispersion drops!)
    # Specifically: sharpest knee on (intrinsic_half_a_ans_flow - keep_frac)
    knee_idx = int(np.argmax([r["intrinsic_half_a_ans_flow"] - r["keep_frac"] for r in heli_curve]))
    return {
        "global_unified_curve": global_curve,
        "helicopter_connected_curve": heli_curve,
        "intrinsic_knife_edge_row": heli_curve[knee_idx],
        "heli_score": heli_score,
    }


# =============================================================================
# 4. Falsifiable Test: One Unified Core vs. Domain-Specific Silos
# =============================================================================
def run_unified_vs_silos_test(
    disc: DiscoveryView,
    blind: BlindEvalView,
    rulers: Dict[str, Any],
    d_thought_c: np.ndarray,
    eff_breadth_ans: np.ndarray,
    kurt_ans: np.ndarray,
    static_exit_spike: np.ndarray,
) -> Dict[str, Any]:
    """Directly test the user's insight:
    Are branches exclusive to one human domain ('code-only', 'math-only', 'chat-only', 'multilingual-only')
    geometrically like Reasoning Paths, OR geometrically like Encyclopedia Clouds (low dispersion, high spike)?
    """
    # Use Blind Half-B normalized per-ring answer-step mass [92, 9, 896] to inspect EVERY ring's
    # exclusive vs. universal branches — while measuring their pure Half-A geometric signatures!
    rn = rulers["rn_b_fin"]  # [92, 9, 896]
    tot_9 = rn.sum(axis=1)   # [92, 896]
    active = tot_9 > 1e-6

    # Share of each branch's activity falling inside each single ring [92, 9, 896]
    ring_share = np.divide(rn, np.maximum(tot_9[:, None, :], 1e-12))
    max_ring_share = ring_share.max(axis=1)  # [92, 896] in [1/9, 1.0]
    dom_ring = np.argmax(ring_share, axis=1) # [92, 896] in 0..8

    # Effective number of rings each branch participates in (on Half B): 1 = pure 1-ring silo, 9 = universal!
    s2 = (ring_share ** 2).sum(axis=1)
    eff_n_rings = np.where(active, 1.0 / np.maximum(s2, 1e-12), 0.0)

    # Compare geometric signatures (measured STRICTLY on undifferentiated Half A!) across:
    #   (a) Universal Core branches (active across >= 5.0 effective rings on Half B)
    #   (b) Broad Shared branches (3.0 to 5.0 rings)
    #   (c) Narrow 1-Domain Silo branches (dominant ring share >= 0.65 -> broken down by WHICH ring!)
    def _geom_profile(mask: np.ndarray) -> Dict[str, Any]:
        n = int(mask.sum())
        if n == 0:
            return {"count": 0}
        return {
            "count": n,
            "pct_of_active": round(100.0 * n / max(int(active.sum()), 1), 2),
            "half_a_thought_dispersion_mean": round(float(d_thought_c[mask].mean()), 4),
            "half_a_prompt_breadth_mean": round(float(eff_breadth_ans[mask].mean()), 4),
            "half_a_kurtosis_median": round(float(np.median(kurt_ans[mask])), 2),
            "static_exit_spikiness_mean": round(float(static_exit_spike[mask].mean()), 4),
            "half_b_ans_mass_share": round(float(tot_9[mask].sum() / max(tot_9.sum(), 1e-12)), 4),
        }

    universal_mask = active & (eff_n_rings >= 5.0)
    shared_mid_mask = active & (eff_n_rings >= 3.0) & (eff_n_rings < 5.0)
    narrow_any_mask = active & (max_ring_share >= 0.65)

    per_ring_silos: Dict[str, Any] = {}
    for r_i, r_name in enumerate(blind.rings):
        m_silo = narrow_any_mask & (dom_ring == r_i)
        per_ring_silos[r_name] = _geom_profile(m_silo)

    # Also measure: HOW MUCH of each of the 9 rings' answer-step routing weight is carried
    # purely by the Universal Core (eff_n_rings >= 5.0) vs. Narrow 1-Domain Silos!
    mass_split_by_ring: Dict[str, Any] = {}
    for r_i, r_name in enumerate(blind.rings):
        r_tot = float(rn[:, r_i, :].sum())
        m_u = float(rn[:, r_i, :][universal_mask].sum() / max(r_tot, 1e-12))
        m_m = float(rn[:, r_i, :][shared_mid_mask].sum() / max(r_tot, 1e-12))
        m_s = float(rn[:, r_i, :][narrow_any_mask].sum() / max(r_tot, 1e-12))
        mass_split_by_ring[r_name] = {
            "universal_ge5rings_share": round(m_u, 4),
            "mid_3to5rings_share": round(m_m, 4),
            "narrow_1domain_silo_share": round(m_s, 4),
        }

    # Intrinsic Dimensionality (SVD effective rank) of the 720 undifferentiated Half-A trajectories
    # across the top 2% universal branches vs. the rest!
    # Reshape branch_ans [720, 92*896] -> compute Gram [720, 720] in chunks (super fast!)
    flat_ans = disc.branch_ans.reshape(disc.n_prompts, -1)
    u_score = rank_standardize(d_thought_c) + rank_standardize(eff_breadth_ans)
    top2_mask = u_score.reshape(-1) >= np.quantile(u_score, 0.98)
    X_core = flat_ans[:, top2_mask].astype(np.float64)
    X_rest = flat_ans[:, ~top2_mask].astype(np.float64)

    def _gram_erank(X: np.ndarray) -> Tuple[float, float]:
        Xc = X - X.mean(axis=0, keepdims=True)
        G = Xc @ Xc.T
        ev = np.maximum(np.linalg.eigvalsh(0.5 * (G + G.T)), 0.0)
        tot_ev = float(ev.sum())
        if tot_ev <= 1e-24:
            return 1.0, 0.0
        p = ev / tot_ev
        p = p[p > 1e-15]
        erank = float(math.exp(-float(np.sum(p * np.log(p)))))
        top10_var = float(np.sort(ev)[::-1][:10].sum() / tot_ev)
        return round(erank, 2), round(top10_var, 4)

    core_erank, core_top10 = _gram_erank(X_core)
    rest_erank, rest_top10 = _gram_erank(X_rest)

    return {
        "universal_core_ge5rings": _geom_profile(universal_mask),
        "shared_mid_3to5rings": _geom_profile(shared_mid_mask),
        "all_narrow_1domain_silos_ge65pct": _geom_profile(narrow_any_mask),
        "per_ring_narrow_silos": per_ring_silos,
        "mass_split_by_ring": mass_split_by_ring,
        "intrinsic_trajectory_erank": {
            "top2pct_universal_core_erank": core_erank,
            "top2pct_universal_core_top10_var": core_top10,
            "remaining_98pct_clouds_erank": rest_erank,
            "remaining_98pct_clouds_top10_var": rest_top10,
        },
    }


# =============================================================================
# 5. MoE Dissolution & Always-On Core Check
# =============================================================================
def run_moe_dissolution_test(
    blind: BlindEvalView,
    unified_branch_score: np.ndarray,
) -> Dict[str, Any]:
    """Test whether MoE dissolves into an always-on core as we zoom into the Universal Core.

    Measures on Blind Half-B Reasoning prompts (Ring 1+2, 400 prompts):
      - Mean duty cycle (% of prompts firing each kept branch)
      - Mean pairwise Jaccard overlap of active Core branches between two DIFFERENT prompts
      - Mean active Core branches per prompt (out of 16 active routed slots/step)
    """
    S, E = N_STEPS_MOE, N_BRANCHES_PER_STEP
    tot = S * E
    order = np.argsort(-unified_branch_score.reshape(-1), kind="mergesort")

    # Select Half-B prompts across distinct reasoning rings (0..4) vs trivia (6)
    reas_p = np.flatnonzero(np.isin(blind.prompt_ring_idx, [0, 1, 2, 3, 4]))  # 400 prompts
    # Pick 40 cross-ring pairs (e.g., Abstract vs Math, Math vs Code, Abstract vs OpenBook)
    ring_lists = {r: np.flatnonzero(blind.prompt_ring_idx == r) for r in range(9)}
    cross_pairs: List[Tuple[int, int]] = []
    for k in range(20):
        cross_pairs.append((int(ring_lists[0][k]), int(ring_lists[3][k])))  # Abstract vs Math
        cross_pairs.append((int(ring_lists[0][k]), int(ring_lists[4][k])))  # Abstract vs Code
        cross_pairs.append((int(ring_lists[3][k]), int(ring_lists[4][k])))  # Math vs Code
        cross_pairs.append((int(ring_lists[1][k]), int(ring_lists[2][k])))  # OpenBook vs Tools

    B_ans = blind.branch_ans[reas_p] > 0  # [400, 92, 896] bool
    B_all = blind.branch_all[reas_p] > 0  # [400, 92, 896] bool

    rows: List[Dict[str, Any]] = []
    for fr in (0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 1.0):
        k_keep = max(1, int(round(fr * tot)))
        m = np.zeros(tot, dtype=bool)
        m[order[:k_keep]] = True
        m2d = m.reshape(S, E)

        # Duty cycle of kept branches across the 400 Half-B reasoning prompts
        duty_ans = B_ans[:, m2d].mean(axis=0)  # [k_keep]
        duty_all = B_all[:, m2d].mean(axis=0)  # [k_keep]

        # Active kept slots per step per prompt (untouched Kimi routes top-16 per token!)
        active_slots_ans = float(B_ans[:, m2d].sum(axis=1).mean() / S)
        # Weight retained out of 1.0 per step
        w_ret_ans = float((blind.branch_ans[reas_p] * m2d[None, :, :]).sum() / (reas_p.size * S))

        # Cross-ring pairwise Jaccard overlap on kept branches!
        jacc_ans_list = []
        jacc_all_list = []
        for p1, p2 in cross_pairs:
            a1 = (blind.branch_ans[p1] > 0)[m2d]
            a2 = (blind.branch_ans[p2] > 0)[m2d]
            inter = int(np.logical_and(a1, a2).sum())
            union = int(np.logical_or(a1, a2).sum())
            jacc_ans_list.append(inter / max(union, 1))

            l1 = (blind.branch_all[p1] > 0)[m2d]
            l2 = (blind.branch_all[p2] > 0)[m2d]
            jacc_all_list.append(int(np.logical_and(l1, l2).sum()) / max(int(np.logical_or(l1, l2).sum()), 1))

        rows.append({
            "keep_frac": fr,
            "n_branches": k_keep,
            "avg_per_step": round(k_keep / float(S), 2),
            "routed_params_B": round(k_keep * PARAMS_PER_ROUTED_BRANCH / 1e9, 2),
            "duty_cycle_ans_mean": round(float(duty_ans.mean()), 4),
            "duty_cycle_ans_median": round(float(np.median(duty_ans)), 4),
            "duty_cycle_all_mean": round(float(duty_all.mean()), 4),
            "frac_branches_always_on_ge50pct_ans": round(float((duty_ans >= 0.50).mean()), 4),
            "frac_branches_always_on_ge80pct_all": round(float((duty_all >= 0.80).mean()), 4),
            "active_kept_slots_per_step_ans": round(active_slots_ans, 2),
            "weight_retained_reas_ans": round(w_ret_ans, 4),
            "cross_ring_jaccard_ans": round(float(np.mean(jacc_ans_list)), 4),
            "cross_ring_jaccard_all": round(float(np.mean(jacc_all_list)), 4),
        })

    return {"moe_dissolution_curve": rows}


# =============================================================================
# 6. Pure Geometric Attention Bookmarks + Deep-vs-Shallow Test + Unified Size
# =============================================================================
def run_bookmarks_and_unified_size(
    disc: DiscoveryView,
    blind: BlindEvalView,
    rulers: Dict[str, Any],
    h_centered_unit: np.ndarray,
    unified_branch_score: np.ndarray,
    d_thought_br: np.ndarray,
) -> Dict[str, Any]:
    """Map all 8,928 attention heads purely geometrically (zero hand-labeled jobs!),
    test 'Deep Reasoning = Reasoning + Bookmarks', and compute unified organic size
    across Heads (36.18B) + Shared Switches (12.16B) + Routed Branches (2,722.7B).
    """
    # 1. Pure undifferentiated head geometry on Half A
    h_mean_ans, h_br_ans, h_kurt_ans, h_disp_ans = compute_thought_dispersion(disc.head_ans, h_centered_unit)
    h_mean_all, h_br_all, h_kurt_all, h_disp_all = compute_thought_dispersion(disc.head_all, h_centered_unit)

    # Pure geometric head-to-path coupling on Half A:
    # For each prompt p, measure how much the prompt rides on Universal Core branches vs Cloud branches!
    # Zero labels: `core_signal[p]` = mean activation of top-5% high-dispersion branches on prompt p
    top5_br = unified_branch_score >= np.quantile(unified_branch_score, 0.95)
    bot20_br = unified_branch_score <= np.quantile(unified_branch_score, 0.20)
    p_core_sig = (disc.branch_ans * top5_br[None, :, :]).sum(axis=(1, 2))  # [720]
    p_cloud_sig = (disc.branch_ans * bot20_br[None, :, :]).sum(axis=(1, 2))  # [720]
    p_contrast = (p_core_sig - p_core_sig.mean()) / max(p_core_sig.std(), 1e-12) - (
        (p_cloud_sig - p_cloud_sig.mean()) / max(p_cloud_sig.std(), 1e-12)
    )  # [720] zero-mean contrast purely from undifferentiated branch geometry!

    # Vectorized Pearson correlation of every head [93, 96] with `p_contrast` across 720 prompts
    H_flat = disc.head_ans.reshape(disc.n_prompts, -1).astype(np.float64)
    H_c = H_flat - H_flat.mean(axis=0, keepdims=True)
    H_std = np.sqrt(np.maximum((H_c * H_c).sum(axis=0), 1e-18))
    pc = p_contrast - p_contrast.mean()
    pc_std = math.sqrt(max(float(np.sum(pc * pc)), 1e-18))
    head_path_coupling = ((H_c.T @ pc) / (H_std * pc_std)).reshape(N_STEPS_ALL, N_HEADS_PER_STEP)

    # Pure geometric mechanics (zero human labels!)
    dsa_pos0 = disc.head_mech["dsa_pos0"]      # [93, 96] (>0 on 24 DSA steps)
    dsa_long = disc.head_mech["dsa_long"]
    kda_dec = disc.head_mech["kda_dec"]        # [93, 96] (retention on 69 KDA steps)
    out_gate = disc.head_mech["out_gate_m"]
    st_write_erank = disc.static_head["write_erank"]
    st_o_lm_kurt = disc.static_head["o_lm_kurt"]
    st_ctrl_out = disc.static_head["h2h_control_bus_out"]

    # Unified pure-geometry Bookmark Core score for all 8,928 heads:
    # High thought-sphere dispersion + broad write rank + high path coupling + low output-word kurtosis!
    # (Also penalize pure dead/silent heads with near-zero output energy.)
    head_unified_core = (
        rank_standardize(h_disp_ans)
        + rank_standardize(h_br_ans)
        + rank_standardize(head_path_coupling)
        + rank_standardize(st_write_erank)
        - rank_standardize(st_o_lm_kurt)
    ) / 5.0

    # Grade head laws blindly on Half B!
    head_laws = {
        "thought_dispersion_ans": h_disp_ans,
        "prompt_breadth_ans": h_br_ans,
        "head_path_coupling_undiff": head_path_coupling,
        "static_write_erank_minus_lm_kurt": rank_standardize(st_write_erank) - rank_standardize(st_o_lm_kurt),
        "unified_geometric_head_core": head_unified_core,
    }
    head_grades = {}
    for name, sc in head_laws.items():
        head_grades[name] = {
            "spearman_fin": round(spearman_exact(sc, rulers["b_head_fin_pref"]), 4),
            "spearman_all": round(spearman_exact(sc, rulers["b_head_all_pref"]), 4),
            "spearman_twin_ans": round(spearman_exact(sc, rulers["b_head_twin_ans_pref"]), 4),
        }

    # Geometric Head Population Census (pure numbers, zero job labels!)
    is_dsa = disc.head_is_dsa
    n_dsa_sink50 = int((is_dsa & (dsa_pos0 > 0.50)).sum())
    n_dsa_sink80 = int((is_dsa & (dsa_pos0 > 0.80)).sum())
    n_dsa_long = int((is_dsa & (dsa_long > 0.25)).sum())
    n_kda_long_ret = int((~is_dsa & (kda_dec > 0.90)).sum())
    n_kda_fast = int((~is_dsa & (kda_dec < 0.50)).sum())
    n_low_energy_heads = int((h_mean_all < 0.25 * np.median(h_mean_all)).sum())

    # Deep Reasoning vs Shallow Reasoning Test on Blind Half B!
    # Compare Deep/Long Reasoning (Ring 2A Math CoT + Ring 2B Code Trace + Long-Context >256 tok in Ring 6)
    # vs. Short Abstract Reasoning (Ring 1A) — checking BOTH branch overlap AND bookmark-head shift!
    m_r1a = blind.prompt_ring_idx == 0
    m_deep = np.isin(blind.prompt_ring_idx, [3, 4]) | ((blind.prompt_ring_idx == 8) & (blind.prompt_tok_lens >= 256))
    m_triv = blind.prompt_ring_idx == 6

    br_r1a = blind.branch_ans[m_r1a].mean(axis=0)
    br_deep = blind.branch_ans[m_deep].mean(axis=0)
    br_triv = blind.branch_ans[m_triv].mean(axis=0)
    hd_r1a = blind.head_all[m_r1a].mean(axis=0)
    hd_deep = blind.head_all[m_deep].mean(axis=0)
    hd_triv = blind.head_all[m_triv].mean(axis=0)

    # Top-10% active deep branches: what fraction are already active in short abstract Ring 1A vs Trivia?
    br_deep_top10 = br_deep >= np.quantile(br_deep[br_deep > 0], 0.90)
    deep_branch_in_r1a_top20 = float((br_r1a[br_deep_top10] >= np.quantile(br_r1a[br_r1a > 0], 0.80)).mean())
    deep_branch_spearman_vs_r1a = spearman_exact(br_deep, br_r1a)
    deep_branch_spearman_vs_triv = spearman_exact(br_deep, br_triv)
    deep_head_spearman_vs_r1a = spearman_exact(hd_deep, hd_r1a)

    # Which heads surge on Deep/Long vs Short Abstract? Check their long-range bookmark mechanics!
    hd_deep_surge = np.log((hd_deep + 1e-4) / (hd_r1a + 1e-4))
    dsa_surge_vs_long_corr = spearman_exact(hd_deep_surge[is_dsa], dsa_long[is_dsa])
    kda_surge_vs_ret_corr = spearman_exact(hd_deep_surge[~is_dsa], kda_dec[~is_dsa])

    # Shared switches [92, 6144] pure-geometry score (zero labels: static door + low exit spikiness + active mean)
    sh_score = (
        rank_standardize(disc.shared_fin_mean)
        - rank_standardize(disc.static_shared["lm_kurt"])
        - rank_standardize(disc.static_shared["exit_spikiness_max_rms"])
        + rank_standardize(disc.static_shared["w_gate_up_abs_cos"])
    ) / 4.0
    sh_spearman_fin = spearman_exact(sh_score, rulers["b_sh_fin_pref"])
    sh_spearman_all = spearman_exact(sh_score, rulers["b_sh_all_pref"])

    # Unified 3-Organ Energy / Parameter Compression Curve (Heads 36.18B + Shared 12.16B + Routed 2,722.7B!)
    # Check how much Blind Half-B Reasoning vs Knowledge energy is retained when keeping
    # top-f% of Heads (ranked by `head_unified_core`) and top-f% of Shared Switches (`sh_score`)!
    head_rn_b = blind.head_ring_fin / np.maximum(blind.head_ring_fin.sum(axis=-1, keepdims=True), 1e-12)
    sh_rn_b = blind.shared_ring_fin / np.maximum(blind.shared_ring_fin.sum(axis=-1, keepdims=True), 1e-12)

    h_ord = np.argsort(-head_unified_core.reshape(-1), kind="mergesort")
    s_ord = np.argsort(-sh_score.reshape(-1), kind="mergesort")
    h_p_flat = disc.head_params.reshape(-1)
    s_p_flat = disc.shared_params.reshape(-1)

    head_size_curve = []
    for fr in (0.10, 0.25, 0.40, 0.50, 0.65, 0.80, 1.0):
        k = max(1, int(round(fr * h_ord.size)))
        m = np.zeros(h_ord.size, dtype=bool)
        m[h_ord[:k]] = True
        m2 = m.reshape(N_STEPS_ALL, N_HEADS_PER_STEP)
        ret_r = float((head_rn_b[:, [0, 1, 2, 3, 4], :] * m2[:, None, :]).sum() / (N_STEPS_ALL * 5))
        ret_k = float((head_rn_b[:, [5, 6], :] * m2[:, None, :]).sum() / (N_STEPS_ALL * 2))
        head_size_curve.append({
            "keep_frac": fr,
            "n_heads": k,
            "head_params_B": round(float(h_p_flat[m].sum() / 1e9), 2),
            "blind_b_reas_energy": round(ret_r, 4),
            "blind_b_know_energy": round(ret_k, 4),
            "sep_pp": round(100.0 * (ret_r - ret_k), 2),
        })

    shared_size_curve = []
    for fr in (0.10, 0.25, 0.40, 0.50, 0.65, 0.80, 1.0):
        k = max(1, int(round(fr * s_ord.size)))
        m = np.zeros(s_ord.size, dtype=bool)
        m[s_ord[:k]] = True
        m2 = m.reshape(N_STEPS_MOE, N_SHARED_PER_STEP)
        ret_r = float((sh_rn_b[:, [0, 1, 2, 3, 4], :] * m2[:, None, :]).sum() / (N_STEPS_MOE * 5))
        ret_k = float((sh_rn_b[:, [5, 6], :] * m2[:, None, :]).sum() / (N_STEPS_MOE * 2))
        shared_size_curve.append({
            "keep_frac": fr,
            "n_switches": k,
            "shared_params_B": round(float(s_p_flat[m].sum() / 1e9), 2),
            "blind_b_reas_energy": round(ret_r, 4),
            "blind_b_know_energy": round(ret_k, 4),
            "sep_pp": round(100.0 * (ret_r - ret_k), 2),
        })

    return {
        "head_grades_blind_b": head_grades,
        "head_mechanics_census": {
            "total_heads": int(is_dsa.size),
            "dsa_total": int(is_dsa.sum()),
            "dsa_sink_gt50pct": n_dsa_sink50,
            "dsa_sink_gt80pct": n_dsa_sink80,
            "dsa_long_gt25pct": n_dsa_long,
            "kda_total": int((~is_dsa).sum()),
            "kda_long_retention_gt90": n_kda_long_ret,
            "kda_fast_local_lt50": n_kda_fast,
            "low_energy_lt25pct_median": n_low_energy_heads,
        },
        "deep_vs_shallow_bookmarks_test": {
            "deep_vs_abstract_branch_spearman": round(deep_branch_spearman_vs_r1a, 4),
            "deep_vs_trivia_branch_spearman": round(deep_branch_spearman_vs_triv, 4),
            "deep_top10_branches_already_in_abstract_top20": round(deep_branch_in_r1a_top20, 4),
            "deep_vs_abstract_head_spearman": round(deep_head_spearman_vs_r1a, 4),
            "dsa_deep_surge_vs_long_reach_spearman": round(dsa_surge_vs_long_corr, 4),
            "kda_deep_surge_vs_long_retention_spearman": round(kda_surge_vs_ret_corr, 4),
        },
        "shared_switches_blind_b": {
            "pure_geom_spearman_fin": round(sh_spearman_fin, 4),
            "pure_geom_spearman_all": round(sh_spearman_all, 4),
            "oracle_ceiling_fin": rulers["oracle_ceilings"]["shared_fin_spearman"],
        },
        "head_size_curve": head_size_curve,
        "shared_size_curve": shared_size_curve,
        "head_unified_core": head_unified_core,
        "sh_score": sh_score,
        "h_disp_ans": h_disp_ans,
        "head_path_coupling": head_path_coupling,
    }


# =============================================================================
# Main Execution + 0.0 Determinism Verification
# =============================================================================
def run_all() -> Dict[str, Any]:
    set_exact_determinism()
    t0 = time.perf_counter()

    atlas = KimiUnifiedAtlas()
    disc, blind = atlas.load_split_views()
    t_load = time.perf_counter() - t0

    # Prepare normalized & centered thought-sphere coordinates strictly from Half A h_final!
    H = disc.h_final.astype(np.float64)
    h_unit = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    Hc = H - H.mean(axis=0, keepdims=True)
    h_centered_unit = Hc / np.maximum(np.linalg.norm(Hc, axis=1, keepdims=True), 1e-12)

    # 1. Pure undifferentiated branch geometry on Half A (ZERO labels!)
    t1 = time.perf_counter()
    m_ans, br_ans, kurt_ans, disp_raw_ans = compute_thought_dispersion(disc.branch_ans, h_unit)
    disp_c_ans = compute_centered_thought_dispersion(disc.branch_ans, h_centered_unit)

    m_all, br_all, kurt_all, disp_raw_all = compute_thought_dispersion(disc.branch_all, h_unit)
    disp_c_all = compute_centered_thought_dispersion(disc.branch_all, h_centered_unit)

    # Thinking-vs-Reading Funnel ratio (answer-step mass vs all-token mass, zero labels!)
    ans_vs_all_ratio = np.log((m_ans + 1e-5) / (m_all + 1e-5))

    # Undifferentiated 91-step transition + co-firing graph (strictly Half A!)
    graph = build_undifferentiated_branch_graph(disc.branch_all, disc.branch_ans)

    # Static pure-weight branch features (zero prompts!)
    st = disc.static_branch
    st_anti_cloud = (
        -rank_standardize(st["w2_exit_kurtosis_mean"])
        - rank_standardize(st["w2_exit_spikiness_mean"])
        - rank_standardize(st["router_lm_top16_cos"])
        - rank_standardize(st["router_lm_kurt"])
        + rank_standardize(st["door_w1_minus_w3_global_asym_mean"])
        + rank_standardize(st["w2_next_attn_mean"] + st["w2_next_ctrl_mean"] + st["w2_next_trunk_gate_mean"])
    ) / 6.0

    # Pure Unsupervised Length-Invariant Principal Geometric Axis (strictly Half A, zero labels!)
    # Regress out [1, tok_len, log(1+tok_len)] on Half A so sequence length can NEVER confound the axis,
    # then orient sign strictly via positive correlation with pure static `st_anti_cloud` (zero labels!).
    def _len_invariant_svd1(X_a: np.ndarray, tok_lens: np.ndarray, orient_ref: np.ndarray) -> np.ndarray:
        Za = np.column_stack([np.ones(tok_lens.size), tok_lens.astype(np.float64), np.log1p(tok_lens.astype(np.float64))])
        Xf = X_a.reshape(tok_lens.size, -1).astype(np.float64)
        beta, _, _, _ = np.linalg.lstsq(Za, Xf, rcond=None)
        Xr = Xf - Za @ beta
        G = Xr @ Xr.T
        ev, evec = np.linalg.eigh(0.5 * (G + G.T))
        k = int(np.argmax(ev))
        v = (evec[:, k] @ Xr) / max(math.sqrt(max(float(ev[k]), 0.0)), 1e-12)
        v = v.reshape(orient_ref.shape)
        if spearman_exact(v, orient_ref) < 0.0:
            v = -v
        return v

    svd1_len_inv_ans = _len_invariant_svd1(disc.branch_ans, disc.prompt_tok_lens, st_anti_cloud)
    svd1_len_inv_all = _len_invariant_svd1(disc.branch_all, disc.prompt_tok_lens, st_anti_cloud)

    # Candidate Single Unified Geometric Laws (ALL 100% label-free, zero silos, zero fitted weights!)
    # Notice: test EVERY primitive alone AND the clean 1-principle unified laws!
    law_unified_core = (
        rank_standardize(disp_c_ans)
        + rank_standardize(br_ans)
        + rank_standardize(graph["thru_flow_ans"])
        + rank_standardize(graph["out_ent_ans"])
    ) / 4.0

    law_unified_path_plus_anti_spike = (
        rank_standardize(law_unified_core)
        + rank_standardize(st_anti_cloud)
        + rank_standardize(svd1_len_inv_ans)
    ) / 3.0

    law_unified_with_funnel = (
        rank_standardize(disp_c_ans)
        + rank_standardize(br_ans)
        + rank_standardize(graph["thru_flow_ans"])
        + rank_standardize(ans_vs_all_ratio)
    ) / 4.0

    law_unified_all_tokens = (
        rank_standardize(disp_c_all)
        + rank_standardize(br_all)
        + rank_standardize(graph["thru_flow_all"])
        + rank_standardize(graph["out_ent_all"])
    ) / 4.0

    # Determinism check: recompute `disp_c_ans` on a clean call and verify exact 0.0 diff!
    disp_c_ans_chk = compute_centered_thought_dispersion(disc.branch_ans, h_centered_unit)
    det_diff = float(np.max(np.abs(disp_c_ans - disp_c_ans_chk)))
    assert det_diff == 0.0, f"Non-determinism detected: {det_diff}"

    # 2. Blind Half-B Grading of ALL label-free laws!
    rulers = build_blind_rulers(blind)
    active_fin_mask = (blind.cat_exp_w_fin.sum(axis=1) > 0)  # branches active at least once on Half B ans

    branch_laws = {
        "L1_thought_dispersion_centered_ans": disp_c_ans,
        "L2_thought_dispersion_centered_all": disp_c_all,
        "L3_prompt_breadth_ans": br_ans,
        "L4_prompt_breadth_all": br_all,
        "L5_smoothness_neg_kurtosis_ans": -kurt_ans,
        "L6_graph_thru_flow_ans": graph["thru_flow_ans"],
        "L7_graph_out_entropy_ans": graph["out_ent_ans"],
        "L8_cofire_leading_backbone_ans": graph["cofire_lead_ans"],
        "L9_thinking_vs_reading_funnel": ans_vs_all_ratio,
        "L10_static_pure_weight_anti_cloud": st_anti_cloud,
        "L11_len_invariant_svd1_ans": svd1_len_inv_ans,
        "L12_len_invariant_svd1_all": svd1_len_inv_all,
        "U1_unified_highway_flow_ans": law_unified_core,
        "U2_unified_highway_anti_spike_svd1": law_unified_path_plus_anti_spike,
        "U3_unified_with_funnel_ans": law_unified_with_funnel,
        "U4_unified_all_tokens": law_unified_all_tokens,
        "ORACLE_supervised_half_a_fin_ref": rulers["a_exp_fin_pref"],
        "ORACLE_supervised_half_a_all_ref": rulers["a_exp_all_pref"],
    }

    shootout = {
        name: _grade_law_on_branches(sc, rulers, active_fin_mask)
        for name, sc in branch_laws.items()
    }

    # 3. 0% -> Core Helicopter-Blades Walk & Knife-Edge Detection
    walk_res = run_zero_to_core_walk(
        disc, blind, rulers, law_unified_core, disp_c_ans, kurt_ans, graph
    )

    # 4. Falsifiable Test: One Unified Domain-Invariant Core vs. Domain-Specific Silos
    silo_res = run_unified_vs_silos_test(
        disc, blind, rulers, disp_c_ans, br_ans, kurt_ans, st["w2_exit_spikiness_mean"]
    )

    # 5. MoE Dissolution Check
    moe_res = run_moe_dissolution_test(blind, law_unified_core)

    # 6. Pure Geometric Attention Bookmarks + Deep-vs-Shallow + Unified Size Anatomy
    bm_res = run_bookmarks_and_unified_size(
        disc, blind, rulers, h_centered_unit, law_unified_core, disp_c_ans
    )

    # 7. Exact Unified Organic Size Summary Table (Breaking the 57B Spine & 33M Brick Illusions!)
    # Combine:
    #   - Fixed Dict (2.35B) + Latent Doorways (5.32B) = 7.67B (note: doorways shrink proportionally if routed experts shrink or stay narrow!)
    #   - Kept Heads (from head_size_curve) + Kept Shared Switches (from shared_size_curve) + Kept Routed Branches
    #   - PLUS show what happens with inside-expert micro-switch sparsity (e.g. 25% / 15% surviving switches inside kept experts — to be verified LIVE in Stage 4!)
    fixed_dict_b = PARAMS_WORD_DICT / 1e9
    fixed_door_b = PARAMS_LATENT_DOORWAYS / 1e9
    entry_b = float(disc.entry_params.sum() / 1e9)

    # Look up key operating points from curves
    h_50 = [r for r in bm_res["head_size_curve"] if r["keep_frac"] == 0.50][0]
    h_25 = [r for r in bm_res["head_size_curve"] if r["keep_frac"] == 0.25][0]
    s_50 = [r for r in bm_res["shared_size_curve"] if r["keep_frac"] == 0.50][0]
    s_25 = [r for r in bm_res["shared_size_curve"] if r["keep_frac"] == 0.25][0]
    w_1pct = [r for r in walk_res["helicopter_connected_curve"] if r["keep_frac"] == 0.01][0]
    w_2pct = [r for r in walk_res["helicopter_connected_curve"] if r["keep_frac"] == 0.02][0]
    w_5pct = [r for r in walk_res["helicopter_connected_curve"] if r["keep_frac"] == 0.05][0]

    size_anatomy = {
        "untouched_kimi_B": 2779.5,
        "untouched_spine_breakdown_B": {
            "attention_heads_8928": 36.18,
            "shared_switches_565k": 12.16,
            "latent_doorways_and_routers": round(fixed_door_b, 2),
            "word_dictionary": round(fixed_dict_b, 2),
            "entry_dense_34k": round(entry_b, 2),
            "total_untouched_spine": round(36.18 + 12.16 + fixed_door_b + fixed_dict_b + entry_b, 2),
        },
        "organic_whole_brick_envelopes_B": {
            "tight_1pct_branches_plus_25pct_heads_25pct_shared": {
                "routed_B": w_1pct["routed_params_B"],
                "heads_B": h_25["head_params_B"],
                "shared_B": s_25["shared_params_B"],
                "dict_doors_entry_B": round(fixed_dict_b + fixed_door_b + entry_b, 2),
                "total_B": round(w_1pct["routed_params_B"] + h_25["head_params_B"] + s_25["shared_params_B"] + fixed_dict_b + fixed_door_b + entry_b, 2),
                "blind_b_reas_ans_flow": w_1pct["blind_b_reas_fin"],
                "blind_b_know_ans_flow": w_1pct["blind_b_know_fin"],
            },
            "knife_edge_2pct_branches_plus_50pct_heads_50pct_shared": {
                "routed_B": w_2pct["routed_params_B"],
                "heads_B": h_50["head_params_B"],
                "shared_B": s_50["shared_params_B"],
                "dict_doors_entry_B": round(fixed_dict_b + fixed_door_b + entry_b, 2),
                "total_B": round(w_2pct["routed_params_B"] + h_50["head_params_B"] + s_50["shared_params_B"] + fixed_dict_b + fixed_door_b + entry_b, 2),
                "blind_b_reas_ans_flow": w_2pct["blind_b_reas_fin"],
                "blind_b_know_ans_flow": w_2pct["blind_b_know_fin"],
            },
            "broad_5pct_branches_plus_50pct_heads_50pct_shared": {
                "routed_B": w_5pct["routed_params_B"],
                "heads_B": h_50["head_params_B"],
                "shared_B": s_50["shared_params_B"],
                "dict_doors_entry_B": round(fixed_dict_b + fixed_door_b + entry_b, 2),
                "total_B": round(w_5pct["routed_params_B"] + h_50["head_params_B"] + s_50["shared_params_B"] + fixed_dict_b + fixed_door_b + entry_b, 2),
                "blind_b_reas_ans_flow": w_5pct["blind_b_reas_fin"],
                "blind_b_know_ans_flow": w_5pct["blind_b_know_fin"],
            },
        },
        "projected_with_inside_expert_micro_switch_carving_untested_until_stage4": {
            "note": "Each whole routed expert is 33.03M (3,072 switches). Stage 4 tests live inside-expert switch sparsity on 9 replay layers.",
            "if_20pct_switches_kept_inside_2pct_core_plus_25pct_heads_shared": round(
                0.20 * w_2pct["routed_params_B"] + h_25["head_params_B"] + s_25["shared_params_B"] + fixed_dict_b + 0.5 * fixed_door_b + 0.25 * entry_b, 2
            ),
            "if_15pct_switches_kept_inside_5pct_core_plus_25pct_heads_shared": round(
                0.15 * w_5pct["routed_params_B"] + h_25["head_params_B"] + s_25["shared_params_B"] + fixed_dict_b + 0.5 * fixed_door_b + 0.25 * entry_b, 2
            ),
        },
    }

    dt_compute = time.perf_counter() - t1
    dt_total = time.perf_counter() - t0

    # Save lightweight scores NPZ for Stage 3 visuals & Stage 4 remote GPU live replay!
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / "unified_geometry_scores.npz",
        branch_unified_score=law_unified_core.astype(np.float32),
        branch_unified_anti_spike_svd1=law_unified_path_plus_anti_spike.astype(np.float32),
        branch_static_anti_cloud=st_anti_cloud.astype(np.float32),
        branch_len_inv_svd1_ans=svd1_len_inv_ans.astype(np.float32),
        branch_heli_score=walk_res["heli_score"].astype(np.float32),
        branch_disp_c_ans=disp_c_ans.astype(np.float32),
        branch_disp_c_all=disp_c_all.astype(np.float32),
        branch_breadth_ans=br_ans.astype(np.float32),
        branch_kurt_ans=kurt_ans.astype(np.float32),
        branch_thru_flow_ans=graph["thru_flow_ans"].astype(np.float32),
        branch_out_ent_ans=graph["out_ent_ans"].astype(np.float32),
        head_unified_core=bm_res["head_unified_core"].astype(np.float32),
        head_disp_ans=bm_res["h_disp_ans"].astype(np.float32),
        head_path_coupling=bm_res["head_path_coupling"].astype(np.float32),
        shared_unified_score=bm_res["sh_score"].astype(np.float32),
    )

    payload = {
        "status": "ok",
        "hygiene": {
            "discovery_split": "half_a_undifferentiated_720",
            "discovery_ring_labels_used": 0,
            "blind_eval_split": "half_b_720",
            "holdout_touched": False,
            "det_max_diff": det_diff,
            "active_fin_branches_half_b": int(active_fin_mask.sum()),
        },
        "timing_sec": {
            "load": round(t_load, 2),
            "compute_all_6_experiments": round(dt_compute, 2),
            "total": round(dt_total, 2),
        },
        "oracle_ceilings": rulers["oracle_ceilings"],
        "exp1_unified_law_shootout": shootout,
        "exp2_zero_to_core_walk": {
            "intrinsic_knife_edge_row": walk_res["intrinsic_knife_edge_row"],
            "global_unified_curve": walk_res["global_unified_curve"],
            "helicopter_connected_curve": walk_res["helicopter_connected_curve"],
        },
        "exp3_unified_core_vs_domain_silos": silo_res,
        "exp4_moe_dissolution": moe_res,
        "exp5_bookmarks_and_deep_reasoning": {
            k: v for k, v in bm_res.items() if k not in ("head_unified_core", "sh_score", "h_disp_ans", "head_path_coupling")
        },
        "exp6_unified_size_anatomy": size_anatomy,
    }

    out_json = OUT_DIR / "unified_principle_results.json"
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    # Print crisp plain-English summary table to stdout
    print(f"\n=== UNIFIED GEOMETRY LAB COMPLETE ({dt_total:.2f}s total, det_diff={det_diff}) ===")
    print("Oracle Ceilings (Half-A -> Half-B):", payload["oracle_ceilings"])
    print("\n--- Exp 1: Label-Free Geometric Law Shootout (Blind Half-B) ---")
    for name, g in shootout.items():
        print(
            f"  {name:38s} | sp_9ring={g['spearman_ring_breadth_9rings']:+.4f} "
            f"| sp_fin_act={g['spearman_fin_active']:+.4f} | auc_fin={g['auroc_fin_active_top20']:.4f} "
            f"| twin_auc={g['auroc_twin_active_top20']:.4f} | 5% reas/know={g['global_5pct_ret_reas_fin']:.3f}/{g['global_5pct_ret_know_fin']:.3f}"
        )

    print("\n--- Exp 2: 0% -> Core Helicopter-Blades Walk (Selected Points) ---")
    for r in walk_res["helicopter_connected_curve"]:
        if r["keep_frac"] in (0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20, 0.50, 1.0):
            print(
                f"  keep={100*r['keep_frac']:5.1f}% ({r['n_branches']:5d} br, {r['routed_params_B']:6.1f}B) "
                f"| intr_ans={r['intrinsic_half_a_ans_flow']:.3f} front_disp={r['frontier_thought_dispersion']:.3f} "
                f"| B reas/know={r['blind_b_reas_fin']:.3f}/{r['blind_b_know_fin']:.3f} "
                f"| twin CF/Triv={r['blind_b_twin_cf_ans']:.3f}/{r['blind_b_twin_triv_ans']:.3f}"
            )

    print("\n--- Exp 3: Unified Core vs. Narrow 1-Domain Silos (Pure Half-A Geometry!) ---")
    u_g = silo_res["universal_core_ge5rings"]
    s_g = silo_res["all_narrow_1domain_silos_ge65pct"]
    print(f"  Universal (>=5 rings): n={u_g['count']:5d} ({u_g['pct_of_active']:5.1f}% active) | mass={u_g['half_b_ans_mass_share']:.3f} | D_thought={u_g['half_a_thought_dispersion_mean']:.4f} | kurt={u_g['half_a_kurtosis_median']:.1f}")
    print(f"  Narrow 1-Domain Silos: n={s_g['count']:5d} ({s_g['pct_of_active']:5.1f}% active) | mass={s_g['half_b_ans_mass_share']:.3f} | D_thought={s_g['half_a_thought_dispersion_mean']:.4f} | kurt={s_g['half_a_kurtosis_median']:.1f}")
    for rn_name, prof in silo_res["per_ring_narrow_silos"].items():
        if prof.get("count", 0) > 0:
            print(f"    silo[{rn_name:20s}]: n={prof['count']:4d} | D_thought={prof['half_a_thought_dispersion_mean']:.4f} | kurt={prof['half_a_kurtosis_median']:6.1f} | static_spike={prof['static_exit_spikiness_mean']:.3f}")
    print("  Intrinsic Trajectory Erank:", silo_res["intrinsic_trajectory_erank"])

    print("\n--- Exp 4: MoE Dissolution Along 0% -> Core ---")
    for r in moe_res["moe_dissolution_curve"]:
        print(
            f"  keep={100*r['keep_frac']:5.1f}% ({r['avg_per_step']:5.1f}/step, {r['routed_params_B']:6.1f}B) "
            f"| duty_ans={r['duty_cycle_ans_mean']:.3f} duty_all={r['duty_cycle_all_mean']:.3f} "
            f"| always_on>=80%_all={r['frac_branches_always_on_ge80pct_all']:.3f} "
            f"| cross-ring Jaccard ans/all={r['cross_ring_jaccard_ans']:.3f}/{r['cross_ring_jaccard_all']:.3f} "
            f"| ans_w_ret={r['weight_retained_reas_ans']:.3f}"
        )

    print("\n--- Exp 5: Pure Geometric Bookmarks & Deep-vs-Shallow ---")
    print("  Head Blind-B Grades:", bm_res["head_grades_blind_b"])
    print("  Deep vs Shallow Test:", bm_res["deep_vs_shallow_bookmarks_test"])
    print("  Head Mechanics Census:", bm_res["head_mechanics_census"])

    return payload


if __name__ == "__main__":
    run_all()
