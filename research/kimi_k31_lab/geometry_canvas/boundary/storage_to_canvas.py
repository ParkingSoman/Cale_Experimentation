#!/usr/bin/env python3
"""One-Time Isolated Storage-to-Canvas Compiler (`boundary/storage_to_canvas.py`).

ONLY file allowed to read raw human-organized storage files (`master_probe_atlas_v1/`
and static structural files). Strips away every human storage shelf (layers, MoE
experts, heads, shared switches, spine) and every human task silo (rings, Half B,
Holdout) — emitting ONE flat, human-box-free `unified_network_canvas.npz` containing:
  - All 690,400 computational nodes on ONE unified index `0 .. N-1`
  - True continuous logical `tree_rung` depth derived from causal wiring flow
  - Continuous intrinsic coordinates: `node_mass`, `bookmark_span`, `fold_smoothness`,
    `fold_alignment`, `gate_value_asymmetry`, `internal_purity`, `manifold_spread`,
    `local_traj_smoothness`, `carrier_projection`, `decision_vs_context_focus`,
    `exit_sharpness`, `root_pinning`, `flow_continuity`, `flow_amplitude`
  - ONE unified causal graph (`edge_src`, `edge_dst`, `edge_flow`, `edge_kind`) wiring
    forward causal handoffs (0), within-rung co-firing patches (1), Bookmark <-> Fold &
    Bookmark <-> Bookmark control-bus links (2), and continuous-fold rung bridges (3)
  - Compact unlabeled two-phase trajectory coordinates (`traj_embed` [720, 64],
    `traj_decision_nodes/flow` [720, 512], `traj_context_nodes/flow` [720, 512] —
    ZERO task labels, ZERO Half B / Holdout!)

An opaque reverse table (`boundary_node_to_storage_map.npz`) is saved separately so
only `boundary/canvas_to_storage.py` can map a blind-locked Core back to physical
checkpoint tensors for the single sealed exam.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

BOUNDARY_DIR = Path(__file__).resolve().parent
KIMI_DIR = BOUNDARY_DIR.parents[1]
if str(KIMI_DIR) not in sys.path:
    sys.path.insert(0, str(KIMI_DIR))

from geometry_lab.atlas_loader import (  # noqa: E402
    N_BRANCHES_PER_STEP,
    N_ENTRY_DENSE,
    N_HEADS_PER_STEP,
    N_SHARED_PER_STEP,
    N_STEPS_ALL,
    N_STEPS_MOE,
    KimiUnifiedAtlas,
    rank_standardize,
    set_exact_determinism,
)
from geometry_lab.unified_principle_lab import (  # noqa: E402
    build_undifferentiated_branch_graph,
    compute_centered_thought_dispersion,
    compute_thought_dispersion,
)

CANVAS_OUT_DIR = KIMI_DIR / "out" / "geometry_canvas"


def _unit_rank01(x: np.ndarray) -> np.ndarray:
    """Continuous tie-averaged rank map strictly in `[0.0, 1.0]`."""
    return 0.5 * (rank_standardize(x) + 1.0)


def _build_traj_knn_transition(h_c_unit: np.ndarray, k: int = 16) -> np.ndarray:
    """Deterministic symmetric row-normalized kNN kernel `[P, P]` on unit trajectory sphere."""
    P = h_c_unit.shape[0]
    sim = (h_c_unit @ h_c_unit.T).astype(np.float64)
    np.fill_diagonal(sim, -np.inf)
    # Deterministic tie-free top-k via stable argsort
    idx = np.argsort(-sim, axis=1, kind="mergesort")[:, :k]
    W = np.zeros((P, P), dtype=np.float64)
    rows = np.arange(P)[:, None]
    w_val = np.maximum(sim[rows, idx], 0.0)
    W[rows, idx] = w_val
    # Symmetrize & row-normalize
    W = 0.5 * (W + W.T)
    row_sum = np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    return (W / row_sum).astype(np.float64)


def _compute_local_smoothness_and_carrier(
    act: np.ndarray,      # [P, ...] non-negative activity on Half A
    P_knn: np.ndarray,    # [P, P] row-normalized symmetric kNN transition matrix
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact geodesic kNN smoothness & constant-carrier projection for each unit."""
    P = act.shape[0]
    orig_shape = act.shape[1:]
    X = act.reshape(P, -1).astype(np.float64)
    N = X.shape[1]

    # 1. Carrier projection: cos(x, 1_P) = sum(x) / (sqrt(P) * ||x||_2) in [0, 1]
    s1 = X.sum(axis=0)
    s2 = np.sum(X * X, axis=0)
    carrier = np.where(s2 > eps, s1 / (np.sqrt(float(P)) * np.sqrt(np.maximum(s2, eps))), 0.0)

    # 2. Centered Rayleigh smoothness on trajectory kNN graph: (xc^T P_knn xc) / ||xc||^2 in [-1, 1]
    Xc = X - X.mean(axis=0, keepdims=True)
    var_n = np.sum(Xc * Xc, axis=0)
    smooth = np.zeros(N, dtype=np.float64)
    chunk = 8192
    for st in range(0, N, chunk):
        ed = min(N, st + chunk)
        blk = Xc[:, st:ed]
        num = np.sum(blk * (P_knn @ blk), axis=0)
        v = var_n[st:ed]
        smooth[st:ed] = np.where(v > eps, num / np.maximum(v, eps), 0.0)
    # Map cleanly to [0, 1] via clip on [-0.25, 1.0] -> preserving negative anti-smoothness cleanly
    smooth01 = np.clip((smooth + 0.25) / 1.25, 0.0, 1.0)
    return smooth01.reshape(orig_shape), np.clip(carrier, 0.0, 1.0).reshape(orig_shape)


def _top_k_links_from_sim(
    sim: np.ndarray,   # [A, B] non-negative similarity / co-flow
    k: int,
    min_val: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(src_local, dst_local, val)` for top-k outgoing links per row of `sim`."""
    A, B = sim.shape
    kk = min(k, B)
    # Stable deterministic top-k
    ord_b = np.argsort(-sim, axis=1, kind="mergesort")[:, :kk]
    vals = np.take_along_axis(sim, ord_b, axis=1)
    nz = vals > min_val
    if not np.any(nz):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    si, _ = np.nonzero(nz)
    return si.astype(np.int32), ord_b[nz].astype(np.int32), vals[nz].astype(np.float32)


def compile_canvas(out_dir: Path = CANVAS_OUT_DIR) -> Dict[str, object]:
    set_exact_determinism()
    t0 = time.perf_counter()

    # Load strictly undifferentiated Half-A discovery view ONLY (zero labels, zero Half B / Holdout!)
    atlas = KimiUnifiedAtlas()
    disc, _ = atlas.load_split_views()
    P = disc.n_prompts  # 720

    # Prepare centered thought-sphere unit vectors strictly on the 720 unlabeled trajectories
    H = disc.h_final.astype(np.float64)
    Hc = H - H.mean(axis=0, keepdims=True)
    h_c_unit = Hc / np.maximum(np.linalg.norm(Hc, axis=1, keepdims=True), 1e-12)

    # Low-dim lossless coordinate basis of the 720 unlabeled trajectories (top-64 SVD coords)
    U_h, S_h, _ = np.linalg.svd(Hc, full_matrices=False)
    traj_embed = (U_h[:, :64] * S_h[:64][None, :]).astype(np.float32)  # [720, 64]

    # Geodesic trajectory kNN kernel on the 720 unlabeled trajectories
    P_knn = _build_traj_knn_transition(h_c_unit, k=16)

    # -------------------------------------------------------------------------
    # 1. Undifferentiated TWO-PHASE causal flow & physical geometry on routed folds [92, 896]
    #    Combines BOTH context-reading sweep (`branch_all`) AND decision tip (`branch_ans`)
    #    so context-reading highways are NEVER falsely marked silent/dead!
    # -------------------------------------------------------------------------
    b_mean_ans, _, b_kurt_ans, _ = compute_thought_dispersion(disc.branch_ans, h_c_unit)
    b_mean_all, _, b_kurt_all, _ = compute_thought_dispersion(disc.branch_all, h_c_unit)
    b_disp_ans = compute_centered_thought_dispersion(disc.branch_ans, h_c_unit)
    b_disp_all = compute_centered_thought_dispersion(disc.branch_all, h_c_unit)
    b_local_sm_ans, b_carrier_ans = _compute_local_smoothness_and_carrier(disc.branch_ans, P_knn)
    b_local_sm_all, b_carrier_all = _compute_local_smoothness_and_carrier(disc.branch_all, P_knn)

    # Activity-weighted blend across decision tip & context sweep (scale-faithful, never zeroing context folds!)
    b_tot_act = b_mean_ans + b_mean_all
    b_w_ans = np.where(b_tot_act > 1e-12, b_mean_ans / np.maximum(b_tot_act, 1e-12), 0.5)
    b_w_all = 1.0 - b_w_ans
    b_local_sm = b_w_ans * b_local_sm_ans + b_w_all * b_local_sm_all
    b_carrier = b_w_ans * b_carrier_ans + b_w_all * b_carrier_all
    b_disp = b_w_ans * b_disp_ans + b_w_all * b_disp_all
    b_kurt = b_w_ans * b_kurt_ans + b_w_all * b_kurt_all
    b_focus = _unit_rank01(np.log((b_mean_ans + 1e-6) / (b_mean_all + 1e-6)))

    graph = build_undifferentiated_branch_graph(disc.branch_all, disc.branch_ans)
    b_ent_ans = graph["out_ent_ans"].copy()
    b_ent_ans[-1] = graph["in_ent_ans"][-1]
    b_ent_all = graph["out_ent_all"].copy()
    b_ent = 0.5 * b_ent_ans + 0.5 * b_ent_all
    b_flow = 0.5 * graph["thru_flow_ans"] + 0.5 * graph["thru_flow_all"]

    st_b = disc.static_branch
    # Physical un-ranked scale-faithful invariants in [0, 1]
    b_root_raw = np.clip(
        0.5 * np.clip(st_b["router_emb_top16_cos"] / np.maximum(np.quantile(st_b["router_emb_top16_cos"], 0.99), 1e-6), 0.0, 1.0)
        + 0.5 * np.clip(st_b["w1_emb_align_mean"] / np.maximum(np.quantile(st_b["w1_emb_align_mean"], 0.99), 1e-6), 0.0, 1.0),
        0.0,
        1.0,
    )
    b_asym_raw = st_b["door_w1_minus_w3_global_asym_mean"].astype(np.float64)
    b_asym_std = max(float(np.std(b_asym_raw)), 1e-6)
    b_gate_asym = 1.0 / (1.0 + np.exp(-np.clip((b_asym_raw - float(np.mean(b_asym_raw))) / b_asym_std, -6.0, 6.0)))
    b_purity = np.clip(
        0.5 * np.clip(st_b["inside_expert_purity_raw"], 0.0, 1.0)
        + 0.5 * np.clip(st_b["inside_expert_trunk_frac"], 0.0, 1.0),
        0.0,
        1.0,
    )
    b_smooth_phys = 1.0 / (1.0 + np.log1p(np.maximum(b_kurt, 0.0)))
    b_exit_phys = np.clip(
        0.5 * (1.0 - 1.0 / (1.0 + np.log1p(np.maximum(st_b["w2_exit_kurtosis_mean"], 0.0))))
        + 0.5 * np.clip(st_b["router_lm_top16_cos"] / np.maximum(np.quantile(st_b["router_lm_top16_cos"], 0.99), 1e-6), 0.0, 1.0),
        0.0,
        1.0,
    )

    # Continuous causal Tree Rung along TWO-PHASE directed transition graph + highway carry
    b_rung = np.zeros((N_STEPS_MOE, N_BRANCHES_PER_STEP), dtype=np.float64)
    b_rung[0] = 1.0 + 0.5 * (1.0 - b_root_raw[0])
    t_idx_ans = graph["trans_idx_ans"]  # [91, 896, 16]
    t_val_ans = graph["trans_val_ans"]  # [91, 896, 16]
    t_idx_all = graph["trans_idx_all"]  # [91, 896, 16]
    t_val_all = graph["trans_val_all"]  # [91, 896, 16]
    for s in range(N_STEPS_MOE - 1):
        num = np.zeros(N_BRANCHES_PER_STEP, dtype=np.float64)
        den = np.zeros(N_BRANCHES_PER_STEP, dtype=np.float64)
        src_r = b_rung[s][:, None]
        for ti_s, tv_s in ((t_idx_ans[s], t_val_ans[s]), (t_idx_all[s], t_val_all[s])):
            w = tv_s.astype(np.float64)
            np.add.at(num, ti_s.reshape(-1), (w * src_r).reshape(-1))
            np.add.at(den, ti_s.reshape(-1), w.reshape(-1))
        upstream_r = np.where(den > 1e-12, num / np.maximum(den, 1e-12), b_rung[s].mean())
        step_inc = 0.12 + 0.18 * _unit_rank01(b_flow[s + 1]) + 0.08 * (1.0 - b_root_raw[s + 1])
        b_rung[s + 1] = upstream_r + step_inc

    # -------------------------------------------------------------------------
    # 2. Undifferentiated TWO-PHASE causal geometry on temporal bookmark units [93, 96]
    # -------------------------------------------------------------------------
    h_mean_ans, _, h_kurt_ans, h_disp_ans = compute_thought_dispersion(disc.head_ans, h_c_unit)
    h_mean_all, _, h_kurt_all, h_disp_all = compute_thought_dispersion(disc.head_all, h_c_unit)
    h_local_sm_ans, h_carrier_ans = _compute_local_smoothness_and_carrier(disc.head_ans, P_knn)
    h_local_sm_all, h_carrier_all = _compute_local_smoothness_and_carrier(disc.head_all, P_knn)
    h_local_sm = 0.5 * h_local_sm_ans + 0.5 * h_local_sm_all
    h_carrier = 0.5 * h_carrier_ans + 0.5 * h_carrier_all
    h_disp = 0.5 * h_disp_ans + 0.5 * h_disp_all
    h_kurt = 0.5 * h_kurt_ans + 0.5 * h_kurt_all
    h_focus = _unit_rank01(np.log((h_mean_ans + 1e-6) / (h_mean_all + 1e-6)))

    st_h = disc.static_head
    is_dsa = disc.head_is_dsa
    h_span_raw = np.where(
        is_dsa,
        np.clip(disc.head_mech["dsa_long"] + (1.0 - disc.head_mech["dsa_self"]) * 0.5, 0.0, 1.5),
        np.clip(disc.head_mech["kda_dec"], 0.0, 1.0),
    )
    h_root_raw = np.clip(st_h["v_embed_align"] / np.maximum(np.quantile(st_h["v_embed_align"], 0.99), 1e-6), 0.0, 1.0)
    h_gate_asym = np.clip(0.5 * _unit_rank01(st_h["write_erank"]) + 0.5 * _unit_rank01(st_h["copy_id"]), 0.0, 1.0)
    h_purity = _unit_rank01(st_h["o_erank"])
    h_smooth_phys = 1.0 / (1.0 + np.log1p(np.maximum(h_kurt, 0.0)))
    h_exit_phys = 1.0 - 1.0 / (1.0 + np.log1p(np.maximum(st_h["o_lm_kurt"], 0.0)))
    h_rung = np.zeros((N_STEPS_ALL, N_HEADS_PER_STEP), dtype=np.float64)
    h_rung[0] = 0.5 + 0.4 * (1.0 - h_root_raw[0])
    for l in range(1, N_STEPS_ALL):
        base_r = b_rung[l - 1].mean()
        h_rung[l] = base_r - 0.15 * h_root_raw[l] + 0.15 * _unit_rank01(st_h["vo_exit_align"][l])

    # -------------------------------------------------------------------------
    # 3. Undifferentiated physical geometry on shared continuous folds [92, 6144] + entry [33792]
    # -------------------------------------------------------------------------
    st_s = disc.static_shared
    s_root_raw = np.clip(st_s["wg_embed_align_static"] / np.maximum(np.quantile(st_s["wg_embed_align_static"], 0.99), 1e-6), 0.0, 1.0)
    s_asym_raw = -st_s["door_ug_asym_static"].astype(np.float64)
    s_asym_std = max(float(np.std(s_asym_raw)), 1e-6)
    s_gate_asym = 1.0 / (1.0 + np.exp(-np.clip((s_asym_raw - float(np.mean(s_asym_raw))) / s_asym_std, -6.0, 6.0)))
    s_purity = np.clip(st_s["w_gate_up_abs_cos"], 0.0, 1.0)
    s_smooth_phys = 1.0 / (1.0 + np.log1p(np.maximum(st_s["exit_kurtosis_static"], 0.0)))
    s_exit_phys = np.clip(
        0.5 * (1.0 - 1.0 / (1.0 + np.log1p(np.maximum(st_s["lm_kurt"], 0.0))))
        + 0.5 * (1.0 - 1.0 / (1.0 + np.log1p(np.maximum(st_s["exit_spikiness_max_rms"] - 1.0, 0.0)))),
        0.0,
        1.0,
    )
    s_focus = _unit_rank01(np.log((disc.shared_fin_mean + 1e-6) / (disc.shared_all_mean + 1e-6)))
    s_rung = np.empty((N_STEPS_MOE, N_SHARED_PER_STEP), dtype=np.float64)
    for m in range(N_STEPS_MOE):
        base_r = b_rung[m].mean()
        s_rung[m] = base_r - 0.10 * s_root_raw[m] + 0.10 * _unit_rank01(st_s["wd_exit_align_static"][m])

    # Entry root folds (universal continuous token-encoding manifold, zero Cloud exit/pinning penalty!)
    e_act_rank = _unit_rank01(disc.l0_dense_all_mean)
    e_rung = 0.2 + 0.5 * e_act_rank
    e_focus = _unit_rank01(np.log((disc.l0_dense_fin_mean + 1e-6) / (disc.l0_dense_all_mean + 1e-6)))
    e_smooth_phys = 0.65 + 0.25 * e_act_rank
    e_exit_phys = np.zeros(n_e := N_ENTRY_DENSE, dtype=np.float64)
    e_root_phys = np.zeros(n_e, dtype=np.float64)

    # -------------------------------------------------------------------------
    # 4. Assemble ONE flat unified node array `0 .. N-1` (ZERO human-box arrays!)
    # -------------------------------------------------------------------------
    n_b = N_STEPS_MOE * N_BRANCHES_PER_STEP       # 82,432
    n_h = N_STEPS_ALL * N_HEADS_PER_STEP          #  8,928
    n_s = N_STEPS_MOE * N_SHARED_PER_STEP         # 565,248
    N_tot = n_b + n_h + n_s + n_e                 # 690,400

    off_b = 0
    off_h = off_b + n_b
    off_s = off_h + n_h
    off_e = off_s + n_s

    tree_rung = np.concatenate([
        b_rung.reshape(-1),
        h_rung.reshape(-1),
        s_rung.reshape(-1),
        e_rung.reshape(-1),
    ]).astype(np.float32)

    node_mass = np.concatenate([
        disc.branch_params.reshape(-1),
        disc.head_params.reshape(-1),
        disc.shared_params.reshape(-1),
        disc.entry_params.reshape(-1),
    ]).astype(np.float32)

    bookmark_span = np.concatenate([
        np.zeros(n_b, dtype=np.float32),
        np.clip(h_span_raw.reshape(-1), 0.01, 1.5).astype(np.float32),
        np.zeros(n_s, dtype=np.float32),
        np.zeros(n_e, dtype=np.float32),
    ])

    fold_smoothness = np.concatenate([
        b_smooth_phys.reshape(-1),
        h_smooth_phys.reshape(-1),
        s_smooth_phys.reshape(-1),
        e_smooth_phys.reshape(-1),
    ]).astype(np.float32)

    fold_alignment = np.concatenate([
        np.clip(st_b["w1_w3_abs_cos_mean"], 0.0, 1.0).reshape(-1),
        _unit_rank01(st_h["write_erank"]).reshape(-1),
        np.clip(st_s["w_gate_up_abs_cos"], 0.0, 1.0).reshape(-1),
        np.full(n_e, 0.75, dtype=np.float32),
    ]).astype(np.float32)

    gate_value_asymmetry = np.concatenate([
        b_gate_asym.reshape(-1),
        h_gate_asym.reshape(-1),
        s_gate_asym.reshape(-1),
        np.full(n_e, 0.70, dtype=np.float32),
    ]).astype(np.float32)

    internal_purity = np.concatenate([
        b_purity.reshape(-1),
        h_purity.reshape(-1),
        s_purity.reshape(-1),
        np.full(n_e, 0.85, dtype=np.float32),
    ]).astype(np.float32)

    manifold_spread = np.concatenate([
        b_disp.reshape(-1),
        h_disp.reshape(-1),
        (0.35 + 0.50 * s_smooth_phys).reshape(-1),
        (0.60 + 0.30 * e_act_rank).reshape(-1),
    ]).astype(np.float32)

    local_traj_smoothness = np.concatenate([
        b_local_sm.reshape(-1),
        h_local_sm.reshape(-1),
        (0.55 * s_smooth_phys + 0.45 * s_gate_asym).reshape(-1),
        (0.65 + 0.25 * e_act_rank).reshape(-1),
    ]).astype(np.float32)

    carrier_projection = np.concatenate([
        b_carrier.reshape(-1),
        h_carrier.reshape(-1),
        # Continuous shared folds act partly as always-on carriers proportional to mean firing
        (0.35 + 0.45 * _unit_rank01(disc.shared_all_mean)).reshape(-1),
        (0.45 + 0.40 * e_act_rank).reshape(-1),
    ]).astype(np.float32)

    decision_vs_context_focus = np.concatenate([
        b_focus.reshape(-1),
        h_focus.reshape(-1),
        s_focus.reshape(-1),
        e_focus.reshape(-1),
    ]).astype(np.float32)

    exit_sharpness = np.concatenate([
        b_exit_phys.reshape(-1),
        h_exit_phys.reshape(-1),
        s_exit_phys.reshape(-1),
        e_exit_phys.reshape(-1),
    ]).astype(np.float32)

    root_pinning = np.concatenate([
        b_root_raw.reshape(-1),
        h_root_raw.reshape(-1),
        s_root_raw.reshape(-1),
        e_root_phys.reshape(-1),
    ]).astype(np.float32)

    flow_continuity = np.concatenate([
        (0.5 * _unit_rank01(b_flow) + 0.5 * _unit_rank01(b_ent)).reshape(-1),
        (0.5 * _unit_rank01(0.5 * h_mean_ans + 0.5 * h_mean_all) + 0.5 * _unit_rank01(st_h["h2h_control_bus_out"])).reshape(-1),
        _unit_rank01(0.5 * disc.shared_fin_mean + 0.5 * disc.shared_all_mean).reshape(-1),
        e_act_rank.reshape(-1),
    ]).astype(np.float32)

    decision_flow_amplitude = np.concatenate([
        b_mean_ans.reshape(-1),
        h_mean_ans.reshape(-1),
        disc.shared_fin_mean.reshape(-1),
        disc.l0_dense_fin_mean.reshape(-1),
    ]).astype(np.float32)

    context_flow_amplitude = np.concatenate([
        b_mean_all.reshape(-1),
        h_mean_all.reshape(-1),
        disc.shared_all_mean.reshape(-1),
        disc.l0_dense_all_mean.reshape(-1),
    ]).astype(np.float32)

    flow_amplitude = (0.5 * decision_flow_amplitude + 0.5 * context_flow_amplitude).astype(np.float32)

    # -------------------------------------------------------------------------
    # 5. Build ONE Truly Connected TWO-PHASE Unified Causal Graph (edge_kind = 0, 1, 2, 3)
    #    Strictly from undifferentiated Half-A trajectories + static geometry!
    # -------------------------------------------------------------------------
    src_list = []
    dst_list = []
    val_list = []
    kind_list = []

    # Kind 0: Forward causal handoff edges along increasing tree_rung (BOTH decision & context sweeps!)
    k_fwd = 6
    for s in range(N_STEPS_MOE - 1):
        for ti_s, tv_s in ((t_idx_ans[s], t_val_ans[s]), (t_idx_all[s], t_val_all[s])):
            w = tv_s[:, :k_fwd]
            di = ti_s[:, :k_fwd]
            nz = w > 1e-6
            if np.any(nz):
                si_local, _ = np.nonzero(nz)
                src_list.append(off_b + s * N_BRANCHES_PER_STEP + si_local.astype(np.int32))
                dst_list.append(off_b + (s + 1) * N_BRANCHES_PER_STEP + di[nz].astype(np.int32))
                val_list.append(w[nz].astype(np.float32))
                kind_list.append(np.full(int(nz.sum()), 0, dtype=np.uint8))

    # Kind 1: Within-rung co-firing bundle edges (BOTH decision tip & context sweep!)
    k_cof = 4
    b_mean_both = 0.5 * b_mean_ans + 0.5 * b_mean_all
    for s in range(N_STEPS_MOE):
        W_s = (0.5 * disc.branch_ans[:, s, :] + 0.5 * disc.branch_all[:, s, :]).astype(np.float32)  # [720, 896]
        col_n = np.maximum(np.linalg.norm(W_s, axis=0, keepdims=True), 1e-8)
        Wn = W_s / col_n
        G = (Wn.T @ Wn).astype(np.float32)
        np.fill_diagonal(G, 0.0)
        amp = np.sqrt(np.maximum(b_mean_both[s], 0.0)).astype(np.float32)
        G *= amp[:, None] * amp[None, :]
        si, di, vv = _top_k_links_from_sim(G, k=k_cof, min_val=1e-6)
        if si.size > 0:
            base = off_b + s * N_BRANCHES_PER_STEP
            src_list.append(base + si)
            dst_list.append(base + di)
            val_list.append(vv)
            kind_list.append(np.full(si.size, 1, dtype=np.uint8))

    # Kind 2: Bookmark <-> Fold & Bookmark -> Bookmark causal coupling edges (all 8,928 Bookmarks!)
    # Computed directly on the 720 unlabeled Half-A centered two-phase trajectories!
    k_b2f = 8
    k_b2b = 4
    for l in range(N_STEPS_ALL):
        Hl = (0.5 * disc.head_ans[:, l, :] + 0.5 * disc.head_all[:, l, :]).astype(np.float64)  # [720, 96]
        Hlc = Hl - Hl.mean(axis=0, keepdims=True)
        Hln = Hlc / np.maximum(np.linalg.norm(Hlc, axis=0, keepdims=True), 1e-8)
        base_h = off_h + l * N_HEADS_PER_STEP

        # 2a. Bookmark[l] -> adjacent routed folds at step s = l-1 (same rung) and s = l (next rung)
        for s_adj in (l - 1, l):
            if 0 <= s_adj < N_STEPS_MOE:
                Bs = (0.5 * disc.branch_ans[:, s_adj, :] + 0.5 * disc.branch_all[:, s_adj, :]).astype(np.float64)
                Bsc = Bs - Bs.mean(axis=0, keepdims=True)
                Bsn = Bsc / np.maximum(np.linalg.norm(Bsc, axis=0, keepdims=True), 1e-8)
                C_hb = np.maximum(Hln.T @ Bsn, 0.0)  # [96, 896]
                C_hb *= np.sqrt(np.maximum(b_mean_both[s_adj], 0.0))[None, :]
                si, di, vv = _top_k_links_from_sim(C_hb, k=k_b2f, min_val=1e-5)
                if si.size > 0:
                    base_b = off_b + s_adj * N_BRANCHES_PER_STEP
                    if s_adj == l - 1:
                        src_list.append(base_b + di)
                        dst_list.append(base_h + si)
                    else:
                        src_list.append(base_h + si)
                        dst_list.append(base_b + di)
                    val_list.append(vv)
                    kind_list.append(np.full(si.size, 2, dtype=np.uint8))

        # 2b. Bookmark[l] -> Bookmark[l+1] temporal control-bus chain
        if l + 1 < N_STEPS_ALL:
            Hn = (0.5 * disc.head_ans[:, l + 1, :] + 0.5 * disc.head_all[:, l + 1, :]).astype(np.float64)
            Hnc = Hn - Hn.mean(axis=0, keepdims=True)
            Hnn = Hnc / np.maximum(np.linalg.norm(Hnc, axis=0, keepdims=True), 1e-8)
            C_hh = np.maximum(Hln.T @ Hnn, 0.0)  # [96, 96]
            bus_w = np.sqrt(
                np.maximum(_unit_rank01(st_h["h2h_control_bus_out"][l]), 0.05)[:, None]
                * np.maximum(_unit_rank01(st_h["h2h_control_bus_in"][l + 1]), 0.05)[None, :]
            )
            C_hh *= bus_w
            si, di, vv = _top_k_links_from_sim(C_hh, k=k_b2b, min_val=1e-4)
            if si.size > 0:
                src_list.append(base_h + si)
                dst_list.append(off_h + (l + 1) * N_HEADS_PER_STEP + di)
                val_list.append(vv)
                kind_list.append(np.full(si.size, 2, dtype=np.uint8))

    # Kind 3: Continuous Shared-Fold & Entry-Fold rung bridges (connects every node to the unified mesh!)
    # Connect each continuous fold to a stable 2-anchor local rung pair (top-2 bookmarks by continuity)
    # so no single anchor drop can disconnect an entire continuous rung!
    h_mean_both = 0.5 * h_mean_ans + 0.5 * h_mean_all
    for m in range(N_STEPS_MOE):
        hub_scores = h_mean_both[m + 1] * (0.2 + h_span_raw[m + 1])
        top2 = np.argsort(-hub_scores, kind="mergesort")[:2]
        s_base = off_s + m * N_SHARED_PER_STEP
        s_nodes = np.arange(s_base, s_base + N_SHARED_PER_STEP, dtype=np.int32)
        s_raw = 0.5 * disc.shared_fin_mean[m] + 0.5 * disc.shared_all_mean[m]
        s_norm = s_raw / max(float(np.mean(s_raw)), 1e-8)
        s_w = (np.maximum(s_norm, 1e-4) * (0.5 + 0.5 * s_gate_asym[m])).astype(np.float32)
        # Split across top-2 local anchors evenly (same 1 edge/node budget, 2x resilience!)
        hub0 = off_h + (m + 1) * N_HEADS_PER_STEP + int(top2[0])
        hub1 = off_h + (m + 1) * N_HEADS_PER_STEP + int(top2[1])
        hubs = np.where((np.arange(N_SHARED_PER_STEP) % 2) == 0, hub0, hub1).astype(np.int32)
        src_list.append(hubs)
        dst_list.append(s_nodes)
        val_list.append(s_w)
        kind_list.append(np.full(N_SHARED_PER_STEP, 3, dtype=np.uint8))

    entry_hub_local = int(np.argmax(h_mean_both[0] * (0.2 + h_span_raw[0])))
    entry_hub_global = off_h + entry_hub_local
    e_nodes = np.arange(off_e, off_e + n_e, dtype=np.int32)
    e_w = np.maximum(0.5 * disc.l0_dense_fin_mean + 0.5 * disc.l0_dense_all_mean, 1e-5).astype(np.float32)
    src_list.append(e_nodes)
    dst_list.append(np.full(n_e, entry_hub_global, dtype=np.int32))
    val_list.append(e_w)
    kind_list.append(np.full(n_e, 3, dtype=np.uint8))

    edge_src = np.concatenate(src_list).astype(np.int32)
    edge_dst = np.concatenate(dst_list).astype(np.int32)
    edge_flow = np.concatenate(val_list).astype(np.float32)
    edge_kind = np.concatenate(kind_list).astype(np.uint8)

    # -------------------------------------------------------------------------
    # 6. Compact unlabeled two-phase per-trajectory active flows
    #    Decision-tip (`[720, 512]`) + Full context-reading (`[720, 1024]`) sweeps!
    # -------------------------------------------------------------------------
    def _pack_top_traj(b_arr: np.ndarray, h_arr: np.ndarray, k_traj: int = 512) -> Tuple[np.ndarray, np.ndarray]:
        bf = b_arr.reshape(P, n_b).astype(np.float32)
        hf = h_arr.reshape(P, n_h).astype(np.float32)
        bs = bf / np.maximum(np.linalg.norm(bf, axis=1, keepdims=True), 1e-8)
        hs = hf / np.maximum(np.linalg.norm(hf, axis=1, keepdims=True), 1e-8)
        joint = np.concatenate([bs, hs], axis=1)  # indices 0..91359 match unified IDs!
        top_idx = np.argpartition(-joint, k_traj, axis=1)[:, :k_traj]
        top_val = np.take_along_axis(joint, top_idx, axis=1)
        ord_t = np.argsort(-top_val, axis=1, kind="mergesort")
        nodes = np.take_along_axis(top_idx, ord_t, axis=1).astype(np.int32)
        flows = np.take_along_axis(top_val, ord_t, axis=1).astype(np.float16)
        return nodes, flows

    traj_decision_nodes, traj_decision_flow = _pack_top_traj(disc.branch_ans, disc.head_ans, k_traj=512)
    traj_context_nodes, traj_context_flow = _pack_top_traj(disc.branch_all, disc.head_all, k_traj=1024)

    # Save strictly human-box-free `unified_network_canvas.npz`!
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas_path = out_dir / "unified_network_canvas.npz"
    canvas_arrays = {
        "tree_rung": tree_rung,
        "node_mass": node_mass,
        "bookmark_span": bookmark_span,
        "fold_smoothness": fold_smoothness,
        "fold_alignment": fold_alignment,
        "gate_value_asymmetry": gate_value_asymmetry,
        "internal_purity": internal_purity,
        "manifold_spread": manifold_spread,
        "local_traj_smoothness": local_traj_smoothness,
        "carrier_projection": carrier_projection,
        "decision_vs_context_focus": decision_vs_context_focus,
        "exit_sharpness": exit_sharpness,
        "root_pinning": root_pinning,
        "flow_continuity": flow_continuity,
        "flow_amplitude": flow_amplitude,
        "decision_flow_amplitude": decision_flow_amplitude,
        "context_flow_amplitude": context_flow_amplitude,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_flow": edge_flow,
        "edge_kind": edge_kind,
        "traj_embed": traj_embed,
        "traj_active_nodes": traj_decision_nodes,
        "traj_active_flow": traj_decision_flow,
        "traj_context_nodes": traj_context_nodes,
        "traj_context_flow": traj_context_flow,
    }
    forbidden_substrings = ("layer", "expert", "head", "shared", "spine", "ring", "half_b", "holdout")
    for k, arr in canvas_arrays.items():
        assert not any(f in k.lower() for f in forbidden_substrings), f"Human-box key leaked into canvas: {k}"
        assert np.all(np.isfinite(arr)), f"Non-finite values in canvas[{k}]"

    np.savez_compressed(canvas_path, **canvas_arrays)
    canvas_mib = canvas_path.stat().st_size / (1024 * 1024)

    # Save opaque reverse lookup table strictly inside `boundary` out folder (NEVER loaded by discovery!)
    storage_kind = np.concatenate([
        np.full(n_b, 0, dtype=np.uint8),
        np.full(n_h, 1, dtype=np.uint8),
        np.full(n_s, 2, dtype=np.uint8),
        np.full(n_e, 3, dtype=np.uint8),
    ])
    storage_slot_a = np.concatenate([
        np.repeat(np.arange(1, N_STEPS_ALL, dtype=np.uint16), N_BRANCHES_PER_STEP),
        np.repeat(np.arange(0, N_STEPS_ALL, dtype=np.uint16), N_HEADS_PER_STEP),
        np.repeat(np.arange(1, N_STEPS_ALL, dtype=np.uint16), N_SHARED_PER_STEP),
        np.zeros(n_e, dtype=np.uint16),
    ])
    storage_slot_b = np.concatenate([
        np.tile(np.arange(N_BRANCHES_PER_STEP, dtype=np.uint32), N_STEPS_MOE),
        np.tile(np.arange(N_HEADS_PER_STEP, dtype=np.uint32), N_STEPS_ALL),
        np.tile(np.arange(N_SHARED_PER_STEP, dtype=np.uint32), N_STEPS_MOE),
        np.arange(n_e, dtype=np.uint32),
    ])
    rev_path = out_dir / "boundary_node_to_storage_map.npz"
    np.savez_compressed(
        rev_path,
        storage_kind=storage_kind,
        storage_slot_a=storage_slot_a,
        storage_slot_b=storage_slot_b,
    )

    dt = time.perf_counter() - t0
    uniq_rung_frac = float(np.unique(tree_rung[:n_b]).size / float(n_b))
    edge_counts = {int(k): int(np.sum(edge_kind == k)) for k in (0, 1, 2, 3)}
    # Check how many unique nodes touch at least one edge
    touched = np.zeros(N_tot, dtype=bool)
    touched[edge_src] = True
    touched[edge_dst] = True
    meta = {
        "status": "ok",
        "canvas_version": "v2_unified_connected_manifold",
        "elapsed_sec": round(dt, 2),
        "n_nodes": int(N_tot),
        "n_edges": int(edge_src.size),
        "edge_counts_by_kind": {
            "0_forward_handoff": edge_counts[0],
            "1_within_rung_cofire": edge_counts[1],
            "2_bookmark_coupling": edge_counts[2],
            "3_continuous_fold_bridge": edge_counts[3],
        },
        "connected_node_frac": round(float(touched.mean()), 4),
        "n_trajectories": int(P),
        "tree_rung_min_max": [round(float(tree_rung.min()), 4), round(float(tree_rung.max()), 4)],
        "continuous_rung_unique_frac": round(uniq_rung_frac, 4),
        "canvas_mib": round(canvas_mib, 2),
        "total_node_mass_B": round(float(node_mass.sum() / 1e9), 2),
        "canvas_keys": list(canvas_arrays.keys()),
    }
    with open(out_dir / "canvas_manifest.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[storage_to_canvas OK] {json.dumps(meta)}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify_det", action="store_true")
    args = ap.parse_args()
    compile_canvas()
    if args.verify_det:
        a1 = np.load(CANVAS_OUT_DIR / "unified_network_canvas.npz")
        r1 = a1["tree_rung"].copy()
        s1 = a1["local_traj_smoothness"].copy()
        e1 = a1["edge_flow"].copy()
        compile_canvas()
        a2 = np.load(CANVAS_OUT_DIR / "unified_network_canvas.npz")
        diff_r = float(np.max(np.abs(r1 - a2["tree_rung"])))
        diff_s = float(np.max(np.abs(s1 - a2["local_traj_smoothness"])))
        diff_e = float(np.max(np.abs(e1 - a2["edge_flow"])))
        assert diff_r == 0.0 and diff_s == 0.0 and diff_e == 0.0, f"Non-determinism: {diff_r}, {diff_s}, {diff_e}"
        print(f"[storage_to_canvas DET=0.0 PASS] diff_rung={diff_r} diff_smooth={diff_s} diff_edge={diff_e}")
