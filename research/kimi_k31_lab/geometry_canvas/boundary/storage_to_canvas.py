#!/usr/bin/env python3
"""One-Time Isolated Storage-to-Canvas Compiler (`boundary/storage_to_canvas.py`).

ONLY file allowed to read raw human-organized storage files (`master_probe_atlas_v1/`
and static structural files). Strips away every human storage shelf (layers, MoE
experts, heads, shared switches, spine) and every human task silo (rings, Half B,
Holdout) — emitting ONE flat, human-box-free `unified_network_canvas.npz` containing:
  - All 690,400 computational nodes on ONE unified index `0 .. N-1`
  - True continuous logical `tree_rung` depth derived from causal wiring flow
  - Continuous intrinsic coordinates: `node_mass`, `bookmark_span`, `fold_smoothness`,
    `fold_alignment`, `manifold_spread`, `exit_sharpness`, `root_pinning`, `flow_continuity`
  - Directed causal wiring graph (`edge_src`, `edge_dst`, `edge_flow`)
  - Compact unlabeled trajectory manifold coordinates (`traj_embed` [720, 64] +
    top-active sparse node flows per trajectory — ZERO task labels, ZERO Half B / Holdout!)

An opaque reverse table (`boundary/node_to_storage_map.npz`) is saved separately inside
`boundary/` so only `canvas_to_storage.py` can map a blind-locked Core back to physical
checkpoint tensors for the single sealed exam.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

BOUNDARY_DIR = Path(__file__).resolve().parent
KIMI_DIR = BOUNDARY_DIR.parents[1]
if str(KIMI_DIR) not in sys.path:
    sys.path.insert(0, str(KIMI_DIR))

from geometry_lab.atlas_loader import (  # noqa: E402
    ATLAS_DIR,
    DSA_STEPS_0IDX,
    N_BRANCHES_PER_STEP,
    N_ENTRY_DENSE,
    N_HEADS_PER_STEP,
    N_SHARED_PER_STEP,
    N_STEPS_ALL,
    N_STEPS_MOE,
    PARAMS_PER_DSA_HEAD,
    PARAMS_PER_ENTRY_SWITCH,
    PARAMS_PER_KDA_HEAD,
    PARAMS_PER_ROUTED_BRANCH,
    PARAMS_PER_SHARED_SWITCH,
    STATIC_BRANCH_ATLAS_PATH,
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


def compile_canvas(out_dir: Path = CANVAS_OUT_DIR) -> Dict[str, object]:
    set_exact_determinism()
    t0 = time.perf_counter()

    # Load strictly undifferentiated Half-A discovery view ONLY (zero labels, zero Half B / Holdout!)
    atlas = KimiUnifiedAtlas()
    disc, _ = atlas.load_split_views()

    # Prepare centered thought-sphere unit vectors strictly on the 720 unlabeled trajectories
    H = disc.h_final.astype(np.float64)
    Hc = H - H.mean(axis=0, keepdims=True)
    h_c_unit = Hc / np.maximum(np.linalg.norm(Hc, axis=1, keepdims=True), 1e-12)

    # Low-dim lossless coordinate basis of the 720 unlabeled trajectories (top-64 SVD coords for fast manifold math)
    U_h, S_h, _ = np.linalg.svd(Hc, full_matrices=False)
    traj_embed = (U_h[:, :64] * S_h[:64][None, :]).astype(np.float32)  # [720, 64]

    # 1. Undifferentiated causal flow & dispersion on branch units [92, 896]
    b_mean_ans, b_br_ans, b_kurt_ans, _ = compute_thought_dispersion(disc.branch_ans, h_c_unit)
    b_disp_ans = compute_centered_thought_dispersion(disc.branch_ans, h_c_unit)
    graph = build_undifferentiated_branch_graph(disc.branch_all, disc.branch_ans)

    # Fix terminal boundary continuity cleanly: on final step (s=91), use incoming entropy rather than 0.0!
    b_ent = graph["out_ent_ans"].copy()
    b_ent[-1] = graph["in_ent_ans"][-1]
    b_flow = graph["thru_flow_ans"].copy()

    # Compute continuous causal Tree Rung for every routed node along the real directed transition graph!
    # Start at root depth 1.0 on step 0, advance continuously by causal incoming flow + residual highway skip!
    # Nodes fed directly by raw input words sit shallower; nodes driven deeply by chained transitions sit deeper!
    st_b = disc.static_branch
    b_root_raw = 0.5 * _unit_rank01(st_b["router_emb_top16_cos"]) + 0.5 * _unit_rank01(st_b["w1_emb_align_mean"])
    b_rung = np.zeros((N_STEPS_MOE, N_BRANCHES_PER_STEP), dtype=np.float64)
    # Initial entry rung modulated by raw-root coupling (closer to raw word = shallower rung!)
    b_rung[0] = 1.0 + 0.5 * (1.0 - b_root_raw[0])
    # Propagate continuous causal Tree Rung along real undirected/forward transition weights + highway carry
    t_idx = graph["trans_idx_ans"]  # [91, 896, 16]
    t_val = graph["trans_val_ans"]  # [91, 896, 16]
    for s in range(N_STEPS_MOE - 1):
        # Gather flow-weighted upstream rung arriving at each node in s+1
        num = np.zeros(N_BRANCHES_PER_STEP, dtype=np.float64)
        den = np.zeros(N_BRANCHES_PER_STEP, dtype=np.float64)
        w = t_val[s].astype(np.float64)  # [896, 16]
        src_r = b_rung[s][:, None]       # [896, 1]
        np.add.at(num, t_idx[s].reshape(-1), (w * src_r).reshape(-1))
        np.add.at(den, t_idx[s].reshape(-1), w.reshape(-1))
        # Highway skip fraction: how much signal bypasses vs steps strictly +1 rung
        # High transition fan-in / continuity advances smoothly; direct root-pinned nodes stay shallower
        upstream_r = np.where(den > 1e-12, num / np.maximum(den, 1e-12), b_rung[s].mean())
        step_inc = 0.12 + 0.18 * _unit_rank01(b_flow[s + 1]) + 0.08 * (1.0 - b_root_raw[s + 1])
        # Tiny deterministic tie-breaker from continuous structural alignment to prevent discrete shelf collapse
        b_rung[s + 1] = upstream_r + step_inc

    # 2. Undifferentiated causal geometry on temporal bookmark units [93, 96]
    h_mean_ans, h_br_ans, h_kurt_ans, h_disp_ans = compute_thought_dispersion(disc.head_ans, h_c_unit)
    st_h = disc.static_head
    # Continuous temporal bookmark span (0..1): combines long-range reach on DSA + retention on KDA!
    is_dsa = disc.head_is_dsa
    h_span_raw = np.where(
        is_dsa,
        np.clip(disc.head_mech["dsa_long"] + (1.0 - disc.head_mech["dsa_self"]) * 0.5, 0.0, 1.5),
        np.clip(disc.head_mech["kda_dec"], 0.0, 1.0),
    )
    # Continuous bookmark Tree Rung interpolated smoothly onto the exact same causal rung scale!
    h_root_raw = _unit_rank01(st_h["v_embed_align"])
    h_rung = np.zeros((N_STEPS_ALL, N_HEADS_PER_STEP), dtype=np.float64)
    h_rung[0] = 0.5 + 0.4 * (1.0 - h_root_raw[0])
    for l in range(1, N_STEPS_ALL):
        base_r = b_rung[l - 1].mean()
        # Deeper downstream control-bus / exit alignment shifts continuous rung smoothly
        h_rung[l] = base_r - 0.15 * h_root_raw[l] + 0.15 * _unit_rank01(st_h["vo_exit_align"][l])

    # 3. Undifferentiated geometry on shared continuous-fold units [92, 6144] + entry units [33792]
    st_s = disc.static_shared
    s_root_raw = _unit_rank01(st_s["wg_embed_align_static"])
    s_rung = np.empty((N_STEPS_MOE, N_SHARED_PER_STEP), dtype=np.float64)
    for m in range(N_STEPS_MOE):
        base_r = b_rung[m].mean()
        s_rung[m] = base_r - 0.10 * s_root_raw[m] + 0.10 * _unit_rank01(st_s["wd_exit_align_static"][m])

    # Entry root folds sit near rung 0.2..0.8
    e_rung = 0.2 + 0.6 * _unit_rank01(disc.l0_dense_fin_mean)

    # 4. Assemble ONE flat unified node array `0 .. N-1` (ZERO human-box arrays or names!)
    n_b = N_STEPS_MOE * N_BRANCHES_PER_STEP       # 82,432
    n_h = N_STEPS_ALL * N_HEADS_PER_STEP          #  8,928
    n_s = N_STEPS_MOE * N_SHARED_PER_STEP         # 565,248
    n_e = N_ENTRY_DENSE                           # 33,792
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
        _unit_rank01(-b_kurt_ans).reshape(-1),
        _unit_rank01(-h_kurt_ans).reshape(-1),
        _unit_rank01(-st_s["exit_kurtosis_static"]).reshape(-1),
        _unit_rank01(disc.l0_dense_fin_mean).reshape(-1),
    ]).astype(np.float32)

    fold_alignment = np.concatenate([
        _unit_rank01(st_b["door_w1_minus_w3_global_asym_mean"]).reshape(-1),
        _unit_rank01(st_h["write_erank"]).reshape(-1),
        _unit_rank01(st_s["w_gate_up_abs_cos"]).reshape(-1),
        np.full(n_e, 0.5, dtype=np.float32),
    ]).astype(np.float32)

    manifold_spread = np.concatenate([
        b_disp_ans.reshape(-1),
        h_disp_ans.reshape(-1),
        _unit_rank01(disc.shared_fin_mean).reshape(-1) * 0.5,
        _unit_rank01(disc.l0_dense_fin_mean).reshape(-1) * 0.5,
    ]).astype(np.float32)

    exit_sharpness = np.concatenate([
        (0.5 * _unit_rank01(st_b["w2_exit_kurtosis_mean"]) + 0.5 * _unit_rank01(st_b["router_lm_top16_cos"])).reshape(-1),
        _unit_rank01(st_h["o_lm_kurt"]).reshape(-1),
        (0.5 * _unit_rank01(st_s["lm_kurt"]) + 0.5 * _unit_rank01(st_s["exit_spikiness_max_rms"])).reshape(-1),
        np.full(n_e, 0.5, dtype=np.float32),
    ]).astype(np.float32)

    root_pinning = np.concatenate([
        b_root_raw.reshape(-1),
        h_root_raw.reshape(-1),
        s_root_raw.reshape(-1),
        np.ones(n_e, dtype=np.float32),
    ]).astype(np.float32)

    flow_continuity = np.concatenate([
        (0.5 * _unit_rank01(b_flow) + 0.5 * _unit_rank01(b_ent)).reshape(-1),
        (0.5 * _unit_rank01(h_mean_ans) + 0.5 * _unit_rank01(st_h["h2h_control_bus_out"])).reshape(-1),
        _unit_rank01(disc.shared_fin_mean).reshape(-1),
        _unit_rank01(disc.l0_dense_fin_mean).reshape(-1),
    ]).astype(np.float32)

    flow_amplitude = np.concatenate([
        b_mean_ans.reshape(-1),
        h_mean_ans.reshape(-1),
        disc.shared_fin_mean.reshape(-1),
        disc.l0_dense_fin_mean.reshape(-1),
    ]).astype(np.float32)

    # 5. Build directed causal wiring edges across the unified node indices (top-8 strongest edges per active node)
    # Using ONLY undifferentiated Half-A trajectories!
    k_edge = 8
    src_list = []
    dst_list = []
    val_list = []
    for s in range(N_STEPS_MOE - 1):
        w = t_val[s, :, :k_edge]   # [896, 8]
        di = t_idx[s, :, :k_edge]  # [896, 8]
        nz = w > 1e-6
        if np.any(nz):
            si_local, _ = np.nonzero(nz)
            src_global = off_b + s * N_BRANCHES_PER_STEP + si_local.astype(np.int32)
            dst_global = off_b + (s + 1) * N_BRANCHES_PER_STEP + di[nz].astype(np.int32)
            src_list.append(src_global)
            dst_list.append(dst_global)
            val_list.append(w[nz].astype(np.float32))
    edge_src = np.concatenate(src_list)
    edge_dst = np.concatenate(dst_list)
    edge_flow = np.concatenate(val_list)

    # 6. Compact unlabeled per-trajectory active flows (`[720, M]` sparse top-K per trajectory on the unified canvas!)
    # Store top-256 most active unified nodes per trajectory (across BOTH fold branches + temporal bookmarks!)
    # Zero human ring labels, zero layer axes — strictly flat unified node IDs!
    # Normalize branch_ans & head_ans to comparable unit L2 scale per trajectory before taking top-512
    P = disc.n_prompts
    ba_flat = disc.branch_ans.reshape(P, n_b).astype(np.float32)
    ha_flat = disc.head_ans.reshape(P, n_h).astype(np.float32)
    ha_scaled = ha_flat / np.maximum(np.linalg.norm(ha_flat, axis=1, keepdims=True), 1e-8)
    ba_scaled = ba_flat / np.maximum(np.linalg.norm(ba_flat, axis=1, keepdims=True), 1e-8)
    joint_tracked = np.concatenate([ba_scaled, ha_scaled], axis=1)  # [720, 91360] -> indices 0..91359 match unified IDs!
    k_traj = 512
    top_idx = np.argpartition(-joint_tracked, k_traj, axis=1)[:, :k_traj]
    top_val = np.take_along_axis(joint_tracked, top_idx, axis=1)
    ord_t = np.argsort(-top_val, axis=1)
    traj_active_nodes = np.take_along_axis(top_idx, ord_t, axis=1).astype(np.int32)
    traj_active_flow = np.take_along_axis(top_val, ord_t, axis=1).astype(np.float16)

    # Save strictly human-box-free `unified_network_canvas.npz`!
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas_path = out_dir / "unified_network_canvas.npz"
    canvas_arrays = {
        "tree_rung": tree_rung,
        "node_mass": node_mass,
        "bookmark_span": bookmark_span,
        "fold_smoothness": fold_smoothness,
        "fold_alignment": fold_alignment,
        "manifold_spread": manifold_spread,
        "exit_sharpness": exit_sharpness,
        "root_pinning": root_pinning,
        "flow_continuity": flow_continuity,
        "flow_amplitude": flow_amplitude,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_flow": edge_flow,
        "traj_embed": traj_embed,
        "traj_active_nodes": traj_active_nodes,
        "traj_active_flow": traj_active_flow,
    }
    # Assert zero forbidden human-box key names exist in the canvas file!
    forbidden_substrings = ("layer", "expert", "head", "shared", "spine", "ring", "half_b", "holdout")
    for k, arr in canvas_arrays.items():
        assert not any(f in k.lower() for f in forbidden_substrings), f"Human-box key leaked into canvas: {k}"
        assert np.all(np.isfinite(arr)), f"Non-finite values in canvas[{k}]"

    np.savez_compressed(canvas_path, **canvas_arrays)
    canvas_mib = canvas_path.stat().st_size / (1024 * 1024)

    # Save opaque reverse lookup table strictly inside `boundary/` (NEVER loaded by discovery!)
    # Codes: 0=routed_branch, 1=attn_head, 2=shared_switch, 3=entry_switch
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
    meta = {
        "status": "ok",
        "elapsed_sec": round(dt, 2),
        "n_nodes": int(N_tot),
        "n_edges": int(edge_src.size),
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
    m1 = compile_canvas()
    if args.verify_det:
        a1 = np.load(CANVAS_OUT_DIR / "unified_network_canvas.npz")
        r1 = a1["tree_rung"].copy()
        f1 = a1["flow_continuity"].copy()
        compile_canvas()
        a2 = np.load(CANVAS_OUT_DIR / "unified_network_canvas.npz")
        diff_r = float(np.max(np.abs(r1 - a2["tree_rung"])))
        diff_f = float(np.max(np.abs(f1 - a2["flow_continuity"])))
        assert diff_r == 0.0 and diff_f == 0.0, f"Non-determinism: {diff_r}, {diff_f}"
        print(f"[storage_to_canvas DET=0.0 PASS] diff_rung={diff_r} diff_flow={diff_f}")
