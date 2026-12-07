#!/usr/bin/env python3
"""Blind Network-Native Manifold Topology Discovery (`manifold_topology.py`).

Imports ONLY `canvas_api.load_canvas()` — ZERO human storage boxes, ZERO task silos,
ZERO labels, ZERO benchmark grading.

Decomposes all 690,400 nodes on the unified continuous computational manifold into
intrinsic geometric fields:
  1. `spectral_path_energy`: fraction of centered trajectory variance lying on the
     smooth low-frequency geodesic Laplacian modes of `traj_embed` (factoring out
     both flat constant carriers and high-frequency single-pocket spikes).
  2. `path_persistence`: root-to-tip multi-hop causal through-current across the
     unified graph (forward handoffs + within-rung co-firing + Bookmark coupling).
  3. `bookmark_coupling`: cross-rung temporal anchor coupling between long-span
     Attention Bookmarks and smooth compositional paths.
  4. `compositional_coherence`: unified intrinsic Reasoning Path score (smooth
     compositional trajectory structure + nonlinear decision-fold asymmetry +
     multi-rung causal persistence + Bookmark coupling, decoupled from flat carriers).
  5. `cloud_prickliness`: unified intrinsic Encyclopedia Cloud score (localized
     high-frequency trajectory spike + sharp direct exit / root pinning + linear
     value-lookup bias + causal cul-de-sac termination).
  6. `hybrid_overgrowth`: Recursive-Generalization overlap score identifying nodes
     that sit ON a compositional path while simultaneously carrying prickly Cloud
     offshoots / low internal purity (targets for Phase 3 micro-shearing).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

CANVAS_DIR = Path(__file__).resolve().parent
if str(CANVAS_DIR) not in sys.path:
    sys.path.insert(0, str(CANVAS_DIR))

from canvas_api import UnifiedNetworkCanvas, load_canvas  # noqa: E402

OUT_DIR = CANVAS_DIR.parent / "out" / "geometry_canvas"


def _rank01(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Exact deterministic tie-averaged rank transform into `[0.0, 1.0]`."""
    arr = np.asarray(x, dtype=np.float64)
    if mask is None:
        n = arr.size
        if n <= 1:
            return np.zeros_like(arr, dtype=np.float64)
        order = np.argsort(arr, kind="mergesort")
        xs = arr[order]
        change = np.flatnonzero(xs[1:] != xs[:-1]) + 1
        starts = np.empty(change.size + 1, dtype=np.int64)
        ends = np.empty(change.size + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = change
        ends[:-1] = change
        ends[-1] = n
        mids = 0.5 * (starts + ends - 1)
        out = np.empty(n, dtype=np.float64)
        out[order] = np.repeat(mids, ends - starts) / float(n - 1)
        return out
    out = np.zeros_like(arr, dtype=np.float64)
    if np.any(mask):
        out[mask] = _rank01(arr[mask], mask=None)
    return out


def compute_geodesic_spectral_modes(
    canvas: UnifiedNetworkCanvas, n_modes: int = 16
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact non-trivial smooth normalized Laplacian eigenvectors of `traj_embed` kNN graph.

    Uses exact symmetric degree normalization `D^{-1/2} W D^{-1/2}` so all eigenvalues
    lie strictly in `[-1.0, +1.0]` with trivial top mode `lambda_0 = 1.0`.
    """
    P_knn = canvas.trajectory_knn_graph(k=16)
    W = 0.5 * (P_knn + P_knn.T)
    deg = np.maximum(W.sum(axis=1), 1e-12)
    inv_sqrt_d = 1.0 / np.sqrt(deg)
    S = (W * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    eigvals, eigvecs = np.linalg.eigh(S)
    order = np.argsort(-eigvals, kind="mergesort")
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    # Drop the trivial degree-weighted constant mode (index 0, eigenvalue = 1.0)
    # and project explicitly orthogonal to uniform constant 1_P for exact de-carrying
    ones = np.ones((S.shape[0], 1), dtype=np.float64) / np.sqrt(float(S.shape[0]))
    cand = eigvecs[:, 1 : n_modes + 1].copy()
    cand -= ones @ (ones.T @ cand)
    Q, _ = np.linalg.qr(cand)
    return Q[:, :n_modes], eigvals[1 : n_modes + 1], P_knn


def compute_trajectory_spectral_fields(
    canvas: UnifiedNetworkCanvas,
    V_smooth: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Decompose per-node unlabeled two-phase trajectory profiles into smooth vs. spiky energy.

    Operates strictly on `traj_active_nodes/flow` (decision tip) and
    `traj_context_nodes/flow` (context sweep) across the 720 unlabeled trajectories.
    """
    N = canvas.n_nodes
    P = canvas.n_trajectories

    def _spectral_on_sparse(
        nodes_2d: np.ndarray, flows_2d: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        flat_n = nodes_2d.reshape(-1)
        flat_f = flows_2d.reshape(-1).astype(np.float64)
        uniq_nodes, inv = np.unique(flat_n, return_inverse=True)
        M = uniq_nodes.size
        # Build dense [P, M] active matrix for tracked nodes (M is ~15k-30k -> tiny ~100MB!)
        p_idx = np.repeat(np.arange(P, dtype=np.int32), nodes_2d.shape[1])
        F = np.zeros((P, M), dtype=np.float64)
        np.add.at(F, (p_idx, inv), flat_f)

        # Center across trajectories (removes trivial constant carrier!)
        mean_f = F.mean(axis=0, keepdims=True)
        Fc = F - mean_f
        tot_var = np.sum(Fc * Fc, axis=0)  # [M]

        # Smooth low-frequency geodesic energy: ||V_smooth^T Fc||^2 / ||Fc||^2
        proj = V_smooth.T @ Fc  # [n_modes, M]
        smooth_var = np.sum(proj * proj, axis=0)
        smooth_frac = np.where(tot_var > 1e-12, smooth_var / np.maximum(tot_var, 1e-12), 0.0)
        spiky_frac = np.where(tot_var > 1e-12, np.clip(1.0 - smooth_frac, 0.0, 1.0), 0.0)

        # Effective trajectory participation (inverse Herfindahl on F) normalized to [0, 1]
        s1 = F.sum(axis=0)
        s2 = np.sum(F * F, axis=0)
        eff_part = np.where(s2 > 1e-12, (s1 * s1) / (float(P) * np.maximum(s2, 1e-12)), 0.0)

        # Local pocket concentration: max_p F / mean_p F (normalized spike height)
        peak_ratio = np.where(s1 > 1e-12, (F.max(axis=0) * float(P)) / np.maximum(s1, 1e-12), 0.0)

        out_sm = np.zeros(N, dtype=np.float64)
        out_sp = np.zeros(N, dtype=np.float64)
        out_ep = np.zeros(N, dtype=np.float64)
        out_pk = np.zeros(N, dtype=np.float64)
        out_sm[uniq_nodes] = smooth_frac
        out_sp[uniq_nodes] = spiky_frac
        out_ep[uniq_nodes] = eff_part
        out_pk[uniq_nodes] = peak_ratio
        return out_sm, out_sp, out_ep, out_pk

    dec_sm, dec_sp, dec_ep, dec_pk = _spectral_on_sparse(
        canvas.traj_active_nodes, canvas.traj_active_flow
    )
    ctx_sm, ctx_sp, ctx_ep, ctx_pk = _spectral_on_sparse(
        canvas.traj_context_nodes, canvas.traj_context_flow
    )

    tracked_mask = (dec_ep > 0.0) | (ctx_ep > 0.0)
    # Blend decision-tip + context-sweep smooth spectral energy (decision weighted 0.65, context 0.35)
    both_active = (dec_ep > 0.0) & (ctx_ep > 0.0)
    spectral_smooth = np.where(
        both_active,
        0.65 * dec_sm + 0.35 * ctx_sm,
        np.where(dec_ep > 0.0, dec_sm, ctx_sm),
    )
    spectral_spiky = np.where(
        both_active,
        0.65 * dec_sp + 0.35 * ctx_sp,
        np.where(dec_ep > 0.0, dec_sp, ctx_sp),
    )
    # For non-tracked continuous folds (not in top-512 sparse snapshots), inherit exact local_traj_smoothness
    spectral_smooth = np.where(tracked_mask, spectral_smooth, canvas.local_traj_smoothness.astype(np.float64))
    spectral_spiky = np.where(
        tracked_mask,
        spectral_spiky,
        np.clip(1.0 - canvas.fold_smoothness.astype(np.float64), 0.0, 1.0),
    )

    return {
        "tracked_mask": tracked_mask,
        "spectral_path_energy": spectral_smooth,
        "spectral_spike_energy": spectral_spiky,
        "dec_spectral_smooth": dec_sm,
        "ctx_spectral_smooth": ctx_sm,
        "dec_participation": dec_ep,
        "ctx_participation": ctx_ep,
        "peak_spike_ratio": np.maximum(dec_pk, ctx_pk),
    }


def compute_causal_persistence_and_bookmarks(
    canvas: UnifiedNetworkCanvas,
    smooth_weight: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute exact root-to-tip causal persistence & Bookmark coupling on the unified graph.

    Uses a continuous `tree_rung`-ordered forward sweep (root -> tip) and backward sweep
    (tip -> root) over `48` fine continuous rung strata so causal current travels the
    ENTIRE manifold without any fixed-hop horizon or discrete storage shelves!
    """
    N = canvas.n_nodes
    rung = canvas.tree_rung.astype(np.float64)
    src = canvas.edge_src
    dst = canvas.edge_dst
    flow = canvas.edge_flow.astype(np.float64)
    kind = canvas.edge_kind

    # Forward-moving causal edges (handoffs kind=0 and Bookmark links kind=2 moving forward in tree_rung)
    fwd_mask = ((kind == 0) | (kind == 2)) & (rung[dst] > rung[src] + 1e-4)
    f_src = src[fwd_mask]
    f_dst = dst[fwd_mask]
    f_w = flow[fwd_mask]

    out_sum = np.zeros(N, dtype=np.float64)
    in_sum = np.zeros(N, dtype=np.float64)
    np.add.at(out_sum, f_src, f_w)
    np.add.at(in_sum, f_dst, f_w)
    f_w_out = f_w / np.maximum(out_sum[f_src], 1e-12)
    f_w_in = f_w / np.maximum(in_sum[f_dst], 1e-12)

    # Partition strictly by continuous tree_rung into 128 fine strata (~0.21 rung width)
    # with 3 intra-stratum relaxation passes so chains inside a stratum never break!
    n_strata = 128
    r_min, r_max = float(rung.min()), float(rung.max())
    s_edges = np.linspace(r_min - 1e-6, r_max + 1e-6, n_strata + 1)
    node_stratum = np.clip(np.searchsorted(s_edges[1:-1], rung, side="right"), 0, n_strata - 1)
    edge_src_st = node_stratum[f_src]
    edge_dst_st = node_stratum[f_dst]

    # Sort forward edges by source stratum (for forward sweep) and destination stratum (for backward sweep)
    fwd_order = np.argsort(edge_src_st, kind="mergesort")
    fs_o, fd_o, fw_o = f_src[fwd_order], f_dst[fwd_order], f_w_out[fwd_order]
    fwd_starts = np.searchsorted(edge_src_st[fwd_order], np.arange(n_strata + 1), side="left")

    bwd_order = np.argsort(edge_dst_st, kind="mergesort")
    bs_o, bd_o, bw_o = f_src[bwd_order], f_dst[bwd_order], f_w_in[bwd_order]
    bwd_starts = np.searchsorted(edge_dst_st[bwd_order], np.arange(n_strata + 1), side="left")

    sw_mod = np.clip(0.15 + smooth_weight, 0.05, 1.5)

    # 1. Exact Root-to-Tip Forward Sweep (strata 0 -> 127)
    fwd = np.zeros(N, dtype=np.float64)
    root_seed = node_stratum <= 5
    fwd[root_seed] = sw_mod[root_seed]
    for st in range(n_strata):
        a, b = int(fwd_starts[st]), int(fwd_starts[st + 1])
        if b > a:
            e_s = fs_o[a:b]
            e_d = fd_o[a:b]
            w_ab = fw_o[a:b] * sw_mod[e_d]
            # Intra-stratum chain settling (handles short hops within same stratum cleanly)
            intra = node_stratum[e_d] == st
            if np.any(intra):
                es_i, ed_i, w_i = e_s[intra], e_d[intra], w_ab[intra]
                for _ in range(3):
                    np.add.at(fwd, ed_i, fwd[es_i] * w_i)
            st_mask = (node_stratum == st) & (fwd > 0.0)
            if np.any(st_mask):
                scale = float(np.mean(fwd[st_mask]))
                if scale > 1e-12:
                    fwd[st_mask] /= scale
            cross = ~intra
            if np.any(cross):
                np.add.at(fwd, e_d[cross], fwd[e_s[cross]] * w_ab[cross])
        else:
            st_mask = (node_stratum == st) & (fwd > 0.0)
            if np.any(st_mask):
                scale = float(np.mean(fwd[st_mask]))
                if scale > 1e-12:
                    fwd[st_mask] /= scale

    # 2. Exact Tip-to-Root Backward Sweep (strata 127 -> 0)
    bwd = np.zeros(N, dtype=np.float64)
    tip_seed = node_stratum >= (n_strata - 6)
    bwd[tip_seed] = sw_mod[tip_seed]
    for st in range(n_strata - 1, -1, -1):
        a, b = int(bwd_starts[st]), int(bwd_starts[st + 1])
        if b > a:
            e_s = bs_o[a:b]
            e_d = bd_o[a:b]
            w_ab = bw_o[a:b] * sw_mod[e_s]
            intra = node_stratum[e_s] == st
            if np.any(intra):
                es_i, ed_i, w_i = e_s[intra], e_d[intra], w_ab[intra]
                for _ in range(3):
                    np.add.at(bwd, es_i, bwd[ed_i] * w_i)
            st_mask = (node_stratum == st) & (bwd > 0.0)
            if np.any(st_mask):
                scale = float(np.mean(bwd[st_mask]))
                if scale > 1e-12:
                    bwd[st_mask] /= scale
            cross = ~intra
            if np.any(cross):
                np.add.at(bwd, e_s[cross], bwd[e_d[cross]] * w_ab[cross])
        else:
            st_mask = (node_stratum == st) & (bwd > 0.0)
            if np.any(st_mask):
                scale = float(np.mean(bwd[st_mask]))
                if scale > 1e-12:
                    bwd[st_mask] /= scale

    # Normalize per-stratum so every Tree Rung depth competes fairly on through-current!
    through_raw = np.sqrt(np.maximum(fwd, 0.0) * np.maximum(bwd, 0.0))
    through_current = np.zeros(N, dtype=np.float64)
    for st in range(n_strata):
        st_mask = (node_stratum == st) & (through_raw > 0.0)
        if np.any(st_mask):
            mx = float(np.quantile(through_raw[st_mask], 0.99))
            through_current[st_mask] = np.clip(through_raw[st_mask] / max(mx, 1e-12), 0.0, 1.5)

    # Propagate through-current across continuous-fold bridges (kind=3)
    br_mask = kind == 3
    b_src = src[br_mask]
    b_dst = dst[br_mask]
    b_w = flow[br_mask]
    br_curr = np.zeros(N, dtype=np.float64)
    np.add.at(br_curr, b_dst, through_current[b_src] * np.sqrt(np.maximum(b_w, 0.0)))
    np.add.at(br_curr, b_src, through_current[b_dst] * np.sqrt(np.maximum(b_w, 0.0)))
    has_direct = through_current > 0.0
    raw_persistence = np.where(has_direct, through_current, br_curr)
    path_persistence = _rank01(raw_persistence, mask=raw_persistence > 0.0)

    # 3. Causal cul-de-sac index: receives incoming flow yet has weak downstream fan-out!
    non_terminal = rung < (r_max - 1.5)
    has_io = (out_sum > 0.0) | (in_sum > 0.0)
    cul_de_sac = np.where(
        non_terminal & has_io,
        np.clip((in_sum - out_sum) / np.maximum(in_sum + out_sum, 1e-12), 0.0, 1.0),
        0.0,
    )

    # 4. Bookmark-to-Path Causal Coupling (strictly on kind=2 Bookmark edges!)
    bk_mask = kind == 2
    bk_src = src[bk_mask]
    bk_dst = dst[bk_mask]
    bk_w = flow[bk_mask]
    anchors = canvas.temporal_anchors(0.05)
    span = canvas.bookmark_span.astype(np.float64)

    bk_in_flow = np.zeros(N, dtype=np.float64)
    bk_out_flow = np.zeros(N, dtype=np.float64)
    partner_path = np.maximum(smooth_weight * (0.3 + 0.7 * path_persistence), 0.05)
    np.add.at(bk_out_flow, bk_src, bk_w * partner_path[bk_dst] * (0.2 + span[bk_src] + span[bk_dst]))
    np.add.at(bk_in_flow, bk_dst, bk_w * partner_path[bk_src] * (0.2 + span[bk_src] + span[bk_dst]))
    raw_bk_coupling = bk_out_flow + bk_in_flow
    bk_bridge = np.zeros(N, dtype=np.float64)
    np.add.at(bk_bridge, b_dst, raw_bk_coupling[b_src] * np.sqrt(np.maximum(b_w, 0.0)))
    np.add.at(bk_bridge, b_src, raw_bk_coupling[b_dst] * np.sqrt(np.maximum(b_w, 0.0)))
    raw_bk_all = np.where(raw_bk_coupling > 0.0, raw_bk_coupling, bk_bridge)
    bookmark_coupling = _rank01(raw_bk_all, mask=raw_bk_all > 0.0)

    return {
        "fwd_reach": fwd,
        "bwd_reach": bwd,
        "path_persistence": path_persistence,
        "cul_de_sac": cul_de_sac,
        "bookmark_coupling": bookmark_coupling,
        "out_flow_sum": out_sum,
        "in_flow_sum": in_sum,
        "is_anchor": anchors,
    }


def discover_manifold_topology(
    canvas: UnifiedNetworkCanvas,
    out_dir: Path = OUT_DIR,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    N = canvas.n_nodes
    active = canvas.flow_amplitude > 1e-8

    # 1. Geodesic spectral modes of the 720 unlabeled trajectories
    V_smooth, eigvals, _ = compute_geodesic_spectral_modes(canvas, n_modes=16)
    spec = compute_trajectory_spectral_fields(canvas, V_smooth)

    # 2. Multi-hop root-to-tip causal persistence & Bookmark coupling on the unified graph
    smooth_signal = (
        0.50 * spec["spectral_path_energy"]
        + 0.30 * canvas.local_traj_smoothness.astype(np.float64)
        + 0.20 * canvas.gate_value_asymmetry.astype(np.float64)
    )
    causal = compute_causal_persistence_and_bookmarks(canvas, smooth_signal)

    # 3. Synthesize the 4 Pure Intrinsic Geometric Fields (ALL scale-free in [0, 1])
    #    Notice how constant carriers (`carrier_projection` high) are explicitly factored out
    #    from `compositional_coherence` so we NEVER repeat the U1 syntax-carrier trap!
    r_spec = _rank01(spec["spectral_path_energy"], mask=active)
    r_loc_sm = _rank01(canvas.local_traj_smoothness, mask=active)
    r_spread = _rank01(canvas.manifold_spread, mask=active)
    r_gate = _rank01(canvas.gate_value_asymmetry, mask=active)
    r_focus = _rank01(canvas.decision_vs_context_focus, mask=active)
    r_pers = causal["path_persistence"]
    r_bk = causal["bookmark_coupling"]

    # Non-carrier modulation: gently down-weights pure flat constant-firing plumbing when scoring
    # *distinctive* compositional operators, while preserving genuine smooth multi-context paths!
    carrier = canvas.carrier_projection.astype(np.float64)
    non_trivial_mod = 1.0 - 0.40 * np.clip((carrier - 0.65) / 0.35, 0.0, 1.0)

    compositional_coherence = np.where(
        active,
        non_trivial_mod * (
            0.28 * r_spec
            + 0.22 * r_loc_sm
            + 0.18 * r_pers
            + 0.14 * r_bk
            + 0.10 * r_gate
            + 0.08 * r_focus
        ),
        0.0,
    )

    # Cloud Prickliness: localized high-frequency spike + sharp direct exit / root pinning
    # + linear value-door bias + cul-de-sac termination + narrow manifold spread!
    r_spike = _rank01(spec["spectral_spike_energy"], mask=active)
    r_exit = _rank01(canvas.exit_sharpness, mask=active)
    r_root = _rank01(canvas.root_pinning, mask=active)
    r_val_door = 1.0 - r_gate
    r_narrow = 1.0 - r_spread
    r_cul = _rank01(causal["cul_de_sac"], mask=active)

    cloud_prickliness = np.where(
        active,
        0.26 * r_spike
        + 0.22 * r_exit
        + 0.18 * r_narrow
        + 0.14 * r_val_door
        + 0.12 * r_root
        + 0.08 * r_cul,
        0.0,
    )

    # Recursive-Generalization Hybrid Overgrowth:
    # Simultaneously strong on a Compositional Path AND carrying high internal split / Cloud offshoot!
    r_split = 1.0 - _rank01(canvas.internal_purity, mask=active)
    r_comp = _rank01(compositional_coherence, mask=active)
    r_cloud = _rank01(cloud_prickliness, mask=active)
    hybrid_overgrowth = np.where(
        active,
        np.sqrt(np.maximum(r_comp, 0.0) * np.maximum(0.55 * r_cloud + 0.45 * r_split, 0.0)),
        0.0,
    )

    # 4. Classify every active node into its intrinsic geometric regime (purely from shape!)
    # Codes:
    #   0 = Inactive / Silent (zero flow)
    #   1 = Pure Compositional Path (high coherence, low cloud prickliness, high purity)
    #   2 = Active Temporal Bookmark (temporal anchor coupled to smooth paths)
    #   3 = Overgrown Path+Cloud Hybrid (sits on path + carries Cloud offshoots -> Phase 3 micro-shear!)
    #   4 = Universal Flat Carrier (high carrier_projection, smooth plumbing)
    #   5 = Prickly Encyclopedia Cloud (high cloud_prickliness, low compositional coherence)
    #   6 = Ambient / Weak Background Fold
    anchors = causal["is_anchor"]
    regime = np.zeros(N, dtype=np.uint8)
    q_comp_hi = float(np.quantile(compositional_coherence[active], 0.75))
    q_cloud_hi = float(np.quantile(cloud_prickliness[active], 0.65))
    q_hyb_hi = float(np.quantile(hybrid_overgrowth[active], 0.82))
    q_bk_hi = float(np.quantile(r_bk[anchors & active], 0.40)) if np.any(anchors & active) else 0.5

    regime[active] = 6  # default ambient
    # Prickly Encyclopedia Clouds
    is_cloud = active & (cloud_prickliness >= q_cloud_hi) & (compositional_coherence < q_comp_hi)
    regime[is_cloud] = 5
    # Universal Flat Carriers (high constant projection, not sharp spiky clouds)
    is_carrier = active & (carrier >= 0.72) & (~is_cloud) & (~anchors)
    regime[is_carrier] = 4
    # Overgrown Path+Cloud Hybrids
    is_hybrid = active & (hybrid_overgrowth >= q_hyb_hi) & (compositional_coherence >= 0.55 * q_comp_hi) & (~anchors)
    regime[is_hybrid] = 3
    # Pure Compositional Paths
    is_pure_path = active & (compositional_coherence >= q_comp_hi) & (cloud_prickliness < q_cloud_hi) & (~anchors)
    regime[is_pure_path] = 1
    # Active Temporal Bookmarks
    is_active_bk = active & anchors & (r_bk >= q_bk_hi)
    regime[is_active_bk] = 2

    # 5. Measure intrinsic phase transitions along continuous Tree Rung (10 smooth rung deciles!)
    rung = canvas.tree_rung.astype(np.float64)
    rung_edges = np.quantile(rung[active], np.linspace(0.0, 1.0, 11))
    rung_profile = []
    for i in range(10):
        lo, hi = float(rung_edges[i]), float(rung_edges[i + 1])
        m = active & (rung >= lo) & (rung <= hi if i == 9 else rung < hi)
        rung_profile.append({
            "rung_range": [round(lo, 2), round(hi, 2)],
            "n_nodes": int(m.sum()),
            "mass_B": round(float(canvas.node_mass[m].sum() / 1e9), 2),
            "mean_compositional_coherence": round(float(compositional_coherence[m].mean()), 4),
            "mean_cloud_prickliness": round(float(cloud_prickliness[m].mean()), 4),
            "mean_hybrid_overgrowth": round(float(hybrid_overgrowth[m].mean()), 4),
            "mean_spectral_path_energy": round(float(spec["spectral_path_energy"][m].mean()), 4),
            "mean_gate_value_asymmetry": round(float(canvas.gate_value_asymmetry[m].mean()), 4),
            "pure_path_mass_B": round(float(canvas.node_mass[m & (regime == 1)].sum() / 1e9), 2),
            "hybrid_mass_B": round(float(canvas.node_mass[m & (regime == 3)].sum() / 1e9), 2),
            "cloud_mass_B": round(float(canvas.node_mass[m & (regime == 5)].sum() / 1e9), 2),
        })

    regime_names = {
        0: "0_silent_inactive",
        1: "1_pure_compositional_path",
        2: "2_active_temporal_bookmark",
        3: "3_overgrown_path_cloud_hybrid",
        4: "4_universal_flat_carrier",
        5: "5_prickly_encyclopedia_cloud",
        6: "6_ambient_background",
    }
    regime_summary = {}
    for code, name in regime_names.items():
        m = regime == code
        regime_summary[name] = {
            "n_nodes": int(m.sum()),
            "pct_nodes": round(100.0 * float(m.mean()), 2),
            "mass_B": round(float(canvas.node_mass[m].sum() / 1e9), 2),
            "pct_mass": round(100.0 * float(canvas.node_mass[m].sum() / canvas.node_mass.sum()), 2),
            "mean_tree_rung": round(float(rung[m].mean()), 2) if np.any(m) else 0.0,
            "mean_coherence": round(float(compositional_coherence[m].mean()), 4) if np.any(m) else 0.0,
            "mean_prickliness": round(float(cloud_prickliness[m].mean()), 4) if np.any(m) else 0.0,
            "mean_carrier": round(float(carrier[m].mean()), 4) if np.any(m) else 0.0,
            "mean_internal_purity": round(float(canvas.internal_purity[m].mean()), 4) if np.any(m) else 0.0,
        }

    # Save purely geometric fields for Helicopter Walk & X-Ray rendering
    out_dir.mkdir(parents=True, exist_ok=True)
    fields_path = out_dir / "manifold_fields.npz"
    np.savez_compressed(
        fields_path,
        spectral_path_energy=spec["spectral_path_energy"].astype(np.float32),
        spectral_spike_energy=spec["spectral_spike_energy"].astype(np.float32),
        path_persistence=causal["path_persistence"].astype(np.float32),
        cul_de_sac=causal["cul_de_sac"].astype(np.float32),
        bookmark_coupling=causal["bookmark_coupling"].astype(np.float32),
        compositional_coherence=compositional_coherence.astype(np.float32),
        cloud_prickliness=cloud_prickliness.astype(np.float32),
        hybrid_overgrowth=hybrid_overgrowth.astype(np.float32),
        regime=regime,
        tracked_mask=spec["tracked_mask"],
        V_smooth=V_smooth.astype(np.float32),
        smooth_eigvals=eigvals.astype(np.float32),
    )

    dt = time.perf_counter() - t0
    report = {
        "status": "ok",
        "elapsed_sec": round(dt, 2),
        "n_nodes": int(N),
        "n_active_nodes": int(active.sum()),
        "n_tracked_traj_nodes": int(spec["tracked_mask"].sum()),
        "top16_geodesic_eigvals": [round(float(e), 4) for e in eigvals],
        "thresholds": {
            "q_comp_hi": round(q_comp_hi, 4),
            "q_cloud_hi": round(q_cloud_hi, 4),
            "q_hyb_hi": round(q_hyb_hi, 4),
            "q_bk_hi": round(q_bk_hi, 4),
        },
        "regime_summary": regime_summary,
        "continuous_tree_rung_profile": rung_profile,
    }
    report_path = out_dir / "manifold_topology_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[manifold_topology OK] elapsed={dt:.2f}s | active={int(active.sum()):,}/{N:,}")
    for name, st in regime_summary.items():
        print(
            f"  {name:32s}: nodes={st['n_nodes']:7,} ({st['pct_nodes']:5.2f}%) "
            f"| mass={st['mass_B']:7.2f}B ({st['pct_mass']:5.2f}%) "
            f"| rung={st['mean_tree_rung']:5.2f} | coh={st['mean_coherence']:.3f} | cloud={st['mean_prickliness']:.3f}"
        )
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify_det", action="store_true")
    args = ap.parse_args()
    canvas = load_canvas()
    discover_manifold_topology(canvas)
    if args.verify_det:
        f1 = np.load(OUT_DIR / "manifold_fields.npz")
        c1 = f1["compositional_coherence"].copy()
        p1 = f1["cloud_prickliness"].copy()
        r1 = f1["regime"].copy()
        discover_manifold_topology(canvas)
        f2 = np.load(OUT_DIR / "manifold_fields.npz")
        dc = float(np.max(np.abs(c1 - f2["compositional_coherence"])))
        dp = float(np.max(np.abs(p1 - f2["cloud_prickliness"])))
        dr = int(np.sum(r1 != f2["regime"]))
        assert dc == 0.0 and dp == 0.0 and dr == 0, f"Non-determinism: dc={dc}, dp={dp}, dr={dr}"
        print(f"[manifold_topology DET=0.0 PASS] dc={dc} dp={dp} dr={dr}")


if __name__ == "__main__":
    main()
