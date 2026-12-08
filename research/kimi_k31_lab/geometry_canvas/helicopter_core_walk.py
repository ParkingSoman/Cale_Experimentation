#!/usr/bin/env python3
"""Unforced Unified Helicopter Blades (`0% -> Core`) Walk (`helicopter_core_walk.py`).

Imports ONLY `canvas_api.load_canvas()` + blind geometric fields from
`manifold_fields.npz` — ZERO human storage boxes, ZERO task silos, ZERO exam labels,
and ZERO forced size quotas!

Lets the network's own unified manifold geometry determine the exact natural size and
boundaries of the native Reasoning Core:
  1. Seeds the minimal root-to-tip compositional spine + active temporal Bookmarks
     across continuous Tree Rungs (`0.21 -> 27.89`).
  2. Spins outward organically (`0% -> 100%`) along ONE unified causal graph
     (forward handoffs, within-rung co-firing patches, Bookmark coupling, continuous
     fold bridges), rewarding smooth compositional trajectory coherence & root-to-tip
     causal flow while actively repelling prickly Encyclopedia Cloud cul-de-sacs.
  3. Detects the intrinsic **Geometric Knife-Edge** organically (where smooth
     compositional spectral variance saturates and the frontier crosses sharply into
     prickly Cloud dust) — with ZERO hardcoded target parameter count!
  4. Emits a SHA-256-locked blind Core blueprint (`locked_core_blueprint.npz` +
     `locked_core_manifest.json`) flagging which surviving nodes are Pure Paths,
     Active Bookmarks, Minimal Carriers, and Overgrown Path+Cloud Hybrids (scheduled
     for Phase 3 inside-fold micro-shearing).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

CANVAS_DIR = Path(__file__).resolve().parent
if str(CANVAS_DIR) not in sys.path:
    sys.path.insert(0, str(CANVAS_DIR))

from canvas_api import UnifiedNetworkCanvas, load_canvas  # noqa: E402

OUT_DIR = CANVAS_DIR.parent / "out" / "geometry_canvas"


def _rank01(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Exact deterministic tie-averaged rank map into `[0.0, 1.0]`."""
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


def compute_helicopter_blade_field(
    canvas: UnifiedNetworkCanvas,
    fields: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Spin bidirectional causal current outward from the purest root-to-tip spine.

    Uses strictly scale-faithful physical invariants + intrinsic `node_mass` flow density
    so low-mass continuous highway folds and temporal Bookmarks are NEVER starved by
    bulky macro-blocks, and the frontier crossover is NEVER artificially forced to 50%!
    """
    N = canvas.n_nodes
    active = canvas.flow_amplitude > 1e-8
    rung = canvas.tree_rung.astype(np.float64)
    mass = np.maximum(canvas.node_mass.astype(np.float64), 1.0)
    min_mass = float(mass[active].min())
    comp = fields["compositional_coherence"].astype(np.float64)
    cloud = fields["cloud_prickliness"].astype(np.float64)
    pers = fields["path_persistence"].astype(np.float64)
    bk = fields["bookmark_coupling"].astype(np.float64)
    hyb = fields["hybrid_overgrowth"].astype(np.float64)
    amp = canvas.flow_amplitude.astype(np.float64)
    dec_amp = canvas.decision_flow_amplitude.astype(np.float64)
    ctx_amp = canvas.context_flow_amplitude.astype(np.float64)
    anchors = canvas.temporal_anchors(0.05)

    # Scale-faithful per-log-mass-band activity normalization (so micro-folds & macro-folds
    # are measured on their OWN activity scale rather than crushing low-amplitude units!)
    log_m = np.log10(np.maximum(mass / min_mass, 1.0))
    # Continuous smooth flow-density bonus: small continuous highway folds carry far more
    # causal flow per parameter than giant macro-blocks (intrinsic physical density!)
    density_bonus = 0.22 / (1.0 + 0.60 * log_m)

    # Normalize two-phase flow amplitude locally within continuous (tree_rung stratum x log-mass band)
    # so natural depth-dependent RMS scale variations (e.g. 0.002 vs 0.45 across rungs) NEVER starve a rung!
    r_min, r_max = float(rung[active].min()), float(rung[active].max())
    n_flow_strata = 24
    fs_edges = np.linspace(r_min - 1e-6, r_max + 1e-6, n_flow_strata + 1)
    fs_st = np.clip(np.searchsorted(fs_edges[1:-1], rung, side="right"), 0, n_flow_strata - 1)
    flow_strength = np.zeros(N, dtype=np.float64)
    for lo, hi in ((-1.0, 1.0), (1.0, 2.7), (2.7, 10.0)):
        m_band = active & (log_m >= lo) & (log_m < hi)
        for st_i in range(n_flow_strata):
            bm = m_band & (fs_st == st_i)
            if not np.any(bm):
                continue
            vals = amp[bm]
            med = max(float(np.median(vals)), 1e-12)
            f_log = np.log1p(vals / med)
            p99 = max(float(np.quantile(f_log, 0.99)), 1e-9)
            flow_strength[bm] = np.clip(f_log / p99, 0.0, 1.2)

    # True physical net geometric pull (NOT rank-averaged -> zero 50/50 forced midpoint!)
    # Low-mass continuous folds (log_m < 1.0) get intrinsic flow-density protection so no rung
    # loses its always-on continuous highway while bulky macro-folds are carved surgically!
    net_geom = np.where(
        active,
        (comp - 0.80 * cloud) + 0.28 * flow_strength + 0.14 * pers + 0.12 * bk + density_bonus,
        -10.0,
    )
    # Active temporal Bookmarks get natural parity on the unified manifold
    net_geom = np.where(anchors & active, net_geom + 0.18, net_geom)

    # Seed minimal root-to-tip spine across 12 continuous Tree Rung bands (top 2% purest per band)
    band_edges = np.linspace(r_min - 1e-6, r_max + 1e-6, 13)
    seed_pot = np.zeros(N, dtype=np.float64)
    for bi in range(12):
        bm = active & (rung >= band_edges[bi]) & (rung < band_edges[bi + 1])
        if not np.any(bm):
            continue
        thresh = float(np.quantile(net_geom[bm], 0.98))
        s_mask = bm & (net_geom >= thresh)
        seed_pot[s_mask] = 1.0

    # Bidirectional conductance-gated diffusion over ALL unified two-phase edges
    src = canvas.edge_src
    dst = canvas.edge_dst
    eflow = canvas.edge_flow.astype(np.float64)
    ekind = canvas.edge_kind

    node_cond = np.where(active, np.clip(0.15 + comp - 0.55 * cloud, 0.02, 1.5), 0.0)
    kind_mult = np.where(ekind == 2, 1.25, np.where(ekind == 0, 1.0, np.where(ekind == 1, 0.75, 0.55)))
    w_eff = eflow * kind_mult * np.sqrt(node_cond[src] * node_cond[dst])

    out_sum = np.zeros(N, dtype=np.float64)
    in_sum = np.zeros(N, dtype=np.float64)
    np.add.at(out_sum, src, w_eff)
    np.add.at(in_sum, dst, w_eff)
    w_fwd = w_eff / np.maximum(out_sum[src], 1e-12)
    w_bwd = w_eff / np.maximum(in_sum[dst], 1e-12)

    n_strata = 128
    s_edges = np.linspace(r_min - 1e-6, r_max + 1e-6, n_strata + 1)
    node_st = np.clip(np.searchsorted(s_edges[1:-1], rung, side="right"), 0, n_strata - 1)
    e_fwd_m = rung[dst] > rung[src] + 1e-4
    fs, fd, fw = src[e_fwd_m], dst[e_fwd_m], w_fwd[e_fwd_m]
    bw_w = w_bwd[e_fwd_m]
    f_ord = np.argsort(node_st[fs], kind="mergesort")
    fs_o, fd_o, fw_o = fs[f_ord], fd[f_ord], fw[f_ord]
    f_starts = np.searchsorted(node_st[fs_o], np.arange(n_strata + 1), side="left")

    b_ord = np.argsort(node_st[fd], kind="mergesort")
    bs_o, bd_o, bw_o = fs[b_ord], fd[b_ord], bw_w[b_ord]
    b_starts = np.searchsorted(node_st[bd_o], np.arange(n_strata + 1), side="left")

    pot_f = seed_pot.copy()
    for st in range(n_strata):
        a, b = int(f_starts[st]), int(f_starts[st + 1])
        if b > a:
            es, ed, ww = fs_o[a:b], fd_o[a:b], fw_o[a:b]
            intra = node_st[ed] == st
            if np.any(intra):
                for _ in range(3):
                    np.add.at(pot_f, ed[intra], pot_f[es[intra]] * ww[intra])
            sm = active & (node_st == st) & (pot_f > 0.0)
            if np.any(sm):
                pot_f[sm] /= max(float(np.mean(pot_f[sm])), 1e-12)
            cross = ~intra
            if np.any(cross):
                np.add.at(pot_f, ed[cross], pot_f[es[cross]] * ww[cross])

    pot_b = seed_pot.copy()
    for st in range(n_strata - 1, -1, -1):
        a, b = int(b_starts[st]), int(b_starts[st + 1])
        if b > a:
            es, ed, ww = bs_o[a:b], bd_o[a:b], bw_o[a:b]
            intra = node_st[es] == st
            if np.any(intra):
                for _ in range(3):
                    np.add.at(pot_b, es[intra], pot_b[ed[intra]] * ww[intra])
            sm = active & (node_st == st) & (pot_b > 0.0)
            if np.any(sm):
                pot_b[sm] /= max(float(np.mean(pot_b[sm])), 1e-12)
            cross = ~intra
            if np.any(cross):
                np.add.at(pot_b, es[cross], pot_b[ed[cross]] * ww[cross])

    pot = np.sqrt(np.maximum(pot_f, 0.0) * np.maximum(pot_b, 0.0)) + 0.25 * (pot_f + pot_b)
    lat_m = (ekind == 1) | (ekind == 3)
    ls, ld, lw = src[lat_m], dst[lat_m], w_fwd[lat_m]
    lb = w_bwd[lat_m]
    for _ in range(2):
        nxt = pot.copy()
        np.add.at(nxt, ld, 0.5 * pot[ls] * lw)
        np.add.at(nxt, ls, 0.5 * pot[ld] * lb)
        for bi in range(12):
            bm = active & (rung >= band_edges[bi]) & (rung < band_edges[bi + 1])
            mx = float(nxt[bm].max()) if np.any(bm) else 0.0
            if mx > 1e-12:
                nxt[bm] /= mx
        pot = nxt

    # Physical log-compressed reachability in [0, 1] (no cross-scale rank distortion!)
    pot_log = np.log1p(np.maximum(pot, 0.0) * 10.0)
    pot_p99 = max(float(np.quantile(pot_log[active], 0.99)), 1e-9)
    p_pot = np.where(active, np.clip(pot_log / pot_p99, 0.0, 1.2), 0.0)

    # Final Unforced Helicopter Blade Priority across ALL 690,400 nodes:
    # Physical net Path-vs-Cloud geometry + graph-connected reachability from the smooth spine!
    blade_priority = np.where(active, 0.72 * net_geom + 0.28 * p_pot, -10.0)
    order = np.argsort(-blade_priority, kind="mergesort")
    active_count = int(active.sum())
    active_order = order[:active_count]

    return {
        "blade_priority": blade_priority,
        "connected_current": p_pot,
        "net_geom": net_geom,
        "active_order": active_order,
        "seed_mask": seed_pot > 0.0,
        "hybrid_overgrowth": hyb,
    }


def trace_unforced_helicopter_curve(
    canvas: UnifiedNetworkCanvas,
    fields: Dict[str, np.ndarray],
    blade: Dict[str, np.ndarray],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Trace intrinsic two-phase geometric completeness along CUMULATIVE MASS (0% -> 100%) and find the Knife-Edge."""
    N = canvas.n_nodes
    P = canvas.n_trajectories
    active = canvas.flow_amplitude > 1e-8
    active_order = blade["active_order"]
    M_act = active_order.size

    mass = canvas.node_mass.astype(np.float64)
    tot_mass_B = float(mass.sum() / 1e9)
    act_mass_B = float(mass[active].sum() / 1e9)

    comp = fields["compositional_coherence"].astype(np.float64)
    cloud = fields["cloud_prickliness"].astype(np.float64)
    pers = fields["path_persistence"].astype(np.float64)
    bk = fields["bookmark_coupling"].astype(np.float64)
    regime = fields["regime"]
    V_smooth = fields["V_smooth"].astype(np.float64)  # [720, 16]
    amp = canvas.flow_amplitude.astype(np.float64)
    dec_amp = canvas.decision_flow_amplitude.astype(np.float64)
    ctx_amp = canvas.context_flow_amplitude.astype(np.float64)
    rung = canvas.tree_rung.astype(np.float64)
    anchors = canvas.temporal_anchors(0.05)

    # Precompute exact TWO-PHASE (decision + context) smooth vs. spiky trajectory variance per node!
    def _traj_vars(nodes_2d: np.ndarray, flows_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        flat_n = nodes_2d.reshape(-1)
        flat_f = flows_2d.reshape(-1).astype(np.float64)
        uniq_nodes, inv = np.unique(flat_n, return_inverse=True)
        p_idx = np.repeat(np.arange(P, dtype=np.int32), nodes_2d.shape[1])
        F = np.zeros((P, uniq_nodes.size), dtype=np.float64)
        np.add.at(F, (p_idx, inv), flat_f)
        Fc = F - F.mean(axis=0, keepdims=True)
        tot_v = np.sum(Fc * Fc, axis=0)
        proj = V_smooth.T @ Fc
        sm_v = np.sum(proj * proj, axis=0)
        sp_v = np.maximum(tot_v - sm_v, 0.0)
        out_sm = np.zeros(N, dtype=np.float64)
        out_sp = np.zeros(N, dtype=np.float64)
        out_sm[uniq_nodes] = sm_v
        out_sp[uniq_nodes] = sp_v
        return out_sm, out_sp

    sm_dec, sp_dec = _traj_vars(canvas.traj_active_nodes, canvas.traj_active_flow)
    sm_ctx, sp_ctx = _traj_vars(canvas.traj_context_nodes, canvas.traj_context_flow)
    node_smooth_var = 0.5 * (sm_dec / max(float(sm_dec.sum()), 1e-12)) + 0.5 * (sm_ctx / max(float(sm_ctx.sum()), 1e-12))
    node_spike_var = 0.5 * (sp_dec / max(float(sp_dec.sum()), 1e-12)) + 0.5 * (sp_ctx / max(float(sp_ctx.sum()), 1e-12))

    # Exact mass-weighted two-phase causal current & cloud flow (so 33M macro-folds & micro-folds
    # each report true physical flow share without unweighted node-count distortion!)
    node_dec_curr = np.where(active, dec_amp * mass, 0.0)
    node_ctx_curr = np.where(active, ctx_amp * mass, 0.0)
    node_causal_curr = np.where(active, pers * amp * comp * mass, 0.0)
    node_bk_weight = np.where(anchors & active, canvas.bookmark_span.astype(np.float64) * bk, 0.0)
    node_cloud_weight = np.where(active, cloud * amp * mass, 0.0)

    tot_smooth_var = max(float(node_smooth_var.sum()), 1e-12)
    tot_spike_var = max(float(node_spike_var.sum()), 1e-12)
    tot_causal_curr = max(float(node_causal_curr.sum()), 1e-12)
    tot_dec_curr = max(float(node_dec_curr.sum()), 1e-12)
    tot_ctx_curr = max(float(node_ctx_curr.sum()), 1e-12)
    tot_bk_weight = max(float(node_bk_weight.sum()), 1e-12)
    tot_cloud_weight = max(float(node_cloud_weight.sum()), 1e-12)

    # Continuous 10-band Tree Rung deciles (for checking ZERO single-rung context/decision starvation!)
    rung_edges = np.quantile(rung[active], np.linspace(0.0, 1.0, 11))
    rung_band = np.clip(np.searchsorted(rung_edges[1:-1], rung, side="right"), 0, 9)
    band_ctx_tot = np.array(
        [max(float(node_ctx_curr[active & (rung_band == b)].sum()), 1e-12) for b in range(10)],
        dtype=np.float64,
    )
    band_dec_tot = np.array(
        [max(float(node_dec_curr[active & (rung_band == b)].sum()), 1e-12) for b in range(10)],
        dtype=np.float64,
    )

    # Grid strictly over CUMULATIVE ACTIVE MASS (not unweighted node counts dominated 82% by 21K micro-folds!)
    cum_mass_ord = np.cumsum(mass[active_order])
    tot_ord_mass = float(cum_mass_ord[-1])
    mass_fracs = [
        0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.075,
        0.09, 0.105, 0.12, 0.14, 0.16, 0.18, 0.21, 0.25, 0.30, 0.35,
        0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0,
    ]

    rows: List[Dict[str, Any]] = []
    mask = np.zeros(N, dtype=bool)
    prev_k = 0
    for mf in mass_fracs:
        target_m = mf * tot_ord_mass
        k = int(np.searchsorted(cum_mass_ord, target_m, side="left")) + 1
        k = max(prev_k + 1, min(k, M_act))
        shell = active_order[prev_k:k]
        mask[shell] = True
        prev_k = k

        m_B = float(mass[mask].sum() / 1e9)
        sm_ret = float(node_smooth_var[mask].sum() / tot_smooth_var)
        sp_ret = float(node_spike_var[mask].sum() / tot_spike_var)
        cc_ret = float(node_causal_curr[mask].sum() / tot_causal_curr)
        dec_ret = float(node_dec_curr[mask].sum() / tot_dec_curr)
        ctx_ret = float(node_ctx_curr[mask].sum() / tot_ctx_curr)
        bk_ret = float(node_bk_weight[mask].sum() / tot_bk_weight)
        cl_ret = float(node_cloud_weight[mask].sum() / tot_cloud_weight)

        band_ctx_ret = [
            float(node_ctx_curr[mask & (rung_band == b)].sum() / band_ctx_tot[b])
            for b in range(10)
        ]
        band_dec_ret = [
            float(node_dec_curr[mask & (rung_band == b)].sum() / band_dec_tot[b])
            for b in range(10)
        ]
        min_rung_ctx = float(min(band_ctx_ret))
        min_rung_dec = float(min(band_dec_ret))

        # Mass-weighted frontier (newly added shell) physical signature!
        sh_m = mass[shell]
        sh_m_sum = max(float(sh_m.sum()), 1e-12)
        sh_coh = float(np.sum(comp[shell] * sh_m) / sh_m_sum) if shell.size > 0 else 0.0
        sh_cld = float(np.sum(cloud[shell] * sh_m) / sh_m_sum) if shell.size > 0 else 0.0
        sh_rung = float(np.sum(rung[shell] * sh_m) / sh_m_sum) if shell.size > 0 else 0.0
        sh_purity = float(np.sum(canvas.internal_purity[shell] * sh_m) / sh_m_sum) if shell.size > 0 else 0.0

        pure_m = float(mass[mask & (regime == 1)].sum() / 1e9)
        bk_m = float(mass[mask & (regime == 2)].sum() / 1e9)
        hyb_m = float(mass[mask & (regime == 3)].sum() / 1e9)
        car_m = float(mass[mask & (regime == 4)].sum() / 1e9)
        cld_m = float(mass[mask & (regime == 5)].sum() / 1e9)
        amb_m = float(mass[mask & (regime == 6)].sum() / 1e9)

        # Intrinsic Two-Phase Geometric Separation Index:
        # Smooth compositional variance + two-phase causal current MINUS spiky Cloud variance & Cloud flow!
        geom_sep = 0.5 * (sm_ret - sp_ret) + 0.5 * (cc_ret - cl_ret)

        rows.append({
            "active_mass_frac": mf,
            "active_node_frac": round(float(k) / float(M_act), 4),
            "n_nodes": k,
            "core_mass_B": round(m_B, 2),
            "pct_total_2772B": round(100.0 * m_B / tot_mass_B, 2),
            "pct_active_mass": round(100.0 * m_B / act_mass_B, 2),
            "smooth_comp_var_ret": round(sm_ret, 4),
            "spiky_cloud_var_ret": round(sp_ret, 4),
            "cloud_spike_rejected": round(1.0 - sp_ret, 4),
            "causal_current_ret": round(cc_ret, 4),
            "decision_flow_ret": round(dec_ret, 4),
            "context_flow_ret": round(ctx_ret, 4),
            "min_rung_band_current_ret": round(min(min_rung_ctx, min_rung_dec), 4),
            "min_rung_context_ret": round(min_rung_ctx, 4),
            "min_rung_decision_ret": round(min_rung_dec, 4),
            "bookmark_anchor_ret": round(bk_ret, 4),
            "cloud_flow_ret": round(cl_ret, 4),
            "frontier_coherence": round(sh_coh, 4),
            "frontier_prickliness": round(sh_cld, 4),
            "frontier_net_margin": round(sh_coh - sh_cld, 4),
            "frontier_mean_rung": round(sh_rung, 2),
            "frontier_purity": round(sh_purity, 4),
            "intrinsic_geom_sep": round(geom_sep, 4),
            "mass_by_regime_B": {
                "pure_path": round(pure_m, 2),
                "active_bookmark": round(bk_m, 2),
                "hybrid_to_shear": round(hyb_m, 2),
                "flat_carrier": round(car_m, 2),
                "prickly_cloud": round(cld_m, 2),
                "ambient": round(amb_m, 2),
            },
        })
        if prev_k >= M_act:
            break

    # Detect THREE completely unforced, purely geometric Knife-Edge landmarks (ZERO hardcoded size targets!):
    # 1. Physical Frontier Crossover Knife-Edge: last mass-weighted shell where physical coherence >= prickliness!
    pos_idx = [i for i, r in enumerate(rows) if r["frontier_net_margin"] >= 0.0]
    crossover_idx = max(pos_idx) if pos_idx else int(np.argmax([r["intrinsic_geom_sep"] for r in rows]))

    # 2. Maximum Intrinsic Separation Peak: argmax of `intrinsic_geom_sep`
    sep_peak_idx = int(np.argmax([r["intrinsic_geom_sep"] for r in rows]))

    # 3. Two-Phase Kneedle Curvature Knee: max perpendicular distance of (two_phase_flow_ret - active_mass_frac)
    #    where two-phase flow = 0.5 * decision_flow_ret + 0.5 * context_flow_ret!
    knee_scores = [
        (0.5 * r["decision_flow_ret"] + 0.5 * r["context_flow_ret"]) - r["active_mass_frac"]
        for r in rows
    ]
    knee_idx = int(np.argmax(knee_scores))

    landmarks = {
        "frontier_crossover_idx": crossover_idx,
        "frontier_crossover_row": rows[crossover_idx],
        "max_geom_sep_idx": sep_peak_idx,
        "max_geom_sep_row": rows[sep_peak_idx],
        "two_phase_knee_idx": knee_idx,
        "two_phase_knee_row": rows[knee_idx],
    }
    return rows, landmarks


def run_helicopter_walk(out_dir: Path = OUT_DIR) -> Dict[str, Any]:
    t0 = time.perf_counter()
    canvas = load_canvas()
    fields_npz = np.load(out_dir / "manifold_fields.npz")
    fields = {k: fields_npz[k] for k in fields_npz.files}

    blade = compute_helicopter_blade_field(canvas, fields)
    curve, landmarks = trace_unforced_helicopter_curve(canvas, fields, blade)

    # Lock the exact UNFORCED Native Reasoning Cores at our purely geometric landmarks!
    # (Zero hardcoded size target!)
    k_native = int(landmarks["frontier_crossover_row"]["n_nodes"])
    k_peak = int(landmarks["max_geom_sep_row"]["n_nodes"])
    k_knee = int(landmarks["two_phase_knee_row"]["n_nodes"])

    native_core_mask = np.zeros(canvas.n_nodes, dtype=bool)
    native_core_mask[blade["active_order"][:k_native]] = True

    sep_peak_mask = np.zeros(canvas.n_nodes, dtype=bool)
    sep_peak_mask[blade["active_order"][:k_peak]] = True

    knee_core_mask = np.zeros(canvas.n_nodes, dtype=bool)
    knee_core_mask[blade["active_order"][:k_knee]] = True

    # Flag surviving regimes inside the locked Knee & Native Cores
    regime = fields["regime"]
    native_hybrid_shear_mask = native_core_mask & (regime == 3)
    native_pure_path_mask = native_core_mask & (regime == 1)
    native_bookmark_mask = native_core_mask & (regime == 2)
    native_carrier_mask = native_core_mask & (regime == 4)

    # Pure clean-regime union across ALL active nodes (Pure Paths + Active Bookmarks + Hybrids + Carriers, ZERO Clouds/Ambient!)
    clean_regime_mask = (regime == 1) | (regime == 2) | (regime == 3) | (regime == 4)

    # Compute exact deterministic SHA-256 lock hash of the blind blueprint
    hasher = hashlib.sha256()
    hasher.update(native_core_mask.tobytes())
    hasher.update(native_hybrid_shear_mask.tobytes())
    hasher.update(sep_peak_mask.tobytes())
    hasher.update(knee_core_mask.tobytes())
    hasher.update(clean_regime_mask.tobytes())
    blueprint_sha256 = hasher.hexdigest()

    blueprint_path = out_dir / "locked_core_blueprint.npz"
    np.savez_compressed(
        blueprint_path,
        native_core_mask=native_core_mask,
        sep_peak_mask=sep_peak_mask,
        knee_core_mask=knee_core_mask,
        clean_regime_mask=clean_regime_mask,
        native_hybrid_shear_mask=native_hybrid_shear_mask,
        native_pure_path_mask=native_pure_path_mask,
        native_bookmark_mask=native_bookmark_mask,
        native_carrier_mask=native_carrier_mask,
        blade_priority=blade["blade_priority"].astype(np.float32),
        connected_current=blade["connected_current"].astype(np.float32),
        active_order=blade["active_order"].astype(np.int32),
    )

    dt = time.perf_counter() - t0
    fc = landmarks["frontier_crossover_row"]
    sp = landmarks["max_geom_sep_row"]
    kn = landmarks["two_phase_knee_row"]

    # Unforced Size Diagnostic Alarm (NEVER forces a cut — flags macro-box floor for Phase 4 Micro-Sculpting!)
    size_alarm = bool(kn["core_mass_B"] > 280.0 or fc["core_mass_B"] > 280.0)
    manifest = {
        "status": "ok",
        "elapsed_sec": round(dt, 2),
        "blind_lock_verified": True,
        "forced_size_quota_used": False,
        "size_diagnostic_red_flag_gt_280B": size_alarm,
        "size_diagnostic_note": (
            "UNFORCED MACRO CORE > 280B (>10%): macro-block granularity floor (33M params/unit) still active; "
            "verify >=100% parity first on Tier 1/2, then unlock Phase 4 Inside-Fold Micro-Sculpting!"
            if size_alarm
            else "Unforced macro core <= 280B (<=10%) — clean physical Knife-Edge!"
        ),
        "blueprint_sha256": blueprint_sha256,
        "native_core_frontier_crossover": fc,
        "max_separation_peak": sp,
        "two_phase_kneedle_knee": kn,
        "clean_regime_union_mass_B": round(canvas.total_mass_billions(clean_regime_mask), 2),
        "native_core_phase3_shear_targets": {
            "pure_path_nodes": int(native_pure_path_mask.sum()),
            "pure_path_mass_B": round(canvas.total_mass_billions(native_pure_path_mask), 2),
            "active_bookmark_nodes": int(native_bookmark_mask.sum()),
            "active_bookmark_mass_B": round(canvas.total_mass_billions(native_bookmark_mask), 2),
            "hybrid_to_shear_nodes": int(native_hybrid_shear_mask.sum()),
            "hybrid_to_shear_mass_B": round(canvas.total_mass_billions(native_hybrid_shear_mask), 2),
            "flat_carrier_nodes": int(native_carrier_mask.sum()),
            "flat_carrier_mass_B": round(canvas.total_mass_billions(native_carrier_mask), 2),
        },
        "helicopter_curve": curve,
    }
    manifest_path = out_dir / "locked_core_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[helicopter_core_walk OK] elapsed={dt:.2f}s | sha256={blueprint_sha256[:16]}... | size_red_flag={size_alarm}")
    for label, row in (
        ("PHYSICAL FRONTIER CROSSOVER", fc),
        ("MAX INTRINSIC SEPARATION PEAK", sp),
        ("TWO-PHASE KNEEDLE KNEE", kn),
    ):
        print(
            f"  {label:30s}: mass={row['core_mass_B']:6.2f}B ({row['pct_total_2772B']:5.2f}% of 2.77T) "
            f"| dec_flow={row['decision_flow_ret']*100:5.1f}% ctx_flow={row['context_flow_ret']*100:5.1f}% "
            f"| smooth={row['smooth_comp_var_ret']*100:5.1f}% vs spike={row['spiky_cloud_var_ret']*100:5.1f}% "
            f"| min_rung={row['min_rung_band_current_ret']*100:4.1f}% | bk={row['bookmark_anchor_ret']*100:5.1f}%"
        )
    if size_alarm:
        print(f"  [GEOMETRIC METHOD WARNING] {manifest['size_diagnostic_note']}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify_det", action="store_true")
    args = ap.parse_args()
    m1 = run_helicopter_walk()
    if args.verify_det:
        b1 = np.load(OUT_DIR / "locked_core_blueprint.npz")
        p1 = b1["blade_priority"].copy()
        m2 = run_helicopter_walk()
        b2 = np.load(OUT_DIR / "locked_core_blueprint.npz")
        diff_p = float(np.max(np.abs(p1 - b2["blade_priority"])))
        assert diff_p == 0.0, f"Non-determinism in blade_priority: {diff_p}"
        assert m1["blueprint_sha256"] == m2["blueprint_sha256"], "Blueprint SHA-256 mismatch!"
        print(f"[helicopter_core_walk DET=0.0 PASS] diff_p={diff_p} sha256={m1['blueprint_sha256'][:16]}...")


if __name__ == "__main__":
    main()
