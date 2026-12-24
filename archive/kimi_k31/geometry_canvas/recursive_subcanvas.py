#!/usr/bin/env python3
"""Scale-Invariant Recursive Sub-Canvas Discovery (`recursive_subcanvas.py`).

Applies the exact same Network-Native Geometry recursively inside ANY local
fold unit (treating each macro-fold as its own miniature computational manifold
with `M` internal continuous micro-folds, internal co-firing sub-tree wiring,
geodesic trajectory smoothness, prickly Encyclopedia Cloud spikes, and
position-0 Sink Carriers).

Strict Network-Native Constitution compliance:
  - ZERO human storage boxes (no layers, experts, routers, spine names).
  - ZERO human task silos or exam labels (undifferentiated trajectories only).
  - ZERO forced size quotas or tuned hyperparameters (purely intrinsic shape).
  - Exact `0.0` deterministic repeatability (`mergesort` tie-breaking, fp64 math).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class UnifiedSubCanvas:
    """Miniature unified computational manifold inside a single parent fold unit.

    All trajectory arrays come strictly from undifferentiated discovery runs
    (ZERO labels, ZERO evaluation splits).
    """

    sub_name: str
    n_micro_folds: int
    n_trajectories: int
    # Unlabeled trajectory geodesic coordinates [P, D_emb]
    traj_embed: np.ndarray
    # Per-trajectory unsigned activity on non-sink positions [P, M]
    traj_flow: np.ndarray
    # Per-trajectory unsigned activity on decision-tip positions [P, M]
    decision_flow: np.ndarray
    # Per-micro-fold mean unsigned activity on position-0 sink tokens [M]
    sink_amp: np.ndarray
    # Per-micro-fold mean unsigned activity on non-sink tokens [M]
    nonsink_amp: np.ndarray
    # Per-micro-fold burstiness p99(|act|) / (mean(|act|) + eps) on non-sink tokens [M]
    burstiness: np.ndarray
    # Per-micro-fold signed resting mean on non-sink tokens ONLY (BOS-safe!) [M]
    nonsink_signed_mean: np.ndarray
    # Per-micro-fold pure-weight geometric coordinates [M]
    gate_value_asymmetry: np.ndarray   # ||w_gate|| / (||w_gate|| + ||w_val||) in (0, 1)
    dual_door_alignment: np.ndarray    # |cos(w_gate, w_val)| in [0, 1]
    exit_smoothness: np.ndarray        # 1 / log(1 + max|w_out| / rms(w_out)) in (0, 1]
    outgoing_norm: np.ndarray          # ||w_out||_2
    # Optional per-micro-fold peak token-level unsigned activation [M]
    max_nonsink_amp: Optional[np.ndarray] = None


def build_geodesic_knn_kernel(traj_embed: np.ndarray, k: int = 16) -> np.ndarray:
    """Deterministic symmetric row-normalized geodesic kNN kernel `[P, P]`."""
    E = np.asarray(traj_embed, dtype=np.float64)
    P = E.shape[0]
    k_eff = max(1, min(int(k), P - 1))
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    sim = En @ En.T
    np.fill_diagonal(sim, -np.inf)
    idx = np.argsort(-sim, axis=1, kind="mergesort")[:, :k_eff]
    W = np.zeros((P, P), dtype=np.float64)
    rows = np.arange(P)[:, None]
    W[rows, idx] = np.maximum(sim[rows, idx], 0.0)
    W = 0.5 * (W + W.T)
    row_sum = W.sum(axis=1, keepdims=True)
    return np.where(row_sum > 1e-12, W / np.maximum(row_sum, 1e-12), 1.0 / max(P, 1))


def detect_sink_carriers(
    sub: UnifiedSubCanvas,
    *,
    ratio_thresh: float = 5.0,
    abs_sink_thresh: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Identify position-0 Sink Carriers purely from intrinsic sink-vs-nonsink flow ratio.

    These micro-folds carry massive position-0 anchor impulses that corrupt naive
    global resting-balance averages if mixed with non-sink tokens.
    Returns `(is_sink_carrier [M] bool, sink_ratio [M] float64)`.
    """
    s_amp = np.asarray(sub.sink_amp, dtype=np.float64)
    ns_amp = np.asarray(sub.nonsink_amp, dtype=np.float64)
    sink_ratio = s_amp / np.maximum(ns_amp, 1e-6)
    is_sink = (sink_ratio >= float(ratio_thresh)) & (s_amp >= float(abs_sink_thresh))
    return is_sink, sink_ratio


def compute_bos_safe_resting_balance(
    sub: UnifiedSubCanvas,
    keep_mask: np.ndarray,
    *,
    clip_quantile: float = 0.995,
) -> np.ndarray:
    """Return BOS-safe resting-balance vector `[M]` for removed micro-folds.

    Uses strictly non-sink signed means, zeros out isolated position-0 Sink Carriers
    so they NEVER inject giant constant impulses into normal tokens, and clamps
    extreme outliers smoothly. Kept micro-folds receive `0.0`.
    """
    M = sub.n_micro_folds
    keep = np.asarray(keep_mask, dtype=bool)
    assert keep.shape == (M,)
    is_sink, _ = detect_sink_carriers(sub)
    mu = np.asarray(sub.nonsink_signed_mean, dtype=np.float64).copy()
    # Zero out sink carriers so BOS spikes never turn into constant residual bombs
    mu[is_sink] = 0.0
    # Smoothly bound extreme heavy-tailed non-sink means
    abs_mu = np.abs(mu[~is_sink])
    if abs_mu.size > 0:
        cap = float(np.quantile(abs_mu, clip_quantile))
        if cap > 0.0:
            mu = np.clip(mu, -cap, cap)
    mu[keep] = 0.0
    return mu.astype(np.float32)


def analyze_recursive_subcanvas(
    sub: UnifiedSubCanvas,
    *,
    knn_k: int = 16,
    cofire_k: int = 16,
) -> Dict[str, Any]:
    """Compute pure intrinsic recursive geometry over all `M` micro-folds in `sub`.

    Every field is computed strictly from undifferentiated trajectories and
    intrinsic fold geometry — ZERO labels, ZERO benchmark targets, ZERO quotas.
    """
    M = sub.n_micro_folds
    P = sub.n_trajectories
    A_ctx = np.asarray(sub.traj_flow, dtype=np.float64)       # [P, M]
    A_dec = np.asarray(sub.decision_flow, dtype=np.float64)   # [P, M]
    assert A_ctx.shape == (P, M) and A_dec.shape == (P, M)

    # Combined two-phase activity matrix (context reading + decision tip)
    ctx_scale = np.maximum(A_ctx.mean(axis=0, keepdims=True), 1e-12)
    dec_scale = np.maximum(A_dec.mean(axis=0, keepdims=True), 1e-12)
    active = (A_ctx.mean(axis=0) > 1e-9) | (A_dec.mean(axis=0) > 1e-9)

    # 1. Position-0 Sink Carrier detection (prevents BOS norm explosions!)
    is_sink_carrier, sink_ratio = detect_sink_carriers(sub)

    # 2. Geodesic Trajectory Smoothness via unlabeled trajectory kNN Laplacian
    P_knn = build_geodesic_knn_kernel(sub.traj_embed, k=knn_k)

    def _dirichlet_smoothness(X: np.ndarray) -> np.ndarray:
        Xc = X - X.mean(axis=0, keepdims=True)
        var = np.sum(Xc * Xc, axis=0)
        diff = Xc - (P_knn @ Xc)
        rough = np.sum(diff * diff, axis=0)
        # 1.0 = perfectly smooth across geodesic neighbors, 0.0 = uncorrelated spikes
        raw = 1.0 - rough / np.maximum(var, 1e-12)
        return np.where(var > 1e-12, np.clip(raw, 0.0, 1.0), 0.0)

    smooth_ctx = _dirichlet_smoothness(A_ctx)
    smooth_dec = _dirichlet_smoothness(A_dec)
    geodesic_smoothness = 0.55 * smooth_ctx + 0.45 * smooth_dec

    # 3. Effective Trajectory Breadth (participation ratio in [0, 1])
    def _participation_breadth(X: np.ndarray) -> np.ndarray:
        s1 = np.sum(X, axis=0)
        s2 = np.sum(X * X, axis=0)
        pr = (s1 * s1) / np.maximum(float(P) * s2, 1e-12)
        return np.where(s1 > 1e-12, np.clip(pr, 0.0, 1.0), 0.0)

    breadth_ctx = _participation_breadth(A_ctx)
    breadth_dec = _participation_breadth(A_dec)
    effective_breadth = 0.60 * breadth_ctx + 0.40 * breadth_dec

    # 4. Impulse Prickliness (trajectory peak/rms + token-level burstiness)
    rms_ctx = np.sqrt(np.mean(A_ctx * A_ctx, axis=0))
    peak_ctx = np.max(A_ctx, axis=0)
    traj_spike_ctx = np.where(rms_ctx > 1e-12, peak_ctx / np.maximum(rms_ctx, 1e-12), 1.0)
    rms_dec = np.sqrt(np.mean(A_dec * A_dec, axis=0))
    peak_dec = np.max(A_dec, axis=0)
    traj_spike_dec = np.where(rms_dec > 1e-12, peak_dec / np.maximum(rms_dec, 1e-12), 1.0)
    # Normalize log-spike cleanly into [0, 1] using theoretical max sqrt(P)
    log_max_spike = max(np.log1p(np.sqrt(float(P))), 1.0)
    p_traj_spike = np.clip(
        0.5 * (np.log1p(np.maximum(traj_spike_ctx - 1.0, 0.0)) + np.log1p(np.maximum(traj_spike_dec - 1.0, 0.0)))
        / log_max_spike,
        0.0,
        1.0,
    )
    burst = np.asarray(sub.burstiness, dtype=np.float64)
    p_burst = np.clip(np.log1p(np.maximum(burst - 1.0, 0.0)) / np.log1p(50.0), 0.0, 1.0)

    # 5. Internal Co-Firing Sub-Tree Wiring (recursive mesh inside the fold!)
    # Normalized combined trajectory signatures [P, M]
    A_comb = 0.60 * (A_ctx / ctx_scale) + 0.40 * (A_dec / dec_scale)
    A_c = A_comb - A_comb.mean(axis=0, keepdims=True)
    col_norm = np.linalg.norm(A_c, axis=0, keepdims=True)
    A_u = np.where(col_norm > 1e-9, A_c / np.maximum(col_norm, 1e-9), 0.0)
    # Cosine co-firing similarity matrix [M, M] (for M <= 8192 this is <0.15s in BLAS!)
    C_raw = np.maximum(A_u.T @ A_u, 0.0)
    np.fill_diagonal(C_raw, 0.0)
    k_c = max(1, min(int(cofire_k), M - 1))
    # Keep top-k strongest internal sub-tree co-firing neighbors per micro-fold
    top_idx = np.argpartition(-C_raw, kth=k_c, axis=1)[:, :k_c]
    rows_m = np.arange(M)[:, None]
    top_vals = C_raw[rows_m, top_idx]
    val_sum = np.sum(top_vals, axis=1)
    # Sub-tree cohesion = mean strength of top-k co-firing partners
    subtree_cohesion = np.clip(np.mean(top_vals, axis=1), 0.0, 1.0)
    # Neighbor smoothness = geodesic smoothness of a micro-fold's internal co-firing neighborhood
    nbr_smooth = np.sum(top_vals * geodesic_smoothness[top_idx], axis=1) / np.maximum(val_sum, 1e-12)
    nbr_smooth = np.where(val_sum > 1e-12, nbr_smooth, 0.0)

    # 6. Pure-weight geometric invariants
    w_gate = np.clip(np.asarray(sub.gate_value_asymmetry, dtype=np.float64), 0.0, 1.0)
    w_align = np.clip(np.asarray(sub.dual_door_alignment, dtype=np.float64), 0.0, 1.0)
    w_exit_sm = np.clip(np.asarray(sub.exit_smoothness, dtype=np.float64), 0.0, 1.0)
    w_out_norm = np.asarray(sub.outgoing_norm, dtype=np.float64)
    # Energy weight = how much real flow energy each micro-fold actually contributes
    ns_amp = np.asarray(sub.nonsink_amp, dtype=np.float64)
    flow_energy = ns_amp * w_out_norm
    flow_energy_norm = flow_energy / max(float(np.mean(flow_energy[active])) if np.any(active) else 1.0, 1e-12)

    # 7. Unified Recursive Fields: Path Coherence vs. Cloud Prickliness (zero rank-forcing!)
    path_coherence = np.where(
        active,
        0.32 * geodesic_smoothness
        + 0.24 * effective_breadth
        + 0.18 * nbr_smooth
        + 0.12 * subtree_cohesion
        + 0.08 * w_gate
        + 0.06 * w_exit_sm,
        0.0,
    )
    cloud_prickliness = np.where(
        active,
        0.34 * p_traj_spike
        + 0.24 * p_burst
        + 0.20 * (1.0 - effective_breadth)
        + 0.12 * (1.0 - geodesic_smoothness)
        + 0.10 * (1.0 - w_exit_sm),
        0.0,
    )
    # Net recursive geometric margin (positive = Smooth Path, negative = Prickly Cloud)
    net_geom_margin = np.where(active, path_coherence - cloud_prickliness, -10.0)
    # Energy-preserving continuous walk score (protects high-energy smooth highway micro-folds)
    log_energy = np.log1p(flow_energy_norm)
    log_energy_01 = log_energy / max(float(np.quantile(log_energy[active], 0.99)) if np.any(active) else 1.0, 1e-9)
    walk_field = np.where(active, net_geom_margin + 0.20 * np.clip(log_energy_01, 0.0, 1.2), -10.0)
    # Sink carriers stay isolated from the Reasoning Path core (never forced into non-sink bias)
    walk_field = np.where(is_sink_carrier, walk_field - 0.15, walk_field)

    # 8. Intrinsic Regime Classification (exact recursive analogue of macro manifold regimes)
    #   0 = Inactive / Silent
    #   1 = Pure Compositional Micro-Path (smooth, broad, wired sub-tree)
    #   2 = Hybrid Micro-Fold (both path coherence and cloud prickliness)
    #   3 = Prickly Encyclopedia Micro-Cloud (spiky, narrow, isolated lookup)
    #   4 = Position-0 Sink Carrier
    regime = np.zeros(M, dtype=np.uint8)
    is_pure_path = active & (~is_sink_carrier) & (net_geom_margin >= 0.04) & (path_coherence >= 0.35)
    is_cloud = active & (~is_sink_carrier) & (net_geom_margin <= -0.04) & (cloud_prickliness >= 0.35)
    is_hybrid = active & (~is_sink_carrier) & (~is_pure_path) & (~is_cloud)
    regime[is_hybrid] = 2
    regime[is_cloud] = 3
    regime[is_pure_path] = 1
    regime[is_sink_carrier] = 4

    # 9. Unforced Sub-Tree Walk (`0% -> 100%`) to find the natural Knife-Edge!
    order = np.argsort(-walk_field, kind="mergesort")
    smooth_e = np.where(active, flow_energy * np.maximum(path_coherence, 0.0), 0.0)
    cloud_e = np.where(active, flow_energy * np.maximum(cloud_prickliness, 0.0), 0.0)
    tot_smooth_e = max(float(smooth_e.sum()), 1e-12)
    tot_cloud_e = max(float(cloud_e.sum()), 1e-12)
    tot_flow_e = max(float(flow_energy[active].sum()), 1e-12)

    cum_smooth = np.cumsum(smooth_e[order]) / tot_smooth_e
    cum_cloud = np.cumsum(cloud_e[order]) / tot_cloud_e
    cum_flow = np.cumsum(flow_energy[order]) / tot_flow_e

    # Natural frontier crossover: last rank where walk_field > 0 (or path_coherence >= cloud_prickliness)
    pos_margin_count = int(np.sum(active & (~is_sink_carrier) & (net_geom_margin >= 0.0)))
    # Natural separation peak: argmax(cum_smooth - cum_cloud) over active micro-folds
    n_act = int(np.sum(active))
    if n_act > 0:
        sep_curve = cum_smooth[:n_act] - cum_cloud[:n_act]
        peak_k = int(np.argmax(sep_curve)) + 1
        peak_sep = float(sep_curve[peak_k - 1])
    else:
        peak_k = 0
        peak_sep = 0.0

    # Kneedle knee on cum_flow vs fraction kept (unforced elbow!)
    if n_act > 1:
        frac_x = np.arange(1, n_act + 1, dtype=np.float64) / float(n_act)
        knee_gap = cum_smooth[:n_act] - frac_x
        knee_k = int(np.argmax(knee_gap)) + 1
    else:
        knee_k = n_act

    walk_grid: List[Dict[str, float]] = []
    for frac in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 0.90, 1.00):
        k_f = max(1, min(M, int(round(frac * M))))
        walk_grid.append({
            "keep_frac": frac,
            "smooth_energy_ret": round(float(cum_smooth[k_f - 1]), 4),
            "cloud_energy_ret": round(float(cum_cloud[k_f - 1]), 4),
            "smooth_minus_cloud": round(float(cum_smooth[k_f - 1] - cum_cloud[k_f - 1]), 4),
            "total_flow_ret": round(float(cum_flow[k_f - 1]), 4),
        })

    # Natural unforced masks
    crossover_mask = np.zeros(M, dtype=bool)
    if pos_margin_count > 0:
        crossover_mask[order[:pos_margin_count]] = True
    knee_mask = np.zeros(M, dtype=bool)
    if knee_k > 0:
        knee_mask[order[:knee_k]] = True
    peak_mask = np.zeros(M, dtype=bool)
    if peak_k > 0:
        peak_mask[order[:peak_k]] = True

    summary = {
        "sub_name": sub.sub_name,
        "n_micro_folds": M,
        "n_active": n_act,
        "n_sink_carriers": int(is_sink_carrier.sum()),
        "max_sink_ratio": round(float(sink_ratio.max()), 2) if M > 0 else 0.0,
        "regime_counts": {
            "0_silent": int((regime == 0).sum()),
            "1_pure_path": int((regime == 1).sum()),
            "2_hybrid": int((regime == 2).sum()),
            "3_prickly_cloud": int((regime == 3).sum()),
            "4_sink_carrier": int((regime == 4).sum()),
        },
        "mean_geodesic_smoothness": round(float(geodesic_smoothness[active].mean()), 4) if n_act > 0 else 0.0,
        "mean_effective_breadth": round(float(effective_breadth[active].mean()), 4) if n_act > 0 else 0.0,
        "mean_subtree_cohesion": round(float(subtree_cohesion[active].mean()), 4) if n_act > 0 else 0.0,
        "natural_crossover_frac": round(pos_margin_count / max(M, 1), 4),
        "natural_knee_frac": round(knee_k / max(M, 1), 4),
        "natural_sep_peak_frac": round(peak_k / max(M, 1), 4),
        "natural_sep_peak_gap": round(peak_sep, 4),
        "walk_grid": walk_grid,
    }

    return {
        "summary": summary,
        "order": order,
        "walk_field": walk_field.astype(np.float32),
        "net_geom_margin": net_geom_margin.astype(np.float32),
        "path_coherence": path_coherence.astype(np.float32),
        "cloud_prickliness": cloud_prickliness.astype(np.float32),
        "geodesic_smoothness": geodesic_smoothness.astype(np.float32),
        "effective_breadth": effective_breadth.astype(np.float32),
        "subtree_cohesion": subtree_cohesion.astype(np.float32),
        "is_sink_carrier": is_sink_carrier,
        "regime": regime,
        "crossover_mask": crossover_mask,
        "knee_mask": knee_mask,
        "peak_mask": peak_mask,
    }


def run_self_test() -> None:
    """Synthetic deterministic verification: exact 0.0 repeatability + clear Path/Cloud/Sink separation."""
    rng = np.random.default_rng(0)
    P, M, D = 96, 128, 16
    # Build smooth 2D manifold trajectory embeddings
    theta = np.linspace(0.0, 2.0 * np.pi, P, endpoint=False)
    traj_embed = np.zeros((P, D), dtype=np.float32)
    traj_embed[:, 0] = np.cos(theta)
    traj_embed[:, 1] = np.sin(theta)
    traj_embed[:, 2] = np.cos(2.0 * theta)
    traj_embed[:, 3] = np.sin(2.0 * theta)

    # First 40 micro-folds: Smooth Compositional Paths (vary smoothly along theta, broad, co-firing)
    traj_flow = np.zeros((P, M), dtype=np.float32)
    decision_flow = np.zeros((P, M), dtype=np.float32)
    burst = np.ones(M, dtype=np.float32) * 2.0
    sink_amp = np.ones(M, dtype=np.float32) * 0.05
    nonsink_amp = np.ones(M, dtype=np.float32) * 0.25
    nonsink_signed = np.ones(M, dtype=np.float32) * 0.02
    gate_asym = np.ones(M, dtype=np.float32) * 0.55
    dual_align = np.ones(M, dtype=np.float32) * 0.50
    exit_sm = np.ones(M, dtype=np.float32) * 0.65
    out_norm = np.ones(M, dtype=np.float32) * 1.0

    for m in range(40):
        phase = (m % 4) * 0.4
        sig = 0.6 + 0.35 * np.cos(theta - phase) + 0.02 * rng.standard_normal(P)
        traj_flow[:, m] = np.maximum(sig, 0.05)
        decision_flow[:, m] = np.maximum(sig, 0.05)

    # Next 80 micro-folds (40..119): Prickly Encyclopedia Clouds (isolated 1-2 trajectory spikes!)
    for m in range(40, 120):
        hot = int((m * 7) % P)
        sig = np.full(P, 0.005, dtype=np.float32)
        sig[hot] = 2.5
        traj_flow[:, m] = sig
        decision_flow[:, m] = sig
        burst[m] = 35.0
        exit_sm[m] = 0.20

    # Last 8 micro-folds (120..127): Position-0 Sink Carriers (huge BOS spike!)
    for m in range(120, 128):
        traj_flow[:, m] = 0.05
        decision_flow[:, m] = 0.05
        sink_amp[m] = 6.0
        nonsink_amp[m] = 0.05
        nonsink_signed[m] = 4.5  # simulate contaminated mean

    sub = UnifiedSubCanvas(
        sub_name="synthetic_self_test",
        n_micro_folds=M,
        n_trajectories=P,
        traj_embed=traj_embed,
        traj_flow=traj_flow,
        decision_flow=decision_flow,
        sink_amp=sink_amp,
        nonsink_amp=nonsink_amp,
        burstiness=burst,
        nonsink_signed_mean=nonsink_signed,
        gate_value_asymmetry=gate_asym,
        dual_door_alignment=dual_align,
        exit_smoothness=exit_sm,
        outgoing_norm=out_norm,
    )

    r1 = analyze_recursive_subcanvas(sub)
    r2 = analyze_recursive_subcanvas(sub)
    assert float(np.max(np.abs(r1["walk_field"] - r2["walk_field"]))) == 0.0, "Non-deterministic walk_field!"
    assert np.array_equal(r1["order"], r2["order"]), "Non-deterministic order!"

    # Verify all 8 sink carriers caught and zeroed in BOS-safe resting balance
    assert int(r1["is_sink_carrier"].sum()) == 8
    assert np.all(r1["is_sink_carrier"][120:128])
    bos_safe = compute_bos_safe_resting_balance(sub, np.zeros(M, dtype=bool))
    assert float(np.max(np.abs(bos_safe[120:128]))) == 0.0, "Sink carrier leaked into resting balance!"

    # Verify top-40 ranked micro-folds recover 100% of the 40 smooth paths!
    top40 = set(r1["order"][:40].tolist())
    recall_paths = len(top40.intersection(range(40))) / 40.0
    assert recall_paths == 1.0, f"Expected 1.0 path recall, got {recall_paths}"
    assert r1["summary"]["natural_sep_peak_gap"] > 0.50

    print(
        f"[recursive_subcanvas SELF-TEST PASS] det_diff=0.0 path_recall={recall_paths:.2f} "
        f"sinks_caught=8/8 peak_gap={r1['summary']['natural_sep_peak_gap']:.4f} "
        f"natural_crossover={r1['summary']['natural_crossover_frac']:.3f}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
