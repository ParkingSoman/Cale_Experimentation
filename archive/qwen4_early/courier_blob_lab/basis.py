#!/usr/bin/env python3
"""Steering discovery, Attention-in-Space alignment, Jacobian pullback, and matched controls.

Zero SGD, zero token fitting, zero held-out contamination:
  - All candidate reasoning vectors, neutral anchors `mu_l`, PCA controls, and
    Jacobian pullbacks are estimated STRICTLY from `discover` prompts (and neutral
    filler prompts for `mu_l`).
  - All evaluations and causal tests run STRICTLY on `heldout` prompts.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from adapter import InterventionSpec, TraceResult
from tasks import ALL_FACULTIES, NEUTRAL_ANCHOR_PROMPTS, PRIMARY_FACULTIES, TaskItem


def unit_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v)
    return v / n


def orthonormalize_cols(cols: Sequence[np.ndarray], tol: float = 1e-9) -> np.ndarray:
    """Deterministic QR orthonormalization of a list of `[D]` vectors -> `[D, k]`."""
    if not cols:
        raise ValueError("Empty column list")
    M = np.stack([np.asarray(c, dtype=np.float64) for c in cols], axis=1)
    Q, R = np.linalg.qr(M, mode="reduced")
    keep = np.abs(np.diag(R)) > tol
    Q = Q[:, keep]
    return Q.astype(np.float64)


def collect_discover_traces(
    adapter: Any,
    discover_items: Sequence[TaskItem],
    neutral_prompts: Sequence[str] = NEUTRAL_ANCHOR_PROMPTS,
) -> Dict[str, Any]:
    """Records baseline activations on discover (reasoning + direct_control) and neutral anchor prompts."""
    by_fac_reason: Dict[str, List[TraceResult]] = {f: [] for f in ALL_FACULTIES}
    by_fac_direct: Dict[str, List[TraceResult]] = {f: [] for f in ALL_FACULTIES}
    for item in discover_items:
        p_ids = adapter.encode_prompt(item.prompt)
        c_ids = adapter.encode_prompt(item.direct_control)
        by_fac_reason[item.faculty].append(adapter.forward_trace(p_ids))
        by_fac_direct[item.faculty].append(adapter.forward_trace(c_ids))

    neutral_traces = [adapter.forward_trace(adapter.encode_prompt(p)) for p in neutral_prompts]
    R, D = adapter.R, adapter.D

    mu_out = {L: np.mean([t.m_out[L] for t in neutral_traces], axis=0).astype(np.float64) for L in range(R)}
    mu_in = {L: np.mean([t.m_in[L] for t in neutral_traces], axis=0).astype(np.float64) for L in range(R)}
    mu_h = {L: np.mean([t.h_mean[L] for t in neutral_traces], axis=0).astype(np.float64) for L in range(R)}

    # Per-layer RMS scale of (m_out - mu_out) on discover reasoning prompts (for normalized steering alpha!)
    sigma_mlp: Dict[int, float] = {}
    for L in range(R):
        diffs = [t.m_out[L] - mu_out[L] for f in ALL_FACULTIES for t in by_fac_reason[f]]
        norms = [float(np.linalg.norm(d)) for d in diffs]
        sigma_mlp[L] = float(np.sqrt(np.mean(np.square(norms)))) if norms else 1.0

    return {
        "reason": by_fac_reason,
        "direct": by_fac_direct,
        "neutral": neutral_traces,
        "mu_out": mu_out,
        "mu_in": mu_in,
        "mu_h": mu_h,
        "sigma_mlp": sigma_mlp,
    }


def extract_steering_vectors(
    traces: Dict[str, Any],
    faculties: Sequence[str] = ALL_FACULTIES,
    field: str = "m_out",
    remove_cross_faculty_mean: bool = True,
) -> Dict[str, Any]:
    """Extracts unit steering vectors per (faculty, layer) + split-half stability + Gram angles.

    For each faculty f and layer L:
      delta_i = trace(reason_i)[field][L] - trace(direct_copy_i)[field][L]
    Optional cross-faculty centering removes shared "thinking vs direct-copy" direction so
    deduction, induction, contradiction, and epistemic axes point in distinct logical directions.
    """
    sample_tr = traces["reason"][faculties[0]][0]
    R, D = sample_tr.m_out.shape

    raw_means: Dict[str, np.ndarray] = {}
    svd1_axes: Dict[str, np.ndarray] = {}
    first_means: Dict[str, np.ndarray] = {}
    second_means: Dict[str, np.ndarray] = {}
    svd1_stab: Dict[str, List[float]] = {}
    for f in faculties:
        r_list = traces["reason"][f]
        d_list = traces["direct"][f]
        deltas = np.stack([getattr(r, field) - getattr(d, field) for r, d in zip(r_list, d_list)], axis=0).astype(np.float64)  # [N, R, D]
        N = deltas.shape[0]
        # Balanced halves (each half has equal Yes/No pairs since indices alternate Yes/No!)
        mid = max(2, (N // 4) * 2)
        if mid >= N:
            mid = N // 2
        raw_means[f] = deltas.mean(axis=0)
        first_means[f] = deltas[:mid].mean(axis=0)
        second_means[f] = deltas[mid:].mean(axis=0)

        # Label-free top-1 singular vector of {reason_i - direct_i} per layer (captures signed verdict OR mode shift!)
        ax_f = np.zeros((R, D), dtype=np.float64)
        st_f: List[float] = []
        for L in range(R):
            _, _, Vt = np.linalg.svd(deltas[:, L, :], full_matrices=False)
            v = Vt[0]
            # Orient deterministically to align with raw_means[f][L] when nonzero
            if float(np.dot(v, raw_means[f][L])) < 0.0:
                v = -v
            ax_f[L] = unit_vec(v)
            _, _, Vt1 = np.linalg.svd(deltas[:mid, L, :], full_matrices=False)
            _, _, Vt2 = np.linalg.svd(deltas[mid:, L, :], full_matrices=False)
            st_f.append(round(abs(float(np.dot(unit_vec(Vt1[0]), unit_vec(Vt2[0])))), 4))
        svd1_axes[f] = ax_f
        svd1_stab[f] = st_f

    # IMPORTANT: compute shared mean ONLY over PRIMARY_FACULTIES so held-out 4th faculty never leaks into primary 3!
    prim = [f for f in PRIMARY_FACULTIES if f in raw_means]
    shared_all = np.mean([raw_means[f] for f in prim], axis=0) if (remove_cross_faculty_mean and prim) else np.zeros((R, D))
    shared_first = np.mean([first_means[f] for f in prim], axis=0) if (remove_cross_faculty_mean and prim) else np.zeros((R, D))
    shared_second = np.mean([second_means[f] for f in prim], axis=0) if (remove_cross_faculty_mean and prim) else np.zeros((R, D))

    # Also keep the shared reasoning-vs-copy direction itself as an inspectable axis!
    shared_unit = np.stack([unit_vec(shared_all[L]) for L in range(R)], axis=0)

    # Keep THREE clean families:
    #   - `vecs` (signed CAA mean `mean(reason - direct_copy)`): exact rank-k & signed for +alpha/-alpha steering.
    #   - `svd_vecs` (label-free top-1 SVD axis of `{reason_i - direct_i}`): captures verdict OR mode shift without cancelling Yes/No!
    #   - `spec_vecs` (cross-faculty centered CAA mean): isolates faculty-specific difference from other primary faculties.
    vecs: Dict[str, np.ndarray] = {}
    spec_vecs: Dict[str, np.ndarray] = {}
    stability: Dict[str, List[float]] = {}
    spec_stability: Dict[str, List[float]] = {}
    for f in faculties:
        vecs[f] = np.stack([unit_vec(raw_means[f][L]) for L in range(R)], axis=0)
        stability[f] = [
            round(float(np.dot(unit_vec(first_means[f][L]), unit_vec(second_means[f][L]))), 4)
            for L in range(R)
        ]
        centered = raw_means[f] - shared_all
        ev = first_means[f] - shared_first
        od = second_means[f] - shared_second
        spec_vecs[f] = np.stack([unit_vec(centered[L]) for L in range(R)], axis=0)
        spec_stability[f] = [
            round(float(np.dot(unit_vec(ev[L]), unit_vec(od[L]))), 4) for L in range(R)
        ]

    # Pairwise cosine Gram matrices at mid-late layer for diagnostic visibility
    mid_L = min(R - 1, max(0, int(round(0.65 * (R - 1)))))
    gram: Dict[str, Dict[str, float]] = {}
    svd_gram: Dict[str, Dict[str, float]] = {}
    spec_gram: Dict[str, Dict[str, float]] = {}
    for f1 in faculties:
        gram[f1] = {f2: round(float(np.dot(vecs[f1][mid_L], vecs[f2][mid_L])), 4) for f2 in faculties}
        svd_gram[f1] = {f2: round(abs(float(np.dot(svd1_axes[f1][mid_L], svd1_axes[f2][mid_L]))), 4) for f2 in faculties}
        spec_gram[f1] = {f2: round(float(np.dot(spec_vecs[f1][mid_L], spec_vecs[f2][mid_L])), 4) for f2 in faculties}

    # Pick default peak layer per faculty strictly by balanced split-half stability on `discover`!
    min_L = R // 4
    peak_layers: Dict[str, int] = {}
    for f in faculties:
        best_L = max(range(min_L, R), key=lambda L: stability[f][L])
        peak_layers[f] = int(best_L)

    return {
        "vecs": vecs,                 # faculty -> [R, D] signed CAA mean unit vectors
        "svd_vecs": svd1_axes,        # faculty -> [R, D] label-free top-1 SVD contrastive unit vectors
        "spec_vecs": spec_vecs,       # faculty -> [R, D] cross-faculty centered unit vectors
        "raw_means": raw_means,       # faculty -> [R, D] uncentered contrastive means
        "shared_unit": shared_unit,   # [R, D] shared reasoning-vs-copy axis
        "stability": stability,       # faculty -> [R] balanced split-half cosines (CAA mean)
        "svd_stability": svd1_stab,   # faculty -> [R] balanced split-half |cos| (SVD1)
        "spec_stability": spec_stability,
        "peak_layers": peak_layers,   # faculty -> int chosen strictly on discover
        "gram_mid_layer": {"layer": mid_L, "cosines": gram, "svd1_abs_cosines": svd_gram, "centered_cosines": spec_gram},
    }


def build_steering_bases(
    steering_info: Dict[str, Any],
    faculties: Sequence[str],
    include_shared: bool = False,
    vec_key: str = "vecs",
) -> Dict[str, Dict[int, np.ndarray]]:
    """Builds per-layer (`Q_steer`) and global-shared (`Q_global`) orthonormal bases from chosen faculties."""
    vecs = steering_info[vec_key]
    R, D = next(iter(vecs.values())).shape
    per_layer: Dict[int, np.ndarray] = {}
    for L in range(R):
        cols = [vecs[f][L] for f in faculties]
        if include_shared:
            cols = [steering_info["shared_unit"][L]] + cols
        per_layer[L] = orthonormalize_cols(cols)

    # Global shared k-D basis across all layers: top-k left singular vectors of stacked layer axes
    k = per_layer[0].shape[1]
    stacked = np.concatenate([per_layer[L] for L in range(R)], axis=1)  # [D, R*k]
    U, _, _ = np.linalg.svd(stacked, full_matrices=False)
    Q_glob = U[:, :k].astype(np.float64)
    global_shared = {L: Q_glob for L in range(R)}
    return {"per_layer": per_layer, "global": global_shared}


def build_jacobian_pullback_bases(
    adapter: Any,
    discover_items: Sequence[TaskItem],
    steering_info: Dict[str, Any],
    faculties: Sequence[str],
    target_layer: Optional[int] = None,
    n_prompts_per_faculty: int = 2,
) -> Tuple[Dict[int, np.ndarray], Dict[str, Any]]:
    """Computes exact Jacobian pullback basis `Q_jac[L]` pulling `v_{f, L*}` back to every `L <= L*`.

    For layers `L > target_layer`, falls back smoothly to the direct steering basis `Q_steer[L]`.
    """
    R, D = adapter.R, adapter.D
    vecs = steering_info["vecs"]
    if target_layer is None:
        # Pick consensus late-mid target layer strictly from discover stability across chosen faculties
        min_L = max(1, R // 2)
        target_layer = max(
            range(min_L, R),
            key=lambda L: float(np.mean([steering_info["stability"][f][L] for f in faculties])),
        )
    target_layer = int(target_layer)

    raw_pb: Dict[str, np.ndarray] = {}
    for f in faculties:
        items_f = [it for it in discover_items if it.faculty == f][:n_prompts_per_faculty]
        v_t = vecs[f][target_layer]
        acc = np.zeros((target_layer + 1, D), dtype=np.float64)
        for it in items_f:
            pids = adapter.encode_prompt(it.prompt)
            pb = adapter.jacobian_pullback_last_pos(pids, target_layer=target_layer, v_target=v_t)
            for L in range(target_layer + 1):
                acc[L] += unit_vec(pb[L])
        raw_pb[f] = acc / max(1, len(items_f))

    # Keep full uncentered pullbacks so 3 faculties span exact rank 3 (and 4 span exact rank 4!)
    Q_jac: Dict[int, np.ndarray] = {}
    align_cos: Dict[int, float] = {}
    for L in range(R):
        if L <= target_layer:
            cols = [unit_vec(raw_pb[f][L]) for f in faculties]
            Q_jac[L] = orthonormalize_cols(cols)
            # Measure mean alignment between Jacobian pullback and direct steering direction at layer L
            Q_dir = orthonormalize_cols([vecs[f][L] for f in faculties])
            # Subspace overlap = ||Q_dir^T Q_jac||_F^2 / k
            k_eff = max(1, min(Q_dir.shape[1], Q_jac[L].shape[1]))
            align_cos[L] = round(float(np.sum((Q_dir.T @ Q_jac[L]) ** 2) / k_eff), 4)
        else:
            Q_jac[L] = orthonormalize_cols([vecs[f][L] for f in faculties])
            align_cos[L] = 1.0

    meta = {
        "target_layer": target_layer,
        "n_prompts_per_faculty": n_prompts_per_faculty,
        "subspace_overlap_with_direct_steer": align_cos,
    }
    return Q_jac, meta


def build_matched_control_bases(
    traces: Dict[str, Any],
    k: int,
    field: str = "m_out",
    seed: int = 123,
    faculties: Sequence[str] = PRIMARY_FACULTIES,
) -> Dict[str, Dict[int, np.ndarray]]:
    """Builds strictly matched rank-k controls: PCA_k, Reversed_k, and Random_k (from discover only!)."""
    sample_tr = traces["reason"][faculties[0]][0]
    R, D = sample_tr.m_out.shape
    mu_map = traces["mu_out"] if field == "m_out" else traces["mu_in"]
    rng = np.random.default_rng(seed)

    pca_b: Dict[int, np.ndarray] = {}
    rev_b: Dict[int, np.ndarray] = {}
    rand_b: Dict[int, np.ndarray] = {}

    for L in range(R):
        rows = [getattr(t, field)[L] - mu_map[L] for f in faculties for t in traces["reason"][f]]
        X = np.stack(rows, axis=0).astype(np.float64)  # [N, D]
        # Economy SVD of centered activations [N, D]
        _, _, Vt = np.linalg.svd(X, full_matrices=True)
        k_eff = min(int(k), D)
        pca_b[L] = Vt[:k_eff].T.copy()
        rev_b[L] = Vt[-k_eff:][::-1].T.copy()
        G = rng.standard_normal((D, k_eff))
        Q_r, _ = np.linalg.qr(G, mode="reduced")
        rand_b[L] = Q_r.astype(np.float64)

    return {"pca": pca_b, "reversed": rev_b, "random": rand_b}


def audit_attention_alignment(
    adapter: Any,
    heldout_items: Sequence[TaskItem],
    Q_map: Dict[int, np.ndarray],
    Q_rand_map: Dict[int, np.ndarray],
) -> Dict[str, Any]:
    """Answers Shonu's exact question: 'How much of Attention's write lives in these k spaces?'"""
    R, D = adapter.R, adapter.D
    attn_in_Q = np.zeros(R, dtype=np.float64)
    attn_in_R = np.zeros(R, dtype=np.float64)
    mlp_in_Q = np.zeros(R, dtype=np.float64)
    mlp_in_R = np.zeros(R, dtype=np.float64)
    n_tot = 0

    for it in heldout_items:
        tr = adapter.forward_trace(adapter.encode_prompt(it.prompt))
        n_tot += 1
        for L in range(R):
            Q = Q_map[L]
            Qr = Q_rand_map[L]
            a = tr.a_out[L].astype(np.float64)
            m = tr.m_out[L].astype(np.float64)
            a_e = max(1e-12, float(np.dot(a, a)))
            m_e = max(1e-12, float(np.dot(m, m)))
            attn_in_Q[L] += float(np.sum((a @ Q) ** 2)) / a_e
            attn_in_R[L] += float(np.sum((a @ Qr) ** 2)) / a_e
            mlp_in_Q[L] += float(np.sum((m @ Q) ** 2)) / m_e
            mlp_in_R[L] += float(np.sum((m @ Qr) ** 2)) / m_e

    attn_in_Q /= max(1, n_tot)
    attn_in_R /= max(1, n_tot)
    mlp_in_Q /= max(1, n_tot)
    mlp_in_R /= max(1, n_tot)
    k = Q_map[0].shape[1]
    expected_iso = float(k) / float(D)
    return {
        "k": int(k),
        "D": int(D),
        "expected_isotropic_frac": round(expected_iso, 6),
        "mean_attn_in_Q": round(float(attn_in_Q.mean()), 6),
        "mean_attn_in_rand": round(float(attn_in_R.mean()), 6),
        "attn_enrichment_over_rand": round(float(attn_in_Q.mean() / max(1e-12, attn_in_R.mean())), 2),
        "mean_mlp_in_Q": round(float(mlp_in_Q.mean()), 6),
        "mean_mlp_in_rand": round(float(mlp_in_R.mean()), 6),
        "mlp_enrichment_over_rand": round(float(mlp_in_Q.mean() / max(1e-12, mlp_in_R.mean())), 2),
        "per_layer_attn_in_Q": [round(float(x), 5) for x in attn_in_Q],
        "per_layer_mlp_in_Q": [round(float(x), 5) for x in mlp_in_Q],
    }
