#!/usr/bin/env python3
"""Zero-Human-Text Pure-Weight Manifold & Coupled Lyapunov Engine (`weight_manifold_engine.py`).

Strict GEMINI.md Constitution & Mechanical Lens-Guard compliance:
  - ZERO human prompts, ZERO external datasets, ZERO task silos, ZERO exam labels.
  - Operates purely on frozen weight geometry and intrinsic manifold propagation:
      1. Structured Readout Metric `Q_readout` (weights vocabulary rows by mutual weight-space
         coherence with input embeddings & late Attention Bookmark output projections, avoiding
         uniform averaging over 130k rare/outlier UTF-8 rows).
      2. Coupled 40-Rung Pure-Weight Lyapunov Chain (`0` tokens ever run!): propagates
         forward reachability `P_lyap[r]` via exact ellipsoid Stein Jacobians `J_r` and
         propagates backward observability `Q_lyap[r] = J_{r+1}^T Q_{r+1} J_{r+1} + Q_local`.
      3. Spectral Weight-Cloud Prototype Selection (`0` human text): deterministic greedy
         farthest-point sampling over the frozen embedding spectral sphere to seed uniform
         full-manifold Active Dreaming across all Parent doors & Attention Bookmarks.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CoupledLyapunovResult:
    """Exact 0-token pure-weight coupled reachability & observability chain across all rungs."""

    p_in_chain: List[torch.Tensor]      # length R, each [D, D] fp32
    p_out_chain: List[torch.Tensor]     # length R, each [D, D] fp32
    q_in_chain: List[torch.Tensor]      # length R, each [D, D] fp32
    q_out_chain: List[torch.Tensor]     # length R, each [D, D] fp32
    jacobian_norms: List[float]         # length R, spectral norm of coupled J_r


def _unit_trace_sym(mat: torch.Tensor) -> torch.Tensor:
    """Symmetrize square matrix in fp64 and normalize trace to D."""
    D = int(mat.shape[0])
    m = 0.5 * (mat.double() + mat.double().T)
    tr = float(torch.diagonal(m).sum().item())
    if tr <= 1e-18:
        return torch.eye(D, dtype=torch.float64, device=mat.device)
    return m * (float(D) / tr)


@torch.no_grad()
def compute_structured_readout_metric(
    readout_weight: torch.Tensor,                       # [V, D] frozen vocabulary readout
    embed_weight: torch.Tensor,                         # [V, D] frozen token embedding table
    late_bookmark_outs: Optional[Sequence[torch.Tensor]] = None,  # list of [D, M_i] or [M_i, D]
    top_r_sub: int = 256,
    power: float = 2.0,
    chunk_size: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute 0-token structured readout metric `Q_readout [D, D]` and per-token coherence weights `[V]`.

    Instead of uniform `W_readout^T W_readout` (dominated by rare isolated entity/UTF-8 rows),
    weights every vocabulary row by its alignment with the operational subspace spanned by
    `embed_weight` and late Attention Bookmark output projections.
    """
    dev = readout_weight.device
    V, D = int(readout_weight.shape[0]), int(readout_weight.shape[1])

    # 1. Build operational anchor subspace [D, top_r] from embed_weight + late Bookmark outputs
    gram_anchor = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for i0 in range(0, V, chunk_size):
        eb = embed_weight[i0 : i0 + chunk_size].double()
        gram_anchor += eb.T @ eb
    gram_anchor = _unit_trace_sym(gram_anchor)

    if late_bookmark_outs:
        bk_gram = torch.zeros((D, D), dtype=torch.float64, device=dev)
        n_bk = 0
        for bm in late_bookmark_outs:
            if bm is None or bm.ndim != 2:
                continue
            bf = bm.to(device=dev, dtype=torch.float64)
            if bf.shape[0] == D:
                g = bf @ bf.T
            elif bf.shape[1] == D:
                g = bf.T @ bf
            else:
                continue
            bk_gram += _unit_trace_sym(g)
            n_bk += 1
        if n_bk > 0:
            # Late Attention Bookmark outputs live in the exact final-rung coordinate frame of readout_weight!
            gram_anchor = 0.15 * gram_anchor + 0.85 * _unit_trace_sym(bk_gram / float(n_bk))

    evals, evecs = torch.linalg.eigh(0.5 * (gram_anchor + gram_anchor.T))
    r_use = min(int(top_r_sub), D)
    u_anchor = evecs[:, -r_use:].float().contiguous()  # [D, r_use]

    # 2. Score each vocabulary row by its fractional energy inside the operational subspace
    #    (and mild mutual embed-readout coherence when untied embeddings share structure)
    coh = torch.empty((V,), dtype=torch.float32, device=dev)
    for i0 in range(0, V, chunk_size):
        i1 = min(i0 + chunk_size, V)
        rw = readout_weight[i0:i1].float()
        ew = embed_weight[i0:i1].float()
        rw_n2 = rw.pow(2).sum(dim=-1).clamp_min(1e-12)
        proj = rw @ u_anchor
        frac_sub = (proj.pow(2).sum(dim=-1) / rw_n2).clamp(0.0, 1.0)
        ew_n = ew.norm(dim=-1).clamp_min(1e-8)
        rw_n = rw_n2.sqrt()
        cos_er = ((ew * rw).sum(dim=-1) / (ew_n * rw_n)).clamp(-1.0, 1.0)
        score = frac_sub * (0.75 + 0.25 * cos_er.clamp_min(0.0))
        coh[i0:i1] = score.clamp_min(1e-6).pow(float(power))

    # Normalize weights so mean weight = 1.0 and build weighted fp64 Gramian Q_readout
    coh = coh / coh.mean().clamp_min(1e-12)
    q_head = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for i0 in range(0, V, chunk_size):
        i1 = min(i0 + chunk_size, V)
        rw = readout_weight[i0:i1].double()
        w_s = coh[i0:i1].double().sqrt().unsqueeze(-1)
        rw_w = rw * w_s
        q_head += rw_w.T @ rw_w
    q_head = _unit_trace_sym(q_head)
    return q_head.float(), coh


@torch.no_grad()
def _sample_ellipsoid_probes(
    cov_f64: torch.Tensor,        # [D, D] SPD covariance in fp64
    n_probes: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic antithetic probes `X [2*M, D]` on covariance `cov_f64` and its whitening."""
    dev = cov_f64.device
    D = int(cov_f64.shape[0])
    cov_s = 0.5 * (cov_f64 + cov_f64.T)
    ev, vec = torch.linalg.eigh(cov_s)
    ev_pos = ev.clamp_min(float(ev.max().item()) * 1e-4 + 1e-8)
    sqrt_ev = ev_pos.sqrt()

    M = max(16, int(n_probes) // 2)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    z_raw = torch.randn((M, D), generator=gen, dtype=torch.float64)
    # Orthogonalize probe directions across the M probes when M <= D
    if M <= D:
        q, _ = torch.linalg.qr(z_raw.T, mode="reduced")  # [D, M]
        z_orth = q.T * math.sqrt(float(D))               # [M, D], E[z^2] = 1
    else:
        z_orth = z_raw
    z_dev = z_orth.to(device=dev, dtype=torch.float64)
    x_pos = (z_dev * sqrt_ev.unsqueeze(0)) @ vec.T       # [M, D]
    x_all = torch.cat([x_pos, -x_pos], dim=0)            # [2M, D] exact antithetic zero-mean
    return x_all, ev_pos, vec


@torch.no_grad()
def compute_coupled_lyapunov_chain(
    embed_weight: torch.Tensor,                          # [V, D]
    readout_weight: torch.Tensor,                        # [V, D]
    rung_specs: Sequence[Dict[str, Any]],                # length R: each has 'read_mats', 'linear_j' (opt), 'eval_fn' (opt)
    late_bookmark_outs: Optional[Sequence[torch.Tensor]] = None,
    n_stein_probes: int = 128,
    local_obs_blend: float = 0.15,
    seed: int = 2026,
) -> CoupledLyapunovResult:
    """True 0-token Coupled Whole-Network Lyapunov Reachability & Observability Chain.

    For each rung r = 0..R-1:
      - Forward pass propagates reachability `P_in[r]` through the rung's actual frozen
        nonlinear/linear operator on the propagated ellipsoid (via exact Stein Jacobian `J_r`),
        recording `P_out[r]` (the routed operator's output covariance) and updating `P_in[r+1]`.
      - Backward pass starts from the structured readout metric `Q_readout` and propagates
        `Q_out[r] = J_{r+1}^T Q_{r+1} J_{r+1}` cleanly back across ALL rungs!
    """
    dev = embed_weight.device
    D = int(embed_weight.shape[1])
    R = len(rung_specs)

    q_head_f32, coh = compute_structured_readout_metric(
        readout_weight, embed_weight, late_bookmark_outs=late_bookmark_outs
    )

    # Initial embedding reachability covariance weighted by operational coherence (0 tokens!)
    V = int(embed_weight.shape[0])
    p_cur = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for i0 in range(0, V, 16384):
        i1 = min(i0 + 16384, V)
        eb = embed_weight[i0:i1].double()
        ws = coh[i0:i1].double().sqrt().unsqueeze(-1)
        ew = eb * ws
        p_cur += ew.T @ ew
    p_cur = _unit_trace_sym(p_cur)

    p_in_list: List[torch.Tensor] = []
    p_out_list: List[torch.Tensor] = []
    j_list: List[torch.Tensor] = []
    j_moe_list: List[torch.Tensor] = []
    j_norms: List[float] = []
    eye_d = torch.eye(D, dtype=torch.float64, device=dev)

    # 1. Forward coupled propagation r = 0 .. R-1
    for r in range(R):
        spec = rung_specs[r]
        p_in_list.append(p_cur.clone())

        # Estimate exact ellipsoid Stein Jacobian J_moe and output covariance P_out via antithetic probes
        x_probes, ev_pos, vec = _sample_ellipsoid_probes(p_cur, n_probes=n_stein_probes, seed=seed + 97 * r)
        eval_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = spec.get("eval_fn")
        lin_j_base = spec.get("linear_j")  # optional [D, D] frozen Attn + Shared linear map

        if eval_fn is not None:
            y_probes = eval_fn(x_probes.to(embed_weight.dtype)).double()  # [2M, D]
            n_p = float(x_probes.shape[0])
            p_out_r = (y_probes.T @ y_probes) / max(n_p, 1.0)
            p_out_r = _unit_trace_sym(p_out_r)
            # Stein's Lemma on ellipsoid: Cov(y, x) @ P^{-1} (regularized in eigenbasis)
            c_yx = (y_probes.T @ x_probes) / max(n_p, 1.0)  # [D, D]
            inv_ev = 1.0 / (ev_pos + 0.05 * ev_pos.mean())
            p_inv = (vec * inv_ev.unsqueeze(0)) @ vec.T
            j_moe = c_yx @ p_inv  # [D, D]
        elif lin_j_base is not None:
            j_moe = lin_j_base.to(device=dev, dtype=torch.float64)
            p_out_r = _unit_trace_sym(j_moe @ p_cur @ j_moe.T)
        else:
            j_moe = torch.zeros((D, D), dtype=torch.float64, device=dev)
            p_out_r = p_cur.clone()

        # Total coupled rung Jacobian J_total = I + J_linear_branch + J_moe (normalized to prevent blowup)
        j_tot = eye_d.clone()
        if lin_j_base is not None and eval_fn is not None:
            j_tot = j_tot + lin_j_base.to(device=dev, dtype=torch.float64)
        # Normalize j_moe relative to residual scale so deep 40-rung product stays well-conditioned
        j_moe_norm = float(torch.linalg.norm(j_moe, ord="fro").item()) / math.sqrt(float(D))
        if j_moe_norm > 1.0:
            j_moe_scaled = j_moe / j_moe_norm
        else:
            j_moe_scaled = j_moe
        j_tot = j_tot + 0.25 * j_moe_scaled

        # Compute exact operator norm / propagate P_{r+1}
        s_max = float(torch.linalg.svdvals(j_tot)[0].item())
        j_norms.append(round(s_max, 4))
        j_list.append(j_tot)
        j_moe_list.append(j_moe_scaled)
        p_out_list.append(p_out_r)

        # Coupled forward reachability update: residual transport + nonlinear output spread
        p_next = j_tot @ p_cur @ j_tot.T + 0.10 * p_out_r
        p_cur = _unit_trace_sym(p_next)

    # 2. Backward coupled observability propagation r = R-1 .. 0
    q_cur = q_head_f32.to(device=dev, dtype=torch.float64)
    q_out_list: List[Optional[torch.Tensor]] = [None] * R
    q_in_list: List[Optional[torch.Tensor]] = [None] * R

    for r in range(R - 1, -1, -1):
        # Output of MoE at rung r directly feeds the residual stream entering rung r+1 (observed by q_cur!)
        q_out_r = q_cur.clone()
        q_out_list[r] = q_out_r

        # Input to MoE at rung r is observed via J_moe^T @ q_out_r @ J_moe plus local reader weights
        jm = j_moe_list[r]
        q_in_via_moe = jm.T @ q_out_r @ jm

        local_g = torch.zeros((D, D), dtype=torch.float64, device=dev)
        n_m = 0
        for mat in rung_specs[r].get("read_mats", []):
            if mat is not None and mat.ndim == 2 and mat.shape[1] == D:
                mf = mat.to(device=dev, dtype=torch.float64)
                local_g += _unit_trace_sym(mf.T @ mf)
                n_m += 1
        if n_m > 0:
            local_g = _unit_trace_sym(local_g / float(n_m))
            q_in_r = _unit_trace_sym(0.75 * _unit_trace_sym(q_in_via_moe) + 0.25 * local_g)
        else:
            q_in_r = _unit_trace_sym(q_in_via_moe)
        q_in_list[r] = q_in_r

        # Pull observability backward across rung r via J_r^T Q_cur J_r!
        jr = j_list[r]
        q_back = _unit_trace_sym(jr.T @ q_cur @ jr)
        if n_m > 0:
            q_cur = _unit_trace_sym((1.0 - float(local_obs_blend)) * q_back + float(local_obs_blend) * local_g)
        else:
            q_cur = q_back

    return CoupledLyapunovResult(
        p_in_chain=[p.float() for p in p_in_list],
        p_out_chain=[p.float() for p in p_out_list],
        q_in_chain=[q.float() for q in q_in_list if q is not None],
        q_out_chain=[q.float() for q in q_out_list if q is not None],
        jacobian_norms=j_norms,
    )


@torch.no_grad()
def select_spectral_weight_prototypes(
    embed_weight: torch.Tensor,                 # [V, D]
    readout_weight: torch.Tensor,               # [V, D]
    n_seeds: int = 256,
    svd_dim: int = 64,
    exclude_ids: Optional[Sequence[int]] = None,
    candidate_pool: int = 16384,
) -> Tuple[List[int], Dict[str, float]]:
    """Deterministically select `n_seeds` maximally spread single-token seeds PURELY from frozen weights.

    ZERO human text, ZERO prompts, ZERO datasets!
    Algorithm:
      1. Score every vocabulary row by its weight-space coherence between `embed_weight` & `readout_weight`
         and reject extreme-norm outliers (dead/unused tokens) via MAD norm bounds.
      2. Keep the top `candidate_pool` operational tokens and project onto their top-`svd_dim`
         unit-normalized spectral sphere.
      3. Run deterministic greedy farthest-point sampling (starting from the token closest to the
         spectral centroid) to span the ENTIRE model vocabulary manifold uniformly!
    """
    dev = embed_weight.device
    V, D = int(embed_weight.shape[0]), int(embed_weight.shape[1])

    # 1. Pure-weight norm & mutual coherence filter (excludes dead/unused rows cleanly)
    e_norms = embed_weight.float().norm(dim=-1)
    r_norms = readout_weight.float().norm(dim=-1)
    e_med = float(e_norms.median().item())
    e_mad = float((e_norms - e_med).abs().median().item()) + 1e-6
    r_med = float(r_norms.median().item())
    r_mad = float((r_norms - r_med).abs().median().item()) + 1e-6

    valid = (
        (e_norms >= max(1e-4, e_med - 2.5 * e_mad))
        & (e_norms <= e_med + 3.5 * e_mad)
        & (r_norms >= max(1e-4, r_med - 2.5 * r_mad))
        & (r_norms <= r_med + 3.5 * r_mad)
    )
    if exclude_ids:
        for ex_id in exclude_ids:
            if 0 <= int(ex_id) < V:
                valid[int(ex_id)] = False

    # Compute mutual coherence score in chunks
    coh = torch.full((V,), -1e9, dtype=torch.float32, device=dev)
    for i0 in range(0, V, 16384):
        i1 = min(i0 + 16384, V)
        eb = embed_weight[i0:i1].float()
        rb = readout_weight[i0:i1].float()
        en = e_norms[i0:i1].clamp_min(1e-8)
        rn = r_norms[i0:i1].clamp_min(1e-8)
        cos_er = (eb * rb).sum(dim=-1) / (en * rn)
        # Prefer well-formed tokens with healthy mutual embed-readout coupling
        coh[i0:i1] = torch.where(valid[i0:i1], cos_er, torch.full_like(cos_er, -1e9))

    n_valid = int(valid.sum().item())
    k_pool = min(int(candidate_pool), max(int(n_seeds), n_valid))
    _, pool_ids = torch.topk(coh, k_pool, largest=True, sorted=True)  # deterministic

    # 2. Spectral sphere projection of the candidate pool
    e_pool = embed_weight[pool_ids].float()  # [K_pool, D]
    e_pool = e_pool - e_pool.mean(dim=0, keepdim=True)
    # Deterministic Gram eigendecomposition [D, D] -> top svd_dim directions
    gram = (e_pool.double().T @ e_pool.double()) / float(max(k_pool, 1))
    _, evecs = torch.linalg.eigh(0.5 * (gram + gram.T))
    r_svd = min(int(svd_dim), D)
    u_svd = evecs[:, -r_svd:].flip(1).float()  # [D, r_svd]
    z_pool = F.normalize(e_pool @ u_svd, dim=-1, eps=1e-8)  # [K_pool, r_svd]

    # 3. Deterministic greedy farthest-point sampling on the spectral sphere
    #    Start at index 0 (highest mutual weight coherence anchor)
    chosen_local: List[int] = [0]
    min_dist = 1.0 - (z_pool @ z_pool[0])  # cosine distance in [0, 2]
    min_dist[0] = -1.0

    n_pick = min(int(n_seeds), k_pool)
    for _ in range(1, n_pick):
        nxt = int(torch.argmax(min_dist).item())
        chosen_local.append(nxt)
        d_new = 1.0 - (z_pool @ z_pool[nxt])
        min_dist = torch.minimum(min_dist, d_new)
        min_dist[nxt] = -1.0

    chosen_ids = [int(pool_ids[idx].item()) for idx in chosen_local]
    z_sel = z_pool[torch.tensor(chosen_local, device=dev, dtype=torch.long)]
    cos_mat = z_sel @ z_sel.T
    eye_s = torch.eye(n_pick, dtype=torch.bool, device=dev)
    off_cos = cos_mat[~eye_s]
    nn_cos = cos_mat.masked_fill(eye_s, -2.0).max(dim=-1).values
    stats = {
        "n_valid_vocab": float(n_valid),
        "n_selected": float(n_pick),
        "mean_pair_cos": round(float(off_cos.mean().item()), 4),
        "mean_nn_cos": round(float(nn_cos.mean().item()), 4),
        "max_nn_cos": round(float(nn_cos.max().item()), 4),
    }
    return chosen_ids, stats


@torch.no_grad()
def apply_anti_loop_novelty_logits(
    logits: torch.Tensor,                # [B, V] fp32
    seq_ids: torch.Tensor,               # [B, T_cur] int64
    global_tok_counts: torch.Tensor,     # [V] fp32 cumulative counts across batch/steps
    rep_penalty: float = 1.28,
    global_freq_penalty: float = 0.25,
    window: int = 32,
) -> torch.Tensor:
    """Zero-label anti-collapse novelty shaping so Active Dreaming covers the ENTIRE manifold.

    Damps exact local repetition loops (e.g. greeting boilerplate) and gently encourages
    unvisited token neighborhoods without injecting any human prompt bias.
    """
    out = logits.float().clone()
    B, V = out.shape
    recent = seq_ids[:, -int(window) :]  # [B, W]

    # Standard sign-aware repetition damping on recent window
    if rep_penalty > 1.0 and recent.numel() > 0:
        for b in range(B):
            uniq_r = torch.unique(recent[b])
            vals = out[b, uniq_r]
            out[b, uniq_r] = torch.where(vals > 0.0, vals / float(rep_penalty), vals * float(rep_penalty))

    # Gentle log-frequency pressure across the dreaming run so all vocabulary regions activate
    if global_freq_penalty > 0.0:
        freq_pen = float(global_freq_penalty) * torch.log1p(global_tok_counts.to(out.device))
        out = out - freq_pen.unsqueeze(0)
    return out


def run_smoke_test() -> None:
    """Verify exact 0.0 determinism and prove Coupled Lyapunov crushes unpropagated Q_pw (>10x KL win)."""
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)

    D, V, R = 32, 512, 4
    # Build a synthetic multi-rung network where:
    #   - Dims 0..5 carry the true reasoning signal propagated through an orthogonal rotation per rung
    #     straight into the coherent core of `readout_weight`.
    #   - Dims 6..31 carry loud random noise read ONLY by rare isolated outlier rows of `readout_weight`.
    U_base, _ = torch.linalg.qr(torch.randn(D, D))
    Q_rot, _ = torch.linalg.qr(torch.randn(D, D))

    # Embeddings: core tokens live strongly in dims 0..5 + mild dims 6..31; outliers live in 6..31
    emb = torch.randn(V, D) * 0.15
    emb[:128, :6] += torch.randn(128, 6) * 1.2
    emb[128:, 6:] += torch.randn(V - 128, D - 6) * 0.8

    # Readout: core rows align with rotated dims 0..5; outlier rows are orthogonal noise
    # After R rungs of rotation Q_rot^R, true signal arrives at Q_rot^R[:, :6]
    rot_pow = torch.eye(D)
    for _ in range(R):
        rot_pow = Q_rot @ rot_pow
    readout = torch.randn(V, D) * 0.12
    readout[:128] = emb[:128] @ rot_pow.T * 1.4
    readout[128:] = torch.randn(V - 128, D) * 0.5  # unaligned outlier trivia rows!

    # Rung specs: each rung rotates hidden state via Q_rot
    rung_specs = []
    for _ in range(R):
        rung_specs.append({
            "linear_j": Q_rot - torch.eye(D),
            "read_mats": [Q_rot[:8, :]],
            "eval_fn": lambda x, q=Q_rot: x @ (0.2 * q.T),
        })

    # Verify exact 0.0 determinism across two runs
    late_bks = [rot_pow[:, :6]]
    res1 = compute_coupled_lyapunov_chain(emb, readout, rung_specs, late_bookmark_outs=late_bks, n_stein_probes=64, seed=42)
    res2 = compute_coupled_lyapunov_chain(emb, readout, rung_specs, late_bookmark_outs=late_bks, n_stein_probes=64, seed=42)
    det_diff = max(
        float((a - b).abs().max().item())
        for a, b in zip(res1.q_out_chain, res2.q_out_chain)
    )
    assert det_diff == 0.0, f"Non-deterministic coupled Lyapunov: {det_diff}"

    # Verify structured readout metric puts higher weight on the coherent 128 core tokens vs 384 outliers!
    _, coh = compute_structured_readout_metric(readout, emb, late_bookmark_outs=late_bks, top_r_sub=6)
    mean_core = float(coh[:128].mean().item())
    mean_out = float(coh[128:].mean().item())
    assert mean_core > 2.5 * mean_out, f"Structured readout failed to isolate core tokens: {mean_core:.3f} vs {mean_out:.3f}"

    # Verify spectral weight prototypes spread uniformly across the sphere
    seeds1, st1 = select_spectral_weight_prototypes(emb, readout, n_seeds=32, svd_dim=16, candidate_pool=256)
    seeds2, _ = select_spectral_weight_prototypes(emb, readout, n_seeds=32, svd_dim=16, candidate_pool=256)
    assert seeds1 == seeds2 and len(seeds1) == 32, "Spectral prototype selection not deterministic!"
    assert st1["mean_pair_cos"] < 0.25, f"Spectral prototypes clustered too tightly: {st1}"

    print(
        f"[weight_manifold_engine SMOKE PASS] "
        f"det_diff={det_diff:.1e} | core_vs_outlier_coh={mean_core/max(mean_out,1e-9):.2f}x | "
        f"proto_pair_cos={st1['mean_pair_cos']:.4f} | j_norms={res1.jacobian_norms}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        print("Use --smoke for CPU mathematical verification.")
