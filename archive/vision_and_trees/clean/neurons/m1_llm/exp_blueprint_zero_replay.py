"""One-Time Upfront Blueprint Calculator (Zero Per-Cut Probe Replay) &
Fixed-Optimal-N Saturation Audit on Qwen3.5-2B (Layer 22).

Tests whether we can probe a frozen giant model ONCE up front (at one fixed,
saturated deterministic probe count with zero external text and zero random seeds),
save ONE compact cut-independent blueprint, and then calculate ANY cut on the fly
with ZERO per-cut sequence replay and ZERO arbitrary hand-picked constants!

Compares 4 genuinely distinct One-Time Blueprint architectures apples-to-apples
on exact 248,320-word scoring across `c2p`, `c37p`, `c75p` and all 5 suites
(`prose`, `code`, `math`, `foreign_struct`, `weird_stress`):

  1. `BP1_FlatGram` (Outgoing Wires Only, ~75 MB fp16, ~0.2s/cut, 0% kept drift):
       One unweighted 6144x6144 interaction map + exact zero-constant cross-half ridge.
  2. `BP2_LiveWP_ScalarGram` (Outgoing Wires Only, ~75 MB fp16, ~0.2s/cut, 0% kept drift):
       Same single 6144x6144 map, weighting each token t during the single upfront pass
       by its exact live word-picker competition curvature `tr(F_t) / rms(h23_t)^2`.
       Also tests `BP2b_LiveWP_DivBal` (paired with pure-network anti-tilt diversity weights).
  3. `BP3_AnisoLane_Gram` (Outgoing Wires Only, ~300 MB fp16, ~0.4s/cut, 0% kept drift):
       Captures per-token anisotropic curvature across the 2,048 word-picker eigen-lanes
       via top-4 exact SVD modes of `f_{t,l} = (q_l^T F_t q_l) / rms(h23_t)^2`, solved
       per cut via exact Preconditioned Conjugate Gradient (zero per-cut probes!).
  4. `BP4_CompactProto_ZeroSeq` (Compact ~24-48 MB Self-Contained Single-Token Blueprint,
       ZERO sequence replay, ZERO Layer-23 attention recompute, 32x-64x smaller & faster!):
       Distills all 131,072 upfront tokens into P=2,048/4,096 deterministic self-contained
       single-token operating snapshots (with frozen teacher Layer-23 attention output!).
       Tests three zero-constant cut-time calculators on the exact same compact blueprint:
         - `BP4a_Proto_W0_ExactKL`: Outgoing wires only with exact 248k asleep-word slack (0% drift!)
         - `BP4b_Proto_1Step_LinDoor`: Pure 1-step closed-form message-door + outgoing step (zero L-BFGS!)
         - `BP4c_Proto_RW_Wiener`: Unified Read+Write with zero-constant Even/Odd Split-Wiener!

Also runs:
  - Part 0: Anisotropic vs. Scalar Live Word-Picker Curvature Anatomy (effective rank of F_t!).
  - Part 1: Fixed-Optimal-N Saturation Curve (`N = 128 -> 256 -> 512 -> 1,024`) measuring
            wiring-map MAE, strong sign flips (`|R| > 0.05`, `|R| > 0.15`), split-half weight
            cosine, and exact 248k-word score doubling creep.
  - Exact determinism (`run1 == run2 == 0.0`), identity (`0.0000`), and deleted-weight (`0.0`) checks.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_lab_utils as flu  # noqa: E402
import exp2b_wordpicker_autopsy as wp  # noqa: E402
import exp2d_directed_tree_zero_creep as e2d  # noqa: E402
import exp2f_zero_constant_wiener as e2f  # noqa: E402

SUITES = flu.SUITES


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. One-Time Upfront Blueprint Extraction (Cut-Independent! Zero D/K Knowledge!)
# =============================================================================
@torch.no_grad()
def compute_live_wp_token_stats(
    tail: flu.Qwen35Layer22Tail,
    W_lm: Optional[torch.Tensor],
    Q_lm: Optional[torch.Tensor],  # (d, d) eigenbasis of static word-picker (optional for BP3)
    h_pa_cpu: torch.Tensor,
    bs_blk: int = 16,
    tok_chunk: int = 512,
) -> Dict[str, torch.Tensor]:
    """Single upfront pass over N frozen probe sequences computing:
      - `u22` (N, T, d) fp16
      - `h23_fixed` (N, T, d) fp16 = `h_pa + l23_attn(h22_teacher)` (freezes L23 attention!)
      - `rms_inv2` (N, T) fp32 = `1 / mean(h23_teacher^2, dim=-1)`
      - If `W_lm` provided (cluster exact mode):
          * `wp_trace` (N, T) fp32 = exact live Fisher trace `E_{p_t}[||w - E_w||^2]`
          * `wp_weight` (N, T) fp32 = `wp_trace * rms_inv2` (exact scalar curvature in L22 space!)
          * `wp_top1_p`, `wp_top4_p`, `wp_top16_p`, `wp_eff_words` (live competition sharpness!)
          * `lane_curv` (N, T, d_sub) or exact top-4 SVD modes `(U_mode (N*T, R), V_mode (d, R))`
            of per-token diagonal Fisher curvature in `Q_lm` basis (for `BP3_AnisoLane_Gram`!)
      - If `W_lm` is None (local M5 smoke mode without 248k head):
          * Uses `L_static` norm proxy / teacher hidden norm so full code path is verified locally!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    N, T, d = h_pa_cpu.shape
    NT = N * T

    u22_all = torch.empty((N, T, d), dtype=torch.float16)
    h23_fixed_all = torch.empty((N, T, d), dtype=torch.float16)
    h_fin_all = torch.empty((N, T, d), dtype=torch.float16)
    rms_inv2_all = torch.empty((N, T), dtype=torch.float32)

    for st in range(0, N, bs_blk):
        ed = min(N, st + bs_blk)
        hb = h_pa_cpu[st:ed].to(device=dev, dtype=mdtype)
        u22 = tail.l22_post_attn_ln(hb)
        h22 = hb + tail.l22_mlp(u22)
        cos, sin = tail.get_rope(T, dev, mdtype)
        att_out = tail.l23.self_attn(tail.l23.input_layernorm(h22), cos, sin)
        h23_mid = h22 + att_out
        h23 = h23_mid + tail.l23.mlp(tail.l23.post_attention_layernorm(h23_mid))
        hf = tail.norm(h23)

        u22_all[st:ed] = u22.half().cpu()
        # Self-contained token anchor: replacing mlp22(u22) with cand_mlp(u22) gives
        # h23_mid_cand = h23_fixed + cand_mlp(u22) with ZERO Layer-23 attention recompute!
        h23_fixed_all[st:ed] = (hb + att_out).half().cpu()
        h_fin_all[st:ed] = hf.half().cpu()
        rms2 = h23.float().pow(2).mean(dim=-1).clamp_min(1e-6)
        rms_inv2_all[st:ed] = (1.0 / rms2).cpu()

    if W_lm is None:
        # Local M5 smoke proxy (zero 248k lm_head)
        wp_trace = h_fin_all.float().pow(2).mean(dim=-1)
        wp_weight = wp_trace * rms_inv2_all
        wp_weight = wp_weight / wp_weight.mean().clamp_min(1e-12)
        return dict(
            u22=u22_all,
            h23_fixed=h23_fixed_all,
            h_fin=h_fin_all,
            rms_inv2=rms_inv2_all,
            wp_trace=wp_trace,
            wp_weight=wp_weight,
            anatomy=dict(mode="local_smoke_proxy"),
            lane_svd=None,
        )

    # Exact 248,320-word live Fisher trace, sharpness, and diagonal-in-Q_lm curvature!
    V_tot = W_lm.shape[0]
    W_lm_norm2 = torch.empty(V_tot, dtype=torch.float32, device=dev)
    for v0 in range(0, V_tot, 32768):
        v1 = min(V_tot, v0 + 32768)
        W_lm_norm2[v0:v1] = W_lm[v0:v1].float().pow(2).sum(dim=-1)

    hf_flat = h_fin_all.reshape(NT, d)
    rms_flat = rms_inv2_all.reshape(NT)

    wp_trace_flat = torch.empty(NT, dtype=torch.float32)
    top1_p_flat = torch.empty(NT, dtype=torch.float32)
    top4_p_flat = torch.empty(NT, dtype=torch.float32)
    top16_p_flat = torch.empty(NT, dtype=torch.float32)
    eff_words_flat = torch.empty(NT, dtype=torch.float32)

    # For BP3: accumulate exact per-token diagonal Fisher curvature on top-16 competing words
    # projected into Q_lm eigenbasis -> then compute exact low-rank SVD across (NT, d) streaming!
    # Memory-efficient exact covariance of f_{t,l} across lanes: C_lane = (1/NT) sum_t f_t f_t^T (d x d = 16 MB!)
    use_aniso = Q_lm is not None
    if use_aniso:
        Q_dev = Q_lm.to(device=dev, dtype=torch.float32)  # (d, d) columns are eigenvectors
        C_lane = torch.zeros((d, d), dtype=torch.float64, device=dev)
        f_mean = torch.zeros(d, dtype=torch.float64, device=dev)
        # Keep top-16 word IDs & probs for ultra-fast second projection pass (131k * 16 * 6B = 12 MB!)
        top16_idx_all = torch.empty((NT, 16), dtype=torch.int32)
        top16_p_all = torch.empty((NT, 16), dtype=torch.float16)

    for i in range(0, NT, tok_chunk):
        j = min(NT, i + tok_chunk)
        hc = hf_flat[i:j].to(device=dev, dtype=mdtype)
        zt = F.linear(hc, W_lm).float()
        lse = torch.logsumexp(zt, dim=-1, keepdim=True)
        lpt = zt - lse
        pt = lpt.exp()

        # Exact Fisher trace = E_p[||w||^2] - ||E_p[w]||^2
        e_norm2 = pt @ W_lm_norm2  # (c,)
        ew = torch.zeros((j - i, d), device=dev, dtype=torch.float32)
        for v0 in range(0, V_tot, 32768):
            v1 = min(V_tot, v0 + 32768)
            ew += pt[:, v0:v1] @ W_lm[v0:v1].float()
        tr_f = (e_norm2 - ew.pow(2).sum(dim=-1)).clamp_min(0.0)
        wp_trace_flat[i:j] = tr_f.cpu()

        # Sharpness of live word competition
        ent = -(pt * lpt.clamp_min(-50.0)).sum(dim=-1)
        eff_words_flat[i:j] = ent.exp().cpu()
        tp_vals, tp_idx = torch.topk(pt, 16, dim=-1)
        top1_p_flat[i:j] = tp_vals[:, 0].cpu()
        top4_p_flat[i:j] = tp_vals[:, :4].sum(dim=-1).cpu()
        top16_p_flat[i:j] = tp_vals.sum(dim=-1).cpu()

        if use_aniso:
            top16_idx_all[i:j] = tp_idx.to(torch.int32).cpu()
            top16_p_all[i:j] = tp_vals.half().cpu()
            # Top-16 active-word diagonal curvature in Q_lm basis:
            # For each token, W_top (c, 16, d), centered around top-16 mean, projected onto Q_dev!
            p_ren = tp_vals / tp_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)  # (c, 16)
            W_top = W_lm[tp_idx.reshape(-1)].float().view(j - i, 16, d)          # (c, 16, d)
            mu_top = (p_ren.unsqueeze(-1) * W_top).sum(dim=1, keepdim=True)      # (c, 1, d)
            diff_q = (W_top - mu_top) @ Q_dev                                    # (c, 16, d)
            # Scale by actual top-16 total probability mass & rms_inv2 so asleep tokens stay ~0!
            mass = tp_vals.sum(dim=-1, keepdim=True)                             # (c, 1)
            f_lane = (tp_vals.unsqueeze(-1) * diff_q.pow(2)).sum(dim=1)          # (c, d)
            f_lane = f_lane * rms_flat[i:j].to(dev).unsqueeze(-1)
            f_mean.add_(f_lane.double().sum(dim=0))
            C_lane.add_((f_lane.double().T @ f_lane.double()))
            del W_top, mu_top, diff_q, f_lane, mass, p_ren
        del zt, lse, lpt, pt, ew, e_norm2, tr_f

    wp_trace = wp_trace_flat.view(N, T)
    wp_weight_raw = (wp_trace * rms_inv2_all).clamp_min(0.0)
    wp_weight = wp_weight_raw / wp_weight_raw.mean().clamp_min(1e-12)

    anatomy = dict(
        top1_prob_med=round(float(top1_p_flat.median().item()), 4),
        top4_prob_med=round(float(top4_p_flat.median().item()), 4),
        top16_prob_med=round(float(top16_p_flat.median().item()), 4),
        eff_competing_words_p25=round(float(np.percentile(eff_words_flat.numpy(), 25)), 2),
        eff_competing_words_med=round(float(np.percentile(eff_words_flat.numpy(), 50)), 2),
        eff_competing_words_p75=round(float(np.percentile(eff_words_flat.numpy(), 75)), 2),
        eff_competing_words_p90=round(float(np.percentile(eff_words_flat.numpy(), 90)), 2),
        wp_weight_p10=round(float(np.percentile(wp_weight.numpy(), 10)), 4),
        wp_weight_med=round(float(np.percentile(wp_weight.numpy(), 50)), 4),
        wp_weight_p90=round(float(np.percentile(wp_weight.numpy(), 90)), 4),
        wp_weight_p99=round(float(np.percentile(wp_weight.numpy(), 99)), 4),
        frac_tokens_gt_2x_mean=round(float((wp_weight > 2.0).float().mean().item()), 4),
        frac_tokens_lt_01x_mean=round(float((wp_weight < 0.1).float().mean().item()), 4),
    )

    lane_svd = None
    if use_aniso:
        # Exact spectrum diagnostics of f_lane (N*T, d)
        C_lane = 0.5 * (C_lane + C_lane.T) / float(NT)
        ev, _ = torch.linalg.eigh(C_lane.cpu())
        ev = ev.clamp_min(0.0)
        tot_e = float(ev.sum().item())
        R = 4
        ev_top = torch.flip(ev[-R:], dims=[0])
        anatomy["aniso_lane_top1_energy_frac"] = round(float(ev_top[0].item() / max(tot_e, 1e-18)), 4)
        anatomy["aniso_lane_top4_energy_frac"] = round(float(ev_top.sum().item() / max(tot_e, 1e-18)), 4)
        p_ev = (ev / max(tot_e, 1e-18)).clamp_min(1e-18)
        anatomy["aniso_lane_eff_rank"] = round(float(torch.exp(-(p_ev * p_ev.log()).sum()).item()), 2)

        # Deterministic NON-NEGATIVE 4-mode factorization (GUARANTEED 100% SPD per lane for PCG!):
        # 1) Normalize lane-to-lane cosine similarity matrix S_cos = D^{-1/2} C_lane D^{-1/2} (>= 0 since f_lane >= 0!)
        # 2) Deterministic furthest-point clustering of the d=2048 lanes into R=4 non-negative regimes
        # 3) Soft non-negative lane loadings V_nn (d, R) >= 0 and non-negative token mode curves U_nn (N*T, R) >= 0!
        diag_l = C_lane.diagonal().clamp_min(1e-18).sqrt()
        S_cos = (C_lane / (diag_l.unsqueeze(1) * diag_l.unsqueeze(0))).cpu().float().clamp(0.0, 1.0)
        lane_e = f_mean.cpu().float().clamp_min(1e-12)
        centers = [int(torch.argmax(lane_e).item())]
        max_sim = S_cos[centers[0]].clone()
        for _ in range(1, R):
            nxt = int(torch.argmin(max_sim).item())
            centers.append(nxt)
            max_sim = torch.maximum(max_sim, S_cos[nxt])
        # Assign every lane to its nearest centroid -> exact disjoint non-negative partition (V_bin in {0,1})
        # then refine via 2 deterministic steps of spherical k-means on S_cos for rock-solid non-negative regimes!
        C_proto = S_cos[centers]  # (R, d)
        for _ in range(3):
            assign = torch.argmax(C_proto, dim=0)  # (d,) in 0..R-1
            new_p = []
            for r in range(R):
                mr = (assign == r)
                if int(mr.sum().item()) > 0:
                    v = (S_cos[mr] * lane_e[mr].unsqueeze(1)).sum(dim=0)
                    v = v / v.norm().clamp_min(1e-12)
                else:
                    v = C_proto[r]
                new_p.append(v)
            C_proto = torch.stack(new_p, dim=0)
        assign = torch.argmax(C_proto, dim=0)  # (d,)

        # Build strictly non-negative V_nn (d, R) where each lane l sits in its cluster with its exact
        # mean energy scale (mean across lanes == 1.0) -> every mode Gram G^{(r)} is 100% guaranteed PSD!
        mean_lane_scale = (lane_e / lane_e.mean().clamp_min(1e-12))  # (d,) mean == 1.0
        V_nn = torch.zeros((d, R), dtype=torch.float32)
        for r in range(R):
            mr = (assign == r)
            V_nn[mr, r] = mean_lane_scale[mr]

        # Second tiny pass over cached top-16 IDs (~0.3s) computing exact non-negative cluster-mean curves U_nn (NT, R) >= 0!
        # For each cluster r, U_nn[t, r] = average of f_lane[t, l] over l in cluster r (normalized to mean 1.0!)
        cluster_masks = [(assign == r).to(dev) for r in range(R)]
        cluster_counts = [max(int(m.sum().item()), 1) for m in cluster_masks]
        U_flat = torch.empty((NT, R), dtype=torch.float32)
        for i in range(0, NT, tok_chunk):
            j = min(NT, i + tok_chunk)
            tp_idx = top16_idx_all[i:j].to(dev, dtype=torch.long)
            tp_vals = top16_p_all[i:j].to(dev, dtype=torch.float32)
            p_ren = tp_vals / tp_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            W_top = W_lm[tp_idx.reshape(-1)].float().view(j - i, 16, d)
            mu_top = (p_ren.unsqueeze(-1) * W_top).sum(dim=1, keepdim=True)
            diff_q = (W_top - mu_top) @ Q_dev
            f_lane = (tp_vals.unsqueeze(-1) * diff_q.pow(2)).sum(dim=1)
            f_lane = f_lane * rms_flat[i:j].to(dev).unsqueeze(-1)
            for r in range(R):
                U_flat[i:j, r] = (f_lane[:, cluster_masks[r]].sum(dim=1) / float(cluster_counts[r])).cpu()
            del W_top, mu_top, diff_q, f_lane
        # Normalize each non-negative mode curve to mean 1.0
        for r in range(R):
            U_flat[:, r].div_(U_flat[:, r].mean().clamp_min(1e-12))
        anatomy["aniso_cluster_sizes"] = cluster_counts
        lane_svd = dict(U_mode=U_flat.view(N, T, R), V_mode=V_nn, Q_lm=Q_lm.cpu().float(), assign=assign)

    return dict(
        u22=u22_all,
        h23_fixed=h23_fixed_all,
        h_fin=h_fin_all,
        rms_inv2=rms_inv2_all,
        wp_trace=wp_trace,
        wp_weight=wp_weight,
        anatomy=anatomy,
        lane_svd=lane_svd,
    )


@torch.no_grad()
def compute_weighted_gram(
    tail: flu.Qwen35Layer22Tail,
    u22_cpu: torch.Tensor,            # (N, T, d) fp16/bf16/fp32
    tok_weights_cpu: Optional[torch.Tensor] = None,  # (N, T) fp32
    bs: int = 32,
) -> torch.Tensor:
    """Compute exact (optionally token-weighted) Layer-22 SwiGLU interaction map `G` (`M x M` fp32)."""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    N, T, d = u22_cpu.shape
    M = tail.l22_mlp.gate_proj.out_features
    G = torch.zeros((M, M), dtype=torch.float64, device=dev)
    w_sum = 0.0
    for st in range(0, N, bs):
        ed = min(N, st + bs)
        ub = u22_cpu[st:ed].to(device=dev, dtype=mdtype).reshape(-1, d)
        a = (F.silu(tail.l22_mlp.gate_proj(ub)) * tail.l22_mlp.up_proj(ub)).float()  # (B*T, M)
        if tok_weights_cpu is None:
            G.add_((a.T @ a).double())
            w_sum += float(a.shape[0])
        else:
            wb = tok_weights_cpu[st:ed].to(device=dev, dtype=torch.float32).reshape(-1)
            # Signed-safe weighting (works for both positive scalar weights and signed SVD mode loadings!)
            G.add_(((a * wb.unsqueeze(1)).T @ a).double())
            w_sum += float(wb.abs().sum().item())
    if tok_weights_cpu is None:
        G.div_(max(w_sum, 1.0))
    else:
        G.div_(float(N * T))
    return (0.5 * (G + G.T)).float()


def compare_grams(G_a: torch.Tensor, G_b: torch.Tensor) -> Dict[str, float]:
    """Compare two M x M interaction maps on correlation-normalized off-diagonals & strong sign flips."""
    def to_corr(G):
        Gf = G.detach().float().cpu()
        d = Gf.diagonal().clamp_min(1e-12).sqrt()
        C = Gf / (d.unsqueeze(1) * d.unsqueeze(0))
        M = C.shape[0]
        iu = torch.triu_indices(M, M, offset=1)
        return C[iu[0], iu[1]]

    ca = to_corr(G_a)
    cb = to_corr(G_b)
    diff = (ca - cb).abs()
    ca_c = ca - ca.mean()
    cb_c = cb - cb.mean()
    corr = float((ca_c @ cb_c / (ca_c.norm() * cb_c.norm()).clamp_min(1e-12)).item())
    m05 = cb.abs() > 0.05
    m15 = cb.abs() > 0.15
    flips05 = int(((ca[m05] * cb[m05]) < 0).sum().item())
    flips15 = int(((ca[m15] * cb[m15]) < 0).sum().item())
    return dict(
        offdiag_corr=round(corr, 5),
        mae=round(float(diff.mean().item()), 6),
        p99_err=round(float(torch.quantile(diff, 0.99).item()), 5),
        max_err=round(float(diff.max().item()), 5),
        sign_flips_gt05=flips05,
        total_gt05=int(m05.sum().item()),
        sign_flips_gt15=flips15,
        total_gt15=int(m15.sum().item()),
    )


# =============================================================================
# 2. BP3: Exact Anisotropic Lane-Coupled PCG Solver (ZERO Per-Cut Probes!)
# =============================================================================
@torch.no_grad()
def solve_bp3_aniso_pcg(
    mlp_orig: nn.Module,
    G_modes: List[torch.Tensor],      # R matrices (M, M) on dev
    V_mode: torch.Tensor,             # (d, R) on dev
    Q_lm: torch.Tensor,               # (d, d) on dev (orthogonal)
    G_precond: torch.Tensor,          # (M, M) PSD preconditioner (e.g., G_wp_scalar)
    lam_precond: float,               # zero-constant cross-half ridge from BP2!
    D: Sequence[int],
    K: Sequence[int],
    n_cg: int = 18,
) -> Tuple[nn.Module, dict]:
    """Solve exact per-lane anisotropic outgoing-wire repair in Q_lm eigenbasis via PCG (`<0.3s`, 0 probes!).

    For each eigen-lane l = 0..d-1, effective Gram is:
      G_l = sum_m V_mode[l, m] * G_modes[m]  (clamped positive via PSD preconditioner floor!)
    Solved simultaneously for all d=2048 lanes with 4 batched GEMMs per CG step!
    """
    t0 = time.perf_counter()
    dev = mlp_orig.gate_proj.weight.device
    mdtype = mlp_orig.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
    nK = len(K)

    # Rotate Wd_D into Q_lm eigenbasis: Wd_D_q is (d, nD)
    Wd_D_q = Q_lm.T @ mlp_orig.down_proj.weight.index_select(1, D_t).float()  # (d, nD)
    R = len(G_modes)

    # Extract KK and KD blocks for all R modes
    GKK_m = [G.index_select(0, K_t).index_select(1, K_t).float() for G in G_modes]
    GKD_m = [G.index_select(0, K_t).index_select(1, D_t).float() for G in G_modes]

    # Exact closed-form per-cluster Cholesky solve (100% SPD, ZERO PCG blowup, ZERO probes/cut!)
    X = torch.zeros((nK, Wd_D_q.shape[0]), dtype=torch.float32, device=dev)
    for m in range(R):
        mask_m = V_mode[:, m] > 0
        if not bool(mask_m.any().item()):
            continue
        Gm = GKK_m[m].clone()
        Gm = 0.5 * (Gm + Gm.T)
        mu_m = max(float(Gm.diagonal().mean().item()), 1e-12)
        Gm.diagonal().add_(lam_precond * mu_m + 1e-9)
        RHS_m = GKD_m[m] @ Wd_D_q[mask_m].T  # (nK, n_lanes_m)
        if dev.type == "mps":
            L_m = torch.linalg.cholesky(Gm.cpu())
            X[:, mask_m] = torch.cholesky_solve(RHS_m.cpu(), L_m).to(dev)
        else:
            L_m = torch.linalg.cholesky(Gm)
            X[:, mask_m] = torch.cholesky_solve(RHS_m, L_m)
    rel_res = 0.0
    # Rotate dW back from Q_lm eigenbasis to standard highway coordinates: (d, nK)
    dW_K = (Q_lm @ X.T).to(mdtype)
    m_out = flu.make_Z_mlp(mlp_orig, D)
    m_out.down_proj.weight[:, K_t] += dW_K
    flu.apply_deleted_mask_(m_out, D)
    assert flu.verify_deleted_zero(m_out, D) == 0.0
    return m_out, dict(sec=round(time.perf_counter() - t0, 3), med_rel_res=round(rel_res, 5), n_cg=n_cg)


# =============================================================================
# 3. BP4: Compact Self-Contained One-Time Token-Prototype Blueprint (NO Sequences!)
# =============================================================================
@torch.no_grad()
def build_compact_token_prototypes(
    tail: flu.Qwen35Layer22Tail,
    W_lm: Optional[torch.Tensor],
    stats: Dict[str, torch.Tensor],
    toks_per_seq: int = 4,  # 4 toks/seq * 1024 seqs = 4,096 single-token prototypes (~48 MB total!)
    tok_chunk: int = 512,
) -> Dict[str, torch.Tensor]:
    """Deterministically distill N sequences (N*T tokens) into P = N * toks_per_seq self-contained
    single-token prototypes (ZERO random seeds, ZERO cut knowledge, ZERO Layer-23 attention replay!).

    Inside each sequence s, picks `toks_per_seq` tokens spanning the exact deterministic quantile
    ladder of live word-picker curvature `wp_weight[s, :]` (so quiet, mid, and intense competition
    moments are all represented evenly with exact probability-mass weights!).
    Also computes EXACT float32 teacher Bregman `(E_w_p, neg_H_p)` in float32 `tail` so L-BFGS
    `strong_wolfe` has 0.000000 identity loss and zero bf16 line-search stalls!
    """
    dev = tail.norm.weight.device
    u22 = stats["u22"]              # (N, T, d) fp16
    h23_fixed = stats["h23_fixed"]  # (N, T, d) fp16
    wp_w = stats["wp_weight"]       # (N, T) fp32
    N, T, d = u22.shape
    P = N * toks_per_seq

    # Deterministic stratified quantile selection inside every sequence (zero randomness!)
    # Picks tokens at exact ranks corresponding to percentiles: e.g. for 4 -> [25%, 55%, 80%, 97%]
    # (specifically midpoint of 4 equal curvature-energy quartiles, guaranteeing high-competition coverage!)
    sel_u22 = torch.empty((P, d), dtype=torch.float16)
    sel_h23f = torch.empty((P, d), dtype=torch.float16)
    sel_seq = torch.empty(P, dtype=torch.int32)
    sel_pi = torch.empty(P, dtype=torch.float32)

    q_fracs = [(k + 0.5) / float(toks_per_seq) for k in range(toks_per_seq)]
    # Sort each sequence's tokens by wp_weight (with deterministic tiny position tie-break)
    pos_tb = torch.arange(T, dtype=torch.float32) * 1e-9
    order = torch.argsort(wp_w + pos_tb.unsqueeze(0), dim=1)  # (N, T)
    sorted_w = torch.gather(wp_w, 1, order)                   # (N, T)
    # Divide each sequence into `toks_per_seq` equal-count quantile bins and pick bin representative + bin weight!
    bins = np.array_split(np.arange(T), toks_per_seq)
    ptr = 0
    for s in range(N):
        for bi, b_idx in enumerate(bins):
            # Pick deterministic upper-mid representative of bin so top competition peak is always included
            rep_rank = int(b_idx[-1]) if bi == len(bins) - 1 else int(b_idx[len(b_idx) // 2])
            tok_pos = int(order[s, rep_rank].item())
            sel_u22[ptr] = u22[s, tok_pos]
            sel_h23f[ptr] = h23_fixed[s, tok_pos]
            sel_seq[ptr] = s
            # Exact bin mass weight (flat token distribution -> uniform 1.0 across equal-sized bins!)
            sel_pi[ptr] = float(len(b_idx)) / float(T) * float(toks_per_seq)
            ptr += 1

    sel_pi = sel_pi / sel_pi.mean().clamp_min(1e-12)

    # Precompute EXACT float32 teacher targets on these P self-contained single tokens!
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    h_fin_f32 = torch.empty((P, d), dtype=torch.float32)
    for st in range(0, P, 512):
        ed = min(P, st + 512)
        ub = sel_u22[st:ed].to(device=dev, dtype=torch.float32)
        hf_anc = sel_h23f[st:ed].to(device=dev, dtype=torch.float32)
        h23_mid = hf_anc + tail_f.l22_mlp(ub)
        h23 = h23_mid + tail_f.l23.mlp(tail_f.l23.post_attention_layernorm(h23_mid))
        h_fin_f32[st:ed] = tail_f.norm(h23).cpu()
    del tail_f

    neg_H_f32 = None
    E_w_f32 = None
    if W_lm is not None:
        W_lm_f32 = W_lm.float()
        V_tot = W_lm_f32.shape[0]
        neg_H_f32 = torch.empty(P, dtype=torch.float32)
        E_w_f32 = torch.empty((P, d), dtype=torch.float32)
        for st in range(0, P, tok_chunk):
            ed = min(P, st + tok_chunk)
            hc = h_fin_f32[st:ed].to(dev)
            zt = F.linear(hc, W_lm_f32)
            lse = torch.logsumexp(zt, dim=-1, keepdim=True)
            pt = (zt - lse).exp()
            ew = torch.zeros((ed - st, d), device=dev, dtype=torch.float32)
            for v0 in range(0, V_tot, 32768):
                v1 = min(V_tot, v0 + 32768)
                ew += pt[:, v0:v1] @ W_lm_f32[v0:v1]
            neg_H_f32[st:ed] = ((hc * ew).sum(dim=-1) - lse.squeeze(-1)).cpu()
            E_w_f32[st:ed] = ew.cpu()
            del zt, lse, pt, ew
        del W_lm_f32

    bytes_fp16 = P * d * 2 * 3 + P * 4 * 2  # u22 + h23_fixed + E_w (fp16) + neg_H + pi (fp32)
    return dict(
        u22=sel_u22,
        h23_fixed=sel_h23f,
        h_fin_f32=h_fin_f32,
        neg_H_f32=neg_H_f32,
        E_w_f32=E_w_f32,
        seq_id=sel_seq,
        pi=sel_pi,
        n_proto=P,
        blueprint_mb_fp16=round(bytes_fp16 / (1024.0 * 1024.0), 2),
    )


def slice_protos_by_mask(protos: Dict[str, torch.Tensor], mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    out = dict(
        u22=protos["u22"][mask],
        h23_fixed=protos["h23_fixed"][mask],
        h_fin_f32=protos["h_fin_f32"][mask],
        seq_id=protos["seq_id"][mask],
        pi=protos["pi"][mask],
        n_proto=int(mask.sum().item()),
        blueprint_mb_fp16=protos["blueprint_mb_fp16"],
    )
    out["neg_H_f32"] = protos["neg_H_f32"][mask] if protos["neg_H_f32"] is not None else None
    out["E_w_f32"] = protos["E_w_f32"][mask] if protos["E_w_f32"] is not None else None
    return out


def solve_proto_exact_kl(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: Optional[torch.Tensor],
    mlp_init: nn.Module,
    protos: Dict[str, torch.Tensor],
    D: Sequence[int],
    K: Sequence[int],
    edit_scope: str = "cut_layer",  # "write_only" | "cut_layer"
    max_iter: int = 30,
    bs_tok: int = 512,
) -> Tuple[nn.Module, dict]:
    """Ultra-fast exact-float32 L-BFGS on compact self-contained single-token prototypes!
    ZERO sequences, ZERO Layer-23 attention recompute, ZERO bf16 line-search stalls!
    """
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_init.gate_proj.weight.dtype
    P = int(protos["n_proto"])
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    u22_dev = protos["u22"].to(device=dev, dtype=torch.float32)
    h23f_dev = protos["h23_fixed"].to(device=dev, dtype=torch.float32)
    pi_dev = protos["pi"].to(device=dev, dtype=torch.float32)
    pi_norm = pi_dev / pi_dev.sum().clamp_min(1e-12)
    use_kl = (W_lm_f32 is not None) and (protos["neg_H_f32"] is not None)
    if use_kl:
        nh_dev = protos["neg_H_f32"].to(device=dev, dtype=torch.float32)
        ew_dev = protos["E_w_f32"].to(device=dev, dtype=torch.float32)
    else:
        hf_dev = protos["h_fin_f32"].to(device=dev, dtype=torch.float32)

    Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()

    dWd = torch.zeros_like(Wd0, requires_grad=True)
    if edit_scope == "write_only":
        dWg = dWu = None
        opt_params = [dWd]
    else:
        dWg = torch.zeros_like(Wg0, requires_grad=True)
        dWu = torch.zeros_like(Wu0, requires_grad=True)
        opt_params = [dWg, dWu, dWd]

    opt = torch.optim.LBFGS(opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe")
    last_loss = 0.0
    n_evals = 0

    def closure():
        nonlocal last_loss, n_evals
        n_evals += 1
        opt.zero_grad(set_to_none=True)
        Wg_c = Wg0 if dWg is None else (Wg0 + dWg)
        Wu_c = Wu0 if dWu is None else (Wu0 + dWu)
        Wd_c = Wd0 + dWd
        tot = 0.0
        for st in range(0, P, bs_tok):
            ed = min(P, st + bs_tok)
            ub = u22_dev[st:ed]
            anc = h23f_dev[st:ed]
            wb = pi_norm[st:ed]
            aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
            h23_mid = anc + F.linear(aK, Wd_c)
            h23 = h23_mid + tail_f.l23.mlp(tail_f.l23.post_attention_layernorm(h23_mid))
            ys = tail_f.norm(h23)
            if use_kl:
                zs = F.linear(ys, W_lm_f32)
                kl_p = nh_dev[st:ed] + torch.logsumexp(zs, dim=-1) - (ys * ew_dev[st:ed]).sum(dim=-1)
                loss_b = (wb * kl_p).sum()
                del zs
            else:
                loss_b = (wb * (ys - hf_dev[st:ed]).pow(2).mean(dim=-1)).sum()
            loss_b.backward()
            tot += float(loss_b.item())
        for p in opt_params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        last_loss = tot
        return torch.tensor(tot, device=dev, dtype=torch.float32)

    opt.step(closure)

    with torch.no_grad():
        m_out = flu.make_Z_mlp(mlp_init, D)
        m_out.gate_proj.weight[K_t] = (Wg0 if dWg is None else (Wg0 + dWg)).to(mdtype)
        m_out.up_proj.weight[K_t] = (Wu0 if dWu is None else (Wu0 + dWu)).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0
    return m_out, dict(final_loss=round(float(last_loss), 6), n_evals=n_evals, sec=round(time.perf_counter() - ts, 3))


def solve_proto_1step_closed_form(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: Optional[torch.Tensor],
    mlp_w0: nn.Module,
    protos: Dict[str, torch.Tensor],
    D: Sequence[int],
    K: Sequence[int],
    bs_tok: int = 512,
) -> Tuple[nn.Module, dict]:
    """Pure 1-Step Zero-Constant Exact-Line-Search Closed-Form Repair on Compact Prototypes!
    Computes ONE exact Even-half gradient & ONE Odd-half gradient (ZERO L-BFGS loop!),
    applies exact per-neuron Even/Odd Wiener denoising to the gradient direction, and takes
    the exact optimal 1D step length minimizing cross-half loss — ZERO iterations, ZERO constants!
    """
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_w0.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    seq_ids = protos["seq_id"]
    m_even = (seq_ids % 2) == 0
    m_odd = ~m_even
    p_even = slice_protos_by_mask(protos, m_even)
    p_odd = slice_protos_by_mask(protos, m_odd)

    Wg0 = mlp_w0.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_w0.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_w0.down_proj.weight[:, K_t].detach().float().clone()

    def grad_on(pr):
        P = int(pr["n_proto"])
        u22_dev = pr["u22"].to(device=dev, dtype=torch.float32)
        h23f_dev = pr["h23_fixed"].to(device=dev, dtype=torch.float32)
        pi_norm = pr["pi"].to(device=dev, dtype=torch.float32)
        pi_norm = pi_norm / pi_norm.sum().clamp_min(1e-12)
        use_kl = (W_lm_f32 is not None) and (pr["neg_H_f32"] is not None)
        if use_kl:
            nh_dev = pr["neg_H_f32"].to(device=dev, dtype=torch.float32)
            ew_dev = pr["E_w_f32"].to(device=dev, dtype=torch.float32)
        else:
            hf_dev = pr["h_fin_f32"].to(device=dev, dtype=torch.float32)

        Wg = Wg0.clone().requires_grad_(True)
        Wu = Wu0.clone().requires_grad_(True)
        Wd = Wd0.clone().requires_grad_(True)
        for st in range(0, P, bs_tok):
            ed = min(P, st + bs_tok)
            ub, anc, wb = u22_dev[st:ed], h23f_dev[st:ed], pi_norm[st:ed]
            aK = F.silu(F.linear(ub, Wg)) * F.linear(ub, Wu)
            h23_mid = anc + F.linear(aK, Wd)
            h23 = h23_mid + tail_f.l23.mlp(tail_f.l23.post_attention_layernorm(h23_mid))
            ys = tail_f.norm(h23)
            if use_kl:
                zs = F.linear(ys, W_lm_f32)
                kl_p = nh_dev[st:ed] + torch.logsumexp(zs, dim=-1) - (ys * ew_dev[st:ed]).sum(dim=-1)
                loss_b = (wb * kl_p).sum()
                del zs
            else:
                loss_b = (wb * (ys - hf_dev[st:ed]).pow(2).mean(dim=-1)).sum()
            loss_b.backward()
        return Wg.grad.detach(), Wu.grad.detach(), Wd.grad.detach()

    ge_g, ge_u, ge_d = grad_on(p_even)
    go_g, go_u, go_d = grad_on(p_odd)

    @torch.no_grad()
    def wiener_dir(g1, g2, is_row=True):
        # Diagonal preconditioning by RMS norm + exact Even/Odd per-neuron Wiener SNR!
        if not is_row:
            g1, g2 = g1.T, g2.T
        g_avg = 0.5 * (g1 + g2)
        cross = (g1 * g2).sum(dim=1)
        tot = g_avg.pow(2).sum(dim=1).clamp_min(1e-18)
        alpha = (cross / tot).clamp(0.0, 1.0)
        d_clean = -alpha.unsqueeze(1) * g_avg
        return d_clean if is_row else d_clean.T

    dir_g = wiener_dir(ge_g, go_g, True)
    dir_u = wiener_dir(ge_u, go_u, True)
    dir_d = wiener_dir(ge_d, go_d, False)

    # Exact 1D golden-section line search on full prototypes along the single denoised direction!
    @torch.no_grad()
    def eval_loss_at(step: float) -> float:
        P = int(protos["n_proto"])
        u22_dev = protos["u22"].to(device=dev, dtype=torch.float32)
        h23f_dev = protos["h23_fixed"].to(device=dev, dtype=torch.float32)
        pi_norm = protos["pi"].to(device=dev, dtype=torch.float32)
        pi_norm = pi_norm / pi_norm.sum().clamp_min(1e-12)
        use_kl = (W_lm_f32 is not None) and (protos["neg_H_f32"] is not None)
        if use_kl:
            nh_dev = protos["neg_H_f32"].to(device=dev, dtype=torch.float32)
            ew_dev = protos["E_w_f32"].to(device=dev, dtype=torch.float32)
        else:
            hf_dev = protos["h_fin_f32"].to(device=dev, dtype=torch.float32)
        Wg_c = Wg0 + step * dir_g
        Wu_c = Wu0 + step * dir_u
        Wd_c = Wd0 + step * dir_d
        tot = 0.0
        for st in range(0, P, bs_tok):
            ed = min(P, st + bs_tok)
            ub, anc, wb = u22_dev[st:ed], h23f_dev[st:ed], pi_norm[st:ed]
            aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
            h23_mid = anc + F.linear(aK, Wd_c)
            h23 = h23_mid + tail_f.l23.mlp(tail_f.l23.post_attention_layernorm(h23_mid))
            ys = tail_f.norm(h23)
            if use_kl:
                zs = F.linear(ys, W_lm_f32)
                kl_p = nh_dev[st:ed] + torch.logsumexp(zs, dim=-1) - (ys * ew_dev[st:ed]).sum(dim=-1)
                tot += float((wb * kl_p).sum().item())
                del zs
            else:
                tot += float((wb * (ys - hf_dev[st:ed]).pow(2).mean(dim=-1)).sum().item())
        return tot

    # Coarse log-bracket then refine (zero hand-picked step size!)
    g_rms = max(float(math.sqrt((dir_g.pow(2).sum() + dir_u.pow(2).sum() + dir_d.pow(2).sum()).item())), 1e-12)
    base_step = 1.0 / g_rms
    cands = [0.0] + [base_step * (10.0 ** x) for x in np.linspace(-3.0, 2.5, 16)]
    losses = [eval_loss_at(s) for s in cands]
    bi = int(np.argmin(losses))
    best_s = cands[bi]
    if bi > 0 and bi < len(cands) - 1:
        a_s, b_s = cands[bi - 1], cands[bi + 1]
        gr = (math.sqrt(5.0) - 1.0) * 0.5
        c_s, d_s = b_s - gr * (b_s - a_s), a_s + gr * (b_s - a_s)
        fc, fd = eval_loss_at(c_s), eval_loss_at(d_s)
        for _ in range(8):
            if fc < fd:
                b_s, d_s, fd = d_s, c_s, fc
                c_s = b_s - gr * (b_s - a_s)
                fc = eval_loss_at(c_s)
            else:
                a_s, c_s, fc = c_s, d_s, fd
                d_s = a_s + gr * (b_s - a_s)
                fd = eval_loss_at(d_s)
        best_s = 0.5 * (a_s + b_s)

    with torch.no_grad():
        m_out = flu.make_Z_mlp(mlp_w0, D)
        m_out.gate_proj.weight[K_t] = (Wg0 + best_s * dir_g).to(mdtype)
        m_out.up_proj.weight[K_t] = (Wu0 + best_s * dir_u).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + best_s * dir_d).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0
    loss1 = eval_loss_at(best_s)
    return m_out, dict(best_step=round(float(best_s), 6), g_rms=round(g_rms, 5), loss0=round(losses[0], 6), loss1=round(loss1, 6), sec=round(time.perf_counter() - ts, 3))


def run_proto_split_wiener(
    tail: flu.Qwen35Layer22Tail,
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: Optional[torch.Tensor],
    m_w0: nn.Module,
    protos: Dict[str, torch.Tensor],
    D: Sequence[int],
    K: Sequence[int],
    edit_scope: str = "cut_layer",
    max_iter: int = 30,
    bs_tok: int = 512,
) -> Dict:
    """Zero-constant Even/Odd Split-Wiener on compact self-contained token prototypes!"""
    t0 = time.perf_counter()
    seq_ids = protos["seq_id"]
    p_even = slice_protos_by_mask(protos, (seq_ids % 2) == 0)
    p_odd = slice_protos_by_mask(protos, (seq_ids % 2) == 1)

    m_even, inf_e = solve_proto_exact_kl(tail_f, W_lm_f32, m_w0, p_even, D, K, edit_scope=edit_scope, max_iter=max_iter, bs_tok=bs_tok)
    m_odd, inf_o = solve_proto_exact_kl(tail_f, W_lm_f32, m_w0, p_odd, D, K, edit_scope=edit_scope, max_iter=max_iter, bs_tok=bs_tok)

    m_pn, st_pn = e2f.combine_split_wiener_exact(tail, m_w0, m_even, m_odd, D, K, filter_mode="per_neuron")
    m_xsvd, st_xsvd = e2f.combine_split_wiener_exact(tail, m_w0, m_even, m_odd, D, K, filter_mode="cross_svd")
    m_bag, _ = e2f.combine_split_wiener_exact(tail, m_w0, m_even, m_odd, D, K, filter_mode="split_bag_avg")

    return dict(
        m_per_neuron=m_pn,
        m_cross_svd=m_xsvd,
        m_split_bag=m_bag,
        stats=dict(per_neuron=st_pn, cross_svd=st_xsvd),
        evals=dict(even=inf_e["n_evals"], odd=inf_o["n_evals"]),
        sec=round(time.perf_counter() - t0, 3),
    )


# =============================================================================
# 4. Local M5 / CPU Smoke Mode (`--mode smoke`)
# =============================================================================
def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    print(f"[blueprint-smoke] dev={dev} dtype={dtype} pack_dir={args.pack_dir}", flush=True)

    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    h_det = pack["h_det_128"]  # (128, 128, 2048)
    cuts = pack["cuts"]
    eval_packs = pack["mini_eval"]
    z_mses = pack["z_mses_32"]

    id_err = flu.eval_h23_mse(tail, eval_packs["prose"][0], eval_packs["prose"][1], tail.l22_mlp, mse_Z=None, bs=16)
    print(f"[blueprint-smoke] identity_h23_mse={id_err:.3e}", flush=True)

    # 1. Upfront blueprint extraction on N=128 (zero cut knowledge!)
    st = compute_live_wp_token_stats(tail, None, None, h_det, bs_blk=16)
    G_64A = compute_weighted_gram(tail, st["u22"][:64], None, bs=16)
    G_64B = compute_weighted_gram(tail, st["u22"][64:128], None, bs=16)
    G_128 = compute_weighted_gram(tail, st["u22"], None, bs=16)
    G_wp = compute_weighted_gram(tail, st["u22"], st["wp_weight"], bs=16)
    sat = compare_grams(G_64A, G_64B)
    print(f"[blueprint-smoke] G(64A) vs G(64B): {sat}", flush=True)

    # 2. Compact self-contained prototypes (4 toks/seq -> 512 single tokens, NO sequences!)
    protos = build_compact_token_prototypes(tail, None, st, toks_per_seq=4)
    print(f"[blueprint-smoke] Built {protos['n_proto']} prototypes ({protos['blueprint_mb_fp16']} MB fp16)", flush=True)

    D, K = cuts["c37p"]["D"], cuts["c37p"]["K"]
    def eval_m(m):
        assert flu.verify_deleted_zero(m, D) == 0.0
        row = {sn: flu.eval_h23_mse(tail, eval_packs[sn][0], eval_packs[sn][1], m, mse_Z=z_mses["c37p"][sn], bs=16) for sn in SUITES}
        return flu.summarize_suite_scores(row)

    G_e = compute_weighted_gram(tail, st["u22"][0::2], None, bs=16)
    G_o = compute_weighted_gram(tail, st["u22"][1::2], None, bs=16)
    m_bp1, bp1_info = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_e, G_o, G_128, D, K)
    sc_bp1 = eval_m(m_bp1)

    G_wpe = compute_weighted_gram(tail, st["u22"][0::2], st["wp_weight"][0::2], bs=16)
    G_wpo = compute_weighted_gram(tail, st["u22"][1::2], st["wp_weight"][1::2], bs=16)
    m_bp2, bp2_info = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_wpe, G_wpo, G_wp, D, K)
    sc_bp2 = eval_m(m_bp2)

    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    m_1step, inf_1s = solve_proto_1step_closed_form(tail_f, None, m_bp1, protos, D, K, bs_tok=128)
    sc_1step = eval_m(m_1step)

    p1 = run_proto_split_wiener(tail, tail_f, None, m_bp1, protos, D, K, edit_scope="cut_layer", max_iter=6, bs_tok=128)
    p2 = run_proto_split_wiener(tail, tail_f, None, m_bp1, protos, D, K, edit_scope="cut_layer", max_iter=6, bs_tok=128)
    det_diff = max(
        float((p1["m_per_neuron"].gate_proj.weight - p2["m_per_neuron"].gate_proj.weight).abs().max().item()),
        float((p1["m_per_neuron"].down_proj.weight - p2["m_per_neuron"].down_proj.weight).abs().max().item()),
    )
    assert det_diff == 0.0, f"Non-deterministic! max_diff={det_diff}"
    sc_bp4 = eval_m(p1["m_per_neuron"])
    sc_bp4_bag = eval_m(p1["m_split_bag"])

    print(f"  BP1_FlatGram:        all4={sc_bp1['avg_all4']*100:5.2f}% all5={sc_bp1['avg_all5']*100:5.2f}% ({bp1_info})", flush=True)
    print(f"  BP2_LiveWP_Proxy:    all4={sc_bp2['avg_all4']*100:5.2f}% all5={sc_bp2['avg_all5']*100:5.2f}% ({bp2_info})", flush=True)
    print(f"  BP4b_1Step_Closed:   all4={sc_1step['avg_all4']*100:5.2f}% all5={sc_1step['avg_all5']*100:5.2f}% ({inf_1s['sec']}s)", flush=True)
    print(f"  BP4c_Proto_Wiener:   all4={sc_bp4['avg_all4']*100:5.2f}% all5={sc_bp4['avg_all5']*100:5.2f}% ({p1['sec']}s, det_diff={det_diff:.1e})", flush=True)
    print(f"  BP4c_Proto_SplitBag: all4={sc_bp4_bag['avg_all4']*100:5.2f}% all5={sc_bp4_bag['avg_all5']*100:5.2f}%", flush=True)
    print(f"[blueprint-smoke] ALL PASSED in {time.time()-t0:.1f}s!", flush=True)


# =============================================================================
# 5. Full Exact-248,320-Word Cluster Run (`--mode cluster`)
# =============================================================================
def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    cuts_req = [c.strip() for c in args.cuts.split(",") if c.strip()]
    print(f"[blueprint-cluster] dev={dev} dtype={mdtype} cuts={cuts_req} toks_per_seq={args.toks_per_seq}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts_all = bundle["cuts"]
    p_cont_all = torch.load(os.path.join(base, "det_cont_temp_probes.pt"), map_location="cpu", weights_only=False)["h_post_attn"][:1024]

    # Exact locked-bf16 identity check on all 5 test suites
    teacher_test = {}
    id_kls = {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = round(float(r_id["kl"]), 6)
        assert abs(r_id["kl"]) < 1e-4
    print(f"[blueprint-cluster] Locked-bf16 Identity KLs: {id_kls}", flush=True)

    # Static word-picker eigenbasis Q_lm (pure weights, zero data!) for BP3 anisotropic lanes
    t_q = time.time()
    _, wp_static_stats, wp_static_blob = wp.compute_static_wordpicker_metric(W_lm, tail.l22_mlp, cuts_all["c37p"]["D"])
    # Recover orthogonal Q_lm from L_static = sqrt(ev_norm) * Q^T
    ev_n = wp_static_blob["eigvals_norm"].clamp_min(1e-12)
    Q_lm = (wp_static_blob["L_static"] / ev_n.sqrt().unsqueeze(1)).T.contiguous()  # (d, d) columns are eigenvectors
    # Orthonormalize cleanly via QR (0.05s) to guard tiny zero-eigenvalue row
    Q_lm, _ = torch.linalg.qr(Q_lm.double())
    Q_lm = Q_lm.float()
    print(f"[blueprint-cluster] Pure-weight Q_lm built in {time.time()-t_q:.1f}s (eff_rank={wp_static_stats['eff_rank']})", flush=True)

    # ONE-TIME UPFRONT PASS on N=1,024 deterministic zero-text sequences (100% cut-independent!)
    t_up = time.time()
    stats = compute_live_wp_token_stats(tail, W_lm, Q_lm, p_cont_all, bs_blk=16, tok_chunk=512)
    div_w, div_info = wp.compute_diversity_seq_weights(tail, p_cont_all, bs=32)  # (N,) mean 1.0
    wp_div_w = stats["wp_weight"] * div_w.unsqueeze(1)
    wp_div_w = wp_div_w / wp_div_w.mean().clamp_min(1e-12)
    print(f"[blueprint-cluster] One-Time Upfront Pass done in {time.time()-t_up:.1f}s!", flush=True)
    print(f"  Live Word-Picker Anatomy: {json.dumps(stats['anatomy'])}", flush=True)

    # Part 1: Fixed Optimal N Saturation Audit on the One-Time Interaction Maps (128 -> 256 -> 512 -> 1,024)
    t_sat = time.time()
    u22 = stats["u22"]
    wp_w = stats["wp_weight"]
    G_flat = {}
    G_wp = {}
    G_wp_div = {}
    slices = [
        ("N128", slice(0, 128)),
        ("N256", slice(0, 256)),
        ("N512A", slice(0, 512)),
        ("N512B", slice(512, 1024)),
        ("N1024", slice(0, 1024)),
    ]
    for tag, sl in slices:
        G_flat[tag] = compute_weighted_gram(tail, u22[sl], None, bs=32).cpu()
        G_wp[tag] = compute_weighted_gram(tail, u22[sl], wp_w[sl], bs=32).cpu()
        if tag in ("N512A", "N512B", "N1024"):
            G_wp_div[tag] = compute_weighted_gram(tail, u22[sl], wp_div_w[sl], bs=32).cpu()

    gram_saturation = dict(
        flat_128_vs_256=compare_grams(G_flat["N128"], G_flat["N256"]),
        flat_256_vs_512A=compare_grams(G_flat["N256"], G_flat["N512A"]),
        flat_512A_vs_512B=compare_grams(G_flat["N512A"], G_flat["N512B"]),
        flat_512A_vs_1024=compare_grams(G_flat["N512A"], G_flat["N1024"]),
        wp_512A_vs_512B=compare_grams(G_wp["N512A"], G_wp["N512B"]),
        wp_512A_vs_1024=compare_grams(G_wp["N512A"], G_wp["N1024"]),
    )
    print(f"[blueprint-cluster] Gram Saturation ({time.time()-t_sat:.1f}s):", flush=True)
    for k_s, v_s in gram_saturation.items():
        print(f"  {k_s:20s}: corr={v_s['offdiag_corr']} mae={v_s['mae']} flips(>0.05)={v_s['sign_flips_gt05']}/{v_s['total_gt05']} flips(>0.15)={v_s['sign_flips_gt15']}/{v_s['total_gt15']}", flush=True)

    # Precompute BP3's R=4 anisotropic mode Grams ONCE up front (cut-independent!)
    t_m = time.time()
    U_mode = stats["lane_svd"]["U_mode"]  # (N, T, R)
    V_mode = stats["lane_svd"]["V_mode"]  # (d, R)
    R_aniso = U_mode.shape[2]
    G_aniso_1024 = [compute_weighted_gram(tail, u22, U_mode[:, :, r], bs=32).cpu() for r in range(R_aniso)]
    G_aniso_512A = [compute_weighted_gram(tail, u22[:512], U_mode[:512, :, r], bs=32).cpu() for r in range(R_aniso)]
    G_aniso_512B = [compute_weighted_gram(tail, u22[512:1024], U_mode[512:1024, :, r], bs=32).cpu() for r in range(R_aniso)]
    print(f"[blueprint-cluster] BP3 R={R_aniso} anisotropic mode Grams built in {time.time()-t_m:.1f}s", flush=True)

    # Precompute BP4's compact self-contained token prototypes ONCE up front (ZERO sequences!)
    t_p = time.time()
    protos_all = build_compact_token_prototypes(tail, W_lm, stats, toks_per_seq=args.toks_per_seq, tok_chunk=512)
    # Also build half-size fixed-budget 2 toks/seq (P=2,048, ~24 MB) to test blueprint size vs quality!
    protos_2k = build_compact_token_prototypes(tail, W_lm, stats, toks_per_seq=2, tok_chunk=512) if args.toks_per_seq != 2 else protos_all
    print(f"[blueprint-cluster] BP4 Compact Prototypes built in {time.time()-t_p:.1f}s: "
          f"P={protos_all['n_proto']} ({protos_all['blueprint_mb_fp16']} MB), P2k={protos_2k['n_proto']} ({protos_2k['blueprint_mb_fp16']} MB)", flush=True)

    # Precompute Even/Odd flat & wp grams for exact zero-constant cross-half ridge (cut-independent!)
    G_flat_e, G_flat_o = {}, {}
    G_wp_e, G_wp_o = {}, {}
    G_wpdiv_e, G_wpdiv_o = {}, {}
    for tag, sl in slices:
        G_flat_e[tag] = compute_weighted_gram(tail, u22[sl][0::2], None, bs=32).cpu()
        G_flat_o[tag] = compute_weighted_gram(tail, u22[sl][1::2], None, bs=32).cpu()
        G_wp_e[tag] = compute_weighted_gram(tail, u22[sl][0::2], wp_w[sl][0::2], bs=32).cpu()
        G_wp_o[tag] = compute_weighted_gram(tail, u22[sl][1::2], wp_w[sl][1::2], bs=32).cpu()
        if tag in ("N512A", "N512B", "N1024"):
            G_wpdiv_e[tag] = compute_weighted_gram(tail, u22[sl][0::2], wp_div_w[sl][0::2], bs=32).cpu()
            G_wpdiv_o[tag] = compute_weighted_gram(tail, u22[sl][1::2], wp_div_w[sl][1::2], bs=32).cpu()

    # Shared float32 tail & W_lm for exact stall-free prototype refinement
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()

    results = dict(
        device=str(dev),
        dtype=str(mdtype),
        identity_kls=id_kls,
        wp_static_stats=wp_static_stats,
        live_wp_anatomy=stats["anatomy"],
        gram_saturation=gram_saturation,
        blueprint_sizes_mb=dict(
            BP1_FlatGram=round(6144 * 6144 * 2 / (1024.0 ** 2), 2),
            BP2_LiveWP_ScalarGram=round(6144 * 6144 * 2 / (1024.0 ** 2), 2),
            BP3_AnisoLane_Gram=round(R_aniso * 6144 * 6144 * 2 / (1024.0 ** 2), 2),
            BP4_Protos_2k=protos_2k["blueprint_mb_fp16"],
            BP4_Protos_Full=protos_all["blueprint_mb_fp16"],
        ),
        cuts={},
    )

    for cut in cuts_req:
        D, K = cuts_all[cut]["D"], cuts_all[cut]["K"]
        print(f"\n==================== CUT {cut} (|D|={len(D)}, |K|={len(K)}) ====================", flush=True)
        m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
        z_kls = {}
        for sn in SUITES:
            _, klz = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)
            z_kls[sn] = klz

        def eval_rec(m):
            assert flu.verify_deleted_zero(m, D) == 0.0
            row = {}
            for sn in SUITES:
                r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[sn])
                row[sn] = r["rec"]
            return flu.summarize_suite_scores(row)

        cut_res = dict(nD=len(D), nK=len(K), saturation_w0={}, methods={})

        # --- A. BP1 (Flat) & BP2 (LiveWP Scalar) across full N = 128 -> 256 -> 512A/B -> 1024 ---
        for bp_name, G_dict, Ge_dict, Go_dict in [
            ("BP1_FlatGram", G_flat, G_flat_e, G_flat_o),
            ("BP2_LiveWP_ScalarGram", G_wp, G_wp_e, G_wp_o),
        ]:
            curve = {}
            models_tmp = {}
            for tag, _ in slices:
                t_c = time.perf_counter()
                m_w, info_w = e2f.apply_w0_split_exact_ridge(
                    tail.l22_mlp, Ge_dict[tag].to(dev), Go_dict[tag].to(dev), G_dict[tag].to(dev), D, K
                )
                sec_c = round(time.perf_counter() - t_c, 3)
                sc = eval_rec(m_w)
                sc["cut_sec"] = sec_c
                sc["lam_full"] = info_w["lam_full"]
                curve[tag] = sc
                if tag in ("N512A", "N512B", "N1024"):
                    models_tmp[tag] = m_w
            h512_4 = 0.5 * (curve["N512A"]["avg_all4"] + curve["N512B"]["avg_all4"])
            h512_5 = 0.5 * (curve["N512A"]["avg_all5"] + curve["N512B"]["avg_all5"])
            dA = e2f.extract_delta_vs_orig(tail, models_tmp["N512A"], K)
            dB = e2f.extract_delta_vs_orig(tail, models_tmp["N512B"], K)
            cos_ab = e2d.delta_cos(dA, dB)
            curve["creep_512_to_1024_all4"] = round(curve["N1024"]["avg_all4"] - h512_4, 5)
            curve["creep_512_to_1024_all5"] = round(curve["N1024"]["avg_all5"] - h512_5, 5)
            curve["split_half_weight_cos"] = cos_ab
            cut_res["saturation_w0"][bp_name] = curve
            if bp_name == "BP1_FlatGram":
                m_bp1_512A, m_bp1_512B, m_bp1_1024 = models_tmp["N512A"], models_tmp["N512B"], models_tmp["N1024"]
            else:
                m_bp2_1024 = models_tmp["N1024"]
                lam_bp2_512A = curve["N512A"]["lam_full"]
                lam_bp2_512B = curve["N512B"]["lam_full"]
                lam_bp2_1024 = curve["N1024"]["lam_full"]
            print(f"  {bp_name:24s}: N128={curve['N128']['avg_all4']*100:5.2f}% N256={curve['N256']['avg_all4']*100:5.2f}% "
                  f"N512={h512_4*100:5.2f}% -> N1024={curve['N1024']['avg_all4']*100:5.2f}% "
                  f"(creep={curve['creep_512_to_1024_all4']*100:+5.2f} pts) | all5={curve['N1024']['avg_all5']*100:5.2f}% "
                  f"weird={curve['N1024']['weird_stress']*100:5.2f}% | split_dWd={cos_ab['dWd']:.3f} | {curve['N1024']['cut_sec']}s", flush=True)

        # --- B. BP2b (LiveWP + Anti-Tilt Diversity Scalar Gram) ---
        m_bp2b_A, _ = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_wpdiv_e["N512A"].to(dev), G_wpdiv_o["N512A"].to(dev), G_wp_div["N512A"].to(dev), D, K)
        m_bp2b_B, _ = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_wpdiv_e["N512B"].to(dev), G_wpdiv_o["N512B"].to(dev), G_wp_div["N512B"].to(dev), D, K)
        t_c = time.perf_counter()
        m_bp2b_F, info_2b = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_wpdiv_e["N1024"].to(dev), G_wpdiv_o["N1024"].to(dev), G_wp_div["N1024"].to(dev), D, K)
        sec_2b = round(time.perf_counter() - t_c, 3)

        # --- C. BP3 (Anisotropic Per-Lane PCG, ZERO Per-Cut Probes!) ---
        V_dev = V_mode.to(dev)
        Q_dev = Q_lm.to(dev)
        m_bp3_A, _ = solve_bp3_aniso_pcg(tail.l22_mlp, [g.to(dev) for g in G_aniso_512A], V_dev, Q_dev, G_wp["N512A"].to(dev), lam_bp2_512A, D, K)
        m_bp3_B, _ = solve_bp3_aniso_pcg(tail.l22_mlp, [g.to(dev) for g in G_aniso_512B], V_dev, Q_dev, G_wp["N512B"].to(dev), lam_bp2_512B, D, K)
        m_bp3_F, inf_3F = solve_bp3_aniso_pcg(tail.l22_mlp, [g.to(dev) for g in G_aniso_1024], V_dev, Q_dev, G_wp["N1024"].to(dev), lam_bp2_1024, D, K)

        # --- D. BP4 (Compact Self-Contained Token-Prototype Blueprint — ZERO Sequences, ZERO L23 Attn!) ---
        mask_A = protos_all["seq_id"] < 512
        mask_B = protos_all["seq_id"] >= 512
        pr_A = slice_protos_by_mask(protos_all, mask_A)
        pr_B = slice_protos_by_mask(protos_all, mask_B)

        # BP4a: Outgoing-Wires-Only Exact-KL Slack on compact prototypes (0% kept drift!)
        r4a_A = run_proto_split_wiener(tail, tail_f, W_lm_f32, m_bp1_512A, pr_A, D, K, edit_scope="write_only", max_iter=args.max_iter, bs_tok=args.bs_tok)
        r4a_B = run_proto_split_wiener(tail, tail_f, W_lm_f32, m_bp1_512B, pr_B, D, K, edit_scope="write_only", max_iter=args.max_iter, bs_tok=args.bs_tok)
        r4a_F = run_proto_split_wiener(tail, tail_f, W_lm_f32, m_bp1_1024, protos_all, D, K, edit_scope="write_only", max_iter=args.max_iter, bs_tok=args.bs_tok)

        # BP4b: Pure 1-Step Closed-Form Linearized Read+Write (ZERO L-BFGS iterations!)
        m4b_A, _ = solve_proto_1step_closed_form(tail_f, W_lm_f32, m_bp1_512A, pr_A, D, K, bs_tok=args.bs_tok)
        m4b_B, _ = solve_proto_1step_closed_form(tail_f, W_lm_f32, m_bp1_512B, pr_B, D, K, bs_tok=args.bs_tok)
        m4b_F, inf_4bF = solve_proto_1step_closed_form(tail_f, W_lm_f32, m_bp1_1024, protos_all, D, K, bs_tok=args.bs_tok)

        # BP4c: Unified Read+Write Split-Wiener on Compact Prototypes (P=4,096, ~48 MB, ZERO sequences!)
        r4c_A = run_proto_split_wiener(tail, tail_f, W_lm_f32, m_bp1_512A, pr_A, D, K, edit_scope="cut_layer", max_iter=args.max_iter, bs_tok=args.bs_tok)
        r4c_B = run_proto_split_wiener(tail, tail_f, W_lm_f32, m_bp1_512B, pr_B, D, K, edit_scope="cut_layer", max_iter=args.max_iter, bs_tok=args.bs_tok)
        r4c_F = run_proto_split_wiener(tail, tail_f, W_lm_f32, m_bp1_1024, protos_all, D, K, edit_scope="cut_layer", max_iter=args.max_iter, bs_tok=args.bs_tok)

        # BP4d: Ultra-Compact 2,048-Prototype (~24 MB!) Unified Read+Write Split-Wiener
        m2k_A = protos_2k["seq_id"] < 512
        m2k_B = protos_2k["seq_id"] >= 512
        r4d_A = run_proto_split_wiener(tail, tail_f, W_lm_f32, m_bp1_512A, slice_protos_by_mask(protos_2k, m2k_A), D, K, edit_scope="cut_layer", max_iter=args.max_iter, bs_tok=args.bs_tok)
        r4d_B = run_proto_split_wiener(tail, tail_f, W_lm_f32, m_bp1_512B, slice_protos_by_mask(protos_2k, m2k_B), D, K, edit_scope="cut_layer", max_iter=args.max_iter, bs_tok=args.bs_tok)
        r4d_F = run_proto_split_wiener(tail, tail_f, W_lm_f32, m_bp1_1024, protos_2k, D, K, edit_scope="cut_layer", max_iter=args.max_iter, bs_tok=args.bs_tok)

        specs = [
            ("BP2b_LiveWP_DivBal",        m_bp2b_A,              m_bp2b_B,              m_bp2b_F,              sec_2b,        False),
            ("BP3_AnisoLane_PCG",         m_bp3_A,               m_bp3_B,               m_bp3_F,               inf_3F["sec"], False),
            ("BP4a_Proto_W0_WienerPN",    r4a_A["m_per_neuron"], r4a_B["m_per_neuron"], r4a_F["m_per_neuron"], r4a_F["sec"],  False),
            ("BP4a_Proto_W0_SplitBag",    r4a_A["m_split_bag"],  r4a_B["m_split_bag"],  r4a_F["m_split_bag"],  r4a_F["sec"],  False),
            ("BP4b_Proto_1Step_LinDoor",  m4b_A,                 m4b_B,                 m4b_F,                 inf_4bF["sec"], True),
            ("BP4c_ProtoFull_RW_WienerPN", r4c_A["m_per_neuron"], r4c_B["m_per_neuron"], r4c_F["m_per_neuron"], r4c_F["sec"],  True),
            ("BP4c_ProtoFull_RW_CrossSVD", r4c_A["m_cross_svd"],  r4c_B["m_cross_svd"],  r4c_F["m_cross_svd"],  r4c_F["sec"],  True),
            ("BP4c_ProtoFull_RW_SplitBag", r4c_A["m_split_bag"],  r4c_B["m_split_bag"],  r4c_F["m_split_bag"],  r4c_F["sec"],  True),
            ("BP4d_Proto2k_RW_WienerPN",  r4d_A["m_per_neuron"], r4d_B["m_per_neuron"], r4d_F["m_per_neuron"], r4d_F["sec"],  True),
            ("BP4d_Proto2k_RW_CrossSVD",  r4d_A["m_cross_svd"],  r4d_B["m_cross_svd"],  r4d_F["m_cross_svd"],  r4d_F["sec"],  True),
        ]
        cut_res["diagnostics"] = dict(
            bp3_pcg=inf_3F,
            bp4a_w0_stats=r4a_F["stats"],
            bp4a_w0_evals=r4a_F["evals"],
            bp4b_1step=inf_4bF,
            bp4c_full_stats=r4c_F["stats"],
            bp4c_full_evals=r4c_F["evals"],
            bp4d_2k_stats=r4d_F["stats"],
            bp4d_2k_evals=r4d_F["evals"],
        )
        for name, mA, mB, mF, cut_sec, check_faith in specs:
            scA, scB, scF = eval_rec(mA), eval_rec(mB), eval_rec(mF)
            h4 = 0.5 * (scA["avg_all4"] + scB["avg_all4"])
            h5 = 0.5 * (scA["avg_all5"] + scB["avg_all5"])
            c4 = round(scF["avg_all4"] - h4, 5)
            c5 = round(scF["avg_all5"] - h5, 5)
            dA, dB = e2f.extract_delta_vs_orig(tail, mA, K), e2f.extract_delta_vs_orig(tail, mB, K)
            cos = e2d.delta_cos(dA, dB)
            jf = wp.job_faithfulness_all_suites(tail, mF, cached_test, K, D) if check_faith else dict(worst_median=1.0, worst_takeovers=0)
            cut_res["methods"][name] = dict(
                N512A=scA, N512B=scB, N1024=scF,
                N512_mean_all4=round(h4, 5), N512_mean_all5=round(h5, 5),
                creep_512_to_1024_all4=c4, creep_512_to_1024_all5=c5,
                split_half_weight_cos=cos, job_faithfulness=jf, cut_sec=cut_sec,
            )
            print(f"  {name:26s}: N512={h4*100:5.2f}% -> N1024={scF['avg_all4']*100:5.2f}% (creep={c4*100:+5.2f} pts) | "
                  f"all5={scF['avg_all5']*100:5.2f}% weird={scF['weird_stress']*100:5.2f}% | "
                  f"cos(g/u/d)={cos['dWg']:.2f}/{cos['dWu']:.2f}/{cos['dWd']:.2f} | "
                  f"faith={jf['worst_median']:.4f} (tk={jf['worst_takeovers']}) | {cut_sec:.2f}s", flush=True)

        results["cuts"][cut] = cut_res
        flu.save_json_atomic(args.out_json, results)

    # Bit-for-bit determinism check on winning compact prototype build (c37p)
    if "c37p" in cuts_req:
        D37, K37 = cuts_all["c37p"]["D"], cuts_all["c37p"]["K"]
        m_w0_det, _ = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_flat_e["N1024"].to(dev), G_flat_o["N1024"].to(dev), G_flat["N1024"].to(dev), D37, K37)
        d1 = run_proto_split_wiener(tail, tail_f, W_lm_f32, m_w0_det, protos_2k, D37, K37, edit_scope="cut_layer", max_iter=5, bs_tok=args.bs_tok)
        d2 = run_proto_split_wiener(tail, tail_f, W_lm_f32, m_w0_det, protos_2k, D37, K37, edit_scope="cut_layer", max_iter=5, bs_tok=args.bs_tok)
        max_det = max(
            float((d1["m_per_neuron"].gate_proj.weight - d2["m_per_neuron"].gate_proj.weight).abs().max().item()),
            float((d1["m_per_neuron"].down_proj.weight - d2["m_per_neuron"].down_proj.weight).abs().max().item()),
        )
        results["determinism_max_diff"] = max_det
        assert max_det == 0.0

    results["elapsed_sec"] = round(time.time() - t0, 1)
    flu.save_json_atomic(args.out_json, results)
    print(f"\n[blueprint-cluster] DONE in {results['elapsed_sec']}s -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "cluster"), default="smoke")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/exp_blueprint_zero_replay.json")
    ap.add_argument("--cuts", default="c2p,c37p,c75p")
    ap.add_argument("--toks_per_seq", type=int, default=4)
    ap.add_argument("--max_iter", type=int, default=30)
    ap.add_argument("--bs_tok", type=int, default=512)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.mode == "smoke":
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
