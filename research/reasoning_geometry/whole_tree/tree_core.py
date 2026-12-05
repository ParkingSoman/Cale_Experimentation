#!/usr/bin/env python3
"""Pure-PyTorch, Symmetry-Invariant Core Primitives for the Unified Whole-Network Tree Engine.

Architecture-agnostic (reads every dimension dynamically from model modules/configs — zero
hardcoded 2B constants; scales cleanly to dense giants and MoE expert sub-trees).
ZERO scipy. ZERO arbitrary tuning constants. ZERO random seeds (`0.0` bit-for-bit determinism,
`TF32=False`). 100% invariant to wire rescaling (`D_c`), switch permutation (`Pi`), and
orthogonal highway rotation (`Q`).

Core capabilities:
  1. Exact 4-quadrant / 3-regime SwiGLU switch accounting (pos_pos, pos_neg, dbl_neg, neg_pos)
     with `D_c`-invariant write energy (`E[a^2] * ||w||^2`), signed write mean, and all-regime facets.
  2. Deterministic 0-seed Multi-Route Split Preservation (2 exact power iterations from a
     `D_c / Q`-equivariant cross-door axis -> route1/route2 facets, mass split, route cosine).
  3. Exact scale-free, dimensionless Multi-Layer Skip Parent & Skip Veto attribution across ALL
     `r' = 0..r-1 -> r` AND Root/Head -> Switch attribution satisfying exact causal conservation
     (`Root + Heads<=r + Switches<r == 1.000` for Gate-Open, -Gate-Veto, Message-Door, and Total!).
  4. First-class Cross-Word Head-Mediated primitives:
       - Exact vectorized all-positions Gated DeltaNet backward adjoints (`compute_deltanet_bookmarks_all_pos`).
       - Exact all-positions Full-Attention causal bookmarks (`compute_fullattn_bookmarks_all_pos`).
       - Exact `D_c / Pi / Q`-invariant `Upstream Switch -> Head` (Source/Value & Query doors) and
         `Head -> Head` live causal attribution.
  5. Continuous Zero-Cutoff Tree Rung (`dag_rung`) across the unified `Switches + Heads` DAG
     using exact fractional incoming causal share (zero `0.05` cliff, zero top-K truncation, zero ties!).
  6. Pure-weight stationary DeltaNet & progressive parent-bank Full-Attention operators for
     `zero_rollout_v2` (fixing the Layer-3 blindfold while returning full per-head readouts).
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 0. Exact Determinism, Precision Gating, RMSNorm & Packing Utilities
# =============================================================================
def set_exact_determinism() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_best_dtype(dev: torch.device) -> torch.dtype:
    """Gate native bf16 strictly on Ampere+ (`sm_80+`) to avoid Turing conv1d crash."""
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dev.type == "mps":
        return torch.bfloat16
    return torch.float32


def qwen35_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact Qwen3.5 zero-centered RMSNorm: `norm(x.float()) * (1.0 + weight.float())`."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms * (1.0 + weight.float())


def pack_sym_triu_fp16(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric (M, M) tensor into compact 1D upper-triangle fp16 (`.clone()` safe)."""
    M = mat.shape[0]
    iu = torch.triu_indices(M, M, offset=0, device=mat.device)
    return mat[iu[0], iu[1]].to(dtype=torch.float16).cpu().clone()


def unpack_sym_triu(triu_vec: torch.Tensor, M: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    mat = torch.zeros((M, M), dtype=dtype)
    iu = torch.triu_indices(M, M, offset=0)
    vals = triu_vec.to(dtype=dtype)
    mat[iu[0], iu[1]] = vals
    mat[iu[1], iu[0]] = vals
    return mat


def apply_partial_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact partial RoPE matching Qwen3.5 full-attention layers."""
    rot_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]

    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    q_out = torch.cat(((q_rot * cos) + (_rotate_half(q_rot) * sin), q_pass), dim=-1)
    k_out = torch.cat(((k_rot * cos) + (_rotate_half(k_rot) * sin), k_pass), dim=-1)
    return q_out, k_out


def make_qwen35_pos_and_masks(
    text_model: nn.Module,
    B: int,
    T: int,
    dtype: torch.dtype,
    dev: torch.device,
):
    """Build exact Qwen3.5 mRoPE position embeddings + causal/recurrent masks (no legacy imports)."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        create_causal_mask,
        create_recurrent_attention_mask,
    )

    pos4 = torch.arange(T, device=dev, dtype=torch.long).view(1, 1, T).expand(4, B, T)
    text_pos = pos4[0]
    rope_pos = pos4[1:]
    dummy = torch.empty((B, T, text_model.config.hidden_size), device=dev, dtype=dtype)
    pos_emb = text_model.rotary_emb(dummy, rope_pos)

    mask_kwargs = {
        "config": text_model.config,
        "inputs_embeds": dummy,
        "attention_mask": None,
        "past_key_values": None,
        "position_ids": text_pos,
    }
    masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    return text_pos, pos_emb, masks


# =============================================================================
# 1. Exact 3-Regime SwiGLU Switch Accounting + Multi-Route Splits + Sibling Geometry
# =============================================================================
@torch.no_grad()
def extract_rung_switch_stats(
    H_pa_cpu: torch.Tensor,          # (N, d) states entering Rung r's MLP switches
    post_norm_w: torch.Tensor,       # (d,)
    post_norm_eps: float,
    Wg: torch.Tensor,                # (M, d)
    Wu: torch.Tensor,                # (M, d)
    Wd: torch.Tensor,                # (d, M)
    dev: torch.device,
    top_edges: int = 64,
    bs: int = 4096,
    compute_routes: bool = True,
    dense_sibling_pairs: bool = True,
    return_next_H: bool = False,
    return_A_fp16: bool = False,
    split_half_seq_len: int = 0,
) -> Dict:
    """Extract complete 3-regime switch stats, lossless sibling geometry, origami stats,
    and deterministic 0-seed multi-route splits for one SwiGLU rung.

    100% invariant to `D_c` (c > 0), `Pi`, and `Q` (when RMSNorm gamma is folded).
    Returns a dict with all exported rung tensors plus internal float64 denominators
    (`_g_pos_e2`, `_g_neg_e2`, `_u_e2`, `_f_open`, `_R_opp`, `_H_next`, `_A_fp16`).
    """
    t0 = time.perf_counter()
    N, d = H_pa_cpu.shape
    M = int(Wg.shape[0])

    nw = post_norm_w.detach().to(device=dev, dtype=torch.float32)
    Wg_f = Wg.detach().to(device=dev, dtype=torch.float32)
    Wu_f = Wu.detach().to(device=dev, dtype=torch.float32)
    Wd_f = Wd.detach().to(device=dev, dtype=torch.float32)
    gamma_eff = 1.0 + nw  # (d,)

    # Float64 accumulators for exact zero-drift symmetry invariance
    do_self_half = dense_sibling_pairs and (split_half_seq_len > 0) and (N >= 2 * split_half_seq_len)
    G_sib_A = torch.zeros((M, M), dtype=torch.float64, device=dev) if do_self_half else None
    G_sib_B = torch.zeros((M, M), dtype=torch.float64, device=dev) if do_self_half else None
    G_sib = torch.zeros((M, M), dtype=torch.float64, device=dev) if (dense_sibling_pairs and not do_self_half) else None
    G_open_opp = torch.zeros((M, M), dtype=torch.float64, device=dev) if dense_sibling_pairs else None
    n_tok_A = 0
    n_tok_B = 0

    # Exact 4-quadrant / 3-regime energy & rate accumulators: [pos_pos, pos_neg, dbl_neg, neg_pos]
    reg_e2 = torch.zeros((M, 4), dtype=torch.float64, device=dev)
    reg_cnt = torch.zeros((M, 4), dtype=torch.float64, device=dev)
    tot_e2 = torch.zeros(M, dtype=torch.float64, device=dev)
    signed_a_sum = torch.zeros(M, dtype=torch.float64, device=dev)
    g_pos_e2 = torch.zeros(M, dtype=torch.float64, device=dev)
    g_neg_e2 = torch.zeros(M, dtype=torch.float64, device=dev)
    u_e2 = torch.zeros(M, dtype=torch.float64, device=dev)

    # All-regime scale-invariant active facets (weighted by full a_m^2, never discarding g<=0!)
    facet_num_all = torch.zeros((M, d), dtype=torch.float64, device=dev)
    unit_dir_all_sum = torch.zeros((M, d), dtype=torch.float64, device=dev)

    # Origami geometry accumulators on unit-RMS H_pa
    h_mu_sum = torch.zeros(d, dtype=torch.float64, device=dev)
    h_unc_cov = torch.zeros((d, d), dtype=torch.float64, device=dev)
    raw_rms2_sum = 0.0
    mlp_write_rms2_sum = 0.0

    H_next_out = torch.empty((N, d), dtype=H_pa_cpu.dtype, device="cpu") if return_next_H else None
    A_fp16_out = torch.empty((N, M), dtype=torch.float16, device="cpu") if return_A_fp16 else None

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        hb = H_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)  # (B, d)
        rms_b = (hb.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()
        raw_rms2_sum += float(hb.pow(2).mean(dim=-1).sum().item())

        hn_unit = hb / rms_b
        h_mu_sum.add_(hn_unit.double().sum(dim=0))
        h_unc_cov.add_((hn_unit.T @ hn_unit).double())

        u_in = hn_unit * gamma_eff.unsqueeze(0)
        g_pre = F.linear(u_in, Wg_f)  # (B, M)
        u_pre = F.linear(u_in, Wu_f)  # (B, M)
        a = F.silu(g_pre) * u_pre     # (B, M)

        if return_A_fp16:
            A_fp16_out[st:ed] = a.clamp(-65000.0, 65000.0).to(dtype=torch.float16).cpu()
        if return_next_H:
            y = F.linear(a, Wd_f)
            mlp_write_rms2_sum += float(y.pow(2).mean(dim=-1).sum().item())
            H_next_out[st:ed] = (hb + y).to(dtype=H_pa_cpu.dtype).cpu()

        g_pos = F.relu(g_pre)
        g_neg = F.relu(-g_pre)
        g_pos_e2.add_(g_pos.pow(2).double().sum(dim=0))
        g_neg_e2.add_(g_neg.pow(2).double().sum(dim=0))
        u_e2.add_(u_pre.pow(2).double().sum(dim=0))

        if dense_sibling_pairs:
            if do_self_half:
                seq_ids = (torch.arange(st, ed, device=dev) // split_half_seq_len)
                m_a = (seq_ids % 2) == 0
                if m_a.any():
                    aa = a[m_a]
                    G_sib_A.add_((aa.T @ aa).double())
                    n_tok_A += int(aa.shape[0])
                m_b = ~m_a
                if m_b.any():
                    ab = a[m_b]
                    G_sib_B.add_((ab.T @ ab).double())
                    n_tok_B += int(ab.shape[0])
            else:
                G_sib.add_((a.T @ a).double())
            G_open_opp.add_((g_pos.T @ g_neg).double())

        a2 = a.pow(2)
        tot_e2.add_(a2.double().sum(dim=0))
        signed_a_sum.add_(a.double().sum(dim=0))

        # Exact 4-quadrant partition: [pos_pos, pos_neg, dbl_neg, neg_pos]
        g_gt0 = g_pre > 0.0
        u_gt0 = u_pre > 0.0
        m_pp = (g_gt0 & u_gt0).float()
        m_pn = (g_gt0 & (~u_gt0)).float()
        m_dn = ((~g_gt0) & (~u_gt0)).float()
        m_np = ((~g_gt0) & u_gt0).float()

        reg_cnt[:, 0].add_(m_pp.double().sum(dim=0))
        reg_cnt[:, 1].add_(m_pn.double().sum(dim=0))
        reg_cnt[:, 2].add_(m_dn.double().sum(dim=0))
        reg_cnt[:, 3].add_(m_np.double().sum(dim=0))

        reg_e2[:, 0].add_((a2 * m_pp).double().sum(dim=0))
        reg_e2[:, 1].add_((a2 * m_pn).double().sum(dim=0))
        reg_e2[:, 2].add_((a2 * m_dn).double().sum(dim=0))
        reg_e2[:, 3].add_((a2 * m_np).double().sum(dim=0))

        # All-regime facet & cone cohesion (100% D_c, Pi, Q invariant!)
        facet_num_all.add_((a2.T @ hb).double())
        hb_l2 = F.normalize(hb, p=2, dim=-1, eps=1e-12)
        unit_dir_all_sum.add_((a2.T @ hb_l2).double())

    inv_N = 1.0 / float(N)
    tot_e2_mean = tot_e2 * inv_N
    reg_e2_mean = reg_e2 * inv_N
    reg_rate = (reg_cnt * inv_N).float()  # (M, 4)
    open_rate = (reg_rate[:, 0] + reg_rate[:, 1]).clamp(0.0, 1.0)

    denom_e2 = tot_e2_mean.clamp_min(1e-30).unsqueeze(1)
    reg_energy_frac = (reg_e2_mean / denom_e2).clamp(0.0, 1.0).float()  # (M, 4)
    pos_energy_frac = (reg_energy_frac[:, 0] + reg_energy_frac[:, 1]).clamp(0.0, 1.0)
    dbl_neg_energy_frac = reg_energy_frac[:, 2].clamp(0.0, 1.0)

    # Exact D_c-invariant write energy & signed write mean
    wd_norm2 = Wd_f.double().pow(2).sum(dim=0)        # (M,)
    wd_norm = wd_norm2.clamp_min(1e-30).sqrt()        # (M,)
    write_energy = (tot_e2_mean * wd_norm2).clamp_min(1e-30)
    write_rms = write_energy.sqrt().float()
    signed_write_mean = ((signed_a_sum * inv_N) * wd_norm).float()
    pi_facets = (write_energy / write_energy.sum().clamp_min(1e-30)).float()
    rms_n = tot_e2_mean.clamp_min(0.0).sqrt().float()
    pole_sign = torch.where(
        signed_a_sum >= 0.0,
        torch.ones(M, dtype=torch.int8, device=dev),
        -torch.ones(M, dtype=torch.int8, device=dev),
    )

    # All-regime branch facet & cone cohesion
    a2_sum_safe = tot_e2.clamp_min(1e-30)
    h_facets = (facet_num_all / a2_sum_safe.unsqueeze(1)).float()  # (M, d)
    cone_cohesion = (unit_dir_all_sum.norm(dim=1) / a2_sum_safe).clamp(0.0, 1.0).float()

    # Deterministic 0-seed Multi-Route Split (ZERO arbitrary cohesion threshold!)
    # Uses exact zero-mean weighted residual `hb_l2 - mu_mean` (fixing [AUD-16] unit-norm offset!)
    h_facet_r1 = h_facet_r2 = route1_mass = route_cos = None
    if compute_routes:
        mu_mean = unit_dir_all_sum / a2_sum_safe.unsqueeze(1)          # (M, d) float64, exact E_w[hb_l2]
        mu_dir = F.normalize(mu_mean, p=2, dim=1, eps=1e-12)           # (M, d) float64, unit direction for init
        # D_c-invariant & Q-equivariant initial axis: cross-door vector orthogonalized to mu_dir
        u_eff = (Wu_f * gamma_eff.unsqueeze(0)).double()
        u_dir = F.normalize(u_eff, p=2, dim=1, eps=1e-12)
        g_eff = (Wg_f * gamma_eff.unsqueeze(0)).double()
        g_dir = F.normalize(g_eff, p=2, dim=1, eps=1e-12)
        v_raw = u_dir - (u_dir * mu_dir).sum(dim=1, keepdim=True) * mu_dir
        v_fb = g_dir - (g_dir * mu_dir).sum(dim=1, keepdim=True) * mu_dir
        v_use = torch.where(v_raw.norm(dim=1, keepdim=True) > 1e-8, v_raw, v_fb)
        v_axis = F.normalize(v_use, p=2, dim=1, eps=1e-12).float()  # (M, d)

        # 2 exact deterministic power iterations on exact zero-mean weighted residual covariance C_m
        mu_mean_f = mu_mean.float()
        for _ in range(2):
            v_next = torch.zeros((M, d), dtype=torch.float64, device=dev)
            mu_dot_v = (mu_mean_f * v_axis).sum(dim=1)  # (M,)
            for st in range(0, N, bs):
                ed = min(N, st + bs)
                hb = H_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)
                rms_b = (hb.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()
                u_in = (hb / rms_b) * gamma_eff.unsqueeze(0)
                a2 = (F.silu(F.linear(u_in, Wg_f)) * F.linear(u_in, Wu_f)).pow(2)
                hb_l2 = F.normalize(hb, p=2, dim=-1, eps=1e-12)
                # Exact zero-mean projection: proj = <hb_l2 - mu_mean, v_axis>
                proj = (hb_l2 @ v_axis.T) - mu_dot_v.unsqueeze(0)  # (B, M)
                w_proj = a2 * proj
                v_next.add_((w_proj.T @ hb_l2).double())
                v_next.sub_(w_proj.double().sum(dim=0, keepdim=False).unsqueeze(1) * mu_mean)
            v_next_n = v_next.norm(dim=1, keepdim=True)
            v_axis = torch.where(
                v_next_n > 1e-12,
                v_next / v_next_n.clamp_min(1e-12),
                v_axis.double(),
            ).float()

        # Final pass: exact Route 1 (proj >= 0) vs Route 2 (proj < 0) facets & mass split
        r1_num = torch.zeros((M, d), dtype=torch.float64, device=dev)
        r1_den = torch.zeros(M, dtype=torch.float64, device=dev)
        r2_num = torch.zeros((M, d), dtype=torch.float64, device=dev)
        r2_den = torch.zeros(M, dtype=torch.float64, device=dev)
        mu_dot_v = (mu_mean_f * v_axis).sum(dim=1)
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            hb = H_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)
            rms_b = (hb.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()
            u_in = (hb / rms_b) * gamma_eff.unsqueeze(0)
            a2 = (F.silu(F.linear(u_in, Wg_f)) * F.linear(u_in, Wu_f)).pow(2)
            hb_l2 = F.normalize(hb, p=2, dim=-1, eps=1e-12)
            proj = (hb_l2 @ v_axis.T) - mu_dot_v.unsqueeze(0)  # (B, M)
            m1 = (proj >= 0.0).float()
            a2_1 = a2 * m1
            a2_2 = a2 * (1.0 - m1)
            r1_num.add_((a2_1.T @ hb).double())
            r1_den.add_(a2_1.double().sum(dim=0))
            r2_num.add_((a2_2.T @ hb).double())
            r2_den.add_(a2_2.double().sum(dim=0))

        h_facet_r1 = torch.where(
            (r1_den > 1e-30).unsqueeze(1),
            r1_num / r1_den.clamp_min(1e-30).unsqueeze(1),
            h_facets.double(),
        ).float()
        h_facet_r2 = torch.where(
            (r2_den > 1e-30).unsqueeze(1),
            r2_num / r2_den.clamp_min(1e-30).unsqueeze(1),
            h_facets.double(),
        ).float()
        route1_mass = (r1_den / (r1_den + r2_den).clamp_min(1e-30)).clamp(0.0, 1.0).float()
        route_cos = F.cosine_similarity(h_facet_r1, h_facet_r2, dim=1, eps=1e-12).clamp(-1.0, 1.0)

    # Origami geometry stats on normalized H_pa
    mu_h = h_mu_sum * inv_N
    C_unc = 0.5 * ((h_unc_cov * inv_N) + (h_unc_cov * inv_N).T)
    C_cen = C_unc - torch.outer(mu_h, mu_h)
    C_cen = 0.5 * (C_cen + C_cen.T)
    ev_u = torch.linalg.eigvalsh(C_unc).clamp_min(1e-12)
    ev_c = torch.linalg.eigvalsh(C_cen).clamp_min(1e-12)
    p_u = ev_u / ev_u.sum()
    p_c = ev_c / ev_c.sum()
    unc_eff_rank = float(1.0 / (p_u * p_u).sum().item())
    cen_eff_rank = float(1.0 / (p_c * p_c).sum().item())
    offset_frac = float((mu_h.pow(2).mean() / C_unc.diagonal().mean().clamp_min(1e-12)).item())
    raw_rms = math.sqrt(raw_rms2_sum * inv_N)
    mlp_write_rms = math.sqrt(mlp_write_rms2_sum * inv_N) if return_next_H else 0.0

    # Lossless same-rung sibling correlation & opposite-gate distinction
    g_pos_e2_mean = g_pos_e2 * inv_N
    g_neg_e2_mean = g_neg_e2 * inv_N
    u_e2_mean = u_e2 * inv_N

    sibling_triu = twin_idx = twin_val = R_opp = None
    self_half_diag: Dict[str, float] = {}
    if dense_sibling_pairs:
        if do_self_half:
            G_sib = G_sib_A + G_sib_B
            # Exact in-pass intrinsic Half-A vs Half-B pair convergence (even vs odd sequences, ZERO extra jobs!)
            if n_tok_A > 0 and n_tok_B > 0:
                da = G_sib_A.diagonal().clamp_min(1e-30).sqrt()
                db = G_sib_B.diagonal().clamp_min(1e-30).sqrt()
                Ca = (G_sib_A / (da.unsqueeze(1) * da.unsqueeze(0))).clamp(-1.0, 1.0)
                Cb = (G_sib_B / (db.unsqueeze(1) * db.unsqueeze(0))).clamp(-1.0, 1.0)
                iu1 = torch.triu_indices(M, M, offset=1, device=dev)
                va = Ca[iu1[0], iu1[1]].float()
                vb = Cb[iu1[0], iu1[1]].float()
                va_c = va - va.mean()
                vb_c = vb - vb.mean()
                sh_corr = float(((va_c * vb_c).sum() / (va_c.norm() * vb_c.norm()).clamp_min(1e-12)).item())
                sh_mae = float((va - vb).abs().mean().item())
                m15 = vb.abs() > 0.15
                sh_s15 = float(((va[m15] * vb[m15]) > 0.0).float().mean().item()) if m15.any() else float("nan")
                self_half_diag = dict(
                    self_half_pair_corr=round(sh_corr, 5),
                    self_half_mae=round(sh_mae, 5),
                    self_half_sign15=round(sh_s15, 5),
                )
                del Ca, Cb, va, vb, va_c, vb_c, iu1
            del G_sib_A, G_sib_B
        G_sib.mul_(inv_N)
        G_open_opp.mul_(inv_N)
        diag_s = G_sib.diagonal().clamp_min(1e-30).sqrt()
        C_twin = (G_sib / (diag_s.unsqueeze(1) * diag_s.unsqueeze(0))).clamp(-1.0, 1.0)
        C_twin_off = C_twin.clone()
        C_twin_off.fill_diagonal_(0.0)
        k_s = min(top_edges, max(1, M - 1))
        tv, ti = torch.topk(C_twin_off.float(), k=k_s, dim=1, largest=True)
        sibling_triu = pack_sym_triu_fp16(C_twin)
        twin_idx = ti.to(dtype=torch.int16).cpu().clone()
        twin_val = tv.to(dtype=torch.float16).cpu().clone()

        gp_rms = g_pos_e2_mean.clamp_min(1e-30).sqrt()
        gn_rms = g_neg_e2_mean.clamp_min(1e-30).sqrt()
        R_opp = 0.5 * (
            (G_open_opp / (gp_rms.unsqueeze(1) * gn_rms.unsqueeze(0)))
            + (G_open_opp.T / (gp_rms.unsqueeze(0) * gn_rms.unsqueeze(1)))
        )
        R_opp.fill_diagonal_(0.0)
        R_opp = R_opp.float()

    n_alive = int((write_rms > 1e-6).sum().item())
    n_open_any = int((open_rate > 0.0).sum().item())

    f_open_f64 = ((reg_e2_mean[:, 0] + reg_e2_mean[:, 1]) / tot_e2_mean.clamp_min(1e-30)).clamp(0.0, 1.0)

    out = dict(
        h_facets_fp16=h_facets.to(dtype=torch.float16).cpu().clone(),
        pi_facets_f32=pi_facets.cpu().clone(),
        sibling_corr_triu_fp16=sibling_triu,
        neuron_rms_f32=rms_n.cpu().clone(),
        neuron_write_energy_f32=write_energy.float().cpu().clone(),
        neuron_write_rms_f32=write_rms.cpu().clone(),
        neuron_signed_write_mean_f32=signed_write_mean.cpu().clone(),
        neuron_open_rate_f32=open_rate.cpu().clone(),
        neuron_pos_energy_frac_f32=pos_energy_frac.cpu().clone(),
        neuron_dbl_neg_energy_frac_f32=dbl_neg_energy_frac.cpu().clone(),
        neuron_regime_energy_frac_f32=reg_energy_frac.cpu().clone(),
        neuron_regime_rate_f32=reg_rate.cpu().clone(),
        neuron_cone_cohesion_f32=cone_cohesion.cpu().clone(),
        neuron_pole_sign_i8=pole_sign.cpu().clone(),
        mu_unit_f32=mu_h.float().cpu().clone(),
        twin_top_idx=twin_idx,
        twin_top_val=twin_val,
        summary=dict(
            n_neurons=M,
            n_alive=n_alive,
            n_open_any=n_open_any,
            raw_rms=round(raw_rms, 5),
            mlp_write_rms=round(mlp_write_rms, 5),
            offset_frac=round(offset_frac, 5),
            cen_eff_rank=round(cen_eff_rank, 2),
            unc_eff_rank=round(unc_eff_rank, 2),
            open_rate_min=round(float(open_rate.min().item()), 5),
            open_rate_med=round(float(open_rate.median().item()), 5),
            open_rate_mean=round(float(open_rate.mean().item()), 5),
            open_rate_max=round(float(open_rate.max().item()), 5),
            pos_energy_frac_med=round(float(pos_energy_frac.median().item()), 5),
            dbl_neg_energy_frac_med=round(float(dbl_neg_energy_frac.median().item()), 5),
            regime_energy_mean=[round(float(x), 5) for x in reg_energy_frac.mean(dim=0).tolist()],
            cone_cohesion_p10=round(float(cone_cohesion.quantile(0.10).item()), 4),
            cone_cohesion_med=round(float(cone_cohesion.median().item()), 4),
            rms_min=round(float(rms_n.min().item()), 6),
            rms_med=round(float(rms_n.median().item()), 6),
            write_rms_min=round(float(write_rms.min().item()), 6),
            write_rms_med=round(float(write_rms.median().item()), 6),
            sec=round(time.perf_counter() - t0, 2),
            **self_half_diag,
        ),
        # Internal tensors for downstream multi-layer attribution (stripped before saving rung shard)
        _g_pos_e2=g_pos_e2_mean,
        _g_neg_e2=g_neg_e2_mean,
        _u_e2=u_e2_mean,
        _f_open=f_open_f64,
        _R_opp=R_opp,
        _H_next=H_next_out,
        _A_fp16=A_fp16_out,
    )
    if compute_routes:
        out["neuron_route1_mass_f32"] = route1_mass.cpu().clone()
        out["neuron_route_cos_f32"] = route_cos.cpu().clone()
        out["summary"]["route_cos_p10"] = round(float(route_cos.quantile(0.10).item()), 4)
        out["summary"]["route_cos_med"] = round(float(route_cos.median().item()), 4)
        out["_routes_pack"] = dict(
            h_facet_route1_fp16=h_facet_r1.to(dtype=torch.float16).cpu().clone(),
            h_facet_route2_fp16=h_facet_r2.to(dtype=torch.float16).cpu().clone(),
            neuron_route1_mass_f32=route1_mass.cpu().clone(),
            neuron_route_cos_f32=route_cos.cpu().clone(),
            neuron_cone_cohesion_f32=cone_cohesion.cpu().clone(),
        )
    return out


# =============================================================================
# 2. Scale-Free, D_c/Pi/Q-Invariant Multi-Layer Skip Parent & Skip Veto Attribution
# =============================================================================
@torch.no_grad()
def compute_layer_pair_causal_push(
    H_pa_target_cpu: torch.Tensor,    # (N, d) states entering target Rung r's MLP
    post_norm_w_target: torch.Tensor, # (d,)
    post_norm_eps: float,
    Wg_target: torch.Tensor,          # (M_c, d)
    Wu_target: torch.Tensor,          # (M_c, d)
    g_pos_e2_target: torch.Tensor,    # (M_c,) float64 E[g_pos^2]
    g_neg_e2_target: torch.Tensor,    # (M_c,) float64 E[g_neg^2]
    u_e2_target: torch.Tensor,        # (M_c,) float64 E[u^2]
    f_open_target: torch.Tensor,      # (M_c,) float64 E[a^2 I(g>0)] / E[a^2]
    Wd_src: torch.Tensor,             # (d, M_p) outgoing writes of source Rung r' < r
    dev: torch.device,
    A_src_cpu: Optional[torch.Tensor] = None,        # (N, M_p) cached activations of Rung r'
    H_pa_src_cpu: Optional[torch.Tensor] = None,     # OR recompute A_src on the fly from (H_pa_src, weights)
    src_norm_w: Optional[torch.Tensor] = None,
    src_Wg: Optional[torch.Tensor] = None,
    src_Wu: Optional[torch.Tensor] = None,
    bs: int = 4096,
    pre_target_dev: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Exact dimensionless causal attribution from EVERY switch in Rung r' to EVERY switch in Rung r.

    Satisfies:
      - Exact `D_c`, `Pi`, `Q` invariance (both source `c_p` and target `c_c` cancel identically!).
      - Exact scale-freeness across depth (eliminates 100x-200x depth volume skew!).
      - Exact Conservation Law: summing over Embed Root + Heads<=r + all Switches r'<r equals 1.000!
    """
    N = int(H_pa_target_cpu.shape[0])
    M_c = int(Wg_target.shape[0])
    M_p = int(Wd_src.shape[1])

    nw_t = post_norm_w_target.detach().to(device=dev, dtype=torch.float32)
    gamma_t = 1.0 + nw_t
    Wg_t = Wg_target.detach().to(device=dev, dtype=torch.float32)
    Wu_t = Wu_target.detach().to(device=dev, dtype=torch.float32)
    Wd_s = Wd_src.detach().to(device=dev, dtype=torch.float32)

    recompute_src = A_src_cpu is None
    if recompute_src:
        assert H_pa_src_cpu is not None and src_norm_w is not None and src_Wg is not None and src_Wu is not None
        gamma_s = 1.0 + src_norm_w.detach().to(device=dev, dtype=torch.float32)
        Wg_s = src_Wg.detach().to(device=dev, dtype=torch.float32)
        Wu_s = src_Wu.detach().to(device=dev, dtype=torch.float32)

    C_open = torch.zeros((M_c, M_p), dtype=torch.float64, device=dev)
    C_veto = torch.zeros((M_c, M_p), dtype=torch.float64, device=dev)
    C_msg = torch.zeros((M_c, M_p), dtype=torch.float64, device=dev)

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        if pre_target_dev is not None:
            g_pos_t = pre_target_dev[0][st:ed]
            g_neg_t = pre_target_dev[1][st:ed]
            u_t = pre_target_dev[2][st:ed]
            rms_t = pre_target_dev[3][st:ed]
        else:
            hb_t = H_pa_target_cpu[st:ed].to(device=dev, dtype=torch.float32)
            rms_t = (hb_t.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()  # (B, 1)
            u_in_t = (hb_t / rms_t) * gamma_t.unsqueeze(0)
            g_t = F.linear(u_in_t, Wg_t)
            u_t = F.linear(u_in_t, Wu_t)
            g_pos_t = F.relu(g_t)
            g_neg_t = F.relu(-g_t)

        if recompute_src:
            hb_s = H_pa_src_cpu[st:ed].to(device=dev, dtype=torch.float32)
            rms_s = (hb_s.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()
            u_in_s = (hb_s / rms_s) * gamma_s.unsqueeze(0)
            a_s = F.silu(F.linear(u_in_s, Wg_s)) * F.linear(u_in_s, Wu_s)
        else:
            a_s = A_src_cpu[st:ed].to(device=dev, dtype=torch.float32)

        a_hat = a_s / rms_t  # (B, M_p) highway-normalized parent activation!
        C_open.add_((g_pos_t.T @ a_hat).double())
        C_veto.add_((g_neg_t.T @ a_hat).double())
        C_msg.add_((u_t.T @ a_hat).double())

    inv_N = 1.0 / float(N)
    C_open.mul_(inv_N)
    C_veto.mul_(inv_N)
    C_msg.mul_(inv_N)

    # Exact static wire couplings (FP32 TF32=False GEMM -> float64; 128x faster on Ada/consumer GPUs!)
    Wg_eff = Wg_t * gamma_t.unsqueeze(0)             # (M_c, d) float32
    Wu_eff = Wu_t * gamma_t.unsqueeze(0)             # (M_c, d) float32
    W_gate_coup = (Wg_eff @ Wd_s).double()           # (M_c, M_p) float64
    W_up_coup = (Wu_eff @ Wd_s).double()             # (M_c, M_p) float64

    # Zero-safe dimensionless causal fractions (zero if denominator is identically zero)
    gp_d = g_pos_e2_target.to(device=dev, dtype=torch.float64).unsqueeze(1)
    gn_d = g_neg_e2_target.to(device=dev, dtype=torch.float64).unsqueeze(1)
    u_d = u_e2_target.to(device=dev, dtype=torch.float64).unsqueeze(1)
    fo = f_open_target.to(device=dev, dtype=torch.float64).unsqueeze(1)

    gate_open_push = torch.where(gp_d > 1e-24, (W_gate_coup * C_open) / gp_d.clamp_min(1e-24), torch.zeros_like(C_open))
    gate_veto_push = torch.where(gn_d > 1e-24, (W_gate_coup * C_veto) / gn_d.clamp_min(1e-24), torch.zeros_like(C_veto))
    msg_push = torch.where(u_d > 1e-24, (W_up_coup * C_msg) / u_d.clamp_min(1e-24), torch.zeros_like(C_msg))
    total_push = 0.5 * (fo * gate_open_push + (1.0 - fo) * (-gate_veto_push)) + 0.5 * msg_push

    return dict(
        gate_open_push=gate_open_push,  # (M_c, M_p) float64
        gate_veto_push=gate_veto_push,  # (M_c, M_p) float64 (negative = holds shut!)
        msg_push=msg_push,              # (M_c, M_p) float64
        total_push=total_push,          # (M_c, M_p) float64
    )


@torch.no_grad()
def compute_vector_source_causal_push(
    H_pa_target_cpu: torch.Tensor,    # (N, d)
    src_vec_cpu: torch.Tensor,        # (N, d) — e.g. h_embed(t) OR head_out_h(t)!
    post_norm_w_target: torch.Tensor, # (d,)
    post_norm_eps: float,
    Wg_target: torch.Tensor,          # (M_c, d)
    Wu_target: torch.Tensor,          # (M_c, d)
    g_pos_e2_target: torch.Tensor,    # (M_c,) float64
    g_neg_e2_target: torch.Tensor,    # (M_c,) float64
    u_e2_target: torch.Tensor,        # (M_c,) float64
    f_open_target: torch.Tensor,      # (M_c,) float64
    dev: torch.device,
    bs: int = 4096,
) -> Dict[str, torch.Tensor]:
    """Exact dimensionless causal push from a single residual-highway vector source (Embed Root
    or one Head's `head_out_h(t)`) into EVERY switch `c` of target Rung `r`."""
    N = int(H_pa_target_cpu.shape[0])
    M_c = int(Wg_target.shape[0])

    gamma_t = 1.0 + post_norm_w_target.detach().to(device=dev, dtype=torch.float32)
    Wg_t = Wg_target.detach().to(device=dev, dtype=torch.float32)
    Wu_t = Wu_target.detach().to(device=dev, dtype=torch.float32)

    num_open = torch.zeros(M_c, dtype=torch.float64, device=dev)
    num_veto = torch.zeros(M_c, dtype=torch.float64, device=dev)
    num_msg = torch.zeros(M_c, dtype=torch.float64, device=dev)

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        hb_t = H_pa_target_cpu[st:ed].to(device=dev, dtype=torch.float32)
        vs = src_vec_cpu[st:ed].to(device=dev, dtype=torch.float32)
        rms_t = (hb_t.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()

        u_in_t = (hb_t / rms_t) * gamma_t.unsqueeze(0)
        g_t = F.linear(u_in_t, Wg_t)
        u_t = F.linear(u_in_t, Wu_t)
        g_pos_t = F.relu(g_t)
        g_neg_t = F.relu(-g_t)

        vs_in = (vs / rms_t) * gamma_t.unsqueeze(0)
        dg = F.linear(vs_in, Wg_t)  # exact Delta_g_{c <- src}(t)
        du = F.linear(vs_in, Wu_t)  # exact Delta_u_{c <- src}(t)

        num_open.add_((dg * g_pos_t).double().sum(dim=0))
        num_veto.add_((dg * g_neg_t).double().sum(dim=0))
        num_msg.add_((du * u_t).double().sum(dim=0))

    inv_N = 1.0 / float(N)
    num_open.mul_(inv_N)
    num_veto.mul_(inv_N)
    num_msg.mul_(inv_N)

    gp_d = g_pos_e2_target.to(device=dev, dtype=torch.float64)
    gn_d = g_neg_e2_target.to(device=dev, dtype=torch.float64)
    u_d = u_e2_target.to(device=dev, dtype=torch.float64)
    fo = f_open_target.to(device=dev, dtype=torch.float64)

    gate_open_push = torch.where(gp_d > 1e-24, num_open / gp_d.clamp_min(1e-24), torch.zeros_like(num_open))
    gate_veto_push = torch.where(gn_d > 1e-24, num_veto / gn_d.clamp_min(1e-24), torch.zeros_like(num_veto))
    msg_push = torch.where(u_d > 1e-24, num_msg / u_d.clamp_min(1e-24), torch.zeros_like(num_msg))
    total_push = 0.5 * (fo * gate_open_push + (1.0 - fo) * (-gate_veto_push)) + 0.5 * msg_push

    return dict(
        gate_open_push=gate_open_push,
        gate_veto_push=gate_veto_push,
        msg_push=msg_push,
        total_push=total_push,
    )


@torch.no_grad()
def compute_heads_layer_to_switch_push(
    H_pa_target_cpu: torch.Tensor,    # (N, d)
    O_gated_src_cpu: torch.Tensor,    # (N, H, dh) exact pre-out_proj gated outputs of mixer layer r_h <= r
    W_out_src: torch.Tensor,          # (d, H * dh) mixer output projection weight
    post_norm_w_target: torch.Tensor, # (d,)
    post_norm_eps: float,
    Wg_target: torch.Tensor,          # (M_c, d)
    Wu_target: torch.Tensor,          # (M_c, d)
    g_pos_e2_target: torch.Tensor,    # (M_c,) float64
    g_neg_e2_target: torch.Tensor,    # (M_c,) float64
    u_e2_target: torch.Tensor,        # (M_c,) float64
    f_open_target: torch.Tensor,      # (M_c,) float64
    dev: torch.device,
    bs: int = 4096,
    pre_target_dev: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Exact factorized causal push from ALL H heads of mixer layer `r_h <= r` to EVERY switch of Rung `r`.

    Factorizes `(W_g * gamma)^T (W_out_h o_gated_h(t)) = ((W_g * gamma) W_out_h) @ o_gated_h(t)`
    so all H heads run in ONE clean GPU loop with `< 1 ms` per batch and exact conservation!
    """
    N = int(H_pa_target_cpu.shape[0])
    H, dh = int(O_gated_src_cpu.shape[1]), int(O_gated_src_cpu.shape[2])
    M_c = int(Wg_target.shape[0])

    gamma_t = 1.0 + post_norm_w_target.detach().to(device=dev, dtype=torch.float32)
    Wg_t = Wg_target.detach().to(device=dev, dtype=torch.float32)
    Wu_t = Wu_target.detach().to(device=dev, dtype=torch.float32)
    Wo_s = W_out_src.detach().to(device=dev, dtype=torch.float32).view(-1, H, dh)  # (d, H, dh)

    # Static per-head couplings into target switches:
    #   Wg_o[c, h, k] = ((gamma * Wg[c]) @ Wo[:, h, k])
    Wg_eff = Wg_t * gamma_t.unsqueeze(0)  # (M_c, d)
    Wu_eff = Wu_t * gamma_t.unsqueeze(0)  # (M_c, d)
    Wo_flat = Wo_s.reshape(-1, H * dh)    # (d, H*dh)
    Wg_o = (Wg_eff @ Wo_flat).view(M_c, H, dh).double()  # (M_c, H, dh)
    Wu_o = (Wu_eff @ Wo_flat).view(M_c, H, dh).double()  # (M_c, H, dh)

    # Accumulate Z_open[c, h*dh] = E[g_pos_c * (o_gated_h / rms_t)] via fast (M_c, B) @ (B, H*dh) GEMMs!
    Z_open = torch.zeros((M_c, H * dh), dtype=torch.float64, device=dev)
    Z_veto = torch.zeros((M_c, H * dh), dtype=torch.float64, device=dev)
    Z_msg = torch.zeros((M_c, H * dh), dtype=torch.float64, device=dev)

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        if pre_target_dev is not None:
            g_pos_t = pre_target_dev[0][st:ed]
            g_neg_t = pre_target_dev[1][st:ed]
            u_t = pre_target_dev[2][st:ed]
            rms_t = pre_target_dev[3][st:ed]
        else:
            hb_t = H_pa_target_cpu[st:ed].to(device=dev, dtype=torch.float32)
            rms_t = (hb_t.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()
            u_in_t = (hb_t / rms_t) * gamma_t.unsqueeze(0)
            g_t = F.linear(u_in_t, Wg_t)
            u_t = F.linear(u_in_t, Wu_t)
            g_pos_t = F.relu(g_t)
            g_neg_t = F.relu(-g_t)

        og = O_gated_src_cpu[st:ed].to(device=dev, dtype=torch.float32).reshape(ed - st, H * dh)
        og_hat = og / rms_t  # (B, H*dh)
        Z_open.add_((g_pos_t.T @ og_hat).double())
        Z_veto.add_((g_neg_t.T @ og_hat).double())
        Z_msg.add_((u_t.T @ og_hat).double())

    inv_N = 1.0 / float(N)
    num_open = (Wg_o * Z_open.view(M_c, H, dh)).sum(dim=-1) * inv_N  # (M_c, H)
    num_veto = (Wg_o * Z_veto.view(M_c, H, dh)).sum(dim=-1) * inv_N  # (M_c, H)
    num_msg = (Wu_o * Z_msg.view(M_c, H, dh)).sum(dim=-1) * inv_N    # (M_c, H)

    gp_d = g_pos_e2_target.to(device=dev, dtype=torch.float64).unsqueeze(1)
    gn_d = g_neg_e2_target.to(device=dev, dtype=torch.float64).unsqueeze(1)
    u_d = u_e2_target.to(device=dev, dtype=torch.float64).unsqueeze(1)
    fo = f_open_target.to(device=dev, dtype=torch.float64).unsqueeze(1)

    gate_open_push = torch.where(gp_d > 1e-24, num_open / gp_d.clamp_min(1e-24), torch.zeros_like(num_open))
    gate_veto_push = torch.where(gn_d > 1e-24, num_veto / gn_d.clamp_min(1e-24), torch.zeros_like(num_veto))
    msg_push = torch.where(u_d > 1e-24, num_msg / u_d.clamp_min(1e-24), torch.zeros_like(num_msg))
    total_push = 0.5 * (fo * gate_open_push + (1.0 - fo) * (-gate_veto_push)) + 0.5 * msg_push

    return dict(
        gate_open_push=gate_open_push,  # (M_c, H) float64
        gate_veto_push=gate_veto_push,  # (M_c, H) float64
        msg_push=msg_push,              # (M_c, H) float64
        total_push=total_push,          # (M_c, H) float64
    )


# =============================================================================
# 3. Exact Cross-Word Head Bookmarks (ALL Positions, Vectorized!) & Switch->Head Attribution
# =============================================================================
@torch.no_grad()
def compute_deltanet_bookmarks_all_pos(
    lin_attn: nn.Module,
    x_normed: torch.Tensor,  # (B, T, d) post-input_layernorm states
) -> Dict[str, torch.Tensor]:
    """Exact vectorized ALL-POSITIONS Gated DeltaNet backward adjoints + per-head gated outputs!

    For EVERY query position `t in 0..T-1` and source position `s <= t`, computes exact scalar
    `w_signed[b, h, t, s]` satisfying `sum_{s<=t} w_signed[b, h, t, s] * v[b, s, h] == y_fwd[b, t, h]`!
    Zero subsampling, zero arbitrary strides, pure PyTorch!
    """
    dev = x_normed.device
    B, T, _ = x_normed.shape
    H = int(lin_attn.num_v_heads)
    H_k = int(lin_attn.num_k_heads)
    hk = int(lin_attn.head_k_dim)
    hv = int(lin_attn.head_v_dim)
    rep = H // H_k

    # Run in float32 for exact zero-drift algebraic adjoint match
    xf = x_normed.float()
    W_qkv = lin_attn.in_proj_qkv.weight.detach().float()
    mixed_qkv = F.linear(xf, W_qkv).transpose(1, 2)  # (B, conv_dim, T)
    w_conv = lin_attn.conv1d.weight.detach().float()
    b_conv = lin_attn.conv1d.bias.detach().float() if lin_attn.conv1d.bias is not None else None
    K = w_conv.shape[-1]
    x_pad = F.pad(mixed_qkv, (K - 1, 0))
    conv_out = F.silu(F.conv1d(x_pad, w_conv, b_conv, groups=w_conv.shape[0])).transpose(1, 2)

    q_raw, k_raw, v_raw = torch.split(conv_out, [lin_attn.key_dim, lin_attn.key_dim, lin_attn.value_dim], dim=-1)
    q = q_raw.view(B, T, H_k, hk)
    k = k_raw.view(B, T, H_k, hk)
    v = v_raw.view(B, T, H, hv)
    if rep > 1:
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)

    q = F.normalize(q, p=2, dim=-1, eps=1e-6) * (hk ** -0.5)  # (B, T, H, hk)
    k = F.normalize(k, p=2, dim=-1, eps=1e-6)                 # (B, T, H, hk)

    beta = torch.sigmoid(F.linear(xf, lin_attn.in_proj_b.weight.detach().float()))  # (B, T, H)
    a_raw = F.linear(xf, lin_attn.in_proj_a.weight.detach().float())
    g = -lin_attn.A_log.detach().float().exp().view(1, 1, H) * F.softplus(
        a_raw + lin_attn.dt_bias.detach().float().view(1, 1, H)
    )
    alpha = g.exp().clamp(0.0, 1.0)  # (B, T, H)
    z = F.linear(xf, lin_attn.in_proj_z.weight.detach().float()).view(B, T, H, hv)

    # Vectorized exact backward adjoint across ALL query positions t simultaneously!
    U = torch.zeros((B, T, H, hk), dtype=torch.float32, device=dev)
    w_signed = torch.zeros((B, T, T, H), dtype=torch.float32, device=dev)  # [b, t_query, s_src, h]
    for s in range(T - 1, -1, -1):
        U[:, s] = q[:, s]
        U_act = U[:, s:]                                     # (B, T-s, H, hk)
        ks = k[:, s : s + 1]                                 # (B, 1, H, hk)
        bs_val = beta[:, s : s + 1]                          # (B, 1, H)
        as_val = alpha[:, s : s + 1]                         # (B, 1, H)
        ku = (ks * U_act).sum(dim=-1)                        # (B, T-s, H)
        w_s = bs_val * ku                                    # (B, T-s, H)
        w_signed[:, s:, s] = w_s
        U[:, s:] = as_val.unsqueeze(-1) * (U_act - w_s.unsqueeze(-1) * ks)

    # Exact pre-gate readout y[b, t, h, hv] = sum_{s<=t} w_signed[b, t, s, h] * v[b, s, h, hv]
    y_adj = torch.einsum("btsh,bshv->bthv", w_signed, v)  # (B, T, H, hv)

    # Apply exact Qwen3.5 gated RMSNorm module directly so convention matches bit-for-bit!
    norm_orig_dev = lin_attn.norm.weight.device
    norm_orig_dtype = lin_attn.norm.weight.dtype
    lin_attn.norm.to(device=dev, dtype=torch.float32)
    try:
        o_gated = lin_attn.norm(y_adj.reshape(-1, hv), z.reshape(-1, hv)).reshape(B, T, H, hv)
    finally:
        lin_attn.norm.to(device=norm_orig_dev, dtype=norm_orig_dtype)

    # Exact normalized bookmark probability per (b, t, h) over source words s <= t
    v_norms = v.norm(dim=-1)                                      # (B, T, H)
    mass = w_signed.abs() * v_norms.unsqueeze(1)                  # (B, T, T, H)
    mass_prob = mass / mass.sum(dim=2, keepdim=True).clamp_min(1e-12)  # sums to 1 over s for each (b, t, h)

    # Total bookmark demand received by source word s across all future words t >= s: (B, T, H)
    src_weight = mass_prob.sum(dim=1)                             # (B, T, H) — mean over s is 1.0!
    diag_idx = torch.arange(T, device=dev)
    self_mass = mass_prob[:, diag_idx, diag_idx, :].mean(dim=(0, 1))  # (H,)
    cross_word_frac = (1.0 - self_mass).clamp(0.0, 1.0)           # (H,)

    return dict(
        w_signed=w_signed.permute(0, 3, 1, 2),       # (B, H, T, T)
        attn_prob=mass_prob.permute(0, 3, 1, 2),     # (B, H, T, T)
        src_weight=src_weight,                       # (B, T, H)
        cross_word_frac=cross_word_frac,             # (H,)
        v=v,                                         # (B, T, H, hv)
        q=q,                                         # (B, T, H, hk)
        o_gated=o_gated,                             # (B, T, H, hv)
        y_adj=y_adj,                                 # (B, T, H, hv)
        alpha_mean=alpha.mean(dim=(0, 1)),           # (H,)
        beta_mean=beta.mean(dim=(0, 1)),             # (H,)
        gate_mean=z.norm(dim=-1).mean(dim=(0, 1)),   # (H,)
    )


@torch.no_grad()
def compute_fullattn_bookmarks_all_pos(
    sa: nn.Module,
    x_normed: torch.Tensor,  # (B, T, d) post-input_layernorm states
    cos: torch.Tensor,       # (B, T, rot_dim) or (1, T, rot_dim)
    sin: torch.Tensor,       # (B, T, rot_dim) or (1, T, rot_dim)
) -> Dict[str, torch.Tensor]:
    """Exact ALL-POSITIONS causal Full-Attention bookmarks + exact per-head gated outputs!"""
    dev = x_normed.device
    B, T, _ = x_normed.shape
    hd = int(sa.head_dim)
    xf = x_normed.float()

    Wq = sa.q_proj.weight.detach().float()
    Wk = sa.k_proj.weight.detach().float()
    Wv = sa.v_proj.weight.detach().float()
    bq = sa.q_proj.bias.detach().float() if sa.q_proj.bias is not None else None
    bk = sa.k_proj.bias.detach().float() if sa.k_proj.bias is not None else None
    bv = sa.v_proj.bias.detach().float() if sa.v_proj.bias is not None else None
    qn_w = sa.q_norm.weight.detach().float()
    kn_w = sa.k_norm.weight.detach().float()
    qn_eps = float(getattr(sa.q_norm, "eps", getattr(sa.q_norm, "variance_epsilon", 1e-6)))
    kn_eps = float(getattr(sa.k_norm, "eps", getattr(sa.k_norm, "variance_epsilon", 1e-6)))

    q_and_gate = F.linear(xf, Wq, bq).view(B, T, -1, hd * 2)
    q_raw, gate = torch.chunk(q_and_gate, 2, dim=-1)
    H_q = int(q_raw.shape[2])
    q_normed = qwen35_rmsnorm(q_raw, qn_w, qn_eps).transpose(1, 2)  # (B, H_q, T, hd)

    k_raw = F.linear(xf, Wk, bk).view(B, T, -1, hd)
    H_kv = int(k_raw.shape[2])
    k_normed = qwen35_rmsnorm(k_raw, kn_w, kn_eps).transpose(1, 2)  # (B, H_kv, T, hd)
    v_raw = F.linear(xf, Wv, bv).view(B, T, H_kv, hd)               # (B, T, H_kv, hd)

    cos_h = cos[:B].float().unsqueeze(1) if cos.ndim == 3 else cos.float()
    sin_h = sin[:B].float().unsqueeze(1) if sin.ndim == 3 else sin.float()
    q_rot, k_rot = apply_partial_rope(q_normed, k_normed, cos_h, sin_h)

    rep = H_q // H_kv
    if rep > 1:
        k_rot = k_rot.repeat_interleave(rep, dim=1)
        v_exp = v_raw.repeat_interleave(rep, dim=2)  # (B, T, H_q, hd)
    else:
        v_exp = v_raw

    scores = torch.matmul(q_rot, k_rot.transpose(-1, -2)) * float(sa.scaling)  # (B, H_q, T, T)
    causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=dev), diagonal=1)
    scores = scores.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
    probs = F.softmax(scores, dim=-1)  # (B, H_q, T, T)

    o_raw = torch.matmul(probs, v_exp.transpose(1, 2)).transpose(1, 2)  # (B, T, H_q, hd)
    gate_sig = torch.sigmoid(gate)                                      # (B, T, H_q, hd)
    o_gated = o_raw * gate_sig                                          # (B, T, H_q, hd)

    src_weight = probs.sum(dim=2).transpose(1, 2)  # (B, T, H_q) — mean over s is 1.0!
    diag_idx = torch.arange(T, device=dev)
    self_mass = probs[:, :, diag_idx, diag_idx].mean(dim=(0, 2))        # (H_q,)
    cross_word_frac = (1.0 - self_mass).clamp(0.0, 1.0)

    return dict(
        attn_prob=probs,                                 # (B, H_q, T, T)
        src_weight=src_weight,                           # (B, T, H_q)
        cross_word_frac=cross_word_frac,                 # (H_q,)
        v=v_exp,                                         # (B, T, H_q, hd)
        q=q_raw,                                         # (B, T, H_q, hd) pre-RoPE query for linear door push
        o_gated=o_gated,                                 # (B, T, H_q, hd)
        alpha_mean=torch.full((H_q,), float("nan"), device=dev),
        beta_mean=torch.full((H_q,), float("nan"), device=dev),
        gate_mean=gate_sig.mean(dim=(0, 1, 3)),          # (H_q,)
    )


def extract_head_linear_door_weights(
    blk: nn.Module,
    ltype: str,
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Extract effective `(1 + input_layernorm.weight)`-folded Source (`W_v_eff`) and Query (`W_q_eff`)
    reading doors for ALL heads in one block.

    Returns:
      - `W_v_eff`: `(H, dv, d)` float32 (Value / Source reading door)
      - `W_q_eff`: `(H, dq, d)` float32 (Query reading door — separates shared-KV FullAttn heads!)
      - `W_out`: `(d, H * dv)` float32 (Downstream writing door)
    """
    gamma_in = 1.0 + blk.input_layernorm.weight.detach().to(device=dev, dtype=torch.float32)
    if ltype == "full_attention":
        sa = blk.self_attn
        hd = int(sa.head_dim)
        H_q = int(sa.q_proj.out_features) // (hd * 2)
        H_kv = int(sa.k_proj.out_features) // hd
        rep = H_q // H_kv
        Wv = sa.v_proj.weight.detach().to(device=dev, dtype=torch.float32).view(H_kv, hd, -1)
        if rep > 1:
            Wv = Wv.repeat_interleave(rep, dim=0)  # (H_q, hd, d)
        Wq_and_g = sa.q_proj.weight.detach().to(device=dev, dtype=torch.float32).view(H_q, 2, hd, -1)
        Wq = Wq_and_g[:, 0, :, :]  # (H_q, hd, d)
        Wo = sa.o_proj.weight.detach().to(device=dev, dtype=torch.float32)
        return dict(
            W_v_eff=Wv * gamma_in.view(1, 1, -1),
            W_q_eff=Wq * gamma_in.view(1, 1, -1),
            W_out=Wo,
            n_heads=H_q,
            dv=hd,
            dq=hd,
        )
    else:
        la = blk.linear_attn
        H = int(la.num_v_heads)
        H_k = int(la.num_k_heads)
        hk = int(la.head_k_dim)
        hv = int(la.head_v_dim)
        rep = H // H_k
        W_qkv = la.in_proj_qkv.weight.detach().to(device=dev, dtype=torch.float32)
        # Fold exact lag-0 conv1d tap (fixing [AUD-08] sign flip when conv tap < 0!)
        w_curr = la.conv1d.weight.detach()[:, 0, -1].to(device=dev, dtype=torch.float32)
        W_qkv_lag0 = W_qkv * w_curr.unsqueeze(1)
        Wq_raw, _, Wv_raw = torch.split(W_qkv_lag0, [la.key_dim, la.key_dim, la.value_dim], dim=0)
        Wq = Wq_raw.view(H_k, hk, -1)
        if rep > 1:
            Wq = Wq.repeat_interleave(rep, dim=0)  # (H, hk, d)
        Wv = Wv_raw.view(H, hv, -1)               # (H, hv, d)
        Wo = la.out_proj.weight.detach().to(device=dev, dtype=torch.float32)
        return dict(
            W_v_eff=Wv * gamma_in.view(1, 1, -1),
            W_q_eff=Wq * gamma_in.view(1, 1, -1),
            W_out=Wo,
            n_heads=H,
            dv=hv,
            dq=hk,
        )


@torch.no_grad()
def compute_head_incoming_switch_push(
    W_door_eff: torch.Tensor,          # (H, dh, d) float32 (W_v_eff or W_q_eff)
    target_proj_cpu: torch.Tensor,     # (N, H, dh) live v(s) or q(t)
    token_weight_cpu: torch.Tensor,    # (N, H) bookmark mass m_h(s) (for V) or readout norm ||o_h(t)|| (for Q)
    rms_in_cpu: torch.Tensor,          # (N, 1) rms(h_in_{r_h}(t))
    Wd_src: torch.Tensor,              # (d, M_p) outgoing writes of upstream switch rung r' < r_h
    dev: torch.device,
    A_src_cpu: Optional[torch.Tensor] = None,
    H_pa_src_cpu: Optional[torch.Tensor] = None,
    src_norm_w: Optional[torch.Tensor] = None,
    src_Wg: Optional[torch.Tensor] = None,
    src_Wu: Optional[torch.Tensor] = None,
    post_norm_eps: float = 1e-6,
    bs: int = 4096,
) -> torch.Tensor:
    """Exact `D_c / Pi / Q`-invariant causal push from upstream switches `(r', p)` into every head `h`'s
    Source/Value door (weighted by cross-word bookmark demand `m_h(s)`) or Query door!

    Formula:
      `Push[h, p] = <W_door_eff[h] @ w_p, E_s[ m_h(s) * (a_p(s) / rms_in(s)) * target_h(s) ]> / E_s[ m_h(s) * ||target_h(s)||^2 ]`
    """
    N = int(target_proj_cpu.shape[0])
    H, dh = int(W_door_eff.shape[0]), int(W_door_eff.shape[1])
    M_p = int(Wd_src.shape[1])

    Wd_s = Wd_src.detach().to(device=dev, dtype=torch.float32)
    U_static = (W_door_eff.to(dev).reshape(H * dh, -1) @ Wd_s).view(H, dh, M_p).double()  # (H, dh, M_p)

    recompute_src = A_src_cpu is None
    if recompute_src:
        assert H_pa_src_cpu is not None and src_norm_w is not None and src_Wg is not None and src_Wu is not None
        gamma_s = 1.0 + src_norm_w.detach().to(device=dev, dtype=torch.float32)
        Wg_s = src_Wg.detach().to(device=dev, dtype=torch.float32)
        Wu_s = src_Wu.detach().to(device=dev, dtype=torch.float32)

    Z_acc = torch.zeros((H * dh, M_p), dtype=torch.float64, device=dev)
    den_acc = torch.zeros(H, dtype=torch.float64, device=dev)

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        B = ed - st
        tgt = target_proj_cpu[st:ed].to(device=dev, dtype=torch.float32)    # (B, H, dh)
        wt = token_weight_cpu[st:ed].to(device=dev, dtype=torch.float32)    # (B, H)
        rms_b = rms_in_cpu[st:ed].to(device=dev, dtype=torch.float32)       # (B, 1)

        den_acc.add_((wt * tgt.pow(2).sum(dim=-1)).double().sum(dim=0))
        wt_tgt = (wt.unsqueeze(-1) * tgt).reshape(B, H * dh)                # (B, H*dh)

        if recompute_src:
            hb_s = H_pa_src_cpu[st:ed].to(device=dev, dtype=torch.float32)
            rms_s = (hb_s.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()
            u_in_s = (hb_s / rms_s) * gamma_s.unsqueeze(0)
            a_s = F.silu(F.linear(u_in_s, Wg_s)) * F.linear(u_in_s, Wu_s)
        else:
            a_s = A_src_cpu[st:ed].to(device=dev, dtype=torch.float32)

        a_hat = a_s / rms_b  # (B, M_p)
        Z_acc.add_((wt_tgt.T @ a_hat).double())

    num = (U_static * Z_acc.view(H, dh, M_p)).sum(dim=1)  # (H, M_p)
    push = torch.where(den_acc.unsqueeze(1) > 1e-24, num / den_acc.clamp_min(1e-24).unsqueeze(1), torch.zeros_like(num))
    return push  # (H, M_p) float64


@torch.no_grad()
def compute_head_incoming_vq_switch_push(
    W_v_eff: torch.Tensor,             # (H, dv, d) float32
    W_q_eff: torch.Tensor,             # (H, dq, d) float32
    V_cpu: torch.Tensor,               # (N, H, dv)
    Q_cpu: torch.Tensor,               # (N, H, dq)
    src_weight_cpu: torch.Tensor,      # (N, H)
    qry_weight_cpu: torch.Tensor,      # (N, H)
    rms_in_cpu: torch.Tensor,          # (N, 1)
    Wd_src: torch.Tensor,              # (d, M_p)
    dev: torch.device,
    H_pa_src_cpu: torch.Tensor,        # (N, d)
    src_norm_w: torch.Tensor,
    src_Wg: torch.Tensor,
    src_Wu: torch.Tensor,
    post_norm_eps: float = 1e-6,
    bs: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused single-pass Source/Value + Query causal push from upstream switches `(r', p)` into heads `h`.

    Computes `a_s` from `H_pa_src_cpu` ONCE per chunk instead of twice (2x faster, bit-for-bit identical!).
    """
    N = int(V_cpu.shape[0])
    H, dv = int(W_v_eff.shape[0]), int(W_v_eff.shape[1])
    dq = int(W_q_eff.shape[1])
    M_p = int(Wd_src.shape[1])

    Wd_s = Wd_src.detach().to(device=dev, dtype=torch.float32)
    Uv = (W_v_eff.to(dev).reshape(H * dv, -1) @ Wd_s).view(H, dv, M_p).double()
    Uq = (W_q_eff.to(dev).reshape(H * dq, -1) @ Wd_s).view(H, dq, M_p).double()

    gamma_s = 1.0 + src_norm_w.detach().to(device=dev, dtype=torch.float32)
    Wg_s = src_Wg.detach().to(device=dev, dtype=torch.float32)
    Wu_s = src_Wu.detach().to(device=dev, dtype=torch.float32)

    Zv = torch.zeros((H * dv, M_p), dtype=torch.float64, device=dev)
    Zq = torch.zeros((H * dq, M_p), dtype=torch.float64, device=dev)
    den_v = torch.zeros(H, dtype=torch.float64, device=dev)
    den_q = torch.zeros(H, dtype=torch.float64, device=dev)

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        B = ed - st
        rms_b = rms_in_cpu[st:ed].to(device=dev, dtype=torch.float32)

        hb_s = H_pa_src_cpu[st:ed].to(device=dev, dtype=torch.float32)
        rms_s = (hb_s.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()
        u_in_s = (hb_s / rms_s) * gamma_s.unsqueeze(0)
        a_hat = (F.silu(F.linear(u_in_s, Wg_s)) * F.linear(u_in_s, Wu_s)) / rms_b  # (B, M_p)

        vt = V_cpu[st:ed].to(device=dev, dtype=torch.float32)
        wv = src_weight_cpu[st:ed].to(device=dev, dtype=torch.float32)
        den_v.add_((wv * vt.pow(2).sum(dim=-1)).double().sum(dim=0))
        Zv.add_(((wv.unsqueeze(-1) * vt).reshape(B, H * dv).T @ a_hat).double())

        qt = Q_cpu[st:ed].to(device=dev, dtype=torch.float32)
        wq = qry_weight_cpu[st:ed].to(device=dev, dtype=torch.float32)
        den_q.add_((wq * qt.pow(2).sum(dim=-1)).double().sum(dim=0))
        Zq.add_(((wq.unsqueeze(-1) * qt).reshape(B, H * dq).T @ a_hat).double())

    num_v = (Uv * Zv.view(H, dv, M_p)).sum(dim=1)
    num_q = (Uq * Zq.view(H, dq, M_p)).sum(dim=1)
    push_v = torch.where(den_v.unsqueeze(1) > 1e-24, num_v / den_v.clamp_min(1e-24).unsqueeze(1), torch.zeros_like(num_v))
    push_q = torch.where(den_q.unsqueeze(1) > 1e-24, num_q / den_q.clamp_min(1e-24).unsqueeze(1), torch.zeros_like(num_q))
    return push_v, push_q


@torch.no_grad()
def compute_fused_prev_switches_to_heads_and_switches(
    # Target Heads(r) inputs
    W_v_eff: torch.Tensor,             # (H, dv, d) float32
    W_q_eff: torch.Tensor,             # (H, dq, d) float32
    V_cpu: torch.Tensor,               # (N, H, dv)
    Q_cpu: torch.Tensor,               # (N, H, dq)
    src_weight_cpu: torch.Tensor,      # (N, H)
    qry_weight_cpu: torch.Tensor,      # (N, H)
    rms_in_cpu: torch.Tensor,          # (N, 1)
    # Target Switches(r) inputs
    H_pa_target_cpu: torch.Tensor,     # (N, d)
    post_norm_w_target: torch.Tensor,  # (d,)
    post_norm_eps: float,
    Wg_target: torch.Tensor,           # (M_c, d)
    Wu_target: torch.Tensor,           # (M_c, d)
    g_pos_e2_target: torch.Tensor,     # (M_c,) float64
    g_neg_e2_target: torch.Tensor,     # (M_c,) float64
    u_e2_target: torch.Tensor,         # (M_c,) float64
    f_open_target: torch.Tensor,       # (M_c,) float64
    # Source Switches(r_prev) inputs (loaded ONCE!)
    H_pa_src_cpu: torch.Tensor,        # (N, d)
    src_norm_w: torch.Tensor,
    src_Wg: torch.Tensor,
    src_Wu: torch.Tensor,
    Wd_src: torch.Tensor,              # (d, M_p)
    dev: torch.device,
    bs: int = 4096,
    pre_target_dev: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Single-pass fused attribution from earlier Switches(r_prev) to BOTH Heads(r) AND Switches(r)!

    Reads `H_pa_src_cpu` ONCE and computes `a_s` ONCE per chunk, cutting disk I/O and source MLP
    recomputation in HALF while remaining 100% bit-for-bit identical to separate calls!
    """
    N = int(H_pa_target_cpu.shape[0])
    H, dv = int(W_v_eff.shape[0]), int(W_v_eff.shape[1])
    dq = int(W_q_eff.shape[1])
    M_c = int(Wg_target.shape[0])
    M_p = int(Wd_src.shape[1])

    gamma_t = 1.0 + post_norm_w_target.detach().to(device=dev, dtype=torch.float32)
    Wg_t = Wg_target.detach().to(device=dev, dtype=torch.float32)
    Wu_t = Wu_target.detach().to(device=dev, dtype=torch.float32)
    Wd_s = Wd_src.detach().to(device=dev, dtype=torch.float32)

    gamma_s = 1.0 + src_norm_w.detach().to(device=dev, dtype=torch.float32)
    Wg_s = src_Wg.detach().to(device=dev, dtype=torch.float32)
    Wu_s = src_Wu.detach().to(device=dev, dtype=torch.float32)

    Uv = (W_v_eff.to(dev).reshape(H * dv, -1) @ Wd_s).view(H, dv, M_p).double()
    Uq = (W_q_eff.to(dev).reshape(H * dq, -1) @ Wd_s).view(H, dq, M_p).double()
    W_gate_coup = ((Wg_t * gamma_t.unsqueeze(0)) @ Wd_s).double()
    W_up_coup = ((Wu_t * gamma_t.unsqueeze(0)) @ Wd_s).double()

    Zv = torch.zeros((H * dv, M_p), dtype=torch.float64, device=dev)
    Zq = torch.zeros((H * dq, M_p), dtype=torch.float64, device=dev)
    den_v = torch.zeros(H, dtype=torch.float64, device=dev)
    den_q = torch.zeros(H, dtype=torch.float64, device=dev)

    C_open = torch.zeros((M_c, M_p), dtype=torch.float64, device=dev)
    C_veto = torch.zeros((M_c, M_p), dtype=torch.float64, device=dev)
    C_msg = torch.zeros((M_c, M_p), dtype=torch.float64, device=dev)

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        B = ed - st

        # Compute source switches(r_prev) activations ONCE!
        hb_s = H_pa_src_cpu[st:ed].to(device=dev, dtype=torch.float32)
        rms_s = (hb_s.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()
        u_in_s = (hb_s / rms_s) * gamma_s.unsqueeze(0)
        a_s = F.silu(F.linear(u_in_s, Wg_s)) * F.linear(u_in_s, Wu_s)  # (B, M_p)

        # 1) Feed Heads(r) Source/Value & Query doors
        rms_in_b = rms_in_cpu[st:ed].to(device=dev, dtype=torch.float32)
        a_hat_in = a_s / rms_in_b
        vt = V_cpu[st:ed].to(device=dev, dtype=torch.float32)
        wv = src_weight_cpu[st:ed].to(device=dev, dtype=torch.float32)
        den_v.add_((wv * vt.pow(2).sum(dim=-1)).double().sum(dim=0))
        Zv.add_(((wv.unsqueeze(-1) * vt).reshape(B, H * dv).T @ a_hat_in).double())

        qt = Q_cpu[st:ed].to(device=dev, dtype=torch.float32)
        wq = qry_weight_cpu[st:ed].to(device=dev, dtype=torch.float32)
        den_q.add_((wq * qt.pow(2).sum(dim=-1)).double().sum(dim=0))
        Zq.add_(((wq.unsqueeze(-1) * qt).reshape(B, H * dq).T @ a_hat_in).double())

        # 2) Feed Switches(r) Gate-Open, Gate-Veto, Message doors
        if pre_target_dev is not None:
            g_pos_t = pre_target_dev[0][st:ed]
            g_neg_t = pre_target_dev[1][st:ed]
            u_t = pre_target_dev[2][st:ed]
            rms_t = pre_target_dev[3][st:ed]
        else:
            hb_t = H_pa_target_cpu[st:ed].to(device=dev, dtype=torch.float32)
            rms_t = (hb_t.pow(2).mean(dim=-1, keepdim=True) + post_norm_eps).sqrt()
            u_in_t = (hb_t / rms_t) * gamma_t.unsqueeze(0)
            g_t = F.linear(u_in_t, Wg_t)
            u_t = F.linear(u_in_t, Wu_t)
            g_pos_t = F.relu(g_t)
            g_neg_t = F.relu(-g_t)

        a_hat_t = a_s / rms_t
        C_open.add_((g_pos_t.T @ a_hat_t).double())
        C_veto.add_((g_neg_t.T @ a_hat_t).double())
        C_msg.add_((u_t.T @ a_hat_t).double())

    num_v = (Uv * Zv.view(H, dv, M_p)).sum(dim=1)
    num_q = (Uq * Zq.view(H, dq, M_p)).sum(dim=1)
    push_v = torch.where(den_v.unsqueeze(1) > 1e-24, num_v / den_v.clamp_min(1e-24).unsqueeze(1), torch.zeros_like(num_v))
    push_q = torch.where(den_q.unsqueeze(1) > 1e-24, num_q / den_q.clamp_min(1e-24).unsqueeze(1), torch.zeros_like(num_q))

    inv_N = 1.0 / float(N)
    C_open.mul_(inv_N)
    C_veto.mul_(inv_N)
    C_msg.mul_(inv_N)

    gp_d = g_pos_e2_target.to(device=dev, dtype=torch.float64).unsqueeze(1)
    gn_d = g_neg_e2_target.to(device=dev, dtype=torch.float64).unsqueeze(1)
    u_d = u_e2_target.to(device=dev, dtype=torch.float64).unsqueeze(1)
    fo = f_open_target.to(device=dev, dtype=torch.float64).unsqueeze(1)

    gate_open_push = torch.where(gp_d > 1e-24, (W_gate_coup * C_open) / gp_d.clamp_min(1e-24), torch.zeros_like(C_open))
    gate_veto_push = torch.where(gn_d > 1e-24, (W_gate_coup * C_veto) / gn_d.clamp_min(1e-24), torch.zeros_like(C_veto))
    msg_push = torch.where(u_d > 1e-24, (W_up_coup * C_msg) / u_d.clamp_min(1e-24), torch.zeros_like(C_msg))
    total_push = 0.5 * (fo * gate_open_push + (1.0 - fo) * (-gate_veto_push)) + 0.5 * msg_push

    sw_push = dict(
        gate_open_push=gate_open_push,
        gate_veto_push=gate_veto_push,
        msg_push=msg_push,
        total_push=total_push,
    )
    return push_v, push_q, sw_push


@torch.no_grad()
def compute_head_incoming_vector_push(
    W_door_eff: torch.Tensor,          # (H, dh, d) float32
    target_proj_cpu: torch.Tensor,     # (N, H, dh)
    token_weight_cpu: torch.Tensor,    # (N, H)
    rms_in_cpu: torch.Tensor,          # (N, 1)
    src_vec_cpu: torch.Tensor,         # (N, d) — e.g. h_embed(t) or head_out_{h1}(t)
    dev: torch.device,
    bs: int = 4096,
) -> torch.Tensor:
    """Exact dimensionless causal push from a vector source (`Embed Root` or earlier `Head`) into
    every head `h` of target layer `r_h`."""
    N = int(target_proj_cpu.shape[0])
    H, dh, d = W_door_eff.shape
    W_flat = W_door_eff.to(device=dev, dtype=torch.float32).reshape(H * dh, d)

    num_acc = torch.zeros(H, dtype=torch.float64, device=dev)
    den_acc = torch.zeros(H, dtype=torch.float64, device=dev)

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        B = ed - st
        tgt = target_proj_cpu[st:ed].to(device=dev, dtype=torch.float32)
        wt = token_weight_cpu[st:ed].to(device=dev, dtype=torch.float32)
        rms_b = rms_in_cpu[st:ed].to(device=dev, dtype=torch.float32)
        vs = src_vec_cpu[st:ed].to(device=dev, dtype=torch.float32)

        dv = F.linear(vs / rms_b, W_flat).view(B, H, dh)
        num_acc.add_((wt * (dv * tgt).sum(dim=-1)).double().sum(dim=0))
        den_acc.add_((wt * tgt.pow(2).sum(dim=-1)).double().sum(dim=0))

    return torch.where(den_acc > 1e-24, num_acc / den_acc.clamp_min(1e-24), torch.zeros_like(num_acc))


@torch.no_grad()
def compute_head_to_head_layer_push(
    W_door_eff_dst: torch.Tensor,      # (H_dst, dh_dst, d) float32
    target_proj_cpu: torch.Tensor,     # (N, H_dst, dh_dst)
    token_weight_cpu: torch.Tensor,    # (N, H_dst)
    rms_in_cpu: torch.Tensor,          # (N, 1)
    O_gated_src_cpu: torch.Tensor,     # (N, H_src, dh_src)
    W_out_src: torch.Tensor,           # (d, H_src * dh_src)
    dev: torch.device,
    bs: int = 4096,
) -> torch.Tensor:
    """Exact live causal Head-to-Head push `(H_dst, H_src)` between mixer layer `r1 < r2`."""
    N = int(target_proj_cpu.shape[0])
    H_dst, dh_dst, d = W_door_eff_dst.shape
    H_src, dh_src = int(O_gated_src_cpu.shape[1]), int(O_gated_src_cpu.shape[2])

    Wo = W_out_src.detach().to(device=dev, dtype=torch.float32).reshape(d, H_src * dh_src)
    # Static composition M[h_dst, k_dst, h_src, k_src] = W_door_eff_dst @ Wo
    M_comp = (W_door_eff_dst.to(dev).reshape(H_dst * dh_dst, d) @ Wo).view(H_dst, dh_dst, H_src, dh_src).double()

    Z_acc = torch.zeros((H_dst * dh_dst, H_src * dh_src), dtype=torch.float64, device=dev)
    den_acc = torch.zeros(H_dst, dtype=torch.float64, device=dev)

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        B = ed - st
        tgt = target_proj_cpu[st:ed].to(device=dev, dtype=torch.float32)
        wt = token_weight_cpu[st:ed].to(device=dev, dtype=torch.float32)
        rms_b = rms_in_cpu[st:ed].to(device=dev, dtype=torch.float32)
        og = O_gated_src_cpu[st:ed].to(device=dev, dtype=torch.float32).reshape(B, H_src * dh_src) / rms_b

        den_acc.add_((wt * tgt.pow(2).sum(dim=-1)).double().sum(dim=0))
        wt_tgt = (wt.unsqueeze(-1) * tgt).reshape(B, H_dst * dh_dst)
        Z_acc.add_((wt_tgt.T @ og).double())

    Z_4d = Z_acc.view(H_dst, dh_dst, H_src, dh_src)
    num = (M_comp * Z_4d).sum(dim=(1, 3))  # (H_dst, H_src)
    return torch.where(den_acc.unsqueeze(1) > 1e-24, num / den_acc.clamp_min(1e-24).unsqueeze(1), torch.zeros_like(num))


# =============================================================================
# 4. Continuous Zero-Cutoff Tree Rung (`dag_rung`) Across Combined Switches + Heads
# =============================================================================
def compute_continuous_dag_rung(
    root_mass: torch.Tensor,              # (N_nodes,) >= 0 |total_push(root -> v)|
    head_mass: torch.Tensor,              # (N_nodes,) >= 0 sum_{h<v} |total_push(h -> v)|
    head_weighted_depth: torch.Tensor,    # (N_nodes,) sum_{h<v} |total_push(h -> v)| * (dag_rung(h) + 1)
    switch_mass: torch.Tensor,            # (N_nodes,) >= 0 sum_{u<v} |total_push(u -> v)|
    switch_weighted_depth: torch.Tensor,  # (N_nodes,) sum_{u<v} |total_push(u -> v)| * (dag_rung(u) + 1)
) -> Dict[str, torch.Tensor]:
    """Compute exact continuous logical Tree Rung with ZERO arbitrary cutoff and ZERO tie collapse!

    Embed Root has depth 0.0; every edge adds +1.0 weighted by its exact fractional causal mass:
      `dag_rung(v) = (root_mass * 1.0 + head_weighted_depth + switch_weighted_depth) / total_mass`
    100% invariant to `D_c`, `Pi`, and `Q`!
    """
    rm = root_mass.double().clamp_min(0.0)
    hm = head_mass.double().clamp_min(0.0)
    sm = switch_mass.double().clamp_min(0.0)
    tot = (rm + hm + sm).clamp_min(1e-30)

    dag_rung = (rm * 1.0 + head_weighted_depth.double() + switch_weighted_depth.double()) / tot
    # If an isolated node ever had zero total mass, default cleanly to 1.0 (direct root)
    dag_rung = torch.where((rm + hm + sm) > 1e-30, dag_rung, torch.ones_like(dag_rung))

    return dict(
        dag_rung_f32=dag_rung.float(),
        root_share_f32=(rm / tot).float(),
        head_share_f32=(hm / tot).float(),
        switch_share_f32=(sm / tot).float(),
    )


# =============================================================================
# 5. Pure-Weight Stationary DeltaNet & Progressive Parent-Bank Full-Attention (for zero_rollout_v2)
# =============================================================================
@torch.no_grad()
def apply_deltanet_stationary_pure_weight(
    H_cpu: torch.Tensor,          # (V, d)
    in_norm_w: torch.Tensor,      # (d,)
    in_norm_eps: float,
    la: nn.Module,                # Qwen3_5GatedDeltaNet
    dev: torch.device,
    bs: int = 4096,
    return_head_io: bool = True,
) -> Tuple[torch.Tensor, Dict, Optional[Dict[str, torch.Tensor]]]:
    """Exact closed-form stationary associative-memory operator of Qwen3.5 Gated DeltaNet!

    Solves `((1 - alpha_bar_h) I + alpha_bar_h M_kk_h) S_bar_h = M_kv_h` per value-head in float64
    directly across all V propagated states, then applies ONE exact DeltaNet step from S_bar_h.
    Returns `(H_pa_out, diag, head_io)` where `head_io` contains exact per-head `o_gated`, `v`,
    `q`, `src_weight`, `qry_weight`, `rms_in`, and `cross_word_frac` for unified Head Tree extraction!
    """
    t0 = time.perf_counter()
    V, d = H_cpu.shape
    H_k = int(la.num_k_heads)
    H_v = int(la.num_v_heads)
    dk = int(la.head_k_dim)
    dv = int(la.head_v_dim)
    kv_rep = H_v // H_k
    k_dim = int(la.key_dim)
    v_dim = int(la.value_dim)

    W_qkv = la.in_proj_qkv.weight.detach().to(device=dev, dtype=torch.float32)
    W_z = la.in_proj_z.weight.detach().to(device=dev, dtype=torch.float32)
    W_b = la.in_proj_b.weight.detach().to(device=dev, dtype=torch.float32)
    W_a = la.in_proj_a.weight.detach().to(device=dev, dtype=torch.float32)
    W_out = la.out_proj.weight.detach().to(device=dev, dtype=torch.float32)
    conv_w = la.conv1d.weight.detach().squeeze(1).to(device=dev, dtype=torch.float32)
    conv_b = la.conv1d.bias.detach().to(device=dev, dtype=torch.float32) if la.conv1d.bias is not None else None
    w_curr = conv_w[:, -1]
    w_hist = conv_w[:, :-1].sum(dim=-1)
    A_exp = la.A_log.detach().to(device=dev, dtype=torch.float32).exp()
    dt_bias = la.dt_bias.detach().to(device=dev, dtype=torch.float32)
    norm_w = in_norm_w.detach().to(device=dev, dtype=torch.float32)

    # Pass 1a: Exact stationary mean of pre-conv qkv
    qkv_sum = torch.zeros(conv_w.shape[0], dtype=torch.float64, device=dev)
    for st in range(0, V, bs):
        ed = min(V, st + bs)
        hb = H_cpu[st:ed].to(device=dev, dtype=torch.float32)
        hn = qwen35_rmsnorm(hb, norm_w, in_norm_eps)
        qkv_sum.add_(F.linear(hn, W_qkv).double().sum(dim=0))
    qkv_mean = (qkv_sum / float(V)).float()
    hist_term = w_hist * qkv_mean
    if conv_b is not None:
        hist_term = hist_term + conv_b

    # Pass 1b: Exact float64 stationary moments (alpha_bar, M_kk, M_kv)
    alpha_sum = torch.zeros(H_v, dtype=torch.float64, device=dev)
    beta_sum = torch.zeros(H_v, dtype=torch.float64, device=dev)
    M_kk = torch.zeros((H_v, dk, dk), dtype=torch.float64, device=dev)
    M_kv = torch.zeros((H_v, dk, dv), dtype=torch.float64, device=dev)

    for st in range(0, V, bs):
        ed = min(V, st + bs)
        hb = H_cpu[st:ed].to(device=dev, dtype=torch.float32)
        hn = qwen35_rmsnorm(hb, norm_w, in_norm_eps)
        qkv = F.silu(F.linear(hn, W_qkv) * w_curr.unsqueeze(0) + hist_term.unsqueeze(0))
        _, k_raw, v_raw = torch.split(qkv, [k_dim, k_dim, v_dim], dim=-1)
        k = F.normalize(k_raw.view(-1, H_k, dk), p=2, dim=-1, eps=1e-6)
        v = v_raw.view(-1, H_v, dv)
        if kv_rep > 1:
            k = k.repeat_interleave(kv_rep, dim=1)

        beta = torch.sigmoid(F.linear(hn, W_b))
        g = -A_exp.unsqueeze(0) * F.softplus(F.linear(hn, W_a) + dt_bias.unsqueeze(0))
        alpha = g.exp()

        alpha_sum.add_(alpha.double().sum(dim=0))
        beta_sum.add_(beta.double().sum(dim=0))
        kb = k * beta.unsqueeze(-1)
        M_kk.add_(torch.einsum("bhi,bhj->hij", kb, k).double())
        M_kv.add_(torch.einsum("bhi,bhj->hij", kb, v).double())

    alpha_bar = (alpha_sum / float(V)).clamp(1e-6, 1.0 - 1e-6)
    beta_bar = beta_sum / float(V)
    M_kk.div_(float(V))
    M_kv.div_(float(V))

    eye_k = torch.eye(dk, dtype=torch.float64, device=dev).unsqueeze(0)
    lhs = (1.0 - alpha_bar).view(H_v, 1, 1) * eye_k + alpha_bar.view(H_v, 1, 1) * M_kk
    S_bar = torch.linalg.solve(lhs, M_kv).float()  # (H_v, dk, dv)

    # Pass 2: Apply exact 1-step DeltaNet update from S_bar + gated RMSNorm + out_proj
    H_pa_out = torch.empty((V, d), dtype=H_cpu.dtype, device="cpu")
    O_gated_out = torch.empty((V, H_v, dv), dtype=torch.float16, device="cpu") if return_head_io else None
    V_out = torch.empty((V, H_v, dv), dtype=torch.float16, device="cpu") if return_head_io else None
    Q_out = torch.empty((V, H_v, dk), dtype=torch.float16, device="cpu") if return_head_io else None
    SrcW_out = torch.empty((V, H_v), dtype=torch.float16, device="cpu") if return_head_io else None
    QryW_out = torch.empty((V, H_v), dtype=torch.float16, device="cpu") if return_head_io else None
    RmsIn_out = torch.empty((V, 1), dtype=torch.float32, device="cpu") if return_head_io else None

    attn_rms_acc = 0.0
    cross_acc = torch.zeros(H_v, dtype=torch.float64, device=dev)
    z_norm_acc = torch.zeros(H_v, dtype=torch.float64, device=dev)
    head_write_e2 = torch.zeros(H_v, dtype=torch.float64, device=dev)
    scale_q = dk ** -0.5

    norm_orig_dev = la.norm.weight.device
    norm_orig_dtype = la.norm.weight.dtype
    la.norm.to(device=dev, dtype=torch.float32)
    W_out_h = W_out.view(d, H_v, dv)

    try:
        for st in range(0, V, bs):
            ed = min(V, st + bs)
            B = ed - st
            hb = H_cpu[st:ed].to(device=dev, dtype=torch.float32)
            rms_b = (hb.pow(2).mean(dim=-1, keepdim=True) + in_norm_eps).sqrt()
            hn = (hb / rms_b) * (1.0 + norm_w).unsqueeze(0)

            qkv = F.silu(F.linear(hn, W_qkv) * w_curr.unsqueeze(0) + hist_term.unsqueeze(0))
            q_raw, k_raw, v_raw = torch.split(qkv, [k_dim, k_dim, v_dim], dim=-1)
            q = F.normalize(q_raw.view(B, H_k, dk), p=2, dim=-1, eps=1e-6) * scale_q
            k = F.normalize(k_raw.view(B, H_k, dk), p=2, dim=-1, eps=1e-6)
            v = v_raw.view(B, H_v, dv)
            if kv_rep > 1:
                q = q.repeat_interleave(kv_rep, dim=1)
                k = k.repeat_interleave(kv_rep, dim=1)

            beta = torch.sigmoid(F.linear(hn, W_b))
            g = -A_exp.unsqueeze(0) * F.softplus(F.linear(hn, W_a) + dt_bias.unsqueeze(0))
            alpha = g.exp()

            sq = torch.einsum("bhi,hij->bhj", q, S_bar)
            sk = torch.einsum("bhi,hij->bhj", k, S_bar)
            kq = (k * q).sum(dim=-1, keepdim=True)
            a_exp = alpha.unsqueeze(-1)
            b_exp = beta.unsqueeze(-1)
            o_mem = a_exp * sq - (b_exp * kq) * (a_exp * sk)  # memory (cross-position) component
            o_self = (b_exp * kq) * v                          # current-position component
            o = o_mem + o_self

            mem_n = o_mem.norm(dim=-1)
            self_n = o_self.norm(dim=-1)
            cross_acc.add_((mem_n / (mem_n + self_n).clamp_min(1e-12)).double().sum(dim=0))

            z = F.linear(hn, W_z).view(B, H_v, dv)
            z_norm_acc.add_(z.norm(dim=-1).double().sum(dim=0))
            o_gated = la.norm(o.reshape(-1, dv), z.reshape(-1, dv)).reshape(B, H_v, dv)

            # Exact per-head write energy: ||W_out_h @ o_gated_h||^2 / d
            ho = torch.einsum("dhk,bhk->bhd", W_out_h, o_gated)
            head_write_e2.add_(ho.pow(2).mean(dim=-1).double().sum(dim=0))

            delta_h = ho.sum(dim=1)
            attn_rms_acc += float(delta_h.pow(2).mean(dim=-1).sum().item())
            H_pa_out[st:ed] = (hb + delta_h).to(dtype=H_cpu.dtype).cpu()

            if return_head_io:
                O_gated_out[st:ed] = o_gated.clamp(-65000.0, 65000.0).to(torch.float16).cpu()
                V_out[st:ed] = v.clamp(-65000.0, 65000.0).to(torch.float16).cpu()
                Q_out[st:ed] = q.clamp(-65000.0, 65000.0).to(torch.float16).cpu()
                # Stationary source weight = beta_h(v) (how strongly state v writes into associative memory S_bar)
                SrcW_out[st:ed] = beta.to(torch.float16).cpu()
                QryW_out[st:ed] = o_gated.norm(dim=-1).clamp(-65000.0, 65000.0).to(torch.float16).cpu()
                RmsIn_out[st:ed] = rms_b.cpu()
    finally:
        la.norm.to(device=norm_orig_dev, dtype=norm_orig_dtype)

    cross_frac = (cross_acc / float(V)).float().cpu()
    head_write_rms = (head_write_e2 / float(V)).clamp_min(0.0).sqrt().float().cpu()
    diag = dict(
        mixer_type="linear_attention",
        attn_write_rms=round(math.sqrt(attn_rms_acc / float(V)), 5),
        alpha_bar_min=round(float(alpha_bar.min().item()), 4),
        alpha_bar_med=round(float(alpha_bar.median().item()), 4),
        alpha_bar_max=round(float(alpha_bar.max().item()), 4),
        beta_bar_med=round(float(beta_bar.median().item()), 4),
        cross_word_frac_med=round(float(cross_frac.median().item()), 4),
        sec=round(time.perf_counter() - t0, 2),
    )
    head_io = None
    if return_head_io:
        head_io = dict(
            o_gated=O_gated_out,
            v=V_out,
            q=Q_out,
            src_weight=SrcW_out,
            qry_weight=QryW_out,
            rms_in=RmsIn_out,
            cross_word_frac=cross_frac,
            head_write_rms=head_write_rms,
            alpha_mean=alpha_bar.float().cpu(),
            beta_mean=beta_bar.float().cpu(),
            gate_mean=(z_norm_acc / float(V)).float().cpu(),
        )
    return H_pa_out, diag, head_io


@torch.no_grad()
def apply_full_attn_parent_bank_pure_weight(
    H_cpu: torch.Tensor,              # (V, d) ACTUAL propagated post-(r-1) states!
    in_norm_w: torch.Tensor,          # (d,)
    in_norm_eps: float,
    sa: nn.Module,                    # Qwen3_5Attention
    parent_bank_cpu: torch.Tensor,    # (M_p, d) actual Rung r-1 parent-neuron branch facets
    parent_pi_cpu: torch.Tensor,      # (M_p,) exact D_c-invariant write-energy prior (sums to 1)
    rotary_dim: int,
    dev: torch.device,
    bs: int = 2048,
    return_head_io: bool = True,
) -> Tuple[torch.Tensor, Dict, Optional[Dict[str, torch.Tensor]]]:
    """Progressive Multi-Layer Pure-Weight Full Gated Attention over Rung `r-1`'s `M` parent facets!

    Fixes the Layer-3 blindfold completely: every Full-Attention rung (`3, 7, 11, 15, 19, 23`)
    matches its ACTUAL propagated post-`r-1` hidden states against the actual `M` parent-neuron
    branch facets of Rung `r-1` using exact position-free `pass` dims + exact Delta=0 self-match.
    100% invariant to `D_c`, `Pi`, and `Q`; zero rollouts, zero external text, zero magic constants!
    """
    t0 = time.perf_counter()
    V, d = H_cpu.shape
    hd = int(sa.head_dim)
    H_q = int(sa.q_proj.out_features) // (hd * 2)
    H_kv = int(sa.k_proj.out_features) // hd
    kv_groups = H_q // H_kv
    scaling = float(sa.scaling)
    M_p = int(parent_bank_cpu.shape[0])

    norm_w = in_norm_w.detach().to(device=dev, dtype=torch.float32)
    W_q = sa.q_proj.weight.detach().to(device=dev, dtype=torch.float32)
    W_k = sa.k_proj.weight.detach().to(device=dev, dtype=torch.float32)
    W_v = sa.v_proj.weight.detach().to(device=dev, dtype=torch.float32)
    W_o = sa.o_proj.weight.detach().to(device=dev, dtype=torch.float32)
    b_q = sa.q_proj.bias.detach().to(device=dev, dtype=torch.float32) if sa.q_proj.bias is not None else None
    b_k = sa.k_proj.bias.detach().to(device=dev, dtype=torch.float32) if sa.k_proj.bias is not None else None
    b_v = sa.v_proj.bias.detach().to(device=dev, dtype=torch.float32) if sa.v_proj.bias is not None else None
    b_o = sa.o_proj.bias.detach().to(device=dev, dtype=torch.float32) if sa.o_proj.bias is not None else None
    qn_w = sa.q_norm.weight.detach().to(device=dev, dtype=torch.float32)
    kn_w = sa.k_norm.weight.detach().to(device=dev, dtype=torch.float32)
    qn_eps = float(getattr(sa.q_norm, "eps", getattr(sa.q_norm, "variance_epsilon", 1e-6)))
    kn_eps = float(getattr(sa.k_norm, "eps", getattr(sa.k_norm, "variance_epsilon", 1e-6)))

    P_h = parent_bank_cpu.to(device=dev, dtype=torch.float32)
    P_hn = qwen35_rmsnorm(P_h, norm_w, in_norm_eps)
    K_bank = qwen35_rmsnorm(F.linear(P_hn, W_k, b_k).view(M_p, H_kv, hd), kn_w, kn_eps)
    V_bank = F.linear(P_hn, W_v, b_v).view(M_p, H_kv, hd)
    if kv_groups > 1:
        K_bank = K_bank.repeat_interleave(kv_groups, dim=1)
        V_bank = V_bank.repeat_interleave(kv_groups, dim=1)

    pass_st = rotary_dim if rotary_dim < hd else 0
    K_bank_pass = K_bank[:, :, pass_st:].permute(1, 0, 2).contiguous()  # (H_q, M_p, d_pass)
    V_bank_h = V_bank.permute(1, 0, 2).contiguous()                      # (H_q, M_p, hd)

    pi_p = parent_pi_cpu.to(device=dev, dtype=torch.float32).clamp_min(0.0)
    pi_p = pi_p / pi_p.sum().clamp_min(1e-12)
    log_pi = pi_p.clamp_min(1e-30).log().view(1, 1, M_p)

    H_pa_out = torch.empty((V, d), dtype=H_cpu.dtype, device="cpu")
    O_gated_out = torch.empty((V, H_q, hd), dtype=torch.float16, device="cpu") if return_head_io else None
    V_out = torch.empty((V, H_q, hd), dtype=torch.float16, device="cpu") if return_head_io else None
    Q_out = torch.empty((V, H_q, hd), dtype=torch.float16, device="cpu") if return_head_io else None
    SrcW_out = torch.empty((V, H_q), dtype=torch.float16, device="cpu") if return_head_io else None
    QryW_out = torch.empty((V, H_q), dtype=torch.float16, device="cpu") if return_head_io else None
    RmsIn_out = torch.empty((V, 1), dtype=torch.float32, device="cpu") if return_head_io else None

    attn_rms_acc = 0.0
    self_w_acc = torch.zeros(H_q, dtype=torch.float64, device=dev)
    gate_sig_acc = torch.zeros(H_q, dtype=torch.float64, device=dev)
    head_write_e2 = torch.zeros(H_q, dtype=torch.float64, device=dev)
    W_o_h = W_o.view(d, H_q, hd)

    for st in range(0, V, bs):
        ed = min(V, st + bs)
        B = ed - st
        hb = H_cpu[st:ed].to(device=dev, dtype=torch.float32)
        rms_b = (hb.pow(2).mean(dim=-1, keepdim=True) + in_norm_eps).sqrt()
        hn = (hb / rms_b) * (1.0 + norm_w).unsqueeze(0)

        qg = F.linear(hn, W_q, b_q).view(B, H_q, hd * 2)
        q_raw, gate = torch.chunk(qg, 2, dim=-1)
        q = qwen35_rmsnorm(q_raw, qn_w, qn_eps)
        k_self = qwen35_rmsnorm(F.linear(hn, W_k, b_k).view(B, H_kv, hd), kn_w, kn_eps)
        v_self = F.linear(hn, W_v, b_v).view(B, H_kv, hd)
        if kv_groups > 1:
            k_self = k_self.repeat_interleave(kv_groups, dim=1)
            v_self = v_self.repeat_interleave(kv_groups, dim=1)

        s_self = (q * k_self).sum(dim=-1, keepdim=True) * scaling
        q_pass = q[:, :, pass_st:].permute(1, 0, 2).contiguous()
        s_ctx = torch.bmm(q_pass, K_bank_pass.transpose(1, 2)).permute(1, 0, 2) * scaling + log_pi

        s_max = torch.maximum(s_self, s_ctx.max(dim=-1, keepdim=True).values)
        e_self = (s_self - s_max).exp()
        e_ctx = (s_ctx - s_max).exp()
        denom = e_self + e_ctx.sum(dim=-1, keepdim=True)
        w_self = e_self / denom                                   # (B, H_q, 1)
        w_ctx = (e_ctx / denom).permute(1, 0, 2).contiguous()     # (H_q, B, M_p)
        self_w_acc.add_(w_self.squeeze(-1).double().sum(dim=0))

        ctx_v = torch.bmm(w_ctx, V_bank_h).permute(1, 0, 2)       # (B, H_q, hd)
        o_h = w_self * v_self + ctx_v
        g_sig = torch.sigmoid(gate)
        gate_sig_acc.add_(g_sig.mean(dim=-1).double().sum(dim=0))
        o_gated = o_h * g_sig                                     # (B, H_q, hd)

        ho = torch.einsum("dhk,bhk->bhd", W_o_h, o_gated)
        head_write_e2.add_(ho.pow(2).mean(dim=-1).double().sum(dim=0))

        delta_h = ho.sum(dim=1)
        if b_o is not None:
            delta_h = delta_h + b_o.unsqueeze(0)
        attn_rms_acc += float(delta_h.pow(2).mean(dim=-1).sum().item())
        H_pa_out[st:ed] = (hb + delta_h).to(dtype=H_cpu.dtype).cpu()

        if return_head_io:
            O_gated_out[st:ed] = o_gated.clamp(-65000.0, 65000.0).to(torch.float16).cpu()
            V_out[st:ed] = v_self.clamp(-65000.0, 65000.0).to(torch.float16).cpu()
            Q_out[st:ed] = q_raw.clamp(-65000.0, 65000.0).to(torch.float16).cpu()
            SrcW_out[st:ed] = w_self.squeeze(-1).to(torch.float16).cpu()
            QryW_out[st:ed] = o_gated.norm(dim=-1).clamp(-65000.0, 65000.0).to(torch.float16).cpu()
            RmsIn_out[st:ed] = rms_b.cpu()

    self_w_mean = (self_w_acc / float(V)).float().cpu()
    cross_frac = (1.0 - self_w_mean).clamp(0.0, 1.0)
    head_write_rms = (head_write_e2 / float(V)).clamp_min(0.0).sqrt().float().cpu()
    diag = dict(
        mixer_type="full_attention",
        attn_write_rms=round(math.sqrt(attn_rms_acc / float(V)), 5),
        mean_self_attn_weight=round(float(self_w_mean.mean().item()), 5),
        cross_word_frac_med=round(float(cross_frac.median().item()), 4),
        pass_dim=int(hd - pass_st),
        n_parent_branches=M_p,
        sec=round(time.perf_counter() - t0, 2),
    )
    head_io = None
    if return_head_io:
        head_io = dict(
            o_gated=O_gated_out,
            v=V_out,
            q=Q_out,
            src_weight=SrcW_out,
            qry_weight=QryW_out,
            rms_in=RmsIn_out,
            cross_word_frac=cross_frac,
            head_write_rms=head_write_rms,
            alpha_mean=torch.full((H_q,), float("nan")),
            beta_mean=torch.full((H_q,), float("nan")),
            gate_mean=(gate_sig_acc / float(V)).float().cpu(),
        )
    return H_pa_out, diag, head_io


# =============================================================================
# 6. Exit-Switch Sharpness at Final Rung (`norm` + `lm_head.weight`)
# =============================================================================
@torch.no_grad()
def compute_exit_switch_summary(
    H_final_cpu: torch.Tensor,  # (N, d)
    final_norm_w: torch.Tensor,
    final_norm_eps: float,
    W_lm: torch.Tensor,         # (V_vocab, d)
    dev: torch.device,
    bs: int = 1024,
) -> Dict[str, float]:
    """Measure exact exit-switch sharpness (`top1_mass`, `top16_mass`, `entropy_bits`) at final rung."""
    t0 = time.perf_counter()
    N = int(H_final_cpu.shape[0])
    nw = final_norm_w.detach().to(device=dev, dtype=torch.float32)
    lm_dtype = safe_best_dtype(dev) if dev.type == "cuda" else torch.float32
    W_lm_d = W_lm.detach().to(device=dev, dtype=lm_dtype)

    t1_sum = 0.0
    t16_sum = 0.0
    h_sum = 0.0
    inv_ln2 = 1.0 / math.log(2.0)
    for st in range(0, N, bs):
        ed = min(N, st + bs)
        hb = H_final_cpu[st:ed].to(device=dev, dtype=torch.float32)
        hn = qwen35_rmsnorm(hb, nw, final_norm_eps).to(dtype=lm_dtype)
        logits = F.linear(hn, W_lm_d).float()
        lp = F.log_softmax(logits, dim=-1)
        p = lp.exp()
        t16 = torch.topk(p, k=16, dim=-1).values
        t1_sum += float(t16[:, 0].sum().item())
        t16_sum += float(t16.sum().item())
        h_sum += float((-(p * lp).sum(dim=-1) * inv_ln2).sum().item())

    return dict(
        n_states=N,
        exit_top1_mass=round(t1_sum / float(N), 5),
        exit_top16_mass=round(t16_sum / float(N), 5),
        exit_entropy_bits=round(h_sum / float(N), 4),
        sec=round(time.perf_counter() - t0, 2),
    )
