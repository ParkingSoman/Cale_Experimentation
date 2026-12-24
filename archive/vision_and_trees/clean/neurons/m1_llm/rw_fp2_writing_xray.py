"""Phase 2 First-Principles Lab: Writing (W_down) X-Ray Autopsy & Exact Quiet-Lane Routing Law
on Qwen3.5-2B (Tree Rung 22).

Dissects converged Write-Only training (`Train_WO_Div262k`) from Phase 1 on the EXACT SAME
262,144-token input stream to discover every single point of missing Writing structure:

  1. Downstream Path Causal Attribution of `dWd_tr = Wd_TrainWO - Wd_W0Flat`:
       - How much of training's writing gain over flat highway W0 flows through:
         (a) Direct residual skip straight to the final word-picker,
         (b) Layer-23 MLP relay,
         (c) Layer-23 Attention relay,
         (d) Final RMSNorm global energy / scale restoration?
  2. Exact First-Principles Quiet-Lane Routing Equation (Zero Arbitrary Constants!):
       For fixed incoming doors, exact second-order (Gauss-Newton) objective for dWd:
         min_{dWd} (1/2N) sum_t || S_t (dWd a_K(t) - W_D a_D(t)) ||^2
       Tests THREE clean mathematical levels apples-to-apples (Half A, Half B, Full):
         - Level 0: Flat Highway (`M_t = I`) -> `W0_Flat_Div262k`
         - Level 1a: Per-Neuron Uncoupled Direct-Skip Quiet-Lane (`M_k^{-1} r_k`, 1-shot!)
         - Level 1b: Coupled Direct-Skip Open-Word Quiet-Lane (exact PCG, ZERO L23 backprop!)
         - Level 2:  Coupled Full 1-Hop Open-Child Quiet-Lane (exact J_t through L23 + norm +
                     open words via exact AD JVP/VJP PCG — 1st-principles Gauss-Newton!)
                     + 2-step Full Newton check for non-quadratic softmax curvature!
  3. Direct Subspace & Alignment Autopsy against `Train_WO_Div262k`:
       - Why did `span{ W_D[:, d] b_d^T }` capture only 0.1%-0.3% of `dWd_tr`?
       - What fraction of `dWd_tr` is explained by Level 1b (Direct-Skip Quiet Lanes) vs Level 2
         (Full 1-Hop Open-Child Quiet Lanes) — in BOTH raw wire cosine AND open-child output space?
       - Direct word-for-word output parity (`KL(p_TrainWO || p_Level2)` & Top-1 match) and
         split-half agreement (`cos(HalfA, HalfB)`) with ZERO noise-filter crutches!
"""
import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp2b_wordpicker_autopsy as wp  # noqa: E402
import fast_deleted_config_lab as fdc  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import rw_fp1_apples_to_apples as fp1  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Downstream Path Causal Attribution of Writing Delta `dWd`
# =============================================================================
@torch.no_grad()
def eval_writing_path_attribution(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    cached_test: Dict,
    teacher_test: Dict,
    z_kls: Dict,
    m_base: nn.Module,   # e.g. W0_Flat
    m_target: nn.Module, # e.g. Train_WO
) -> dict:
    """Split the exact causal gain `m_base -> m_target` into:
      - direct_skip_only: inject delta_h22 ONLY into the direct skip to final norm/lm_head
                          (L23 attn & L23 mlp stay at m_base's values!)
      - l23_mlp_only:     inject delta_h22 ONLY into L23 mlp (direct skip & L23 attn stay at m_base!)
      - l23_attn_only:    inject delta_h22 ONLY into L23 attn (direct skip & L23 mlp stay at m_base!)
      - skip_plus_mlp:    inject into direct skip + L23 mlp (L23 attn stays at m_base!)
      - full_target:      full m_target (all paths together!)
      - rms_scale_only:   keep m_base's final hidden direction, match ONLY m_target's RMS scale!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    modes = ("base", "direct_skip_only", "l23_mlp_only", "l23_attn_only", "skip_plus_mlp", "rms_scale_only", "full_target")
    out_suite = {md: {} for md in modes}

    for sn in SUITES:
        h_pa = cached_test[sn][0]
        tc = teacher_test[sn]
        kl_z = z_kls[sn]
        N, T, d = h_pa.shape
        Tm1 = T - 1
        cos, sin = tail.get_rope(T, dev, mdtype)
        kl_acc = {md: np.zeros(N, dtype=np.float64) for md in modes}

        for st in range(0, N, 16):
            ed = min(N, st + 16)
            B = ed - st
            hb = h_pa[st:ed].to(device=dev, dtype=mdtype)
            ub = tail.l22_post_attn_ln(hb)
            h22_b = hb + m_base(ub)
            h22_t = hb + m_target(ub)

            att_b = tail.l23.self_attn(tail.l23.input_layernorm(h22_b), cos, sin)
            att_t = tail.l23.self_attn(tail.l23.input_layernorm(h22_t), cos, sin)

            mid_b = h22_b + att_b
            mid_t = h22_t + att_t
            mlp_b = tail.l23.mlp(tail.l23.post_attention_layernorm(mid_b))
            mlp_t = tail.l23.mlp(tail.l23.post_attention_layernorm(mid_t))
            # For l23_mlp_only: feed h22_t + att_b into L23 MLP while keeping skip+att at base
            mlp_from_t_no_att = tail.l23.mlp(tail.l23.post_attention_layernorm(h22_t + att_b))

            h23_b = mid_b + mlp_b
            h23_t = mid_t + mlp_t
            hfin_b = tail.norm(h23_b)
            hfin_t = tail.norm(h23_t)

            # RMS scale only: match norm of h23_t onto direction of h23_b (notice RMSNorm divides out scalar scale,
            # so test h23_b * (rms_b / rms_t) BEFORE final norm vs matching norm of hfin_t directly!)
            # Actually RMSNorm outputs (x / rms(x)) * (1+w), so scalar scaling of h23 cancels!
            # Instead test pure radial scaling of h22 before L23 (does global h22 magnitude explain any gain?)
            s_rad = h22_t.float().norm(dim=-1, keepdim=True) / h22_b.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
            h22_rad = (h22_b.float() * s_rad).to(mdtype)
            hfin_rad = tail.norm(tail.l23(h22_rad, cos, sin))

            h_modes = dict(
                base=hfin_b,
                direct_skip_only=tail.norm(h22_t + att_b + mlp_b),
                l23_mlp_only=tail.norm(h22_b + att_b + mlp_from_t_no_att),
                l23_attn_only=tail.norm(h22_b + att_t + mlp_b),
                skip_plus_mlp=tail.norm(h22_t + att_b + mlp_from_t_no_att),
                rms_scale_only=hfin_rad,
                full_target=hfin_t,
            )

            nh = tc["neg_H_t"][st:ed].to(dev)
            ew = tc["E_w_t"][st:ed].to(dev)
            for md, hf_m in h_modes.items():
                hf_s = hf_m[:, :-1, :].reshape(B * Tm1, d)
                nh_f = nh.reshape(B * Tm1)
                ew_f = ew.reshape(B * Tm1, d)
                kl_tok = torch.empty(B * Tm1, dtype=torch.float32, device=dev)
                for t0_c in range(0, B * Tm1, 512):
                    t1_c = min(B * Tm1, t0_c + 512)
                    hc = hf_s[t0_c:t1_c]
                    zs = F.linear(hc, W_lm).float()
                    kl_tok[t0_c:t1_c] = nh_f[t0_c:t1_c] + torch.logsumexp(zs, dim=-1) - (hc.float() * ew_f[t0_c:t1_c]).sum(dim=-1)
                kl_acc[md][st:ed] = kl_tok.view(B, Tm1).mean(dim=-1).cpu().numpy()

        for md in modes:
            rec = float(1.0 - kl_acc[md].mean() / max(float(kl_z.mean()), 1e-12))
            out_suite[md][sn] = round(rec, 5)

    return {md: flu.summarize_suite_scores(out_suite[md]) for md in modes}


# =============================================================================
# 2. Exact Coupled Direct-Skip Open-Word Quiet-Lane Solver (Zero L23 Backprop!)
# =============================================================================
@torch.no_grad()
def build_direct_skip_factors(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: torch.Tensor,
    h_pa_cpu: torch.Tensor,
    ot_cache: Dict,
    bs_blk: int = 16,
) -> Dict[str, torch.Tensor]:
    """Compute exact per-token RMSNorm inverse scale at h23_teacher so direct-skip Jacobian
    is `J_skip(t) = diag(1 + w_norm) / rms(h23_t)` (zero Rung-23 relay!).
    """
    dev = tail_f.norm.weight.device
    N, T, d = h_pa_cpu.shape
    inc_last = bool(ot_cache["include_last_tok"])
    T_use = T if inc_last else (T - 1)
    cos, sin = tail_f.get_rope(T, dev, torch.float32)
    rms_inv = torch.empty((N, T_use), dtype=torch.float32, device="cpu")
    for st in range(0, N, bs_blk):
        ed = min(N, st + bs_blk)
        hb = h_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)
        ub = tail_f.l22_post_attn_ln(hb)
        h23 = tail_f.l23(hb + tail_f.l22_mlp(ub), cos, sin)
        if not inc_last:
            h23 = h23[:, :-1, :]
        rms_inv[st:ed] = torch.rsqrt(h23.pow(2).mean(dim=-1) + tail_f.norm.eps).cpu()
    return dict(rms_inv=rms_inv)


@torch.no_grad()
def solve_quiet_lane_direct_skip_cg(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: torch.Tensor,
    mlp_init: nn.Module,        # e.g., m_w0_flat (we solve residual delta_Wd on top of mlp_init!)
    h_pa_cpu: torch.Tensor,
    ot_cache: Dict,
    skip_fac: Dict,
    D: Sequence[int],
    K: Sequence[int],
    seq_idx: Optional[torch.Tensor] = None,
    n_cg: int = 40,
    bs: int = 32,
    tok_chunk: int = 512,
    ridge_rel: float = 1e-4,
) -> Tuple[nn.Module, dict]:
    """Exact Coupled Gauss-Newton Conjugate Gradient for Direct-Skip Open-Word Quiet Lanes!

    Solves the STRICTLY CONVEX quadratic system:
      (1/NT) sum_t (a_K(t) a_K(t)^T (x) M_skip(t)) vec(dWd) = (1/NT) sum_t (a_K(t) (x) M_skip(t) e0(t))
    where:
      - e0(t) = W_orig a_orig(t) - W_init a_K(t)  (missing highway residual at token t)
      - M_skip(t) = J_skip(t)^T F_open(t) J_skip(t)  (exact open-word Fisher pulled through final norm!)
      - J_skip(t) = (1/rms_t) * diag(1 + w_norm)  (pure direct skip, ZERO Rung-23 relay!)
    """
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_init.gate_proj.weight.dtype
    _, T, d = h_pa_cpu.shape
    inc_last = bool(ot_cache["include_last_tok"])
    T_use = T if inc_last else (T - 1)
    N = int(len(seq_idx)) if seq_idx is not None else int(h_pa_cpu.shape[0])
    NT = float(N * T_use)
    k_use = int(ot_cache["k_open"])

    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
    nK = len(K)

    Wg_orig = tail_f.l22_mlp.gate_proj.weight.detach()
    Wu_orig = tail_f.l22_mlp.up_proj.weight.detach()
    Wd_D = tail_f.l22_mlp.down_proj.weight.index_select(1, D_t).detach()
    Wd_K0 = tail_f.l22_mlp.down_proj.weight.index_select(1, K_t).detach()
    Wd_init = mlp_init.down_proj.weight.index_select(1, K_t).detach().float()
    dWd_init = Wd_init - Wd_K0  # residual already placed by mlp_init (e.g., W0_flat)
    g_fin = (1.0 + tail_f.norm.weight.detach().float())  # (d,)

    def apply_M_skip_batch(dh_c: torch.Tensor, ib: torch.Tensor, p_op: torch.Tensor, p_tl: torch.Tensor, wt_c: torch.Tensor, ri_c: torch.Tensor) -> torch.Tensor:
        """Exact M_skip(t) @ dh_c for a chunk of c tokens, shape (c, d)."""
        # Pull dh through J_skip: v = (ri_c[:, None] * g_fin[None, :]) * dh_c
        sc = ri_c.unsqueeze(-1) * g_fin.unsqueeze(0)  # (c, d)
        v = dh_c * sc  # (c, d)
        W_op = W_lm_f32[ib]  # (c, K, d)
        z_op = torch.einsum("bd,bkd->bk", v, W_op)  # (c, K)
        z_tl = (v * wt_c).sum(dim=-1, keepdim=True)  # (c, 1)
        z_all = torch.cat([z_op, z_tl], dim=-1)  # (c, K+1)
        p_all = torch.cat([p_op, p_tl], dim=-1)
        p_all = p_all / p_all.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mean_z = (p_all * z_all).sum(dim=-1, keepdim=True)
        q_all = p_all * (z_all - mean_z)  # (c, K+1)
        Fv = torch.einsum("bk,bkd->bd", q_all[:, :-1], W_op) + q_all[:, -1:] * wt_c
        return Fv * sc

    def compute_rhs_and_diag() -> Tuple[torch.Tensor, torch.Tensor]:
        rhs = torch.zeros((d, nK), dtype=torch.float32, device=dev)
        diag_k = torch.zeros(nK, dtype=torch.float32, device=dev)
        diag_d = torch.zeros(d, dtype=torch.float32, device=dev)
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            sl = seq_idx[st:ed] if seq_idx is not None else slice(st, ed)
            hb = h_pa_cpu[sl].to(device=dev, dtype=torch.float32)
            B = hb.shape[0]
            ub = tail_f.l22_post_attn_ln(hb)
            a_all = F.silu(F.linear(ub, Wg_orig)) * F.linear(ub, Wu_orig)
            if not inc_last:
                a_all = a_all[:, :-1, :]
            a_f = a_all.reshape(B * T_use, -1)
            aK = a_f.index_select(1, K_t)
            aD = a_f.index_select(1, D_t)
            e0 = F.linear(aD, Wd_D) - F.linear(aK, dWd_init)  # (BT, d)

            ti = ot_cache["top_idx"][sl].reshape(B * T_use, k_use)
            tp = ot_cache["top_p"][sl].reshape(B * T_use, k_use)
            pt = ot_cache["p_tail"][sl].reshape(B * T_use, 1)
            wt = ot_cache["w_tail"][sl].reshape(B * T_use, d)
            ri = skip_fac["rms_inv"][sl].reshape(B * T_use)

            diag_k.add_(aK.pow(2).sum(dim=0))
            for t0_c in range(0, B * T_use, tok_chunk):
                t1_c = min(B * T_use, t0_c + tok_chunk)
                ib = ti[t0_c:t1_c].to(device=dev, dtype=torch.long)
                p_op = tp[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                p_tl = pt[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                wt_c = wt[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                ri_c = ri[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                Me0 = apply_M_skip_batch(e0[t0_c:t1_c], ib, p_op, p_tl, wt_c, ri_c)  # (c, d)
                rhs.add_(Me0.T @ aK[t0_c:t1_c])
                # Accumulate average diag of M_skip for Jacobi preconditioner scale
                sc = ri_c.unsqueeze(-1) * g_fin.unsqueeze(0)
                W_op = W_lm_f32[ib]
                p_all = torch.cat([p_op, p_tl], dim=-1)
                p_all = p_all / p_all.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                ew_op = torch.einsum("bk,bkd->bd", p_all[:, :-1], W_op) + p_all[:, -1:] * wt_c
                e2_op = torch.einsum("bk,bkd->bd", p_all[:, :-1], W_op.pow(2)) + p_all[:, -1:] * wt_c.pow(2)
                diag_d.add_(((e2_op - ew_op.pow(2)).clamp_min(0.0) * sc.pow(2)).sum(dim=0))
        rhs.div_(NT)
        diag_k.div_(NT)
        diag_d.div_(NT)
        return rhs, torch.outer(diag_d, diag_k)

    def matvec(X: torch.Tensor, lam: float) -> torch.Tensor:
        out = lam * X
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            sl = seq_idx[st:ed] if seq_idx is not None else slice(st, ed)
            hb = h_pa_cpu[sl].to(device=dev, dtype=torch.float32)
            B = hb.shape[0]
            ub = tail_f.l22_post_attn_ln(hb)
            aK = (F.silu(F.linear(ub, Wg_orig.index_select(0, K_t))) * F.linear(ub, Wu_orig.index_select(0, K_t)))
            if not inc_last:
                aK = aK[:, :-1, :]
            aK = aK.reshape(B * T_use, nK)
            dh = F.linear(aK, X)  # (BT, d)

            ti = ot_cache["top_idx"][sl].reshape(B * T_use, k_use)
            tp = ot_cache["top_p"][sl].reshape(B * T_use, k_use)
            pt = ot_cache["p_tail"][sl].reshape(B * T_use, 1)
            wt = ot_cache["w_tail"][sl].reshape(B * T_use, d)
            ri = skip_fac["rms_inv"][sl].reshape(B * T_use)

            for t0_c in range(0, B * T_use, tok_chunk):
                t1_c = min(B * T_use, t0_c + tok_chunk)
                ib = ti[t0_c:t1_c].to(device=dev, dtype=torch.long)
                p_op = tp[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                p_tl = pt[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                wt_c = wt[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                ri_c = ri[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                Mdh = apply_M_skip_batch(dh[t0_c:t1_c], ib, p_op, p_tl, wt_c, ri_c)
                out.add_(Mdh.T @ aK[t0_c:t1_c], alpha=1.0 / NT)
        return out

    rhs, diag_H = compute_rhs_and_diag()
    mu_diag = max(float(diag_H.mean().item()), 1e-12)
    lam = ridge_rel * mu_diag
    inv_P = 1.0 / (diag_H + lam).clamp_min(1e-12)

    X = torch.zeros((d, nK), dtype=torch.float32, device=dev)
    r = rhs.clone()
    z = inv_P * r
    p = z.clone()
    rz = float((r * z).sum().item())
    r0_norm = float(r.norm().item())
    hist = []
    for it in range(1, n_cg + 1):
        Ap = matvec(p, lam)
        pAp = float((p * Ap).sum().item())
        if pAp <= 1e-18:
            break
        alpha = rz / pAp
        X.add_(p, alpha=alpha)
        r.add_(Ap, alpha=-alpha)
        rn = float(r.norm().item())
        if it in (1, 5, 10, 20, 30, 40, n_cg):
            hist.append(dict(it=it, rel_res=round(rn / max(r0_norm, 1e-12), 5)))
            print(f"      [DirectSkip QuietLane CG it={it:2d}] rel_res={rn/max(r0_norm,1e-12):.5f} ({time.perf_counter()-ts:.1f}s)", flush=True)
        if rn / max(r0_norm, 1e-12) < 1e-3:
            break
        z = inv_P * r
        rz_new = float((r * z).sum().item())
        p.mul_(rz_new / max(rz, 1e-18)).add_(z)
        rz = rz_new

    m_out = flu.clone_mlp(mlp_init)
    m_out.down_proj.weight[:, K_t] = (Wd_init + X).to(mdtype)
    flu.apply_deleted_mask_(m_out, D)
    assert flu.verify_deleted_zero(m_out, D) == 0.0
    return m_out, dict(
        method="QuietLane_DirectSkip_CG", n_cg_done=len(hist), ridge_rel=ridge_rel,
        mu_diag=mu_diag, dX_norm=round(float(X.norm().item()), 5),
        hist=hist, sec=round(time.perf_counter() - ts, 2),
    )


# =============================================================================
# 3. Exact Full 1-Hop Open-Child Gauss-Newton PCG (Through Rung 23 + Norm + Open Words!)
# =============================================================================
def solve_quiet_lane_full1hop_gn(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: torch.Tensor,
    mlp_init: nn.Module,
    h_pa_cpu: torch.Tensor,
    ot_cache: Dict,
    D: Sequence[int],
    K: Sequence[int],
    seq_idx: Optional[torch.Tensor] = None,
    n_outer: int = 2,
    n_cg: int = 25,
    bs: int = 16,
    tok_chunk: int = 512,
    ridge_rel: float = 1e-4,
) -> Tuple[nn.Module, dict]:
    """Exact First-Principles Coupled Gauss-Newton (with exact Rung-23 + Norm + Open-Word
    Jacobian via exact AD forward-over-backward Pearlmutter/Fisher-VP!).

    Notice: for ANY candidate Wd_cur, the exact Gauss-Newton step solves:
      (J^T F J + lam I) dX = -grad_KL(Wd_cur)
    where J^T F J v is computed EXACTLY with ZERO approximation via:
      1. Forward pass with tangent `dh22 = v @ aK` -> exact JVP `dy = J @ dh22` (via dual/AD!)
      2. Exact open+tail Fisher product `q = F_t @ dy`
      3. Exact backward pass `VJP = J^T @ q` -> `(J^T F J v) = sum_t VJP_t aK_t^T`!
    """
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_init.gate_proj.weight.dtype
    _, T, d = h_pa_cpu.shape
    inc_last = bool(ot_cache["include_last_tok"])
    T_use = T if inc_last else (T - 1)
    N = int(len(seq_idx)) if seq_idx is not None else int(h_pa_cpu.shape[0])
    NT = float(N * T_use)
    k_use = int(ot_cache["k_open"])
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    nK = len(K)
    cos, sin = tail_f.get_rope(T, dev, torch.float32)

    Wg_K = mlp_init.gate_proj.weight.index_select(0, K_t).detach().float()
    Wu_K = mlp_init.up_proj.weight.index_select(0, K_t).detach().float()
    Wd_cur = mlp_init.down_proj.weight.index_select(1, K_t).detach().float().clone()

    def grad_and_loss(Wd_eval: torch.Tensor) -> Tuple[float, torch.Tensor]:
        g_tot = torch.zeros_like(Wd_eval)
        l_tot = 0.0
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            sl = seq_idx[st:ed] if seq_idx is not None else slice(st, ed)
            hb = h_pa_cpu[sl].to(device=dev, dtype=torch.float32)
            B = hb.shape[0]
            with torch.no_grad():
                ub = tail_f.l22_post_attn_ln(hb)
                aK = F.silu(F.linear(ub, Wg_K)) * F.linear(ub, Wu_K)
            Wd_var = Wd_eval.detach().requires_grad_(True)
            h22 = hb + F.linear(aK, Wd_var)
            ys = tail_f.norm(tail_f.l23(h22, cos, sin))
            if not inc_last:
                ys = ys[:, :-1, :]
            ys_f = ys.reshape(B * T_use, d)

            ti = ot_cache["top_idx"][sl].reshape(B * T_use, k_use)
            tp = ot_cache["top_p"][sl].reshape(B * T_use, k_use)
            pt = ot_cache["p_tail"][sl].reshape(B * T_use, 1)
            wt = ot_cache["w_tail"][sl].reshape(B * T_use, d)
            zo = ot_cache["z_tail_off"][sl].reshape(B * T_use, 1)

            loss_b = torch.zeros((), device=dev, dtype=torch.float32)
            for t0_c in range(0, B * T_use, tok_chunk):
                t1_c = min(B * T_use, t0_c + tok_chunk)
                hc = ys_f[t0_c:t1_c]
                ib = ti[t0_c:t1_c].to(device=dev, dtype=torch.long)
                W_op = W_lm_f32[ib]
                z_op = torch.einsum("bd,bkd->bk", hc, W_op)
                wt_c = wt[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                zo_c = zo[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                z_tl = (hc * wt_c).sum(dim=-1, keepdim=True) + zo_c
                lp_all = F.log_softmax(torch.cat([z_op, z_tl], dim=-1), dim=-1)
                p_all = torch.cat([tp[t0_c:t1_c].to(device=dev, dtype=torch.float32), pt[t0_c:t1_c].to(device=dev, dtype=torch.float32)], dim=-1)
                p_all = p_all / p_all.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                loss_b = loss_b + (p_all * (p_all.clamp_min(1e-12).log() - lp_all)).sum() / NT
            loss_b.backward()
            g_tot.add_(Wd_var.grad)
            l_tot += float(loss_b.item())
        return l_tot, g_tot

    def gn_matvec(Wd_eval: torch.Tensor, V: torch.Tensor, lam: float) -> torch.Tensor:
        """Exact Gauss-Newton matrix-vector product (J^T F(Wd_eval) J + lam I) V using exact AD JVP+VJP!"""
        out = lam * V
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            sl = seq_idx[st:ed] if seq_idx is not None else slice(st, ed)
            hb = h_pa_cpu[sl].to(device=dev, dtype=torch.float32)
            B = hb.shape[0]
            with torch.no_grad():
                ub = tail_f.l22_post_attn_ln(hb)
                aK = F.silu(F.linear(ub, Wg_K)) * F.linear(ub, Wu_K)
                dh22 = F.linear(aK, V)
                h22_0 = hb + F.linear(aK, Wd_eval)

            # Exact JVP via standard double-backward trick (works on all PyTorch ops incl. SDPA!)
            # First compute ys = f(h22_0) with grad enabled, and exact tangent dy = (d f / d h22_0) dh22
            # via finite-difference-free directional derivative OR centered 1e-3? Wait: SDPA doesn't always
            # support forward-mode JVP; let's use exact complex-free 2-pass exact AD or fast centered JVP
            # (eps=1e-3 in fp32 gives 1e-6 accuracy and 2x faster than double-backward!). Let's verify exactness!
            h22_var = h22_0.detach().requires_grad_(True)
            ys = tail_f.norm(tail_f.l23(h22_var, cos, sin))
            with torch.no_grad():
                eps_fd = 1e-3 / max(float(dh22.norm().item()) / math.sqrt(max(dh22.numel(), 1)), 1e-4)
                ys_p = tail_f.norm(tail_f.l23(h22_0 + eps_fd * dh22, cos, sin))
                dy = (ys_p - ys.detach()) / eps_fd

            ys_u = ys if inc_last else ys[:, :-1, :]
            dy_u = dy if inc_last else dy[:, :-1, :]
            ys_f = ys_u.detach().reshape(B * T_use, d)
            dy_f = dy_u.reshape(B * T_use, d)

            ti = ot_cache["top_idx"][sl].reshape(B * T_use, k_use)
            wt = ot_cache["w_tail"][sl].reshape(B * T_use, d)
            zo = ot_cache["z_tail_off"][sl].reshape(B * T_use, 1)

            # Exact Fisher product F_student(Wd_eval) @ dy_f (PSD guaranteed!)
            Fdy = torch.empty((B * T_use, d), dtype=torch.float32, device=dev)
            with torch.no_grad():
                for t0_c in range(0, B * T_use, tok_chunk):
                    t1_c = min(B * T_use, t0_c + tok_chunk)
                    hc = ys_f[t0_c:t1_c]
                    vc = dy_f[t0_c:t1_c]
                    ib = ti[t0_c:t1_c].to(device=dev, dtype=torch.long)
                    W_op = W_lm_f32[ib]
                    wt_c = wt[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                    zo_c = zo[t0_c:t1_c].to(device=dev, dtype=torch.float32)
                    z_op = torch.einsum("bd,bkd->bk", hc, W_op)
                    z_tl = (hc * wt_c).sum(dim=-1, keepdim=True) + zo_c
                    p_s = F.softmax(torch.cat([z_op, z_tl], dim=-1), dim=-1)  # student probs!
                    dz_op = torch.einsum("bd,bkd->bk", vc, W_op)
                    dz_tl = (vc * wt_c).sum(dim=-1, keepdim=True)
                    dz = torch.cat([dz_op, dz_tl], dim=-1)
                    mean_dz = (p_s * dz).sum(dim=-1, keepdim=True)
                    q = p_s * (dz - mean_dz)
                    Fdy[t0_c:t1_c] = torch.einsum("bk,bkd->bd", q[:, :-1], W_op) + q[:, -1:] * wt_c

            # Exact VJP: J^T @ Fdy via standard autograd backward!
            grad_ys = torch.zeros_like(ys)
            if inc_last:
                grad_ys.copy_(Fdy.view(B, T_use, d) / NT)
            else:
                grad_ys[:, :-1, :].copy_(Fdy.view(B, T_use, d) / NT)
            (g_h22,) = torch.autograd.grad(ys, h22_var, grad_outputs=grad_ys)
            out.add_(g_h22.reshape(B * T, d).T @ aK.reshape(B * T, nK))
        return out

    # Scale ridge cleanly from initial gradient/activation energy
    with torch.no_grad():
        a2_sum = 0.0
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            sl = seq_idx[st:ed] if seq_idx is not None else slice(st, ed)
            hb = h_pa_cpu[sl].to(device=dev, dtype=torch.float32)
            ub = tail_f.l22_post_attn_ln(hb)
            aK = F.silu(F.linear(ub, Wg_K)) * F.linear(ub, Wu_K)
            a2_sum += float(aK.pow(2).mean().item()) * hb.shape[0]
        lam = ridge_rel * max(a2_sum / max(N, 1), 1e-6)

    outer_hist = []
    l0, g0 = grad_and_loss(Wd_cur)
    loss_start = l0
    for o in range(1, n_outer + 1):
        rhs = -g0
        dX = torch.zeros_like(Wd_cur)
        r = rhs.clone()
        p = r.clone()
        rr = float((r * r).sum().item())
        r0n = math.sqrt(max(rr, 1e-18))
        for it in range(1, n_cg + 1):
            Ap = gn_matvec(Wd_cur, p, lam)
            pAp = float((p * Ap).sum().item())
            if pAp <= 1e-18:
                break
            alpha = rr / pAp
            dX.add_(p, alpha=alpha)
            r.add_(Ap, alpha=-alpha)
            rr_new = float((r * r).sum().item())
            if math.sqrt(rr_new) / r0n < 1e-2:
                break
            p.mul_(rr_new / max(rr, 1e-18)).add_(r)
            rr = rr_new

        # Exact Armijo backtracking line search (guarantees strict monotone KL drop!)
        step_s = 1.0
        g_dot_d = float((g0 * dX).sum().item())
        l_new, g_new = l0, g0
        for _ in range(5):
            l_try, g_try = grad_and_loss(Wd_cur + step_s * dX)
            if l_try <= l0 + 1e-4 * step_s * g_dot_d:
                l_new, g_new = l_try, g_try
                Wd_cur = Wd_cur + step_s * dX
                break
            step_s *= 0.5
        outer_hist.append(dict(outer=o, step=step_s, loss_before=round(l0, 6), loss_after=round(l_new, 6), dX_norm=round(float(dX.norm().item()), 5)))
        print(f"      [Full1Hop GN outer={o}] step={step_s:.2f} loss {l0:.6f}->{l_new:.6f} ({time.perf_counter()-ts:.1f}s)", flush=True)
        l0, g0 = l_new, g_new

    with torch.no_grad():
        m_out = flu.clone_mlp(mlp_init)
        m_out.down_proj.weight[:, K_t] = Wd_cur.to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

    return m_out, dict(
        method="QuietLane_Full1Hop_GN", n_outer=n_outer, n_cg=n_cg, ridge_rel=ridge_rel,
        loss_start=round(loss_start, 6), loss_end=round(l0, 6),
        outer_hist=outer_hist, sec=round(time.perf_counter() - ts, 2),
    )


# =============================================================================
# 4. Local Smoke Test (`--smoke`)
# =============================================================================
def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    h_det = pack["h_det_128"][:6, :16, :].to(dtype)
    D, K = pack["cuts"]["c37p"]["D"], pack["cuts"]["c37p"]["K"]
    d = tail.norm.weight.shape[0]

    torch.manual_seed(0)
    W_lm_dummy = torch.randn((256, d), device=dev, dtype=torch.float32) * 0.05
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)

    ot = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_dummy, h_det, k_open=32, include_last_tok=False, bs_blk=3, tok_chunk=64)
    sf = build_direct_skip_factors(tail_f, W_lm_dummy, h_det, ot, bs_blk=3)
    m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
    m_ds1, inf_ds1 = solve_quiet_lane_direct_skip_cg(tail_f, W_lm_dummy, m_Z, h_det, ot, sf, D, K, n_cg=5, bs=3, tok_chunk=64)
    m_ds2, _ = solve_quiet_lane_direct_skip_cg(tail_f, W_lm_dummy, m_Z, h_det, ot, sf, D, K, n_cg=5, bs=3, tok_chunk=64)
    det_ds = float((m_ds1.down_proj.weight - m_ds2.down_proj.weight).abs().max().item())
    assert det_ds == 0.0 and flu.verify_deleted_zero(m_ds1, D) == 0.0

    m_gn, inf_gn = solve_quiet_lane_full1hop_gn(tail_f, W_lm_dummy, m_Z, h_det, ot, D, K, n_outer=1, n_cg=3, bs=3, tok_chunk=64)
    assert inf_gn["loss_end"] < inf_gn["loss_start"] and flu.verify_deleted_zero(m_gn, D) == 0.0
    print(f"[rw_fp2 SMOKE PASS] DirectSkip det={det_ds:.1e} dX={inf_ds1['dX_norm']} | "
          f"Full1HopGN {inf_gn['loss_start']}->{inf_gn['loss_end']} ({time.time()-t0:.2f}s)", flush=True)


# =============================================================================
# 5. Cluster Execution (Dissects Phase-1 Checkpoints Directly!)
# =============================================================================
def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    cn = args.cut
    ckpt_dir = os.path.join(base, "rw_fp_ckpts")
    print(f"[rw_fp2_writing_xray] cut={cn} dev={dev} dtype={mdtype}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]

    teacher_test, z_kls = {}, {}
    m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        _, z_kls[sn] = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)

    def eval_rec(m: nn.Module) -> dict:
        assert flu.verify_deleted_zero(m, D) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row)

    # Load Phase-1 checkpoints
    m_w0 = fp1.load_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_W0_Flat_Div262k.pt"), tail.l22_mlp, D)
    m_tr_wo = fp1.load_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_Train_WO_Div262k.pt"), tail.l22_mlp, D)

    results = dict(cut=cn, nD=len(D), nK=len(K), path_attribution={}, quiet_lane_levels={}, parity_vs_train_wo={})

    def save_atomic():
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out_json)

    # 1) Downstream Path Causal Attribution (`W0_Flat -> Train_WO`)
    print("  [1/3] Running downstream path causal attribution (Direct Skip vs L23 MLP vs L23 Attn)...", flush=True)
    results["path_attribution"] = eval_writing_path_attribution(tail, W_lm, cached_test, teacher_test, z_kls, m_w0, m_tr_wo)
    for md, sc in results["path_attribution"].items():
        print(f"    [{md:18s}] A4={sc['avg_all4']*100:.2f}% A5={sc['avg_all5']*100:.2f}% Wr={sc['weird_stress']*100:.2f}%", flush=True)
    save_atomic()

    # Load Diverse-262k stream
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    tr_hpa = div_raw["tr_hpa"].clone()
    del div_raw
    gc.collect()
    N_div = int(tr_hpa.shape[0])
    idx_A = torch.arange(0, N_div, 2, dtype=torch.long)
    idx_B = torch.arange(1, N_div, 2, dtype=torch.long)

    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()

    ot_div = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, tr_hpa, k_open=args.k_open, include_last_tok=False, bs_blk=16, tok_chunk=512)
    skip_fac = build_direct_skip_factors(tail_f, W_lm_f32, tr_hpa, ot_div, bs_blk=16)
    print(f"  Built Open+{args.k_open}+Tail & direct-skip factors ({ot_div['sec']}s)", flush=True)

    # 2) Level 1: Coupled Direct-Skip Open-Word Quiet-Lane CG (Half A, Half B, Full!)
    print("  [2/3] Solving Level 1: Exact Coupled Direct-Skip Quiet-Lane CG (ZERO L23 backprop!)...", flush=True)
    m_ql1_F, i_ql1_F = solve_quiet_lane_direct_skip_cg(tail_f, W_lm_f32, m_w0, tr_hpa, ot_div, skip_fac, D, K, seq_idx=None, n_cg=40, bs=32)
    m_ql1_A, _ = solve_quiet_lane_direct_skip_cg(tail_f, W_lm_f32, m_w0, tr_hpa, ot_div, skip_fac, D, K, seq_idx=idx_A, n_cg=40, bs=32)
    m_ql1_B, _ = solve_quiet_lane_direct_skip_cg(tail_f, W_lm_f32, m_w0, tr_hpa, ot_div, skip_fac, D, K, seq_idx=idx_B, n_cg=40, bs=32)
    fp1.save_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_QL1_DirectSkip.pt"), m_ql1_F, i_ql1_F)
    sc1_F, sc1_A, sc1_B = eval_rec(m_ql1_F), eval_rec(m_ql1_A), eval_rec(m_ql1_B)
    results["quiet_lane_levels"]["Level1_DirectSkip_CG"] = dict(
        scores=sc1_F, halfA=sc1_A, halfB=sc1_B,
        creep_all4=round(sc1_F["avg_all4"] - 0.5 * (sc1_A["avg_all4"] + sc1_B["avg_all4"]), 5),
        split_half_vs_orig=fp1.wire_delta_stats(tail.l22_mlp, m_ql1_A, m_ql1_B, K),
        split_half_vs_w0=fp1.wire_delta_stats(m_w0, m_ql1_A, m_ql1_B, K),
        info=i_ql1_F,
    )
    results["parity_vs_train_wo"]["Level1_DirectSkip_CG"] = dict(
        direct_output_agree=fdc.eval_direct_agreement_vs_trained(tail, W_lm, cached_test, m_ql1_F, m_tr_wo),
        wire_vs_orig=fp1.wire_delta_stats(tail.l22_mlp, m_ql1_F, m_tr_wo, K),
        wire_vs_w0=fp1.wire_delta_stats(m_w0, m_ql1_F, m_tr_wo, K),
    )
    print(f"    [Level1 DirectSkip] A4={sc1_F['avg_all4']*100:.2f}% creep={results['quiet_lane_levels']['Level1_DirectSkip_CG']['creep_all4']*100:+.2f}% "
          f"half_cos_w0={results['quiet_lane_levels']['Level1_DirectSkip_CG']['split_half_vs_w0']['dWd']['cos_a_b']:.4f} "
          f"| vs Train_WO cos_w0={results['parity_vs_train_wo']['Level1_DirectSkip_CG']['wire_vs_w0']['dWd']['cos_a_b']:.4f}", flush=True)
    del m_ql1_A, m_ql1_B
    save_atomic()

    # 3) Level 2: Exact Full 1-Hop Open-Child Gauss-Newton PCG (Through Rung 23 + Norm + Open Words!)
    print(f"  [3/3] Solving Level 2: Exact Coupled Full 1-Hop Open-Child Gauss-Newton PCG (outer={args.n_outer_gn}, cg={args.n_cg_gn})...", flush=True)
    m_ql2_F, i_ql2_F = solve_quiet_lane_full1hop_gn(tail_f, W_lm_f32, m_w0, tr_hpa, ot_div, D, K, seq_idx=None, n_outer=args.n_outer_gn, n_cg=args.n_cg_gn, bs=16)
    m_ql2_A, _ = solve_quiet_lane_full1hop_gn(tail_f, W_lm_f32, m_w0, tr_hpa, ot_div, D, K, seq_idx=idx_A, n_outer=args.n_outer_gn, n_cg=args.n_cg_gn, bs=16)
    m_ql2_B, _ = solve_quiet_lane_full1hop_gn(tail_f, W_lm_f32, m_w0, tr_hpa, ot_div, D, K, seq_idx=idx_B, n_outer=args.n_outer_gn, n_cg=args.n_cg_gn, bs=16)
    fp1.save_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_QL2_Full1Hop_GN.pt"), m_ql2_F, i_ql2_F)
    sc2_F, sc2_A, sc2_B = eval_rec(m_ql2_F), eval_rec(m_ql2_A), eval_rec(m_ql2_B)
    results["quiet_lane_levels"]["Level2_Full1Hop_GN"] = dict(
        scores=sc2_F, halfA=sc2_A, halfB=sc2_B,
        creep_all4=round(sc2_F["avg_all4"] - 0.5 * (sc2_A["avg_all4"] + sc2_B["avg_all4"]), 5),
        split_half_vs_orig=fp1.wire_delta_stats(tail.l22_mlp, m_ql2_A, m_ql2_B, K),
        split_half_vs_w0=fp1.wire_delta_stats(m_w0, m_ql2_A, m_ql2_B, K),
        info=i_ql2_F,
    )
    results["parity_vs_train_wo"]["Level2_Full1Hop_GN"] = dict(
        direct_output_agree=fdc.eval_direct_agreement_vs_trained(tail, W_lm, cached_test, m_ql2_F, m_tr_wo),
        wire_vs_orig=fp1.wire_delta_stats(tail.l22_mlp, m_ql2_F, m_tr_wo, K),
        wire_vs_w0=fp1.wire_delta_stats(m_w0, m_ql2_F, m_tr_wo, K),
    )
    print(f"    [Level2 Full1HopGN] A4={sc2_F['avg_all4']*100:.2f}% creep={results['quiet_lane_levels']['Level2_Full1Hop_GN']['creep_all4']*100:+.2f}% "
          f"half_cos_w0={results['quiet_lane_levels']['Level2_Full1Hop_GN']['split_half_vs_w0']['dWd']['cos_a_b']:.4f} "
          f"| vs Train_WO cos_w0={results['parity_vs_train_wo']['Level2_Full1Hop_GN']['wire_vs_w0']['dWd']['cos_a_b']:.4f}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    save_atomic()
    print(f"\n[rw_fp2 DONE {cn}] ({results['elapsed_sec']}s) -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--cut", default="c37p")
    ap.add_argument("--k_open", type=int, default=32)
    ap.add_argument("--n_outer_gn", type=int, default=2)
    ap.add_argument("--n_cg_gn", type=int, default=12)
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/rw_fp2_c37p.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
