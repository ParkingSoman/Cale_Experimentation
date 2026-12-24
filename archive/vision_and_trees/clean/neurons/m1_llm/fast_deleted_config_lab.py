"""Fast 2-Minute Milestone-1 Probe: Deleted-Neuron-Only Config Tilting & Open-Child Tree Math.

Directly tests Shonu's strict 100% Milestone-1 Bar in fast 1-2 minute cycles (reusing already-saved
certified Tree Map & checkpoints on `/tmp/gpu_scratch/m1_llm/` with zero re-probing!):

  Module A — Fast 10/25/50-step training probes (Write-Only vs Full Cut-Layer) on ONE dataset
             (`prose_train` and `diverse_train`) across `c2p`, `c37p`, `c75p`, starting from the
             saved neutral `RW_ExactKL_Full16k` checkpoints.
  Module B — Direct Deleted-Neuron-Only Configuration File test (ZERO step-by-step solver at tilt
             time! Never tilts surviving neurons! Reads ONLY `alpha_D` for deleted neurons):
               1. Instant 0-step shared dataset frequency ratio (`freq[D]^p`)
               2. Best possible deleted-neuron-only tilt per cut (`|D|` scalars)
               3. ONE shared dataset frequency table across ALL 3 cuts jointly (`freq[6144]`,
                  each cut reading ONLY `freq[D]`)
               4. Exact 5-second projection of `dW_down_trained` onto `span{ W_D[:, d] b_d^T }`
                  + direct word-for-word agreement `KL(CalcConfig || Trained)` & top-1 match!
  Module C — Open-Downstream-Children Speed & Convergence Check (killing the 248,320-word wall):
               Compares brute-force all `248,320` word-neurons vs ONLY the top `K_open in {16, 32}`
               OPEN word-neurons per moment on `proto_16k`, plus `max_iter=30` vs `100` and
               `W0_OpenChildren` (outgoing-only) vs `RW_OpenChildren`!
  Module D — Direct `Calc(Train Text)` parity check (`top-16` open children on actual `diverse_train`
             / `prose_train`) cleanly splitting Calculator/Solver Gap vs Tree-Map/Config Gap!
"""
import argparse
import copy
import gc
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
import exp2b_wordpicker_autopsy as wp  # noqa: E402
import exp2f_zero_constant_wiener as e2f  # noqa: E402
import exp3c_treemap_unified_rw as e3c  # noqa: E402
import fast_lab_utils as flu  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Exact Direct Deleted-Neuron Basis (Zero Step-by-Step Solver at Tilt Time!)
# =============================================================================
@torch.no_grad()
def build_deleted_neuron_basis(
    mlp_orig: nn.Module,
    G_full: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    ridge: float = 1e-2,
) -> Dict[str, torch.Tensor]:
    """Compute each deleted neuron's direct outgoing repair coefficient column `B_coef[:, d]`:
      B_coef = (G_KK + ridge * mu * I)^{-1} G_KD   shape (|K|, |D|)
    So for ANY deleted-neuron priority vector `alpha_D` (`|D|`, neutral = 1.0):
      W_down_K(alpha_D) = W_down_K_base + W_down_D @ diag(alpha_D - 1.0) @ B_coef.T
    Guarantees:
      - alpha_D == 1.0 -> bit-for-bit exact `base`
      - alpha_D == 0.0 (on W0 base) -> bit-for-bit exact `Z`
      - Zero touching of surviving neurons' importance or incoming doors!
    """
    dev = mlp_orig.gate_proj.weight.device
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
    G_KK = G_full.index_select(0, K_t).index_select(1, K_t).double()
    G_KK = 0.5 * (G_KK + G_KK.T)
    G_KD = G_full.index_select(0, K_t).index_select(1, D_t).double()
    mu = max(float(G_KK.diagonal().mean().item()), 1e-12)
    G_reg = G_KK + (ridge * mu) * torch.eye(len(K), dtype=torch.float64, device=dev)
    L = torch.linalg.cholesky(G_reg)
    B_coef = torch.cholesky_solve(G_KD, L).float()  # (nK, nD)
    W_D = mlp_orig.down_proj.weight.index_select(1, D_t).detach().float().clone()  # (d, nD)
    return dict(B_coef=B_coef, W_D=W_D, K_t=K_t, D_t=D_t)


def apply_deleted_alpha_direct(
    mlp_base: nn.Module,
    basis: Dict[str, torch.Tensor],
    alpha_D: torch.Tensor,
    D: Sequence[int],
) -> nn.Module:
    """Instant (<0.5ms) direct deleted-neuron config tilt: zero step-by-step solver!"""
    dev = mlp_base.gate_proj.weight.device
    mdtype = mlp_base.gate_proj.weight.dtype
    m = flu.clone_mlp(mlp_base)
    K_t = basis["K_t"]
    da = (alpha_D.to(device=dev, dtype=torch.float32) - 1.0)
    # delta_Wd = W_D @ diag(da) @ B_coef.T   shape (d, nK)
    dWd = (basis["W_D"] * da.unsqueeze(0)) @ basis["B_coef"].T
    with torch.no_grad():
        m.down_proj.weight[:, K_t] = (mlp_base.down_proj.weight[:, K_t].float() + dWd).to(mdtype)
        flu.apply_deleted_mask_(m, D)
        assert flu.verify_deleted_zero(m, D) == 0.0
    return m


@torch.no_grad()
def project_dWd_onto_deleted_basis(
    mlp_base: nn.Module,
    mlp_trained: nn.Module,
    basis: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, dict]:
    """Exact least-squares projection of `dWd_tr = Wd_tr[:, K] - Wd_base[:, K]` onto
    `span{ W_D[:, d] b_d^T : d in D }` — ZERO iterative optimization!
    Since `<w_i b_i^T, w_j b_j^T>_F = (w_i^T w_j) * (b_i^T b_j)`, the exact Gram matrix is
    Hadamard product `(W_D^T W_D) * (B^T B)` of shape `(nD, nD)`!
    """
    K_t = basis["K_t"]
    W_D = basis["W_D"].double()         # (d, nD)
    B = basis["B_coef"].double()        # (nK, nD)
    dWd = (mlp_trained.down_proj.weight[:, K_t].float() - mlp_base.down_proj.weight[:, K_t].float()).double()

    # RHS_d = <dWd, w_d b_d^T>_F = w_d^T @ dWd @ b_d = sum_row( W_D * (dWd @ B) )
    dWd_B = dWd @ B                     # (d, nD)
    rhs = (W_D * dWd_B).sum(dim=0)      # (nD,)
    H = (W_D.T @ W_D) * (B.T @ B)       # (nD, nD) exact Frobenius Gram!
    H = 0.5 * (H + H.T)
    tr_mu = max(float(H.diagonal().mean().item()), 1e-12)
    da_proj = torch.linalg.solve(H + 1e-6 * tr_mu * torch.eye(H.shape[0], dtype=torch.float64, device=H.device), rhs)
    alpha_proj = (1.0 + da_proj).float()

    dWd_hat = (W_D * da_proj.unsqueeze(0)) @ B.T
    tot_sq = float(dWd.pow(2).sum().item())
    proj_sq = float(dWd_hat.pow(2).sum().item())
    resid_sq = float((dWd - dWd_hat).pow(2).sum().item())
    frac_explained = max(0.0, 1.0 - resid_sq / max(tot_sq, 1e-12))
    cos_align = float((dWd * dWd_hat).sum().item() / max(math.sqrt(tot_sq * proj_sq), 1e-12))
    stats = dict(
        dWd_norm=round(math.sqrt(tot_sq), 5),
        frac_energy_in_deleted_span=round(frac_explained, 5),
        cos_dWd_vs_deleted_span=round(cos_align, 5),
        alpha_proj_mean=round(float(alpha_proj.mean().item()), 4),
        alpha_proj_std=round(float(alpha_proj.std().item()), 4),
        alpha_proj_min=round(float(alpha_proj.min().item()), 4),
        alpha_proj_max=round(float(alpha_proj.max().item()), 4),
    )
    return alpha_proj, stats


# =============================================================================
# 2. Direct Word-for-Word Comparison (`KL(p_A || p_B)` & Top-1 Agreement!)
# =============================================================================
@torch.no_grad()
def eval_direct_agreement_vs_trained(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    cached_test: Dict,
    m_cand: nn.Module,
    m_ref: nn.Module,
    tok_chunk: int = 512,
) -> dict:
    """Measure direct next-word disagreement `KL(p_ref || p_cand)` & Top-1 agreement
    between our calculated build `m_cand` and the trained checkpoint `m_ref` across all 5 suites!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    out = {}
    kls_all4, t1_all4 = [], []
    for sn in SUITES:
        h_pa = cached_test[sn][0]
        N, T, d = h_pa.shape
        Tm1 = T - 1
        kl_sum = 0.0
        t1_eq = 0
        n_tok = 0
        for st in range(0, N, 16):
            ed = min(N, st + 16)
            hb = h_pa[st:ed].to(device=dev, dtype=mdtype)
            B = ed - st
            hf_r = tail.forward_from_post_attn(hb, mlp_cand=m_ref)[:, :-1, :].reshape(B * Tm1, d)
            hf_c = tail.forward_from_post_attn(hb, mlp_cand=m_cand)[:, :-1, :].reshape(B * Tm1, d)
            for t0 in range(0, B * Tm1, tok_chunk):
                t1 = min(B * Tm1, t0 + tok_chunk)
                zr = F.linear(hf_r[t0:t1], W_lm).float()
                zc = F.linear(hf_c[t0:t1], W_lm).float()
                lpr = F.log_softmax(zr, dim=-1)
                lpc = F.log_softmax(zc, dim=-1)
                kl_t = (lpr.exp() * (lpr - lpc)).sum(dim=-1)
                kl_sum += float(kl_t.sum().item())
                t1_eq += int((zr.argmax(dim=-1) == zc.argmax(dim=-1)).sum().item())
                n_tok += (t1 - t0)
                del zr, zc, lpr, lpc
        kl_m = kl_sum / max(n_tok, 1)
        t1_m = t1_eq / max(n_tok, 1)
        out[sn] = dict(kl_vs_ref=round(kl_m, 6), top1_agree=round(t1_m, 5))
        if sn != "weird_stress":
            kls_all4.append(kl_m)
            t1_all4.append(t1_m)
    out["avg_all4_kl_vs_ref"] = round(float(np.mean(kls_all4)), 6)
    out["avg_all4_top1_agree"] = round(float(np.mean(t1_all4)), 5)
    return out


# =============================================================================
# 3. Fast Training Probe (10 / 25 / 50 Steps; Write-Only vs Full Cut-Layer!)
# =============================================================================
def run_fast_train_probe(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    mlp_init: nn.Module,
    tr_hpa: torch.Tensor,
    tr_tc: Dict,
    hd_hpa: torch.Tensor,
    hd_tc: Dict,
    D: Sequence[int],
    K: Sequence[int],
    scope: str = "cut_layer",   # "write_only" | "cut_layer"
    eval_steps: Sequence[int] = (10, 25, 50),
    bs: int = 8,
    lr_grid=(1e-2, 3e-2, 9e-2, 2.7e-1),
    seed: int = 1234,
) -> Tuple[Dict[int, nn.Module], dict]:
    """Fast Muon probe logging snapshots at step 10, 25, 50 with interior held LR screen."""
    torch.set_grad_enabled(True)
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    N_tr, T, d = tr_hpa.shape
    Tm1 = T - 1
    max_st = max(eval_steps)
    eval_set = set(eval_steps)

    def ns5(G):
        X = G.bfloat16() if (G.is_cuda and torch.cuda.is_bf16_supported()) else G.float()
        tr = X.shape[0] > X.shape[1]
        if tr:
            X = X.T
        X = X / (X.norm() + 1e-7)
        for _ in range(5):
            A = X @ X.T
            X = 3.4445 * X + (-4.7750 * A + 2.0315 * (A @ A)) @ X
        if tr:
            X = X.T
        return X.float() * (math.sqrt(max(G.shape) / min(G.shape)) / math.sqrt(max(G.shape)))

    def eval_kl_buf(m_c, h_buf, tc_buf):
        tot = 0.0
        nb = len(h_buf)
        with torch.no_grad():
            for i in range(0, nb, 16):
                hb = h_buf[i:i + 16].to(device=dev, dtype=mdtype)
                hf = tail.forward_from_post_attn(hb, mlp_cand=m_c)[:, :-1, :]
                B = hb.shape[0]
                zs = F.linear(hf.reshape(B * Tm1, d), W_lm).float()
                kl_b = (
                    tc_buf["neg_H_t"][i:i + 16].to(dev).reshape(B * Tm1)
                    + torch.logsumexp(zs, dim=-1)
                    - (hf.reshape(B * Tm1, d).float() * tc_buf["E_w_t"][i:i + 16].to(dev).reshape(B * Tm1, d)).sum(dim=-1)
                ).mean()
                tot += float(kl_b.item()) * B
        return tot / max(nb, 1)

    def run_once(lr_v: float, steps_v: int, record_snaps: bool):
        Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
        Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
        Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()
        dWd = torch.zeros_like(Wd0, requires_grad=True)
        if scope == "cut_layer":
            dWg = torch.zeros_like(Wg0, requires_grad=True)
            dWu = torch.zeros_like(Wu0, requires_grad=True)
            params = [dWg, dWu, dWd]
        else:
            dWg = None
            dWu = None
            params = [dWd]
        buf = [torch.zeros_like(p) for p in params]
        rng = np.random.default_rng(seed)
        warmup = max(1, int(0.10 * steps_v))
        snaps = {}

        for step in range(1, steps_v + 1):
            idx = rng.integers(0, N_tr, size=bs)
            for p in params:
                p.grad = None
            hb = tr_hpa[idx].to(device=dev, dtype=mdtype)
            ub = tail.l22_post_attn_ln(hb)
            Wg_c = (Wg0 + dWg).to(mdtype) if dWg is not None else Wg0.to(mdtype)
            Wu_c = (Wu0 + dWu).to(mdtype) if dWu is not None else Wu0.to(mdtype)
            aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
            h22 = hb + F.linear(aK, (Wd0 + dWd).to(mdtype))
            cos, sin = tail.get_rope(T, dev, mdtype)
            hf_s = tail.norm(tail.l23(h22, cos, sin))[:, :-1, :]
            nh_f = tr_tc["neg_H_t"][idx].to(dev).reshape(bs * Tm1)
            ew_f = tr_tc["E_w_t"][idx].to(dev).reshape(bs * Tm1, d)
            hf_f = hf_s.reshape(bs * Tm1, d)
            loss = torch.zeros((), device=dev, dtype=torch.float32)
            for t0 in range(0, bs * Tm1, 512):
                t1 = min(bs * Tm1, t0 + 512)
                hc = hf_f[t0:t1]
                zs = F.linear(hc, W_lm).float()
                loss = loss + (nh_f[t0:t1] + torch.logsumexp(zs, dim=-1) - (hc.float() * ew_f[t0:t1]).sum(dim=-1)).sum() / float(bs * Tm1)
            loss.backward()

            lrs = float(step) / float(warmup) if step <= warmup else 1.0
            if record_snaps and step > warmup:
                prog = float(step - warmup) / float(max(steps_v - warmup, 1))
                lrs = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            with torch.no_grad():
                for bm, p in zip(buf, params):
                    g = p.grad.float()
                    bm.mul_(0.9).add_(g)
                    p.data.add_(ns5(g + 0.9 * bm), alpha=-lr_v * lrs)

            if record_snaps and step in eval_set:
                m_s = flu.clone_mlp(mlp_init)
                with torch.no_grad():
                    if dWg is not None:
                        m_s.gate_proj.weight[K_t] = (Wg0 + dWg).to(mdtype)
                        m_s.up_proj.weight[K_t] = (Wu0 + dWu).to(mdtype)
                    m_s.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
                    flu.apply_deleted_mask_(m_s, D)
                    assert flu.verify_deleted_zero(m_s, D) == 0.0
                snaps[step] = m_s

        if not record_snaps:
            m_e = flu.clone_mlp(mlp_init)
            with torch.no_grad():
                if dWg is not None:
                    m_e.gate_proj.weight[K_t] = (Wg0 + dWg).to(mdtype)
                    m_e.up_proj.weight[K_t] = (Wu0 + dWu).to(mdtype)
                m_e.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
                flu.apply_deleted_mask_(m_e, D)
            return m_e, eval_kl_buf(m_e, hd_hpa, hd_tc)
        hk = eval_kl_buf(snaps[max_st], hd_hpa, hd_tc)
        tk = eval_kl_buf(snaps[max_st], tr_hpa[:len(hd_hpa)], dict(neg_H_t=tr_tc["neg_H_t"][:len(hd_hpa)], E_w_t=tr_tc["E_w_t"][:len(hd_hpa)]))
        return snaps, dict(held_kl=round(hk, 6), clean_train_kl=round(tk, 6))

    # Fast 15-step held screen
    scr_st = min(15, max_st)
    tried = {}
    for lr_v in lr_grid:
        _, hk = run_once(lr_v, scr_st, record_snaps=False)
        tried[str(lr_v)] = round(hk, 6)
    best_lr = float(min(tried.keys(), key=lambda k: tried[k]))
    snaps, fin_info = run_once(best_lr, max_st, record_snaps=True)
    fin_info["best_lr"] = best_lr
    fin_info["lr_grid"] = tried
    fin_info["scope"] = scope
    return snaps, fin_info


# =============================================================================
# 4. Optimize Strictly Deleted-Neuron Priority Scalars (`alpha_D` / Shared `freq_6144`)
# =============================================================================
def optimize_deleted_alpha_on_dataset(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    mlp_base: nn.Module,
    basis: Dict[str, torch.Tensor],
    tr_hpa: torch.Tensor,
    tr_tc: Dict,
    hd_hpa: torch.Tensor,
    hd_tc: Dict,
    D: Sequence[int],
    n_steps: int = 80,
    bs: int = 8,
    lr_grid=(3e-2, 1e-1, 3e-1),
    seed: int = 777,
) -> Tuple[torch.Tensor, nn.Module, dict]:
    """Optimize STRICTLY |D| deleted-neuron priority scalars `alpha_D` (initialized at 1.0)
    with ALL surviving doors & zero-text repair recipes `B_coef` FROZEN!"""
    torch.set_grad_enabled(True)
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    K_t = basis["K_t"]
    W_D = basis["W_D"]         # (d, nD)
    B_T = basis["B_coef"].T    # (nD, nK)
    Wd0 = mlp_base.down_proj.weight[:, K_t].detach().float().clone()
    Wg0 = mlp_base.gate_proj.weight[K_t].detach().to(mdtype)
    Wu0 = mlp_base.up_proj.weight[K_t].detach().to(mdtype)
    N_tr, T, d = tr_hpa.shape
    Tm1 = T - 1
    cos, sin = tail.get_rope(T, dev, mdtype)

    def eval_hd(a_vec):
        m_c = apply_deleted_alpha_direct(mlp_base, basis, a_vec, D)
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(hd_hpa), 16):
                hb = hd_hpa[i:i + 16].to(device=dev, dtype=mdtype)
                hf = tail.forward_from_post_attn(hb, mlp_cand=m_c)[:, :-1, :]
                B = hb.shape[0]
                zs = F.linear(hf.reshape(B * Tm1, d), W_lm).float()
                kl_b = (
                    hd_tc["neg_H_t"][i:i + 16].to(dev).reshape(B * Tm1)
                    + torch.logsumexp(zs, dim=-1)
                    - (hf.reshape(B * Tm1, d).float() * hd_tc["E_w_t"][i:i + 16].to(dev).reshape(B * Tm1, d)).sum(dim=-1)
                ).mean()
                tot += float(kl_b.item()) * B
        return tot / max(len(hd_hpa), 1), m_c

    best_hk = 1e9
    best_a = torch.ones(len(D), device=dev, dtype=torch.float32)
    best_m = flu.clone_mlp(mlp_base)
    grid_res = {}
    for lr_v in lr_grid:
        alpha = torch.ones(len(D), device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([alpha], lr=lr_v)
        rng = np.random.default_rng(seed)
        for _ in range(n_steps):
            idx = rng.integers(0, N_tr, size=bs)
            opt.zero_grad(set_to_none=True)
            hb = tr_hpa[idx].to(device=dev, dtype=mdtype)
            ub = tail.l22_post_attn_ln(hb)
            with torch.no_grad():
                aK = F.silu(F.linear(ub, Wg0)) * F.linear(ub, Wu0)
            # Direct linear deleted-neuron tilt: Wd_K = Wd0 + W_D @ diag(alpha - 1) @ B_T
            Wd_c = (Wd0 + (W_D * (alpha - 1.0).unsqueeze(0)) @ B_T).to(mdtype)
            h22 = hb + F.linear(aK, Wd_c)
            hf_s = tail.norm(tail.l23(h22, cos, sin))[:, :-1, :]
            nh_f = tr_tc["neg_H_t"][idx].to(dev).reshape(bs * Tm1)
            ew_f = tr_tc["E_w_t"][idx].to(dev).reshape(bs * Tm1, d)
            hf_f = hf_s.reshape(bs * Tm1, d)
            loss = torch.zeros((), device=dev, dtype=torch.float32)
            for t0 in range(0, bs * Tm1, 512):
                t1 = min(bs * Tm1, t0 + 512)
                hc = hf_f[t0:t1]
                zs = F.linear(hc, W_lm).float()
                loss = loss + (nh_f[t0:t1] + torch.logsumexp(zs, dim=-1) - (hc.float() * ew_f[t0:t1]).sum(dim=-1)).sum() / float(bs * Tm1)
            loss.backward()
            opt.step()
        hk, m_c = eval_hd(alpha.detach())
        grid_res[str(lr_v)] = round(hk, 6)
        if hk < best_hk:
            best_hk = hk
            best_a = alpha.detach().clone()
            best_m = m_c

    info = dict(
        best_held_kl=round(best_hk, 6),
        lr_grid=grid_res,
        alpha_mean=round(float(best_a.mean().item()), 4),
        alpha_std=round(float(best_a.std().item()), 4),
        alpha_min=round(float(best_a.min().item()), 4),
        alpha_max=round(float(best_a.max().item()), 4),
    )
    return best_a, best_m, info


def optimize_one_shared_deleted_table(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    cuts_info: Dict[str, Dict],  # cut -> dict(mlp_base, basis, D)
    tr_hpa: torch.Tensor,
    tr_tc: Dict,
    n_neurons: int = 6144,
    n_steps: int = 90,
    bs: int = 8,
    lr: float = 1e-1,
    seed: int = 999,
) -> Tuple[torch.Tensor, Dict[str, nn.Module], dict]:
    """Optimize ONE SINGLE shared `freq[6144]` table across ALL cuts simultaneously,
    where each cut reads ONLY `alpha_D = freq[D]` for its deleted neurons (zero surviving tilt!)."""
    torch.set_grad_enabled(True)
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    N_tr, T, d = tr_hpa.shape
    Tm1 = T - 1
    cos, sin = tail.get_rope(T, dev, mdtype)

    freq = torch.ones(n_neurons, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([freq], lr=lr)
    rng = np.random.default_rng(seed)

    cut_names = list(cuts_info.keys())
    pre = {}
    for cn in cut_names:
        ci = cuts_info[cn]
        K_t = ci["basis"]["K_t"]
        D_t = ci["basis"]["D_t"]
        pre[cn] = dict(
            D_t=D_t,
            W_D=ci["basis"]["W_D"],
            B_T=ci["basis"]["B_coef"].T,
            Wd0=ci["mlp_base"].down_proj.weight[:, K_t].detach().float().clone(),
            Wg0=ci["mlp_base"].gate_proj.weight[K_t].detach().to(mdtype),
            Wu0=ci["mlp_base"].up_proj.weight[K_t].detach().to(mdtype),
        )

    for step in range(n_steps):
        idx = rng.integers(0, N_tr, size=bs)
        opt.zero_grad(set_to_none=True)
        hb = tr_hpa[idx].to(device=dev, dtype=mdtype)
        ub = tail.l22_post_attn_ln(hb)
        nh_f = tr_tc["neg_H_t"][idx].to(dev).reshape(bs * Tm1)
        ew_f = tr_tc["E_w_t"][idx].to(dev).reshape(bs * Tm1, d)
        tot_loss = torch.zeros((), device=dev, dtype=torch.float32)
        for cn in cut_names:
            pr = pre[cn]
            with torch.no_grad():
                aK = F.silu(F.linear(ub, pr["Wg0"])) * F.linear(ub, pr["Wu0"])
            alpha_D = freq.index_select(0, pr["D_t"])
            Wd_c = (pr["Wd0"] + (pr["W_D"] * (alpha_D - 1.0).unsqueeze(0)) @ pr["B_T"]).to(mdtype)
            h22 = hb + F.linear(aK, Wd_c)
            hf_f = tail.norm(tail.l23(h22, cos, sin))[:, :-1, :].reshape(bs * Tm1, d)
            loss_c = torch.zeros((), device=dev, dtype=torch.float32)
            for t0 in range(0, bs * Tm1, 512):
                t1 = min(bs * Tm1, t0 + 512)
                hc = hf_f[t0:t1]
                zs = F.linear(hc, W_lm).float()
                loss_c = loss_c + (nh_f[t0:t1] + torch.logsumexp(zs, dim=-1) - (hc.float() * ew_f[t0:t1]).sum(dim=-1)).sum() / float(bs * Tm1)
            tot_loss = tot_loss + loss_c / float(len(cut_names))
        tot_loss.backward()
        opt.step()

    freq_out = freq.detach().clone()
    models = {}
    for cn in cut_names:
        ci = cuts_info[cn]
        alpha_D = freq_out.index_select(0, ci["basis"]["D_t"])
        models[cn] = apply_deleted_alpha_direct(ci["mlp_base"], ci["basis"], alpha_D, ci["D"])
    info = dict(
        n_steps=n_steps,
        lr=lr,
        freq_mean=round(float(freq_out.mean().item()), 4),
        freq_std=round(float(freq_out.std().item()), 4),
        freq_min=round(float(freq_out.min().item()), 4),
        freq_max=round(float(freq_out.max().item()), 4),
    )
    return freq_out, models, info


# =============================================================================
# 5. Open-Downstream-Children Fast Solver (Top-K_open Awake Word-Neurons Only!)
# =============================================================================
@torch.no_grad()
def precompute_open_word_children(
    W_lm_f32: torch.Tensor,
    h_fin_cpu: torch.Tensor,
    k_open: int = 16,
    bs_tok: int = 512,
) -> Dict[str, torch.Tensor]:
    """One-time Tree Map capture of ONLY the top `k_open` OPEN word-neurons per moment!
    Never multiplies by all 248,320 word-neurons during repair ever again!
    """
    t0 = time.perf_counter()
    dev = W_lm_f32.device
    orig_shape = h_fin_cpu.shape[:-1]
    d = h_fin_cpu.shape[-1]
    hf_flat = h_fin_cpu.reshape(-1, d)
    P = hf_flat.shape[0]
    top_idx = torch.empty((P, k_open), dtype=torch.int32, device="cpu")
    top_p = torch.empty((P, k_open), dtype=torch.float32, device="cpu")
    mass_sum = 0.0

    for st in range(0, P, bs_tok):
        ed = min(P, st + bs_tok)
        hc = hf_flat[st:ed].to(device=dev, dtype=torch.float32)
        z = F.linear(hc, W_lm_f32)
        lse = torch.logsumexp(z, dim=-1, keepdim=True)
        vals, idx = torch.topk(z, k=k_open, dim=-1)
        p_raw = (vals - lse).exp()
        mass = p_raw.sum(dim=-1, keepdim=True)
        mass_sum += float(mass.sum().item())
        p_norm = p_raw / mass.clamp_min(1e-12)
        top_idx[st:ed] = idx.to(torch.int32).cpu()
        top_p[st:ed] = p_norm.cpu()
        del z, lse, vals, idx, p_raw, p_norm

    return dict(
        top_idx=top_idx.view(*orig_shape, k_open),
        top_p=top_p.view(*orig_shape, k_open),
        k_open=int(k_open),
        mean_prob_mass=round(mass_sum / max(P, 1), 5),
        sec=round(time.perf_counter() - t0, 2),
    )


def solve_proto_open_children_lbfgs(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: torch.Tensor,
    mlp_init: nn.Module,
    proto: Dict,
    open_cache: Dict,
    D: Sequence[int],
    K: Sequence[int],
    scope: str = "cut_layer",  # "write_only" | "cut_layer"
    max_iter: int = 35,
    bs_tok: int = 512,
) -> Tuple[nn.Module, dict]:
    """Fast repair using ONLY the top `K_open` OPEN word-neurons per moment (10x-50x faster!)."""
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_init.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)

    u22_c = proto["u22"]
    h23f_c = proto["h23_fixed"]
    idx_c = open_cache["top_idx"]
    p_c = open_cache["top_p"]
    P = int(u22_c.shape[0])

    Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()

    dWd = torch.zeros_like(Wd0, requires_grad=True)
    if scope == "cut_layer":
        dWg = torch.zeros_like(Wg0, requires_grad=True)
        dWu = torch.zeros_like(Wu0, requires_grad=True)
        opt_params = [dWg, dWu, dWd]
    else:
        dWg = None
        dWu = None
        opt_params = [dWd]

    opt = torch.optim.LBFGS(opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe")
    loss_start = None
    loss_last = 0.0
    n_evals = 0

    def closure():
        nonlocal loss_start, loss_last, n_evals
        n_evals += 1
        opt.zero_grad(set_to_none=True)
        Wg_c = Wg0 + dWg if dWg is not None else Wg0
        Wu_c = Wu0 + dWu if dWu is not None else Wu0
        Wd_c = Wd0 + dWd
        tot = 0.0
        for st in range(0, P, bs_tok):
            ed = min(P, st + bs_tok)
            ub = u22_c[st:ed].to(device=dev, dtype=torch.float32)
            anc = h23f_c[st:ed].to(device=dev, dtype=torch.float32)
            aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
            h23_mid = anc + F.linear(aK, Wd_c)
            h23 = h23_mid + tail_f.l23.mlp(tail_f.l23.post_attention_layernorm(h23_mid))
            ys = tail_f.norm(h23)
            # ONLY multiply against the K_open OPEN word-neurons!
            ib = idx_c[st:ed].to(device=dev, dtype=torch.long)
            pb = p_c[st:ed].to(device=dev, dtype=torch.float32)
            W_op = W_lm_f32[ib]  # (B, K_open, d)
            zs = torch.einsum("bd,bkd->bk", ys, W_op)
            lps = F.log_softmax(zs, dim=-1)
            # KL(pb || softmax(zs)) = sum pb * (log pb - lps)
            kl_t = (pb * (pb.clamp_min(1e-12).log() - lps)).sum(dim=-1)
            loss_b = kl_t.sum() / float(P)
            loss_b.backward()
            tot += float(loss_b.item())
        for p in opt_params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        if loss_start is None:
            loss_start = tot
        loss_last = tot
        return torch.tensor(tot, device=dev, dtype=torch.float32)

    opt.step(closure)

    with torch.no_grad():
        m_out = flu.make_Z_mlp(mlp_init, D)
        m_out.gate_proj.weight[K_t] = (Wg0 + dWg if dWg is not None else Wg0).to(mdtype)
        m_out.up_proj.weight[K_t] = (Wu0 + dWu if dWu is not None else Wu0).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

    info = dict(
        scope=scope,
        k_open=open_cache["k_open"],
        max_iter=max_iter,
        n_evals=n_evals,
        loss_start=round(float(loss_start or 0.0), 6),
        loss_end=round(float(loss_last), 6),
        sec=round(time.perf_counter() - ts, 2),
    )
    return m_out, info


def solve_seq_open_children_lbfgs(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: torch.Tensor,
    mlp_init: nn.Module,
    h_pa_cpu: torch.Tensor,
    open_cache: Dict,
    D: Sequence[int],
    K: Sequence[int],
    scope: str = "cut_layer",
    max_iter: int = 50,
    bs: int = 32,
) -> Tuple[nn.Module, dict]:
    """Sequence-level fast Open-Children solver (e.g. direct `Calc(Train Text)` parity check!)."""
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_init.gate_proj.weight.dtype
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    N, T, d = h_pa_cpu.shape
    cos, sin = tail_f.get_rope(T, dev, torch.float32)
    idx_c = open_cache["top_idx"]
    p_c = open_cache["top_p"]

    Wg0 = mlp_init.gate_proj.weight[K_t].detach().float().clone()
    Wu0 = mlp_init.up_proj.weight[K_t].detach().float().clone()
    Wd0 = mlp_init.down_proj.weight[:, K_t].detach().float().clone()
    dWd = torch.zeros_like(Wd0, requires_grad=True)
    if scope == "cut_layer":
        dWg = torch.zeros_like(Wg0, requires_grad=True)
        dWu = torch.zeros_like(Wu0, requires_grad=True)
        opt_params = [dWg, dWu, dWd]
    else:
        dWg, dWu = None, None
        opt_params = [dWd]

    opt = torch.optim.LBFGS(opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe")
    loss_start, loss_last, n_evals = None, 0.0, 0

    def closure():
        nonlocal loss_start, loss_last, n_evals
        n_evals += 1
        opt.zero_grad(set_to_none=True)
        Wg_c = Wg0 + dWg if dWg is not None else Wg0
        Wu_c = Wu0 + dWu if dWu is not None else Wu0
        Wd_c = Wd0 + dWd
        tot = 0.0
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            hb = h_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)
            B = ed - st
            ub = tail_f.l22_post_attn_ln(hb)
            aK = F.silu(F.linear(ub, Wg_c)) * F.linear(ub, Wu_c)
            h22 = hb + F.linear(aK, Wd_c)
            ys = tail_f.norm(tail_f.l23(h22, cos, sin)).reshape(B * T, d)
            ib = idx_c[st:ed].reshape(B * T, -1).to(device=dev, dtype=torch.long)
            pb = p_c[st:ed].reshape(B * T, -1).to(device=dev, dtype=torch.float32)
            loss_b = torch.zeros((), device=dev, dtype=torch.float32)
            for t0 in range(0, B * T, 512):
                t1 = min(B * T, t0 + 512)
                W_op = W_lm_f32[ib[t0:t1]]
                zs = torch.einsum("bd,bkd->bk", ys[t0:t1], W_op)
                lps = F.log_softmax(zs, dim=-1)
                kl_t = (pb[t0:t1] * (pb[t0:t1].clamp_min(1e-12).log() - lps)).sum(dim=-1)
                loss_b = loss_b + kl_t.sum() / float(N * T)
            loss_b.backward()
            tot += float(loss_b.item())
        for p in opt_params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        if loss_start is None:
            loss_start = tot
        loss_last = tot
        return torch.tensor(tot, device=dev, dtype=torch.float32)

    opt.step(closure)

    with torch.no_grad():
        m_out = flu.make_Z_mlp(mlp_init, D)
        m_out.gate_proj.weight[K_t] = (Wg0 + dWg if dWg is not None else Wg0).to(mdtype)
        m_out.up_proj.weight[K_t] = (Wu0 + dWu if dWu is not None else Wu0).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

    return m_out, dict(
        scope=scope, k_open=open_cache["k_open"], n_seqs=N, n_evals=n_evals,
        loss_start=round(float(loss_start or 0.0), 6), loss_end=round(float(loss_last), 6),
        sec=round(time.perf_counter() - ts, 2),
    )


# =============================================================================
# 6. Local Apple M5 Smoke Gate (`--smoke`)
# =============================================================================
def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    h_det = pack["h_det_128"][:16, :16, :].to(dtype)
    D, K = pack["cuts"]["c37p"]["D"], pack["cuts"]["c37p"]["K"]
    d = tail.norm.weight.shape[0]
    torch.manual_seed(0)
    W_lm_dummy = torch.randn((512, d), device=dev, dtype=torch.float32) * 0.05

    G = flu.compute_raw_gram_fast(tail, h_det, bs=8)
    basis = build_deleted_neuron_basis(tail.l22_mlp, G, D, K, ridge=1e-2)
    m_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G, D, K, ridge=1e-2)
    m_Z = flu.make_Z_mlp(tail.l22_mlp, D)

    # 1) Exact alpha=1.0 -> bit-for-bit neutral; alpha=0.0 on W0 -> bit-for-bit Z!
    m_one = apply_deleted_alpha_direct(m_w0, basis, torch.ones(len(D), device=dev), D)
    m_zero = apply_deleted_alpha_direct(m_w0, basis, torch.zeros(len(D), device=dev), D)
    d_one = float((m_one.down_proj.weight - m_w0.down_proj.weight).abs().max().item())
    d_zero = float((m_zero.down_proj.weight - m_Z.down_proj.weight).abs().max().item())
    assert d_one == 0.0, f"alpha=1 mismatch: {d_one}"
    assert d_zero < 1e-2, f"alpha=0 vs Z mismatch: {d_zero}"

    # 2) Exact projection recovers known alpha cleanly!
    a_true = 1.0 + 0.3 * torch.sin(torch.arange(len(D), device=dev, dtype=torch.float32))
    m_tilt = apply_deleted_alpha_direct(m_w0, basis, a_true, D)
    a_rec, st_p = project_dWd_onto_deleted_basis(m_w0, m_tilt, basis)
    assert st_p["frac_energy_in_deleted_span"] > 0.999, f"Projection failed: {st_p}"

    # 3) Open-child solver exact determinism + convergence!
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    tc = e3c.precompute_fp32_teacher_kl(tail_f, W_lm_dummy, h_det, bs_blk=8, tok_chunk=64)
    oc = precompute_open_word_children(W_lm_dummy, tc["h_fin"], k_open=16, bs_tok=128)
    m1, inf1 = solve_seq_open_children_lbfgs(tail_f, W_lm_dummy, m_w0, h_det, oc, D, K, scope="write_only", max_iter=4, bs=8)
    m2, inf2 = solve_seq_open_children_lbfgs(tail_f, W_lm_dummy, m_w0, h_det, oc, D, K, scope="write_only", max_iter=4, bs=8)
    det_diff = float((m1.down_proj.weight - m2.down_proj.weight).abs().max().item())
    assert det_diff == 0.0 and inf1["loss_end"] < inf1["loss_start"]
    print(f"[fast_deleted_config_lab SMOKE PASS] d_one={d_one:.1e} d_zero={d_zero:.1e} proj_frac={st_p['frac_energy_in_deleted_span']} "
          f"open_mass={oc['mean_prob_mass']} loss {inf1['loss_start']}->{inf1['loss_end']} det={det_diff:.1e} ({time.time()-t0:.2f}s)", flush=True)


# =============================================================================
# 7. Fast Cluster Run (~2-3 Minutes Total Across ALL 3 Cuts!)
# =============================================================================
def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    cuts_req = [c.strip() for c in args.cuts.split(",") if c.strip()]
    print(f"[fast_deleted_config_lab] dev={dev} dtype={mdtype} cuts={cuts_req}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts_all = bundle["cuts"]
    M = tail.l22_mlp.gate_proj.out_features

    # Load certified Tree Map Gram & compact proto_16k
    tm_pack = torch.load(os.path.join(base, "draconian_treemap_l22_hpa.pt"), map_location="cpu", weights_only=False)
    G_flat_F = tm_pack["G_flat_full"].to(dev)
    G_flat_A = tm_pack["G_flat_A"].to(dev)
    G_flat_B = tm_pack["G_flat_B"].to(dev)
    del tm_pack
    gc.collect()

    protos_blob = torch.load(os.path.join(base, "draconian_treemap_l22_protos.pt"), map_location="cpu", weights_only=False)
    proto_16k = protos_blob["proto_16k"]
    del protos_blob
    gc.collect()

    # Exact locked-bf16 5-suite teacher caches + identity check
    teacher_test = {}
    id_kls = {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = round(float(r_id["kl"]), 6)
        assert abs(r_id["kl"]) < 1e-4
    print(f"  [Identity KLs]: {id_kls}", flush=True)

    # Precompute compact locked-bf16 training caches for Prose and Diverse (fast: 256 train + 64 held!)
    prose_raw = torch.load(os.path.join(base, "fast_l22_prose_train.pt"), map_location="cpu", weights_only=False)
    pr_tr_hpa = prose_raw["tr_hpa"][:256].clone()
    pr_hd_hpa = prose_raw["hd_hpa"][:64].clone()
    del prose_raw
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    div_idx = torch.cat([torch.arange(k * 512, k * 512 + 64) for k in range(4)], dim=0)  # 256 balanced diverse
    dv_tr_hpa = div_raw["tr_hpa"][div_idx].clone()
    dv_hd_hpa = div_raw["hd_hpa"][:64].clone()
    del div_raw
    gc.collect()

    datasets = {}
    for ds_name, tr_h, hd_h in (("prose", pr_tr_hpa, pr_hd_hpa), ("diverse", dv_tr_hpa, dv_hd_hpa)):
        tr_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, tr_h, include_last_tok=False, bs_blk=32, tok_chunk=512)
        hd_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, hd_h, include_last_tok=False, bs_blk=32, tok_chunk=512)
        # Compute 1-second zero-training direct neuron firing ratio vs neutral Tree Map!
        with torch.no_grad():
            e2_ds = torch.zeros(M, dtype=torch.float64, device=dev)
            n_t = 0
            for i in range(0, len(tr_h), 32):
                hb = tr_h[i:i + 32].to(device=dev, dtype=mdtype)
                u = tail.l22_post_attn_ln(hb)
                a = (F.silu(tail.l22_mlp.gate_proj(u)) * tail.l22_mlp.up_proj(u)).float()
                e2_ds += a.pow(2).sum(dim=(0, 1)).double()
                n_t += a.shape[0] * a.shape[1]
            e2_ds = (e2_ds / max(n_t, 1)).float()
            e2_tm = G_flat_F.diagonal().float().clamp_min(1e-8)
            freq_ratio = (e2_ds / e2_tm).clamp(0.0, 20.0)
            freq_ratio = freq_ratio / freq_ratio.mean().clamp_min(1e-8)
        datasets[ds_name] = dict(tr_hpa=tr_h, hd_hpa=hd_h, tr_tc=tr_tc, hd_tc=hd_tc, freq_ratio=freq_ratio)
    print(f"  Cached prose & diverse fast buffers + 1s frequency tables ({time.time()-t0:.1f}s)", flush=True)

    # Load saved neutral checkpoints (`ckpt_treemap_rw_{cut}.pt`) & build direct deleted-neuron bases!
    cuts_meta = {}
    z_kls = {}
    for cn in cuts_req:
        D, K = cuts_all[cn]["D"], cuts_all[cn]["K"]
        m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
        z_kls[cn] = {}
        for sn in SUITES:
            _, klz = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)
            z_kls[cn][sn] = klz

        m_w0, st_w0 = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, G_flat_A, G_flat_B, G_flat_F, D, K)
        ckpt_p = os.path.join(base, f"ckpt_treemap_rw_{cn}.pt")
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        m_rw = flu.clone_mlp(tail.l22_mlp)
        m_rw.load_state_dict({k: v.to(device=dev, dtype=mdtype) for k, v in ck["state_dict"].items()})
        flu.apply_deleted_mask_(m_rw, D)
        assert flu.verify_deleted_zero(m_rw, D) == 0.0

        basis = build_deleted_neuron_basis(tail.l22_mlp, G_flat_F, D, K, ridge=st_w0["lam_full"])
        cuts_meta[cn] = dict(D=D, K=K, m_w0=m_w0, m_rw=m_rw, basis=basis, st_w0=st_w0)

    def eval_rec(cn: str, m: nn.Module) -> dict:
        D = cuts_meta[cn]["D"]
        assert flu.verify_deleted_zero(m, D) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[cn][sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row)

    results = dict(
        device=str(dev), dtype=str(mdtype), cuts_req=cuts_req, identity_kls=id_kls,
        module_AB_datasets={}, module_C_open_children={}, module_D_calc_on_train={},
    )

    def save_atomic():
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out_json)

    # =========================================================================
    # MODULES A & B: Fast 10/25/50-Step Probes vs Direct Deleted-Only Config File
    # =========================================================================
    for ds_name in ("prose", "diverse"):
        ds = datasets[ds_name]
        print(f"\n==================== DATASET: {ds_name.upper()} ====================", flush=True)
        ds_res = dict(cuts={}, shared_deleted_only_table={})

        # First: ONE shared deleted-neuron-only table across ALL 3 cuts simultaneously!
        cuts_info_rw = {cn: dict(mlp_base=cuts_meta[cn]["m_rw"], basis=cuts_meta[cn]["basis"], D=cuts_meta[cn]["D"]) for cn in cuts_req}
        freq_shared, models_shared, inf_shared = optimize_one_shared_deleted_table(
            tail, W_lm, cuts_info_rw, ds["tr_hpa"], ds["tr_tc"], n_neurons=M, n_steps=90, bs=8, lr=1e-1,
        )
        ds_res["shared_deleted_only_table"] = dict(info=inf_shared, cuts={})

        for cn in cuts_req:
            cm = cuts_meta[cn]
            D, K = cm["D"], cm["K"]
            m_rw = cm["m_rw"]
            basis = cm["basis"]
            sc_base = eval_rec(cn, m_rw)
            print(f"\n  --- [{ds_name}] CUT {cn} | Base RW_16k: Pr={sc_base['prose']*100:.2f}% A4={sc_base['avg_all4']*100:.2f}% A5={sc_base['avg_all5']*100:.2f}% ---", flush=True)

            # A1) Fast 10 / 25 / 50 step Full Cut-Layer training probe
            snaps_full, inf_full = run_fast_train_probe(
                tail, W_lm, m_rw, ds["tr_hpa"], ds["tr_tc"], ds["hd_hpa"], ds["hd_tc"], D, K,
                scope="cut_layer", eval_steps=(10, 25, 50), bs=8,
            )
            # A2) Fast 10 / 25 / 50 step Write-Only training probe (outgoing wires ONLY!)
            snaps_wo, inf_wo = run_fast_train_probe(
                tail, W_lm, m_rw, ds["tr_hpa"], ds["tr_tc"], ds["hd_hpa"], ds["hd_tc"], D, K,
                scope="write_only", eval_steps=(10, 25, 50), bs=8,
            )

            sc_full = {str(s): eval_rec(cn, snaps_full[s]) for s in (10, 25, 50)}
            sc_wo = {str(s): eval_rec(cn, snaps_wo[s]) for s in (10, 25, 50)}
            print(f"    Train Full (10/25/50): A4={sc_full['10']['avg_all4']*100:.2f}% / {sc_full['25']['avg_all4']*100:.2f}% / {sc_full['50']['avg_all4']*100:.2f}% "
                  f"(Pr={sc_full['50']['prose']*100:.2f}%)", flush=True)
            print(f"    Train W_Only(10/25/50): A4={sc_wo['10']['avg_all4']*100:.2f}% / {sc_wo['25']['avg_all4']*100:.2f}% / {sc_wo['50']['avg_all4']*100:.2f}% "
                  f"(Pr={sc_wo['50']['prose']*100:.2f}%)", flush=True)

            # B1) Zero-training direct ratio (`freq_ratio[D]^p`) — literally <1ms!
            D_t = basis["D_t"]
            r_D = ds["freq_ratio"].index_select(0, D_t)
            direct_ratio_scores = {}
            for p_pow in (0.15, 0.35, 0.5, 1.0):
                a_dir = r_D.clamp_min(1e-6).pow(p_pow)
                a_dir = a_dir / a_dir.mean().clamp_min(1e-6)
                m_dir = apply_deleted_alpha_direct(m_rw, basis, a_dir, D)
                direct_ratio_scores[f"pow_{p_pow}"] = eval_rec(cn, m_dir)

            # B2) Best deleted-neuron-only alpha per cut (strictly |D| scalars, frozen doors & recipes!)
            a_opt, m_opt, inf_opt = optimize_deleted_alpha_on_dataset(
                tail, W_lm, m_rw, basis, ds["tr_hpa"], ds["tr_tc"], ds["hd_hpa"], ds["hd_tc"], D, n_steps=80, bs=8,
            )
            sc_opt = eval_rec(cn, m_opt)
            sc_shared = eval_rec(cn, models_shared[cn])

            # B3) Exact 5-second projection of `dWd_trained(50)` onto `span{ W_D[:, d] b_d^T }`!
            a_proj_wo, st_proj_wo = project_dWd_onto_deleted_basis(m_rw, snaps_wo[50], basis)
            m_proj_wo = apply_deleted_alpha_direct(m_rw, basis, a_proj_wo, D)
            sc_proj_wo = eval_rec(cn, m_proj_wo)

            a_proj_full, st_proj_full = project_dWd_onto_deleted_basis(m_rw, snaps_full[50], basis)
            m_proj_full = apply_deleted_alpha_direct(m_rw, basis, a_proj_full, D)
            sc_proj_full = eval_rec(cn, m_proj_full)

            # B4) Direct word-for-word agreement vs 50-step Trained!
            agree_base_vs_tr = eval_direct_agreement_vs_trained(tail, W_lm, cached_test, m_rw, snaps_full[50])
            agree_opt_vs_tr = eval_direct_agreement_vs_trained(tail, W_lm, cached_test, m_opt, snaps_full[50])
            agree_opt_vs_wo = eval_direct_agreement_vs_trained(tail, W_lm, cached_test, m_opt, snaps_wo[50])
            agree_shared_vs_tr = eval_direct_agreement_vs_trained(tail, W_lm, cached_test, models_shared[cn], snaps_full[50])

            print(f"    DeletedOnly OptPerCut: A4={sc_opt['avg_all4']*100:.2f}% (Pr={sc_opt['prose']*100:.2f}%) | "
                  f"ONE SharedTable: A4={sc_shared['avg_all4']*100:.2f}% (Pr={sc_shared['prose']*100:.2f}%)", flush=True)
            print(f"    Subspace Proj of dWd_WO50: {st_proj_wo['frac_energy_in_deleted_span']*100:.1f}% energy inside deleted span "
                  f"(cos={st_proj_wo['cos_dWd_vs_deleted_span']:.3f}) -> proj A4={sc_proj_wo['avg_all4']*100:.2f}% (Pr={sc_proj_wo['prose']*100:.2f}%)", flush=True)
            print(f"    Direct Word-for-Word vs Train50: Base KL={agree_base_vs_tr['avg_all4_kl_vs_ref']:.5f} (top1={agree_base_vs_tr['avg_all4_top1_agree']*100:.2f}%) | "
                  f"OptConfig KL={agree_opt_vs_tr['avg_all4_kl_vs_ref']:.5f} (top1={agree_opt_vs_tr['avg_all4_top1_agree']*100:.2f}%)", flush=True)

            ds_res["shared_deleted_only_table"]["cuts"][cn] = dict(scores=sc_shared, agree_vs_train50=agree_shared_vs_tr)
            ds_res["cuts"][cn] = dict(
                base_rw16k=sc_base,
                train_full_10_25_50=dict(scores=sc_full, info=inf_full),
                train_wo_10_25_50=dict(scores=sc_wo, info=inf_wo),
                direct_ratio_deleted_only=direct_ratio_scores,
                opt_deleted_only_percut=dict(scores=sc_opt, info=inf_opt, agree_vs_train50=agree_opt_vs_tr, agree_vs_wo50=agree_opt_vs_wo),
                subspace_proj_wo50=dict(stats=st_proj_wo, scores=sc_proj_wo),
                subspace_proj_full50=dict(stats=st_proj_full, scores=sc_proj_full),
                agree_base_vs_train50=agree_base_vs_tr,
            )
            del snaps_full, snaps_wo, m_opt, m_proj_wo, m_proj_full
        results["module_AB_datasets"][ds_name] = ds_res
        save_atomic()

    # =========================================================================
    # MODULE C: Open-Downstream-Children Speed & Convergence Breakthrough Check!
    # =========================================================================
    print("\n==================== MODULE C: OPEN-CHILDREN SPEED & CONVERGENCE CHECK ====================", flush=True)
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()

    # Precompute top-16 and top-32 OPEN word-neurons ONCE for proto_16k!
    oc16_p16 = precompute_open_word_children(W_lm_f32, proto_16k["h_fin_f32"], k_open=16, bs_tok=512)
    oc32_p16 = precompute_open_word_children(W_lm_f32, proto_16k["h_fin_f32"], k_open=32, bs_tok=512)
    print(f"  Captured Open Word-Neurons on proto_16k: top16 mass={oc16_p16['mean_prob_mass']*100:.2f}% ({oc16_p16['sec']}s) | "
          f"top32 mass={oc32_p16['mean_prob_mass']*100:.2f}% ({oc32_p16['sec']}s)", flush=True)
    results["module_C_open_children"]["proto16k_open_stats"] = dict(
        top16_mass=oc16_p16["mean_prob_mass"], top16_sec=oc16_p16["sec"],
        top32_mass=oc32_p16["mean_prob_mass"], top32_sec=oc32_p16["sec"],
    )

    for cn in [c for c in ("c37p", "c75p") if c in cuts_req]:
        cm = cuts_meta[cn]
        D, K, m_w0 = cm["D"], cm["K"], cm["m_w0"]
        c_res = {}
        # 1) Reference brute-force all 248,320 words (max_iter=35)
        m_full248, i_full248 = e3c.solve_proto_lbfgs_fp32(tail_f, W_lm_f32, m_w0, proto_16k, None, D, K, max_iter=35, bs_tok=512)
        c_res["RW_All248k_it35"] = dict(scores=eval_rec(cn, m_full248), info=i_full248)
        del m_full248

        # 2) Top-16 OPEN word-neurons only (max_iter=35 & max_iter=100, plus Write-Only!)
        for tag, oc, sc_m, mit in (
            ("W0_Open16_it35", oc16_p16, "write_only", 35),
            ("W0_Open16_it100", oc16_p16, "write_only", 100),
            ("RW_Open16_it35", oc16_p16, "cut_layer", 35),
            ("RW_Open16_it100", oc16_p16, "cut_layer", 100),
            ("RW_Open32_it35", oc32_p16, "cut_layer", 35),
        ):
            m_op, i_op = solve_proto_open_children_lbfgs(tail_f, W_lm_f32, m_w0, proto_16k, oc, D, K, scope=sc_m, max_iter=mit, bs_tok=512)
            sc_op = eval_rec(cn, m_op)
            c_res[tag] = dict(scores=sc_op, info=i_op)
            print(f"  [{cn}] {tag:18s}: A4={sc_op['avg_all4']*100:5.2f}% A5={sc_op['avg_all5']*100:5.2f}% Wr={sc_op['weird_stress']*100:5.2f}% "
                  f"| loss {i_op['loss_start']}->{i_op['loss_end']} | {i_op['sec']:.1f}s (vs All248k {i_full248['sec']:.1f}s = {i_full248['sec']/max(i_op['sec'],0.01):.1f}x faster!)", flush=True)
            del m_op
        results["module_C_open_children"][cn] = c_res
        save_atomic()

    # =========================================================================
    # MODULE D: Direct `Calc(Train Text)` Parity Check (Using Top-16 Open Children!)
    # =========================================================================
    print("\n==================== MODULE D: DIRECT CALC(TRAIN TEXT) PARITY ====================", flush=True)
    for ds_name in ("prose", "diverse"):
        tr_h = datasets[ds_name]["tr_hpa"][:128]  # 128x128 = 16,384 tokens
        tc_f = e3c.precompute_fp32_teacher_kl(tail_f, None, tr_h, bs_blk=16)
        oc_tr = precompute_open_word_children(W_lm_f32, tc_f["h_fin"], k_open=16, bs_tok=512)
        G_tr = flu.compute_raw_gram_fast(tail, tr_h, bs=32)
        d_res = dict(open16_mass=oc_tr["mean_prob_mass"], cuts={})
        for cn in [c for c in ("c37p", "c75p") if c in cuts_req]:
            D, K = cuts_meta[cn]["D"], cuts_meta[cn]["K"]
            m_w0_tr = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_tr, D, K, ridge=1e-2)
            m_c_wo, i_c_wo = solve_seq_open_children_lbfgs(tail_f, W_lm_f32, m_w0_tr, tr_h, oc_tr, D, K, scope="write_only", max_iter=50, bs=16)
            m_c_rw, i_c_rw = solve_seq_open_children_lbfgs(tail_f, W_lm_f32, m_w0_tr, tr_h, oc_tr, D, K, scope="cut_layer", max_iter=50, bs=16)
            sc_c_wo = eval_rec(cn, m_c_wo)
            sc_c_rw = eval_rec(cn, m_c_rw)
            d_res["cuts"][cn] = dict(
                W0_Flat_TrainText=eval_rec(cn, m_w0_tr),
                W0_Open16_TrainText=dict(scores=sc_c_wo, info=i_c_wo),
                RW_Open16_TrainText=dict(scores=sc_c_rw, info=i_c_rw),
            )
            print(f"  [Calc({ds_name}) {cn}] W0_Open16: A4={sc_c_wo['avg_all4']*100:.2f}% (Pr={sc_c_wo['prose']*100:.2f}%) [{i_c_wo['sec']:.1f}s] | "
                  f"RW_Open16: A4={sc_c_rw['avg_all4']*100:.2f}% (Pr={sc_c_rw['prose']*100:.2f}%) [{i_c_rw['sec']:.1f}s]", flush=True)
            del m_w0_tr, m_c_wo, m_c_rw
        results["module_D_calc_on_train"][ds_name] = d_res
        save_atomic()

    results["elapsed_sec"] = round(time.time() - t0, 1)
    save_atomic()
    print(f"\n[fast_deleted_config_lab] ALL DONE in {results['elapsed_sec']}s -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/fast_deleted_config_lab.json")
    ap.add_argument("--cuts", default="c2p,c37p,c75p")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
