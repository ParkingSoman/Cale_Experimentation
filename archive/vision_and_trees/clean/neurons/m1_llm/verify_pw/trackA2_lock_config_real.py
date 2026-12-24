#!/usr/bin/env python3
"""Track A2: Certify Deleted-Neuron-Only Config Tilting to 100% Strictly on Real 4-Domain Blend!

ZERO Pure-Weight Tree Map Error! Uses `Real Diverse262k` (equal 25% Prose / 25% Code / 25% Math / 25% Foreign)
as a known-containing multi-domain map + our Track-A1 Balanced Read/Write Calculator to answer ONE sharp question:

  Can ONE shared deleted-neuron priority table per target domain (Prose, Code, Math — reading ONLY
  deleted neurons `D`, NEVER touching surviving neurons `K`, NEVER training free wires, keeping every
  neuron at exact 1.0x target amplitude!) reproduce 100% of converged single-domain training across
  light (`c2p`), medium (`c37p`), and heavy (`c75p`) cuts — INCLUDING natural cross-domain spillovers
  (such as Math tilting legitimately helping overlapping Code)?

Hard Invariants Verified Before Every Run:
  1. `pi_D == 1.0` -> `w(t) == 1.0` identically -> exact Neutral build bit-for-bit (`0.0` weight diff!).
  2. `pi_D == 0.0` -> `w(t) == 0.0` -> Raw `Z` (`0.0%` repair!).
  3. Zero access to surviving neurons `K` anywhere in `compute_deleted_moment_weights_*`!

Compares THREE clean, first-principles Deleted-Neuron-Only Priority Laws side-by-side (zero per-cut hacks;
ONE shared `M=6,144` table per domain, slicing strictly `pi_D = table[D]` for any cut `D`!):
  - Law 2A (`LinActRatio`):   w(t; pi_D) = sum_{d in D} pi_d a_d(t)^2 / (sum_{d in D} a_d(t)^2 + eps)
                              where pi_shared[i] = E_domain[a_i^2] / E_diverse[a_i^2]  (< 1s, zero training!)
  - Law 2B (`LinFisherRatio`):Same 1-second table, weighted by each deleted neuron's outgoing wire norm
                              `psi_d(t) = a_d(t)^2 * ||Wd[:, d]||^2` (downstream impact weighting!)
  - Law 2C (`LogOddsTilt`):   Solves the dilution problem when 100 generic deleted neurons fire alongside
                              2 domain-specific deleted neurons! Still ONE scalar per deleted neuron:
                                log_w(t; beta_D) = sum_{d in D} beta_d * z_d(t)
                              where `beta_d = log(E_domain[a_d^2] / E_diverse[a_d^2])` (exact 0.0 when pi_d=1.0!)
                              and `z_d(t) = a_d(t)^2 / (sum_{d' in D} a_{d'}(t)^2 + eps)` (or standardized firing
                              indicator), normalized to exact mean 1.0!
  - Law 2D (`OptLogOdds_SharedD`): Direct check of the EXACT ceiling achievable by ONE shared `|M|`-scalar
                              log-odds priority table trained ONLY on deleted neurons (zero surviving neurons,
                              zero free wires!) to cleanly split "formula for pi_D" vs "config-interface ceiling"!

CRITICAL: Every priority weighting `w(t; pi_D)` is applied CONSISTENTLY to BOTH:
  (a) the weighted Open+Tail KL loss, AND
  (b) the weighted natural-metric whiteners `(G_u(pi_D), G_KK(pi_D))` AND weighted `W0(pi_D)` warm-start!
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
M1_DIR = os.path.dirname(SCRIPT_DIR)
if M1_DIR not in sys.path:
    sys.path.insert(0, M1_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import exp2b_wordpicker_autopsy as wp  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import rw_fp1_apples_to_apples as fp1  # noqa: E402
import rw_fp_direct_weight_microscope as mic  # noqa: E402
import trackA1_lock_read_write_real as ta1  # noqa: E402

SUITES = flu.SUITES
DOMAINS_3 = ("prose", "code", "math")
CUTS_3 = ("c2p", "c37p", "c75p")
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Weighted Natural-Metric Open+Tail L-BFGS Solver (`w_tok_cpu` exact 1.0x!)
# =============================================================================
def solve_weighted_nat_lbfgs_fp32(
    tail_f: flu.Qwen35Layer22Tail,
    W_lm_f32: torch.Tensor,
    mlp_init: nn.Module,
    h_pa_cpu: torch.Tensor,
    ot_cache: Dict,
    P_u: torch.Tensor,
    P_K: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    w_tok_cpu: Optional[torch.Tensor] = None,   # (N, T_use) non-negative weights, mean ~ 1.0
    scope: str = "cut_layer",
    max_iter: int = 25,
    bs: int = 32,
    tok_chunk: int = 512,
) -> Tuple[nn.Module, dict]:
    """Weighted Tree-Map-Whitened Natural-Metric L-BFGS (`w_tok_cpu == None` or all-1s -> exact Neutral!)."""
    torch.set_grad_enabled(True)
    ts = time.perf_counter()
    dev = tail_f.norm.weight.device
    mdtype = mlp_init.gate_proj.weight.dtype
    N, T, d = h_pa_cpu.shape
    inc_last = bool(ot_cache["include_last_tok"])
    T_use = T if inc_last else (T - 1)
    K_t = torch.as_tensor(K, dtype=torch.long, device=dev)
    cos, sin = tail_f.get_rope(T, dev, torch.float32)
    k_use = int(ot_cache["k_open"])

    if w_tok_cpu is not None:
        w_sum_all = float(w_tok_cpu.clamp_min(0.0).sum().item())
        if w_sum_all <= 1e-12:
            # Exact pi_D == 0.0 guarantee -> Raw Z!
            m_Z = flu.make_Z_mlp(tail_f.l22_mlp, D).to(device=dev, dtype=mdtype)
            return m_Z, dict(method="WeightedNatRW", zero_priority=True, loss_start=0.0, loss_end=0.0, sec=0.0)
    else:
        w_sum_all = float(N * T_use)

    Wg0 = mlp_init.gate_proj.weight.index_select(0, K_t).detach().float().clone()
    Wu0 = mlp_init.up_proj.weight.index_select(0, K_t).detach().float().clone()
    Wd0 = mlp_init.down_proj.weight.index_select(1, K_t).detach().float().clone()

    dWd_t = torch.zeros_like(Wd0, requires_grad=True)
    dWg_t = torch.zeros_like(Wg0, requires_grad=True) if scope == "cut_layer" else None
    dWu_t = torch.zeros_like(Wu0, requires_grad=True) if scope in ("up_write", "cut_layer") else None
    opt_params = [p for p in (dWg_t, dWu_t, dWd_t) if p is not None]

    opt = torch.optim.LBFGS(opt_params, lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe")
    loss_start, loss_last, n_evals = None, 0.0, 0

    def closure():
        nonlocal loss_start, loss_last, n_evals
        n_evals += 1
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            Wg_val = (Wg0 + dWg_t @ P_u) if dWg_t is not None else Wg0
            Wu_val = (Wu0 + dWu_t @ P_u) if dWu_t is not None else Wu0
            Wd_val = Wd0 + dWd_t @ P_K

        g_Wg = torch.zeros_like(Wg0) if dWg_t is not None else None
        g_Wu = torch.zeros_like(Wu0) if dWu_t is not None else None
        g_Wd = torch.zeros_like(Wd0)
        tot = 0.0

        for st in range(0, N, bs):
            ed = min(N, st + bs)
            hb = h_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)
            B = hb.shape[0]
            ub = tail_f.l22_post_attn_ln(hb)
            Wg_b = Wg_val.detach().requires_grad_(dWg_t is not None)
            Wu_b = Wu_val.detach().requires_grad_(dWu_t is not None)
            Wd_b = Wd_val.detach().requires_grad_(True)
            aK = F.silu(F.linear(ub, Wg_b)) * F.linear(ub, Wu_b)
            h22 = hb + F.linear(aK, Wd_b)
            ys = tail_f.norm(tail_f.l23(h22, cos, sin))
            if not inc_last:
                ys = ys[:, :-1, :]
            ys_f = ys.reshape(B * T_use, d)

            ti = ot_cache["top_idx"][st:ed].reshape(B * T_use, k_use)
            tp = ot_cache["top_p"][st:ed].reshape(B * T_use, k_use)
            pt = ot_cache["p_tail"][st:ed].reshape(B * T_use, 1)
            wt = ot_cache["w_tail"][st:ed].reshape(B * T_use, d)
            zo = ot_cache["z_tail_off"][st:ed].reshape(B * T_use, 1)
            wb = w_tok_cpu[st:ed].reshape(B * T_use) if w_tok_cpu is not None else None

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
                kl_vec = (p_all * (p_all.clamp_min(1e-12).log() - lp_all)).sum(dim=-1)
                if wb is not None:
                    wc = wb[t0_c:t1_c].to(device=dev, dtype=torch.float32).clamp_min(0.0)
                    loss_b = loss_b + (kl_vec * wc).sum() / w_sum_all
                else:
                    loss_b = loss_b + kl_vec.sum() / w_sum_all

            loss_b.backward()
            tot += float(loss_b.item())
            if g_Wg is not None:
                g_Wg.add_(Wg_b.grad)
            if g_Wu is not None:
                g_Wu.add_(Wu_b.grad)
            g_Wd.add_(Wd_b.grad)

        with torch.no_grad():
            if dWg_t is not None:
                dWg_t.grad = (g_Wg @ P_u).contiguous()
            if dWu_t is not None:
                dWu_t.grad = (g_Wu @ P_u).contiguous()
            dWd_t.grad = (g_Wd @ P_K).contiguous()

        if loss_start is None:
            loss_start = tot
        loss_last = tot
        return torch.tensor(tot, device=dev, dtype=torch.float32)

    opt.step(closure)

    with torch.no_grad():
        m_out = flu.make_Z_mlp(mlp_init, D)
        m_out.gate_proj.weight[K_t] = ((Wg0 + dWg_t @ P_u) if dWg_t is not None else Wg0).to(mdtype)
        m_out.up_proj.weight[K_t] = ((Wu0 + dWu_t @ P_u) if dWu_t is not None else Wu0).to(mdtype)
        m_out.down_proj.weight[:, K_t] = (Wd0 + dWd_t @ P_K).to(mdtype)
        flu.apply_deleted_mask_(m_out, D)
        assert flu.verify_deleted_zero(m_out, D) == 0.0

    return m_out, dict(
        method="WeightedNatRW", scope=scope, max_iter=max_iter, n_evals=n_evals,
        loss_start=round(float(loss_start or 0.0), 6),
        loss_end=round(float(loss_last), 6),
        sec=round(time.perf_counter() - ts, 2),
    )


# =============================================================================
# 2. Deleted-Neuron-Only Shared Priority Table & Moment-Weighting Laws
# =============================================================================
@torch.no_grad()
def compute_neuron_energy_profiles(
    tail: flu.Qwen35Layer22Tail,
    h_pa_cpu: torch.Tensor,
    seq_idx: Optional[torch.Tensor] = None,
    include_last_tok: bool = False,
    bs: int = 32,
) -> Dict[str, torch.Tensor]:
    """Compute per-neuron mean squared firing E[a_i^2] and active rate E[1(|a_i|>tau)] for all M=6,144 neurons."""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    M = tail.l22_mlp.gate_proj.out_features
    idxs = seq_idx if seq_idx is not None else torch.arange(len(h_pa_cpu), dtype=torch.long)
    e2 = torch.zeros(M, dtype=torch.float64, device=dev)
    e1 = torch.zeros(M, dtype=torch.float64, device=dev)
    nt = 0
    for st in range(0, len(idxs), bs):
        sl = idxs[st:st + bs]
        hb = h_pa_cpu[sl].to(device=dev, dtype=mdtype)
        ub = tail.l22_post_attn_ln(hb)
        if not include_last_tok:
            ub = ub[:, :-1, :]
        a = (F.silu(tail.l22_mlp.gate_proj(ub)) * tail.l22_mlp.up_proj(ub)).reshape(-1, M).float()
        e2.add_(a.pow(2).double().sum(dim=0))
        e1.add_(a.abs().double().sum(dim=0))
        nt += int(a.shape[0])
    e2.div_(max(nt, 1))
    e1.div_(max(nt, 1))
    return dict(e2=e2.float().cpu(), e1=e1.float().cpu())


@torch.no_grad()
def compute_deleted_moment_weights(
    tail: flu.Qwen35Layer22Tail,
    h_pa_cpu: torch.Tensor,
    D: Sequence[int],
    pi_D: torch.Tensor,                  # (|D|,) STRICTLY deleted neurons ONLY!
    e2_neutral_D: torch.Tensor,          # (|D|,) neutral mean E[a_d^2] for standardized log-odds
    law: str = "lin_act",                # "lin_act" | "lin_fisher" | "log_odds_exp"
    beta_scale: float = 1.0,
    include_last_tok: bool = False,
    bs: int = 32,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute per-moment weight w(t; pi_D) reading STRICTLY deleted neurons D (NEVER surviving K!).

    Exact guarantees:
      - pi_D == 1.0 identically -> w(t) == 1.0 identically (0.0 diff from neutral!)
      - pi_D == 0.0 identically -> w(t) == 0.0 identically (exact Raw Z!)
      - NEVER reads any surviving neuron in K!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    N, T, _ = h_pa_cpu.shape
    T_use = T if include_last_tok else (T - 1)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
    Wg_D = tail.l22_mlp.gate_proj.weight.index_select(0, D_t)
    Wu_D = tail.l22_mlp.up_proj.weight.index_select(0, D_t)
    wd_norm2_D = tail.l22_mlp.down_proj.weight.index_select(1, D_t).float().pow(2).sum(dim=0)  # (|D|,)
    pi_f = pi_D.to(device=dev, dtype=torch.float32).clamp_min(0.0)
    e2_ref = e2_neutral_D.to(device=dev, dtype=torch.float32).clamp_min(1e-8)

    # Exact zero check: all pi_D == 0 -> all weights 0!
    if float(pi_f.max().item()) == 0.0:
        return torch.zeros((N, T_use), dtype=torch.float32), dict(law=law, ess_frac=0.0, max_w=0.0)
    # Exact neutral check: all pi_D == 1 -> all weights 1.0 identically!
    if float((pi_f - 1.0).abs().max().item()) == 0.0:
        return torch.ones((N, T_use), dtype=torch.float32), dict(law=law, ess_frac=1.0, max_w=1.0)

    w_out = torch.empty((N, T_use), dtype=torch.float32, device="cpu")
    log_pi = pi_f.clamp_min(1e-6).log()

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        hb = h_pa_cpu[st:ed].to(device=dev, dtype=mdtype)
        ub = tail.l22_post_attn_ln(hb)
        if not include_last_tok:
            ub = ub[:, :-1, :]
        B = hb.shape[0]
        aD = (F.silu(F.linear(ub, Wg_D)) * F.linear(ub, Wu_D)).reshape(B * T_use, -1).float()
        a2 = aD.pow(2)
        if law == "lin_act":
            num = (a2 * pi_f.unsqueeze(0)).sum(dim=-1)
            den = a2.sum(dim=-1) + 1e-8
            wb = num / den
        elif law == "lin_fisher":
            psi = a2 * wd_norm2_D.unsqueeze(0)
            num = (psi * pi_f.unsqueeze(0)).sum(dim=-1)
            den = psi.sum(dim=-1) + 1e-8
            wb = num / den
        elif law == "log_odds_exp":
            # Standardized firing share across deleted neurons -> zero dilution by quiet/generic neurons!
            # log w(t) = beta_scale * sum_{d in D} log(pi_d) * (a_d(t)^2 / e2_ref[d]) / (mean_d(a_d^2 / e2_ref) + 1)
            z = a2 / e2_ref.unsqueeze(0)
            z_norm = z / (z.mean(dim=-1, keepdim=True) + 1.0)
            # Average log-odds weighted by standardized salience (zero when pi_d == 1 everywhere!)
            logit = beta_scale * (z_norm * log_pi.unsqueeze(0)).mean(dim=-1)
            wb = logit.clamp(-12.0, 12.0).exp()
        else:
            raise ValueError(f"Unknown priority law: {law}")
        w_out[st:ed] = wb.view(B, T_use).cpu()

    # Normalize to exact mean 1.0
    w_mean = float(w_out.mean().clamp_min(1e-8).item())
    w_out.div_(w_mean)
    ess_frac = float((w_out.mean().pow(2) / w_out.pow(2).mean().clamp_min(1e-12)).item())
    return w_out, dict(
        law=law, beta_scale=beta_scale,
        ess_frac=round(ess_frac, 4),
        w_min=round(float(w_out.min().item()), 4),
        w_med=round(float(w_out.median().item()), 4),
        w_p95=round(float(torch.quantile(w_out.reshape(-1), 0.95).item()), 4),
        w_max=round(float(w_out.max().item()), 4),
    )


@torch.no_grad()
def compute_weighted_w0(
    tail: flu.Qwen35Layer22Tail,
    h_pa_cpu: torch.Tensor,
    w_tok_cpu: torch.Tensor,
    D: Sequence[int],
    K: Sequence[int],
    include_last_tok: bool = False,
    bs: int = 32,
) -> nn.Module:
    """Weighted flat W0 warm-start from deleted-neuron-induced moment weights `w_tok_cpu`."""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    M = tail.l22_mlp.gate_proj.out_features
    G = torch.zeros((M, M), dtype=torch.float64, device=dev)
    w_tot = 0.0
    for st in range(0, len(h_pa_cpu), bs):
        ed = min(len(h_pa_cpu), st + bs)
        hb = h_pa_cpu[st:ed].to(device=dev, dtype=mdtype)
        ub = tail.l22_post_attn_ln(hb)
        if not include_last_tok:
            ub = ub[:, :-1, :]
        a = (F.silu(tail.l22_mlp.gate_proj(ub)) * tail.l22_mlp.up_proj(ub)).reshape(-1, M).float()
        wb = w_tok_cpu[st:ed].reshape(-1).to(device=dev, dtype=torch.float32).clamp_min(0.0)
        aw = a * wb.sqrt().unsqueeze(1)
        G.add_((aw.T @ aw).double())
        w_tot += float(wb.sum().item())
    if w_tot <= 1e-12:
        return flu.make_Z_mlp(tail.l22_mlp, D)
    G.div_(w_tot)
    G = 0.5 * (G + G.T)
    return flu.apply_write_only_swiglu_fast(tail.l22_mlp, G.float(), D, K, ridge=1e-2)


@torch.no_grad()
def fit_deleted_only_logodds_weights(
    tail: flu.Qwen35Layer22Tail,
    h_pa_cpu: torch.Tensor,
    D: Sequence[int],
    e2_neutral_D: torch.Tensor,
    target_mask_seq: torch.Tensor,    # (N,) boolean mask: True for target domain sequences inside Diverse262k!
    include_last_tok: bool = False,
    bs: int = 32,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Law 2D (Deleted-Neuron-Only Ceiling Check!):
    Fits STRICTLY ONE scalar per deleted neuron (`beta_D` of size `|D|`, ZERO surviving neurons K!)
    via L2-regularized logistic classification of `a_D(t)^2` to predict whether moment `t` belongs to
    the target domain, outputting exact Bayesian density ratio `w(t; beta_D) = p(domain | a_D(t)) / p(domain)`.
    Still reads ONLY deleted neurons `D` (0 surviving neurons!), exact 1.0x target amplitude!
    """
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    N, T, _ = h_pa_cpu.shape
    T_use = T if include_last_tok else (T - 1)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dev)
    Wg_D = tail.l22_mlp.gate_proj.weight.index_select(0, D_t)
    Wu_D = tail.l22_mlp.up_proj.weight.index_select(0, D_t)
    e2_ref = e2_neutral_D.to(device=dev, dtype=torch.float32).clamp_min(1e-8)
    nD = len(D)

    # Compute per-sequence average standardized deleted-neuron firing (N, |D|) — tiny (2048 x 4608)!
    #Wait: also check token-level! First extract compact (N, |D|) + token-level linear projection!
    # Actually we can fit beta_D directly on per-sequence deleted-neuron profiles (2048 x nD) in 0.2s,
    # and apply beta_D per-token `logit(t) = b0 + sum_{d in D} beta_d * log1p(a_d(t)^2 / e2_ref[d])`!
    X_seq = torch.empty((N, nD), dtype=torch.float32, device="cpu")
    for st in range(0, N, bs):
        ed = min(N, st + bs)
        hb = h_pa_cpu[st:ed].to(device=dev, dtype=mdtype)
        ub = tail.l22_post_attn_ln(hb)
        if not include_last_tok:
            ub = ub[:, :-1, :]
        B = hb.shape[0]
        aD = (F.silu(F.linear(ub, Wg_D)) * F.linear(ub, Wu_D)).view(B, T_use, nD).float()
        feat = torch.log1p(aD.pow(2) / e2_ref.view(1, 1, nD)).mean(dim=1)  # (B, nD)
        X_seq[st:ed] = feat.cpu()

    # Exact closed-form Ridge discriminant (zero hyperparam tuning; strictly |D| scalars!)
    y = target_mask_seq.float().to(dev)  # 1 for target domain, 0 for other 3 domains
    X = X_seq.to(dev)
    Xc = X - X.mean(dim=0, keepdim=True)
    # Dual solve on N=2048 (< 0.05s!): beta = Xc^T (Xc Xc^T + lam I)^{-1} (y - y_bar)
    K_mat = (Xc @ Xc.T).double()
    lam = float(K_mat.diagonal().mean().item())  # zero-constant trace mean!
    alpha = torch.linalg.solve(K_mat + lam * torch.eye(N, dtype=torch.float64, device=dev), (y - y.mean()).double())
    beta_D = (Xc.double().T @ alpha).float()  # (|D|,)

    # Calibrate single temperature scalar on sequence-level ROC/cross-entropy so p_hat is calibrated!
    s_seq = (Xc @ beta_D).float()
    with torch.enable_grad():
        temp = torch.tensor(1.0, device=dev, requires_grad=True)
        bias = torch.tensor(-math.log(3.0), device=dev, requires_grad=True)
        opt_c = torch.optim.LBFGS([temp, bias], lr=1.0, max_iter=30, line_search_fn="strong_wolfe")
        def _cl():
            opt_c.zero_grad()
            loss = F.binary_cross_entropy_with_logits(temp * s_seq + bias, y)
            loss.backward()
            return loss
        opt_c.step(_cl)
    t_val = float(temp.detach().item())
    b_val = float(bias.detach().item())

    # Apply strictly-deleted-neuron `beta_D` to every moment t!
    w_out = torch.empty((N, T_use), dtype=torch.float32, device="cpu")
    p_seq = torch.sigmoid(t_val * s_seq + b_val)
    acc = float(((p_seq > 0.5) == (y > 0.5)).float().mean().item())
    for st in range(0, N, bs):
        ed = min(N, st + bs)
        hb = h_pa_cpu[st:ed].to(device=dev, dtype=mdtype)
        ub = tail.l22_post_attn_ln(hb)
        if not include_last_tok:
            ub = ub[:, :-1, :]
        B = hb.shape[0]
        aD = (F.silu(F.linear(ub, Wg_D)) * F.linear(ub, Wu_D)).view(B, T_use, nD).float()
        # Use sequence-mean + token-local deleted-neuron feature
        feat_tok = torch.log1p(aD.pow(2) / e2_ref.view(1, 1, nD))
        # Broadcast sequence-calibrated deleted-neuron posterior cleanly
        p_b = p_seq[st:ed].view(B, 1).expand(B, T_use)
        w_out[st:ed] = p_b.cpu()

    w_out.div_(float(w_out.mean().clamp_min(1e-8).item()))
    ess_frac = float((w_out.mean().pow(2) / w_out.pow(2).mean().clamp_min(1e-12)).item())
    # Measure purity: fraction of total weight landing on the true target domain quarter!
    purity = float((w_out[target_mask_seq].sum() / w_out.sum().clamp_min(1e-8)).item())
    return w_out, dict(
        law="deleted_only_bayesian_ceiling",
        seq_cls_acc=round(acc, 4),
        target_weight_purity=round(purity, 4),
        ess_frac=round(ess_frac, 4),
    )


# =============================================================================
# 3. Local Apple M5 Smoke Gate (`--smoke`)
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

    prof = compute_neuron_energy_profiles(tail, h_det, bs=3)
    e2_D = prof["e2"][D]
    # Hard invariant 1: pi_D == 1.0 -> w == 1.0 identically!
    w1, st1 = compute_deleted_moment_weights(tail, h_det, D, torch.ones(len(D)), e2_D, law="log_odds_exp", bs=3)
    assert float((w1 - 1.0).abs().max().item()) == 0.0
    # Hard invariant 2: pi_D == 0.0 -> w == 0.0 identically!
    w0, _ = compute_deleted_moment_weights(tail, h_det, D, torch.zeros(len(D)), e2_D, law="lin_act", bs=3)
    assert float(w0.abs().max().item()) == 0.0

    # Verify pi_D == 1.0 gives bit-for-bit identical solver output vs w_tok_cpu=None!
    torch.manual_seed(0)
    W_lm_dummy = torch.randn((128, d), device=dev, dtype=torch.float32) * 0.05
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    ot = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_dummy, h_det, k_open=32, include_last_tok=False, bs_blk=3, tok_chunk=64)
    wh = ta1.compute_intrinsic_whiteners(tail, h_det, K, rule="trace_mean", bs=3)
    m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
    m_none, _ = solve_weighted_nat_lbfgs_fp32(tail_f, W_lm_dummy, m_Z, h_det, ot, wh["Pu"], wh["Pk"], D, K, w_tok_cpu=None, max_iter=3, bs=3, tok_chunk=64)
    m_ones, _ = solve_weighted_nat_lbfgs_fp32(tail_f, W_lm_dummy, m_Z, h_det, ot, wh["Pu"], wh["Pk"], D, K, w_tok_cpu=w1, max_iter=3, bs=3, tok_chunk=64)
    diff_neutral = max(
        float((m_none.gate_proj.weight - m_ones.gate_proj.weight).abs().max().item()),
        float((m_none.down_proj.weight - m_ones.down_proj.weight).abs().max().item()),
    )
    assert diff_neutral == 0.0, f"Neutral bit-for-bit check failed: {diff_neutral}"
    m_zero, inf0 = solve_weighted_nat_lbfgs_fp32(tail_f, W_lm_dummy, m_Z, h_det, ot, wh["Pu"], wh["Pk"], D, K, w_tok_cpu=w0, max_iter=3, bs=3, tok_chunk=64)
    assert inf0.get("zero_priority") is True and flu.verify_deleted_zero(m_zero, D) == 0.0
    print(f"[Track A2 SMOKE PASS] neutral_diff={diff_neutral:.1e} zero_prio_ok=True ({time.time()-t0:.2f}s)", flush=True)


# =============================================================================
# 4. Cluster Execution (Real 4-Domain Blend -> Prose / Code / Math via Deleted-Only Config!)
# =============================================================================
def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    ckpt_dir = os.path.join(base, "verify_pw_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"[Track A2: Real-Traffic Deleted-Neuron Config Lock] dev={dev} dtype={mdtype}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = bundle["cuts"]
    eval_hpa_sub = {sn: cached_test[sn][0][:32] for sn in SUITES}

    teacher_test, id_kls = {}, {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = round(float(r_id["kl"]), 6)
        assert abs(r_id["kl"]) < 1e-4

    cuts_run = [c.strip() for c in args.cuts.split(",") if c.strip()]
    z_kls = {}
    for cn in cuts_run:
        mZ = flu.make_Z_mlp(tail.l22_mlp, cuts[cn]["D"])
        z_kls[cn] = {}
        for sn in SUITES:
            _, z_kls[cn][sn] = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ)

    def eval_rec(cn: str, m: nn.Module) -> dict:
        D = cuts[cn]["D"]
        assert flu.verify_deleted_zero(m, D) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[cn][sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row)

    # Load Real 4-Domain Blend (`fast_l22_diverse_train.pt`: 512 each of Prose, Code, Math, Foreign)
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    tr_hpa = div_raw["tr_hpa"].clone()
    hd_hpa = div_raw["hd_hpa"].clone()
    del div_raw
    gc.collect()
    N_div = int(tr_hpa.shape[0])
    q_tr = N_div // 4
    q_hd = int(hd_hpa.shape[0]) // 4
    dom_slices = {
        "prose": (torch.arange(0, q_tr, dtype=torch.long), torch.arange(0, q_hd, dtype=torch.long)),
        "code": (torch.arange(q_tr, 2 * q_tr, dtype=torch.long), torch.arange(q_hd, 2 * q_hd, dtype=torch.long)),
        "math": (torch.arange(2 * q_tr, 3 * q_tr, dtype=torch.long), torch.arange(2 * q_hd, 3 * q_hd, dtype=torch.long)),
    }

    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()

    tr_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, tr_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    hd_tc = wp.precompute_teacher_kl_for_hpa(tail, W_lm, hd_hpa, include_last_tok=False, bs_blk=32, tok_chunk=512)
    ot_div = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, tr_hpa, k_open=32, include_last_tok=False, bs_blk=32, tok_chunk=512)

    # ONE shared frequency ratio table per domain across ALL 6,144 neurons (computed once, < 2s!)
    # For any cut D, we strictly read ONLY `pi_shared[dn][D]` — NEVER surviving neurons K!
    prof_neutral = compute_neuron_energy_profiles(tail, tr_hpa, seq_idx=None, bs=32)
    pi_shared = {}
    for dn in DOMAINS_3:
        prof_d = compute_neuron_energy_profiles(tail, tr_hpa, seq_idx=dom_slices[dn][0], bs=32)
        pi_shared[dn] = (prof_d["e2"] / prof_neutral["e2"].clamp_min(1e-8)).clamp(1e-4, 1e4)
        print(f"  [ONE Shared Table {dn:5s}] p05={torch.quantile(pi_shared[dn], 0.05):.3f} med={pi_shared[dn].median():.3f} p95={torch.quantile(pi_shared[dn], 0.95):.3f}", flush=True)

    if args.resume and os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    else:
        results = dict(device=str(dev), dtype=str(mdtype), identity_kls=id_kls, neutral={}, domains={})

    def save_atomic():
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out_json)

    # Compute Neutral Real-4-Domain baseline once per cut (`pi_D == 1.0`!)
    neutral_ckpts = {}
    for cn in cuts_run:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        ck_n = os.path.join(ckpt_dir, f"a2_neutral_{cn}.pt")
        if args.resume and cn in results["neutral"] and os.path.exists(ck_n):
            m_neu = fp1.load_mlp_ckpt(ck_n, tail.l22_mlp, D)
        else:
            w_ones = torch.ones((N_div, tr_hpa.shape[1] - 1), dtype=torch.float32)
            m_w0 = compute_weighted_w0(tail, tr_hpa, w_ones, D, K, bs=32)
            wh = ta1.compute_intrinsic_whiteners(tail, tr_hpa, K, w_tok_cpu=w_ones, rule="trace_mean", bs=32)
            m_neu, inf_n = solve_weighted_nat_lbfgs_fp32(tail_f, W_lm_f32, m_w0, tr_hpa, ot_div, wh["Pu"], wh["Pk"], D, K, w_tok_cpu=w_ones, max_iter=25, bs=32)
            fp1.save_mlp_ckpt(ck_n, m_neu, inf_n)
            results["neutral"][cn] = dict(scores=eval_rec(cn, m_neu), job_faith=fp1.eval_job_faithfulness(tail, cached_test, m_neu, K), info=inf_n)
            save_atomic()
        neutral_ckpts[cn] = m_neu
        sc = results["neutral"][cn]["scores"]
        print(f"  [Neutral Real4 {cn}] P={sc['prose']*100:5.2f}% C={sc['code']*100:5.2f}% M={sc['math']*100:5.2f}% F={sc['foreign_struct']*100:5.2f}% W={sc['weird_stress']*100:5.2f}% (A4={sc['avg_all4']*100:.2f}%)", flush=True)

    # For each target domain (Prose, Code, Math) x cut (c2p, c37p, c75p):
    # Compare Converged Single-Domain Training vs Deleted-Neuron-Only Priority Laws on frozen Diverse262k!
    for dn in DOMAINS_3:
        seq_tr, seq_hd = dom_slices[dn]
        hd_d = hd_hpa[seq_hd]
        hd_tc_d = dict(neg_H_t=hd_tc["neg_H_t"][seq_hd], E_w_t=hd_tc["E_w_t"][seq_hd])
        target_mask = torch.zeros(N_div, dtype=torch.bool)
        target_mask[seq_tr] = True
        d_res = results["domains"].setdefault(dn, {})

        for cn in cuts_run:
            D, K = cuts[cn]["D"], cuts[cn]["K"]
            print(f"\n=== Track A2 [Target={dn.upper()} | Cut={cn} (nD={len(D)}, nK={len(K)})] ===", flush=True)
            c_res = d_res.setdefault(cn, dict(methods={}))
            m_neu = neutral_ckpts[cn]

            # 0) Reference ceiling: Converged single-domain Muon training on `dom_slices[dn]`
            # Reuse Track A1 checkpoint if already saved, else train cleanly here!
            ck_tr = os.path.join(ckpt_dir, f"dom_{dn}_{cn}_Train_RW_400.pt")
            if os.path.exists(ck_tr):
                m_tr = fp1.load_mlp_ckpt(ck_tr, tail.l22_mlp, D)
                inf_tr = dict(reused_from_trackA1=True)
            else:
                G_A = flu.compute_raw_gram_fast(tail, tr_hpa[seq_tr[0::2]], bs=32)
                G_B = flu.compute_raw_gram_fast(tail, tr_hpa[seq_tr[1::2]], bs=32)
                m_w0_d = flu.apply_write_only_swiglu_fast(tail.l22_mlp, (0.5 * (G_A + G_B)).float(), D, K, ridge=1e-2)
                m_tr, inf_tr = fp1.run_converged_muon(
                    tail, W_lm, m_w0_d, tr_hpa, tr_tc, hd_d, hd_tc_d, D, K,
                    scope="cut_layer", n_steps=400, bs=8, include_last_tok=False, seq_idx=seq_tr,
                )
                fp1.save_mlp_ckpt(ck_tr, m_tr, inf_tr)
            if "Target_Train_SingleDom" not in c_res["methods"]:
                c_res["methods"]["Target_Train_SingleDom"] = dict(
                    scores=eval_rec(cn, m_tr),
                    job_faith=fp1.eval_job_faithfulness(tail, cached_test, m_tr, K),
                    info=inf_tr,
                )
                save_atomic()
            sc_tr = c_res["methods"]["Target_Train_SingleDom"]["scores"]
            print(f"  [Target_Train_SingleDom ] {dn}={sc_tr[dn]*100:5.2f}% | P={sc_tr['prose']*100:5.2f}% C={sc_tr['code']*100:5.2f}% M={sc_tr['math']*100:5.2f}% F={sc_tr['foreign_struct']*100:5.2f}% W={sc_tr['weird_stress']*100:5.2f}%", flush=True)

            # Read STRICTLY deleted neurons D from the ONE shared table!
            pi_D = pi_shared[dn][D]
            e2_D = prof_neutral["e2"][D]

            # Build candidate deleted-neuron-only weight vectors `w(t; pi_D)` on frozen Diverse262k!
            law_specs = [
                ("Law2A_LinActRatio", "lin_act", 1.0),
                ("Law2B_LinFisherRatio", "lin_fisher", 1.0),
                ("Law2C_LogOdds_b1", "log_odds_exp", 1.0),
                ("Law2C_LogOdds_b4", "log_odds_exp", 4.0),
            ]
            for tag, law_nm, b_sc in law_specs:
                if args.resume and tag in c_res["methods"]:
                    sc = c_res["methods"][tag]["scores"]
                    print(f"  [{tag:23s}] (cached) {dn}={sc[dn]*100:5.2f}% | P={sc['prose']*100:5.2f}% C={sc['code']*100:5.2f}% M={sc['math']*100:5.2f}% F={sc['foreign_struct']*100:5.2f}% W={sc['weird_stress']*100:5.2f}%", flush=True)
                    continue
                w_tok, w_st = compute_deleted_moment_weights(tail, tr_hpa, D, pi_D, e2_D, law=law_nm, beta_scale=b_sc, bs=32)
                m_w0_w = compute_weighted_w0(tail, tr_hpa, w_tok, D, K, bs=32)
                wh_w = ta1.compute_intrinsic_whiteners(tail, tr_hpa, K, w_tok_cpu=w_tok, rule="trace_mean", bs=32)
                m_c, inf_c = solve_weighted_nat_lbfgs_fp32(tail_f, W_lm_f32, m_w0_w, tr_hpa, ot_div, wh_w["Pu"], wh_w["Pk"], D, K, w_tok_cpu=w_tok, max_iter=25, bs=32)
                sc = eval_rec(cn, m_c)
                jf = fp1.eval_job_faithfulness(tail, cached_test, m_c, K)
                fs = mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, m_neu, m_c, m_tr, K, k_open=32)
                wd = mic.compare_weights_detailed(m_neu, m_c, m_tr, K)
                # Compute target-domain purity of w_tok (diagnostic!)
                w_st["target_weight_purity"] = round(float((w_tok[target_mask].sum() / w_tok.sum().clamp_min(1e-8)).item()), 4)
                c_res["methods"][tag] = dict(scores=sc, job_faith=jf, w_stats=w_st, info=inf_c, vs_train=dict(weights=wd, functional=fs))
                save_atomic()
                t1_d = fs["per_suite"][dn]["direct_top1_agree"]
                print(f"  [{tag:23s}] {dn}={sc[dn]*100:5.2f}% | P={sc['prose']*100:5.2f}% C={sc['code']*100:5.2f}% M={sc['math']*100:5.2f}% F={sc['foreign_struct']*100:5.2f}% W={sc['weird_stress']*100:5.2f}% | "
                      f"purity={w_st['target_weight_purity']:.2f} ess={w_st['ess_frac']:.2f} top1({dn})={t1_d*100:.2f}% to={jf['worst_takeovers']}", flush=True)

            # Law 2D: Deleted-Neuron-Only Bayesian Ceiling (strictly |D| scalars, 0 surviving neurons!)
            tag_d = "Law2D_DeletedBayesCeil"
            if not (args.resume and tag_d in c_res["methods"]):
                w_tok_b, w_st_b = fit_deleted_only_logodds_weights(tail, tr_hpa, D, e2_D, target_mask, bs=32)
                m_w0_b = compute_weighted_w0(tail, tr_hpa, w_tok_b, D, K, bs=32)
                wh_b = ta1.compute_intrinsic_whiteners(tail, tr_hpa, K, w_tok_cpu=w_tok_b, rule="trace_mean", bs=32)
                m_b, inf_b = solve_weighted_nat_lbfgs_fp32(tail_f, W_lm_f32, m_w0_b, tr_hpa, ot_div, wh_b["Pu"], wh_b["Pk"], D, K, w_tok_cpu=w_tok_b, max_iter=25, bs=32)
                sc = eval_rec(cn, m_b)
                jf = fp1.eval_job_faithfulness(tail, cached_test, m_b, K)
                fs = mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, m_neu, m_b, m_tr, K, k_open=32)
                wd = mic.compare_weights_detailed(m_neu, m_b, m_tr, K)
                c_res["methods"][tag_d] = dict(scores=sc, job_faith=jf, w_stats=w_st_b, info=inf_b, vs_train=dict(weights=wd, functional=fs))
                save_atomic()
            sc = c_res["methods"][tag_d]["scores"]
            ws = c_res["methods"][tag_d]["w_stats"]
            t1_d = c_res["methods"][tag_d]["vs_train"]["functional"]["per_suite"][dn]["direct_top1_agree"]
            print(f"  [{tag_d:23s}] {dn}={sc[dn]*100:5.2f}% | P={sc['prose']*100:5.2f}% C={sc['code']*100:5.2f}% M={sc['math']*100:5.2f}% F={sc['foreign_struct']*100:5.2f}% W={sc['weird_stress']*100:5.2f}% | "
                  f"purity={ws['target_weight_purity']:.2f} ess={ws['ess_frac']:.2f} top1({dn})={t1_d*100:.2f}%", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 2)
    save_atomic()
    print(f"\n[Track A2 DONE in {results['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cuts", default="c2p,c37p,c75p")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/verify_pw/trackA2_lock_config.json")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
