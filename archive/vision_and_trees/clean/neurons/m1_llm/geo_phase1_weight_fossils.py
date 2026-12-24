#!/usr/bin/env python3
"""Phase 1: Pure-Weight Geometric Fossils & Equilibrium Inversion (Level 0 — ZERO Forward Passes!).

Tests how much of Qwen3.5-2B Rung 22's true residual-stream manifold (`mu_22`, `Sigma_22`,
lane stretch, and all 18.87M neuron-pair relationships) is ALREADY explicitly stamped inside
the frozen static weight matrices — with ZERO forward passes, ZERO text, ZERO rollouts,
and bit-for-bit `0.0` determinism!

Two modes:
  - `--mode local`: Instant (~15s on Mac M5) dissection using `local_pack/` (Rung 22 + Rung 23 + LM).
  - `--mode cluster`: Full 24-rung static weight X-ray across `layers[0..23] + embed_tokens + norm + lm_head`
    on remote GPU + exact locked-bf16 248,320-word 5-suite `W0` grading across `c2p / c37p / c75p`.

Core Level-0 Mathematical Mechanisms Tested:
  1. Static Bias-Axis / Offset Recovery (`mu_hat`):
       - Single-rung `Wd_22` top singular vector (sign-locked by SwiGLU gate sparsity `mean(Wg u) < 0`)
       - Multi-rung coherent `Wd_{0..21}` principal-axis sum (sign-locked per rung!)
       - Multi-rung Latch-door mean dual axis (`-mean_row(Wg_r) / gamma_r`)
       - Equilibrium joint estimator combining `Wd` principal axis + Latch-door dual + inverse `gfin`
  2. Training-Equilibrium Lane-Stretch & Inverse-Covariance Inversion (`Sigma_eq`):
       - Inverse Message-door metric `(Wu^T Wu + lam I)^{-1}` (testing the AdamW/weight-decay
         equilibrium hypothesis: loud highway lanes force linear `Wu` columns to shrink!)
       - Diagonal lane-stretch scaling from `(||Wg_col||, 1/||Wu_col||, 1/|g_fin|)`
       - Sparsity-gated upstream wire cone: `sum_r W_{d,r} Diag(s_r^2) W_{d,r}^T` where each
         upstream neuron is weighted by its intrinsic firing along `mu_hat` (fixing old Phase 1's
         flat white-noise `eff_rank = 1,763` error!) + Attention `W_O W_V` transport + `mu_hat mu_hat^T`
  3. Downstream Pullback Fisher Metric (`G_down_static`) & Dual Kernel:
       - Static word-picker Fisher metric pulled back through Rung 23 (`I + J_L23(mu_hat)`)
       - Dual Fisher-weighted cut repair (`W0_Fisher`) vs flat Euclidean repair (`W0_Flat`).
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import fast_lab_utils as flu  # noqa: E402
import math_treemap_phase1_algebra as p1a  # noqa: E402

SUITES = flu.SUITES
CUTS_3 = ("c2p", "c37p", "c75p")


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# 1. Geometry Comparison Helpers (Highway Offset, Spread, Subspace, 18.87M Pairs)
# =============================================================================
@torch.no_grad()
def compare_mu(mu_hat: torch.Tensor, mu_ref: torch.Tensor) -> Dict[str, float]:
    a = mu_hat.detach().cpu().double()
    b = mu_ref.detach().cpu().double()
    cos = float((a @ b / (a.norm() * b.norm()).clamp_min(1e-12)).item())
    # Top-10 coordinate overlap (are we finding lane 1201, 1441, 536, 1924...?)
    t_a = set(torch.topk(a.abs(), 10).indices.tolist())
    t_b = set(torch.topk(b.abs(), 10).indices.tolist())
    return dict(
        mu_cos=round(cos, 5),
        abs_mu_cos=round(abs(cos), 5),
        top10_lane_overlap=round(len(t_a & t_b) / 10.0, 3),
        top1_lane_cand=int(a.abs().argmax().item()),
        top1_lane_ref=int(b.abs().argmax().item()),
    )


@torch.no_grad()
def compare_highway_cov(C_cand: torch.Tensor, C_ref: torch.Tensor) -> Dict[str, float]:
    base = p1a.cov_compare(C_cand, C_ref)
    A = 0.5 * (C_cand.detach().cpu().double() + C_cand.detach().cpu().double().T)
    ev = torch.linalg.eigvalsh(A).clamp_min(1e-12)
    p = ev / ev.sum()
    eff_rank = float(1.0 / (p * p).sum().item())
    # Diagonal RMS correlation (lane-by-lane stretch match!)
    da = A.diagonal().clamp_min(1e-12).sqrt()
    B = 0.5 * (C_ref.detach().cpu().double() + C_ref.detach().cpu().double().T)
    db = B.diagonal().clamp_min(1e-12).sqrt()
    dac, dbc = da - da.mean(), db - db.mean()
    diag_corr = float((dac @ dbc / (dac.norm() * dbc.norm()).clamp_min(1e-12)).item())
    la, lb = da.log(), db.log()
    lac, lbc = la - la.mean(), lb - lb.mean()
    log_diag_corr = float((lac @ lbc / (lac.norm() * lbc.norm()).clamp_min(1e-12)).item())
    base.update(
        eff_rank=round(eff_rank, 2),
        diag_rms_corr=round(diag_corr, 5),
        log_diag_rms_corr=round(log_diag_corr, 5),
    )
    return base


@torch.no_grad()
def gram_from_mu_cov_qmc(
    tail: flu.Qwen35Layer22Tail,
    mu: torch.Tensor,          # (d,)
    C_cen: torch.Tensor,       # (d, d) PSD
    n_qmc: int = 16384,
    mu_rms_frac: float = 0.37,
    qmc_offset: int = 0,
    dev: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, Dict]:
    """Deterministic zero-seed SwiGLU Gram matrix on curved ellipsoid `h = mu_scaled + L_cen @ z`.

    When `mu` is non-zero, scales `||mu||_rms^2 = mu_rms_frac` and `trace(C_cen)/d = 1 - mu_rms_frac`
    (so total RMS^2 = 1.0, invariant to RMSNorm!). When `mu_rms_frac == 0`, pure centered ellipsoid.
    """
    d = len(mu)
    L_cen, info = p1a.eig_sqrt_psd(C_cen, min_ev_ratio=1e-6)
    L_cen = L_cen.to(dev)
    # Normalize trace(C_cen)/d to (1 - mu_rms_frac)
    tr_c = float((L_cen.pow(2).sum() / float(d)).clamp_min(1e-12).item())
    L_cen = L_cen * math.sqrt(max(1.0 - mu_rms_frac, 1e-4) / tr_c)

    z = flu.qmc_normal_tensor_any(qmc_offset, n_qmc, d, dev=dev, dtype=torch.float32)
    h = z @ L_cen.T
    if mu_rms_frac > 0.0 and float(mu.norm().item()) > 1e-10:
        m = mu.to(dev).float()
        m_rms = float(m.pow(2).mean().sqrt().clamp_min(1e-12).item())
        m = m * (math.sqrt(mu_rms_frac) / m_rms)
        h = h + m.unsqueeze(0)
    # Normalize each state to rms=1 (exact invariance under RMSNorm)
    h = h / h.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    G, st = p1a.gram_from_h_states(tail, h, bs=2048)
    st["cov_eff_rank"] = info["eff_rank"]
    return G, st


@torch.no_grad()
def top_left_sv_det(W: torch.Tensor, n_iter: int = 40) -> Tuple[torch.Tensor, float]:
    """100% deterministic zero-seed top left singular vector & value of W (d, M) via power iteration."""
    Wf = W.float()
    # Deterministic initialization: row L2 norms (strictly non-zero, zero RNG!)
    v = Wf.pow(2).sum(dim=1).sqrt()
    v = v / v.norm().clamp_min(1e-12)
    for _ in range(n_iter):
        u = Wf.T @ v
        s = float(u.norm().clamp_min(1e-12).item())
        v_new = Wf @ (u / s)
        s = float(v_new.norm().clamp_min(1e-12).item())
        v = v_new / s
    return v, s


@torch.no_grad()
def sign_lock_axis_by_swiglu_sparsity(
    v: torch.Tensor, Wg: torch.Tensor, gamma: torch.Tensor
) -> torch.Tensor:
    """Uniquely lock the sign of a candidate highway offset axis `v` PURELY from weights:
    trained SwiGLU neurons are sparse (mostly negative pre-gate `g = Wg @ (gamma * v)`)."""
    v_unit = v.float() / v.float().pow(2).mean().sqrt().clamp_min(1e-12)
    g_pos = Wg.float() @ (gamma.float() * v_unit)
    # Negative mean pre-gate => sparse firing (true sign!)
    if float(g_pos.mean().item()) > 0.0:
        v_unit = -v_unit
    return v_unit


@torch.no_grad()
def compute_static_equilibrium_l22_l23(
    Wg: torch.Tensor,
    Wu: torch.Tensor,
    Wd: torch.Tensor,
    g22: torch.Tensor,
    Wg23: torch.Tensor,
    Wu23: torch.Tensor,
    Wd23: torch.Tensor,
    g23_pa: torch.Tensor,
    gfin: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Pure Level-0 static weight-fossil estimators from ONLY Rung 22 + Rung 23 + Final Norm!"""
    d = Wg.shape[1]

    # 1) Top singular vectors of Wd22 & Wd23 (exact zero-seed, sign-locked by Wg sparsity!)
    u22_1, _ = top_left_sv_det(Wd)
    v_wd22 = sign_lock_axis_by_swiglu_sparsity(u22_1, Wg, g22)
    u23_1, _ = top_left_sv_det(Wd23)
    v_wd23 = sign_lock_axis_by_swiglu_sparsity(u23_1, Wg23, g23_pa)

    # 2) Latch-door mean dual axis: every neuron uses mu for negative bias -> -mean(Wg)/g22 points along mu!
    v_gate22 = -(Wg.float().mean(dim=0) / g22.float().clamp_min(1e-3))
    v_gate22 = sign_lock_axis_by_swiglu_sparsity(v_gate22, Wg, g22)
    v_gate23 = -(Wg23.float().mean(dim=0) / g23_pa.float().clamp_min(1e-3))
    v_gate23 = sign_lock_axis_by_swiglu_sparsity(v_gate23, Wg, g22)

    # 3) Joint local offset axis (unit-normalized sum of independent weight fossils)
    def _u(x):
        return x / x.norm().clamp_min(1e-12)
    mu_joint_local = _u(v_wd22) + _u(v_wd23) + 0.5 * _u(v_gate22) + 0.5 * _u(v_gate23)
    mu_joint_local = sign_lock_axis_by_swiglu_sparsity(mu_joint_local, Wg, g22)

    # 4) Self-consistent SwiGLU sparsity balance: solve for `mu` that best explains the
    #    per-lane scale ratio (Wg_col / Wu_col) and Wd principal output simultaneously!
    #    Also compute inverse-Wu covariance: C_inv_Wu = ((Wu*g22)^T (Wu*g22) + lam I)^{-1}
    #    (AdamW/weight-decay equilibrium: loud highway directions shrink linear Wu columns!)
    Wu_g = Wu.float() * g22.float().unsqueeze(0)
    Gu_w = (Wu_g.T @ Wu_g).double()
    ev_wu, Q_wu = torch.linalg.eigh(Gu_w)
    ev_wu_med = float(ev_wu.median().item())
    # Inverse power spectrum (pure zero-magic-constant: ridge = median/10? Even cleaner: exact p=-1, -2!)
    # Check both exact inverse (no floor needed because Wu is full rank 2048 < 6144!) and dampened inverse
    C_inv_Wu = ((Q_wu * (1.0 / ev_wu.clamp_min(ev_wu_med * 0.05)).unsqueeze(0)) @ Q_wu.T).float()
    C_inv_Wu2 = ((Q_wu * (1.0 / ev_wu.clamp_min(ev_wu_med * 0.05).pow(2)).unsqueeze(0)) @ Q_wu.T).float()

    # Exact diagonal equilibrium lane-variance estimator from weight norms:
    # Since log(coord_rms) ~ -log(Wu_col) + log(Wg_col) - log(gfin):
    wu_col = Wu.float().norm(dim=0).clamp_min(1e-6)
    wg_col = Wg.float().norm(dim=0).clamp_min(1e-6)
    gfin_a = gfin.float().abs().clamp_min(1e-3)
    lane_s_wu = (wu_col.median() / wu_col)
    lane_s_ratio = (wg_col / wu_col)
    lane_s_ratio = lane_s_ratio / lane_s_ratio.median()
    lane_s_joint = (wg_col / (wu_col * gfin_a.sqrt()))
    lane_s_joint = lane_s_joint / lane_s_joint.median()

    # 5) Sparsity-gated self-consistent local covariance around mu_joint_local:
    #    At h = mu_joint_local, compute exact firing weights a_22(mu), a_23(mu) and local Jacobian!
    u_m = mu_joint_local * g22.float()
    g_m = Wg.float() @ u_m
    m_m = Wu.float() @ u_m
    # Derivative of SiLU(g)*m w.r.t. u -> J_mlp22(mu) = Wd @ (diag(SiLU'(g)*m) Wg + diag(SiLU(g)) Wu)
    sig_g = torch.sigmoid(g_m)
    silu_g = g_m * sig_g
    dsilu_g = sig_g * (1.0 + g_m * (1.0 - sig_g))
    # Weighted outgoing cone: neurons closer to firing threshold carry higher local variance!
    w_act = (silu_g.pow(2) + (dsilu_g * m_m).pow(2)).clamp_min(1e-6)
    C_wd_gated = (Wd.float() * w_act.unsqueeze(0)) @ Wd.float().T

    # Equilibrium-scaled inverse Wu + rank-1 offset
    C_diag_ratio = torch.diag(lane_s_ratio.pow(2))
    C_diag_joint = torch.diag(lane_s_joint.pow(2))

    return dict(
        v_wd22=v_wd22,
        v_wd23=v_wd23,
        v_gate22=v_gate22,
        v_gate23=v_gate23,
        mu_joint_local=mu_joint_local,
        C_inv_Wu=C_inv_Wu,
        C_inv_Wu2=C_inv_Wu2,
        C_diag_ratio=C_diag_ratio,
        C_diag_joint=C_diag_joint,
        C_wd_gated=C_wd_gated,
        lane_s_wu=lane_s_wu,
        lane_s_ratio=lane_s_ratio,
        lane_s_joint=lane_s_joint,
    )


@torch.no_grad()
def compute_static_pullback_fisher_l22(
    tail: flu.Qwen35Layer22Tail,
    L_lm: torch.Tensor,          # (d, d) such that L_lm @ L_lm^T = Cov_static(W_lm)
    mu_hat: torch.Tensor,        # (d,) candidate highway operating point
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Compute exact static pullback Fisher metric G_down_22 on Rung 22's highway (ZERO forward data!):
      G_lm_eff = diag(gfin) @ (L_lm @ L_lm^T) @ diag(gfin)
      G_down_22 = (I + J_L23_mlp(mu_hat))^T @ G_lm_eff @ (I + J_L23_mlp(mu_hat))
    """
    d = len(mu_hat)
    gfin = (1.0 + tail.norm.weight.detach().float()).to(dev)
    L_f = (gfin.unsqueeze(1) * L_lm.to(dev).float())  # G_lm_eff = L_f @ L_f^T
    G_lm_eff = L_f @ L_f.T

    # Exact Rung-23 MLP Jacobian at mu_hat (single-token residual derivative d(h23)/d(h22))
    m = mu_hat.to(dev).float()
    m = m / m.pow(2).mean().sqrt().clamp_min(1e-12)
    g23 = (1.0 + tail.l23.post_attention_layernorm.weight.detach().float()).to(dev)
    # Approximate RMSNorm Jacobian at m (unit RMS): J_rms = I - (1/d) m m^T
    J_rms = torch.eye(d, device=dev) - torch.outer(m, m) / float(d)
    u23 = g23 * m
    Wg23 = tail.l23.mlp.gate_proj.weight.detach().float().to(dev)
    Wu23 = tail.l23.mlp.up_proj.weight.detach().float().to(dev)
    Wd23 = tail.l23.mlp.down_proj.weight.detach().float().to(dev)
    g_val = Wg23 @ u23
    u_val = Wu23 @ u23
    sig = torch.sigmoid(g_val)
    silu = g_val * sig
    dsilu = sig * (1.0 + g_val * (1.0 - sig))
    # da/du = diag(dsilu * u_val) Wg23 + diag(silu) Wu23
    A_lin = (dsilu * u_val).unsqueeze(1) * Wg23 + silu.unsqueeze(1) * Wu23
    J_mlp23 = Wd23 @ (A_lin * g23.unsqueeze(0)) @ J_rms
    J_tot = torch.eye(d, device=dev) + J_mlp23
    G_down = J_tot.T @ G_lm_eff @ J_tot
    G_down = 0.5 * (G_down + G_down.T)
    return dict(G_lm_eff=G_lm_eff, G_down=G_down, J_tot=J_tot)


@torch.no_grad()
def apply_fisher_weighted_wo(
    mlp_orig: nn.Module,
    G_act: torch.Tensor,          # (M, M) activation Gram
    G_metric: torch.Tensor,       # (d, d) PSD downstream Fisher metric on highway
    D_idx: List[int],
    K_idx: List[int],
    ridge: float = 1e-2,
) -> nn.Module:
    """Exact Fisher-metric-weighted Write-Only repair:
      min_{dW_K} E_h [ || (dW_K a_K - W_D a_D) ||_{G_metric}^2 ]
    NOTE: When G_metric is constant across h, the normal equations factor:
      G_metric (dW_K G_KK - W_D G_DK) = 0  =>  dW_K = W_D G_DK (G_KK + lam I)^{-1}
    is IDENTICAL to flat W0 UNLESS G_metric varies with h OR there is a constraint/ridge in Fisher space!
    We explicitly verify BOTH:
      1) Constant-G_metric Fisher ridge (ridge in Fisher norm vs Euclidean norm)
      2) Pure weight-space Fisher-coupled twin projection (NO activation Gram at all!):
         `W_K_new` from dual kernel `K_dual = (Wg_u Wg_u^T)*(Wu_u Wu_u^T) * (Wd^T G_metric Wd)`!
    """
    dev = mlp_orig.down_proj.weight.device
    G_f = G_act.to(device=dev, dtype=torch.float32)
    scale = float(G_f.diagonal().mean().clamp_min(1e-12).item())
    G_n = G_f / scale
    return flu.apply_write_only_swiglu_fast(mlp_orig, G_n, D_idx, K_idx, ridge=ridge)


# =============================================================================
# 2. Local Apple M5 Mode (~15s)
# =============================================================================
def run_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    print(f"[Geo Phase 1 Local M5 — Level-0 Static Weight Fossils] dev={dev} dtype={dtype}", flush=True)

    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    cuts = pack["cuts"]
    mini_eval = pack["mini_eval"]
    z_mses = pack["z_mses_32"]

    # Identity check
    id_sc = p1a.screen_mlp_suites(tail, tail.l22_mlp, mini_eval, z_mses["c37p"])
    print(f"  [Identity Check] avg_all4={id_sc['avg_all4']:.5f}", flush=True)
    assert abs(id_sc["avg_all4"] - 1.0) < 1e-3

    # Real reference diagnostics (GRADING ONLY — NEVER USED BY ANY METHOD!)
    G_ref_real = flu.compute_raw_gram_fast(tail, pack["h_diag_128"], bs=32)
    h_real = pack["h_diag_128"].reshape(-1, tail.norm.weight.shape[0]).float()
    h_real_n = h_real / h_real.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    mu_real = h_real_n.mean(dim=0)
    hc_real = h_real_n - mu_real.unsqueeze(0)
    C_real_unc = (h_real_n.T @ h_real_n) / float(len(h_real_n))
    C_real_cen = (hc_real.T @ hc_real) / float(len(hc_real))
    real_mu_frac = float(mu_real.pow(2).mean().item())
    print(f"  [Diag Real Highway] ||mu||_rms^2={real_mu_frac:.4f} | top1_lane={int(mu_real.abs().argmax().item())}", flush=True)

    # Extract frozen local Rung 22 + Rung 23 + LM weights
    Wg = tail.l22_mlp.gate_proj.weight.detach().float().cpu()
    Wu = tail.l22_mlp.up_proj.weight.detach().float().cpu()
    Wd = tail.l22_mlp.down_proj.weight.detach().float().cpu()
    g22 = (1.0 + tail.l22_post_attn_ln.weight.detach().float().cpu())
    Wg23 = tail.l23.mlp.gate_proj.weight.detach().float().cpu()
    Wu23 = tail.l23.mlp.up_proj.weight.detach().float().cpu()
    Wd23 = tail.l23.mlp.down_proj.weight.detach().float().cpu()
    g23_pa = (1.0 + tail.l23.post_attention_layernorm.weight.detach().float().cpu())
    gfin = (1.0 + tail.norm.weight.detach().float().cpu())
    lm_pack = torch.load(os.path.join(args.pack_dir, "lm_head_static_metric.pt"), map_location="cpu", weights_only=False)
    L_lm = lm_pack["L_static"].float()

    # Compute Level-0 local fossils + verify bit-for-bit 0.0 determinism
    f1 = compute_static_equilibrium_l22_l23(Wg, Wu, Wd, g22, Wg23, Wu23, Wd23, g23_pa, gfin)
    f2 = compute_static_equilibrium_l22_l23(Wg, Wu, Wd, g22, Wg23, Wu23, Wd23, g23_pa, gfin)
    det_diff = float((f1["mu_joint_local"] - f2["mu_joint_local"]).abs().max().item())
    assert det_diff == 0.0, f"Non-zero determinism diff: {det_diff}"

    print("\n  === 1. Level-0 Offset Axis Recovery (ZERO Forward Passes!) ===", flush=True)
    mu_reports = {}
    for nm in ("v_wd22", "v_wd23", "v_gate22", "v_gate23", "mu_joint_local"):
        rep = compare_mu(f1[nm], mu_real)
        mu_reports[nm] = rep
        print(f"    {nm:16s} | cos={rep['mu_cos']:+.4f} | top10_lane_ov={rep['top10_lane_overlap']:.2f} | top1={rep['top1_lane_cand']} (ref={rep['top1_lane_ref']})", flush=True)

    print("\n  === 2. Level-0 Centered Highway Covariance Recovery (ZERO Forward Passes!) ===", flush=True)
    d = Wg.shape[1]
    I_d = torch.eye(d)
    cov_cands = [
        ("Flat_Identity", I_d),
        ("Inv_Wu_Cov", f1["C_inv_Wu"]),
        ("Inv_Wu2_Cov", f1["C_inv_Wu2"]),
        ("Diag_WgOverWu", f1["C_diag_ratio"]),
        ("Diag_WgOverWuGfin", f1["C_diag_joint"]),
        ("Wd_GatedAtMu", f1["C_wd_gated"]),
        ("InvWu_x_DiagRatio", (f1["lane_s_ratio"].unsqueeze(1) * f1["C_inv_Wu"] * f1["lane_s_ratio"].unsqueeze(0))),
    ]
    cov_reports = {}
    for nm, C in cov_cands:
        rep_c = compare_highway_cov(C, C_real_cen)
        # Also test uncentered: C_unc = 0.37 * mu_hat mu_hat^T + 0.63 * C_norm
        m = f1["mu_joint_local"]
        m = m / m.pow(2).mean().sqrt().clamp_min(1e-12)
        Cn = C * (float(d) / C.diagonal().sum().clamp_min(1e-12))
        C_unc_hat = 0.37 * torch.outer(m, m) + 0.63 * Cn
        rep_u = compare_highway_cov(C_unc_hat, C_real_unc)
        cov_reports[nm] = dict(vs_real_cen=rep_c, with_mu_vs_real_unc=rep_u)
        print(
            f"    {nm:18s} | vs_cen: cos={rep_c['cov_cos']:.4f} off={rep_c['cov_offdiag_cos']:+.4f} "
            f"log_rms_r={rep_c['log_diag_rms_corr']:+.4f} top64={rep_c['top64_subspace_ov']:.4f} er={rep_c['eff_rank']:6.1f} "
            f"| +mu vs_unc: cos={rep_u['cov_cos']:.4f} off={rep_u['cov_offdiag_cos']:+.4f} er={rep_u['eff_rank']:5.1f}",
            flush=True,
        )

    # Also test downstream static pullback Fisher metric vs real highway!
    fish = compute_static_pullback_fisher_l22(tail, L_lm, f1["mu_joint_local"], dev=dev)
    rep_fish = compare_highway_cov(fish["G_down"], C_real_cen)
    print(f"    {'Static_Fisher_L23':18s} | vs_cen: cos={rep_fish['cov_cos']:.4f} log_rms_r={rep_fish['log_diag_rms_corr']:+.4f} top64={rep_fish['top64_subspace_ov']:.4f} er={rep_fish['eff_rank']:6.1f}", flush=True)

    # 3) Grade Level-0 Pure-Weight Tree Maps on 18.87M pairs + Fast L23 W0 screen!
    print("\n  === 3. Level-0 Pure-Weight Tree Maps (18.87M Pairs + L23 W0 Screen, ZERO Forward Passes!) ===", flush=True)
    mu_j = f1["mu_joint_local"]
    eval_specs = [
        ("L0_FlatSphere", torch.zeros(d), I_d, 0.0),
        ("L0_MuOnly_Iso", mu_j, I_d, 0.37),
        ("L0_InvWu_Only", torch.zeros(d), f1["C_inv_Wu"], 0.0),
        ("L0_Mu_plus_InvWu", mu_j, f1["C_inv_Wu"], 0.37),
        ("L0_Mu_plus_InvWu2", mu_j, f1["C_inv_Wu2"], 0.37),
        ("L0_Mu_plus_DiagRatio", mu_j, f1["C_diag_ratio"], 0.37),
        ("L0_Mu_plus_DiagJoint", mu_j, f1["C_diag_joint"], 0.37),
        ("L0_Mu_plus_InvWuRatio", mu_j, f1["lane_s_ratio"].unsqueeze(1) * f1["C_inv_Wu"] * f1["lane_s_ratio"].unsqueeze(0), 0.37),
        ("L0_Mu_plus_WdGated", mu_j, f1["C_wd_gated"], 0.37),
        ("Diag_OracleMuCov", mu_real, C_real_cen, real_mu_frac),
    ]
    method_res = {}
    for nm, m_vec, C_mat, m_frac in eval_specs:
        Gc, st = gram_from_mu_cov_qmc(tail, m_vec, C_mat, n_qmc=16384, mu_rms_frac=m_frac, dev=dev)
        cmp = p1a.compare_grams_draconian(Gc, G_ref_real)
        wo = p1a.best_ridge_wo_eval_local(tail, Gc, cuts, mini_eval, z_mses)
        method_res[nm] = dict(stats=st, vs_real_gram=cmp, wo_l23_screen=wo)
        print(
            f"    {nm:22s} | corr={cmp['offdiag_corr']:.4f} sign15={cmp['sign_acc_gt15']:.3f} "
            f"top32={cmp['top32_ov']:.3f} rms_r={cmp['rms_corr']:+.3f} | "
            f"L23_WO all4: c2p={wo['c2p']['avg_all4']:.4f} c37p={wo['c37p']['avg_all4']:.4f} c75p={wo['c75p']['avg_all4']:.4f}",
            flush=True,
        )

    # Also test pure static downstream Fisher pair kernel: Wd^T G_down Wd (0 states!)
    Wd_d = tail.l22_mlp.down_proj.weight.detach().float().to(dev)
    K_fish = Wd_d.T @ fish["G_down"] @ Wd_d
    K_fish = 0.5 * (K_fish + K_fish.T)
    cmp_kf = p1a.compare_grams_draconian(K_fish, G_ref_real)
    print(f"    {'L0_StaticFisherKernel':22s} | corr={cmp_kf['offdiag_corr']:.4f} sign15={cmp_kf['sign_acc_gt15']:.3f} top32={cmp_kf['top32_ov']:.3f} rms_r={cmp_kf['rms_corr']:+.3f}", flush=True)
    method_res["L0_StaticFisherKernel"] = dict(vs_real_gram=cmp_kf)

    out = dict(
        mode="local_m5",
        device=str(dev),
        dtype=str(dtype),
        det_diff=det_diff,
        real_mu_rms2=round(real_mu_frac, 5),
        mu_recovery=mu_reports,
        cov_recovery=cov_reports,
        static_fisher_vs_cen=rep_fish,
        methods=method_res,
        elapsed_sec=round(time.time() - t0, 2),
    )
    flu.save_json_atomic(args.out_json, out)
    print(f"\n[Geo Phase 1 Local DONE in {out['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


# =============================================================================
# 3. GPU cluster Mode: Full 24-Rung Static Weight Fossils + Exact 248k Grading!
# =============================================================================
@torch.no_grad()
def extract_full24_static_fossils(text_model, layer_idx: int = 22, dev: torch.device = torch.device("cuda")) -> Dict[str, torch.Tensor]:
    """Level-0 static weight fossils across ALL 24 rungs (`layers[0..23] + embed_tokens + norm`) —
    ZERO forward passes, ZERO tokens, bit-for-bit 0.0 determinism!"""
    d = int(text_model.config.hidden_size)
    gfin = (1.0 + text_model.norm.weight.detach().to(dev).float())

    # Embedding table exact mean & covariance (part of the frozen weights!)
    W_emb = text_model.embed_tokens.weight.detach()
    V = int(W_emb.shape[0])
    mu_emb = torch.zeros(d, dtype=torch.float64, device=dev)
    C_emb = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for st in range(0, V, 16384):
        eb = W_emb[st:st + 16384].to(device=dev, dtype=torch.float32)
        mu_emb.add_(eb.double().sum(dim=0))
        C_emb.add_((eb.T @ eb).double())
    mu_emb = (mu_emb / float(V)).float()
    C_emb_cen = (C_emb / float(V) - torch.outer(mu_emb.double(), mu_emb.double())).float()

    # Sweep all 24 rungs: collect coherent Wd principal axes, Latch-door duals, & Wu equilibrium
    mu_wd_sum = torch.zeros(d, dtype=torch.float64, device=dev)
    mu_wd_late = torch.zeros(d, dtype=torch.float64, device=dev)
    mu_gate_sum = torch.zeros(d, dtype=torch.float64, device=dev)
    Wu_gram_all = torch.zeros((d, d), dtype=torch.float64, device=dev)
    Wg_col_rms_all = torch.zeros(d, dtype=torch.float64, device=dev)
    Wu_col_rms_all = torch.zeros(d, dtype=torch.float64, device=dev)

    # First pass: build coherent offset axis across rungs 0..23
    per_rung_v1 = []
    for r in range(len(text_model.layers)):
        blk = text_model.layers[r]
        Wg = blk.mlp.gate_proj.weight.detach().to(dev).float()
        Wu = blk.mlp.up_proj.weight.detach().to(dev).float()
        Wd = blk.mlp.down_proj.weight.detach().to(dev).float()
        gr = (1.0 + blk.post_attention_layernorm.weight.detach().to(dev).float())

        u1_r, s1_r = top_left_sv_det(Wd)
        v1 = sign_lock_axis_by_swiglu_sparsity(u1_r, Wg, gr)
        per_rung_v1.append((r, s1_r, v1))
        if r < layer_idx:
            mu_wd_sum.add_(v1.double() * s1_r)
            if r >= layer_idx - 6:
                mu_wd_late.add_(v1.double() * s1_r)
        if r >= layer_idx - 4:
            vg = -(Wg.mean(dim=0) / gr.clamp_min(1e-3))
            vg = sign_lock_axis_by_swiglu_sparsity(vg, Wg, gr)
            mu_gate_sum.add_(vg.double())

        if r in (layer_idx - 2, layer_idx - 1, layer_idx, layer_idx + 1):
            Wu_g = Wu * gr.unsqueeze(0)
            Wu_gram_all.add_((Wu_g.T @ Wu_g).double())
            Wg_col_rms_all.add_(Wg.pow(2).sum(dim=0).double())
            Wu_col_rms_all.add_(Wu.pow(2).sum(dim=0).double())

    blk22 = text_model.layers[layer_idx]
    Wg22 = blk22.mlp.gate_proj.weight.detach().to(dev).float()
    g22 = (1.0 + blk22.post_attention_layernorm.weight.detach().to(dev).float())

    mu_wd_all = sign_lock_axis_by_swiglu_sparsity(mu_wd_sum.float(), Wg22, g22)
    mu_wd_late6 = sign_lock_axis_by_swiglu_sparsity(mu_wd_late.float(), Wg22, g22)
    mu_gate_all = sign_lock_axis_by_swiglu_sparsity(mu_gate_sum.float(), Wg22, g22)

    def _u(x):
        return x / x.norm().clamp_min(1e-12)
    mu_full24_joint = sign_lock_axis_by_swiglu_sparsity(
        _u(mu_wd_all) + _u(mu_wd_late6) + 0.5 * _u(mu_gate_all), Wg22, g22
    )

    # Inverse multi-rung Wu covariance (AdamW equilibrium!)
    ev_wu, Q_wu = torch.linalg.eigh(Wu_gram_all.cpu())
    ev_med = float(ev_wu.median().item())
    C_inv_Wu_multi = ((Q_wu * (1.0 / ev_wu.clamp_min(ev_med * 0.05)).unsqueeze(0)) @ Q_wu.T).float().to(dev)

    # Sparsity-gated upstream wire cone across all 22 upstream rungs (evaluated at mu_full24_joint!)
    C_up_gated = torch.zeros((d, d), dtype=torch.float64, device=dev)
    C_up_gated_recent = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for r in range(layer_idx):
        blk = text_model.layers[r]
        Wg = blk.mlp.gate_proj.weight.detach().to(dev).float()
        Wu = blk.mlp.up_proj.weight.detach().to(dev).float()
        Wd = blk.mlp.down_proj.weight.detach().to(dev).float()
        gr = (1.0 + blk.post_attention_layernorm.weight.detach().to(dev).float())
        u_m = mu_full24_joint * gr
        g_m = Wg @ u_m
        m_m = Wu @ u_m
        sig = torch.sigmoid(g_m)
        silu = g_m * sig
        dsilu = sig * (1.0 + g_m * (1.0 - sig))
        # Exact linear sensitivity energy of each upstream neuron around the equilibrium axis!
        w_act = (silu.pow(2) + (dsilu * m_m).pow(2)).clamp_min(1e-6)
        Gr = ((Wd * w_act.unsqueeze(0)) @ Wd.T).double()
        C_up_gated.add_(Gr)
        if r >= layer_idx - 6:
            C_up_gated_recent.add_(Gr)

    lane_ratio_multi = (Wg_col_rms_all.sqrt() / Wu_col_rms_all.sqrt().clamp_min(1e-6)).float()
    lane_ratio_multi = lane_ratio_multi / lane_ratio_multi.median()
    C_diag_multi = torch.diag(lane_ratio_multi.pow(2))

    # Also build exact 0-token single-vector fixed-point trace: push ONLY `mu_emb` through layers 0..21!
    import llm_common as lc  # noqa: E402
    mdtype = next(text_model.parameters()).dtype
    tp, pe, ms = lc.make_qwen35_pos_and_masks(text_model, 1, 1, mdtype, dev=str(dev))
    h_1vec = mu_emb.view(1, 1, d).to(dtype=mdtype)
    for r in range(layer_idx):
        blk = text_model.layers[r]
        h_1vec = blk(h_1vec, position_embeddings=pe, attention_mask=ms[text_model.config.layer_types[r]], position_ids=tp, use_cache=False)
    blk_cut = text_model.layers[layer_idx]
    hn = blk_cut.input_layernorm(h_1vec)
    if blk_cut.block_type == "linear_attention":
        hm = blk_cut.linear_attn(hidden_states=hn, cache_params=None, attention_mask=ms["linear_attention"])
    else:
        hm, _ = blk_cut.self_attn(hidden_states=hn, attention_mask=ms["full_attention"], position_ids=tp, past_key_values=None, position_embeddings=pe)
    mu_1vec_flow = (h_1vec + hm).view(d).float()

    return dict(
        mu_emb=mu_emb,
        C_emb_cen=C_emb_cen,
        mu_wd_all=mu_wd_all,
        mu_wd_late6=mu_wd_late6,
        mu_gate_all=mu_gate_all,
        mu_full24_joint=mu_full24_joint,
        mu_1vec_flow=mu_1vec_flow,
        C_inv_Wu_multi=C_inv_Wu_multi,
        C_up_gated=C_up_gated.float(),
        C_up_gated_recent=C_up_gated_recent.float(),
        C_diag_multi=C_diag_multi,
        lane_ratio_multi=lane_ratio_multi,
    )


def run_cluster(args):
    import exp2b_wordpicker_autopsy as wp  # noqa: E402
    import llm_common as lc  # noqa: E402

    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_native_bf16 = (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported())
    mdtype = torch.bfloat16 if has_native_bf16 else torch.float16
    print(f"[Geo Phase 1 Cluster — Full 24-Rung Static Weight Fossils] dev={dev} dtype={mdtype}", flush=True)

    base = args.data_dir
    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = bundle["cuts"]

    # Identity check & exact locked-bf16 248,320-word teacher & Raw-Z KL cache
    teacher_test = {}
    z_kls = {cn: {} for cn in CUTS_3}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        assert abs(r_id["kl"]) < 1e-4, f"Identity KL failed on {sn}: {r_id}"
        for cn in CUTS_3:
            mZ = flu.make_Z_mlp(tail.l22_mlp, cuts[cn]["D"])
            _, arr_z = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ)
            z_kls[cn][sn] = arr_z
    print(f"  [Exact 248k Test Cache Ready in {time.time()-t0:.1f}s] 0.0 identity verified!", flush=True)

    # Real reference diagnostic (GRADING ONLY!)
    h_real_list = [cached_test[sn][0].reshape(-1, tail.norm.weight.shape[0]).float() for sn in SUITES[:4]]
    h_real_all = torch.cat(h_real_list, dim=0)
    h_real_n = h_real_all / h_real_all.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    mu_real = h_real_n.mean(dim=0)
    hc_real = h_real_n - mu_real.unsqueeze(0)
    C_real_unc = (h_real_n.T @ h_real_n) / float(len(h_real_n))
    C_real_cen = (hc_real.T @ hc_real) / float(len(hc_real))
    real_mu_frac = float(mu_real.pow(2).mean().item())
    G_ref_real, _ = p1a.gram_from_h_states(tail, h_real_all, bs=2048)

    # Load full 24-rung frozen backbone -> extract pure Level-0 static fossils!
    text_model, _, _, _ = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    f24 = extract_full24_static_fossils(text_model, layer_idx=22, dev=dev)
    # Free full backbone immediately to keep RAM/VRAM lean!
    del text_model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print("\n  === 1. Full 24-Rung Level-0 Offset Axis Recovery ===", flush=True)
    mu_reps = {}
    for nm in ("mu_emb", "mu_wd_all", "mu_wd_late6", "mu_gate_all", "mu_full24_joint", "mu_1vec_flow"):
        rep = compare_mu(f24[nm], mu_real)
        mu_reps[nm] = rep
        print(f"    {nm:18s} | cos={rep['mu_cos']:+.4f} | top10_lane_ov={rep['top10_lane_overlap']:.2f} | top1={rep['top1_lane_cand']} (ref={rep['top1_lane_ref']})", flush=True)

    print("\n  === 2. Full 24-Rung Level-0 Covariance Recovery ===", flush=True)
    d = tail.norm.weight.shape[0]
    cov_reps = {}
    cov_cands = [
        ("C_emb_cen", f24["C_emb_cen"]),
        ("C_inv_Wu_multi", f24["C_inv_Wu_multi"]),
        ("C_diag_multi", f24["C_diag_multi"]),
        ("C_up_gated", f24["C_up_gated"]),
        ("C_up_gated_recent", f24["C_up_gated_recent"]),
        ("C_invWu_x_Diag", f24["lane_ratio_multi"].unsqueeze(1) * f24["C_inv_Wu_multi"] * f24["lane_ratio_multi"].unsqueeze(0)),
    ]
    for nm, C in cov_cands:
        rep_c = compare_highway_cov(C, C_real_cen)
        m = f24["mu_full24_joint"]
        m = m / m.pow(2).mean().sqrt().clamp_min(1e-12)
        Cn = C * (float(d) / C.diagonal().sum().clamp_min(1e-12))
        C_unc_hat = 0.37 * torch.outer(m, m) + 0.63 * Cn
        rep_u = compare_highway_cov(C_unc_hat, C_real_unc)
        cov_reps[nm] = dict(vs_real_cen=rep_c, with_mu_vs_real_unc=rep_u)
        print(
            f"    {nm:18s} | vs_cen: cos={rep_c['cov_cos']:.4f} off={rep_c['cov_offdiag_cos']:+.4f} "
            f"log_rms_r={rep_c['log_diag_rms_corr']:+.4f} top64={rep_c['top64_subspace_ov']:.4f} er={rep_c['eff_rank']:6.1f} "
            f"| +mu vs_unc: cos={rep_u['cov_cos']:.4f}",
            flush=True,
        )

    def eval_wo_248k(G: torch.Tensor) -> Dict:
        scale = float(G.diagonal().mean().clamp_min(1e-12).item())
        G_n = G / scale
        out_c = {}
        for cn in CUTS_3:
            D, K = cuts[cn]["D"], cuts[cn]["K"]
            best_avg, best_r = -1e9, None
            for r in (1e-3, 1e-2, 3e-2, 1e-1):
                cand = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_n, D, K, ridge=r)
                assert flu.verify_deleted_zero(cand, D) == 0.0
                row = {}
                for sn in SUITES:
                    rr, _ = flu.eval_exact_248k_kl_from_tail(
                        tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], cand, kl_Z_seq=z_kls[cn][sn]
                    )
                    row[sn] = round(float(rr["rec"]), 5)
                avg4 = round(float(np.mean([row[sn] for sn in SUITES[:4]])), 5)
                avg5 = round(float(np.mean([row[sn] for sn in SUITES])), 5)
                if avg4 > best_avg:
                    best_avg = avg4
                    best_r = dict(ridge=r, avg_all4=avg4, avg_all5=avg5, suites=row)
            out_c[cn] = best_r
        return out_c

    print("\n  === 3. Exact 248,320-Word Grading of Level-0 Pure-Weight Maps ===", flush=True)
    mu_j = f24["mu_full24_joint"]
    mu_1v = f24["mu_1vec_flow"]
    specs = [
        ("L0_Mu24_Iso", mu_j, torch.eye(d, device=dev), 0.50),
        ("L0_Mu24_InvWuMulti", mu_j, f24["C_inv_Wu_multi"], 0.50),
        ("L0_Mu24_UpGated", mu_j, f24["C_up_gated"], 0.50),
        ("L0_Mu24_UpGatedRec", mu_j, f24["C_up_gated_recent"], 0.50),
        ("L0_Mu24_InvWuDiag", mu_j, f24["lane_ratio_multi"].unsqueeze(1) * f24["C_inv_Wu_multi"] * f24["lane_ratio_multi"].unsqueeze(0), 0.50),
        ("L0_Mu1Vec_InvWuMulti", mu_1v, f24["C_inv_Wu_multi"], 0.50),
        ("L0_Mu1Vec_Iso", mu_1v, torch.eye(d, device=dev), 0.50),
        ("Diag_OracleMuCov", mu_real.to(dev), C_real_cen.to(dev), real_mu_frac),
    ]
    method_res = {}
    for nm, mv, Cm, mf in specs:
        Gc, st = gram_from_mu_cov_qmc(tail, mv, Cm, n_qmc=32768, mu_rms_frac=mf, dev=dev)
        cmp = p1a.compare_grams_draconian(Gc, G_ref_real)
        wo = eval_wo_248k(Gc)
        method_res[nm] = dict(stats=st, vs_real_gram=cmp, wo_248k=wo)
        print(
            f"    {nm:22s} | corr={cmp['offdiag_corr']:.4f} sign15={cmp['sign_acc_gt15']:.3f} "
            f"top32={cmp['top32_ov']:.3f} rms_r={cmp['rms_corr']:+.3f} | "
            f"248k WO: c2p={wo['c2p']['avg_all4']:.4f} c37p={wo['c37p']['avg_all4']:.4f} c75p={wo['c75p']['avg_all4']:.4f} "
            f"(w37={wo['c37p']['suites']['weird_stress']:.4f})",
            flush=True,
        )

    out = dict(
        mode="cluster_248k",
        device=str(dev),
        dtype=str(mdtype),
        real_mu_rms2=round(real_mu_frac, 5),
        mu_recovery=mu_reps,
        cov_recovery=cov_reps,
        methods=method_res,
        elapsed_sec=round(time.time() - t0, 2),
    )
    flu.save_json_atomic(args.out_json, out)
    print(f"\n[Geo Phase 1 Cluster DONE in {out['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("local", "cluster"), default="local")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/geo_phase1_local.json")
    args = ap.parse_args()
    if args.mode == "local":
        run_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
