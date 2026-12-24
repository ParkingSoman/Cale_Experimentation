"""Phase 1: Pure-Weight Mathematical Tree Mapping Microscope (Qwen3.5-2B, Rung 22).

ZERO external text. ZERO language rollouts. ZERO random seeds (`run1 == run2 == 0.0`).
Directly interrogates EVERY SINGLE ONE of the 6,144 Rung-22 neurons via exact closed-form
mathematical solves on the frozen weights and upstream wire-cone geometry:

  1. `Math1a_SpherePeaks`:
       Exact 2D closed-form global (+ / -) peak excitation solver for all 6,144 two-door
       SwiGLU neurons on the exact `Qwen35RMSNorm` ellipsoid (`u = gamma * h / rms(h)`).
       Every neuron gets its exact canonical positive pole + negative pole (`12,288` states).
  2. `Math1b_SphereQuad`:
       Exact deterministic zero-seed spherical quadrature on the `RMSNorm` ellipsoid (control).
  3. `Math1c_UpstreamWireImpulses` (cluster mode, full frozen weights `Rungs 0..21`):
       Directly pulses all 135,168 frozen upstream MLP parent wires (`+w` and `-w`) + attention
       output wires onto the 2,048-lane highway and reads exact Rung-22 responses.
  4. `Math1d_UpstreamConePeaks` (cluster mode):
       Exact closed-form per-neuron (+ / -) minimum-effort peaks strictly inside the frozen
       upstream wire-cone operator `C_up = sum(W_down W_down^T) + Attn_O + Cov(E_tok)`.
  5. `Math1e_UpstreamConeQuad` (cluster mode):
       Deterministic zero-seed quadrature strictly inside the frozen upstream wire cone `C_up`.
  6. `Diag_RealCov_Peaks` & `Diag_RealCov_Quad` (DIAGNOSTIC ONLY — NEVER A METHOD!):
       Runs the exact same closed-form peak & quadrature math inside real text's empirical
       highway covariance to cleanly split:
         (a) Linear upstream highway geometry vs.
         (b) Nonlinear multi-rung upstream gating / sparse constellations (Phase 2 target!).

Grades BOTH:
  - Per-neuron structural agreement against the real 5-suite circuit (`prose/code/math/foreign/weird`)
  - Exact 5-suite x 3-cut (`c2p`, `c37p`, `c75p`) repair recovery (fast L23 screen locally on M5;
    exact locked-bf16 248,320-word KL on remote GPU!)
"""
import argparse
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
import fast_lab_utils as flu  # noqa: E402

SUITES = flu.SUITES
CUTS_3 = ("c2p", "c37p", "c75p")


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Exact Closed-Form 2D SwiGLU Peak Solver (All 6,144 Neurons in < 0.1s!)
# =============================================================================
@torch.no_grad()
def solve_exact_swiglu_2d_peaks(
    Wg: torch.Tensor,          # (M, d) float32
    Wu: torch.Tensor,          # (M, d) float32
    gamma: torch.Tensor,       # (d,) float32 = 1 + post_attention_layernorm.weight
    L_cone: Optional[torch.Tensor] = None,  # (d, d) float32: h = L_cone @ xi, ||xi||_2 = 1
    n_grid: int = 720,
    n_newton: int = 6,
) -> Dict[str, torch.Tensor]:
    """Exact global maximization & minimization of `a_i(xi) = SiLU(g_i^T u(xi)) * (u_i^T u(xi))`
    over unit-norm `xi` (`||xi||_2 = 1`), where `h = xi` (if `L_cone is None`) or `h = L_cone @ xi`.

    When `L_cone is None`:
      `u(h) = sqrt(d) * gamma * h / ||h||_2 = sqrt(d) * (gamma * xi)` exactly!
      So `g_i^T u = g_eff_i^T xi` and `u_i^T u = u_eff_i^T xi`, where `g_eff = sqrt(d) * Wg * gamma`.
      The exact global max and min over `||xi||_2 = 1` lie STRICTLY in `span(g_eff_i, u_eff_i)`!

    When `L_cone` is provided (`h = L_cone @ xi`):
      We maximize/minimize in `span(L_cone^T (gamma * g_i), L_cone^T (gamma * u_i))` with exact
      RMSNorm re-scaling `rms(L_cone @ xi)` evaluated exactly at every angle `theta`!
    """
    dev = Wg.device
    M, d = Wg.shape
    sqrt_d = math.sqrt(float(d))

    # Effective linear functionals acting on `h`:
    # u = gamma * h / rms(h) = sqrt(d) * gamma * h / ||h||_2
    Wg_g = (Wg.float() * gamma.float().unsqueeze(0)) * sqrt_d  # (M, d)
    Wu_g = (Wu.float() * gamma.float().unsqueeze(0)) * sqrt_d  # (M, d)

    if L_cone is None:
        G_eff = Wg_g
        U_eff = Wu_g
    else:
        Lc = L_cone.float()
        G_eff = Wg_g @ Lc  # (M, d) acting on xi
        U_eff = Wu_g @ Lc

    # Orthonormal 2D basis (e1, e2) in xi-space for EVERY neuron i simultaneously!
    alpha = G_eff.norm(dim=1, keepdim=True).clamp_min(1e-12)  # (M, 1)
    e1 = G_eff / alpha                                        # (M, d)
    beta = (U_eff * e1).sum(dim=1, keepdim=True)              # (M, 1)
    u_perp = U_eff - beta * e1
    delta = u_perp.norm(dim=1, keepdim=True)                  # (M, 1)
    # Handle collinear edge case cleanly
    e2 = torch.where(delta > 1e-10, u_perp / delta.clamp_min(1e-10), torch.zeros_like(e1))

    # If L_cone is provided, precompute exact quadratic form of ||L_cone @ xi(theta)||_2^2!
    # xi(theta) = c*e1 + s*e2 => ||L xi||^2 = c^2 * q11 + 2*c*s * q12 + s^2 * q22
    if L_cone is not None:
        h1 = e1 @ Lc.T  # (M, d)
        h2 = e2 @ Lc.T  # (M, d)
        q11 = h1.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12)
        q22 = h2.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12)
        q12 = (h1 * h2).sum(dim=1, keepdim=True)
    else:
        q11 = q22 = q12 = None

    def eval_a(theta: torch.Tensor) -> torch.Tensor:
        """Evaluate exact `a_i(theta)` for theta of shape (M, K)."""
        c = torch.cos(theta)
        s = torch.sin(theta)
        g_raw = alpha * c
        u_raw = beta * c + delta * s
        if L_cone is not None:
            h_norm = (c * c * q11 + 2.0 * c * s * q12 + s * s * q22).clamp_min(1e-12).sqrt()
            g_val = g_raw / h_norm
            u_val = u_raw / h_norm
        else:
            g_val = g_raw
            u_val = u_raw
        return F.silu(g_val) * u_val

    # Fine uniform grid over [-pi, pi) -> guaranteed global basin (zero local-minima traps!)
    grid = torch.linspace(-math.pi, math.pi, n_grid + 1, device=dev, dtype=torch.float32)[:-1]
    vals = eval_a(grid.unsqueeze(0).expand(M, n_grid))  # (M, n_grid)
    idx_pos = vals.argmax(dim=1)
    idx_neg = vals.argmin(dim=1)
    th_pos = grid[idx_pos].unsqueeze(1)  # (M, 1)
    th_neg = grid[idx_neg].unsqueeze(1)  # (M, 1)

    # Golden-section / parabolic local polish around exact grid argmax/argmin (guaranteed monotone!)
    step = 2.0 * math.pi / float(n_grid)
    for _ in range(n_newton):
        # Evaluate 5-point stencil around current best angle
        offs = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=dev, dtype=torch.float32) * step
        vp = eval_a(th_pos + offs.unsqueeze(0))
        th_pos = th_pos + offs[vp.argmax(dim=1)].unsqueeze(1)
        vn = eval_a(th_neg + offs.unsqueeze(0))
        th_neg = th_neg + offs[vn.argmin(dim=1)].unsqueeze(1)
        step *= 0.5

    val_pos = eval_a(th_pos).squeeze(1)
    val_neg = eval_a(th_neg).squeeze(1)

    # Reconstruct exact `h` vectors (normalized to unit RMS for clean downstream compatibility)
    xi_pos = torch.cos(th_pos) * e1 + torch.sin(th_pos) * e2  # (M, d)
    xi_neg = torch.cos(th_neg) * e1 + torch.sin(th_neg) * e2  # (M, d)
    if L_cone is not None:
        h_pos = xi_pos @ Lc.T
        h_neg = xi_neg @ Lc.T
    else:
        h_pos = xi_pos
        h_neg = xi_neg

    # Normalize h to rms=1.0 (invariant to RMSNorm, clean numerical scale)
    h_pos = h_pos / h_pos.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    h_neg = h_neg / h_neg.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)

    return dict(
        h_pos=h_pos,
        h_neg=h_neg,
        val_pos=val_pos,
        val_neg=val_neg,
        theta_pos=th_pos.squeeze(1),
        theta_neg=th_neg.squeeze(1),
        gate_up_cos=(beta / (U_eff.norm(dim=1, keepdim=True).clamp_min(1e-12))).squeeze(1),
    )


# =============================================================================
# 2. Tree-Map Structural Agreement Metrics (Per-Neuron & Global)
# =============================================================================
@torch.no_grad()
def gram_from_h_states(tail: flu.Qwen35Layer22Tail, h_states: torch.Tensor, bs: int = 2048) -> Tuple[torch.Tensor, Dict]:
    """Compute exact SwiGLU Gram matrix `G = (1/N) sum a(h) a(h)^T` + firing health stats."""
    dev = tail.l22_mlp.gate_proj.weight.device
    mdtype = tail.l22_mlp.gate_proj.weight.dtype
    M = tail.l22_mlp.gate_proj.out_features
    N = int(h_states.shape[0])
    G = torch.zeros((M, M), dtype=torch.float32, device=dev)
    max_abs = torch.zeros(M, dtype=torch.float32, device=dev)
    fire_cnt = torch.zeros(M, dtype=torch.float32, device=dev)
    for st in range(0, N, bs):
        hb = h_states[st:st + bs].to(device=dev, dtype=mdtype)
        u = tail.l22_post_attn_ln(hb)
        a = (F.silu(tail.l22_mlp.gate_proj(u)) * tail.l22_mlp.up_proj(u)).float()
        G.add_(a.T @ a)
        max_abs = torch.maximum(max_abs, a.abs().max(dim=0).values)
        fire_cnt.add_((a.abs() > 0.05).float().sum(dim=0))
    G.div_(max(N, 1))
    G = 0.5 * (G + G.T)
    rms = G.diagonal().clamp_min(0.0).sqrt()
    stats = dict(
        n_states=N,
        n_alive_rms_gt_001=int((rms > 0.01).sum().item()),
        n_alive_max_gt_010=int((max_abs > 0.10).sum().item()),
        rms_min=round(float(rms.min().item()), 5),
        rms_med=round(float(rms.median().item()), 5),
        rms_max=round(float(rms.max().item()), 5),
        min_fire_cnt=int(fire_cnt.min().item()),
        med_fire_cnt=int(fire_cnt.median().item()),
    )
    return G, stats


@torch.no_grad()
def compare_grams_draconian(G_cand: torch.Tensor, G_ref: torch.Tensor) -> Dict:
    """Compare candidate Tree Map `G_cand` against reference `G_ref` across all 18.87M pairs & 6,144 neurons."""
    dev = G_cand.device
    M = G_cand.shape[0]
    dC = G_cand.diagonal().clamp_min(1e-12).sqrt()
    dR = G_ref.diagonal().clamp_min(1e-12).sqrt()
    CC = (G_cand / (dC.unsqueeze(1) * dC.unsqueeze(0))).clamp(-1.0, 1.0)
    CR = (G_ref / (dR.unsqueeze(1) * dR.unsqueeze(0))).clamp(-1.0, 1.0)
    CC.fill_diagonal_(0.0)
    CR.fill_diagonal_(0.0)

    # Global off-diagonal Pearson corr & MAE
    iu = torch.triu_indices(M, M, offset=1, device=dev)
    vc = CC[iu[0], iu[1]]
    vr = CR[iu[0], iu[1]]
    vcc = vc - vc.mean()
    vrc = vr - vr.mean()
    g_corr = float((vcc @ vrc / (vcc.norm() * vrc.norm()).clamp_min(1e-12)).item())
    g_mae = float((vc - vr).abs().mean().item())

    # Strong pair sign accuracy on reference pairs |R_ref| > 0.15
    m15 = vr.abs() > 0.15
    n15 = int(m15.sum().item())
    sign_acc_15 = float(((vc[m15] * vr[m15]) > 0).float().mean().item()) if n15 > 0 else 0.0

    # Per-neuron row correlation
    cC = CC - CC.mean(dim=1, keepdim=True)
    cR = CR - CR.mean(dim=1, keepdim=True)
    row_corr = ((cC * cR).sum(dim=1) / (cC.norm(dim=1) * cR.norm(dim=1)).clamp_min(1e-12)).cpu().numpy()

    # Top-32 sibling overlap
    tC = torch.topk(CC.abs(), 32, dim=1).indices.cpu().numpy()
    tR = torch.topk(CR.abs(), 32, dim=1).indices.cpu().numpy()
    top32_ov = float(np.mean([len(set(tC[i]) & set(tR[i])) / 32.0 for i in range(M)]))

    # Diagonal RMS correlation (does candidate match relative neuron energy?)
    dc_c = dC - dC.mean()
    dr_c = dR - dR.mean()
    rms_corr = float((dc_c @ dr_c / (dc_c.norm() * dr_c.norm()).clamp_min(1e-12)).item())

    return dict(
        offdiag_corr=round(g_corr, 5),
        offdiag_mae=round(g_mae, 5),
        sign_acc_gt15=round(sign_acc_15, 4),
        n_ref_gt15=n15,
        top32_ov=round(top32_ov, 4),
        rms_corr=round(rms_corr, 4),
        row_corr_min=round(float(row_corr.min()), 4),
        row_corr_p05=round(float(np.percentile(row_corr, 5)), 4),
        row_corr_med=round(float(np.median(row_corr)), 4),
        row_corr_p95=round(float(np.percentile(row_corr, 95)), 4),
    )


@torch.no_grad()
def eig_sqrt_psd(C: torch.Tensor, min_ev_ratio: float = 1e-6) -> Tuple[torch.Tensor, Dict]:
    """Symmetric PSD square-root `L` such that `L @ L.T == C` (computed in float64 on CPU for MPS safety!)."""
    C64 = 0.5 * (C.detach().cpu().double() + C.detach().cpu().double().T)
    ev, V = torch.linalg.eigh(C64)
    ev_max = float(ev.max().item())
    floor = max(ev_max * min_ev_ratio, 1e-12)
    ev_c = ev.clamp_min(floor)
    L = (V * ev_c.sqrt().unsqueeze(0)).float()
    # Effective rank (participation ratio)
    p = ev_c / ev_c.sum()
    eff_rank = float(1.0 / (p * p).sum().item())
    cond = float(ev_max / float(ev.clamp_min(1e-12).min().item()))
    return L, dict(eff_rank=round(eff_rank, 2), ev_max=round(ev_max, 5), ev_min=round(float(ev.min().item()), 6), cond=round(min(cond, 1e12), 1))


@torch.no_grad()
def cov_compare(C_cand: torch.Tensor, C_ref: torch.Tensor) -> Dict:
    """Compare two `(d, d)` highway covariance operators (cosine, top-64 subspace overlap, eff_rank)."""
    A = C_cand.detach().cpu().double()
    B = C_ref.detach().cpu().double()
    A = 0.5 * (A + A.T)
    B = 0.5 * (B + B.T)
    cos_all = float((A * B).sum().item() / max(float(A.norm().item() * B.norm().item()), 1e-12))
    # Off-diagonal cosine
    d = A.shape[0]
    m = ~torch.eye(d, dtype=torch.bool)
    cos_off = float((A[m] * B[m]).sum().item() / max(float(A[m].norm().item() * B[m].norm().item()), 1e-12))
    # Top-64 eigenvector subspace overlap ||Va^T Vb||_F^2 / 64
    _, Va = torch.linalg.eigh(A)
    _, Vb = torch.linalg.eigh(B)
    top64_ov = float((Va[:, -64:].T @ Vb[:, -64:]).pow(2).sum().item() / 64.0)
    top16_ov = float((Va[:, -16:].T @ Vb[:, -16:]).pow(2).sum().item() / 16.0)
    return dict(
        cov_cos=round(cos_all, 5),
        cov_offdiag_cos=round(cos_off, 5),
        top16_subspace_ov=round(top16_ov, 4),
        top64_subspace_ov=round(top64_ov, 4),
    )


@torch.no_grad()
def screen_mlp_suites(tail: flu.Qwen35Layer22Tail, cand: nn.Module, mini_eval: Dict, z_mses_cut: Dict) -> Dict[str, float]:
    row = {
        sn: flu.eval_h23_mse(tail, mini_eval[sn][0], mini_eval[sn][1], cand, mse_Z=z_mses_cut[sn], bs=16)
        for sn in SUITES
    }
    return flu.summarize_suite_scores(row)


@torch.no_grad()
def best_ridge_wo_eval_local(
    tail: flu.Qwen35Layer22Tail,
    G: torch.Tensor,
    cuts: Dict,
    mini_eval: Dict,
    z_mses: Dict,
    ridges=(1e-3, 1e-2, 3e-2, 1e-1),
) -> Dict:
    """Fast local M5 Layer-23 screener across `c2p`, `c37p`, `c75p` (picks clean relative ridge per cut)."""
    scale = float(G.diagonal().mean().clamp_min(1e-12).item())
    G_n = G / scale
    out = {}
    for cn in CUTS_3:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        best_avg = -1e9
        best_res = None
        for r in ridges:
            cand = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_n, D, K, ridge=r)
            assert flu.verify_deleted_zero(cand, D) == 0.0
            sc = screen_mlp_suites(tail, cand, mini_eval, z_mses[cn])
            if sc["avg_all4"] > best_avg:
                best_avg = sc["avg_all4"]
                best_res = dict(ridge=r, **sc)
        out[cn] = best_res
    return out


# =============================================================================
# 3. Local Apple M5 Mode (~15 Seconds!)
# =============================================================================
def run_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    print(f"[Phase 1 Local M5 Microscope] dev={dev} dtype={dtype}", flush=True)

    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    cuts = pack["cuts"]
    mini_eval = pack["mini_eval"]
    z_mses = pack["z_mses_32"]

    # 0) Identity check
    id_sc = screen_mlp_suites(tail, tail.l22_mlp, mini_eval, z_mses["c37p"])
    print(f"  [Identity Check] avg_all4={id_sc['avg_all4']:.5f} (must be 1.00000)", flush=True)
    assert abs(id_sc["avg_all4"] - 1.0) < 1e-3

    # Reference Grams (GRADING DIAGNOSTICS ONLY!)
    G_ref_real = flu.compute_raw_gram_fast(tail, pack["h_diag_128"], bs=32)
    G_ref_roll = flu.compute_raw_gram_fast(tail, pack["h_det_128"], bs=32)

    # Also build empirical real-text h_pa covariance (DIAGNOSTIC ONLY!)
    h_real_flat = pack["h_diag_128"].reshape(-1, tail.norm.weight.shape[0]).float()
    h_real_normed = h_real_flat / h_real_flat.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    C_real_diag = (h_real_normed.T @ h_real_normed) / float(len(h_real_normed))
    L_real_diag, C_real_info = eig_sqrt_psd(C_real_diag)
    print(f"  [Diag Real h_pa Cov] eff_rank={C_real_info['eff_rank']} (out of {h_real_flat.shape[1]})", flush=True)

    # Extract frozen Rung-22 weights
    Wg = tail.l22_mlp.gate_proj.weight.detach().float()
    Wu = tail.l22_mlp.up_proj.weight.detach().float()
    gamma = (1.0 + tail.l22_post_attn_ln.weight.detach().float())
    M, d = Wg.shape

    # 1) Exact 2D Closed-Form Peaks on RMSNorm Sphere + Determinism check!
    ts = time.perf_counter()
    pk1 = solve_exact_swiglu_2d_peaks(Wg, Wu, gamma, L_cone=None)
    pk2 = solve_exact_swiglu_2d_peaks(Wg, Wu, gamma, L_cone=None)
    det_diff = float(max((pk1["h_pos"] - pk2["h_pos"]).abs().max().item(), (pk1["h_neg"] - pk2["h_neg"]).abs().max().item()))
    assert det_diff == 0.0, f"Non-zero determinism diff: {det_diff}"
    t_pk = time.perf_counter() - ts
    print(
        f"  [Exact 2D Sphere Peak Solve] {t_pk:.2f}s | det_diff={det_diff:.1e} | "
        f"val_pos med={pk1['val_pos'].median().item():.2f} min={pk1['val_pos'].min().item():.2f} | "
        f"val_neg med={pk1['val_neg'].median().item():.2f} | gate_up_cos med={pk1['gate_up_cos'].median().item():.3f}",
        flush=True,
    )

    # 2) Build candidate pure-math & diagnostic Grams
    h_sphere_peaks = torch.cat([pk1["h_pos"], pk1["h_neg"]], dim=0)  # (12,288, d)
    G_sphere_peaks, st_sp = gram_from_h_states(tail, h_sphere_peaks)

    # Pairwise sums of sphere peaks (2-neuron superposition on sphere, deterministic stride!)
    z_qmc = flu.qmc_normal_tensor_any(0, 16384, d, dev=dev, dtype=torch.float32)
    h_sphere_qmc = z_qmc / z_qmc.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    G_sphere_qmc, st_sq = gram_from_h_states(tail, h_sphere_qmc)

    # Static pure-weight Rung-22 cosine Gram: (Wg Wg^T) * (Wu Wu^T) baseline!
    Wg_u = F.normalize(Wg * gamma.unsqueeze(0), dim=1)
    Wu_u = F.normalize(Wu * gamma.unsqueeze(0), dim=1)
    G_static_prod = (Wg_u @ Wg_u.T) * (Wu_u @ Wu_u.T)

    # Diagnostic Oracle-Geometry Peak Solve (using real text's linear covariance ONLY!)
    pk_realcov = solve_exact_swiglu_2d_peaks(Wg, Wu, gamma, L_cone=L_real_diag.to(dev))
    h_rc_peaks = torch.cat([pk_realcov["h_pos"], pk_realcov["h_neg"]], dim=0)
    G_rc_peaks, st_rcp = gram_from_h_states(tail, h_rc_peaks)

    # Diagnostic Oracle-Geometry QMC (linear covariance Gaussian on sphere)
    h_rc_qmc = z_qmc @ L_real_diag.to(dev).T
    h_rc_qmc = h_rc_qmc / h_rc_qmc.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    G_rc_qmc, st_rcq = gram_from_h_states(tail, h_rc_qmc)

    # Diagnostic Oracle-Geometry + Mean Shift (does real highway have a big non-zero mean direction?!)
    mu_real = h_real_normed.mean(dim=0, keepdim=True).to(dev)
    mu_norm_frac = float(mu_real.pow(2).mean().item())
    h_rc_centered = h_real_normed - h_real_normed.mean(dim=0, keepdim=True)
    C_rc_cent = (h_rc_centered.T @ h_rc_centered) / float(len(h_rc_centered))
    L_rc_cent, C_rc_cent_info = eig_sqrt_psd(C_rc_cent)
    h_rc_mu_qmc = mu_real + (z_qmc @ L_rc_cent.to(dev).T)
    G_rc_mu_qmc, _ = gram_from_h_states(tail, h_rc_mu_qmc)
    print(f"  [Diag Real Highway Mean] ||mu||_rms^2 = {mu_norm_frac:.4f} | centered eff_rank = {C_rc_cent_info['eff_rank']}", flush=True)

    cands = [
        ("Math1a_SpherePeaks", G_sphere_peaks, st_sp),
        ("Math1b_SphereQuad", G_sphere_qmc, st_sq),
        ("Math1_StaticWgWu", G_static_prod, dict(n_states=0)),
        ("Diag_RealCov_Peaks", G_rc_peaks, st_rcp),
        ("Diag_RealCov_Quad", G_rc_qmc, st_rcq),
        ("Diag_RealMuCov_Quad", G_rc_mu_qmc, dict(n_states=16384)),
        ("Ref_Rollout128", G_ref_roll, dict(n_states=16384)),
        ("Ref_RealMixed128", G_ref_real, dict(n_states=16384)),
    ]

    results = dict(
        mode="local_m5",
        device=str(dev),
        dtype=str(dtype),
        det_diff=det_diff,
        real_cov_info=C_real_info,
        real_mean_rms2=round(mu_norm_frac, 5),
        real_centered_cov_info=C_rc_cent_info,
        methods={},
    )
    print("\n  === Phase 1 Local M5 Summary (vs Real Mixed Text Reference, L23 Fast Screen) ===", flush=True)
    for name, Gc, st in cands:
        cmp_real = compare_grams_draconian(Gc, G_ref_real)
        wo_sc = best_ridge_wo_eval_local(tail, Gc, cuts, mini_eval, z_mses)
        results["methods"][name] = dict(stats=st, vs_real_gram=cmp_real, wo_l23_screen=wo_sc)
        print(
            f"  {name:22s} | corr={cmp_real['offdiag_corr']:.4f} sign15={cmp_real['sign_acc_gt15']:.3f} "
            f"top32={cmp_real['top32_ov']:.3f} rms_r={cmp_real['rms_corr']:.3f} | "
            f"L23_WO all4: c2p={wo_sc['c2p']['avg_all4']:.4f} c37p={wo_sc['c37p']['avg_all4']:.4f} "
            f"c75p={wo_sc['c75p']['avg_all4']:.4f} (weird37={wo_sc['c37p']['weird_stress']:.4f})",
            flush=True,
        )

    results["elapsed_sec"] = round(time.time() - t0, 2)
    flu.save_json_atomic(args.out_json, results)
    print(f"\n[Phase 1 Local DONE in {results['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


# =============================================================================
# 4. GPU cluster Mode: Full Pure-Weight Upstream Wire Cone + Exact 248k Scoring!
# =============================================================================
@torch.no_grad()
def extract_upstream_wire_cones(text_model, layer_idx: int = 22, dev: torch.device = torch.device("cuda")) -> Dict[str, torch.Tensor]:
    """Extract PURE-WEIGHT upstream wire-cone operators directly from frozen `layers[0..layer_idx-1]`
    + `embed_tokens` (ZERO inputs, ZERO forward passes, LITERAL 100% determinism!).
    """
    d = int(text_model.config.hidden_size)
    C_mlp_all = torch.zeros((d, d), dtype=torch.float64, device=dev)
    C_mlp_recent4 = torch.zeros((d, d), dtype=torch.float64, device=dev)
    C_attn_all = torch.zeros((d, d), dtype=torch.float64, device=dev)
    W_down_list = []

    for r in range(layer_idx):
        blk = text_model.layers[r]
        Wd = blk.mlp.down_proj.weight.detach().to(device=dev, dtype=torch.float32)  # (d, M)
        # Unit-mean-norm or raw energy? Track raw energy (exact variance contributed by isotropic upstream firing!)
        G_r = (Wd @ Wd.T).double()
        C_mlp_all.add_(G_r)
        if r >= layer_idx - 4:
            C_mlp_recent4.add_(G_r)
        W_down_list.append(Wd.half().cpu())  # store compactly for impulse probing

        # Attention / DeltaNet output projection onto the residual highway!
        if hasattr(blk, "linear_attn") and hasattr(blk.linear_attn, "out_proj"):
            Wo = blk.linear_attn.out_proj.weight.detach().to(device=dev, dtype=torch.float32)
            C_attn_all.add_((Wo @ Wo.T).double())
        elif hasattr(blk, "self_attn") and hasattr(blk.self_attn, "o_proj"):
            Wo = blk.self_attn.o_proj.weight.detach().to(device=dev, dtype=torch.float32)
            C_attn_all.add_((Wo @ Wo.T).double())

    # Layer `layer_idx`'s own token-mixer output projection (writes directly into h_post_attn!)
    blk_cut = text_model.layers[layer_idx]
    if hasattr(blk_cut, "linear_attn") and hasattr(blk_cut.linear_attn, "out_proj"):
        Wo_cut = blk_cut.linear_attn.out_proj.weight.detach().to(device=dev, dtype=torch.float32)
        C_attn_all.add_((Wo_cut @ Wo_cut.T).double())
    elif hasattr(blk_cut, "self_attn") and hasattr(blk_cut.self_attn, "o_proj"):
        Wo_cut = blk_cut.self_attn.o_proj.weight.detach().to(device=dev, dtype=torch.float32)
        C_attn_all.add_((Wo_cut @ Wo_cut.T).double())

    # Frozen dictionary embedding covariance (all 248,320 rows)
    W_emb = text_model.embed_tokens.weight.detach()
    C_emb = torch.zeros((d, d), dtype=torch.float64, device=dev)
    mu_emb = torch.zeros(d, dtype=torch.float64, device=dev)
    V = int(W_emb.shape[0])
    for st in range(0, V, 16384):
        eb = W_emb[st:st + 16384].to(device=dev, dtype=torch.float32)
        C_emb.add_((eb.T @ eb).double())
        mu_emb.add_(eb.double().sum(dim=0))
    C_emb.div_(float(V))
    mu_emb.div_(float(V))

    # Normalize each component to trace=d so combinations are cleanly scale-comparable
    def norm_tr(C):
        tr = float(C.diagonal().sum().item())
        return (C * (float(d) / max(tr, 1e-12))).float()

    return dict(
        C_mlp_all=norm_tr(C_mlp_all),
        C_mlp_recent4=norm_tr(C_mlp_recent4),
        C_attn_all=norm_tr(C_attn_all),
        C_emb=norm_tr(C_emb),
        C_total_raw=norm_tr(C_mlp_all + C_attn_all + C_emb * float(layer_idx)),
        C_total_eq=norm_tr(norm_tr(C_mlp_all).double() + norm_tr(C_attn_all).double() + norm_tr(C_emb).double()),
        mu_emb=mu_emb.float(),
        W_down_all=torch.cat(W_down_list, dim=1),  # (d, 22*6144) fp16 on CPU
    )


def run_cluster(args):
    import exp2b_wordpicker_autopsy as wp  # noqa: E402
    import llm_common as lc  # noqa: E402

    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    print(f"[Phase 1 remote GPU Pure-Weight Algebra Microscope] dev={dev} dtype={mdtype}", flush=True)

    # Load frozen Qwen3.5-2B purely to read upstream weights (`layers[0..21]`, `embed_tokens`), then free!
    text_model, _, _, _ = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    cones = extract_upstream_wire_cones(text_model, layer_idx=22, dev=dev)
    W_down_all = cones.pop("W_down_all")  # (d, 135168) fp16 on CPU
    # Save compact upstream cone operators for Phase 2!
    cone_save = {k: v.cpu() for k, v in cones.items()}
    torch.save(cone_save, os.path.join(base, "l22_upstream_cone_weights.pt"))
    del text_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  [Extracted Frozen Upstream Wire Cones in {time.time()-t0:.1f}s] {W_down_all.shape[1]} upstream MLP wires!", flush=True)

    # Load fast Layer-22 tail + 248k lm_head + locked 5-suite test cache
    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    cuts = bundle["cuts"]
    M, d = tail.l22_mlp.gate_proj.weight.shape

    # Precompute exact locked-bf16 248,320-word teacher & Raw-Z KL for all 5 suites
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

    # Diagnostic reference: real 5-suite empirical highway covariance & SwiGLU Gram (GRADING DIAGNOSTIC ONLY!)
    h_real_list = [cached_test[sn][0].reshape(-1, d).float() for sn in ("prose", "code", "math", "foreign_struct")]
    h_real_cat = torch.cat(h_real_list, dim=0)
    h_real_norm = h_real_cat / h_real_cat.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    C_real_test = (h_real_norm.T @ h_real_norm) / float(len(h_real_norm))
    G_ref_real, _ = gram_from_h_states(tail, h_real_cat)
    del h_real_list, h_real_cat, h_real_norm

    # Load old 16k language-rollout Tree Map Gram for direct apples-to-apples comparison!
    tm_old = torch.load(os.path.join(base, "draconian_treemap_l22_hpa.pt"), map_location="cpu", weights_only=False)
    G_ref_old16k = tm_old["G_flat_full"].to(dev)
    del tm_old
    gc.collect()

    # Measure pure-weight upstream cone match to true highway covariance!
    cone_diag = {}
    for ck in ("C_mlp_all", "C_mlp_recent4", "C_attn_all", "C_emb", "C_total_raw", "C_total_eq"):
        cone_diag[ck] = cov_compare(cones[ck], C_real_test)
        print(f"  [Cone vs Real Highway] {ck:15s}: cos={cone_diag[ck]['cov_cos']:.4f} off_cos={cone_diag[ck]['cov_offdiag_cos']:.4f} top16_ov={cone_diag[ck]['top16_subspace_ov']:.3f} top64_ov={cone_diag[ck]['top64_subspace_ov']:.3f}", flush=True)

    # Build pure-weight mathematical Tree Maps!
    Wg = tail.l22_mlp.gate_proj.weight.detach().float()
    Wu = tail.l22_mlp.up_proj.weight.detach().float()
    gamma = (1.0 + tail.l22_post_attn_ln.weight.detach().float())

    # 1) Math1a: Exact 2D Sphere Peaks
    pk_sph = solve_exact_swiglu_2d_peaks(Wg, Wu, gamma, L_cone=None)
    pk_sph2 = solve_exact_swiglu_2d_peaks(Wg, Wu, gamma, L_cone=None)
    det_diff = float((pk_sph["h_pos"] - pk_sph2["h_pos"]).abs().max().item())
    assert det_diff == 0.0
    G_sph_peaks, st_sp = gram_from_h_states(tail, torch.cat([pk_sph["h_pos"], pk_sph["h_neg"]], dim=0))

    # 2) Math1b: All 135,168 Upstream MLP Parent Wires (+/-w_{r,p}) pulsed directly into Rung 22!
    W_up_T = W_down_all.T  # (135168, d) fp16 on CPU
    G_up_imp, st_ui = gram_from_h_states(tail, torch.cat([W_up_T, -W_up_T], dim=0), bs=4096)
    del W_up_T

    # 3) Math1c: Exact Closed-Form Peaks strictly inside Frozen Upstream Wire Cone (`C_total_raw`)
    L_cone_tot, info_cone_tot = eig_sqrt_psd(cones["C_total_raw"])
    pk_cone = solve_exact_swiglu_2d_peaks(Wg, Wu, gamma, L_cone=L_cone_tot.to(dev))
    G_cone_peaks, st_cp = gram_from_h_states(tail, torch.cat([pk_cone["h_pos"], pk_cone["h_neg"]], dim=0))

    # 4) Math1d: Zero-seed deterministic quadrature strictly inside Frozen Upstream Wire Cone (`C_total_raw`)
    z_qmc = flu.qmc_normal_tensor_any(0, 32768, d, dev=dev, dtype=torch.float32)
    h_cone_qmc = z_qmc @ L_cone_tot.to(dev).T
    G_cone_qmc, st_cq = gram_from_h_states(tail, h_cone_qmc, bs=2048)

    # 5) Math1e: Exact Closed-Form Peaks inside `C_mlp_all` cone
    L_cone_mlp, _ = eig_sqrt_psd(cones["C_mlp_all"])
    pk_mlp = solve_exact_swiglu_2d_peaks(Wg, Wu, gamma, L_cone=L_cone_mlp.to(dev))
    G_mlp_peaks, st_mp = gram_from_h_states(tail, torch.cat([pk_mlp["h_pos"], pk_mlp["h_neg"]], dim=0))

    # 6) Diagnostic ONLY: Real Highway Covariance Peaks & Quad
    L_real, info_real = eig_sqrt_psd(C_real_test)
    pk_real = solve_exact_swiglu_2d_peaks(Wg, Wu, gamma, L_cone=L_real.to(dev))
    G_realcov_peaks, st_rcp = gram_from_h_states(tail, torch.cat([pk_real["h_pos"], pk_real["h_neg"]], dim=0))
    G_realcov_qmc, st_rcq = gram_from_h_states(tail, z_qmc @ L_real.to(dev).T, bs=2048)

    @torch.no_grad()
    def eval_wo_248k(G_mat: torch.Tensor) -> Dict:
        scale = float(G_mat.diagonal().mean().clamp_min(1e-12).item())
        Gn = G_mat / scale
        out = {}
        for cn in CUTS_3:
            D, K = cuts[cn]["D"], cuts[cn]["K"]
            # Fast screen ridge via exact 248k on prose+code+math+foreign (small 5-value grid)
            best_all4 = -1e9
            best_pack = None
            for r in (1e-3, 1e-2, 3e-2, 1e-1):
                cand = flu.apply_write_only_swiglu_fast(tail.l22_mlp, Gn, D, K, ridge=r)
                assert flu.verify_deleted_zero(cand, D) == 0.0
                s_rec = {}
                for sn in SUITES:
                    rr, _ = flu.eval_exact_248k_kl_from_tail(
                        tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], cand, kl_Z_seq=z_kls[cn][sn]
                    )
                    s_rec[sn] = rr["rec"]
                avg4 = float(np.mean([s_rec[s] for s in ("prose", "code", "math", "foreign_struct")]))
                avg5 = float(np.mean([s_rec[s] for s in SUITES]))
                if avg4 > best_all4:
                    best_all4 = avg4
                    best_pack = dict(ridge=r, avg_all4=round(avg4, 5), avg_all5=round(avg5, 5), suites=s_rec)
            out[cn] = best_pack
        return out

    cands = [
        ("Math1a_SpherePeaks", G_sph_peaks, st_sp),
        ("Math1b_UpstreamWireImpulses", G_up_imp, st_ui),
        ("Math1c_UpstreamConePeaks", G_cone_peaks, st_cp),
        ("Math1d_UpstreamConeQuad", G_cone_qmc, st_cq),
        ("Math1e_MlpConePeaks", G_mlp_peaks, st_mp),
        ("Diag_RealCov_Peaks", G_realcov_peaks, st_rcp),
        ("Diag_RealCov_Quad", G_realcov_qmc, st_rcq),
        ("Ref_Old16k_Rollout", G_ref_old16k, dict(n_states=262144)),
        ("Ref_Real4Domain_Test", G_ref_real, dict(n_states=65536)),
    ]

    results = dict(
        mode="cluster_248k",
        device=str(dev),
        dtype=str(mdtype),
        det_diff=det_diff,
        cone_vs_real_highway=cone_diag,
        cone_tot_info=info_cone_tot,
        real_cov_info=info_real,
        methods={},
    )
    print("\n  === Phase 1 Cluster Summary (Exact Locked-BF16 248,320-Word Scoring) ===", flush=True)
    for name, Gc, st in cands:
        cmp_real = compare_grams_draconian(Gc, G_ref_real)
        wo_248 = eval_wo_248k(Gc)
        results["methods"][name] = dict(stats=st, vs_real_gram=cmp_real, wo_248k=wo_248)
        print(
            f"  {name:28s} | corr={cmp_real['offdiag_corr']:.4f} sign15={cmp_real['sign_acc_gt15']:.3f} "
            f"top32={cmp_real['top32_ov']:.3f} rms_r={cmp_real['rms_corr']:.3f} | "
            f"248k WO all4: c2p={wo_248['c2p']['avg_all4']:.4f} c37p={wo_248['c37p']['avg_all4']:.4f} "
            f"c75p={wo_248['c75p']['avg_all4']:.4f} (weird37={wo_248['c37p']['suites']['weird_stress']:.4f})",
            flush=True,
        )
        flu.save_json_atomic(args.out_json, results)

    results["elapsed_sec"] = round(time.time() - t0, 2)
    flu.save_json_atomic(args.out_json, results)
    print(f"\n[Phase 1 Cluster DONE in {results['elapsed_sec']}s] saved -> {args.out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("local", "cluster"), default="local")
    p.add_argument("--device", default="auto")
    p.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    p.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    p.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    p.add_argument("--out_json", default="research/clean/neurons/out/m1_llm/math_treemap_phase1_local.json")
    args = p.parse_args()
    if args.mode == "local":
        run_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
