#!/usr/bin/env python3
"""Stage 12A: Zero-Trivia Physics & Front-Door Isolated-Token Wiener Geometry (`zero_trivia_physics.py`).

100% ZERO training, ZERO SGD, ZERO human trivia word lists, ZERO exam/benchmark leakage.
Strict GEMINI.md Constitution & Mechanical Lens-Guard compliance:
  - Pure Network-Native geometric primitives on ONE unified computational manifold:
      1. Dimensionless Per-Child Intrinsic Gate Scale (`s_g = sqrt(g^T P_in g)`):
         Normalizes every Child's positive gate into dimensionless z-score units `z = g / s_g`
         before applying the natural SiLU mirror (`|z_min| = 1.2785`) and exact 5-point
         Gauss-Hermite Analytical Heat-Kernel smoothing — catching `8-sigma` extreme-tail
         spikes on low-norm Children that slip underneath a fixed global `1.28` ceiling!
      2. Front-Door Isolated-Token Wiener X-Ray (Context-OFF `T=1` vs. Context-ON):
         Passes isolated vocabulary tokens (`T=1`, cross-position Attention Bookmarks disabled
         -> zero relational reasoning possible!) through the frozen manifold and compares
         against coherent multi-token trajectories (`Context-ON`). Derives exact
         zero-hyperparameter Wiener contextual-excess filters at all three geometric scales:
           - Per-Child contextual Wiener gate `alpha_child[P, C] in [0, 1]`
           - Per-Parent contextual Wiener door weight `alpha_parent[P] in [0, 1]`
           - Fence-Free Continuous Vector Wiener Filter `W_wiener [D, D]` via generalized
             whitening of `P_ctx` against `P_static` (dissolves the 256-Parent walls!).
      3. Intrinsic Complexity & Cross-Parent Functional Rank Audit:
         Measures exact output `eff_rank`, `r50/r80/r90`, `W_lin` held-out `val R^2`, and
         `256x256` nonlinear functional Gram `func_parent_er` so we directly observe how much
         smaller the true zero-trivia reasoning manifold becomes.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from smooth_manifold_core import NATURAL_SILU_MIN_Z
from unified_direct_calculus_core import _GH5_NODES, _GH5_WEIGHTS


# ---------------------------------------------------------------------------
# 1. Dimensionless Per-Child Intrinsic Scale & Analytical Heat-Kernel Mirror
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_per_child_intrinsic_scales(
    gate_w: torch.Tensor,          # [..., C, D]
    up_w: torch.Tensor,            # [..., C, D]
    cov_in: torch.Tensor,          # [D, D] clean manifold reachability covariance E[x x^T]
    sigma_hk: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-Child intrinsic gate std `s_g` and analytical Heat-Kernel `(s_hk, c_gu)`.

    Returns:
      s_g  : sqrt(g^T cov_in g), clamped >= 1e-4  (dimensionless unit scale of each Child!)
      s_hk : sigma_hk * s_g                       (Heat-Kernel gate blur std)
      c_gu : sigma_hk^2 * (g^T cov_in u)          (exact Stein gate-up cross-covariance)
    """
    cov_f = 0.5 * (cov_in.float() + cov_in.float().T)
    gf = gate_w.float()
    uf = up_w.float()
    g_cov = torch.matmul(gf, cov_f)                              # [..., C, D]
    var_g = (g_cov * gf).sum(dim=-1).clamp_min(1e-8)             # [..., C]
    s_g = var_g.sqrt().clamp_min(1e-4).contiguous()
    sig = float(sigma_hk)
    if sig <= 0.0:
        z = torch.zeros_like(s_g)
        return s_g, z, z
    s_hk = (sig * s_g).contiguous()
    cov_gu = (g_cov * uf).sum(dim=-1)
    c_gu = ((sig * sig) * cov_gu).contiguous()
    return s_g, s_hk, c_gu


def _scalar_per_child_z_mirror_and_deriv(
    t: torch.Tensor,               # [N, C]
    s_g: torch.Tensor,             # [C] or [1, C]
    z_cap: float = NATURAL_SILU_MIN_Z,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dimensionless per-Child natural mirror: caps positive gate in units of `s_g`, leaves `t <= 0` exact!

    For t <= 0:  h(t) = t,  dh/dt = 1
    For t >  0:  h(t) = cap * tanh(t / cap),  dh/dt = 1 - tanh^2(t / cap),  where cap = z_cap * s_g.
    Returns `(SiLU(h(t)), d/dt SiLU(h(t)))` in fp32.
    """
    tf = t.float()
    cap = (float(z_cap) * s_g.float()).clamp_min(1e-4)
    if cap.dim() == 1:
        cap = cap.unsqueeze(0)
    pos = tf > 0.0
    th = torch.tanh(tf.clamp_min(0.0) / cap)
    h = torch.where(pos, cap * th, tf)
    dh = torch.where(pos, 1.0 - th * th, torch.ones_like(tf))
    sig = torch.sigmoid(h)
    psi = h * sig
    dpsi = sig * (1.0 + h * (1.0 - sig)) * dh
    return psi, dpsi


@torch.no_grad()
def apply_per_child_z_mirror_hk(
    gate: torch.Tensor,            # [N, C]
    up: torch.Tensor,              # [N, C]
    s_g: torch.Tensor,             # [C] or [1, C]
    s_hk: Optional[torch.Tensor] = None,
    c_gu: Optional[torch.Tensor] = None,
    z_cap: float = NATURAL_SILU_MIN_Z,
) -> torch.Tensor:
    """Exact 5-point Gauss-Hermite analytical Heat-Kernel over the dimensionless per-Child z-mirror.

    Zero Monte Carlo noise, exact Stein cross-covariance term `c_gu * E[psi'(g + s_hk * eps)]`.
    When `s_hk` is None or all-zero, reduces to exact deterministic per-Child z-mirror SwiGLU.
    """
    gf = gate.float()
    uf = up.float()
    if s_hk is None or float(s_hk.abs().max().item()) <= 1e-8:
        psi, _ = _scalar_per_child_z_mirror_and_deriv(gf, s_g, z_cap=z_cap)
        return (psi * uf).to(gate.dtype)

    sg_b = s_hk.float().unsqueeze(0) if s_hk.dim() == 1 else s_hk.float()
    cgu_b = (c_gu.float().unsqueeze(0) if c_gu.dim() == 1 else c_gu.float()) if c_gu is not None else None
    e_psi = torch.zeros_like(gf)
    e_dpsi = torch.zeros_like(gf) if cgu_b is not None else None
    for node, weight in zip(_GH5_NODES, _GH5_WEIGHTS):
        psi_k, dpsi_k = _scalar_per_child_z_mirror_and_deriv(gf + float(node) * sg_b, s_g, z_cap=z_cap)
        e_psi.add_(psi_k, alpha=float(weight))
        if e_dpsi is not None:
            e_dpsi.add_(dpsi_k, alpha=float(weight))
    out = e_psi * uf
    if e_dpsi is not None and cgu_b is not None:
        out = out + cgu_b * e_dpsi
    return out.to(gate.dtype)


# ---------------------------------------------------------------------------
# 2. Front-Door Isolated-Token Wiener X-Ray (Context-OFF T=1 vs. Context-ON)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrontDoorWienerOperator:
    """Zero-hyperparameter contextual-vs-static Wiener filters for one rung."""

    alpha_child: torch.Tensor          # [P, C] fp32 in [0, 1] contextual excess per Child
    alpha_parent: torch.Tensor         # [P] fp32 in [0, 1] contextual excess per Parent door
    w_wiener: torch.Tensor             # [D, D] fp32 fence-free continuous contextual Wiener map
    mean_child_alpha: float
    frac_child_static_dom: float       # fraction of Children with static_sq >= ctx_sq
    mean_parent_alpha: float
    vec_eff_rank_before: float
    vec_eff_rank_after: float
    vec_mean_gain: float


@torch.no_grad()
def build_front_door_wiener_operator(
    ctx_child_sq: torch.Tensor,        # [P, C] E[act_ctx^2] on coherent multi-token trajectories
    static_child_sq: torch.Tensor,     # [P, C] E[act_static^2] on isolated T=1 vocab/phrase tokens
    ctx_parent_mass: torch.Tensor,     # [P] mean routing weight on Context-ON trajectories
    static_parent_mass: torch.Tensor,  # [P] mean routing weight on isolated T=1 tokens
    cov_out_ctx: torch.Tensor,         # [D, D] E[y_ctx y_ctx^T]
    cov_out_static: torch.Tensor,      # [D, D] E[y_static y_static^T]
    static_scale: float = 1.0,
    min_alpha: float = 0.0,
    ridge_rel: float = 1e-4,
) -> FrontDoorWienerOperator:
    """Compute exact zero-threshold Wiener contextual filters separating Context-ON from Context-OFF `T=1`.

    Core physics:
      - An isolated `T=1` token (cross-position Attention Bookmarks disabled) can perform ZERO
        relational reasoning; any strong firing is pure static front-door memorization.
      - Per-Child Wiener gain:   alpha_c = max(E[a_ctx^2] - s * E[a_stat^2], 0) / (E[a_ctx^2] + eps)
      - Per-Parent Wiener gain:  alpha_p = max(m_ctx - s * m_stat, 0) / (m_ctx + eps)
      - Continuous Vector Wiener Matrix W [D, D]:
          Solve generalized eigenproblem P_ctx v = lam * (s * P_stat + reg * I) v.
          In the whitened basis, each direction with SNR lam gets exact Wiener gain
          g_i = max(1 - 1 / lam_i, min_alpha) in [min_alpha, 1].
          Transforms any routed vector y -> y @ W^T without any 256-Parent room fences!
    """
    sc = float(static_scale)
    eps = 1e-10

    cc = ctx_child_sq.float().clamp_min(0.0)
    cs = static_child_sq.float().clamp_min(0.0)
    alpha_c = ((cc - sc * cs).clamp_min(0.0) / (cc + eps)).clamp(float(min_alpha), 1.0)
    # Guard completely unvisited Children so we never zero-out unseen reasoning paths
    unseen_c = cc <= 1e-9
    alpha_c = torch.where(unseen_c, torch.ones_like(alpha_c), alpha_c)
    frac_stat_dom = float(((sc * cs >= cc) & (~unseen_c)).float().mean().item())

    pc = ctx_parent_mass.float().clamp_min(0.0)
    ps = static_parent_mass.float().clamp_min(0.0)
    alpha_p = ((pc - sc * ps).clamp_min(0.0) / (pc + eps)).clamp(float(min_alpha), 1.0)
    alpha_p = torch.where(pc <= 1e-9, torch.ones_like(alpha_p), alpha_p)

    # Continuous D x D Vector Wiener Filter via symmetric whitening of (sc * P_stat + reg I)
    p_ctx = 0.5 * (cov_out_ctx.double() + cov_out_ctx.double().T)
    p_stat = 0.5 * (cov_out_static.double() + cov_out_static.double().T)
    D = int(p_ctx.shape[0])
    tr_ctx = float(torch.trace(p_ctx).item())
    tr_stat = float(torch.trace(p_stat).item())
    reg = max(float(ridge_rel) * max(tr_ctx, tr_stat, 1e-6) / float(D), 1e-10)

    noise_mat = sc * p_stat + reg * torch.eye(D, dtype=torch.float64, device=p_ctx.device)
    evals_n, evecs_n = torch.linalg.eigh(noise_mat)
    evals_n = evals_n.clamp_min(reg)
    inv_sqrt_n = evecs_n @ torch.diag(evals_n.rsqrt()) @ evecs_n.T
    sqrt_n = evecs_n @ torch.diag(evals_n.sqrt()) @ evecs_n.T

    # Whitened total covariance: M = N^{-1/2} P_ctx N^{-1/2}
    m_mat = inv_sqrt_n @ p_ctx @ inv_sqrt_n
    m_mat = 0.5 * (m_mat + m_mat.T)
    lam, u_m = torch.linalg.eigh(m_mat)
    lam = lam.clamp_min(1e-12)
    gains = (1.0 - 1.0 / lam).clamp(float(min_alpha), 1.0)

    # Map back to original coordinates: W = N^{1/2} U diag(gains) U^T N^{-1/2}
    # Check: if P_ctx == N, lam == 1 -> gains == 0 -> W == 0.
    # If P_stat == 0 and P_ctx >> reg I, lam >> 1 -> gains -> 1 -> W -> I.
    w_wiener = (sqrt_n @ (u_m * gains.unsqueeze(0)) @ u_m.T @ inv_sqrt_n).float().contiguous()

    # Effective rank of P_ctx before vs after applying W_wiener
    er_before = compute_cov_effective_rank(p_ctx)
    p_after = w_wiener.double() @ p_ctx @ w_wiener.double().T
    er_after = compute_cov_effective_rank(p_after)

    return FrontDoorWienerOperator(
        alpha_child=alpha_c.contiguous(),
        alpha_parent=alpha_p.contiguous(),
        w_wiener=w_wiener,
        mean_child_alpha=round(float(alpha_c.mean().item()), 4),
        frac_child_static_dom=round(frac_stat_dom, 4),
        mean_parent_alpha=round(float(alpha_p.mean().item()), 4),
        vec_eff_rank_before=round(er_before, 2),
        vec_eff_rank_after=round(er_after, 2),
        vec_mean_gain=round(float(gains.mean().item()), 4),
    )


@torch.no_grad()
def compute_cov_effective_rank(cov: torch.Tensor) -> float:
    """Exact spectral entropy effective rank exp(H(p)) of a PSD covariance matrix."""
    c = 0.5 * (cov.double() + cov.double().T)
    ev = torch.linalg.eigvalsh(c).clamp_min(0.0)
    tot = float(ev.sum().item())
    if tot <= 1e-18:
        return 0.0
    p = ev / tot
    nz = p[p > 1e-18]
    h = float(-(nz * nz.log()).sum().item())
    return float(math.exp(h))


@torch.no_grad()
def compute_spectrum_ranks(y: torch.Tensor) -> Dict[str, float]:
    """Full-spectrum SVD effective rank and r50/r80/r90 of an activation matrix `[N, D]`."""
    yf = y.float()
    if yf.shape[0] < 2:
        return {"eff_rank": 0.0, "r50": 0.0, "r80": 0.0, "r90": 0.0, "rms": 0.0}
    cov = (yf.T @ yf) / float(yf.shape[0])
    cov = 0.5 * (cov + cov.T)
    ev = torch.linalg.eigvalsh(cov.double()).clamp_min(0.0).flip(0)
    tot = float(ev.sum().item())
    if tot <= 1e-18:
        return {"eff_rank": 0.0, "r50": 0.0, "r80": 0.0, "r90": 0.0, "rms": 0.0}
    p = ev / tot
    nz = p[p > 1e-18]
    er = float(math.exp(float(-(nz * nz.log()).sum().item())))
    cdf = torch.cumsum(p, dim=0)
    r50 = int((cdf < 0.50).sum().item()) + 1
    r80 = int((cdf < 0.80).sum().item()) + 1
    r90 = int((cdf < 0.90).sum().item()) + 1
    rms = float(math.sqrt(tot / float(yf.shape[1])))
    return {
        "eff_rank": round(er, 2),
        "r50": float(r50),
        "r80": float(r80),
        "r90": float(r90),
        "rms": round(rms, 5),
    }


@torch.no_grad()
def fit_closed_form_wlin_r2(
    x: torch.Tensor,               # [N, D]
    y: torch.Tensor,               # [N, D]
    val_frac: float = 0.2,
    ridge_rel: float = 1e-3,
) -> Tuple[torch.Tensor, float]:
    """Fit exact ridge-regularized linear operator `y ~= x @ W^T` and return `(W, heldout_val_R2)`."""
    N = int(x.shape[0])
    n_val = max(int(N * float(val_frac)), 1)
    n_tr = max(N - n_val, 1)
    x_tr, y_tr = x[:n_tr].double(), y[:n_tr].double()
    x_va, y_va = x[n_tr:].double(), y[n_tr:].double()

    D = int(x.shape[1])
    xtx = (x_tr.T @ x_tr) / float(n_tr)
    xty = (x_tr.T @ y_tr) / float(n_tr)
    reg = max(float(ridge_rel) * float(torch.trace(xtx).item()) / float(D), 1e-8)
    xtx_r = xtx + reg * torch.eye(D, dtype=torch.float64, device=x.device)
    w_t = torch.linalg.solve(xtx_r, xty)                          # [D, D]
    pred_va = x_va @ w_t
    mse = float((y_va - pred_va).pow(2).sum().item())
    var = float((y_va - y_va.mean(dim=0, keepdim=True)).pow(2).sum().item())
    r2 = 1.0 - mse / max(var, 1e-12)
    return w_t.T.float().contiguous(), round(float(r2), 4)


# ---------------------------------------------------------------------------
# 3. Local Deterministic Unit Smoke Test (0 GPU required)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # 1. Dimensionless Per-Child Z-Mirror catches 8-sigma spikes on quiet Children
    #    that slip completely underneath a global 1.28 cap!
    N, C, D = 512, 32, 24
    x = torch.randn(N, D)
    cov_in = (x.T @ x) / float(N)
    # Half quiet Children (norm ~ 0.12), half loud Children (norm ~ 1.5)
    gw = torch.randn(C, D)
    gw[:16] *= 0.12 / math.sqrt(D)
    gw[16:] *= 1.50 / math.sqrt(D)
    uw = torch.randn(C, D) * (0.5 / math.sqrt(D))

    s_g, s_hk, c_gu = compute_per_child_intrinsic_scales(gw, uw, cov_in, sigma_hk=0.50)
    # Inject an 8-sigma trivia spike at g = 1.0 on quiet Child 0 (s_g ~ 0.12 -> 8.3 sigma!)
    g_spike = torch.zeros(1, C)
    g_spike[0, 0] = 1.0
    u_ones = torch.ones(1, C)
    # Global 1.28 cap barely touches g=1.0 (1.28*tanh(1/1.28)=0.84 -> silu(0.84)=0.59)
    # Per-Child z-mirror caps at 1.28 * 0.12 = 0.154 -> silu(0.154)=0.083 (>7x suppression!)
    y_zmir = apply_per_child_z_mirror_hk(g_spike, u_ones, s_g)
    assert float(y_zmir[0, 0].item()) < 0.12, f"Quiet-Child 8-sigma spike was not crushed: {y_zmir[0,0].item()}"
    # Meanwhile, a normal 1-sigma reasoning activation on loud Child 20 stays close to exact SiLU
    g_norm = torch.zeros(1, C)
    g_norm[0, 20] = float(s_g[20].item())
    y_norm = apply_per_child_z_mirror_hk(g_norm, u_ones, s_g)
    y_raw = F.silu(g_norm) * u_ones
    assert float(y_norm[0, 20] / y_raw[0, 20]) > 0.65, "Normal 1-sigma activation over-suppressed"

    # 2. Analytical 5-pt Gauss-Hermite over per-Child z-mirror matches Monte Carlo (M=16384)
    g_test = x[:32] @ gw.T
    u_test = x[:32] @ uw.T
    y_ana = apply_per_child_z_mirror_hk(g_test, u_test, s_g, s_hk, c_gu)
    # Exact Monte Carlo draw from N(0, 0.5^2 * cov_in)
    ev_c, ec_c = torch.linalg.eigh(cov_in.double())
    chol_c = (ec_c @ torch.diag(ev_c.clamp_min(0.0).sqrt()) @ ec_c.T).float()
    mc_acc = torch.zeros_like(y_ana)
    M_mc = 4096
    for _ in range(M_mc):
        eps = (torch.randn(32, D) @ chol_c.T) * 0.50
        mc_acc += apply_per_child_z_mirror_hk((x[:32] + eps) @ gw.T, (x[:32] + eps) @ uw.T, s_g)
    y_mc = mc_acc / float(M_mc)
    rel_err = float((y_ana - y_mc).norm() / y_mc.norm().clamp_min(1e-8))
    assert rel_err < 0.03, f"Analytical z-mirror HK mismatch vs MC: {rel_err:.4f}"

    # 3. Front-Door Wiener Operator cleanly separates Static-Only vs Context-Only directions & Children
    P_syn = 16
    # First 8 Parents/Children are static-only (fire equally on T=1 and Context-ON);
    # Last 8 Parents/Children are pure relational reasoning (quiet on T=1, active on Context-ON).
    ctx_c = torch.ones(P_syn, C)
    stat_c = torch.zeros(P_syn, C)
    stat_c[:8, :] = 1.0
    ctx_p = torch.full((P_syn,), 1.0 / P_syn)
    stat_p = torch.zeros(P_syn)
    stat_p[:8] = 1.0 / P_syn

    # First 12 output dims = static encyclopedia subspace; last 12 dims = relational reasoning subspace
    cov_stat = torch.zeros(D, D)
    cov_stat[:12, :12] = torch.eye(12)
    cov_ctx = torch.eye(D)
    cov_ctx[12:, 12:] = 10.0 * torch.eye(12)  # strong contextual reasoning subspace

    wf = build_front_door_wiener_operator(ctx_c, stat_c, ctx_p, stat_p, cov_ctx, cov_stat)
    assert float(wf.alpha_child[:8].max().item()) < 1e-4, "Static Children not unplugged"
    assert float(wf.alpha_child[8:].min().item()) > 0.99, "Contextual Children damaged"
    assert float(wf.alpha_parent[:8].max().item()) < 1e-4, "Static Parents not unplugged"
    assert float(wf.alpha_parent[8:].min().item()) > 0.99, "Contextual Parents damaged"

    # Test vector Wiener filter on pure static vector vs pure reasoning vector
    v_stat = torch.zeros(1, D)
    v_stat[0, :12] = 1.0
    v_reas = torch.zeros(1, D)
    v_reas[0, 12:] = 1.0
    o_stat = v_stat @ wf.w_wiener.T
    o_reas = v_reas @ wf.w_wiener.T
    assert float(o_stat.norm() / v_stat.norm()) < 0.02, f"Static subspace leaked: {o_stat.norm()}"
    assert float(o_reas.norm() / v_reas.norm()) > 0.98, f"Reasoning subspace damaged: {o_reas.norm()}"

    # 4. Exact 0.0 bit-for-bit determinism
    wf2 = build_front_door_wiener_operator(ctx_c, stat_c, ctx_p, stat_p, cov_ctx, cov_stat)
    assert float((wf.w_wiener - wf2.w_wiener).abs().max().item()) == 0.0

    print(
        f"[zero_trivia_physics SMOKE PASS — 0 SGD!] "
        f"quiet_8sig={float(y_zmir[0,0].item()):.4f} | ana_vs_MC_rel={rel_err:.4f} | "
        f"wiener_stat_leak={float(o_stat.norm()/v_stat.norm()):.4f} | "
        f"wiener_reas_keep={float(o_reas.norm()/v_reas.norm()):.4f} | "
        f"er={wf.vec_eff_rank_before:.1f}->{wf.vec_eff_rank_after:.1f}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
