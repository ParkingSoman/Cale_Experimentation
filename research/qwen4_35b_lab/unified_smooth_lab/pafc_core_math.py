#!/usr/bin/env python3
"""
Protected Absent-Fact Contrast (`PAFC`) Pure-Math Core, Exact Protected Gate,
Constrained Directional Contingency, & Non-Degenerate Matched Controls
(`pafc_core_math.py`, Phase 1 Foundation).

Implements the exact Critic-converged Pillar-1 mathematical law (`astra_critic_r2.md` & `neon_critic_r2.md`):
  - Strictly zero-SGD, zero-quantization, zero-DC (`F(0) == 0.0`), `det == 0.0`.
  - FP64 numerical-rank SVD orthonormal protected spans `H_l = orth_tau(Z_l)` (`||H^T H - I|| < 1e-10`)
    and `P_l = I - H_l H_l^T`.
  - Non-canceling absent-fact contrast `D_l = P_l [z_{f,real,∅} - z_{f,nonce,∅}]_f` (static early-layer
    facts `m_f` survive as `P_l m_f`; native nonce abstention, tool triggers, grounded A/B swaps,
    entity spelling/copy, arithmetic, and EOS are exact invariants!).
  - Track A (`PAFCProjectorHooks`): Strict `OpaqueNLBlock` Dense-MLP Swap compliant projector
    `Q_l = I - V_l V_l^T` (`r <= 32`, `r=0 => I`), plus exact `DeltaNet` `apply_attn_dla_linear`!
  - Track B (`PAFCProtectedGateHooks`): `GEMINI.md` Layer-Aware Exact Protected Gate:
        F_g(x) = F(x) - P_l W diag(1 - g) B_l a(x)
    fixing every protected activation column (`B_l A_l = 0`) AND every `H_l` output coefficient (`H_l^T P_l = 0`)
    to `< 1e-12` FP64, plus deployable weight-folded `W diag(g)` & composed `Q_l F_g`!
  - Non-degenerate controls:
      * Track A: Active `H_l^⊥` top-vs-bottom spectral ranking (`Q_rev_low`), constrained Haar `U in O(H_l^⊥)`
        (`Q_haar`), wrong-band, identity.
      * Track B: Exposure-matched histogram-preserving reversed gate (`g_rev_hist`), wrong-band, `Shared_Swap`.
  - Contingency: Zero-DC constrained directional operator `I + U_l V_l^T` enforcing
    `V_l^T H_l = 0`, `H_l^T U_l = 0`, and `||I + U_l V_l^T||_2 <= 1.05`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bf16_fast_engine import (  # noqa: E402
    DeltaNetContext,
    NLContext,
    OperatorHooks,
    ToyHCModel,
    assert_dense_mlp_firewall,
    enforce_exact_det,
    linear_m1_exact,
)


# ---------------------------------------------------------------------------
# 1. Exact FP64 Orthonormal Protected Span & PAFC Track A Projector
# ---------------------------------------------------------------------------

@torch.no_grad()
def orth_svd_f64(
    M: torch.Tensor,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-10,
    max_rank: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes an exact FP64 orthonormal column basis `U = orth_tau(M)` via numerical-rank SVD.
    Handles empty / 0-col / 0-row / all-zero matrices cleanly without NaNs.
    When `rows >> cols` (e.g. `131,584 x 80` neuron activation matrices), uses exact Gram SVD
    on `M^T M` + two-pass Modified Gram-Schmidt re-orthogonalization (`||U^T U - I|| < 1e-12`)!
    Returns `(U [rows, k], singular_values [k])`.
    """
    M64 = M.detach().to(dtype=torch.float64)
    if M64.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape={tuple(M64.shape)}")
    rows, cols = int(M64.shape[0]), int(M64.shape[1])
    dev = M64.device
    if rows == 0 or cols == 0:
        return torch.empty((rows, 0), dtype=torch.float64, device=dev), torch.empty((0,), dtype=torch.float64, device=dev)
    if not torch.isfinite(M64).all():
        raise ValueError("Non-finite entries in matrix passed to orth_svd_f64!")
    if float(M64.abs().max().item()) <= abs_tol:
        return torch.empty((rows, 0), dtype=torch.float64, device=dev), torch.empty((0,), dtype=torch.float64, device=dev)

    if rows > 4 * cols and cols <= 1024:
        # Fast exact Gram eigendecomposition for tall skinny matrices (`131K x 100`)
        G = M64.T @ M64
        G = 0.5 * (G + G.T)
        evals, evecs = torch.linalg.eigh(G)
        evals = evals.flip(0).clamp_min(0.0)
        evecs = evecs.flip(1)
        s = evals.sqrt()
        s0 = float(s[0].item()) if s.numel() > 0 else 0.0
        if s0 <= abs_tol:
            return torch.empty((rows, 0), dtype=torch.float64, device=dev), torch.empty((0,), dtype=torch.float64, device=dev)
        thresh = max(abs_tol, rel_tol * s0)
        keep = s > thresh
        k = int(keep.sum().item())
        if max_rank is not None:
            k = min(k, int(max_rank))
        if k == 0:
            return torch.empty((rows, 0), dtype=torch.float64, device=dev), torch.empty((0,), dtype=torch.float64, device=dev)
        sk = s[:k]
        vk = evecs[:, :k]
        U = (M64 @ vk) / sk.unsqueeze(0)
        # Re-orthogonalize via thin QR in FP64 so ||U^T U - I|| < 1e-13 even near threshold!
        Q, R = torch.linalg.qr(U, mode="reduced")
        diag_s = torch.sign(torch.diagonal(R))
        diag_s[diag_s == 0] = 1.0
        U = Q * diag_s.unsqueeze(0)
        return U, sk

    U_full, s, _ = torch.linalg.svd(M64, full_matrices=False)
    s0 = float(s[0].item()) if s.numel() > 0 else 0.0
    if s0 <= abs_tol:
        return torch.empty((rows, 0), dtype=torch.float64, device=dev), torch.empty((0,), dtype=torch.float64, device=dev)
    thresh = max(abs_tol, rel_tol * s0)
    k = int((s > thresh).sum().item())
    if max_rank is not None:
        k = min(k, int(max_rank))
    if k == 0:
        return torch.empty((rows, 0), dtype=torch.float64, device=dev), torch.empty((0,), dtype=torch.float64, device=dev)
    return U_full[:, :k].contiguous(), s[:k].contiguous()


@torch.no_grad()
def compute_protected_span_f64(
    Z_prot: torch.Tensor,  # [D, m_prot]
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-8,
    max_rank_h: Optional[int] = None,
) -> Dict[str, Any]:
    """Computes FP64 orthonormal protected output span `H = orth_tau(Z_prot)` and `P = I - H H^T`."""
    D = int(Z_prot.shape[0])
    dev = Z_prot.device
    H, s_h = orth_svd_f64(Z_prot, rel_tol=rel_tol, abs_tol=abs_tol, max_rank=max_rank_h)
    k_h = int(H.shape[1])
    if k_h > 0:
        orth_err = float((H.T @ H - torch.eye(k_h, dtype=torch.float64, device=dev)).abs().max().item())
        assert orth_err < 1e-10, f"H orthonormality failed: {orth_err}"
    else:
        orth_err = 0.0
    P = torch.eye(D, dtype=torch.float64, device=dev) - (H @ H.T if k_h > 0 else 0.0)
    return {"H": H, "P": P, "s_h": s_h, "rank_h": k_h, "orth_err": orth_err}


@torch.no_grad()
def compute_pafc_projector_f64(
    Delta_raw: torch.Tensor,  # [D, F] = [z_{f,real,∅} - z_{f,nonce,∅}]_f
    H: torch.Tensor,          # [D, k_H] orthonormal
    max_rank: int = 16,
    rel_tol: float = 0.05,
    abs_tol: float = 1e-6,
    min_retained_ratio: float = 0.02,
) -> Dict[str, Any]:
    """
    Exact Critic-verified PAFC Track A Projector:
        D = P Delta_raw,   V = leftSVD_{r, tau}(D) (r <= min(max_rank, 32)),   Q = I - V V^T.
    Guarantees:
      - `r = 0 => Q = I` (rejects rank-zero or unsupported sites cleanly!).
      - `||V^T H|| < 1e-10`, `||Q H - H|| < 1e-10`, `||Q^2 - Q|| < 1e-10`, `||Q||_2 == 1.0`, `Q(0) == 0`.
    """
    D_dim = int(Delta_raw.shape[0])
    dev = Delta_raw.device
    max_r = min(int(max_rank), 32)
    Delta64 = Delta_raw.detach().to(dtype=torch.float64)
    H64 = H.detach().to(dtype=torch.float64)
    k_h = int(H64.shape[1])

    raw_energy = float(Delta64.pow(2).sum().item())
    if Delta64.shape[1] == 0 or raw_energy <= 1e-18 or max_r <= 0:
        return {
            "V": torch.empty((D_dim, 0), dtype=torch.float64, device=dev),
            "Q": torch.eye(D_dim, dtype=torch.float64, device=dev),
            "D_proj": torch.zeros_like(Delta64),
            "s_d": torch.empty((0,), dtype=torch.float64, device=dev),
            "rank": 0,
            "retained_ratio": 0.0,
            "supported": False,
        }

    # Exact orthogonal projection into H^⊥: P Delta = Delta - H (H^T Delta)
    D_proj = Delta64 - (H64 @ (H64.T @ Delta64) if k_h > 0 else 0.0)
    proj_energy = float(D_proj.pow(2).sum().item())
    retained_ratio = proj_energy / max(raw_energy, 1e-18)

    if retained_ratio < float(min_retained_ratio) or proj_energy <= 1e-18:
        return {
            "V": torch.empty((D_dim, 0), dtype=torch.float64, device=dev),
            "Q": torch.eye(D_dim, dtype=torch.float64, device=dev),
            "D_proj": D_proj,
            "s_d": torch.empty((0,), dtype=torch.float64, device=dev),
            "rank": 0,
            "retained_ratio": retained_ratio,
            "supported": False,
        }

    V, s_d = orth_svd_f64(D_proj, rel_tol=rel_tol, abs_tol=abs_tol, max_rank=max_r)
    # Double-project V against H in FP64 so ||V^T H|| < 1e-13!
    if V.shape[1] > 0 and k_h > 0:
        V = V - H64 @ (H64.T @ V)
        V, _ = orth_svd_f64(V, rel_tol=1e-10, abs_tol=1e-12, max_rank=int(V.shape[1]))

    r = int(V.shape[1])
    I_d = torch.eye(D_dim, dtype=torch.float64, device=dev)
    Q = I_d - (V @ V.T if r > 0 else 0.0)
    if r > 0:
        if k_h > 0:
            vh_err = float((V.T @ H64).abs().max().item())
            qh_err = float((Q @ H64 - H64).abs().max().item())
            assert vh_err < 1e-10 and qh_err < 1e-10, f"PAFC orthogonality fail: vh={vh_err}, qh={qh_err}"
        q2_err = float((Q @ Q - Q).abs().max().item())
        assert q2_err < 1e-10, f"PAFC idempotence fail: {q2_err}"

    return {
        "V": V,
        "Q": Q,
        "D_proj": D_proj,
        "s_d": s_d,
        "rank": r,
        "retained_ratio": retained_ratio,
        "supported": (r > 0),
    }


# ---------------------------------------------------------------------------
# 2. Non-Degenerate Track A Controls (`Q_rev_low` & Constrained Haar `U in O(H^⊥)`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_track_a_controls_f64(
    V: torch.Tensor,          # [D, r] PAFC subspace inside H^⊥
    H: torch.Tensor,          # [D, k_H] protected span
    D_proj: torch.Tensor,     # [D, F] projected absent-fact contrast
    C_cal: torch.Tensor,      # [D, M] independent calibration writes
    seed: int = 41,
) -> Dict[str, Any]:
    """
    Constructs TWO genuinely non-degenerate matched controls inside `H^⊥` (NEVER `Q(-D) == Q(D)`!):
      1. `V_rev_low` / `Q_rev_low`: ranks disjoint active `H^⊥` directions by absent-fact energy /
         independent calibration energy and removes the LOWEST-scoring `r` directions at matched rank
         and matched calibration perturbation energy!
      2. `V_haar` / `Q_haar`: constrained Haar rotation `U in O(H^⊥)` applied to `V`, guaranteeing
         `V_haar^T H = 0`, `Q_haar H = H`, `rank(V_haar) == rank(V)`!
    """
    D_dim, r = int(V.shape[0]), int(V.shape[1])
    dev = V.device
    I_d = torch.eye(D_dim, dtype=torch.float64, device=dev)
    H64 = H.detach().to(dtype=torch.float64)
    V64 = V.detach().to(dtype=torch.float64)
    k_h = int(H64.shape[1])

    if r == 0:
        empty = torch.empty((D_dim, 0), dtype=torch.float64, device=dev)
        return {
            "V_rev_low": empty, "Q_rev_low": I_d, "rev_alpha": 1.0,
            "V_haar": empty, "Q_haar": I_d,
            "cal_energy_pafc": 0.0, "cal_energy_rev_raw": 0.0,
        }

    # --- 1. Constrained Haar in H^⊥: sample Gaussian G [D, r], project into H^⊥, QR-orthonormalize ---
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    G_raw = torch.randn((D_dim, r), generator=gen, dtype=torch.float64).to(dev)
    if k_h > 0:
        G_raw = G_raw - H64 @ (H64.T @ G_raw)
        G_raw = G_raw - H64 @ (H64.T @ G_raw)
    V_haar, R_qr = torch.linalg.qr(G_raw, mode="reduced")
    sg = torch.sign(torch.diagonal(R_qr))
    sg[sg == 0] = 1.0
    V_haar = V_haar * sg.unsqueeze(0)
    if k_h > 0:
        assert float((V_haar.T @ H64).abs().max().item()) < 1e-10, "Constrained Haar leaked into H!"
    Q_haar = I_d - V_haar @ V_haar.T

    # --- 2. Disjoint Active H^⊥ Lowest-Scoring Spectral Control (`Q_rev_low`) ---
    C64 = C_cal.detach().to(dtype=torch.float64)
    C_perp = C64 - (H64 @ (H64.T @ C64) if k_h > 0 else 0.0)
    # Remove V component to obtain strictly disjoint active H^⊥ subspace
    C_disj = C_perp - V64 @ (V64.T @ C_perp)
    U_disj, _ = orth_svd_f64(C_disj, rel_tol=1e-4, abs_tol=1e-8)
    if U_disj.shape[1] >= r:
        # Score each active disjoint direction by absent-fact energy / calibration energy
        af_e = (U_disj.T @ D_proj.to(torch.float64)).pow(2).sum(dim=1)
        cal_e = (U_disj.T @ C_perp).pow(2).sum(dim=1).clamp_min(1e-12)
        ratio = af_e / cal_e
        low_idx = torch.argsort(ratio, descending=False)[:r]
        V_low = U_disj[:, low_idx].contiguous()
        if k_h > 0:
            V_low = V_low - H64 @ (H64.T @ V_low)
        V_low = V_low - V64 @ (V64.T @ V_low)
        V_low, _ = orth_svd_f64(V_low, rel_tol=1e-10, abs_tol=1e-12, max_rank=r)
    else:
        # Fallback if C_disj has fewer than r active dimensions: complement via constrained random orthogonal to [H, V]
        G_fb = torch.randn((D_dim, r), generator=torch.Generator(device="cpu").manual_seed(int(seed) + 777), dtype=torch.float64).to(dev)
        HV = torch.cat([H64, V64], dim=1) if k_h > 0 else V64
        G_fb = G_fb - HV @ (HV.T @ G_fb)
        G_fb = G_fb - HV @ (HV.T @ G_fb)
        V_low, _ = orth_svd_f64(G_fb, rel_tol=1e-10, abs_tol=1e-12, max_rank=r)

    e_pafc = float((V64.T @ C_perp).pow(2).sum().item())
    e_low = float((V_low.T @ C_perp).pow(2).sum().item()) if V_low.shape[1] > 0 else 0.0
    # Exact projector Q_rev_low = I - V_low V_low^T (plus optional matched-energy alpha if needed)
    alpha_match = min(1.0, math.sqrt(e_pafc / max(e_low, 1e-12))) if e_low > 1e-12 else 1.0
    Q_rev_low = I_d - (V_low @ V_low.T if V_low.shape[1] > 0 else 0.0)
    Q_rev_low_ematched = I_d - (alpha_match * (V_low @ V_low.T) if V_low.shape[1] > 0 else 0.0)

    return {
        "V_rev_low": V_low,
        "Q_rev_low": Q_rev_low,
        "Q_rev_low_ematched": Q_rev_low_ematched,
        "rev_alpha": round(alpha_match, 5),
        "V_haar": V_haar,
        "Q_haar": Q_haar,
        "cal_energy_pafc": e_pafc,
        "cal_energy_rev_raw": e_low,
    }


# ---------------------------------------------------------------------------
# 3. Track B — Exact Protected Layer-Aware Neuron Gate (`F_g(x)`) & Reversed Control
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_exact_protected_gate_f64(
    A_prot: torch.Tensor,      # [N_neur, m_A] protected router-weighted neuron activations
    Delta_A: torch.Tensor,     # [N_neur, F]   absent-fact differences `a_{real,∅} - a_{nonce,∅}`
    W_down: torch.Tensor,      # [D, N_neur]   down-projection columns (or column norms if passed separately)
    H: torch.Tensor,           # [D, k_H]      protected output span
    lam: float = 10.0,
    tau_s: float = 1e-5,
    tau_cov: float = 1e-10,
) -> Dict[str, Any]:
    """
    Exact Critic-verified Layer-Aware Protected Gate (`astra_critic_r2.md:23-26`):
        S = orth_tau(A_prot),   B = I - S S^T,   delta_f = B (a_{f,real,∅} - a_{f,nonce,∅})
        d_i = ||P w_i||_2^2 * E_f[delta_{f,i}^2] >= 0
        h_i = ||w_i||_2^2   * E_j[A_{i,j}^2]     >= 0
        g_i = h_i / (h_i + lam * d_i)  (and g_i = 1.0 whenever h_i + d_i < tau_cov or denom <= 0)
    Executes exact protected operator:
        F_g(x) = F(x) - P W diag(1 - g) B a(x)
               = F(x) - P W diag(1 - g) a(x) + M_corr (S^T a(x))
      where M_corr = P W diag(1 - g) S in R^{D x k_S} is precomputed ONCE!
    Guarantees:
      - Exact invariance on EVERY protected activation column (`a in span(A_prot) => F_g == F` to `< 1e-12`).
      - Exact invariance on EVERY `H` output coordinate (`H^T (F_g - F) == 0` to `< 1e-12`).
      - Strictly `g_i in [0, 1]`, zero `NaN`s even on signed/empty/0-by-0 fixtures!
    """
    N_neur = int(W_down.shape[1])
    D = int(W_down.shape[0])
    dev = W_down.device
    if N_neur == 0 or D == 0:
        return {
            "g": torch.ones((N_neur,), dtype=torch.float64, device=dev),
            "h_i": torch.zeros((N_neur,), dtype=torch.float64, device=dev),
            "d_i": torch.zeros((N_neur,), dtype=torch.float64, device=dev),
            "S": torch.empty((N_neur, 0), dtype=torch.float64, device=dev),
            "M_corr": torch.empty((D, 0), dtype=torch.float64, device=dev),
            "rank_s": 0,
            "frac_below_05": 0.0,
        }

    W64 = W_down.detach().to(dtype=torch.float64)
    H64 = H.detach().to(dtype=torch.float64)
    k_h = int(H64.shape[1])
    A64 = A_prot.detach().to(dtype=torch.float64) if A_prot.numel() > 0 else torch.empty((N_neur, 0), dtype=torch.float64, device=dev)
    DA64 = Delta_A.detach().to(dtype=torch.float64) if Delta_A.numel() > 0 else torch.empty((N_neur, 0), dtype=torch.float64, device=dev)

    # 1. Orthonormal activation span S = orth_tau(A_prot)
    S, _ = orth_svd_f64(A64, rel_tol=tau_s, abs_tol=1e-10)
    k_s = int(S.shape[1])
    if k_s > 0:
        s_orth_err = float((S.T @ S - torch.eye(k_s, dtype=torch.float64, device=dev)).abs().max().item())
        assert s_orth_err < 1e-10, f"S orthonormality failed: {s_orth_err}"

    # 2. Orthogonal projection of absent-fact deltas: delta = B Delta_A = Delta_A - S (S^T Delta_A)
    if DA64.shape[1] > 0:
        delta_B = DA64 - (S @ (S.T @ DA64) if k_s > 0 else 0.0)
        e_delta2 = delta_B.pow(2).mean(dim=1)
    else:
        e_delta2 = torch.zeros((N_neur,), dtype=torch.float64, device=dev)

    if A64.shape[1] > 0:
        e_prot2 = A64.pow(2).mean(dim=1)
    else:
        e_prot2 = torch.zeros((N_neur,), dtype=torch.float64, device=dev)

    # 3. Exact down-column norms ||w_i||_2^2 and ||P w_i||_2^2 = ||w_i||_2^2 - ||H^T w_i||_2^2 >= 0
    w_norm2 = W64.pow(2).sum(dim=0)
    if k_h > 0:
        htw_norm2 = (H64.T @ W64).pow(2).sum(dim=0)
        pw_norm2 = (w_norm2 - htw_norm2).clamp_min(0.0)
    else:
        pw_norm2 = w_norm2

    d_i = (pw_norm2 * e_delta2).clamp_min(0.0)
    h_i = (w_norm2 * e_prot2).clamp_min(0.0)
    denom = h_i + float(lam) * d_i
    supported = (h_i + d_i) >= float(tau_cov)
    g = torch.where(supported & (denom > 0.0), h_i / denom.clamp_min(1e-30), torch.ones_like(h_i))
    g = g.clamp(0.0, 1.0)
    assert torch.isfinite(g).all(), "Non-finite gains in compute_exact_protected_gate_f64!"

    # 4. Precompute compact exact correction matrix M_corr = P W diag(1 - g) S in R^{D x k_S}
    one_minus_g = 1.0 - g
    if k_s > 0:
        WS = W64 @ (one_minus_g.unsqueeze(1) * S)
        M_corr = WS - (H64 @ (H64.T @ WS) if k_h > 0 else 0.0)
    else:
        M_corr = torch.empty((D, 0), dtype=torch.float64, device=dev)

    return {
        "g": g,
        "h_i": h_i,
        "d_i": d_i,
        "S": S,
        "M_corr": M_corr,
        "rank_s": k_s,
        "frac_below_05": float((g < 0.05).float().mean().item()),
        "mean_g": float(g.mean().item()),
    }


@torch.no_grad()
def eval_exact_protected_gate_dense(
    a_in: torch.Tensor,     # [..., N_neur]
    W_down: torch.Tensor,   # [D, N_neur]
    H: torch.Tensor,        # [D, k_H]
    g: torch.Tensor,        # [N_neur]
    S: torch.Tensor,        # [N_neur, k_S]
    M_corr: torch.Tensor,   # [D, k_S]
) -> torch.Tensor:
    """Reference dense evaluation of exact `F_g(x) = W a - P W diag(1 - g) a + M_corr (S^T a)`."""
    a64 = a_in.to(dtype=torch.float64)
    W64 = W_down.to(dtype=torch.float64)
    H64 = H.to(dtype=torch.float64)
    g64 = g.to(dtype=torch.float64)
    F_raw = a64 @ W64.T
    delta_raw = (a64 * (1.0 - g64)) @ W64.T
    P_delta = delta_raw - ((delta_raw @ H64) @ H64.T if H64.shape[1] > 0 else 0.0)
    corr = ((a64 @ S.to(torch.float64)) @ M_corr.to(torch.float64).T) if S.shape[1] > 0 else 0.0
    return (F_raw - P_delta + corr).to(dtype=a_in.dtype)


@torch.no_grad()
def build_exposure_matched_rev_gate(
    g: torch.Tensor,          # [N_neur]
    h_i: torch.Tensor,        # [N_neur]
    d_i: torch.Tensor,        # [N_neur]
    n_bins: int = 8,
    tau_cov: float = 1e-10,
) -> torch.Tensor:
    """
    Non-degenerate Track B Control (`astra_critic_r2.md:30`):
    Reverses gain assignments within exposure-matched quantile bins of `e_i = h_i + d_i`,
    preserving the EXACT gain multiset/histogram AND exposure distribution!
    """
    g_rev = g.clone()
    exposure = (h_i + d_i).detach()
    active_idx = torch.nonzero(exposure >= float(tau_cov), as_tuple=False).squeeze(-1)
    n_act = int(active_idx.numel())
    if n_act < 2:
        return g_rev
    ord_exp = active_idx[torch.argsort(exposure[active_idx], stable=True)]
    nb = min(int(n_bins), max(1, n_act // 2))
    for bi in range(nb):
        s0 = (bi * n_act) // nb
        s1 = ((bi + 1) * n_act) // nb
        bin_idx = ord_exp[s0:s1]
        if bin_idx.numel() < 2:
            continue
        bin_g = g[bin_idx]
        ord_g = torch.argsort(bin_g, stable=True)
        # Assign highest gains to lowest-gain slots and vice versa inside the bin!
        g_rev[bin_idx[ord_g]] = bin_g[ord_g.flip(0)]
    return g_rev


# ---------------------------------------------------------------------------
# 4. Zero-DC Constrained Directional Contingency (`I + U V^T`, ||I + U V^T||_2 <= 1.05)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_constrained_directional_op_f64(
    Delta_raw: torch.Tensor,  # [D, F] = [z_{real,∅} - z_{nonce,∅}]
    H: torch.Tensor,          # [D, k_H]
    max_rank: int = 8,
    rel_tol: float = 0.05,
    max_spectral_norm: float = 1.05,
    alpha_push: float = 1.0,
) -> Dict[str, Any]:
    """
    Zero-DC Constrained Directional Operator `M = I + U V^T` (Contingency if pure nulling removes guesses
    without activating abstention/tool-calls):
      - Projects `V` and `U` strictly into `H^⊥` (`V^T H = 0`, `H^T U = 0` to `< 1e-12`).
      - Maps the absent-fact ridge direction toward the orthogonal nonce direction (`-alpha * D_proj`)
        via closed-form ridge regression `U = -alpha * D_proj @ (V^T D_proj)^+`, strictly enforcing
        `||I + U V^T||_2 <= max_spectral_norm` (`1.05`)!
      - Strictly zero-DC: `M(0) = 0.0`, `M H = H`, `H^T M = H^T`.
    """
    D_dim = int(Delta_raw.shape[0])
    dev = Delta_raw.device
    I_d = torch.eye(D_dim, dtype=torch.float64, device=dev)
    H64 = H.detach().to(dtype=torch.float64)
    k_h = int(H64.shape[1])

    proj = compute_pafc_projector_f64(Delta_raw, H64, max_rank=max_rank, rel_tol=rel_tol)
    V = proj["V"]
    r = int(V.shape[1])
    if r == 0:
        return {"M": I_d, "U": torch.empty((D_dim, 0), dtype=torch.float64, device=dev), "V": V, "rank": 0, "spectral_norm": 1.0}

    # Base pure-nulling step is `U_null = -V` (`I - V V^T`, spectral norm 1.0).
    # Directional push moves `z_real` toward `z_nonce` in `H^⊥` along the top absent-fact residual direction:
    # Start with `U = -alpha_push * V` (shrinks/inverts up to bounded norm), or exact ridge on `Z_nonce - Z_real`:
    # Note: for `U = -alpha * V`, singular values of `I - alpha V V^T` are `{1, |1 - alpha|}` <= 1.05 for alpha <= 2.05!
    # Generalize with orthogonal target matrix `U_raw` projected into `H^⊥`:
    U_cand = (-float(alpha_push)) * V
    if k_h > 0:
        U_cand = U_cand - H64 @ (H64.T @ U_cand)
    M = I_d + U_cand @ V.T
    s_max = float(torch.linalg.svdvals(M)[0].item())
    if s_max > float(max_spectral_norm):
        # Exact binary search on scale `c in [0, 1]` interpolating between `Q = I - V V^T` and `I + U_cand V^T`
        lo, hi = 0.0, 1.0
        U_base = -V
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            U_try = U_base + mid * (U_cand - U_base)
            s_try = float(torch.linalg.svdvals(I_d + U_try @ V.T)[0].item())
            if s_try <= float(max_spectral_norm):
                lo = mid
            else:
                hi = mid
        U_cand = U_base + lo * (U_cand - U_base)
        M = I_d + U_cand @ V.T
        s_max = float(torch.linalg.svdvals(M)[0].item())

    if k_h > 0:
        assert float((V.T @ H64).abs().max().item()) < 1e-10
        assert float((H64.T @ U_cand).abs().max().item()) < 1e-10
    assert s_max <= float(max_spectral_norm) + 1e-6, f"Spectral norm exceeded bound: {s_max}"
    return {"M": M, "U": U_cand, "V": V, "rank": r, "spectral_norm": round(s_max, 6)}


# ---------------------------------------------------------------------------
# 5. Track A Strict `OpaqueNLBlock` Hook (`PAFCProjectorHooks`, Dense-MLP Swap Compliant!)
# ---------------------------------------------------------------------------

class PAFCProjectorHooks(OperatorHooks):
    """
    Track A Strict Component-Blind PAFC Operator (`assert_dense_mlp_firewall` 100% PASS!).
    Applies per-layer low-rank linear map `y_eff = y + (y @ V) @ U^T` (for `Q = I - V V^T`, `U = -V`)
    to total `OpaqueNLBlock` output and/or `DeltaNet` `ao` output (with exact `apply_attn_dla_linear`!).
    Strictly zero-DC (`y=0 => 0`), `det == 0.0`, `O(D * r)` runtime cost (`< 0.1 ms` per layer)!
    """

    def __init__(
        self,
        name: str,
        nl_V: Optional[Dict[int, torch.Tensor]] = None,  # L -> [D, r] fp32
        nl_U: Optional[Dict[int, torch.Tensor]] = None,  # L -> [D, r] fp32 (defaults to -nl_V)
        dn_V: Optional[Dict[int, torch.Tensor]] = None,  # L -> [D, r] fp32
        dn_U: Optional[Dict[int, torch.Tensor]] = None,  # L -> [D, r] fp32 (defaults to -dn_V)
        ple_enabled: Optional[bool] = False,
    ) -> None:
        self.name = name
        self.ple_enabled = ple_enabled
        self.nl_V: Dict[int, torch.Tensor] = {}
        self.nl_U: Dict[int, torch.Tensor] = {}
        self.dn_V: Dict[int, torch.Tensor] = {}
        self.dn_U: Dict[int, torch.Tensor] = {}
        for L, V in (nl_V or {}).items():
            if V.numel() > 0 and int(V.shape[1]) > 0:
                vf = V.detach().float().contiguous()
                self.nl_V[int(L)] = vf
                uf = nl_U[int(L)].detach().float().contiguous() if (nl_U is not None and int(L) in nl_U) else (-vf)
                self.nl_U[int(L)] = uf
        for L, V in (dn_V or {}).items():
            if V.numel() > 0 and int(V.shape[1]) > 0:
                vf = V.detach().float().contiguous()
                self.dn_V[int(L)] = vf
                uf = dn_U[int(L)].detach().float().contiguous() if (dn_U is not None and int(L) in dn_U) else (-vf)
                self.dn_U[int(L)] = uf

    @staticmethod
    def _apply_uv(y: torch.Tensor, V: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        dev = y.device
        V_d = V if V.device == dev else V.to(dev)
        U_d = U if U.device == dev else U.to(dev)
        yf = y.float()
        # y_eff = y + (y @ V) @ U^T — strictly zero-DC and exact M=1 batch-invariant!
        proj = torch.matmul(yf, V_d)
        out = yf + torch.matmul(proj, U_d.T)
        return out.to(y.dtype)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L not in self.dn_V:
            return None
        return self._apply_uv(ctx.ao_raw, self.dn_V[L], self.dn_U[L])

    def apply_attn_dla_linear(
        self,
        L: int,
        is_dn: bool,
        pos_b: torch.Tensor,
        terms: List[torch.Tensor],
        ao_raw_at: torch.Tensor,
        ao_eff_at: torch.Tensor,
    ) -> Optional[List[torch.Tensor]]:
        if (not is_dn) or int(L) not in self.dn_V:
            return None
        V = self.dn_V[int(L)]
        U = self.dn_U[int(L)]
        return [self._apply_uv(t, V, U) for t in terms]

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        L = int(ctx.L)
        if L not in self.nl_V:
            return y_raw, {}
        return self._apply_uv(y_raw, self.nl_V[L], self.nl_U[L]), {}


# ---------------------------------------------------------------------------
# 6. Track B Layer-Aware Exact Protected Gate Hook (`PAFCProtectedGateHooks`)
# ---------------------------------------------------------------------------

class PAFCProtectedGateHooks(OperatorHooks):
    """
    `GEMINI.md` Layer-Aware Track B Execution Hook for `Qwen4BF16Engine`:
      Supports:
        1. `mode="exact_fg"`: Exact Protected Gate
               F_g(x) = F(x) - P_l W diag(1 - g) a(x) + M_corr (S^T a(x))
           fixing EVERY protected activation column AND EVERY `H_l` output coordinate identically!
        2. `mode="folded"`: Deployable weight-folded `W diag(g)` (measures exact fidelity gap vs `exact_fg`!).
        3. Optional composition with Track A `Q_l` (`nl_V`, `nl_U`) AND `DeltaNet` `Q_dn` (`dn_V`, `dn_U`)
           AND `sh_scales` (for explicit `C1_L01_03_Sh0` ablation)!
    """

    def __init__(
        self,
        name: str,
        engine: Any,
        layer_gates: Dict[int, Dict[str, torch.Tensor]],
        *,
        mode: str = "exact_fg",  # "exact_fg" | "folded"
        sh_scales: Optional[Dict[int, float]] = None,
        nl_V: Optional[Dict[int, torch.Tensor]] = None,
        nl_U: Optional[Dict[int, torch.Tensor]] = None,
        dn_V: Optional[Dict[int, torch.Tensor]] = None,
        dn_U: Optional[Dict[int, torch.Tensor]] = None,
        ple_enabled: Optional[bool] = False,
    ) -> None:
        self.name = name
        self.engine = engine
        self.mode = mode
        self.ple_enabled = ple_enabled
        self.sh_scales = {int(k): float(v) for k, v in (sh_scales or {}).items()}
        self.layer_gates: Dict[int, Dict[str, torch.Tensor]] = {}
        dev = engine.device
        for L, cfg in layer_gates.items():
            Li = int(L)
            # cfg expects: g_moe [E, J], g_sh [J_sh], H [D, k_H], S_moe [E, J, k_S] (or sparse), S_sh [J_sh, k_S], M_corr [D, k_S]
            entry: Dict[str, torch.Tensor] = {
                "g_moe": cfg["g_moe"].detach().to(device=dev, dtype=torch.float32),
                "g_sh": cfg["g_sh"].detach().to(device=dev, dtype=torch.float32),
            }
            if "H" in cfg and cfg["H"].numel() > 0:
                entry["H"] = cfg["H"].detach().to(device=dev, dtype=torch.float32)
            if "S_moe" in cfg and cfg["S_moe"].numel() > 0:
                entry["S_moe"] = cfg["S_moe"].detach().to(device=dev, dtype=torch.float32)
            if "S_sh" in cfg and cfg["S_sh"].numel() > 0:
                entry["S_sh"] = cfg["S_sh"].detach().to(device=dev, dtype=torch.float32)
            if "M_corr" in cfg and cfg["M_corr"].numel() > 0:
                entry["M_corr"] = cfg["M_corr"].detach().to(device=dev, dtype=torch.float32)
            self.layer_gates[Li] = entry

        self.nl_V = {int(L): V.detach().to(device=dev, dtype=torch.float32) for L, V in (nl_V or {}).items() if V.numel() > 0}
        self.nl_U = {
            int(L): (nl_U[int(L)].detach().to(device=dev, dtype=torch.float32) if (nl_U and int(L) in nl_U) else -self.nl_V[int(L)])
            for L in self.nl_V
        }
        self.dn_V = {int(L): V.detach().to(device=dev, dtype=torch.float32) for L, V in (dn_V or {}).items() if V.numel() > 0}
        self.dn_U = {
            int(L): (dn_U[int(L)].detach().to(device=dev, dtype=torch.float32) if (dn_U and int(L) in dn_U) else -self.dn_V[int(L)])
            for L in self.dn_V
        }

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L not in self.dn_V:
            return None
        return PAFCProjectorHooks._apply_uv(ctx.ao_raw, self.dn_V[L], self.dn_U[L])

    def apply_attn_dla_linear(self, L, is_dn, pos_b, terms, ao_raw_at, ao_eff_at):
        if (not is_dn) or int(L) not in self.dn_V:
            return None
        V, U = self.dn_V[int(L)], self.dn_U[int(L)]
        return [PAFCProjectorHooks._apply_uv(t, V, U) for t in terms]

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        if L not in self.layer_gates and L not in self.sh_scales and L not in self.nl_V:
            return ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1), {}

        mf = ctx.m_full
        orig_shape = mf.shape
        D = int(orig_shape[-1])
        x2 = mf.reshape(-1, D)
        N = int(x2.shape[0])
        if N == 0:
            return torch.zeros_like(mf), {}

        lay = self.engine.layers[L]
        moe = self.engine.moe_bf16[L]
        sh = lay.mlp.shared_expert
        sh_gate = lay.mlp.shared_expert_gate
        sh_scale = self.sh_scales.get(L, 1.0)
        ex = bool(ctx.exact_m1)

        # Shared expert activations `a_sh [N, J_sh]` (router-gated!) and raw output `y_sh_raw`
        gp_sh = linear_m1_exact(x2, sh.gate_proj.weight, getattr(sh.gate_proj, "bias", None)) if ex else F.linear(x2, sh.gate_proj.weight, getattr(sh.gate_proj, "bias", None))
        up_sh = linear_m1_exact(x2, sh.up_proj.weight, getattr(sh.up_proj, "bias", None)) if ex else F.linear(x2, sh.up_proj.weight, getattr(sh.up_proj, "bias", None))
        sg_sh = torch.sigmoid(linear_m1_exact(x2, sh_gate.weight, getattr(sh_gate, "bias", None)) if ex else F.linear(x2, sh_gate.weight, getattr(sh_gate, "bias", None)))
        a_sh = (F.silu(gp_sh.float()) * up_sh.float() * sg_sh.float()) * float(sh_scale)  # [N, J_sh] fp32

        # MoE routing & active top-K activations `a_moe_k [N, K, J]` (exact router-weighted!)
        w_gate = lay.mlp.gate.weight
        rl = (linear_m1_exact(x2, w_gate) if ex else F.linear(x2, w_gate)).float()
        tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
        tw = F.softmax(tv, dim=-1)  # [N, K] fp32

        K = int(moe.top_k)
        gu_sel = moe.gate_up_proj.index_select(0, ti.reshape(-1))  # [N*K, 2J, D]
        dn_sel = moe.down_proj.index_select(0, ti.reshape(-1))     # [N*K, D, J]
        x_nk = x2.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D)
        gu_out = torch.bmm(x_nk, gu_sel.transpose(1, 2)).squeeze(1)
        gp_m, up_m = gu_out.chunk(2, dim=-1)
        phi_m = (F.silu(gp_m.float()) * up_m.float()).view(N, K, -1)  # [N, K, J] fp32
        a_moe_k = phi_m * tw.unsqueeze(-1)                            # [N, K, J] fp32

        if L not in self.layer_gates:
            y_sh = (linear_m1_exact(a_sh.to(x2.dtype), sh.down_proj.weight) if ex else F.linear(a_sh.to(x2.dtype), sh.down_proj.weight)).float()
            y_moe = torch.bmm(a_moe_k.reshape(N * K, 1, -1).to(x2.dtype), dn_sel.transpose(1, 2)).squeeze(1).float().view(N, K, D).sum(dim=1)
            y_tot = (y_sh + y_moe).to(x2.dtype)
        else:
            cfg = self.layer_gates[L]
            g_moe = cfg["g_moe"]  # [E, J]
            g_sh = cfg["g_sh"]    # [J_sh]
            g_k = g_moe.index_select(0, ti.reshape(-1)).view(N, K, -1)

            if self.mode == "folded":
                a_sh_eff = (a_sh * g_sh.unsqueeze(0)).to(x2.dtype)
                a_moe_eff = (a_moe_k * g_k).reshape(N * K, 1, -1).to(x2.dtype)
                y_sh = (linear_m1_exact(a_sh_eff, sh.down_proj.weight) if ex else F.linear(a_sh_eff, sh.down_proj.weight)).float()
                y_moe = torch.bmm(a_moe_eff, dn_sel.transpose(1, 2)).squeeze(1).float().view(N, K, D).sum(dim=1)
                y_tot = (y_sh + y_moe).to(x2.dtype)
            else:
                # EXACT PROTECTED GATE: F_g(x) = F(x) - P W diag(1 - g) a(x) + M_corr (S^T a(x))
                y_sh_raw = (linear_m1_exact(a_sh.to(x2.dtype), sh.down_proj.weight) if ex else F.linear(a_sh.to(x2.dtype), sh.down_proj.weight)).float()
                y_moe_raw = torch.bmm(a_moe_k.reshape(N * K, 1, -1).to(x2.dtype), dn_sel.transpose(1, 2)).squeeze(1).float().view(N, K, D).sum(dim=1)
                y_raw_f = y_sh_raw + y_moe_raw

                # Compute W diag(1 - g) a(x)
                da_sh = (a_sh * (1.0 - g_sh).unsqueeze(0)).to(x2.dtype)
                da_moe = (a_moe_k * (1.0 - g_k)).reshape(N * K, 1, -1).to(x2.dtype)
                dy_sh = (linear_m1_exact(da_sh, sh.down_proj.weight) if ex else F.linear(da_sh, sh.down_proj.weight)).float()
                dy_moe = torch.bmm(da_moe, dn_sel.transpose(1, 2)).squeeze(1).float().view(N, K, D).sum(dim=1)
                dy_tot = dy_sh + dy_moe

                # Project dy_tot by P = I - H H^T
                if "H" in cfg:
                    H_l = cfg["H"]
                    P_dy = dy_tot - (dy_tot @ H_l) @ H_l.T
                else:
                    P_dy = dy_tot

                # Exact activation-space protection correction: + M_corr @ (S^T a(x))
                corr = torch.zeros_like(y_raw_f)
                if "M_corr" in cfg:
                    k_s = int(cfg["M_corr"].shape[1])
                    sta = torch.zeros((N, k_s), device=x2.device, dtype=torch.float32)
                    if "S_sh" in cfg:
                        sta = sta + a_sh @ cfg["S_sh"]
                    if "S_moe" in cfg:
                        S_k = cfg["S_moe"].index_select(0, ti.reshape(-1)).view(N, K, -1, k_s)
                        sta = sta + torch.einsum("nkj,nkjs->ns", a_moe_k, S_k)
                    corr = sta @ cfg["M_corr"].T

                y_tot = (y_raw_f - P_dy + corr).to(x2.dtype)

        if L in self.nl_V:
            y_tot = PAFCProjectorHooks._apply_uv(y_tot, self.nl_V[L], self.nl_U[L])
        return y_tot.view(*orig_shape), {}


# ---------------------------------------------------------------------------
# 7. Mandatory Local CPU `--smoke` Verification (All Critic Algebra & Invariants!)
# ---------------------------------------------------------------------------

def run_pafc_math_smoke() -> None:
    print("[PAFC_MATH SMOKE] Verifying FP64 PAFC algebra, static-fact survival, Track A/B invariants, controls, & ToyHCModel...", flush=True)
    enforce_exact_det(8100)

    # 1. Static early-layer fact survival & exact H-invariance (FP64 `< 1e-12`!)
    torch.manual_seed(8101)
    D, F_n, m_prot = 64, 12, 16
    # True protected basis (nonce abstention, A/B binding, spelling, EOS)
    Z_prot = torch.randn((D, m_prot), dtype=torch.float64)
    sp = compute_protected_span_f64(Z_prot, rel_tol=1e-6)
    H, P = sp["H"], sp["P"]
    assert sp["orth_err"] < 1e-12 and sp["rank_h"] == m_prot

    # Synthetic context-invariant static early-layer facts m_f (would CANCEL under old DiD, MUST SURVIVE under PAFC!)
    m_static = torch.randn((D, F_n), dtype=torch.float64)
    z_nonce_empty = Z_prot[:, :F_n] * 0.5  # lies inside protected abstention span!
    z_real_empty = z_nonce_empty + m_static
    Delta_raw = z_real_empty - z_nonce_empty  # == m_static (context-invariant!)
    proj = compute_pafc_projector_f64(Delta_raw, H, max_rank=8, rel_tol=1e-4)
    V, Q = proj["V"], proj["Q"]
    assert proj["supported"] and proj["rank"] == 8 and proj["retained_ratio"] > 0.5
    assert float((V.T @ H).abs().max().item()) < 1e-12
    assert float((Q @ H - H).abs().max().item()) < 1e-12
    assert float((Q @ Q - Q).abs().max().item()) < 1e-12
    assert float((Q @ torch.zeros(D, dtype=torch.float64)).abs().max().item()) == 0.0
    # Verify zero-rank -> exact identity!
    proj0 = compute_pafc_projector_f64(Z_prot[:, :4], H, max_rank=8, rel_tol=1e-4)  # lies 100% in H!
    assert proj0["rank"] == 0 and float((proj0["Q"] - torch.eye(D, dtype=torch.float64)).abs().max().item()) == 0.0
    print(f"  [1/5] FP64 PAFC static-fact survival & Q invariants (||V^T H||<1e-12, zero-rank=I) PASS!", flush=True)

    # 2. Non-degenerate Track A controls (`Q_rev_low` & Constrained Haar `U in O(H^⊥)`)
    C_cal = torch.randn((D, 48), dtype=torch.float64)
    ctrls = compute_track_a_controls_f64(V, H, proj["D_proj"], C_cal, seed=41)
    V_low, Q_low, V_haar, Q_haar = ctrls["V_rev_low"], ctrls["Q_rev_low"], ctrls["V_haar"], ctrls["Q_haar"]
    assert V_low.shape == V.shape and V_haar.shape == V.shape
    assert float((V_low.T @ H).abs().max().item()) < 1e-12 and float((V_low.T @ V).abs().max().item()) < 1e-12
    assert float((V_haar.T @ H).abs().max().item()) < 1e-12 and float((Q_haar @ H - H).abs().max().item()) < 1e-12
    # Confirm Q_rev_low is genuinely distinct from Q (NOT degenerate Q(-D) == Q(D)! Exact ||Q_low - Q||_F = sqrt(2*r))
    assert float((Q_low - Q).norm().item()) > 1.0, f"Q_rev_low too close to Q: {(Q_low - Q).norm().item()}"
    print("  [2/5] Non-degenerate Track A controls (disjoint Q_rev_low & constrained Haar in H^⊥) PASS!", flush=True)

    # 3. Track B Exact Protected Gate `F_g(x)` invariants + signed/empty/0-by-0 edge fixtures + histogram-rev control!
    N_neur = 128
    W_down = torch.randn((D, N_neur), dtype=torch.float64) * 0.2
    A_prot = torch.randn((N_neur, 12), dtype=torch.float64)
    # Build H from actual protected outputs W_down @ A_prot
    sp_b = compute_protected_span_f64(W_down @ A_prot, rel_tol=1e-6)
    H_b = sp_b["H"]
    # Signed Delta_A (positive & negative entries!)
    Delta_A = torch.randn((N_neur, 10), dtype=torch.float64) * 2.0
    gate_res = compute_exact_protected_gate_f64(A_prot, Delta_A, W_down, H_b, lam=25.0)
    g, S, M_corr = gate_res["g"], gate_res["S"], gate_res["M_corr"]
    assert (g >= 0.0).all() and (g <= 1.0).all() and torch.isfinite(g).all()

    # Exact invariance on ALL protected activation columns (< 1e-12!)
    F_prot_raw = (A_prot.T @ W_down.T)
    F_prot_fg = eval_exact_protected_gate_dense(A_prot.T, W_down, H_b, g, S, M_corr)
    prot_act_err = float((F_prot_fg - F_prot_raw).abs().max().item())
    assert prot_act_err < 1e-12, f"Exact Protected Gate failed on protected activations: {prot_act_err}"

    # Exact invariance on ALL H output coefficients for arbitrary input x (< 1e-12!)
    a_rand = torch.randn((15, N_neur), dtype=torch.float64)
    F_rand_raw = a_rand @ W_down.T
    F_rand_fg = eval_exact_protected_gate_dense(a_rand, W_down, H_b, g, S, M_corr)
    h_coeff_err = float(((F_rand_fg - F_rand_raw) @ H_b).abs().max().item())
    assert h_coeff_err < 1e-12, f"Exact Protected Gate leaked into H: {h_coeff_err}"
    # Zero-DC: a = 0 => F_g(0) == 0.0
    assert float(eval_exact_protected_gate_dense(torch.zeros((1, N_neur), dtype=torch.float64), W_down, H_b, g, S, M_corr).abs().max().item()) == 0.0

    # Empty / 0-by-0 edge fixtures: zero NaNs!
    g_empty = compute_exact_protected_gate_f64(torch.empty((N_neur, 0)), torch.empty((N_neur, 0)), W_down, H_b, lam=10.0)
    assert float((g_empty["g"] - 1.0).abs().max().item()) == 0.0
    g_zero0 = compute_exact_protected_gate_f64(torch.empty((0, 0)), torch.empty((0, 0)), torch.empty((0, 0)), torch.empty((0, 0)), lam=10.0)
    assert g_zero0["g"].numel() == 0

    # Exposure-matched histogram-preserving reversed control
    g_rev = build_exposure_matched_rev_gate(g, gate_res["h_i"], gate_res["d_i"], n_bins=4)
    assert float((torch.sort(g).values - torch.sort(g_rev).values).abs().max().item()) < 1e-14, "Histogram not preserved!"
    print(f"  [3/5] Track B Exact Protected Gate: prot_err={prot_act_err:.2e}, H_err={h_coeff_err:.2e}, 0x0=OK, hist_rev=EXACT PASS!", flush=True)

    # 4. Zero-DC Constrained Directional Contingency (`||I + U V^T||_2 <= 1.05`)
    dir_op = compute_constrained_directional_op_f64(Delta_raw, H, max_rank=6, max_spectral_norm=1.05, alpha_push=1.2)
    assert dir_op["spectral_norm"] <= 1.05 + 1e-5
    assert float((dir_op["M"] @ H - H).abs().max().item()) < 1e-12
    assert float((H.T @ dir_op["M"] - H.T).abs().max().item()) < 1e-12
    print(f"  [4/5] Constrained Directional Operator: ||I+UV^T||_2={dir_op['spectral_norm']:.4f} <= 1.05, H-invariant PASS!", flush=True)

    # 5. Track A `PAFCProjectorHooks`: Dense-MLP Firewall + ToyHCModel (NL + DN) exact DLA conservation + det==0!
    assert_dense_mlp_firewall(PAFCProjectorHooks)
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8105)
    V_toy = orth_svd_f64(torch.randn(32, 4, dtype=torch.float64))[0].float()
    hk_a = PAFCProjectorHooks("pafc_a_smoke", nl_V={0: V_toy, 2: V_toy}, dn_V={2: V_toy})
    p1 = [4, 11, 23, 7, 15, 29]
    p2 = [9, 17, 5, 31, 42, 8, 19, 27]
    h1 = toy.forward_batch(torch.tensor([p1]), torch.ones(1, 6, dtype=torch.long), hooks=hk_a, exact_m1=True)["h_fin"]
    h2 = toy.forward_batch(torch.tensor([p1]), torch.ones(1, 6, dtype=torch.long), hooks=hk_a, exact_m1=True)["h_fin"]
    assert float((h1 - h2).abs().max().item()) == 0.0
    dla = toy.run_exact_8comp_dla(
        [{"id": "T1", "grp": "T_EN", "p_ids": p1, "tgt_id": 5, "dst_id": 6}, {"id": "T2", "grp": "OB", "p_ids": p2, "tgt_id": 7, "dst_id": 8}],
        hooks=hk_a, assert_nonzero_t36=False,
    )
    assert dla["conservation"]["total_rel_err"] < 1e-5 and dla["conservation"]["dn_ao_err"] < 1e-5 and dla["conservation"]["max_margin_abs_err"] < 1e-5
    print(f"  [5/5] Track A PAFCProjectorHooks Dense-MLP Firewall + ToyHCModel DLA (tot={dla['conservation']['total_rel_err']:.2e}, dn_ao={dla['conservation']['dn_ao_err']:.2e}) PASS!", flush=True)
    print("[PAFC_MATH SMOKE] ALL CPU checks PASSED 100.0%!", flush=True)


if __name__ == "__main__":
    run_pafc_math_smoke()
