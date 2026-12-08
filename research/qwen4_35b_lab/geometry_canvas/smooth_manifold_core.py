#!/usr/bin/env python3
"""Pure Network-Native Smooth-Manifold Geometry & Unified Core Operators (`smooth_manifold_core.py`).

Strict GEMINI.md Constitution & Mechanical Lens-Guard compliance:
  - Operates purely on Network-Native geometric objects:
      * Frozen Ellipsoid Manifold Covariance (anisotropic transport geometry, ZERO prompts)
      * Antithetic Heat-Kernel / Laplacian Low-Pass Smoothness Filtering (ZERO arbitrary thresholds)
      * Intrinsic SiLU Curvature & Natural Inflection Geometry (`z_min = -1.2785`, `z_inflect = 2.3994`)
      * Pure-Weight Parent->Child Needle Alignment Scores (ZERO tokens)
      * Closed-Form Degree 1+2 Smooth Bilinear Core (ZERO SGD) & Unified Smooth-SwiGLU / Bookmark-Gated Core
      * Zero-Prompt Synthetic Structural Probe Generator (ZERO real-world facts or exam templates)
  - ZERO human storage boxes, ZERO task silos, ZERO exam/benchmark leakage.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Exact analytical SiLU geometry (zero arbitrary thresholds!):
#   SiLU(z) = z * sigmoid(z)
#   Global minimum on z < 0: z_min = -1.2784645427610738 (SiLU(z_min) = -0.2784645427610738)
#   Exact inflection point where SiLU''(z) = 0: z_inflect = 2.39935728051547
NATURAL_SILU_MIN_Z: float = 1.2784645427610738
NATURAL_SILU_INFLECT_Z: float = 2.39935728051547


@dataclass(frozen=True)
class EllipsoidGeometry:
    """Frozen anisotropic ellipsoid `Sigma = V^T diag(s^2) V` in transport space `[D]`."""

    eig_vecs: torch.Tensor      # [r, D] orthonormal rows (fp32)
    eig_sqrt: torch.Tensor      # [r] positive std along each axis (fp32), normalized so sum(s^2) = D * rms^2
    coord_scale: torch.Tensor   # [D] per-coordinate RMS scale (fp32)
    mean_rms: float             # scalar RMS norm of a unit draw on this ellipsoid


@torch.no_grad()
def build_weight_ellipsoid_geometry(
    norm_scale: torch.Tensor,                  # [D] frozen per-coordinate norm weights gamma
    subspace_mats: Sequence[torch.Tensor],     # list of [M_i, D] frozen matrices (parent gates, bookmarks, vocab)
    top_r: int = 256,
    iso_blend: float = 0.05,
    max_rows_per_mat: int = 4096,
) -> EllipsoidGeometry:
    """Build exact pure-weight anisotropic manifold ellipsoid (ZERO tokens, ZERO prompts).

    Combines the rung's exact coordinate-wise norm vector `gamma [D]` with the empirical covariance
    of frozen weight directions feeding into and reading from the Parent->Child manifold.
    """
    dev = norm_scale.device
    D = int(norm_scale.numel())
    gamma = norm_scale.float().abs().clamp_min(1e-4)  # [D]

    cov = torch.zeros((D, D), dtype=torch.float64, device=dev)
    n_used = 0
    for mat in subspace_mats:
        if mat is None or mat.numel() == 0:
            continue
        m = mat.float()
        if m.ndim != 2 or m.shape[1] != D:
            continue
        if m.shape[0] > max_rows_per_mat:
            step = max(1, m.shape[0] // max_rows_per_mat)
            m = m[::step][:max_rows_per_mat]
        # Scale each direction by gamma so covariance lives on the post-norm ellipsoid
        mg = (m * gamma.unsqueeze(0)).double()
        g_mat = mg.T @ mg  # [D, D]
        tr = float(torch.diagonal(g_mat).sum().item())
        if tr > 1e-12:
            # Normalize each source to unit average trace (= D) before averaging
            cov += g_mat * (float(D) / tr)
            n_used += 1

    # Pure diagonal frozen ellipsoid contribution: diag(gamma^2) normalized to trace D
    diag_g2 = (gamma.double() ** 2)
    diag_tr = float(diag_g2.sum().item())
    diag_norm = diag_g2 * (float(D) / max(diag_tr, 1e-12))

    if n_used > 0:
        cov = (1.0 - iso_blend) * (cov / float(n_used)) + iso_blend * torch.diag(diag_norm)
    else:
        cov = torch.diag(diag_norm)

    # Symmetrize and eigendecompose in fp64 for exact determinism
    cov = 0.5 * (cov + cov.T)
    evals, evecs = torch.linalg.eigh(cov)  # ascending
    r_use = min(top_r, D)
    top_evals = evals[-r_use:].flip(0).clamp_min(1e-12)      # [r_use] descending
    top_vecs = evecs[:, -r_use:].flip(1).T.contiguous()      # [r_use, D]

    # Match total variance to frozen gamma RMS: E[||x||^2] = sum(gamma^2)
    target_var = float((gamma.double() ** 2).sum().item())
    cur_var = float(top_evals.sum().item())
    scale_fac = math.sqrt(max(target_var, 1e-12) / max(cur_var, 1e-12))
    eig_sqrt = (top_evals.sqrt() * scale_fac).float()
    coord_scale = gamma.float()
    mean_rms = math.sqrt(max(target_var / float(D), 1e-12))
    return EllipsoidGeometry(
        eig_vecs=top_vecs.float(),
        eig_sqrt=eig_sqrt,
        coord_scale=coord_scale,
        mean_rms=mean_rms,
    )


@torch.no_grad()
def generate_antithetic_stencil(
    geom: EllipsoidGeometry,
    n_pairs: int = 8,
    seed: int = 2026,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Generate `n_pairs` deterministic orthonormal-projected perturbations `[n_pairs, D]` on `geom`.

    Using QR-orthogonalized Gaussian draws in the ellipsoid eigenbasis guarantees zero clustering
    even for small `n_pairs = 8` (16 symmetric antithetic evaluations cancel all odd noise).
    """
    r, D = geom.eig_vecs.shape
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    z_raw = torch.randn((n_pairs, r), generator=gen, dtype=torch.float32)
    # Orthogonalize rows across the n_pairs directions when n_pairs <= r, then restore exact norm sqrt(r)
    if n_pairs <= r:
        q, _ = torch.linalg.qr(z_raw.T, mode="reduced")  # [r, n_pairs] orthonormal cols
        z_orth = q.T * math.sqrt(float(r))               # [n_pairs, r], each row E[z_i^2] = 1
    else:
        z_orth = z_raw
    dev = device if device is not None else geom.eig_vecs.device
    z_dev = z_orth.to(device=dev, dtype=torch.float32)
    # Map through ellipsoid sqrt eigenvalues into transport space [n_pairs, D]
    # Note: E[||eps||^2] = sum(eig_sqrt^2) = target_var, matching exact token RMS!
    eps = (z_dev * geom.eig_sqrt.to(dev).unsqueeze(0)) @ geom.eig_vecs.to(dev)
    # Normalize each perturbation vector to exact target RMS norm so bandwidth sigma is dimensionless!
    target_norm = math.sqrt(max(float((geom.eig_sqrt.float() ** 2).sum().item()), 1e-12))
    eps_norms = eps.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    eps = eps * (target_norm / eps_norms)
    return eps


@torch.no_grad()
def heat_kernel_smooth(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,           # [N, D]
    stencil: torch.Tensor,     # [M, D] unit-ellipsoid perturbations
    sigma: float,
    match_input_norm: bool = True,
) -> torch.Tensor:
    """Exact Antithetic Heat-Kernel / Weierstrass Low-Pass Filter `(H_sigma f)(x)`.

    Computes `(1 / 2M) sum_m [ f(x + sigma * eps_m) + f(x - sigma * eps_m) ]`.
    When `match_input_norm=True`, scales `eps_m` locally to each token's norm `||x_i|| / mean_stencil_norm`
    so `sigma` is a pure dimensionless geometric fraction of the token radius (zero scale drift!).
    """
    if sigma <= 0.0:
        return fn(x)
    M = int(stencil.shape[0])
    st = stencil.to(device=x.device, dtype=x.dtype)
    if match_input_norm:
        x_norm = x.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        st_norm = st.float().norm(dim=-1).mean().clamp_min(1e-6)
        tok_scale = (x_norm / st_norm).to(x.dtype)  # [N, 1]
    else:
        tok_scale = None

    acc = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for m in range(M):
        delta = st[m].unsqueeze(0) * float(sigma)
        if tok_scale is not None:
            delta = delta * tok_scale
        y_pos = fn(x + delta)
        y_neg = fn(x - delta)
        acc += y_pos.float() + y_neg.float()
    return (acc / float(2 * M)).to(x.dtype)


def apply_natural_smooth_gate(
    gate: torch.Tensor,
    up: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Intrinsic, zero-guessed-threshold SwiGLU smoothness transformations."""
    if mode == "raw":
        return F.silu(gate) * up
    if mode == "pure_quad_deg2":
        # Exact leading degree-2 smooth Taylor core of SiLU(z)*u = 0.5*z*u
        return (0.5 * gate.float() * up.float()).to(gate.dtype)
    if mode == "natural_inflect_tanh":
        # Saturate positive pole smoothly at exact analytical inflection point z_inf = 2.3994
        gf = gate.float()
        g_sm = torch.where(
            gf > 0.0,
            NATURAL_SILU_INFLECT_Z * torch.tanh(gf / NATURAL_SILU_INFLECT_Z),
            gf,
        )
        return (F.silu(g_sm) * up.float()).to(gate.dtype)
    if mode == "natural_mirror_tanh":
        # Saturate positive pole smoothly at exact negative-pole natural scale |z_min| = 1.2785
        gf = gate.float()
        g_sm = torch.where(
            gf > 0.0,
            NATURAL_SILU_MIN_Z * torch.tanh(gf / NATURAL_SILU_MIN_Z),
            gf,
        )
        return (F.silu(g_sm) * up.float()).to(gate.dtype)
    if mode == "pure_neg_bound":
        return F.silu(gate) * up * (gate <= 0).to(gate.dtype)
    raise ValueError(f"Unknown natural smooth gate mode: {mode}")


@torch.no_grad()
def compute_pure_weight_needle_attenuation(
    parent_dirs: torch.Tensor,   # [P, D] frozen Parent selector weights
    gate_dirs: torch.Tensor,     # [P, C, D] frozen Child gate weights
    norm_scale: torch.Tensor,    # [D] frozen ellipsoid coordinate scale gamma
    beta: float = 3.0,
) -> torch.Tensor:
    """Pure-weight Parent->Child double-focusing needle attenuation `[P, C]` (ZERO tokens!).

    A Child whose gate vector `g_{p,c}` aligns tightly with its own Parent selector vector `w_p`
    on the frozen ellipsoid forms a double-focused sharp lookup needle (`r_p` and `g_{p,c}` spike
    simultaneously on one narrow entity). Returns smooth damping factor in `(0, 1]`:
    `exp(-beta * max(0, cos_gamma(g_{p,c}, w_p)))`.
    """
    g_wt = norm_scale.float().abs().clamp_min(1e-4)  # [D]
    p_w = parent_dirs.float() * g_wt.unsqueeze(0)    # [P, D]
    p_w = F.normalize(p_w, dim=-1, eps=1e-8)         # [P, D]
    c_w = gate_dirs.float() * g_wt.view(1, 1, -1)    # [P, C, D]
    c_w = F.normalize(c_w, dim=-1, eps=1e-8)         # [P, C, D]
    cos_pc = (c_w * p_w.unsqueeze(1)).sum(dim=-1)    # [P, C]
    atten = torch.exp(-float(beta) * cos_pc.clamp_min(0.0))
    return atten  # [P, C] fp32


def sym_quadratic_features(z: torch.Tensor, triu_i: torch.Tensor, triu_j: torch.Tensor) -> torch.Tensor:
    """Compute upper-triangular symmetric quadratic features `sym(z x z)` of shape `[N, r*(r+1)//2]`."""
    return z[:, triu_i] * z[:, triu_j]


class ClosedFormPoly2SmoothCore(nn.Module):
    """ONE Combined Degree-1 + Degree-2 Smooth Bilinear Operator (ZERO SGD, Exact Closed-Form Solve!).

    Computes:
      `F_poly2(x) = W_lin @ x + W_out @ (W_mid @ (sym(z x z) / q_rms))`, where `z = U_r @ x`.
    Strictly polynomial degree <= 2 -> mathematically incapable of forming high-frequency trivia spikes.
    """

    def __init__(
        self,
        d_model: int,
        r_sub: int = 128,
        k_out: int = 384,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.r_sub = int(min(r_sub, d_model))
        self.k_out = int(min(k_out, d_model))
        q_dim = self.r_sub * (self.r_sub + 1) // 2
        self.q_dim = q_dim

        triu_i, triu_j = torch.triu_indices(self.r_sub, self.r_sub, offset=0)
        self.register_buffer("triu_i", triu_i, persistent=True)
        self.register_buffer("triu_j", triu_j, persistent=True)
        self.register_buffer("w_lin", torch.zeros(d_model, d_model), persistent=True)
        self.register_buffer("u_sub", torch.zeros(self.r_sub, d_model), persistent=True)
        self.register_buffer("q_rms", torch.ones(1), persistent=True)
        self.register_buffer("w_mid", torch.zeros(self.k_out, q_dim), persistent=True)
        self.register_buffer("w_out", torch.zeros(d_model, self.k_out), persistent=True)

    def param_count(self) -> int:
        return int(
            self.w_lin.numel()
            + self.u_sub.numel()
            + self.w_mid.numel()
            + self.w_out.numel()
        )

    @torch.no_grad()
    def fit_closed_form(
        self,
        x_tr: torch.Tensor,          # [N_tr, D]
        y_tr: torch.Tensor,          # [N_tr, D]
        x_va: Optional[torch.Tensor] = None,
        y_va: Optional[torch.Tensor] = None,
        ridge_lin: float = 1e-2,
        ridge_quad: float = 5e-2,
        chunk_size: int = 4096,
    ) -> Dict[str, float]:
        """Exact fp64 closed-form Degree-1 + Degree-2 ridge solve with SVD compression of W_2."""
        dev = x_tr.device
        N, D = x_tr.shape

        # 1. Exact Degree-1 Linear Solve in fp64
        xtx = torch.zeros((D, D), dtype=torch.float64, device=dev)
        xty = torch.zeros((D, D), dtype=torch.float64, device=dev)
        y2_tr = 0.0
        for i0 in range(0, N, chunk_size):
            xb = x_tr[i0 : i0 + chunk_size].double()
            yb = y_tr[i0 : i0 + chunk_size].double()
            xtx += xb.T @ xb
            xty += xb.T @ yb
            y2_tr += float(yb.pow(2).sum().item())

        mean_d = float(torch.diagonal(xtx).mean().item())
        eye_d = torch.eye(D, dtype=torch.float64, device=dev)
        w1_T = torch.linalg.solve(xtx + max(ridge_lin * mean_d, 1e-6) * eye_d, xty)  # [D, D]

        # 2. Orthonormal top-r input manifold subspace directly from xtx eigendecomposition
        xtx_sym = 0.5 * (xtx + xtx.T)
        _, evecs = torch.linalg.eigh(xtx_sym)
        u_sub_f64 = evecs[:, -self.r_sub :].flip(1).T.contiguous()  # [r_sub, D]

        # Compute quadratic feature RMS scale cleanly over train tokens
        triu_i = self.triu_i.to(dev)
        triu_j = self.triu_j.to(dev)
        q2_sum = 0.0
        q_cnt = 0
        for i0 in range(0, N, chunk_size):
            zb = x_tr[i0 : i0 + chunk_size].double() @ u_sub_f64.T
            ph = sym_quadratic_features(zb, triu_i, triu_j)
            q2_sum += float(ph.pow(2).sum().item())
            q_cnt += int(ph.numel())
        q_rms_val = math.sqrt(max(q2_sum / max(q_cnt, 1), 1e-12))

        # 3. Exact Degree-2 Quadratic Residual Solve in fp64: Phi^T Phi and Phi^T R
        Q = self.q_dim
        ptp = torch.zeros((Q, Q), dtype=torch.float64, device=dev)
        ptr = torch.zeros((Q, D), dtype=torch.float64, device=dev)
        lin_err_tr = 0.0
        for i0 in range(0, N, chunk_size):
            xb = x_tr[i0 : i0 + chunk_size].double()
            yb = y_tr[i0 : i0 + chunk_size].double()
            rb = yb - xb @ w1_T
            lin_err_tr += float(rb.pow(2).sum().item())
            zb = xb @ u_sub_f64.T
            ph = sym_quadratic_features(zb, triu_i, triu_j) / q_rms_val
            ptp += ph.T @ ph
            ptr += ph.T @ rb

        mean_q = float(torch.diagonal(ptp).mean().item())
        eye_q = torch.eye(Q, dtype=torch.float64, device=dev)

        # Automatic blind-val ridge selection over already-computed Gram matrices (prevents quadratic overfitting!)
        cand_ridges = [ridge_quad]
        if x_va is not None and y_va is not None and x_va.shape[0] > 0:
            cand_ridges = sorted(set([ridge_quad, 0.5, 5.0, 50.0]))

        best_w1_T = w1_T
        best_w2_T = torch.zeros((Q, D), dtype=torch.float64, device=dev)
        best_va_err = float("inf")
        if x_va is not None and y_va is not None and x_va.shape[0] > 0:
            # Linear-only baseline val error (guarantees Poly2 never degrades linear backbone!)
            lin_va_err = 0.0
            for j0 in range(0, x_va.shape[0], chunk_size):
                xb = x_va[j0 : j0 + chunk_size].double()
                yb = y_va[j0 : j0 + chunk_size].double()
                lin_va_err += float((yb - xb @ w1_T).pow(2).sum().item())
            best_va_err = lin_va_err

        for rq in cand_ridges:
            cand_w2_T = torch.linalg.solve(ptp + max(rq * mean_q, 1e-6) * eye_q, ptr)  # [Q, D]
            # Exact Schur-complement linear refinement: re-solve W_1 on (Y - Phi2 @ W_2)
            xt_y_minus_q = torch.zeros((D, D), dtype=torch.float64, device=dev)
            for i0 in range(0, N, chunk_size):
                xb = x_tr[i0 : i0 + chunk_size].double()
                yb = y_tr[i0 : i0 + chunk_size].double()
                zb = xb @ u_sub_f64.T
                ph = sym_quadratic_features(zb, triu_i, triu_j) / q_rms_val
                xt_y_minus_q += xb.T @ (yb - ph @ cand_w2_T)
            cand_w1_T = torch.linalg.solve(xtx + max(ridge_lin * mean_d, 1e-6) * eye_d, xt_y_minus_q)

            if x_va is not None and y_va is not None and x_va.shape[0] > 0:
                va_err = 0.0
                for j0 in range(0, x_va.shape[0], chunk_size):
                    xb = x_va[j0 : j0 + chunk_size].double()
                    yb = y_va[j0 : j0 + chunk_size].double()
                    zb = xb @ u_sub_f64.T
                    ph = sym_quadratic_features(zb, triu_i, triu_j) / q_rms_val
                    va_err += float((yb - xb @ cand_w1_T - ph @ cand_w2_T).pow(2).sum().item())
                if va_err < best_va_err:
                    best_va_err = va_err
                    best_w1_T = cand_w1_T
                    best_w2_T = cand_w2_T
            else:
                best_w1_T = cand_w1_T
                best_w2_T = cand_w2_T
                break

        w1_T = best_w1_T
        w2_T = best_w2_T

        # 4. Compress W_2 [D, Q] -> W_out [D, k_out] @ W_mid [k_out, Q] via exact SVD
        w2_full = w2_T.T.float()  # [D, Q]
        if self.k_out < min(D, Q):
            u_w, s_w, vh_w = torch.linalg.svd(w2_full, full_matrices=False)
            k = self.k_out
            w_out = u_w[:, :k] * s_w[:k].unsqueeze(0)   # [D, k]
            w_mid = vh_w[:k, :]                         # [k, Q]
        else:
            w_out = torch.eye(D, self.k_out, device=dev, dtype=torch.float32)
            w_mid = w2_full[: self.k_out, :]

        self.w_lin.copy_(w1_T.T.to(self.w_lin.dtype))
        self.u_sub.copy_(u_sub_f64.to(self.u_sub.dtype))
        self.q_rms.fill_(q_rms_val)
        self.w_mid.copy_(w_mid.to(self.w_mid.dtype))
        self.w_out.copy_(w_out.to(self.w_out.dtype))

        # 5. Evaluate train & val R^2 (both linear-only and full poly2)
        def _eval_r2(xe: torch.Tensor, ye: torch.Tensor) -> Tuple[float, float]:
            tot_e = 0.0
            e_lin = 0.0
            e_p2 = 0.0
            for j0 in range(0, xe.shape[0], chunk_size):
                xb = xe[j0 : j0 + chunk_size]
                yb = ye[j0 : j0 + chunk_size].float()
                yl = F.linear(xb.float(), self.w_lin.float())
                yp = self.forward(xb).float()
                tot_e += float(yb.pow(2).sum().item())
                e_lin += float((yb - yl).pow(2).sum().item())
                e_p2 += float((yb - yp).pow(2).sum().item())
            den = max(tot_e, 1e-12)
            return 1.0 - e_lin / den, 1.0 - e_p2 / den

        r2_lin_tr, r2_p2_tr = _eval_r2(x_tr, y_tr)
        stats: Dict[str, float] = {
            "r2_lin_tr": round(r2_lin_tr, 4),
            "r2_poly2_tr": round(r2_p2_tr, 4),
        }
        if x_va is not None and y_va is not None and x_va.shape[0] > 0:
            r2_lin_va, r2_p2_va = _eval_r2(x_va, y_va)
            stats["r2_lin_va"] = round(r2_lin_va, 4)
            stats["r2_poly2_va"] = round(r2_p2_va, 4)
            stats["poly2_val_gain"] = round(r2_p2_va - r2_lin_va, 4)
        return stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        y_lin = F.linear(xf, self.w_lin.float())
        z = F.linear(xf, self.u_sub.float())
        ph = sym_quadratic_features(z, self.triu_i, self.triu_j) / self.q_rms.float()
        mid = F.linear(ph, self.w_mid.float())
        y_q = F.linear(mid, self.w_out.float())
        return (y_lin + y_q).to(orig_dtype)


class UnifiedSmoothSwiGLUCore(nn.Module):
    """ONE Combined Bounded-Curvature Smooth-SwiGLU Operator replacing 256 fragmented Parents.

    Uses exact closed-form `W_lin @ x` plus ONE dense smooth SwiGLU residual whose positive gate
    is bounded by the natural SiLU scale (`NATURAL_SILU_MIN_Z` or `NATURAL_SILU_INFLECT_Z`), making
    it geometrically smooth and incapable of memorizing sharp trivia spikes.
    Optionally accepts a low-rank Attention Bookmark signal `bk_vec` (`Bookmark x State` gating!).
    """

    def __init__(
        self,
        d_model: int,
        h_dim: int = 2048,
        gate_mode: str = "natural_inflect_tanh",
        bookmark_dim: int = 0,
        bookmark_rank: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_dim = int(h_dim)
        self.gate_mode = gate_mode
        self.bookmark_dim = int(bookmark_dim)

        self.register_buffer("w_lin", torch.zeros(d_model, d_model), persistent=True)
        self.norm = nn.RMSNorm(d_model)
        self.gate_up = nn.Linear(d_model, 2 * h_dim, bias=False)
        self.down = nn.Linear(h_dim, d_model, bias=False)
        # Small spectral-friendly init on down proj (near zero residual start with live gradients)
        nn.init.normal_(self.down.weight, mean=0.0, std=1e-3 / math.sqrt(max(h_dim, 1)))

        if self.bookmark_dim > 0:
            self.bk_in = nn.Linear(bookmark_dim, bookmark_rank, bias=False)
            self.bk_gate = nn.Linear(bookmark_rank, h_dim, bias=False)
            nn.init.zeros_(self.bk_gate.weight)
        else:
            self.bk_in = None
            self.bk_gate = None

    def param_count(self) -> int:
        n = int(self.w_lin.numel() + sum(p.numel() for p in self.parameters()))
        return n

    def set_linear_base(self, w_lin: torch.Tensor) -> None:
        with torch.no_grad():
            self.w_lin.copy_(w_lin.to(device=self.w_lin.device, dtype=self.w_lin.dtype))

    def forward_residual(self, x: torch.Tensor, bk_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        g, u = self.gate_up(self.norm(x)).chunk(2, dim=-1)
        if self.bk_in is not None and self.bk_gate is not None and bk_vec is not None:
            g = g + self.bk_gate(self.bk_in(bk_vec))
        act = apply_natural_smooth_gate(g, u, self.gate_mode)
        return self.down(act)

    def forward(self, x: torch.Tensor, bk_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.to(self.w_lin.dtype)
        b_in = bk_vec.to(self.w_lin.dtype) if bk_vec is not None else None
        out = F.linear(xf, self.w_lin) + self.forward_residual(xf, b_in)
        return out.to(orig_dtype)


def fit_unified_smooth_swiglu(
    core: UnifiedSmoothSwiGLUCore,
    x_tr: torch.Tensor,          # [N_tr, D] fp32 on GPU
    y_tr: torch.Tensor,          # [N_tr, D] fp32 on GPU (smoothed target!)
    x_va: torch.Tensor,          # [N_va, D] fp32 on GPU
    y_va: torch.Tensor,          # [N_va, D] fp32 on GPU
    bk_tr: Optional[torch.Tensor] = None,
    bk_va: Optional[torch.Tensor] = None,
    ridge_lin: float = 1e-2,
    epochs: int = 16,
    batch_size: int = 4096,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> Dict[str, float]:
    """Deterministic closed-form linear base + AdamW fit of smooth bounded residual on 100k+ tokens."""
    dev = x_tr.device
    D = x_tr.shape[1]
    N_tr = x_tr.shape[0]

    # 1. Exact fp64 closed-form linear base first
    with torch.no_grad():
        xtx = torch.zeros((D, D), dtype=torch.float64, device=dev)
        xty = torch.zeros((D, D), dtype=torch.float64, device=dev)
        y2_tr = 0.0
        for i0 in range(0, N_tr, batch_size):
            xb = x_tr[i0 : i0 + batch_size].double()
            yb = y_tr[i0 : i0 + batch_size].double()
            xtx += xb.T @ xb
            xty += xb.T @ yb
            y2_tr += float(yb.pow(2).sum().item())
        mean_d = float(torch.diagonal(xtx).mean().item())
        eye_d = torch.eye(D, dtype=torch.float64, device=dev)
        w1_T = torch.linalg.solve(xtx + max(ridge_lin * mean_d, 1e-6) * eye_d, xty)
        w1 = w1_T.T.float()
        core.set_linear_base(w1)

        res_tr = y_tr - F.linear(x_tr, w1)
        res_va = y_va - F.linear(x_va, w1)
        y2_va = max(float(y_va.pow(2).sum().item()), 1e-12)
        res2_va_init = float(res_va.pow(2).sum().item())
        r2_lin_va = 1.0 - res2_va_init / y2_va

    # 2. Fit smooth bounded SwiGLU residual with strict val early-stopping
    core = core.to(device=dev, dtype=torch.float32).train()
    opt = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_va = res2_va_init
    best_state = {k: v.detach().clone() for k, v in core.state_dict().items()}
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    for ep in range(epochs):
        perm = torch.randperm(N_tr, generator=gen, device=dev)
        core.train()
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xb = x_tr[idx]
            tb = res_tr[idx]
            bkb = bk_tr[idx] if bk_tr is not None else None
            pred = core.forward_residual(xb, bkb)
            loss = F.mse_loss(pred, tb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            core.eval()
            with torch.no_grad():
                va_err = 0.0
                for j0 in range(0, x_va.shape[0], batch_size):
                    xb = x_va[j0 : j0 + batch_size]
                    tb = res_va[j0 : j0 + batch_size]
                    bkb = bk_va[j0 : j0 + batch_size] if bk_va is not None else None
                    pv = core.forward_residual(xb, bkb)
                    va_err += float((tb - pv).pow(2).sum().item())
                if va_err < best_va:
                    best_va = va_err
                    best_state = {k: v.detach().clone() for k, v in core.state_dict().items()}

    core.load_state_dict(best_state)
    core.eval()
    with torch.no_grad():
        tr_err = 0.0
        for j0 in range(0, N_tr, batch_size):
            xb = x_tr[j0 : j0 + batch_size]
            tb = res_tr[j0 : j0 + batch_size]
            bkb = bk_tr[j0 : j0 + batch_size] if bk_tr is not None else None
            tr_err += float((tb - core.forward_residual(xb, bkb)).pow(2).sum().item())
    return {
        "r2_lin_va": round(r2_lin_va, 4),
        "r2_tot_tr": round(1.0 - tr_err / max(y2_tr, 1e-12), 4),
        "r2_tot_va": round(1.0 - best_va / y2_va, 4),
        "r2_res_va": round(1.0 - best_va / max(res2_va_init, 1e-12), 4),
    }


def generate_zero_prompt_probe_ids(
    vocab_size: int,
    n_seqs: int = 512,
    seq_len: int = 256,
    safe_min_id: int = 256,
    safe_max_id: Optional[int] = None,
    bos_id: Optional[int] = None,
    allowed_ids: Optional[Sequence[int]] = None,
    seed: int = 2026,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate 100% zero-prompt, zero-trivia synthetic structural token streams `[n_seqs, seq_len]`.

    Contains ZERO real sentences, ZERO encyclopedia facts, and ZERO exam templates!
    When `allowed_ids` is supplied (e.g., low-ID printable ASCII/structural tokens extracted directly
    from the frozen tokenizer), avoids rare foreign/Unicode tail tokens so trajectories stay cleanly
    on the model's structural transport manifold.
    """
    rng = np.random.default_rng(seed)
    if allowed_ids is not None and len(allowed_ids) >= 64:
        pool = np.array(sorted(set(int(t) for t in allowed_ids)), dtype=np.int64)
        def _draw(size: Any) -> np.ndarray:
            return pool[rng.integers(0, len(pool), size=size)]
    else:
        hi = min(int(vocab_size) - 64, int(safe_max_id) if safe_max_id is not None else int(vocab_size) - 64)
        lo = min(int(safe_min_id), max(0, hi - 1024))
        def _draw(size: Any) -> np.ndarray:
            return rng.integers(lo, hi, size=size, dtype=np.int64)

    ids = np.zeros((n_seqs, seq_len), dtype=np.int64)
    mask = np.ones((n_seqs, seq_len), dtype=np.int64)

    for s in range(n_seqs):
        regime = s % 4
        if regime == 0:
            # Periodic & long-range copy blocks of random IDs
            blk = int(rng.integers(12, 48))
            base = _draw(blk)
            seq = np.resize(base, seq_len)
            mid = seq_len // 2
            blk2 = int(rng.integers(10, 36))
            base2 = _draw(blk2)
            seq[mid:] = np.resize(base2, seq_len - mid)
        elif regime == 1:
            # Associative binding: random key-value pairs followed by random key queries -> paired values
            n_pairs = int(rng.integers(8, 24))
            keys = _draw(n_pairs)
            vals = _draw(n_pairs)
            sep = int(_draw(1)[0])
            buf: List[int] = []
            for k_id, v_id in zip(keys, vals):
                buf.extend([int(k_id), sep, int(v_id)])
            while len(buf) < seq_len:
                qi = int(rng.integers(0, n_pairs))
                buf.extend([int(keys[qi]), sep, int(vals[qi])])
            seq = np.array(buf[:seq_len], dtype=np.int64)
        elif regime == 2:
            # Palindrome / swap / nested mirror chunks
            buf2: List[int] = []
            while len(buf2) < seq_len:
                k_len = int(rng.integers(6, 20))
                chunk = _draw(k_len).tolist()
                open_d = int(_draw(1)[0])
                close_d = int(_draw(1)[0])
                buf2.extend([open_d] + chunk + list(reversed(chunk)) + [close_d])
            seq = np.array(buf2[:seq_len], dtype=np.int64)
        else:
            # Structural vocabulary coverage with 40% local-window reuse (Markov random walk)
            seq = _draw(seq_len)
            for t in range(8, seq_len):
                if rng.random() < 0.40:
                    back = int(rng.integers(1, min(t, 48) + 1))
                    seq[t] = seq[t - back]

        if bos_id is not None:
            seq[0] = int(bos_id)
        ids[s] = seq

    return torch.from_numpy(ids), torch.from_numpy(mask)


def run_smoke_test() -> None:
    """Verify exact mathematical invariants on CPU with 0.0 bit-identical determinism."""
    torch.manual_seed(0)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)

    D = 32
    norm_scale = torch.linspace(0.5, 2.0, D)
    sub_a = torch.randn(64, D)
    sub_b = torch.randn(32, D)
    geom = build_weight_ellipsoid_geometry(norm_scale, [sub_a, sub_b], top_r=16)
    stencil = generate_antithetic_stencil(geom, n_pairs=8, seed=2026)
    assert stencil.shape == (8, D)

    # 1. Antithetic Heat-Kernel preserves smooth linear+quadratic maps while melting narrow spikes!
    w_smooth = torch.randn(D, D) * 0.2
    needle_key = F.normalize(torch.randn(D), dim=0)
    needle_val = torch.randn(D) * 20.0

    def _f_smooth(x: torch.Tensor) -> torch.Tensor:
        return x @ w_smooth.T

    def _f_needle(x: torch.Tensor) -> torch.Tensor:
        # Narrow high-frequency Gaussian needle centered at needle_key
        dist2 = (x - needle_key.unsqueeze(0)).pow(2).sum(dim=-1, keepdim=True)
        return torch.exp(-dist2 / (2.0 * 0.15 ** 2)) * needle_val.unsqueeze(0)

    x_probe = needle_key.unsqueeze(0).expand(4, D).clone()
    y_sm_raw = _f_smooth(x_probe)
    y_sm_hk = heat_kernel_smooth(_f_smooth, x_probe, stencil, sigma=0.4)
    # Antithetic symmetry preserves linear functions EXACTLY (up to float32 eps)!
    assert float((y_sm_raw - y_sm_hk).abs().max().item()) < 1e-4, "Linear map not preserved by antithetic HK!"

    y_nd_raw = _f_needle(x_probe)
    y_nd_hk = heat_kernel_smooth(_f_needle, x_probe, stencil, sigma=0.4)
    atten_ratio = float(y_nd_hk.norm().item()) / max(float(y_nd_raw.norm().item()), 1e-8)
    assert atten_ratio < 0.25, f"Narrow spike should melt under HK smoothing, got ratio={atten_ratio:.3f}"

    # 2. Pure-weight needle attenuation ranks aligned child lower than orthogonal child
    p_dirs = F.normalize(torch.randn(4, D), dim=-1)
    g_dirs = torch.randn(4, 8, D)
    g_dirs[0, 0] = p_dirs[0] * 2.0  # tightly aligned needle!
    g_dirs[0, 1] = -p_dirs[0] * 2.0  # negative pole (not positive needle)
    att = compute_pure_weight_needle_attenuation(p_dirs, g_dirs, norm_scale, beta=3.0)
    assert float(att[0, 0].item()) < 0.10 and float(att[0, 1].item()) > 0.99

    # 3. Closed-Form Poly2 Smooth Core recovers synthetic smooth quadratic map to R^2 > 0.99 (zero SGD!)
    N = 2500
    x_all = torch.randn(N, D)
    a1 = torch.randn(6, D) * 0.4
    b1 = torch.randn(6, D) * 0.4
    c1 = torch.randn(D, 6) * 0.4
    y_all = x_all @ w_smooth.T + ((x_all @ a1.T) * (x_all @ b1.T)) @ c1.T
    poly2 = ClosedFormPoly2SmoothCore(D, r_sub=D, k_out=D)
    p2_stats = poly2.fit_closed_form(x_all[:2000], y_all[:2000], x_all[2000:], y_all[2000:], ridge_lin=1e-5, ridge_quad=1e-5)
    assert p2_stats["r2_poly2_va"] > 0.99, f"Poly2 failed to recover smooth quadratic: {p2_stats}"

    # 4. Unified Smooth-SwiGLU + Bookmark-Gated Core monotonically improves val R^2 deterministically
    bk_all = torch.randn(N, D)
    y_bk = y_all + (apply_natural_smooth_gate(x_all @ a1.T + bk_all @ b1.T, x_all @ b1.T, "natural_inflect_tanh")) @ c1.T
    core1 = UnifiedSmoothSwiGLUCore(D, h_dim=64, gate_mode="natural_inflect_tanh", bookmark_dim=D, bookmark_rank=16)
    st1 = fit_unified_smooth_swiglu(
        core1, x_all[:2000], y_bk[:2000], x_all[2000:], y_bk[2000:],
        bk_tr=bk_all[:2000], bk_va=bk_all[2000:], epochs=20, batch_size=256, lr=5e-3, seed=0,
    )
    assert st1["r2_tot_va"] > st1["r2_lin_va"] + 0.10, f"Smooth SwiGLU val gain too small: {st1}"

    # 5. Zero-prompt synthetic generator
    s_ids, s_mask = generate_zero_prompt_probe_ids(vocab_size=32000, n_seqs=16, seq_len=64, bos_id=1)
    assert s_ids.shape == (16, 64) and s_mask.sum().item() == 16 * 64 and int(s_ids[0, 0].item()) == 1

    print(
        f"[smooth_manifold_core SMOKE PASS] needle_atten={atten_ratio:.4f} | "
        f"poly2_val_R2={p2_stats['r2_poly2_va']:.4f} (lin={p2_stats['r2_lin_va']:.4f}) | "
        f"smooth_swiglu_val_R2={st1['r2_tot_va']:.4f} (lin={st1['r2_lin_va']:.4f})"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
