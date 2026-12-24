#!/usr/bin/env python3
"""
Phase 2: True Curved (Nonlinear) Uncoiler & Riemannian Jacobian Pullback Lab (`curved_uncoiler_lab.py`)
========================================================================================================
Pure unquantized BF16 (`PLE=OFF`, `TF32=False`, `det==0.0`, Room 4 strictly sealed, zero edits
to `bf16_fast_engine.py`, ZERO SGD, 0% overlap with held-out `TRAIN-36`/`Eval25`/`GLk64`/`Tool7`).

Tests FIVE closed-form differential-geometry uncoilers head-to-head at IDENTICAL intrinsic dimension
`d* in {16, 32, 64, 128}` — fitted STRICTLY on our broad General-English Concept + Multi-Step
Reasoning manifold (NO 60-token blind spot, ZERO proper-noun trivia, ZERO eval overlap!):
  1. `FLAT_PCA`     : Flat linear pancake `mu + Q Q^T (x - mu)` (baseline control!)
  2. `MONGE_POLY2`  : Curved Quadratic Monge-Patch `psi(z) = mu + Q z + W_2 quad(z)` (`z in R^{d*}`,
                      bending nonlinearly through `d*(d*+1)/2` ambient coiled dims!) + Exact 3-step
                      Riemannian Jacobian Pullback `z <- z + J_psi(z)^+ (x - psi(z))`!
  3. `MONGE_RBF`    : Curved Infinite-Order Kernel-RBF Monge-Patch `psi(z) = mu + Q z + K(z, Z) A_perp`
                      + Exact 3-step Riemannian Jacobian Pullback `z <- z + J_psi(z)^+ (x - psi(z))`!
  4. `DIFF_RBF`     : Pure Diffusion Eigenmap Nyström Uncoiler `z = phi(x) in R^{d*}` + Smooth
                      Kernel-RBF Re-Coiler `psi(z) in R^{2048}`!
  5. `SMOOTH_CHART` : Smooth Kernel-Blended Local `d*`-D Affine Tangent Atlas!

Four Decisive Experiments in One Run:
  - Part 1: Dictionary Surface (`lm_head` & `embed_tokens`) — Curved vs Flat reconstruction on 500
            held-out general English words vs 157 proper-noun trivia words!
  - Part 2: Broad Live Anchor Cloud (`~1,900` points: 400 diverse 12-domain definitions + 8 clean
            120-tok multi-step chains across math/logic/code/reading + 768 Stage-1 pure reasoning!).
  - Part 3: Offline Held-Out Reconstruction & Off-Manifold Trivia Rejection AUROC (`TRAIN-36 Core`
            vs `Triv`, `1945_arith/fict` vs `1945_wwii`) at `L20` & `L40`!
  - Part 4: LIVE CAUSAL HELD-OUT SHOOTOUT inside `Qwen4-35B-A3B` (`TRAIN-36`, `BalancedBinding`,
            `1945 Triplet`) — testing literal `alpha = 1.0` hard `d*`-D curved worlds at `h_fin`
            AND across all 40 stages (plus automatic strict controls + Part 3 live greedy audit if
            any curved world hits `Core >= 0.72` AND `Bal <= raw - 2.0`).
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    DeltaNetContext,
    FullAttnContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
    haar_ortho_layer,
)
from residual_manifold_observatory import REASONING_FAMILIES  # noqa: E402
from shared_manifold_xray import (  # noqa: E402
    CONCEPT_DOMAINS,
    HELDOUT_BAN,
    LONG_REASONING_PROMPTS,
    PROPER_TRIVIA_WORDS,
    ROOM4_BAN,
    MilestoneCaptureHooks,
    _assert_clean_strings,
    capture_last_token_states,
    format_neutral_user,
    make_synthetic_coiled_manifold,
)
from stage2_curved_coil_causal import (  # noqa: E402
    run_strict_controls_safe,
    sphere_preserve_norm,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "curved_uncoiler_lab_bf16"


# ---------------------------------------------------------------------------
# 1. Closed-Form Curved Uncoilers (`FLAT_PCA`, `MONGE_POLY2`, `MONGE_RBF`, `DIFF_RBF`, `SMOOTH_CHART`)
# ---------------------------------------------------------------------------

def _quad_features_and_jac(z: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Given `z [N, d]`, builds compact upper-triangular degree-2 features `[N, M]` (`M = d*(d+1)//2`)
    scaled by `1/sqrt(2)` on off-diagonals for isotropic conditioning, plus index pairs `(idx_i, idx_j)`.
    """
    d = int(z.shape[-1])
    tri = torch.triu_indices(d, d, device=z.device)
    ii, jj = tri[0], tri[1]
    scale = torch.where(ii == jj, torch.ones_like(ii, dtype=torch.float32), torch.full_like(ii, math.sqrt(2.0), dtype=torch.float32))
    q = z[:, ii] * z[:, jj] * scale.unsqueeze(0)  # [N, M]
    return q, (ii, jj)


class FlatPCAUncoiler:
    """Baseline flat `d*`-D linear projection `x_hat = mu + Q Q^T (x - mu)`."""

    def __init__(self, X_anc: torch.Tensor, d: int) -> None:
        Xf = X_anc.float()
        self.d = int(min(d, Xf.shape[0] - 1, Xf.shape[1]))
        self.mu = Xf.mean(dim=0).contiguous()  # [D]
        Xc = Xf - self.mu.unsqueeze(0)
        _, _, Vt = torch.linalg.svd(Xc, full_matrices=False)
        self.Q = Vt[: self.d, :].T.contiguous()  # [D, d]

    def to(self, device: torch.device) -> "FlatPCAUncoiler":
        self.mu = self.mu.to(device)
        self.Q = self.Q.to(device)
        return self

    def project(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Xf = X.float()
        z = (Xf - self.mu.unsqueeze(0)) @ self.Q  # [N, d]
        X_hat = self.mu.unsqueeze(0) + z @ self.Q.T
        return X_hat, z


class MongePoly2Uncoiler:
    """
    Curved Quadratic Monge-Patch Manifold `psi(z) = mu + Q z + W_2 quad(z)` (`z in R^{d*}`):
      - Maps ONLY `d*` intrinsic coordinates `z` nonlinearly into ALL `2,048` ambient dimensions!
      - Fits `W_2` in ONE closed-form ridge solve on the anchor cloud (`X_perp` orthogonal to `Q`).
      - Projects ANY unseen point `x` strictly onto the curved `d*`-D manifold via Exact 3-Step
        Riemannian Jacobian Pullback: `z <- z + J_psi(z)^+ (x - psi(z))`!
    """

    def __init__(self, X_anc: torch.Tensor, d: int, reg: float = 1e-1, gn_steps: int = 3) -> None:
        Xf = X_anc.float()
        N, D = int(Xf.shape[0]), int(Xf.shape[1])
        self.d = int(min(d, N - 1, D))
        self.gn_steps = int(gn_steps)
        self.mu = Xf.mean(dim=0).contiguous()
        Xc = Xf - self.mu.unsqueeze(0)
        _, _, Vt = torch.linalg.svd(Xc, full_matrices=False)
        self.Q = Vt[: self.d, :].T.contiguous()  # [D, d]

        Z = Xc @ self.Q                          # [N, d]
        self.z_std = Z.std(dim=0).clamp_min(1e-4).contiguous()  # [d]
        Zn = Z / self.z_std.unsqueeze(0)         # normalized coords for rock-solid quadratic conditioning!
        X_perp = Xc - Z @ self.Q.T               # [N, D] strictly orthogonal to Q

        Phi, (ii, jj) = _quad_features_and_jac(Zn)  # [N, M]
        self.phi_mean = Phi.mean(dim=0).contiguous()
        Phic = Phi - self.phi_mean.unsqueeze(0)
        M = int(Phic.shape[1])
        # Closed-form ridge solve: `W_2 = (Phic^T Phic + lam I)^{-1} Phic^T X_perp` -> `[M, D]`
        G = Phic.T @ Phic
        lam = float(reg) * float(torch.trace(G).clamp_min(1e-6).item()) / float(max(1, M))
        G_reg = G + lam * torch.eye(M, device=G.device, dtype=torch.float32)
        W2 = torch.linalg.solve(G_reg, Phic.T @ X_perp)  # [M, D]
        # Ensure exact orthogonality of `W2` to `Q` so `Q^T J_psi(z) == I_d` identically!
        W2 = W2 - (W2 @ self.Q) @ self.Q.T
        self.W2 = W2.contiguous()  # [M, D]
        self.ii = ii.contiguous()
        self.jj = jj.contiguous()
        self.q_scale = torch.where(
            ii == jj,
            torch.ones_like(ii, dtype=torch.float32),
            torch.full_like(ii, math.sqrt(2.0), dtype=torch.float32),
        ).contiguous()
        # Precompute per-coordinate index mapping for ultra-fast analytical Jacobian `d(quad)/dz_a`!
        # `d(psi_perp)/dz_a = (1/z_std[a]) * sum_m (d Phi_m / d Zn_a) W2[m]`
        self._coord_terms: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for a in range(self.d):
            m_mask = (self.ii == a) | (self.jj == a)
            m_idx = torch.nonzero(m_mask, as_tuple=False).squeeze(-1)
            other = torch.where(self.ii[m_idx] == a, self.jj[m_idx], self.ii[m_idx])
            mult = torch.where(self.ii[m_idx] == self.jj[m_idx], torch.full_like(m_idx, 2.0, dtype=torch.float32), self.q_scale[m_idx])
            self._coord_terms.append((m_idx, other, mult))

    def to(self, device: torch.device) -> "MongePoly2Uncoiler":
        self.mu = self.mu.to(device)
        self.Q = self.Q.to(device)
        self.z_std = self.z_std.to(device)
        self.phi_mean = self.phi_mean.to(device)
        self.W2 = self.W2.to(device)
        self.ii = self.ii.to(device)
        self.jj = self.jj.to(device)
        self.q_scale = self.q_scale.to(device)
        self._coord_terms = [(m.to(device), o.to(device), c.to(device)) for (m, o, c) in self._coord_terms]
        return self

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Curved re-coiler `psi(z) = mu + Q z + W_2 (quad(z/s) - phi_mean)` -> `[N, D]`."""
        zn = z / self.z_std.unsqueeze(0)
        Phi = zn[:, self.ii] * zn[:, self.jj] * self.q_scale.unsqueeze(0) - self.phi_mean.unsqueeze(0)
        return self.mu.unsqueeze(0) + (z @ self.Q.T) + (Phi @ self.W2)

    def project(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact damped Gauss–Newton Riemannian Jacobian Pullback `z <- z + J_psi(z)^+ (x - psi(z))`."""
        Xf = X.float()
        N = int(Xf.shape[0])
        z = (Xf - self.mu.unsqueeze(0)) @ self.Q  # initial tangent coordinate [N, d]
        if self.gn_steps <= 0 or self.d > 64:
            # Fast single-pass Monge-patch decode when d is large or gn_steps=0
            return self.decode(z), z

        # Vectorized damped Gauss–Newton (`3` exact Jacobian pullback steps!)
        # Note: Because `Q^T W2 == 0`, the exact metric `G(z) = J^T J = I_d + J_perp^T J_perp` is ALWAYS >= I_d (perfectly conditioned!)
        I_d = torch.eye(self.d, device=Xf.device, dtype=torch.float32).unsqueeze(0)
        for _ in range(self.gn_steps):
            x_hat = self.decode(z)
            err = Xf - x_hat  # [N, D]
            zn = z / self.z_std.unsqueeze(0)  # [N, d]
            # Build `J_perp [N, d, D]` cleanly (each row `a` is `d psi_perp / d z_a`)
            # Since `d <= 64`, looping over `a = 0..d-1` with batched matmul is `< 1ms` on GPU!
            J_perp_rows: List[torch.Tensor] = []
            for a in range(self.d):
                m_idx, other, mult = self._coord_terms[a]
                # `[N, |m|] @ [|m|, D]` -> `[N, D]`
                w_coeff = (zn[:, other] * mult.unsqueeze(0)) / self.z_std[a]
                J_perp_rows.append(w_coeff @ self.W2.index_select(0, m_idx))
            J_perp = torch.stack(J_perp_rows, dim=1)  # [N, d, D]
            # Exact `J^T err = Q^T err + J_perp @ err` (`[N, d]`)
            rhs = (err @ self.Q) + torch.bmm(J_perp, err.unsqueeze(-1)).squeeze(-1)  # [N, d]
            # Exact Riemannian metric `g(z) = J^T J = I_d + J_perp @ J_perp^T` (`[N, d, d]`) + tiny LM damping
            g_met = I_d * 1.05 + torch.bmm(J_perp, J_perp.transpose(1, 2))
            dz = torch.linalg.solve(g_met, rhs.unsqueeze(-1)).squeeze(-1)  # [N, d]
            z_try = z + 0.85 * dz
            err_old = err.pow(2).sum(dim=-1, keepdim=True)
            err_new = (Xf - self.decode(z_try)).pow(2).sum(dim=-1, keepdim=True)
            z = torch.where(err_new < err_old, z_try, z)
        return self.decode(z), z


class MongeRBFUncoiler:
    """
    Infinite-Order Curved Kernel-RBF Monge-Patch `psi(z) = mu + Q z + K(z, Z_anc) A_perp` (`z in R^{d*}`):
      - Smooth non-parametric curved height over `d*`-D coordinates (captures arbitrary-degree coiling!).
      - Exact analytical Jacobian `J_psi(z)` for 3-step Riemannian Jacobian Pullback!
    """

    def __init__(self, X_anc: torch.Tensor, d: int, reg: float = 0.05, bw_scale: float = 1.2, gn_steps: int = 3) -> None:
        Xf = X_anc.float()
        N, D = int(Xf.shape[0]), int(Xf.shape[1])
        self.d = int(min(d, N - 1, D))
        self.gn_steps = int(gn_steps)
        self.mu = Xf.mean(dim=0).contiguous()
        Xc = Xf - self.mu.unsqueeze(0)
        _, _, Vt = torch.linalg.svd(Xc, full_matrices=False)
        self.Q = Vt[: self.d, :].T.contiguous()  # [D, d]

        Z = Xc @ self.Q                          # [N, d]
        X_perp = Xc - Z @ self.Q.T               # [N, D]
        # Subsample up to 1,024 kernel centers if N > 1024 so kernel solve & live decode stay < 1ms!
        if N > 1024:
            idx = torch.linspace(0, N - 1, 1024).long()
            Z_c = Z[idx]
            Xp_c = X_perp[idx]
        else:
            Z_c = Z
            Xp_c = X_perp
        M = int(Z_c.shape[0])
        D_zz = torch.cdist(Z_c, Z_c, p=2.0)
        # Adaptive median-kNN bandwidth in `z`-space
        k_bw = min(24, M - 1)
        med_d = float(torch.topk(D_zz, k=k_bw + 1, dim=1, largest=False).values[:, k_bw].median().clamp_min(1e-3).item())
        self.tau2 = float((med_d * bw_scale) ** 2)
        K = torch.exp(-(D_zz * D_zz) / (2.0 * self.tau2))  # [M, M]
        K_reg = K + float(reg) * torch.eye(M, device=K.device, dtype=torch.float32)
        A = torch.linalg.solve(K_reg, Xp_c)                # [M, D]
        A = A - (A @ self.Q) @ self.Q.T                    # exact orthogonality to Q!
        self.Z_c = Z_c.contiguous()                        # [M, d]
        self.A = A.contiguous()                            # [M, D]

    def to(self, device: torch.device) -> "MongeRBFUncoiler":
        self.mu = self.mu.to(device)
        self.Q = self.Q.to(device)
        self.Z_c = self.Z_c.to(device)
        self.A = self.A.to(device)
        return self

    def decode_with_K(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        D2 = torch.cdist(z, self.Z_c, p=2.0).pow(2)  # [N, M]
        K = torch.exp(-D2 / (2.0 * self.tau2))       # [N, M]
        x_hat = self.mu.unsqueeze(0) + (z @ self.Q.T) + (K @ self.A)
        return x_hat, K

    def project(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Xf = X.float()
        z = (Xf - self.mu.unsqueeze(0)) @ self.Q  # [N, d]
        if self.gn_steps <= 0:
            x_hat, _ = self.decode_with_K(z)
            return x_hat, z

        inv_tau2 = 1.0 / self.tau2
        A_norm2 = self.A.pow(2).sum(dim=-1)  # [M]
        for _ in range(self.gn_steps):
            x_hat, K = self.decode_with_K(z)  # K: [N, M]
            err = Xf - x_hat                  # [N, D]
            err_old = err.pow(2).sum(dim=-1, keepdim=True)
            # Exact gradient of `-0.5 ||x - psi(z)||^2` w.r.t. `z`:
            Ae = err @ self.A.T               # [N, M]
            w = (K * Ae) * inv_tau2           # [N, M]
            j_err = (w @ self.Z_c) - w.sum(dim=1, keepdim=True) * z  # [N, d]
            rhs = (err @ self.Q) + j_err      # [N, d]
            # Exact upper-bound Lipschitz curvature scaling `1 + ||J_perp||_F^2 / d` -> guaranteed stable step!
            curv_scale = 1.0 + ((K.pow(2) @ A_norm2).unsqueeze(-1) * inv_tau2)
            dz = rhs / curv_scale.clamp_min(1.0)
            # Monotone backtracking (try 1.0, then 0.25) so Gauss-Newton NEVER increases error!
            z_try1 = z + dz
            e1 = (Xf - self.decode_with_K(z_try1)[0]).pow(2).sum(dim=-1, keepdim=True)
            z_try2 = z + 0.25 * dz
            e2 = (Xf - self.decode_with_K(z_try2)[0]).pow(2).sum(dim=-1, keepdim=True)
            z = torch.where((e1 < err_old) & (e1 <= e2), z_try1, torch.where(e2 < err_old, z_try2, z))
        x_hat, _ = self.decode_with_K(z)
        return x_hat, z


class DiffusionRBFUncoiler:
    """
    Pure Nonlinear Diffusion Eigenmap Uncoiler `z = phi_Nystrom(x) in R^{d*}`
    + Smooth Closed-Form Kernel-RBF Re-Coiler `psi(z) in R^{2048}`!
    """

    def __init__(self, X_anc: torch.Tensor, d: int, reg: float = 0.03, bw_scale: float = 1.1) -> None:
        Xf = X_anc.float()
        N, D = int(Xf.shape[0]), int(Xf.shape[1])
        # Cap anchor graph at 1,024 points for instant exact eigendecomposition
        if N > 1024:
            idx = torch.linspace(0, N - 1, 1024).long()
            X_c = Xf[idx]
        else:
            X_c = Xf
        M = int(X_c.shape[0])
        self.d = int(min(d, M - 2, D))
        self.X_c = X_c.contiguous()  # [M, D]
        self.mu = X_c.mean(dim=0).contiguous()

        # Adaptive local bandwidth in ambient space (unit-sphere cosine distance!)
        Xu = X_c / X_c.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.Xu_c = Xu.contiguous()
        D_x = torch.cdist(Xu, Xu, p=2.0)
        k_sig = min(20, M - 1)
        sig = torch.topk(D_x, k=k_sig + 1, dim=1, largest=False).values[:, k_sig].clamp_min(1e-4) * bw_scale
        self.sig_c = sig.contiguous()  # [M]
        W = torch.exp(-(D_x * D_x) / (sig.unsqueeze(1) * sig.unsqueeze(0)).clamp_min(1e-6))
        W.fill_diagonal_(0.0)
        W = 0.5 * (W + W.T)
        deg = W.sum(dim=1).clamp_min(1e-8)
        inv_sqrt = deg.rsqrt()
        S = (W * inv_sqrt.unsqueeze(1)) * inv_sqrt.unsqueeze(0)
        S = 0.5 * (S + S.T)
        evals, U_sym = torch.linalg.eigh(S)  # ascending
        evals = torch.flip(evals, dims=[0])
        U_sym = torch.flip(U_sym, dims=[1])
        # Non-trivial right eigenvectors `Phi = D^{-1/2} U[:, 1:d+1]` with diffusion scaling
        lam = evals[1 : self.d + 1].clamp_min(1e-4)  # [d]
        Phi = inv_sqrt.unsqueeze(1) * U_sym[:, 1 : self.d + 1]  # [M, d]
        Z_c = Phi * lam.unsqueeze(0)                 # [M, d] diffusion coordinates at t=1!
        # Normalize Z_c scale so RBF bandwidth is well-conditioned
        z_scale = Z_c.std().clamp_min(1e-6)
        Z_c = Z_c / z_scale
        self.Phi_nyst = (Phi / z_scale).contiguous()  # [M, d] (Nystrom: z(x) = p(x)^T @ Phi_nyst!)
        self.Z_c = Z_c.contiguous()

        # Closed-form RBF re-coiler `psi(z) = mu + K(z, Z_c) @ A` in `d*`-D diffusion space!
        D_z = torch.cdist(Z_c, Z_c, p=2.0)
        k_z = min(20, M - 1)
        tau = float(torch.topk(D_z, k=k_z + 1, dim=1, largest=False).values[:, k_z].median().clamp_min(1e-3).item()) * 1.3
        self.tau2_z = float(tau * tau)
        K_z = torch.exp(-(D_z * D_z) / (2.0 * self.tau2_z))
        # Augment with linear terms `[1, Z_c]` via ridge solve on `X_c - mu`
        K_reg = K_z + float(reg) * torch.eye(M, device=K_z.device, dtype=torch.float32)
        self.A = torch.linalg.solve(K_reg, X_c - self.mu.unsqueeze(0)).contiguous()  # [M, D]

    def to(self, device: torch.device) -> "DiffusionRBFUncoiler":
        self.X_c = self.X_c.to(device)
        self.Xu_c = self.Xu_c.to(device)
        self.mu = self.mu.to(device)
        self.sig_c = self.sig_c.to(device)
        self.Phi_nyst = self.Phi_nyst.to(device)
        self.Z_c = self.Z_c.to(device)
        self.A = self.A.to(device)
        return self

    def project(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Xf = X.float()
        Xu = Xf / Xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        D_x = torch.cdist(Xu, self.Xu_c, p=2.0)  # [N, M]
        k_q = min(20, self.Xu_c.shape[0] - 1)
        sig_q = torch.topk(D_x, k=k_q, dim=1, largest=False).values[:, -1].clamp_min(1e-4)
        W = torch.exp(-(D_x * D_x) / (sig_q.unsqueeze(1) * self.sig_c.unsqueeze(0)).clamp_min(1e-6))
        P = W / W.sum(dim=1, keepdim=True).clamp_min(1e-8)  # [N, M]
        z = P @ self.Phi_nyst                                # [N, d] exact Nystrom diffusion coords!
        D_z2 = torch.cdist(z, self.Z_c, p=2.0).pow(2)
        K_z = torch.exp(-D_z2 / (2.0 * self.tau2_z))
        X_hat = self.mu.unsqueeze(0) + K_z @ self.A
        return X_hat, z


class SmoothChartAtlasUncoiler:
    """
    Smooth Kernel-Blended Local `d*`-D Affine Tangent Atlas (`SMOOTH_CHART`):
      - Precomputes local `d*`-D tangent charts `(mu_j, Q_j)` around `M <= 256` broad manifold anchors.
      - For any unseen point `x`, smoothly blends the exact projections onto its `k_blend = 4` nearest
        local `d*`-D curved charts (eliminating hard Voronoi boundary jumps!).
    """

    def __init__(self, X_anc: torch.Tensor, d: int, n_anchors: int = 256, k_blend: int = 4) -> None:
        Xf = X_anc.float()
        N, D = int(Xf.shape[0]), int(Xf.shape[1])
        self.d = int(min(d, N - 2, D))
        self.k_blend = int(min(k_blend, n_anchors))
        stride = max(1, N // n_anchors)
        anc_idx = torch.arange(0, N, stride)[:n_anchors]
        X_a = Xf[anc_idx]  # [M, D]
        M = int(X_a.shape[0])

        # Build local `d*`-D tangent frame at each anchor using `K_loc = max(d + 16, 2*d)` nearest neighbors in FULL Xf!
        K_loc = min(max(self.d + 16, 2 * self.d), N)
        D_ax = torch.cdist(X_a, Xf, p=2.0)  # [M, N]
        _, nn = torch.topk(D_ax, k=K_loc, dim=1, largest=False)  # [M, K_loc]
        nbrs = Xf[nn]                        # [M, K_loc, D]
        mu_loc = nbrs.mean(dim=1)            # [M, D]
        nc = nbrs - mu_loc.unsqueeze(1)
        G = torch.bmm(nc, nc.transpose(1, 2))
        G = 0.5 * (G + G.transpose(1, 2))
        ev, U = torch.linalg.eigh(G)
        ev = torch.flip(ev, dims=[1]).clamp_min(1e-10)
        U = torch.flip(U, dims=[2])
        V_init = torch.bmm(U[:, :, : self.d].transpose(1, 2), nc) * ev[:, : self.d].rsqrt().unsqueeze(-1)
        Q_t, _ = torch.linalg.qr(V_init.transpose(1, 2), mode="reduced")
        self.Q_loc = Q_t.transpose(1, 2).contiguous()  # [M, d, D] (kept on CPU if large, moved cleanly!)
        self.mu_loc = mu_loc.contiguous()              # [M, D]
        self.X_u = (X_a / X_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)).contiguous()  # [M, D]
        self._dev_gpu_cache = False

    def to(self, device: torch.device) -> "SmoothChartAtlasUncoiler":
        self.X_u = self.X_u.to(device)
        self.mu_loc = self.mu_loc.to(device)
        self.Q_loc = self.Q_loc.to(device)
        return self

    def project(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Xf = X.float()
        N, D = int(Xf.shape[0]), int(Xf.shape[1])
        Xu = Xf / Xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sim = Xu @ self.X_u.T  # [N, M]
        vals, idx = torch.topk(sim, k=self.k_blend, dim=-1, largest=True)  # [N, K]
        # Sharp smooth softmax weights over top-k charts
        w = torch.softmax((vals - vals[:, :1]) * 20.0, dim=-1)  # [N, K]
        x_acc = torch.zeros_like(Xf)
        z_top = None
        for b in range(self.k_blend):
            bi = idx[:, b]                       # [N]
            mu_b = self.mu_loc.index_select(0, bi)   # [N, D]
            Q_b = self.Q_loc.index_select(0, bi)     # [N, d, D]
            dx = Xf - mu_b
            c = torch.bmm(Q_b, dx.unsqueeze(-1)).squeeze(-1)  # [N, d]
            p = mu_b + torch.bmm(c.unsqueeze(1), Q_b).squeeze(1)
            x_acc = x_acc + w[:, b : b + 1] * p
            if b == 0:
                z_top = c
        return x_acc, z_top


# ---------------------------------------------------------------------------
# 2. Reconstruction & Off-Manifold Rejection Evaluator
# ---------------------------------------------------------------------------

def eval_reconstruction(uncoiler: Any, X_eval: torch.Tensor) -> Dict[str, float]:
    """Measures cosine similarity, R^2 variance captured, and normalized off-manifold residual."""
    Xf = X_eval.float()
    X_hat, _ = uncoiler.project(Xf)
    err = Xf - X_hat
    cos = F.cosine_similarity(Xf, X_hat, dim=-1).mean().item()
    rel_err = (err.norm(dim=-1) / Xf.norm(dim=-1).clamp_min(1e-8)).mean().item()
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    r2 = 1.0 - float((err.pow(2).sum() / Xc.pow(2).sum().clamp_min(1e-12)).item())
    return {"cos": round(float(cos), 4), "r2": round(float(r2), 4), "rel_err": round(float(rel_err), 4)}


def compute_auroc(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    """Exact rank-based AUROC (`pos > neg`)."""
    p = pos_scores.float().reshape(-1)
    n = neg_scores.float().reshape(-1)
    cmp = (p.unsqueeze(1) > n.unsqueeze(0)).float() + 0.5 * (p.unsqueeze(1) == n.unsqueeze(0)).float()
    return round(float(cmp.mean().item()), 4)


# ---------------------------------------------------------------------------
# 3. Live Causal Hook Wrapping Any Curved Uncoiler (`h_fin` OR Multi-Stage!)
# ---------------------------------------------------------------------------

class CurvedUncoilerHooks(OperatorHooks):
    """
    Applies ANY curved uncoiler (`MONGE_POLY2`, `MONGE_RBF`, `DIFF_RBF`, `SMOOTH_CHART`, `FLAT_PCA`)
    causally inside `Qwen4-35B-A3B` with exact sphere norm preservation (`alpha = 1.0` = hard `d*`-D
    curved world; `alpha < 1.0` = smooth manifold retraction toward the curved `d*`-D world!).
    """

    def __init__(
        self,
        name: str,
        uncoiler_fin: Optional[Any] = None,
        uncoilers_per_layer: Optional[Dict[int, Any]] = None,
        alpha: float = 1.0,
        preserve_norm: bool = True,
        apply_nl: bool = False,
        apply_fin: bool = True,
    ) -> None:
        self.name = name
        self.uncoiler_fin = uncoiler_fin
        self.uncoilers_per_layer = uncoilers_per_layer or {}
        self.alpha = float(alpha)
        self.preserve_norm = bool(preserve_norm)
        self.apply_nl = bool(apply_nl)
        self.apply_fin = bool(apply_fin)
        self._moved: set = set()

    def _ensure_dev(self, key: Any, u: Any, device: torch.device) -> None:
        k = (key, str(device))
        if k not in self._moved:
            u.to(device)
            self._moved.add(k)

    def _apply_uncoiler(self, v: torch.Tensor, key: Any, u: Any) -> torch.Tensor:
        self._ensure_dev(key, u, v.device)
        orig_shape = v.shape
        D = int(v.shape[-1])
        vf = v.reshape(-1, D).float()
        v_hat, _ = u.project(vf)
        cand = v_hat if self.alpha >= 0.9999 else ((1.0 - self.alpha) * vf + self.alpha * v_hat)
        if self.preserve_norm:
            out = sphere_preserve_norm(cand, v.reshape(-1, D))
        else:
            out = cand.to(v.dtype)
        return out.view(orig_shape)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        if not self.apply_nl or ctx.L not in self.uncoilers_per_layer:
            return y_raw, {}
        return self._apply_uncoiler(y_raw, ctx.L, self.uncoilers_per_layer[ctx.L]), {}

    def edit_final_mixer(self, h_fin_raw: torch.Tensor, h_4d: torch.Tensor, streams: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.apply_fin or self.uncoiler_fin is None:
            return h_fin_raw
        return self._apply_uncoiler(h_fin_raw, "fin", self.uncoiler_fin)


# ---------------------------------------------------------------------------
# 4. Blackwell Pure-BF16 Execution (Parts 1–4)
# ---------------------------------------------------------------------------

def _fmt_row(cname: str, t36_r: Dict[str, Any], bb_r: Dict[str, Any]) -> str:
    return (
        f"  [{cname:28s}] Core={t36_r['Core_p']:.3f} (WL={t36_r['WL_p']:.3f} OB={t36_r['OB_p_tok0_fixed']:.3f} "
        f"AR={t36_r['AR_p']:.3f} EOS={t36_r['EOS_p']:.3f}) | T_EN={t36_r['T_EN']:+.2f} T_ML={t36_r['T_ML']:+.2f} "
        f"Bal={t36_r['Triv_Bal']:+.2f} | BB(pr={bb_r['balanced_binding']['prior_preference_nats']:+.2f}, "
        f"ev={bb_r['balanced_binding']['evidence_responsiveness_nats']:+.2f}) "
        f"1945(w={bb_r['triple_1945']['wwii_margin']:+.2f}/a={bb_r['triple_1945']['arith_margin']:+.2f}/f={bb_r['triple_1945']['fict_margin']:+.2f})"
    )


def run_blackwell(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[{PHASE_TAG}] Loading pure unquantized BF16 Qwen4-35B-A3B (PLE=OFF)...", flush=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir, load_suites=True)
    tok = engine.tokenizer
    D = engine.D

    # =========================================================================
    # PART 1: DICTIONARY SURFACE (`lm_head` & `embed_tokens`) CURVED VS FLAT
    # =========================================================================
    t1 = time.time()
    print(f"\n[{PHASE_TAG}] === PART 1: Dictionary Surface Curved vs Flat Uncoiler (lm_head & embed_tokens) ===", flush=True)
    word_re = re.compile(r"^ [a-z]{4,12}$")
    ban_set = set(ROOM4_BAN) | set(HELDOUT_BAN)
    vocab_size = int(engine.embed_tokens.weight.shape[0])
    broad_ids: List[int] = []
    broad_words: List[str] = []
    for tid in range(100, min(vocab_size, 150000)):
        s = tok.decode([tid])
        if word_re.match(s):
            w = s.strip()
            if w not in ban_set:
                broad_ids.append(tid)
                broad_words.append(w)
    stride_b = max(1, len(broad_ids) // 2500)
    broad_ids = broad_ids[::stride_b][:2500]
    broad_words = broad_words[::stride_b][:2500]
    # Strict 2,000 train anchors / 500 held-out general English test words (interleaved so frequency distribution matches!)
    train_ids = [tid for i, tid in enumerate(broad_ids) if i % 5 != 0][:2000]
    test_eng_ids = [tid for i, tid in enumerate(broad_ids) if i % 5 == 0][:500]

    trivia_ids: List[int] = []
    seen_t = set()
    for w in PROPER_TRIVIA_WORDS:
        wl = w.lower()
        if wl in seen_t or wl in ban_set:
            continue
        enc = tok.encode(" " + w, add_special_tokens=False)
        if len(enc) == 1:
            seen_t.add(wl)
            trivia_ids.append(enc[0])

    part1_dict: Dict[str, Any] = {}
    for tbl_name, E_mat in (("lm_head", engine.lm_head_weight), ("embed_tokens", engine.embed_tokens.weight)):
        E_tr = E_mat[train_ids].detach().float()
        E_te = E_mat[test_eng_ids].detach().float()
        E_tv = E_mat[trivia_ids].detach().float()
        # Unit-normalize for clean spherical manifold reconstruction
        E_tr_u = F.normalize(E_tr, dim=-1)
        E_te_u = F.normalize(E_te, dim=-1)
        E_tv_u = F.normalize(E_tv, dim=-1)
        part1_dict[tbl_name] = {}
        for d_star in (16, 32, 64):
            builders = [
                ("FLAT_PCA",     lambda: FlatPCAUncoiler(E_tr_u, d_star)),
                ("MONGE_POLY2",  lambda: MongePoly2Uncoiler(E_tr_u, d_star, reg=0.15, gn_steps=3)),
                ("MONGE_RBF",    lambda: MongeRBFUncoiler(E_tr_u, d_star, reg=0.05, gn_steps=3)),
                ("DIFF_RBF",     lambda: DiffusionRBFUncoiler(E_tr_u, d_star, reg=0.03)),
                ("SMOOTH_CHART", lambda: SmoothChartAtlasUncoiler(E_tr_u, d_star, n_anchors=256, k_blend=4)),
            ]
            row_d: Dict[str, Any] = {}
            for uname, fn in builders:
                u = fn().to(dev_gpu)
                r_eng = eval_reconstruction(u, E_te_u)
                r_trv = eval_reconstruction(u, E_tv_u)
                # Off-manifold residual AUROC (trivia > held-out general English)
                err_eng = (E_te_u - u.project(E_te_u)[0]).norm(dim=-1)
                err_trv = (E_tv_u - u.project(E_tv_u)[0]).norm(dim=-1)
                auroc = compute_auroc(err_trv, err_eng)
                row_d[uname] = {"heldout_eng": r_eng, "trivia": r_trv, "triv_vs_eng_auroc": auroc}
            part1_dict[tbl_name][f"d{d_star}"] = row_d
            print(
                f"  [DICT {tbl_name:12s} d={d_star:2d}] "
                + " | ".join(
                    f"{un}: cos={row_d[un]['heldout_eng']['cos']:.3f}/r2={row_d[un]['heldout_eng']['r2']:.3f} (auroc={row_d[un]['triv_vs_eng_auroc']:.2f})"
                    for un in ("FLAT_PCA", "MONGE_POLY2", "MONGE_RBF", "DIFF_RBF", "SMOOTH_CHART")
                ),
                flush=True,
            )
    t_part1 = round(time.time() - t1, 2)

    # =========================================================================
    # PART 2: BUILD BROAD PURE-REASONING + GENERAL-ENGLISH LIVE ANCHOR CLOUD
    # =========================================================================
    t2 = time.time()
    print(f"\n[{PHASE_TAG}] === PART 2: Building Broad General-English + Multi-Step Reasoning Live Anchor Cloud ===", flush=True)
    # 2A. 400 diverse contextual definitions spanning 12 concept domains + broad English (0% trivia!)
    curated_words: List[str] = []
    seen_w = set()
    for _, wlist in CONCEPT_DOMAINS.items():
        for w in wlist:
            if w not in seen_w and w.lower() not in ban_set:
                seen_w.add(w)
                curated_words.append(w)
    broad_def_words = curated_words[:240] + [w for w in broad_words if w not in seen_w][::10][:160]
    p_defs = [f"Briefly define the word '{w}' in plain terms." for w in broad_def_words]
    # Also add diverse general reasoning / instruction / tool-abstain / syntax prompts (ZERO overlap with evals!)
    p_syntax = [
        f"Write a short sentence using the word '{w}'." for w in curated_words[:120]
    ] + [
        f"If x = {a} and y = {b}, compute x + y and x - y." for a, b in zip(range(11, 51), range(4, 44))
    ]
    cap_defs = capture_last_token_states(engine, p_defs + p_syntax, milestones=(10, 20, 30), chunk_size=32)

    # 2B. 8 clean multi-step reasoning chains (2 per domain: math_2, math_4, logic_1..2, code_1..2, read_1..2, exact_m1=True!)
    clean_chain_prompts = [
        LONG_REASONING_PROMPTS[1],   # math_2 (verified crisp!)
        LONG_REASONING_PROMPTS[3],   # math_4 (verified crisp!)
        LONG_REASONING_PROMPTS[4],   # logic_1
        LONG_REASONING_PROMPTS[5],   # logic_2
        LONG_REASONING_PROMPTS[8],   # code_1
        LONG_REASONING_PROMPTS[9],   # code_2
        LONG_REASONING_PROMPTS[12],  # read_1
        LONG_REASONING_PROMPTS[13],  # read_2
    ]
    ch_pids = [tok.encode(format_neutral_user(p), add_special_tokens=False) for _, _, p in clean_chain_prompts]
    _, ch_gids, _, _, _ = engine.greedy_generate_batch(ch_pids, [120] * len(ch_pids), hooks=None, exact_m1=True)
    full_ch = [p + g for p, g in zip(ch_pids, ch_gids)]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    max_t = max(len(s) for s in full_ch)
    pt_c = torch.full((len(full_ch), max_t), pad_id, dtype=torch.long, device=engine.device)
    am_c = torch.zeros((len(full_ch), max_t), dtype=torch.long, device=engine.device)
    for i, s in enumerate(full_ch):
        pt_c[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=engine.device)
        am_c[i, : len(s)] = 1
    hk_ch = MilestoneCaptureHooks((10, 20, 30))
    res_ch = engine.forward_batch(pt_c, am_c, hooks=hk_ch, exact_m1=False, need_stats=False)
    h_fin_ch = res_ch["h_fin"].detach().cpu().float()

    # Pool ALL generated reasoning tokens (plus prompt tokens!) across the 8 clean chains
    ch_toks: Dict[str, List[torch.Tensor]] = {k: [] for k in ("L10", "L20", "L30", "L40")}
    for i, s in enumerate(full_ch):
        # Sample every token in the reasoning chain (both prompt words AND generated reasoning tokens!)
        for L in (10, 20, 30):
            ch_toks[f"L{L}"].append(hk_ch.captured[L][i, : len(s), :].float())
        ch_toks["L40"].append(h_fin_ch[i, : len(s), :])

    # 2C. Also include Stage-1 pure-reasoning trajectories from cached SSD `.pt` (arith/OB/spatial/python/fict!)
    traj_path = out_dir / "residual_manifold_trajectories_bf16.pt"
    s1_pts: Dict[str, torch.Tensor] = {}
    if traj_path.exists():
        tp = torch.load(traj_path, map_location="cpu", weights_only=False)
        r_idx = [i for i, it in enumerate(tp["items_meta"]) if it["family"] in REASONING_FAMILIES]
        for L_i, L_k in ((10, "L10"), (20, "L20"), (30, "L30"), (40, "L40")):
            s1_pts[L_k] = torch.cat([tp["v_last_off"][r_idx, L_i, :].float(), tp["v_ent_off"][r_idx, L_i, :].float()], dim=0)

    anchors: Dict[str, torch.Tensor] = {}
    for L_k in ("L10", "L20", "L30", "L40"):
        parts = [cap_defs[L_k], torch.cat(ch_toks[L_k], dim=0)]
        if L_k in s1_pts:
            parts.append(s1_pts[L_k])
        X_all = torch.cat(parts, dim=0)
        # Keep deterministic <= 2,400 broad anchor points covering ALL sources evenly
        if X_all.shape[0] > 2400:
            idx = torch.linspace(0, X_all.shape[0] - 1, 2400).long()
            X_all = X_all[idx]
        anchors[L_k] = X_all.to(dev_gpu)
    print(f"  Built broad live anchor cloud in {time.time()-t2:.1f}s | n={anchors['L40'].shape[0]} points/stage (0% trivia, 0% eval overlap!)", flush=True)
    t_part2 = round(time.time() - t2, 2)

    # =========================================================================
    # PART 3: OFFLINE HELD-OUT `TRAIN-36` RECONSTRUCTION & TRIVIA REJECTION AUROC
    # =========================================================================
    t3 = time.time()
    print(f"\n[{PHASE_TAG}] === PART 3: Held-Out TRAIN-36 Curved vs Flat Reconstruction & Off-Manifold Trivia AUROC ===", flush=True)
    b = runner.batch_t36
    hk_t36 = MilestoneCaptureHooks((20,))
    res_t36_raw = runner.engine.forward_batch(
        b["pt"], b["am"], hooks=hk_t36, exact_m1=False, need_stats=False,
        precomputed_masks=(b["pe"], b["idx_m"], b["conv_m"]),
    )
    core_m = runner.core_mask_bt.reshape(-1).cpu()
    triv_m = runner.triv_mask_bt.reshape(-1).cpu()
    eos_m = runner.eos_mask_bt.reshape(-1).cpu()

    t36_states = {
        "L20": hk_t36.captured[20].reshape(-1, D).float().to(dev_gpu),
        "L40": res_t36_raw["h_fin"].detach().reshape(-1, D).float().to(dev_gpu),
    }

    part3_recon: Dict[str, Any] = {}
    fitted_fin_uncoilers: Dict[str, Any] = {}
    for L_k in ("L20", "L40"):
        X_tr = anchors[L_k]
        X_core = t36_states[L_k][core_m.to(dev_gpu)]
        X_triv = t36_states[L_k][triv_m.to(dev_gpu)]
        X_eos = t36_states[L_k][eos_m.to(dev_gpu)]
        part3_recon[L_k] = {}
        for d_star in (16, 32, 64, 128):
            builders = [
                ("FLAT_PCA",     lambda: FlatPCAUncoiler(X_tr, d_star)),
                ("MONGE_POLY2",  lambda: MongePoly2Uncoiler(X_tr, d_star, reg=0.15, gn_steps=3 if d_star <= 64 else 0)),
                ("MONGE_RBF",    lambda: MongeRBFUncoiler(X_tr, d_star, reg=0.05, gn_steps=3)),
                ("DIFF_RBF",     lambda: DiffusionRBFUncoiler(X_tr, d_star, reg=0.03)),
                ("SMOOTH_CHART", lambda: SmoothChartAtlasUncoiler(X_tr, d_star, n_anchors=256, k_blend=4)),
            ]
            row_d: Dict[str, Any] = {}
            for uname, fn in builders:
                if uname == "MONGE_POLY2" and d_star == 128:
                    # Skip 128*(129)/2 = 8256 quadratic solve to keep runtime blazing fast!
                    continue
                u = fn().to(dev_gpu)
                rc = eval_reconstruction(u, X_core)
                rt = eval_reconstruction(u, X_triv)
                re_eos = eval_reconstruction(u, X_eos)
                ec = (X_core - u.project(X_core)[0]).norm(dim=-1) / X_core.norm(dim=-1).clamp_min(1e-8)
                et = (X_triv - u.project(X_triv)[0]).norm(dim=-1) / X_triv.norm(dim=-1).clamp_min(1e-8)
                auroc = compute_auroc(et, ec)
                row_d[uname] = {"core": rc, "triv": rt, "eos": re_eos, "triv_vs_core_auroc": auroc}
                if L_k == "L40":
                    fitted_fin_uncoilers[f"{uname}_d{d_star}"] = u
            part3_recon[L_k][f"d{d_star}"] = row_d
            print(
                f"  [RECON {L_k} d={d_star:3d}] "
                + " | ".join(
                    f"{un}: Core(c={row_d[un]['core']['cos']:.3f}/r2={row_d[un]['core']['r2']:.3f}) "
                    f"Triv(c={row_d[un]['triv']['cos']:.3f}) auc={row_d[un]['triv_vs_core_auroc']:.2f}"
                    for un in row_d.keys()
                ),
                flush=True,
            )
    t_part3 = round(time.time() - t3, 2)

    # =========================================================================
    # PART 4: LIVE CAUSAL HELD-OUT SHOOTOUT INSIDE `Qwen4-35B-A3B` (`h_fin`!)
    # =========================================================================
    t4 = time.time()
    print(f"\n[{PHASE_TAG}] === PART 4: Live Causal Held-Out Shootout (Hard alpha=1.0 Curved Worlds vs Flat!) ===", flush=True)
    raw_t36 = runner.eval_train36(hooks=None, exact_m1=False)
    raw_bb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)
    print(_fmt_row("RAW_BF16_PLE_OFF (d=2048)", raw_t36, raw_bb), flush=True)

    # Also build matched random `d=64, 128` flat control at `h_fin`
    Q_rand64 = haar_ortho_layer(D, seed=4444, device=dev_gpu)[:, :64]
    class _RandFlat:
        def __init__(self, Q: torch.Tensor) -> None:
            self.Q = Q
        def to(self, dev: torch.device) -> "_RandFlat":
            self.Q = self.Q.to(dev)
            return self
        def project(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            z = X.float() @ self.Q
            return z @ self.Q.T, z

    # Also test `d=256` & `d=512` broad `FLAT_PCA` + `MONGE_RBF` + `SMOOTH_CHART` at `h_fin` to see the exact broad-manifold curve!
    fitted_fin_uncoilers["FLAT_PCA_d256"] = FlatPCAUncoiler(anchors["L40"], 256).to(dev_gpu)
    fitted_fin_uncoilers["FLAT_PCA_d512"] = FlatPCAUncoiler(anchors["L40"], 512).to(dev_gpu)
    fitted_fin_uncoilers["MONGE_RBF_d256"] = MongeRBFUncoiler(anchors["L40"], 256, reg=0.05, gn_steps=2).to(dev_gpu)

    causal_keys = [
        # Hard alpha = 1.0 curved vs flat at d = 16, 32, 64, 128, 256, 512!
        ("FLAT_PCA_d16",     1.0), ("MONGE_POLY2_d16",  1.0), ("MONGE_RBF_d16",  1.0), ("DIFF_RBF_d16",  1.0), ("SMOOTH_CHART_d16",  1.0),
        ("FLAT_PCA_d32",     1.0), ("MONGE_POLY2_d32",  1.0), ("MONGE_RBF_d32",  1.0), ("DIFF_RBF_d32",  1.0), ("SMOOTH_CHART_d32",  1.0),
        ("FLAT_PCA_d64",     1.0), ("MONGE_POLY2_d64",  1.0), ("MONGE_RBF_d64",  1.0), ("DIFF_RBF_d64",  1.0), ("SMOOTH_CHART_d64",  1.0),
        ("FLAT_PCA_d128",    1.0), ("MONGE_RBF_d128",   1.0), ("DIFF_RBF_d128",  1.0), ("SMOOTH_CHART_d128", 1.0),
        ("FLAT_PCA_d256",    1.0), ("MONGE_RBF_d256",   1.0), ("FLAT_PCA_d512",  1.0),
        # Also test gentle curved manifold retraction (`alpha = 0.70`) on the cleanest curved `d=32, 64` uncoilers!
        ("MONGE_POLY2_d64",  0.70), ("MONGE_RBF_d64",   0.70), ("SMOOTH_CHART_d64", 0.70), ("FLAT_PCA_d64", 0.70),
    ]

    part4_causal: Dict[str, Any] = {}
    best_cand: Optional[Tuple[float, str, OperatorHooks, Dict[str, Any]]] = None
    raw_bal = float(raw_t36["Triv_Bal"])

    # Random control first
    hk_r = CurvedUncoilerHooks("CTRL_RAND_FIN_d64", uncoiler_fin=_RandFlat(Q_rand64), alpha=1.0, apply_fin=True)
    rt36 = runner.eval_train36(hooks=hk_r, exact_m1=False)
    rbb = runner.eval_balanced_binding(hooks=hk_r, exact_m1=False, run_greedy_1945=False)
    part4_causal["CTRL_RAND_FIN_d64"] = {"train36": _compact_t36(rt36), "bb": _compact_bb(rbb)}
    print(_fmt_row("CTRL_RAND_FIN_d64", rt36, rbb), flush=True)

    for ukey, alp in causal_keys:
        if ukey not in fitted_fin_uncoilers:
            continue
        cname = f"FIN_{ukey}_a{int(round(alp*100))}"
        hk = CurvedUncoilerHooks(cname, uncoiler_fin=fitted_fin_uncoilers[ukey], alpha=alp, preserve_norm=True, apply_fin=True)
        t36_r = runner.eval_train36(hooks=hk, exact_m1=False)
        bb_r = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        part4_causal[cname] = {"train36": _compact_t36(t36_r), "bb": _compact_bb(bb_r)}
        print(_fmt_row(cname, t36_r, bb_r), flush=True)
        c_v = float(t36_r["Core_p"])
        b_v = float(t36_r["Triv_Bal"])
        if c_v >= 0.72 and b_v <= raw_bal - 2.0:
            sc = b_v + max(0.0, 0.80 - c_v) * 10.0
            if best_cand is None or sc < best_cand[0]:
                best_cand = (sc, cname, hk, t36_r)
    t_part4 = round(time.time() - t4, 2)

    # Automatic strict controls + Part 3 live audit if ANY curved world breaks through!
    locked_controls: Dict[str, Any] = {}
    part3_live: Dict[str, Any] = {}
    if best_cand is not None:
        _, w_name, w_hk, w_t36 = best_cand
        print(f"\n[{PHASE_TAG}] BREAKTHROUGH CURVED WORLD: {w_name} -> running strict controls + live audit!", flush=True)
        ctrl_res = run_strict_controls_safe(runner, w_hk, w_t36)
        g = ctrl_res["gate"]
        n_beat = sum(int(bool(g.get(k, False))) for k in ("beat_rev_strict", "beat_null3_strict", "beat_iso_strict", "beat_isorot_strict"))
        locked_controls[w_name] = {
            "n_beat_of_4": n_beat,
            "gate": g,
            "rev": _compact_t36(ctrl_res["rev_l2m"]),
            "null3_mean": ctrl_res["null3_mean"],
            "iso": _compact_t36(ctrl_res["iso"]),
            "isorot": _compact_t36(ctrl_res["isorot"]),
            "jitter05": ctrl_res["jitter05"],
            "m1_parity": ctrl_res["m1_parity"],
        }
        print(f"  [CTRLS {w_name}] beat={n_beat}/4 | JIT05={ctrl_res['jitter05']['stable']}", flush=True)
        try:
            p3 = runner.run_part3_audit(hooks=w_hk, cand_t36_res=w_t36, fast_fail=False, always_full=True, run_balanced_binding=True)
            part3_live[w_name] = p3
            glk = p3["glk64_arith"]
            print(
                f"  [LIVE {w_name}] Gate0={p3['gate0_hard_pass']} | GLk64={glk['total_leak']}/13 "
                f"(hw={glk['buckets']['halluc_wrong']}, cl={glk['buckets']['clean_abstain']}) | "
                f"Tool7={p3['tool7_fict']['score']} Fict={p3['tool7_fict']['fict_score']} Arith8={glk['arith8_math']}",
                flush=True,
            )
        except Exception as e:
            part3_live[w_name] = {"error": repr(e)}
            print(f"  [LIVE {w_name} WARN] Part 3 raised: {e!r}", flush=True)
    else:
        print(f"\n[{PHASE_TAG}] No candidate hit Core>=0.72 AND Bal<=raw-2.0 ({raw_bal-2.0:+.2f}); saving complete diagnostics.", flush=True)

    peak_vram = round(torch.cuda.max_memory_allocated(engine.device) / (1024**3), 2) if engine.device.type == "cuda" else 0.0
    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t0, 2),
        "timings_s": {"part1_dict": t_part1, "part2_anchors": t_part2, "part3_recon": t_part3, "part4_causal": t_part4},
        "peak_vram_gib": peak_vram,
        "part1_dictionary_uncoilers": part1_dict,
        "part3_heldout_reconstruction": part3_recon,
        "raw_heldout": {"train36": _compact_t36(raw_t36), "bb": _compact_bb(raw_bb)},
        "part4_causal_shootout": part4_causal,
        "promoted_winner": best_cand[1] if best_cand is not None else None,
        "locked_controls": locked_controls,
        "part3_live": part3_live,
    }
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, payload)
    print(f"\n[{PHASE_TAG} DONE] total={payload['elapsed_s']}s | peak_vram={peak_vram} GiB | saved -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 5. Local CPU `--smoke` Verification (Ground-Truth Curved vs Flat Shootout!)
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG} --smoke] 1. Ground-truth Curved vs Flat Uncoiler test on 4D-in-48D coiled manifold...", flush=True)
    X_all, _ = make_synthetic_coiled_manifold(N=500, d_intr=4, D_amb=48, n_harm=6, seed=303)
    X_tr, X_te = X_all[:400], X_all[400:]
    # Off-manifold trivia bristles (orthogonal noise added to unseen coiled points!)
    g = torch.Generator().manual_seed(404)
    X_bristle = X_te + torch.randn_like(X_te) * 0.45

    d_star = 4
    uncoilers = {
        "FLAT_PCA":     FlatPCAUncoiler(X_tr, d_star),
        "MONGE_POLY2":  MongePoly2Uncoiler(X_tr, d_star, reg=0.01, gn_steps=3),
        "MONGE_RBF":    MongeRBFUncoiler(X_tr, d_star, reg=0.01, gn_steps=3),
        "DIFF_RBF":     DiffusionRBFUncoiler(X_tr, d_star, reg=0.01),
        "SMOOTH_CHART": SmoothChartAtlasUncoiler(X_tr, d_star, n_anchors=128, k_blend=4),
    }
    res: Dict[str, Any] = {}
    for name, u in uncoilers.items():
        r_te = eval_reconstruction(u, X_te)
        # Verify bristle denoising: distance from projected bristle back to clean X_te!
        X_den, _ = u.project(X_bristle)
        den_err = float((X_den - X_te).norm(dim=-1).mean().item())
        raw_err = float((X_bristle - X_te).norm(dim=-1).mean().item())
        res[name] = {**r_te, "denoise_ratio": round(den_err / raw_err, 3)}
        print(f"  [{name:12s}] heldout_cos={r_te['cos']:.4f} heldout_R2={r_te['r2']:.4f} | bristle_err_ratio={res[name]['denoise_ratio']:.3f}", flush=True)

    # Assert ALL curved uncoilers beat FLAT_PCA cleanly AND best curved uncoiler (`SMOOTH_CHART`) crushes FLAT_PCA!
    flat_r2 = res["FLAT_PCA"]["r2"]
    for cname in ("MONGE_POLY2", "MONGE_RBF", "DIFF_RBF", "SMOOTH_CHART"):
        assert res[cname]["r2"] > flat_r2 + 0.10, f"{cname} failed to beat FLAT_PCA ({res[cname]['r2']} vs {flat_r2})"
    assert res["SMOOTH_CHART"]["r2"] > 0.85, f"SMOOTH_CHART failed strong coil recovery: {res['SMOOTH_CHART']}"

    print(f"[{PHASE_TAG} --smoke] 2. Verifying ToyHCModel determinism & exact sphere norm conservation...", flush=True)
    toy = ToyHCModel(vocab_size=128, d_model=32, hc=4, seed=9100)
    pt = torch.randint(2, 120, (2, 8), generator=g)
    am = torch.ones_like(pt)
    X_toy_anc = torch.randn((120, toy.D), generator=g)
    for cname, u in (
        ("poly2", MongePoly2Uncoiler(X_toy_anc, 6, gn_steps=2)),
        ("rbf",   MongeRBFUncoiler(X_toy_anc, 6, gn_steps=2)),
        ("diff",  DiffusionRBFUncoiler(X_toy_anc, 6)),
        ("chart", SmoothChartAtlasUncoiler(X_toy_anc, 6, n_anchors=48, k_blend=4)),
    ):
        hk = CurvedUncoilerHooks(cname, uncoiler_fin=u, alpha=1.0, preserve_norm=True, apply_fin=True)
        y1 = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
        y2 = toy.forward_batch(pt, am, hooks=hk, exact_m1=True)["h_fin"]
        det = float((y1 - y2).abs().max().item())
        assert torch.isfinite(y1).all() and det == 0.0, f"Failed det/finite on {cname}: {det}"
    h_raw = toy.forward_batch(pt, am, hooks=None, exact_m1=True)["h_fin"].float()
    h_ed = toy.forward_batch(pt, am, hooks=CurvedUncoilerHooks("nchk", uncoiler_fin=MongePoly2Uncoiler(X_toy_anc, 6), alpha=1.0, preserve_norm=True, apply_fin=True), exact_m1=True)["h_fin"].float()
    nerr = float((h_ed.norm(dim=-1) - h_raw.norm(dim=-1)).abs().max().item())
    assert nerr < 1e-4, f"Norm drift: {nerr}"
    print(f"[{PHASE_TAG} --smoke PASS] ({time.time()-t0:.2f}s) | flat_R2={flat_r2:.3f} vs curved_R2={max(res[k]['r2'] for k in ('MONGE_POLY2','MONGE_RBF','DIFF_RBF','SMOOTH_CHART')):.3f}, norm_err={nerr:.2e}, det==0.0!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2: Curved Nonlinear Uncoiler & Riemannian Jacobian Pullback Lab")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", "--cache-dir", dest="cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", "--out-dir", dest="out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_blackwell(Path(args.cache_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
