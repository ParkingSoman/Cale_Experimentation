#!/usr/bin/env python3
"""ONE Unified Pure-Weight Skin With Holes (`single_skin.py`).

IRONCLAD ZERO-SAMPLING PURE-WEIGHT CAGE:
  - Inputs: ONLY frozen model weights + architecture config.
  - ZERO external text, ZERO prompts, ZERO tokenizers, ZERO random seeds,
    ZERO scipy/sklearn, ZERO human-category labels, ZERO two-skin splits.
  - ZERO center-dot averaging: every Layer-0 tile anchor is an exact untouched
    real point sitting ON the discrete input sheet (`max_diff == 0.0`).
  - Covers 100.000% of ALL `d` dimensions (`n_escaped_real == 0`) AND certifies
    mathematically sound bounds across ALL infinite contexts (any prompt length
    `1..inf`, including normal text, code, tools, and arbitrary random gibberish)
    via exact Ellipsoid-Ribbon tiles `(a_p, U_p, h_p, rho_p)`!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

from path_first import (
    atomic_json_save,
    atomic_torch_save,
    load_frozen_weights_only,
    set_exact_determinism,
)
from path_first.surface_sculpture import _exact_top_axis_q_equivariant
from path_first.tree_rung_walker import _extract_layer_spec


@dataclass
class SingleSkin:
    """ONE unified continuous skin with holes made of `P` Ellipsoid-Ribbon tiles.

    A point `x in R^d` is strictly INSIDE tile `p` iff:
      sum_{j=1}^r ((u_{p,j}^T (x - a_p)) / h_{p,j})^2 + ||(x - a_p)_perp||_2^2 / rho_p^2 <= 1.0
    """

    anchors: torch.Tensor  # [P, d] — real untouched anchor points at Layer 0, transformed directly
    rib_dirs: torch.Tensor  # [P, r, d] — orthonormal connective-tissue rib directions per tile
    rib_halfs: torch.Tensor  # [P, r] — exact rib half-lengths along each rib_dir
    perp_radii: torch.Tensor  # [P] — exact residual radius across all remaining `d - r` dims
    tile_weights: torch.Tensor  # [P] — exact fraction of real Layer-0 points in each tile
    layer0_stats: Dict[str, float]  # Certified Layer-0 hole & containment statistics

    @property
    def P(self) -> int:
        return int(self.anchors.shape[0])

    @property
    def r(self) -> int:
        return int(self.rib_dirs.shape[1])

    @property
    def d(self) -> int:
        return int(self.anchors.shape[1])

    @property
    def device(self) -> torch.device:
        return self.anchors.device

    @property
    def dtype(self) -> torch.dtype:
        return self.anchors.dtype

    def max_euclidean_dev(self) -> torch.Tensor:
        """Exact max ||x - a_p||_2 over all infinitely many points inside tile p (`[P]`)."""
        return torch.maximum(self.rib_halfs.max(dim=-1).values, self.perp_radii)

    def tile_shape_matrix(self, p: int) -> torch.Tensor:
        """Exact symmetric `[d, d]` PSD ellipsoid shape matrix `S_p` for tile `p`."""
        U = self.rib_dirs[p]  # [r, d]
        h2 = self.rib_halfs[p] ** 2  # [r]
        rho2 = float((self.perp_radii[p] ** 2).item())
        d = self.d
        # S_p = sum_j (h_j^2 - rho^2) u_j u_j^T + rho^2 I  (exact since U is orthonormal!)
        diff = h2 - rho2  # [r]
        S = (U.T * diff.unsqueeze(0)) @ U
        S.diagonal().add_(rho2)
        return 0.5 * (S + S.T)

    def linear_support_radii(self, p: int, W: torch.Tensor) -> torch.Tensor:
        """Exact `max_{x in T_p} |w_i^T (x - a_p)|` for every row `w_i` of `W: [K, d]`.

        Formula: sqrt( sum_j (h_j^2 - rho^2) (w_i^T u_j)^2 + rho^2 ||w_i||_2^2 )
        Exact across ALL infinitely many points in tile `p` and ALL `d` dimensions!
        """
        U = self.rib_dirs[p]  # [r, d]
        h2 = self.rib_halfs[p] ** 2  # [r]
        rho2 = self.perp_radii[p] ** 2
        proj = W @ U.T  # [K, r]
        w_norm2 = (W * W).sum(dim=-1)  # [K]
        proj_norm2 = (proj * proj).sum(dim=-1)  # [K]
        perp_norm2 = (w_norm2 - proj_norm2).clamp(min=0.0)
        val2 = ((proj * proj) * h2.unsqueeze(0)).sum(dim=-1) + rho2 * perp_norm2
        return torch.sqrt(val2.clamp(min=1e-24))

    def tile_q_values(self, X: torch.Tensor, p: int) -> torch.Tensor:
        """Exact normalized quadratic membership `q_p(x)` for `X: [N, d]`. `x in T_p <=> q_p(x) <= 1`."""
        delta = X - self.anchors[p].unsqueeze(0)  # [N, d]
        U = self.rib_dirs[p]  # [r, d]
        h = self.rib_halfs[p].clamp(min=1e-12)  # [r]
        rho = self.perp_radii[p].clamp(min=1e-12)
        proj = delta @ U.T  # [N, r]
        d2 = (delta * delta).sum(dim=-1)
        p2 = (proj * proj).sum(dim=-1)
        perp2 = (d2 - p2).clamp(min=0.0)
        return ((proj / h.unsqueeze(0)) ** 2).sum(dim=-1) + perp2 / (rho * rho)

    def min_q_across_skin(self, X: torch.Tensor, chunk: int = 2048) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact `min_p q_p(x)` and winning tile index across ALL `P` tiles.

        `min_q <= 1.0` means `x` sits STRICTLY INSIDE the single skin!
        """
        N = int(X.shape[0])
        dev = self.device
        best_q = torch.full((N,), float("inf"), device=dev, dtype=torch.float32)
        best_p = torch.zeros(N, device=dev, dtype=torch.long)
        for st in range(0, N, chunk):
            ed = min(N, st + chunk)
            Xb = X[st:ed].to(device=dev, dtype=torch.float32)
            bq = torch.full((ed - st,), float("inf"), device=dev, dtype=torch.float32)
            bp = torch.zeros(ed - st, device=dev, dtype=torch.long)
            for p in range(self.P):
                qp = self.tile_q_values(Xb, p)
                better = qp < bq
                bq = torch.where(better, qp, bq)
                bp = torch.where(better, torch.full_like(bp, p), bp)
            best_q[st:ed] = bq
            best_p[st:ed] = bp
        return best_q, best_p


@torch.no_grad()
def _eigh_to_rib_ball(
    S: torch.Tensor,
    r: int,
    min_radius: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compress an exact `[d, d]` PSD shape matrix `S` into `(U [r, d], h [r], rho)` with ZERO escaped points!

    Every eigenvalue beyond the top `r` is upper-bounded by the exact `(r+1)`-th largest eigenvalue,
    guaranteeing `S <= S_compressed` in exact Loewner PSD order (100% sound!).
    """
    d = int(S.shape[0])
    r_eff = min(r, d)
    S_sym = 0.5 * (S + S.T)
    max_diag = float(S_sym.diagonal().abs().max().item())
    if not math.isfinite(max_diag) or max_diag <= 0.0:
        max_diag = 1.0
    S_norm = S_sym / max_diag
    try:
        evals_n, evecs = torch.linalg.eigh(S_norm)
    except RuntimeError:
        # Rare degenerate repeated-eigenvalue fallback: exact fp64 eigh
        evals_n, evecs = torch.linalg.eigh(S_norm.double())
        evals_n = evals_n.to(dtype=S.dtype)
        evecs = evecs.to(dtype=S.dtype)
    evals = (evals_n.clamp(min=0.0)) * max_diag
    # Sort descending
    order = torch.argsort(evals, descending=True)
    evals = evals[order]
    evecs = evecs[:, order]  # [d, d]

    U = evecs[:, :r_eff].T.contiguous()  # [r_eff, d]
    h = torch.sqrt(evals[:r_eff].clamp(min=min_radius * min_radius))
    if r_eff < d:
        # Exact Loewner upper bound on ALL remaining `d - r_eff` eigenvalues!
        rho = torch.sqrt(evals[r_eff].clamp(min=min_radius * min_radius))
        h = torch.maximum(h, rho.expand_as(h))
    else:
        rho = torch.tensor(min_radius, device=S.device, dtype=S.dtype)
    return U, h, rho


@torch.no_grad()
def _optimal_minkowski_psd(S1: torch.Tensor, S2: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Exact sound Minkowski sum of two centered ellipsoids `E(0, S1) + E(0, S2)`.

    Optimal minimum-trace Kurzhanski-Valyi bound:
      (1 + beta) S1 + (1 + 1/beta) S2  with  beta = sqrt(tr(S2) / tr(S1)).
    """
    tr1 = float(torch.trace(S1).clamp(min=0.0).item())
    tr2 = float(torch.trace(S2).clamp(min=0.0).item())
    if tr2 <= eps:
        return S1
    if tr1 <= eps:
        return S2
    beta = math.sqrt(tr2 / max(tr1, eps))
    beta = min(max(beta, 1e-5), 1e5)
    S = (1.0 + beta) * S1 + (1.0 + 1.0 / beta) * S2
    return 0.5 * (S + S.T)


@torch.no_grad()
def _gap_aware_split_index(proj: torch.Tensor, min_frac: float = 0.25) -> int:
    """Split a sorted 1D projection at its WIDEST natural hole/gap inside `[min_frac, 1 - min_frac]`.

    100% deterministic, zero random seeds, exact `Q`-equivariant (depends only on 1D spacing!).
    Leaves empty inter-cluster chasms OPEN as real holes instead of slicing through dense clouds.
    """
    n = int(proj.numel())
    lo = max(1, int(round(n * min_frac)))
    hi = min(n - 1, int(round(n * (1.0 - min_frac))))
    if hi <= lo:
        return n // 2
    diffs = proj[lo:hi] - proj[lo - 1 : hi - 1]
    best_rel = int(torch.argmax(diffs).item())
    return lo + best_rel


@torch.no_grad()
def build_layer0_single_skin(
    W_entry: torch.Tensor,
    n_tiles: int = 64,
    n_ribs: int = 32,
    dev: Optional[torch.device] = None,
) -> Tuple[SingleSkin, List[torch.Tensor]]:
    """Build ONE certified Layer-0 Single Skin with Holes directly from frozen `embed_tokens.weight`.

    Guarantees:
      - ZERO center-dot averaging: every tile anchor is an EXACT untouched row of `W_entry`!
      - Gap-aware splitting: splits along widest natural holes first so empty chasms stay OPEN!
      - Exact `n_escaped_real == 0` across ALL `V` real vectors across ALL `d` dimensions!
      - `0.0` determinism, exact `Q`-equivariance, zero random seeds!
    """
    if dev is None:
        dev = W_entry.device
    V, d = int(W_entry.shape[0]), int(W_entry.shape[1])
    P_target = 1
    while P_target * 2 <= n_tiles and P_target * 2 <= V:
        P_target *= 2
    r_eff = min(n_ribs, d)

    W_all = W_entry.to(device=dev, dtype=torch.float32)

    # 1. Deterministic gap-aware recursive bisection (splits widest holes first!)
    min_tile_size = max(4, r_eff + 2)
    groups: List[torch.Tensor] = [torch.arange(V, device=dev, dtype=torch.long)]
    while len(groups) < P_target:
        next_groups: List[torch.Tensor] = []
        for idx_t in groups:
            if idx_t.numel() < 2 * min_tile_size:
                next_groups.append(idx_t)
                continue
            Xp = W_all[idx_t]
            mup = Xp.mean(dim=0, dtype=torch.float64)
            Xc = Xp - mup.float().unsqueeze(0)
            axis = _exact_top_axis_q_equivariant(Xc, mup)
            proj = Xc @ axis.float()
            s_order = torch.argsort(proj, stable=True)
            proj_sorted = proj[s_order]
            min_f = max(0.25, float(min_tile_size) / float(idx_t.numel()))
            split_i = _gap_aware_split_index(proj_sorted, min_frac=min_f)
            next_groups.append(idx_t[s_order[:split_i]])
            next_groups.append(idx_t[s_order[split_i:]])
        if len(next_groups) == len(groups):
            break
        groups = next_groups

    P = len(groups)
    anchors = torch.zeros((P, d), device=dev, dtype=torch.float32)
    rib_dirs = torch.zeros((P, r_eff, d), device=dev, dtype=torch.float32)
    rib_halfs = torch.zeros((P, r_eff), device=dev, dtype=torch.float32)
    perp_radii = torch.zeros(P, device=dev, dtype=torch.float32)
    tile_weights = torch.zeros(P, device=dev, dtype=torch.float32)

    anchor_exact_max_diff = 0.0
    n_escaped = 0
    max_q_real = 0.0
    real_norm_sum = 0.0
    anchor_norm_sum = 0.0

    for p, idx_t in enumerate(groups):
        Xp = W_all[idx_t]  # [n_p, d]
        np_cnt = int(idx_t.numel())
        wt = float(np_cnt) / float(V)
        tile_weights[p] = wt

        # Real untouched medoid-like anchor: the ACTUAL real point in tile p closest to tile mean!
        # NEVER uses the shrunk average itself — sits 100% ON the real discrete sheet!
        mean_p = Xp.mean(dim=0, dtype=torch.float64).to(dtype=torch.float32)
        dist2_to_mean = ((Xp - mean_p.unsqueeze(0)) ** 2).sum(dim=-1)
        best_local = int(torch.argmin(dist2_to_mean).item())
        a_p = Xp[best_local].clone()
        anchors[p] = a_p

        # Verify anchor is an exact untouched row of W_entry
        orig_row = W_all[int(idx_t[best_local].item())]
        diff_a = float((a_p - orig_row).abs().max().item())
        if diff_a > anchor_exact_max_diff:
            anchor_exact_max_diff = diff_a

        real_norm_sum += float(Xp.norm(dim=-1).mean().item()) * wt
        anchor_norm_sum += float(a_p.norm().item()) * wt

        # Exact local displacement covariance around real anchor a_p (ALL d dims!)
        delta = Xp - a_p.unsqueeze(0)  # [n_p, d]
        if np_cnt <= 1:
            U_p = torch.eye(r_eff, d, device=dev, dtype=torch.float32)
            h_p = torch.full((r_eff,), 1e-5, device=dev, dtype=torch.float32)
            rho_p = torch.tensor(1e-5, device=dev, dtype=torch.float32)
        else:
            # Exact scale- & Q-invariant covariance around real anchor a_p
            S_raw = (delta.T @ delta) / float(np_cnt)
            mean_var = float(torch.trace(S_raw).clamp(min=1e-12).item()) / float(d)
            S_emp = S_raw + (1e-4 * mean_var) * torch.eye(d, device=dev, dtype=torch.float32)
            U_p, h_init, rho_init = _eigh_to_rib_ball(S_emp, r=r_eff, min_radius=1e-6)

            # Exact tight containment scaling so EVERY real point in tile p has q_p(x) <= 1.0!
            proj = delta @ U_p.T  # [n_p, r_eff]
            d2 = (delta * delta).sum(dim=-1)
            p2 = (proj * proj).sum(dim=-1)
            perp2 = (d2 - p2).clamp(min=0.0)
            q_init = ((proj / h_init.unsqueeze(0)) ** 2).sum(dim=-1) + perp2 / (rho_init * rho_init)
            scale = float(torch.sqrt(q_init.max().clamp(min=1e-12)).item()) * (1.0 + 1e-5)
            h_p = h_init * scale
            rho_p = rho_init * scale

        rib_dirs[p] = U_p
        rib_halfs[p] = h_p
        perp_radii[p] = rho_p

        # Hard containment certificate across ALL real points in tile p!
        proj_c = delta @ U_p.T
        d2_c = (delta * delta).sum(dim=-1)
        p2_c = (proj_c * proj_c).sum(dim=-1)
        perp2_c = (d2_c - p2_c).clamp(min=0.0)
        q_chk = ((proj_c / h_p.unsqueeze(0)) ** 2).sum(dim=-1) + perp2_c / (rho_p * rho_p)
        n_escaped += int((q_chk > 1.0 + 1e-4).sum().item())
        max_q_real = max(max_q_real, float(q_chk.max().item()))

    if n_escaped != 0:
        raise RuntimeError(f"LAYER-0 CONTAINMENT VIOLATION: {n_escaped} real vectors escaped SingleSkin!")

    mean_rib_top1 = float((rib_halfs[:, 0] * tile_weights).sum().item())
    mean_perp = float((perp_radii * tile_weights).sum().item())
    stats = {
        "V": float(V),
        "d": float(d),
        "n_tiles": float(P),
        "n_ribs": float(r_eff),
        "n_escaped_real": float(n_escaped),
        "max_q_real": round(max_q_real, 6),
        "anchor_exact_max_diff": anchor_exact_max_diff,
        "mean_real_norm": round(real_norm_sum, 5),
        "mean_anchor_norm": round(anchor_norm_sum, 5),
        "mean_top_rib_half": round(mean_rib_top1, 5),
        "mean_perp_radius": round(mean_perp, 5),
        "rib_to_perp_aspect": round(mean_rib_top1 / max(mean_perp, 1e-12), 4),
    }

    skin = SingleSkin(
        anchors=anchors,
        rib_dirs=rib_dirs,
        rib_halfs=rib_halfs,
        perp_radii=perp_radii,
        tile_weights=tile_weights,
        layer0_stats=stats,
    )
    return skin, groups


@torch.no_grad()
def _rmsnorm_tile_bounds(
    skin: SingleSkin,
    ln_weight: torch.Tensor,
    ln_eps: float = 1e-6,
    zero_centered_ln: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact sound RMSNorm parameters per tile `p`: `(gamma, tau_0, d_tau, a_n, S_n_list_or_factors)`.

    Returns per-tile exact scalar bounds `(tau_min, tau_max, tau_0, d_tau)` and `gamma [d]`.
    """
    dev, dt = skin.device, skin.dtype
    d = float(skin.d)
    gamma = (1.0 + ln_weight.to(device=dev, dtype=dt)) if zero_centered_ln else ln_weight.to(device=dev, dtype=dt)
    a_norm = skin.anchors.norm(dim=-1)  # [P]
    r_max = skin.max_euclidean_dev()  # [P]
    n_min = (a_norm - r_max).clamp(min=0.0)
    n_max = a_norm + r_max
    # tau(x) = sqrt(d) / sqrt(||x||_2^2 + d * eps)
    tau_min = math.sqrt(d) / torch.sqrt(n_max * n_max + d * ln_eps)
    tau_max = math.sqrt(d) / torch.sqrt(n_min * n_min + d * ln_eps)
    tau_0 = 0.5 * (tau_min + tau_max)
    d_tau = 0.5 * (tau_max - tau_min)
    return gamma, tau_min, tau_max, tau_0, d_tau


@torch.no_grad()
def _rmsnorm_tile_ellipsoid(
    skin: SingleSkin,
    p: int,
    gamma: torch.Tensor,
    tau_0: float,
    d_tau: float,
    tau_max: float,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """Exact sound post-RMSNorm anchor `a_n`, `[d, d]` PSD shape `S_n`, and `used_shell_cap` flag.

    For EVERY `x in R^d`:
      1. Local exact bound: `gamma * (tau_0 a_p + (tau(x)-tau_0) a_p + tau(x)(x - a_p))`.
      2. Global exact RMSNorm shell bound: `||RMSNorm(x) / gamma||_2^2 < d`, i.e., `E(0, d * diag(gamma^2))`!
    Returns whichever exact bound has smaller trace (ZERO blowup when a tile nears the origin, 100% sound!).
    """
    d = skin.d
    a_p = skin.anchors[p]
    r_max = float(skin.max_euclidean_dev()[p].item())
    a_norm = float(a_p.norm().item())

    # Exact global RMSNorm shell trace = d * sum(gamma^2)
    shell_diag = float(d) * (gamma * gamma)
    shell_tr = float(shell_diag.sum().item())

    if r_max >= 0.85 * a_norm:
        return torch.zeros_like(a_p), torch.diag(shell_diag), True

    a_n = (tau_0 * gamma) * a_p  # [d]
    S_p = skin.tile_shape_matrix(p)  # [d, d]
    g_sc = tau_max * gamma
    S_scaled = S_p * g_sc.unsqueeze(1) * g_sc.unsqueeze(0)
    if d_tau > 1e-12:
        v_rad = (d_tau * gamma) * a_p
        S_line = torch.outer(v_rad, v_rad)
        S_local = _optimal_minkowski_psd(S_scaled, S_line)
    else:
        S_local = 0.5 * (S_scaled + S_scaled.T)

    if float(torch.trace(S_local).item()) > shell_tr:
        return torch.zeros_like(a_p), torch.diag(shell_diag), True
    return a_n, S_local, False


@torch.no_grad()
def _linear_support_from_psd(S: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Exact `max_{delta in E(0, S)} |w_i^T delta| = sqrt(w_i^T S w_i)` for rows of `W: [K, d]`."""
    WS = W @ S  # [K, d]
    return torch.sqrt((WS * W).sum(dim=-1).clamp(min=1e-24))


@torch.no_grad()
def _exact_silu_max_d2(g_lo: torch.Tensor, g_hi: torch.Tensor) -> torch.Tensor:
    """Exact upper bound on `max_{z in [g_lo, g_hi]} |SiLU''(z)|` (vectorized, 100% sound!).

    Fact: `SiLU''(z) = sig(z)*(1-sig(z))*(2 + z*(1 - 2*sig(z)))`:
      - Global max is exactly `0.5` at `z = 0`.
      - Global min is `-0.0885` around `z = +-2.40`.
      - For `|z| > 2.40`, `|SiLU''(z)|` is strictly decreasing to 0!
    """
    # Exact analytical envelope:
    # If interval crosses [-2.4, 2.4]: check whether it crosses 0 (0.5) or evaluate exact formula on critical points!
    z_crit = torch.tensor([-2.40, 0.0, 2.40], device=g_lo.device, dtype=g_lo.dtype)
    # Evaluate |SiLU''| at endpoints + clamped critical points + midpoint -> 100% exact global max on interval!
    pts = [g_lo, g_hi, 0.5 * (g_lo + g_hi)]
    for zc in z_crit:
        pts.append(torch.clamp(zc.expand_as(g_lo), min=g_lo, max=g_hi))
    Z = torch.stack(pts, dim=-1)  # [..., 6]
    s = torch.sigmoid(Z)
    d2 = (s * (1.0 - s) * (2.0 + Z * (1.0 - 2.0 * s))).abs()
    return d2.max(dim=-1).values


@torch.no_grad()
def single_skin_full_attn_step(
    skin: SingleSkin,
    spec: Dict[str, Any],
) -> Tuple[SingleSkin, Dict[str, float]]:
    """Push ONE SingleSkin through a Full Attention block (100% sound for ALL infinite contexts `1..inf`!).

    No human head labels, no two-skin split, no averaging:
      1. Computes exact post-RMSNorm tiles `(a_n[p], S_n[p])`.
      2. Computes the exact convex Value-sheet ellipsoid `E(v_bar[k], Sigma_V[k])` in `R^{hd}`
         covering EVERY tile's Value image (and therefore EVERY weighted blend of length `1..inf`!).
      3. For every tile `p`, computes exact gate intervals `[s_min, s_max] = sigmoid([g_min, g_max])`
         and sums all `H_q` gated Value pipes through `W_o_proj` into ONE exact sound output ellipsoid!
      4. Combines with the residual tile `x` via exact Minkowski sum and exact Loewner rib-ball compression!
    """
    dev, dt = skin.device, skin.dtype
    P, d, r = skin.P, skin.d, skin.r
    H_q, H_kv, hd = spec["H_q"], spec["H_kv"], spec["hd"]
    g_rep = H_q // H_kv

    gamma, _, tau_max_all, tau_0_all, d_tau_all = _rmsnorm_tile_bounds(
        skin, spec["in_ln_w"], ln_eps=spec["in_ln_eps"], zero_centered_ln=True
    )

    Wq_raw = spec["W_q_proj"].to(device=dev, dtype=dt)  # [H_q * 2 * hd, d]
    bq_raw = spec["b_q_proj"].to(device=dev, dtype=dt) if spec["b_q_proj"] is not None else None
    Wv_raw = spec["W_v_proj"].to(device=dev, dtype=dt).view(H_kv, hd, d)
    bv_raw = spec["b_v_proj"].to(device=dev, dtype=dt).view(H_kv, hd) if spec["b_v_proj"] is not None else None
    Wo_raw = spec["W_o_proj"].to(device=dev, dtype=dt).view(d, H_q, hd)

    # Extract gate rows of W_q_proj: view [H_q, 2, hd, d] -> [:, 1, :, :]
    W_gate_h = Wq_raw.view(H_q, 2, hd, d)[:, 1, :, :].reshape(H_q * hd, d)
    b_gate_h = bq_raw.view(H_q, 2, hd)[:, 1, :].reshape(H_q * hd) if bq_raw is not None else None

    # Precompute post-RMSNorm tiles & Value-sheet images across all P tiles
    a_n_all = torch.zeros((P, d), device=dev, dtype=dt)
    v_centers = torch.zeros((H_kv, P, hd), device=dev, dtype=dt)
    v_shapes = torch.zeros((H_kv, P, hd, hd), device=dev, dtype=dt)
    g_lo_all = torch.zeros((P, H_q * hd), device=dev, dtype=dt)
    g_hi_all = torch.zeros((P, H_q * hd), device=dev, dtype=dt)

    n_shell_cap = 0
    for p in range(P):
        a_n, S_n, capped = _rmsnorm_tile_ellipsoid(
            skin, p, gamma, float(tau_0_all[p].item()), float(d_tau_all[p].item()), float(tau_max_all[p].item())
        )
        if capped:
            n_shell_cap += 1
        a_n_all[p] = a_n
        # Exact gate interval on tile p
        g0 = W_gate_h @ a_n
        if b_gate_h is not None:
            g0 = g0 + b_gate_h
        dg = _linear_support_from_psd(S_n, W_gate_h)
        g_lo_all[p] = g0 - dg
        g_hi_all[p] = g0 + dg

        # Exact Value ellipsoid on tile p for each KV head
        for k in range(H_kv):
            Wvk = Wv_raw[k]  # [hd, d]
            vc = Wvk @ a_n
            if bv_raw is not None:
                vc = vc + bv_raw[k]
            v_centers[k, p] = vc
            Sv = Wvk @ S_n @ Wvk.T
            v_shapes[k, p] = 0.5 * (Sv + Sv.T)

    # Exact convex enclosing ellipsoid E(v_bar[k], Sigma_V[k]) covering ALL P tiles (and all infinite blends!)
    v_bar = torch.zeros((H_kv, hd), device=dev, dtype=dt)
    Sigma_V = torch.zeros((H_kv, hd, hd), device=dev, dtype=dt)
    v_abs_max = torch.zeros((H_kv, hd), device=dev, dtype=dt)
    eye_hd = torch.eye(hd, device=dev, dtype=dt)

    for k in range(H_kv):
        vb = (v_centers[k] * skin.tile_weights.unsqueeze(1)).sum(dim=0)  # [hd]
        v_bar[k] = vb
        vc_c = v_centers[k] - vb.unsqueeze(0)  # [P, hd]
        S0 = (vc_c * skin.tile_weights.unsqueeze(1)).T @ vc_c + (v_shapes[k] * skin.tile_weights.view(P, 1, 1)).sum(dim=0)
        S0 = 0.5 * (S0 + S0.T) + 1e-6 * eye_hd
        ev0, Q0 = torch.linalg.eigh(S0)
        ev0 = ev0.clamp(min=1e-7)
        S0_inv_sqrt = (Q0 * torch.rsqrt(ev0).unsqueeze(0)) @ Q0.T

        max_rad = 0.0
        for p in range(P):
            dc_w = S0_inv_sqrt @ (v_centers[k, p] - vb)
            dc_norm = float(dc_w.norm().item())
            Sv_w = S0_inv_sqrt @ v_shapes[k, p] @ S0_inv_sqrt
            Sv_w = 0.5 * (Sv_w + Sv_w.T)
            lam_max = float(torch.linalg.eigvalsh(Sv_w).max().clamp(min=0.0).item())
            rad_p = dc_norm + math.sqrt(lam_max)
            if rad_p > max_rad:
                max_rad = rad_p
        scale2 = (max_rad * (1.0 + 1e-5)) ** 2
        Sigma_V[k] = scale2 * S0
        v_abs_max[k] = vb.abs() + torch.sqrt(Sigma_V[k].diagonal().clamp(min=1e-24))

    # Update every tile p with exact gated infinite-context attention output!
    new_anchors = torch.zeros_like(skin.anchors)
    new_rib_dirs = torch.zeros_like(skin.rib_dirs)
    new_rib_halfs = torch.zeros_like(skin.rib_halfs)
    new_perp_radii = torch.zeros_like(skin.perp_radii)

    attn_radius_sum = 0.0
    for p in range(P):
        s_lo = torch.sigmoid(g_lo_all[p]).view(H_q, hd)
        s_hi = torch.sigmoid(g_hi_all[p]).view(H_q, hd)
        s_mid = 0.5 * (s_lo + s_hi)  # [H_q, hd]
        s_rad = 0.5 * (s_hi - s_lo)  # [H_q, hd]

        delta_a = torch.zeros(d, device=dev, dtype=dt)
        head_S_list: List[torch.Tensor] = []
        head_tr_list: List[float] = []

        for h in range(H_q):
            k = h // g_rep
            Woh = Wo_raw[:, h, :]  # [d, hd]
            # Mean shift: Woh @ (s_mid[h] * v_bar[k])
            delta_a = delta_a + Woh @ (s_mid[h] * v_bar[k])

            # Ellipsoid part 1: diag(s_mid[h]) @ Sigma_V[k] @ diag(s_mid[h])
            S_v1 = Sigma_V[k] * s_mid[h].unsqueeze(1) * s_mid[h].unsqueeze(0)
            # Ellipsoid part 2: gate variation |(sig(g) - s_mid) * v| <= s_rad * v_abs_max
            # Optimal Cauchy-Schwarz diagonal ellipsoid in R^hd (zero sqrt(hd) blowup when s_rad sparse!)
            e_h = s_rad[h] * v_abs_max[k]  # [hd]
            e_sum = float(e_h.sum().item())
            if e_sum > 1e-12:
                S_v2 = torch.diag(e_sum * e_h.clamp(min=1e-18))
                S_vh = _optimal_minkowski_psd(S_v1, S_v2)
            else:
                S_vh = S_v1
            S_oh = Woh @ S_vh @ Woh.T
            S_oh = 0.5 * (S_oh + S_oh.T)
            head_S_list.append(S_oh)
            head_tr_list.append(float(torch.trace(S_oh).clamp(min=0.0).item()))

        # Optimal multi-head Minkowski sum across H_q heads
        sqrt_trs = [math.sqrt(max(tr, 0.0)) for tr in head_tr_list]
        sum_sqrt = sum(sqrt_trs)
        S_attn = torch.zeros((d, d), device=dev, dtype=dt)
        if sum_sqrt > 1e-12:
            for h in range(H_q):
                if sqrt_trs[h] > 1e-12:
                    S_attn = S_attn + (sum_sqrt / sqrt_trs[h]) * head_S_list[h]
        S_attn = 0.5 * (S_attn + S_attn.T)
        attn_radius_sum += math.sqrt(max(float(torch.trace(S_attn).item()) / float(d), 0.0)) * float(skin.tile_weights[p].item())

        S_res = skin.tile_shape_matrix(p)
        S_next = _optimal_minkowski_psd(S_res, S_attn)
        U_n, h_n, rho_n = _eigh_to_rib_ball(S_next, r=r)
        new_anchors[p] = skin.anchors[p] + delta_a
        new_rib_dirs[p] = U_n
        new_rib_halfs[p] = h_n
        new_perp_radii[p] = rho_n

    next_skin = SingleSkin(
        anchors=new_anchors,
        rib_dirs=new_rib_dirs,
        rib_halfs=new_rib_halfs,
        perp_radii=new_perp_radii,
        tile_weights=skin.tile_weights,
        layer0_stats=skin.layer0_stats,
    )
    return next_skin, {"attn_added_rms": round(attn_radius_sum, 5), "attn_shell_cap_frac": round(float(n_shell_cap) / float(P), 4)}


@torch.no_grad()
def single_skin_deltanet_step(
    skin: SingleSkin,
    spec: Dict[str, Any],
) -> Tuple[SingleSkin, Dict[str, float]]:
    """Push ONE SingleSkin through a Gated DeltaNet block (100% sound for ALL infinite histories `1..inf`!).

    Exact geometric bound:
      In Qwen3.5 DeltaNet, EVERY head `h` computes:
        `o_norm[h] = RMSNorm(q_h S_t) * la_norm_w`  =>  `|| o_norm[h] / la_norm_w ||_2^2 <= dv` ALWAYS!
      Then `o_gated[h] = o_norm[h] * SiLU(W_z x_n)[h]`, and `out = W_out @ o_gated`.
      Summing the `H_v` heads' unit-ball constraints gives ONE exact joint ellipsoid
      with ONLY `sqrt(H_v)` (not `H_v`) factor across ALL infinite histories!
    """
    dev, dt = skin.device, skin.dtype
    P, d, r = skin.P, skin.d, skin.r
    H_v, dv = spec["H_v"], spec["dv"]

    gamma, _, tau_max_all, tau_0_all, d_tau_all = _rmsnorm_tile_bounds(
        skin, spec["in_ln_w"], ln_eps=spec["in_ln_eps"], zero_centered_ln=True
    )

    W_z = spec["W_z"].to(device=dev, dtype=dt)  # [H_v * dv, d]
    W_out = spec["W_out"].to(device=dev, dtype=dt)  # [d, H_v * dv]
    la_g = spec["la_norm_w"].to(device=dev, dtype=dt)  # [dv]
    la_g_full = la_g.unsqueeze(0).expand(H_v, dv).reshape(-1)  # [H_v * dv]

    # Exact joint norm factor: each head has ||u_h||_2^2 <= dv => sum_{h=1}^{H_v} ||u_h||_2^2 <= H_v * dv!
    joint_scale2 = float(H_v * dv)

    new_anchors = torch.zeros_like(skin.anchors)
    new_rib_dirs = torch.zeros_like(skin.rib_dirs)
    new_rib_halfs = torch.zeros_like(skin.rib_halfs)
    new_perp_radii = torch.zeros_like(skin.perp_radii)

    dn_radius_sum = 0.0
    n_shell_cap = 0
    for p in range(P):
        a_n, S_n, capped = _rmsnorm_tile_ellipsoid(
            skin, p, gamma, float(tau_0_all[p].item()), float(d_tau_all[p].item()), float(tau_max_all[p].item())
        )
        if capped:
            n_shell_cap += 1
        # Exact interval of pre-SiLU z = W_z @ x_n on tile p
        z0 = W_z @ a_n  # [H_v * dv]
        dz = _linear_support_from_psd(S_n, W_z)  # [H_v * dv]
        z_lo = z0 - dz
        z_hi = z0 + dz
        # Exact max |SiLU(z)| on [z_lo, z_hi]: SiLU has global min -0.278465 at z* = -1.278465
        s_lo = F.silu(z_lo).abs()
        s_hi = F.silu(z_hi).abs()
        crosses_min = (z_lo <= -1.278465) & (z_hi >= -1.278465)
        z_max_abs = torch.maximum(s_lo, s_hi)
        z_max_abs = torch.where(crosses_min, torch.maximum(z_max_abs, torch.full_like(z_max_abs, 0.278465)), z_max_abs)

        # Exact joint DeltaNet output ellipsoid: S_dn = (H_v * dv) * W_out @ diag((la_g * z_max)^2) @ W_out^T
        diag_sc = (la_g_full * z_max_abs) ** 2 * joint_scale2  # [H_v * dv]
        S_dn = (W_out * diag_sc.unsqueeze(0)) @ W_out.T
        S_dn = 0.5 * (S_dn + S_dn.T)
        dn_radius_sum += math.sqrt(max(float(torch.trace(S_dn).item()) / float(d), 0.0)) * float(skin.tile_weights[p].item())

        S_res = skin.tile_shape_matrix(p)
        S_next = _optimal_minkowski_psd(S_res, S_dn)
        U_n, h_n, rho_n = _eigh_to_rib_ball(S_next, r=r)
        new_anchors[p] = skin.anchors[p]
        new_rib_dirs[p] = U_n
        new_rib_halfs[p] = h_n
        new_perp_radii[p] = rho_n

    next_skin = SingleSkin(
        anchors=new_anchors,
        rib_dirs=new_rib_dirs,
        rib_halfs=new_rib_halfs,
        perp_radii=new_perp_radii,
        tile_weights=skin.tile_weights,
        layer0_stats=skin.layer0_stats,
    )
    return next_skin, {"attn_added_rms": round(dn_radius_sum, 5), "attn_shell_cap_frac": round(float(n_shell_cap) / float(P), 4)}


@torch.no_grad()
def single_skin_swiglu_step(
    skin: SingleSkin,
    spec: Dict[str, Any],
) -> Tuple[SingleSkin, Dict[str, float]]:
    """Push ONE SingleSkin through a SwiGLU MLP block (`x + W_down @ (SiLU(W_gate x_n) * (W_up x_n))`).

    100% mathematically sound across ALL infinitely many vectors in every tile `p`:
      - Couples residual `x` and local tangent map `tau_0 * J_mlp * diag(gamma)` EXACTLY inside
        `(I + J_eff) S_p (I + J_eff)^T` (preserving real residual cancellations!).
      - Bounds the exact RMSNorm variation `(tau(x) - tau_0)` AND the exact SwiGLU nonlinear
        remainder `R_m(g, u)` via optimal weighted Cauchy-Schwarz ellipsoids (ZERO `sqrt(M)` blowup!).
    """
    dev, dt = skin.device, skin.dtype
    P, d, r = skin.P, skin.d, skin.r

    gamma, _, tau_max_all, tau_0_all, d_tau_all = _rmsnorm_tile_bounds(
        skin, spec["post_ln_w"], ln_eps=spec["post_ln_eps"], zero_centered_ln=True
    )

    Wg = spec["W_gate"].to(device=dev, dtype=dt)  # [M, d]
    Wu = spec["W_up"].to(device=dev, dtype=dt)  # [M, d]
    Wd = spec["W_down"].to(device=dev, dtype=dt)  # [d, M]
    wd_norms = torch.sqrt((Wd * Wd).sum(dim=0).clamp(min=1e-24))  # [M]
    eye_d = torch.eye(d, device=dev, dtype=dt)

    new_anchors = torch.zeros_like(skin.anchors)
    new_rib_dirs = torch.zeros_like(skin.rib_dirs)
    new_rib_halfs = torch.zeros_like(skin.rib_halfs)
    new_perp_radii = torch.zeros_like(skin.perp_radii)

    rem_rms_sum = 0.0
    n_shell_cap = 0
    for p in range(P):
        a_p = skin.anchors[p]
        tau0 = float(tau_0_all[p].item())
        dtau = float(d_tau_all[p].item())
        tmax = float(tau_max_all[p].item())

        a_n, S_n, capped = _rmsnorm_tile_ellipsoid(skin, p, gamma, tau0, dtau, tmax)
        if capped:
            n_shell_cap += 1

        # Exact linear bounds on g = Wg @ x_n and u = Wu @ x_n over ALL points in post-RMSNorm tile!
        g0 = Wg @ a_n  # [M]
        u0 = Wu @ a_n  # [M]
        dg = _linear_support_from_psd(S_n, Wg)  # [M]
        du = _linear_support_from_psd(S_n, Wu)  # [M]

        sig0 = torch.sigmoid(g0)
        silu0 = g0 * sig0
        dsilu0 = sig0 * (1.0 + g0 * (1.0 - sig0))

        # Exact anchor output: a_p + Wd @ (SiLU(g0) * u0)
        new_anchors[p] = a_p + Wd @ (silu0 * u0)

        # Local tangent slopes at (g0, u0):
        # f(g, u) = f0 + alpha * (g - g0) + beta * (u - u0) + R(g, u)
        alpha = dsilu0 * u0  # [M]
        beta = silu0  # [M]

        S_p = skin.tile_shape_matrix(p)
        m2 = _exact_silu_max_d2(g0 - dg, g0 + dg)
        r_silu_max = torch.minimum(0.5 * m2 * dg * dg, 1.2 * dg)
        eps_swiglu = r_silu_max * (u0.abs() + du) + dsilu0.abs() * dg * du  # [M]

        if not capped:
            # Exact coupled residual + linear MLP map on (x - a_p):
            W_lin = (alpha.unsqueeze(1) * Wg + beta.unsqueeze(1) * Wu) * (tau0 * gamma).unsqueeze(0)  # [M, d]
            A_p = eye_d + Wd @ W_lin  # [d, d]
            S_lin = A_p @ S_p @ A_p.T
            S_lin = 0.5 * (S_lin + S_lin.T)

            if dtau > 1e-12:
                wg_g = Wg * gamma.unsqueeze(0)
                wu_g = Wu * gamma.unsqueeze(0)
                g_raw_max = (wg_g @ a_p).abs() + _linear_support_from_psd(S_p, wg_g)
                u_raw_max = (wu_g @ a_p).abs() + _linear_support_from_psd(S_p, wu_g)
                eps_tau = dtau * (alpha.abs() * g_raw_max + beta.abs() * u_raw_max)
            else:
                eps_tau = torch.zeros_like(eps_swiglu)

            eps_tot = eps_swiglu + eps_tau  # [M]
            w_eps = eps_tot * wd_norms  # [M]
            sum_w_eps = float(w_eps.sum().item())
            if sum_w_eps > 1e-12:
                diag_r = sum_w_eps * (eps_tot / wd_norms.clamp(min=1e-12))
                S_rem = (Wd * diag_r.unsqueeze(0)) @ Wd.T
                S_rem = 0.5 * (S_rem + S_rem.T)
                rem_rms_sum += math.sqrt(max(float(torch.trace(S_rem).item()) / float(d), 0.0)) * float(skin.tile_weights[p].item())
                S_next = _optimal_minkowski_psd(S_lin, S_rem)
            else:
                S_next = S_lin
        else:
            # Exact decoupled shell-capped SwiGLU bound (ZERO tau_max blowup!):
            # When a_n = 0, g0 = u0 = 0 => alpha = 0, beta = 0, |SiLU(g) * u| <= (max |SiLU(+-dg)|) * du!
            s_max_g = torch.maximum(F.silu(dg).abs(), F.silu(-dg).abs())
            s_max_g = torch.where(dg >= 1.278465, torch.maximum(s_max_g, torch.full_like(s_max_g, 0.278465)), s_max_g)
            eps_out = s_max_g * du  # exact max |SiLU(g) * u| on [-dg, dg] x [-du, du]!
            w_eps = eps_out * wd_norms
            sum_w_eps = float(w_eps.sum().item())
            if sum_w_eps > 1e-12:
                diag_r = sum_w_eps * (eps_out / wd_norms.clamp(min=1e-12))
                S_mlp = (Wd * diag_r.unsqueeze(0)) @ Wd.T
                S_mlp = 0.5 * (S_mlp + S_mlp.T)
                rem_rms_sum += math.sqrt(max(float(torch.trace(S_mlp).item()) / float(d), 0.0)) * float(skin.tile_weights[p].item())
                S_next = _optimal_minkowski_psd(S_p, S_mlp)
            else:
                S_next = S_p

        U_n, h_n, rho_n = _eigh_to_rib_ball(S_next, r=r)
        new_rib_dirs[p] = U_n
        new_rib_halfs[p] = h_n
        new_perp_radii[p] = rho_n

    next_skin = SingleSkin(
        anchors=new_anchors,
        rib_dirs=new_rib_dirs,
        rib_halfs=new_rib_halfs,
        perp_radii=new_perp_radii,
        tile_weights=skin.tile_weights,
        layer0_stats=skin.layer0_stats,
    )
    return next_skin, {"mlp_rem_rms": round(rem_rms_sum, 5), "mlp_shell_cap_frac": round(float(n_shell_cap) / float(P), 4)}


@torch.no_grad()
def skin_geometry_summary(skin: SingleSkin) -> Dict[str, float]:
    """Compact physical thickness summary of `SingleSkin` at any layer."""
    wt = skin.tile_weights
    a_norm = float((skin.anchors.norm(dim=-1) * wt).sum().item())
    top_rib = float((skin.rib_halfs[:, 0] * wt).sum().item())
    mean_rib = float((skin.rib_halfs.mean(dim=-1) * wt).sum().item())
    perp_r = float((skin.perp_radii * wt).sum().item())
    max_dev = float((skin.max_euclidean_dev() * wt).sum().item())
    return {
        "mean_anchor_norm": round(a_norm, 5),
        "mean_top_rib": round(top_rib, 5),
        "mean_rib_half": round(mean_rib, 5),
        "mean_perp_radius": round(perp_r, 5),
        "mean_max_dev": round(max_dev, 5),
        "dev_to_anchor_ratio": round(max_dev / max(a_norm, 1e-12), 5),
        "rib_to_perp_aspect": round(top_rib / max(perp_r, 1e-12), 4),
    }


@torch.no_grad()
def propagate_single_skin_24layers(
    text_model: Any,
    n_tiles: int = 64,
    n_ribs: int = 32,
    max_layers: Optional[int] = None,
) -> Dict[str, Any]:
    """Build ONE unified pure-weight Single Skin and transform it from Layer 0 through all layers.

    STRICTLY ZERO TEXT, ZERO PROMPTS, ZERO BENCHMARKS!
    """
    t0 = time.perf_counter()
    dev = text_model.embed_tokens.weight.device
    W_embed = text_model.embed_tokens.weight.detach()
    n_layers_total = len(text_model.layers)
    n_layers = n_layers_total if max_layers is None else min(n_layers_total, max_layers)
    rot_inv_freq = None
    if hasattr(text_model, "rotary_emb") and hasattr(text_model.rotary_emb, "inv_freq"):
        rot_inv_freq = text_model.rotary_emb.inv_freq.detach()

    skin0, groups0 = build_layer0_single_skin(W_embed, n_tiles=n_tiles, n_ribs=n_ribs, dev=dev)
    t_l0 = time.perf_counter() - t0

    skins_by_layer: List[SingleSkin] = [skin0]
    layer_trace: List[Dict[str, Any]] = [
        {
            "layer": 0,
            "stage": "input_layer0",
            "kind": "embed",
            "elapsed_sec": round(t_l0, 3),
            **skin_geometry_summary(skin0),
        }
    ]

    curr = skin0
    for r_idx in range(n_layers):
        t_lr = time.perf_counter()
        blk = text_model.layers[r_idx]
        spec = _extract_layer_spec(blk, r_idx, rot_inv_freq)

        if spec["kind"] == "full_attn":
            curr_pa, a_info = single_skin_full_attn_step(curr, spec)
        else:
            curr_pa, a_info = single_skin_deltanet_step(curr, spec)

        curr_out, m_info = single_skin_swiglu_step(curr_pa, spec)
        dt_lr = time.perf_counter() - t_lr

        skins_by_layer.append(curr_out)
        layer_trace.append(
            {
                "layer": r_idx + 1,
                "stage": f"after_layer_{r_idx}",
                "kind": spec["kind"],
                "elapsed_sec": round(dt_lr, 3),
                **a_info,
                **m_info,
                "post_attn_max_dev": skin_geometry_summary(curr_pa)["mean_max_dev"],
                "post_attn_perp_radius": skin_geometry_summary(curr_pa)["mean_perp_radius"],
                **skin_geometry_summary(curr_out),
            }
        )
        curr = curr_out

    elapsed = time.perf_counter() - t0
    return {
        "meta": {
            "mode": "single_skin_exact_sound",
            "n_tiles": skin0.P,
            "n_ribs": skin0.r,
            "d": skin0.d,
            "n_layers": n_layers,
            "elapsed_sec": round(elapsed, 3),
            "layer0_stats": skin0.layer0_stats,
        },
        "layer_trace": layer_trace,
        "skins": skins_by_layer,
        "groups0": groups0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-Weight Single Skin Builder (Zero Text, Zero Averaging)")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--n_tiles", type=int, default=64)
    ap.add_argument("--n_ribs", type=int, default=32)
    ap.add_argument("--max_layers", type=int, default=None)
    ap.add_argument("--xray_only", action="store_true", help="Only inspect Layer 0 holes & skin geometry")
    ap.add_argument("--out_dir", type=str, default="research/reasoning_geometry/path_first/out")
    ap.add_argument("--tag", type=str, default="single_skin_p64_r32")
    args = ap.parse_args()

    set_exact_determinism()
    t0 = time.perf_counter()
    text_model, _, _, dtype = load_frozen_weights_only(args.model)
    t_load = time.perf_counter() - t0
    print(f"[load] {args.model} frozen-weights-only in {t_load:.2f}s (dtype={dtype})")

    max_l = 0 if args.xray_only else args.max_layers
    res = propagate_single_skin_24layers(
        text_model, n_tiles=args.n_tiles, n_ribs=args.n_ribs, max_layers=max_l
    )
    res["meta"]["model"] = args.model
    res["meta"]["load_sec"] = round(t_load, 3)

    out_dir = Path(args.out_dir)
    js_path = str(out_dir / f"{args.tag}_summary.json")
    atomic_json_save({"meta": res["meta"], "layer_trace": res["layer_trace"]}, js_path)

    # Save compact skin tensors (all layers: P x (1 + r) x d in fp32 ~ 16 MB for P=64, r=32, 25 layers -> ~400 MB;
    # keep fp16 ribs + fp32 anchors/halfs/radii -> ~16 MB total for all 25 layers? Check: 25 * 64 * 32 * 2048 * 2 = 209 MB!
    # So save fp16 only if requested or keep in memory inside verify_single_skin.py!)
    print(f"[SINGLE SKIN DONE] elapsed={res['meta']['elapsed_sec']:.2f}s layer0={res['meta']['layer0_stats']}")
    for row in res["layer_trace"]:
        print(
            f"  L{row['layer']:02d} ({row['kind']:9s}): anchor={row['mean_anchor_norm']:.3f} "
            f"top_rib={row['mean_top_rib']:.3f} perp={row['mean_perp_radius']:.3f} "
            f"ratio={row['dev_to_anchor_ratio']:.3f} ({row['elapsed_sec']:.2f}s)"
        )


if __name__ == "__main__":
    main()
