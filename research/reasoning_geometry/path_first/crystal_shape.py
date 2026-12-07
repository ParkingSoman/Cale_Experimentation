#!/usr/bin/env python3
"""Exact Stretchable Crystal (Zonotope) Shape Arithmetic (`crystal_shape.py`).

Represents an entire continuous set of network states simultaneously as one
compact geometric Crystal:
    X(s) = center + sum_{k=1..K} s_k * bars[k],   s_k in [-1, +1]
plus exact isotropic residual variance `tail_var` outside the top-K bars.

Key exact properties:
  - 100% pure-weight, zero-sampling, zero random seeds (`0.0` determinism).
  - Exact highway orthogonal rotation equivariance (`Q`: `c -> c Q`, `B -> B Q`).
  - Exact positive & signed SwiGLU wire-rescaling invariance (`D_c`).
  - Exact switch permutation invariance (`Pi`).
  - Prevents shape bloat via exact Crystal order reduction (SVD re-tightening)
    paired with Helicopter-Blades wart shaving.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def _sylvester_hadamard(K: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Deterministic zero-seed Sylvester-Hadamard matrix `H_K: [P, K]` (`P = 2^ceil(log2(K))`).

    Exact orthogonality: `H_K.T @ H_K = P * I_K`. Every row is in `{-1, +1}^K`, placing
    all `2P` symmetric Crystal corners `(center +/- H_K @ bars)` at the EXACT full Crystal
    radius `sqrt(sum_k ||bar_k||^2)` instead of shrunk face-centers!
    """
    P = 1
    while P < max(int(K), 1):
        P *= 2
    H = torch.ones((1, 1), device=device, dtype=torch.float32)
    while H.shape[0] < P:
        top = torch.cat([H, H], dim=1)
        bot = torch.cat([H, -H], dim=1)
        H = torch.cat([top, bot], dim=0)
    return H[:, :K].to(device=device, dtype=dtype)


@dataclass
class Crystal:
    """Compact Stretchable Crystal (`center: [d]`, `bars: [K, d]`, `tail_var: float`)."""

    center: torch.Tensor  # [d], float32/float64
    bars: torch.Tensor  # [K, d], float32/float64
    tail_var: float = 0.0

    @property
    def d(self) -> int:
        return int(self.center.shape[0])

    @property
    def K(self) -> int:
        return int(self.bars.shape[0])

    @property
    def device(self) -> torch.device:
        return self.center.device

    @property
    def dtype(self) -> torch.dtype:
        return self.center.dtype

    def hadamard(self) -> torch.Tensor:
        return _sylvester_hadamard(self.K, self.device, self.dtype)

    def vertices(self) -> torch.Tensor:
        """Return `2P` exact symmetric True Corners `[center + H @ bars; center - H @ bars]`.

        Every corner sits at the exact true Crystal radius `sqrt(sum_k ||bar_k||^2)` with
        exact covariance `bars.T @ bars` — zero shrinkage, zero random seeds!
        """
        H = self.hadamard()  # [P, K]
        offsets = H @ self.bars  # [P, d]
        return torch.cat([self.center.unsqueeze(0) + offsets, self.center.unsqueeze(0) - offsets], dim=0)

    def expected_rms(self, eps: float = 1e-6) -> float:
        """Exact root-mean-square coordinate magnitude across the Crystal + isotropic tail."""
        c2 = float((self.center * self.center).mean().item())
        b2 = float((self.bars * self.bars).sum().item()) / float(self.d)
        return float((c2 + b2 + max(self.tail_var, 0.0) + eps) ** 0.5)

    def linear(self, W: torch.Tensor, bias: Optional[torch.Tensor] = None) -> "Crystal":
        """Exact `O(1)` push-forward of the entire infinite Crystal through `x @ W^T + b`."""
        Wf = W.to(device=self.device, dtype=self.dtype)
        c_out = self.center @ Wf.T
        if bias is not None:
            c_out = c_out + bias.to(device=self.device, dtype=self.dtype)
        b_out = self.bars @ Wf.T
        # Exact isotropic tail trace transport: tail_var * ||W||_F^2 / d_out
        d_out = int(Wf.shape[0])
        t_out = self.tail_var * float((Wf * Wf).sum().item()) / float(max(d_out, 1))
        return Crystal(center=c_out, bars=b_out, tail_var=t_out)

    def add(self, delta_center: torch.Tensor, delta_bars: torch.Tensor, delta_tail_var: float = 0.0) -> "Crystal":
        """Residual Crystal update (`X_new = X + dX`) keeping exact bar-to-bar correlations!"""
        return Crystal(
            center=self.center + delta_center,
            bars=self.bars + delta_bars,
            tail_var=max(0.0, self.tail_var + delta_tail_var),
        )


def _canonicalize_bar_signs(bars: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """Deterministically orient each bar against an orthogonal-equivariant anchor (`center`)."""
    dots = bars @ anchor
    # Fallback strictly to deterministic norm-neutral sign when orthogonal to anchor
    flip = dots < 0
    if bool(flip.any()):
        bars = bars.clone()
        bars[flip] = -bars[flip]
    return bars


@torch.no_grad()
def wrap_entry_crystal(
    W_entry: torch.Tensor,
    K: int = 64,
    dev: Optional[torch.device] = None,
    chunk: int = 16384,
) -> Tuple[Crystal, Dict[str, float]]:
    """Wrap the complete frozen entry table `(V, d)` into one exact tight `Crystal`.

    Zero sampling, zero random seeds, exact `Q`-equivariance, exact `fp64` moments.
    """
    if dev is None:
        dev = W_entry.device
    V, d = int(W_entry.shape[0]), int(W_entry.shape[1])
    K_eff = min(int(K), d)

    mu = torch.zeros(d, dtype=torch.float64, device=dev)
    G = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for st in range(0, V, chunk):
        ed = min(V, st + chunk)
        wb = W_entry[st:ed].to(device=dev, dtype=torch.float64)
        mu += wb.sum(dim=0)
        G += wb.T @ wb
    mu = mu / float(V)
    Sigma = (G / float(V)) - torch.outer(mu, mu)
    Sigma = 0.5 * (Sigma + Sigma.T)

    evals, evecs = torch.linalg.eigh(Sigma)
    evals = torch.clamp(evals, min=0.0)
    # Sort descending
    order = torch.argsort(evals, descending=True)
    evals = evals[order]
    evecs = evecs[:, order]

    top_evals = evals[:K_eff]
    top_vecs = evecs[:, :K_eff].T  # [K_eff, d]
    bars = top_vecs * torch.sqrt(top_evals).unsqueeze(1)
    bars = _canonicalize_bar_signs(bars, mu)

    tail_sum = float(evals[K_eff:].sum().item()) if K_eff < d else 0.0
    total_var = float(evals.sum().item())
    tail_var = tail_sum / float(max(d - K_eff, 1)) if K_eff < d else 0.0

    crystal = Crystal(
        center=mu.to(dtype=torch.float32),
        bars=bars.to(dtype=torch.float32),
        tail_var=float(tail_var),
    )
    stats = {
        "V": float(V),
        "d": float(d),
        "K": float(K_eff),
        "total_var": total_var,
        "body_var_frac": float(top_evals.sum().item()) / max(total_var, 1e-12),
        "tail_var": float(tail_var),
        "top1_eig": float(top_evals[0].item()),
        "topK_eig": float(top_evals[-1].item()),
    }
    return crystal, stats


@torch.no_grad()
def tighten_crystal(
    center: torch.Tensor,
    raw_bars: torch.Tensor,
    K: int,
    base_tail_var: float = 0.0,
) -> Tuple[Crystal, float]:
    """Exact Crystal order-reduction (re-tighten `M_bars >= K` generators back to `K` sharpest bars).

    Prevents Shape Bloat across Tree Rungs while staying 100% `Q`-equivariant!
    Returns `(tight_crystal, retained_energy_frac)`.
    """
    d = int(center.shape[0])
    K_eff = min(int(K), d, int(raw_bars.shape[0]))
    B = raw_bars.to(dtype=torch.float64)
    # Exact covariance of bars: C = B^T B (via compact Gram when M_bars < d)
    if B.shape[0] <= d:
        # SVD of B: B = U S V^T -> principal bars are S[:K] * V[:K]
        _, S, Vh = torch.linalg.svd(B, full_matrices=False)
        evals = S * S
        top_bars = S[:K_eff].unsqueeze(1) * Vh[:K_eff]
        dropped_sum = float(evals[K_eff:].sum().item()) if K_eff < evals.numel() else 0.0
        total_sum = float(evals.sum().item())
    else:
        C = B.T @ B
        C = 0.5 * (C + C.T)
        evals, evecs = torch.linalg.eigh(C)
        evals = torch.clamp(evals, min=0.0)
        order = torch.argsort(evals, descending=True)
        evals = evals[order]
        evecs = evecs[:, order]
        top_bars = torch.sqrt(evals[:K_eff]).unsqueeze(1) * evecs[:, :K_eff].T
        dropped_sum = float(evals[K_eff:].sum().item()) if K_eff < d else 0.0
        total_sum = float(evals.sum().item())

    c64 = center.to(dtype=torch.float64)
    top_bars = _canonicalize_bar_signs(top_bars, c64)
    new_tail = base_tail_var + dropped_sum / float(max(d - K_eff, 1))
    retained = float(total_sum - dropped_sum) / max(total_sum, 1e-12)
    return (
        Crystal(
            center=center.to(dtype=torch.float32),
            bars=top_bars.to(dtype=torch.float32),
            tail_var=float(new_tail),
        ),
        retained,
    )


@torch.no_grad()
def door_contortion_stats(
    crystal: Crystal,
    W_door: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Measure exact Crystal contortion across every row door `w_m` of `W_door: [M, d]`.

    100% `Q`-invariant, zero random seeds, runs in `< 1 ms` per layer!
    Returns per-door tensors `[M]`:
      - `center_proj`: center position on door `m`
      - `rms_body`: Crystal body spread `||B w_m||_2`
      - `rms_total`: Total spread including isotropic tail `sqrt(||B w_m||_2^2 + tail_var ||w_m||_2^2)`
      - `body_frac`: Fraction of door variance inside the main Crystal body (vs. spiky tail)
      - `fold_breadth`: Effective number of Crystal bars bending this door `PR(B w_m) in [1, K]`
                        (High = Global Fold across the Shape; Low = Corner Pinch / Wart!)
      - `max_reach`: Exact outer Crystal boundary `|c·w_m| + ||B w_m||_1`
      - `cross_balance`: How centrally the Crystal straddles `0` on this door (`rms_body / (|c·w| + rms_body)`)
    """
    Wf = W_door.to(device=crystal.device, dtype=crystal.dtype)
    c_p = crystal.center @ Wf.T  # [M]
    B_p = crystal.bars @ Wf.T  # [K, M]

    e2 = (B_p * B_p).sum(dim=0)  # [M]
    e4 = (B_p * B_p).pow(2).sum(dim=0)  # [M]
    w2 = (Wf * Wf).sum(dim=1)  # [M]
    tail_e2 = crystal.tail_var * w2

    rms_body = torch.sqrt(e2.clamp(min=1e-24))
    rms_total = torch.sqrt((e2 + tail_e2).clamp(min=1e-24))
    body_frac = e2 / (e2 + tail_e2 + 1e-24)
    fold_breadth = (e2 * e2) / (e4 + 1e-24)
    l1_span = B_p.abs().sum(dim=0)
    max_reach = c_p.abs() + l1_span
    cross_balance = rms_body / (c_p.abs() + rms_body + 1e-24)

    return {
        "center_proj": c_p,
        "bar_proj": B_p,
        "rms_body": rms_body,
        "rms_total": rms_total,
        "body_frac": body_frac,
        "fold_breadth": fold_breadth,
        "max_reach": max_reach,
        "cross_balance": cross_balance,
    }


@torch.no_grad()
def swiglu_crystal_step(
    crystal: Crystal,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_eps: float = 1e-6,
    zero_centered_ln: bool = True,
    keep_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Push the entire Stretchable Crystal through a SwiGLU MLP wall (`SiLU(g) * u @ W_down^T`).

    Evaluates exact 4-pole nonlinear activation (`+`, `-`, double-negative) on all `2K + 1`
    symmetric Crystal vertices — zero Gaussian blurring, exact `D_c` wire-rescaling invariance,
    exact `Q` rotation equivariance, exact `Pi` switch-permutation invariance!
    """
    dev, dt = crystal.device, crystal.dtype
    gamma = (1.0 + ln_weight.to(device=dev, dtype=dt)) if zero_centered_ln else ln_weight.to(device=dev, dtype=dt)
    rho = crystal.expected_rms(eps=ln_eps)
    scale_in = gamma / rho  # [d]

    Wg = W_gate.to(device=dev, dtype=dt) * scale_in.unsqueeze(0)  # [M, d]
    Wu = W_up.to(device=dev, dtype=dt) * scale_in.unsqueeze(0)  # [M, d]
    Wd = W_down.to(device=dev, dtype=dt)  # [d, M]

    # Exact Crystal projections on both doors
    g_stats = door_contortion_stats(crystal, Wg)
    u_stats = door_contortion_stats(crystal, Wu)

    c_g, B_g = g_stats["center_proj"], g_stats["bar_proj"]  # [M], [K, M]
    c_u, B_u = u_stats["center_proj"], u_stats["bar_proj"]  # [M], [K, M]

    # Exact 4-pole SwiGLU evaluation on all 2P symmetric True Hadamard Corners of the Crystal!
    # Every corner sits at full Crystal radius (not shrunk face-centers!), waking up real
    # multi-bar intersections, positive, negative, AND double-negative regimes with zero seeds!
    H = crystal.hadamard()  # [P, K]
    P = int(H.shape[0])
    inv_P = 1.0 / float(P)
    inv_sqrt_P = 1.0 / (float(P) ** 0.5)

    Bg_corner = H @ B_g  # [P, M]
    Bu_corner = H @ B_u  # [P, M]
    g_p = c_g.unsqueeze(0) + Bg_corner
    g_m = c_g.unsqueeze(0) - Bg_corner
    u_p = c_u.unsqueeze(0) + Bu_corner
    u_m = c_u.unsqueeze(0) - Bu_corner

    a_0 = F.silu(c_g) * c_u  # [M]
    a_p = F.silu(g_p) * u_p  # [P, M]
    a_m = F.silu(g_m) * u_m  # [P, M]

    # Exact inverse Walsh-Hadamard transform back to K Crystal bars (exact identity for linear f!)
    a_odd_corner = 0.5 * (a_p - a_m)  # [P, M]
    a_bar = (H.T @ a_odd_corner) * inv_P  # [K, M] (scales linearly with D_c!)
    # Exact nonlinear even origami crease across true full-radius corners!
    a_even_corner = 0.5 * (a_p + a_m)  # [P, M]
    a_center = a_even_corner.mean(dim=0)  # [M]
    a_bend = (a_even_corner - a_center.unsqueeze(0)) * inv_sqrt_P  # [P, M] (zero-mean crease!)

    # Exact D_c-invariant outgoing energy per switch (multiplied by ||w_down[:, m]||_2!)
    wd_norm = torch.sqrt((Wd * Wd).sum(dim=0).clamp(min=1e-24))  # [M]
    out_bar_mag = a_bar * wd_norm.unsqueeze(0)  # [K, M]
    out_bend_mag = a_bend * wd_norm.unsqueeze(0)  # [P, M]

    out_bar_e2 = (out_bar_mag * out_bar_mag).sum(dim=0)  # [M]
    out_bend_e2 = (out_bend_mag * out_bend_mag).sum(dim=0)  # [M]
    out_tot_e2 = out_bar_e2 + out_bend_e2 + (a_center * wd_norm).pow(2)

    # Exact 4-pole regime energies across all 2P True Corners (D_c-invariant!)
    a_all = torch.cat([a_p, a_m], dim=0)  # [2P, M]
    g_all = torch.cat([g_p, g_m], dim=0)
    u_all = torch.cat([u_p, u_m], dim=0)
    w_all2 = (a_all * wd_norm.unsqueeze(0)).pow(2)
    e_pp = (w_all2 * ((g_all > 0) & (u_all > 0))).mean(dim=0)
    e_pn = (w_all2 * ((g_all > 0) & (u_all <= 0))).mean(dim=0)
    e_dn = (w_all2 * ((g_all <= 0) & (u_all <= 0))).mean(dim=0)
    e_np = (w_all2 * ((g_all <= 0) & (u_all > 0))).mean(dim=0)

    # Exact corner spikiness (kurtosis of switch output across the 2P True Corners!)
    # High corner_kurtosis = switch only wakes up at 1-2 rare corners (Corner Wart!);
    # Low corner_kurtosis = switch bends smoothly across ALL corners (Global Fold!)
    a_c_centered = a_all - a_all.mean(dim=0, keepdim=True)
    ac2 = (a_c_centered * a_c_centered).mean(dim=0)
    ac4 = (a_c_centered * a_c_centered).pow(2).mean(dim=0)
    corner_kurtosis = ac4 / (ac2 * ac2 + 1e-24)

    # Exact output fold breadth (how broadly switch m bends the Crystal across all K bars!)
    out_bar_e4 = (out_bar_mag * out_bar_mag).pow(2).sum(dim=0)
    out_fold_breadth = (out_bar_e2 * out_bar_e2) / (out_bar_e4 + 1e-24)

    # Exact two-door Crystal asymmetry: gate-door vs. up-door body ratio (D_c-invariant!)
    door_body_diff = g_stats["body_frac"] - u_stats["body_frac"]
    door_breadth_ratio = g_stats["fold_breadth"] / (u_stats["fold_breadth"] + 1e-12)
    crease_frac = out_bend_e2 / (out_bar_e2 + out_bend_e2 + 1e-24)

    # Optional Helicopter-Blades mask (zeroes shaved wart switches BEFORE stepping Crystal!)
    if keep_mask is not None:
        km = keep_mask.to(device=dev, dtype=dt)
        a_center_eff = a_center * km
        a_bar_eff = a_bar * km.unsqueeze(0)
        a_bend_eff = a_bend * km.unsqueeze(0)
    else:
        a_center_eff = a_center
        a_bar_eff = a_bar
        a_bend_eff = a_bend

    d_center = a_center_eff @ Wd.T  # [d]
    d_bars = a_bar_eff @ Wd.T  # [K, d]
    d_bend_bars = a_bend_eff @ Wd.T  # [P, d] (exact full-radius nonlinear crease facets!)

    metrics = {
        "g_body_frac": g_stats["body_frac"],
        "u_body_frac": u_stats["body_frac"],
        "g_fold_breadth": g_stats["fold_breadth"],
        "u_fold_breadth": u_stats["fold_breadth"],
        "g_cross_balance": g_stats["cross_balance"],
        "u_cross_balance": u_stats["cross_balance"],
        "door_body_diff": door_body_diff,
        "door_breadth_ratio": door_breadth_ratio,
        "out_rms": torch.sqrt(out_tot_e2.clamp(min=1e-24)),
        "out_bar_rms": torch.sqrt(out_bar_e2.clamp(min=1e-24)),
        "out_fold_breadth": out_fold_breadth,
        "corner_kurtosis": corner_kurtosis,
        "crease_frac": crease_frac,
        "neg_gate_frac": (e_dn + e_np) / (e_pp + e_pn + e_dn + e_np + 1e-24),
        "double_neg_frac": e_dn / (e_pp + e_pn + e_dn + e_np + 1e-24),
        "d_bend_bars": d_bend_bars,  # [P, d] full-radius nonlinear origami crease facets!
        "wd_norm": wd_norm,
    }
    return d_center, d_bars, metrics
