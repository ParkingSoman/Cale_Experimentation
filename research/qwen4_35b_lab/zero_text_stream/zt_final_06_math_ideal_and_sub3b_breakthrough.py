#!/usr/bin/env python3
"""ZT-Final 06 (~4.5 min on A100-40GB):
PURE-MATHEMATICS SMOOTH IDEAL COLLAPSE, SPIKINESS SUBTRACTION, & `< 2.95B` ACTIVE-CONE BREAKTHROUGH!

Builds directly on `zt_final_05`'s 3 mathematical breakthroughs:
  1. `97.84%` Pure Tangential + `SoftMagCap 2.0x` -> **`94.4%` Top-1** (`CF=100%, Code=100%`!)
  2. ZERO-`softmax`, ZERO-`SiLU` Pure Polynomial (`Deg2Pos_b1.0` -> **`83.3%` Top-1**; denominator is an EXACT constant!)
  3. Pure 0-Token Low-Rank Router SVD (`LowRankRouter_r128` -> **`94.4%` Top-1**, `R_eff = 13..39`!)

Four decisive, zero-overfit (`0` eval probes, `0` chat headers, `0` SGD, `no_dc == 0.0`, `det == 0.0`) parts:
  - **PART 1 (~35s) — PURE-MATH SMOOTH IDEAL SYNERGY (100% 0-Human-Data `med_y_norm_native`):**
      Combines `Poly2` + `SoftMagCap 2.0x` + `LowRankRouter (r32/r64/r128)` + `Deg2Pos` + `LinDir` + `PureTangential` + `Poly1`!
  - **PART 2 (~45s) — HOLISTIC ROUTER EIGEN-MODE COLLAPSE (`p(x) -> Q_m Q_m^T p(x)`, `m = 16..128`) & HOLISTIC SPECTRUM:**
      Measures exact effective rank of routing vector `p(x)` across `0`-human-data native manifold, tests exact rank-`m` holistic
      eigen-mode projection (`m = 16..128`) for BOTH `Softmax` and `Deg2Pos`, AND measures spectral rank of holistic eigen-matrices
      `W_k^(1) = sum_e Q_{e,k} D_e U_e` and holistic mode outputs `F_k(x) = sum_e Q_{e,k} f_e(x)`!
  - **PART 3 (~50s) — SPIKINESS (KURTOSIS) SUBTRACTION LAW vs NAIVE ENERGY PRUNING (Incl. `< 2.95B` `8.35K`):**
      Tests the user's exact thesis head-to-head: literally remove the spikiest (highest-kurtosis) `50% / 75%` of neurons FIRST
      (keeping the *smoothest* neurons) vs naive magnitude/energy pruning, PLUS smoothness×tangentiality at `32K` and `< 2.95B` (`8.35K`)
      with native-manifold MMSE gain + `SoftMagCap 2.0x`!
  - **PART 4 (~90s) — TRUE `< 2.95B` EXACT ORTHONORMAL ACTIVE-CONE TANGENTIAL MINI-LENS (`BB_HC995_QKVZ997` `1.631B` + `<= 1.31B` Core) + LIVE SOCRATIC:**
      Uses exact QR-orthonormal per-expert cone projection (`Q_e Q_e^T = I`, ZERO `1/rw2` instability!) + cone-weighted tangential output
      `A_e` + native MMSE gain + `SoftMagCap 2.0x`, testing `2.86B` (`All512`), `2.89B` (`C256`), `2.86B Deg2Pos` (ZERO `softmax`!),
      `2.86B LRR128`, plus diagnostic ceilings `r64/r96`, AND runs live greedy Socratic dialogue (`rep4 < 0.05`) on any `< 2.95B` winner!
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_final_03_private_minilens_and_full2048_xray import (  # noqa: E402
    BB_V2_CACHE,
    COVS_V2_CACHE,
    _batched_top_r_lsv_exact,
    eval_ops_list,
)
from zt_final_04_cone_svd_and_gain_breakthrough import NATIVE_V2_CACHE  # noqa: E402
from zt_final_05_math_ideal_vector_microscope import (  # noqa: E402
    eval_chunks_with_custom_weights,
    low_rank_router_w,
    make_poly_router_weights,
    project_tangential_radial,
)
from zt_iter10_top8_vs_smooth_and_hybrid_xray import router_probs_any  # noqa: E402
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import contrastive_cos  # noqa: E402
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402

BEST_F6_CKPT = Path("/content/cache/zt_final_06_best_sub3b.pt")


def apply_soft_mag_cap(y: torch.Tensor, cap: float) -> torch.Tensor:
    """Smooth odd strictly-homogeneous-at-0 magnitude ceiling: `cap * tanh(||y|| / cap) * (y / ||y||)` (`no_dc == 0.0`!)."""
    if cap <= 0.0:
        return y
    yn = y.norm(dim=-1, keepdim=True)
    # For yn == 0, tanh(0)/0 -> 1.0, so zero input maps to EXACT zero (`no_dc == 0.0`!).
    scale = torch.where(yn > 1e-8, (cap * torch.tanh(yn / cap)) / yn.clamp_min(1e-8), torch.ones_like(yn))
    return y * scale


class SmoothRouterFull2048Op(nn.Module):
    """Standalone Full-2048D sparse-neuron Poly2 operator with arbitrary smooth router + optional `SoftMagCap` (`no_dc == 0.0`)."""

    def __init__(
        self,
        g_w: torch.Tensor,         # [M, D]
        u_w: torch.Tensor,         # [M, D]
        d_w: torch.Tensor,         # [D, M]
        e_idx: torch.Tensor,       # [M] long
        router_mode: str,
        router_param: float,
        out_scale: float,
        poly_coeffs: Tuple[float, float, float],
        soft_cap: float = 0.0,
        rw_override: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.register_buffer("g_w", g_w.contiguous())
        self.register_buffer("u_w", u_w.contiguous())
        self.register_buffer("d_w", d_w.contiguous())
        self.register_buffer("e_idx", e_idx.long().contiguous())
        self.router_mode = str(router_mode)
        self.router_param = float(router_param)
        self.out_scale = float(out_scale)
        self.poly_coeffs = tuple(float(c) for c in poly_coeffs)
        self.soft_cap = float(soft_cap)
        if rw_override is not None:
            self.register_buffer("rw_override", rw_override.float().contiguous())
        else:
            self.rw_override = None

    def param_count(self, include_router: bool = True, router_rank: int = 256) -> int:
        D = int(self.g_w.shape[1])
        base = int(self.g_w.numel() + self.u_w.numel() + self.d_w.numel())
        if not include_router:
            return base
        return base + (256 * D if router_rank >= 256 else router_rank * (256 + D))

    def forward(self, x: torch.Tensor, rw_f: torch.Tensor) -> torch.Tensor:
        rw_use = (self.rw_override if self.rw_override is not None else rw_f).float()
        p = make_poly_router_weights(x.float(), rw_use, self.router_mode, self.router_param)
        xb = x.to(self.g_w.dtype)
        g = F.linear(xb, self.g_w).float()
        u = F.linear(xb, self.u_w).float()
        a0, a1, a2 = self.poly_coeffs
        act = (a0 + a1 * g + a2 * g * g) * u * p[:, self.e_idx]
        y = F.linear(act.to(self.d_w.dtype), self.d_w).float()
        if self.out_scale != 1.0:
            y = y * self.out_scale
        if self.soft_cap > 0.0:
            y = apply_soft_mag_cap(y, self.soft_cap)
        return y


class OrthConeMiniLensOp(nn.Module):
    """Exact Orthonormal Active-Cone Private Mini-Lens (`Q_e Q_e^T = I`, `0` shared keyhole, `no_dc == 0.0`)."""

    def __init__(
        self,
        B_e: torch.Tensor,          # [E, r_in, D] orthonormal rows!
        g_c: torch.Tensor,          # [E, C, r_in]
        u_c: torch.Tensor,          # [E, C, r_in]
        d_c: torch.Tensor,          # [E, r_out, C]
        A_e: torch.Tensor,          # [E, D, r_out] orthonormal cols!
        router_mode: str,
        router_param: float,
        out_scale: float,
        poly_coeffs: Tuple[float, float, float],
        soft_cap: float = 0.0,
        rw_override: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.register_buffer("B_e", B_e.contiguous())
        self.register_buffer("g_c", g_c.contiguous())
        self.register_buffer("u_c", u_c.contiguous())
        self.register_buffer("d_c", d_c.contiguous())
        self.register_buffer("A_e", A_e.contiguous())
        self.router_mode = str(router_mode)
        self.router_param = float(router_param)
        self.out_scale = float(out_scale)
        self.poly_coeffs = tuple(float(c) for c in poly_coeffs)
        self.soft_cap = float(soft_cap)
        if rw_override is not None:
            self.register_buffer("rw_override", rw_override.float().contiguous())
        else:
            self.rw_override = None

    def param_count(self, include_router: bool = True, router_rank: int = 256) -> int:
        E, r_in, D = int(self.B_e.shape[0]), int(self.B_e.shape[1]), int(self.B_e.shape[2])
        base = int(self.B_e.numel() + self.g_c.numel() + self.u_c.numel() + self.d_c.numel() + self.A_e.numel())
        if not include_router:
            return base
        return base + (E * D if router_rank >= E else router_rank * (E + D))

    def forward(self, x: torch.Tensor, rw_f: torch.Tensor) -> torch.Tensor:
        rw_use = (self.rw_override if self.rw_override is not None else rw_f).float()
        p = make_poly_router_weights(x.float(), rw_use, self.router_mode, self.router_param)  # [N, E]
        N, D = int(x.shape[0]), int(x.shape[1])
        E, r_in = int(self.B_e.shape[0]), int(self.B_e.shape[1])
        r_out = int(self.A_e.shape[2])
        a0, a1, a2 = self.poly_coeffs
        xb = x.to(self.B_e.dtype)
        # Batched projection across all 256 experts in 1 GEMM (`[N, E*r_in]`):
        xr = F.linear(xb, self.B_e.view(E * r_in, D)).view(N, E, r_in).transpose(0, 1)  # [E, N, r_in]
        g = torch.bmm(xr, self.g_c.transpose(1, 2)).float()                            # [E, N, C]
        u = torch.bmm(xr, self.u_c.transpose(1, 2)).float()
        act = (a0 + a1 * g + a2 * g * g) * u * p.T.unsqueeze(-1)                       # [E, N, C]
        yr = torch.bmm(act.to(self.d_c.dtype), self.d_c.transpose(1, 2))               # [E, N, r_out]
        # Sum `[E, N, r_out]` through `A_e [E, D, r_out]` via single GEMM `[N, E*r_out] @ [E*r_out, D]`!
        yr_flat = yr.transpose(0, 1).reshape(N, E * r_out)
        A_flat = self.A_e.permute(0, 2, 1).reshape(E * r_out, D)
        y = F.linear(yr_flat, A_flat.T).float()
        if self.out_scale != 1.0:
            y = y * self.out_scale
        if self.soft_cap > 0.0:
            y = apply_soft_mag_cap(y, self.soft_cap)
        return y


@torch.no_grad()
def compute_neuron_smoothness_and_cone_stats(
    chunks: List[Dict[str, torch.Tensor]],
    X_nat: torch.Tensor,          # [N, D] fp32
    P_nat: torch.Tensor,          # [N, E] fp32
    poly_coeffs: Tuple[float, float, float],
    chunk_n: int = 512,
) -> Dict[str, torch.Tensor]:
    """Measure exact per-neuron routed energy, kurtosis (spikiness!), tangentiality, and cone RMS (`0` eval probes!)."""
    dev = X_nat.device
    N, D = int(X_nat.shape[0]), int(X_nat.shape[1])
    E = int(P_nat.shape[1])
    C = int(chunks[0]["dn_full"].shape[2])
    a0, a1, a2 = poly_coeffs

    m2_h = torch.zeros((E, C), dtype=torch.float64, device=dev)
    m4_h = torch.zeros((E, C), dtype=torch.float64, device=dev)
    m2_g = torch.zeros((E, C), dtype=torch.float64, device=dev)
    m2_u = torch.zeros((E, C), dtype=torch.float64, device=dev)
    dn_sq = torch.empty((E, C), dtype=torch.float32, device=dev)
    tang_frac = torch.empty((E, C), dtype=torch.float32, device=dev)
    p2_sum = P_nat.double().pow(2).sum(dim=0).clamp_min(1e-12)

    # Compute each expert's cone mean unit input direction `mu_x_e [E, D]` for tangentiality score:
    x_unit = F.normalize(X_nat.float(), dim=-1, eps=1e-8)
    mu_x = F.normalize(P_nat.float().T @ x_unit, dim=-1, eps=1e-8)  # [E, D]

    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        dn_f = ch["dn_full"].float()                              # [be, D, C]
        dn_sq[e0:e1] = dn_f.pow(2).sum(dim=1)
        # Tangential energy fraction of each neuron's output vector `d_{e,c}` relative to its expert's cone mean `mu_x_e`:
        dn_hat = F.normalize(dn_f, dim=1, eps=1e-8)
        cos_par = (dn_hat * mu_x[e0:e1].unsqueeze(-1)).sum(dim=1).pow(2)  # [be, C]
        tang_frac[e0:e1] = (1.0 - cos_par).clamp(0.0, 1.0)

        gf = ch["g_full"].reshape(be * C, D)
        uf = ch["u_full"].reshape(be * C, D)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb = X_nat[i0:i1].to(gf.dtype)
            pb = P_nat[i0:i1, e0:e1].unsqueeze(-1)
            ga = F.linear(xb, gf).float().view(i1 - i0, be, C)
            ua = F.linear(xb, uf).float().view(i1 - i0, be, C)
            act = a0 + a1 * ga + a2 * ga * ga
            h = act * ua * pb
            h2 = h.double().pow(2)
            m2_h[e0:e1].add_(h2.sum(dim=0))
            m4_h[e0:e1].add_(h2.pow(2).sum(dim=0))
            pw2 = pb.double().pow(2)
            m2_g[e0:e1].add_((ga.double().pow(2) * pw2).sum(dim=0))
            m2_u[e0:e1].add_((ua.double().pow(2) * pw2).sum(dim=0))
            del ga, ua, act, h, h2

    m2_h.mul_(1.0 / float(max(N, 1)))
    m4_h.mul_(1.0 / float(max(N, 1)))
    kurt = (m4_h / m2_h.pow(2).clamp_min(1e-24)).clamp(1.0, 1e6).float()  # >= 1.0; huge = spiky lookup!
    en_routed = (m2_h.float() * dn_sq).float()
    rms_h_cone = m2_h.clamp_min(1e-18).sqrt().float()
    rms_g_cone = (m2_g / p2_sum.unsqueeze(-1)).clamp_min(1e-12).sqrt().float()
    rms_u_cone = (m2_u / p2_sum.unsqueeze(-1)).clamp_min(1e-12).sqrt().float()
    return {
        "en_routed": en_routed,
        "kurt": kurt,
        "tang_frac": tang_frac,
        "rms_h_cone": rms_h_cone,
        "rms_g_cone": rms_g_cone,
        "rms_u_cone": rms_u_cone,
        "mu_x": mu_x,
    }


@torch.no_grad()
def build_orth_cone_minilens_layer(
    chunks: List[Dict[str, torch.Tensor]],
    X_nat: torch.Tensor,          # [N_sub, D] fp32
    P_nat: torch.Tensor,          # [N_sub, E] fp32
    stats: Dict[str, torch.Tensor],
    r_in: int,
    r_out: int,
    C_keep: int,
    router_mode: str,
    router_param: float,
    base_scale: float,
    poly_coeffs: Tuple[float, float, float],
    soft_cap: float = 0.0,
    iso_alpha: float = 0.12,
    tangential_out_cone: bool = True,
    preserve_op_point: bool = True,
    smooth_select: bool = False,
    rw_override: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> OrthConeMiniLensOp:
    """EXACT QR-Orthonormal Active-Cone Private Mini-Lens (`Q_e Q_e^T = I`, ZERO `1/rw2` blowup, ZERO shared keyhole!)."""
    dev = X_nat.device
    g_all = torch.cat([ch["g_full"] for ch in chunks], dim=0)   # [256, 512, D]
    u_all = torch.cat([ch["u_full"] for ch in chunks], dim=0)
    d_all = torch.cat([ch["dn_full"] for ch in chunks], dim=0)  # [256, D, 512]
    E, C_full, D = int(g_all.shape[0]), int(g_all.shape[1]), int(g_all.shape[2])
    C_use = min(int(C_keep), C_full)

    en_score = stats["en_routed"] / stats["kurt"].sqrt() if smooth_select else stats["en_routed"]
    rms_h = stats["rms_h_cone"]
    rms_g = stats["rms_g_cone"]
    rms_u = stats["rms_u_cone"]
    mu_x = stats["mu_x"]  # [E, D]

    x_rms2 = float(X_nat.pow(2).sum(dim=-1).mean().clamp_min(1e-12).item()) / float(D)
    X_unit = (X_nat / math.sqrt(x_rms2)).float()

    Be_l, gc_l, uc_l, dc_l, Ae_l = [], [], [], [], []
    for i0 in range(0, E, 32):
        i1 = min(i0 + 32, E)
        nb = i1 - i0
        gw = g_all[i0:i1].float()
        uw = u_all[i0:i1].float()
        dw = d_all[i0:i1].float()
        rh = rms_h[i0:i1]
        rg = rms_g[i0:i1]
        ru = rms_u[i0:i1]

        if C_use < C_full:
            topi = torch.topk(en_score[i0:i1], k=C_use, dim=-1).indices
            idx_d = topi.unsqueeze(-1).expand(-1, -1, D)
            gw = gw.gather(1, idx_d)
            uw = uw.gather(1, idx_d)
            dw = dw.gather(2, topi.unsqueeze(1).expand(-1, D, -1))
            rh = rh.gather(1, topi)
            rg = rg.gather(1, topi)
            ru = ru.gather(1, topi)

        # Build exact cone-weighted input subspace via `G_cone` -> top `r_in` weight-active directions -> QR-orthonormal `B_e`:
        row_w = (dw.norm(dim=1) * rh).clamp_min(1e-8).pow(0.35)       # [nb, C_use]
        GU = torch.cat([gw, uw], dim=1)                               # [nb, 2C, D]
        GU_s = GU * torch.cat([row_w, row_w], dim=1).unsqueeze(-1)    # [nb, 2C, D]

        pw = P_nat[:, i0:i1].T.unsqueeze(1)                           # [nb, 1, N_sub]
        pw_n = pw / pw.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        Z_cone = torch.matmul(GU_s, X_unit.T) * pw_n                  # [nb, 2C, N_sub]
        G_cone = torch.bmm(Z_cone, Z_cone.transpose(1, 2))            # [nb, 2C, 2C]
        G_iso = torch.bmm(GU_s, GU_s.transpose(1, 2))
        tr_c = torch.diagonal(G_cone, dim1=1, dim2=2).sum(dim=-1).clamp_min(1e-12).view(nb, 1, 1)
        tr_i = torch.diagonal(G_iso, dim1=1, dim2=2).sum(dim=-1).clamp_min(1e-12).view(nb, 1, 1)
        G_mix = (1.0 - iso_alpha) * (G_cone / tr_c) + iso_alpha * (G_iso / tr_i)
        G_mix = 0.5 * (G_mix + G_mix.transpose(1, 2))
        _, evecs = torch.linalg.eigh(G_mix)
        r_use_in = min(int(r_in), 2 * C_use, D)
        U_r = evecs[:, :, -r_use_in:].flip(-1).contiguous()           # [nb, 2C, r_in]

        # Exact right-space orthonormal basis `B_e [nb, r_in, D]` (`B_e @ B_e^T = I`!):
        # Note: using exact weighted cone vectors `(Z_cone^T @ U_r)` projected to D-space + `GU_s^T @ U_r` gives the EXACT
        # active cone right singular directions of `GU_s @ X_cone^T`!
        raw_dir_cone = torch.bmm(U_r.transpose(1, 2), Z_cone)         # [nb, r_in, N_sub]
        # Map back into D-space via weighted X_unit + direct weight directions:
        V_cone = torch.matmul(raw_dir_cone * pw_n, X_unit)            # [nb, r_in, D]
        V_wt = torch.bmm(U_r.transpose(1, 2), GU_s)                   # [nb, r_in, D]
        V_raw = F.normalize(V_cone, dim=-1, eps=1e-8) + math.sqrt(iso_alpha) * F.normalize(V_wt, dim=-1, eps=1e-8)
        # Orthonormalize rows via QR on `[nb, D, r_in]`:
        Q_in, _ = torch.linalg.qr(V_raw.transpose(1, 2), mode="reduced")  # [nb, D, r_in] orthonormal columns!
        B_e_b = Q_in.transpose(1, 2).contiguous()                         # [nb, r_in, D] EXACT orthonormal rows!
        # Exact orthogonal projection of `gw, uw` onto `B_e_b` (ZERO `1/rw2` division!!):
        g_c_b = torch.bmm(gw, Q_in)                                       # [nb, C_use, r_in]
        u_c_b = torch.bmm(uw, Q_in)

        if preserve_op_point:
            xr_b = torch.matmul(B_e_b, X_nat.T)                       # [nb, r_in, N_sub]
            gh = torch.bmm(g_c_b, xr_b)
            uh = torch.bmm(u_c_b, xr_b)
            pw2_n = pw_n.pow(2)
            rg_hat = (gh.pow(2) * pw2_n).sum(dim=-1).clamp_min(1e-12).sqrt()
            ru_hat = (uh.pow(2) * pw2_n).sum(dim=-1).clamp_min(1e-12).sqrt()
            sg = (rg / rg_hat).median(dim=-1).values.clamp(0.90, 1.40).view(nb, 1, 1)
            su = (ru / ru_hat).median(dim=-1).values.clamp(0.90, 1.40).view(nb, 1, 1)
            g_c_b = g_c_b * sg
            u_c_b = u_c_b * su
            del xr_b, gh, uh

        # Exact cone-weighted TANGENTIAL output subspace `A_e [nb, D, r_out]`:
        D_w = dw * rh.unsqueeze(1)
        if tangential_out_cone:
            # Remove radial component along expert's cone mean direction `mu_x_e` when computing output SVD!
            m_b = mu_x[i0:i1].unsqueeze(-1)                           # [nb, D, 1]
            D_w = D_w - m_b * (m_b * D_w).sum(dim=1, keepdim=True)
        A_e_b = _batched_top_r_lsv_exact(D_w, min(int(r_out), C_use, D))
        d_c_b = torch.bmm(A_e_b.transpose(1, 2), dw)

        Be_l.append(B_e_b.to(dtype))
        gc_l.append(g_c_b.to(dtype))
        uc_l.append(u_c_b.to(dtype))
        dc_l.append(d_c_b.to(dtype))
        Ae_l.append(A_e_b.to(dtype))

    return OrthConeMiniLensOp(
        torch.cat(Be_l, dim=0), torch.cat(gc_l, dim=0), torch.cat(uc_l, dim=0),
        torch.cat(dc_l, dim=0), torch.cat(Ae_l, dim=0),
        router_mode=router_mode, router_param=router_param, out_scale=base_scale,
        poly_coeffs=poly_coeffs, soft_cap=soft_cap, rw_override=rw_override,
    ).to(dev)


@torch.no_grad()
def build_masked_full2048_layer(
    chunks: List[Dict[str, torch.Tensor]],
    mask: torch.Tensor,          # [E, C] bool
    router_mode: str,
    router_param: float,
    base_scale: float,
    poly_coeffs: Tuple[float, float, float],
    soft_cap: float = 0.0,
    rw_override: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> SmoothRouterFull2048Op:
    Gp, Up, Dp, Ep = [], [], [], []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        nz = torch.nonzero(mask[e0:e1], as_tuple=False)
        if int(nz.shape[0]) == 0:
            continue
        le, ci = nz[:, 0], nz[:, 1]
        Gp.append(ch["g_full"][le, ci, :].to(dtype))
        Up.append(ch["u_full"][le, ci, :].to(dtype))
        Dp.append(ch["dn_full"][le, :, ci].T.to(dtype))
        Ep.append((le + e0).to(torch.long))
    return SmoothRouterFull2048Op(
        torch.cat(Gp, dim=0), torch.cat(Up, dim=0), torch.cat(Dp, dim=1), torch.cat(Ep, dim=0),
        router_mode=router_mode, router_param=router_param, out_scale=base_scale,
        poly_coeffs=poly_coeffs, soft_cap=soft_cap, rw_override=rw_override,
    ).to(mask.device)


@torch.no_grad()
def calibrate_native_mmse_gain(
    op: nn.Module,
    X_cal: torch.Tensor,
    rw_f: torch.Tensor,
    Y_ora: torch.Tensor,
    max_mult: float = 2.6,
) -> Tuple[float, float, float]:
    """Exact native-manifold MMSE scalar gain (applied BEFORE `soft_cap`!)."""
    orig_cap = float(getattr(op, "soft_cap", 0.0))
    op.soft_cap = 0.0
    y_hat = op(X_cal, rw_f).float()
    op.soft_cap = orig_cap
    yn2 = float(y_hat.pow(2).sum().clamp_min(1e-12).item())
    yo2 = float(Y_ora.pow(2).sum().clamp_min(1e-12).item())
    dot = float((y_hat * Y_ora).sum().item())
    cos_v = dot / math.sqrt(yn2 * yo2)
    rms_r = math.sqrt(yn2 / yo2)
    mult = max(0.5, min(float(max_mult), dot / yn2))
    return mult, cos_v, rms_r


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, E, C, N = 32, 8, 12, 40
    X = torch.randn(N, D)
    rw = torch.randn(E, D)
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D) * 0.2, "u_full": torch.randn(E, C, D) * 0.2, "dn_full": torch.randn(E, D, C) * 0.2}]
    c2 = tuple(fit_poly_to_capped_silu(2))
    P = make_poly_router_weights(X, rw, "deg2_pos", 1.0)
    # 1. Verify exact Deg2Pos constant-denominator algebraic identity!
    r_c = rw - rw.mean(dim=0, keepdim=True)
    z = F.linear(X, r_c)
    zn = z / z.std(dim=-1, keepdim=True).clamp_min(1e-6)
    const_denom = float(E) * (1.0 + 0.5 * (float(E - 1) / float(E)) * 1.0)
    P_const = (1.0 + zn + 0.5 * zn * zn) / const_denom
    denom_err = float((P - P_const).abs().max().item())
    assert denom_err < 1e-5, f"Deg2Pos constant-denom mismatch: {denom_err}"
    # 2. Verify OrthConeMiniLens exact orthonormality (`B_e @ B_e^T = I`), accuracy, `no_dc == 0.0`, and `det == 0.0`!
    stats = compute_neuron_smoothness_and_cone_stats(chunks, X, P, c2, chunk_n=20)
    op = build_orth_cone_minilens_layer(
        chunks, X, P, stats, r_in=10, r_out=10, C_keep=C,
        router_mode="deg2_pos", router_param=1.0, base_scale=1.0, poly_coeffs=c2, soft_cap=5.0, dtype=torch.float32,
    )
    orth_err = float((torch.bmm(op.B_e, op.B_e.transpose(1, 2)) - torch.eye(10).unsqueeze(0)).abs().max().item())
    assert orth_err < 1e-5, f"B_e not orthonormal: {orth_err}"
    y1 = op(X, rw)
    y2 = op(X, rw)
    assert float((y1 - y2).abs().max().item()) == 0.0
    assert float(op(torch.zeros_like(X), rw).abs().max().item()) == 0.0
    print(f"[zt_final_06 SMOKE PASS] Deg2Pos const_denom_err={denom_err:.2e}, B_e orth_err={orth_err:.2e}, no_dc=0.0, det=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    # Always run deterministic smoke math check first (~50ms) before full A100 run!
    run_smoke_test()
    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cov_obj = torch.load(str(COVS_V2_CACHE), map_location="cpu", weights_only=False)
    T_50_65 = list(cov_obj["T_list"])
    sc_50_65 = list(cov_obj["sc_50_65"])

    nat_obj = torch.load(str(NATIVE_V2_CACHE), map_location="cpu", weights_only=False)
    ids_nat = nat_obj["ids_nat"]
    am_nat = torch.ones_like(ids_nat)
    B_nat, T_nat = int(ids_nat.shape[0]), int(ids_nat.shape[1])

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    c2 = tuple(fit_poly_to_capped_silu(2))
    c1 = (0.1695, 0.3924, 0.0)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    rw_orig = [engine.layers[L].mlp.gate.weight.float().to(dev) for L in range(25)]

    # =========================================================================
    # PASS 0: 100% 0-HUMAN-DATA NATIVE MANIFOLD COLLECTION (`X_nat_25`, `med_y_norm_native`, `Q_soft`, `Q_deg2`, `stats_25`, `Y_ora_cal`)!
    # =========================================================================
    print("\n=== [PASS 0: 0-HUMAN-DATA NATIVE MANIFOLD + HOLISTIC MODE SVD + NEURON KURTOSIS (L00..24)] ===", flush=True)
    t_p0 = time.time()
    X_nat_25: List[torch.Tensor] = [None] * 25  # [N_sub, D] on CPU (N_sub=1024)
    Y_cal_25: List[torch.Tensor] = [None] * 25  # [N_cal, D] on CPU (N_cal=512)
    med_y_norm_nat: List[float] = [1.0] * 25
    Q_soft_25: List[torch.Tensor] = [None] * 25  # [256, 256] on CPU
    Q_deg2_25: List[torch.Tensor] = [None] * 25
    P_spec_info: Dict[str, Any] = {}
    hol_spec_info: Dict[str, Any] = {}
    stats_25: List[Dict[str, torch.Tensor]] = [None] * 25

    # Run native manifold in batches of 32 (`96 = 3 * 32`) layer-by-layer (`0` eval probes!):
    ids_n_dev = ids_nat.to(dev)
    am_n_dev = am_nat.to(dev)
    # Keep hidden states on CPU between layers to save VRAM (`96 * 56 * 8192 * 2 = 88 MB`!)
    H_nat_cpu = engine.embed_tokens(ids_n_dev).repeat(1, 1, HC).cpu()
    # Fixed deterministic 1024-token subsample indices across `96 * 56 = 5376` native tokens (stride 5):
    N_all = B_nat * T_nat
    sub_idx = torch.arange(0, N_all, max(1, N_all // 1024))[:1024]
    cal_idx = torch.arange(0, 1024, 2)[:512]

    with torch.no_grad():
        for L in range(25):
            lay = engine.layers[L]
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            # Forward all 96 native trajectories through layer L in 3 mini-batches of 32:
            mf_parts = []
            co_parts = []
            for b0 in range(0, B_nat, 32):
                b1 = min(b0 + 32, B_nat)
                hb = H_nat_cpu[b0:b1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    hb = hb + engine.ple_absorber(ids_n_dev[b0:b1], hb, engine.embed_tokens.weight).to(engine.dtype)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(ids_n_dev[b0:b1], am_n_dev[b0:b1], cache=None)
                a_in, ha, ai = lay.attn_hyper_connection(hb)
                ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                p_b = router_probs_any(mf.float(), rw_orig[L], T_50_65[L])
                co_b = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_b, sc_50_65[L], c2)
                H_nat_cpu[b0:b1] = (hm + ((co_b.to(engine.dtype) + sh_o).view(b1 - b0, T_nat, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
                mf_parts.append(mf.float().cpu())
                co_parts.append(co_b.float().cpu())
                del hb, a_in, ha, ai, ao, m_in, hm, mi, mf, sh_o, p_b, co_b

            X_all = torch.cat(mf_parts, dim=0)  # [5376, D]
            Y_all = torch.cat(co_parts, dim=0)  # [5376, D]
            med_y_norm_nat[L] = float(Y_all.norm(dim=-1).median().item())

            X_sub = X_all[sub_idx].to(dev)      # [1024, D]
            Y_sub = Y_all[sub_idx]              # [1024, D] on CPU
            X_nat_25[L] = X_sub.cpu()
            Y_cal_25[L] = Y_sub[cal_idx].clone()

            # Compute exact SVD of routing probability matrix `P_soft [1024, 256]` and `P_deg2 [1024, 256]`:
            P_soft = router_probs_any(X_sub, rw_orig[L], T_50_65[L])
            P_deg2 = make_poly_router_weights(X_sub, rw_orig[L], "deg2_pos", 1.0)
            _, s_ps, vh_ps = torch.linalg.svd(P_soft.double(), full_matrices=False)
            _, s_pd, vh_pd = torch.linalg.svd(P_deg2.double(), full_matrices=False)
            Q_soft_25[L] = vh_ps.T.float().cpu()  # [256, 256]
            Q_deg2_25[L] = vh_pd.T.float().cpu()

            # Compute exact neuron smoothness (kurtosis) + routed energy + cone RMS stats (`0` eval probes!):
            st_L = compute_neuron_smoothness_and_cone_stats(chunks_L, X_sub, P_soft, c2, chunk_n=256)
            stats_25[L] = {k: v.cpu() for k, v in st_L.items()}

            if L in (0, 2, 10, 14, 22):
                def _spec(s: torch.Tensor) -> Tuple[float, int, int]:
                    e = s ** 2
                    p = e / e.sum().clamp_min(1e-12)
                    return (
                        round(float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item()), 1),
                        int((p.cumsum(0) < 0.80).sum().item()) + 1,
                        int((p.cumsum(0) < 0.90).sum().item()) + 1,
                    )
                es, r8s, r9s = _spec(s_ps)
                ed, r8d, r9d = _spec(s_pd)
                P_spec_info[f"L{L:02d}"] = {"P_soft": [es, r8s, r9s], "P_deg2": [ed, r8d, r9d]}
                # Measure exact spectral rank of top holistic eigen-matrices `W_k^(1) = sum_e Q_{e,k} D_e U_e` (`k = 0, 1, 7`)
                # AND holistic eigen-mode output `F_k(X_sub) = sum_e Q_{e,k} f_e(X_sub)` (`k = 0, 1, 7`)!
                Q_dev = vh_ps.T.float()
                mode_ranks = {}
                for k_m in (0, 1, 7):
                    q_k = Q_dev[:, k_m]  # [256]
                    Wk = torch.zeros((D, D), dtype=torch.float64, device=dev)
                    for ch in chunks_L:
                        e0, e1 = int(ch["e0"]), int(ch["e1"])
                        du = torch.bmm(ch["dn_full"].float(), ch["u_full"].float())  # [be, D, D]
                        Wk.add_((du * q_k[e0:e1].view(-1, 1, 1)).double().sum(dim=0))
                    ew, r8w, r9w = _spec(torch.linalg.svdvals(Wk))
                    Fk_out = eval_chunks_with_custom_weights(chunks_L, X_sub[:256], q_k.unsqueeze(0).expand(256, -1), sc_50_65[L], c2)
                    ef, r8f, r9f = _spec(torch.linalg.svdvals(Fk_out.double()))
                    mode_ranks[f"k{k_m}"] = {"W_eff_r80_r90": [ew, r8w, r9w], "Fk_out_eff_r80_r90": [ef, r8f, r9f]}
                hol_spec_info[f"L{L:02d}"] = mode_ranks
                print(
                    f"  [L{L:02d}] med_y={med_y_norm_nat[L]:.1f} | P_soft(eff={es},r80={r8s},r90={r9s}) P_deg2(eff={ed},r80={r8d},r90={r9d}) | "
                    f"k0: W_eff={mode_ranks['k0']['W_eff_r80_r90'][0]} F_eff={mode_ranks['k0']['Fk_out_eff_r80_r90'][0]} | "
                    f"k1: W_eff={mode_ranks['k1']['W_eff_r80_r90'][0]} F_eff={mode_ranks['k1']['Fk_out_eff_r80_r90'][0]}",
                    flush=True,
                )
            del chunks_L, X_all, Y_all, X_sub, P_soft, P_deg2
            torch.cuda.empty_cache()
    del H_nat_cpu, ids_n_dev, am_n_dev
    print(f"  [PASS 0 DONE in {time.time()-t_p0:.1f}s]", flush=True)

    # Pass 0b: Pristine `Poly2` Oracle reference `h_ref_40` on microscope probes:
    h_ref_40: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                p_mat = router_probs_any(mf.float(), rw_orig[L], T_50_65[L])
                co = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_mat, sc_50_65[L], c2).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    @torch.no_grad()
    def eval_streaming_variant(
        label: str,
        router_mode: str = "softmax",
        router_param: Optional[float] = None,
        router_rank: int = 256,
        scale_mult: float = 1.0,
        radial_mult: float = 1.0,
        soft_cap_mult: float = 0.0,
        poly_coeffs: Tuple[float, float, float] = c2,
        p_proj_Q: Optional[List[torch.Tensor]] = None,
        p_proj_m: int = 256,
        neuron_masks: Optional[List[torch.Tensor]] = None,
        layer_gain_mults: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        traj: Dict[str, str] = {}
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                rw_use = rw_orig[L] if router_rank >= 256 else low_rank_router_w(rw_orig[L], router_rank)
                rp = T_50_65[L] if (router_mode == "softmax" and router_param is None) else float(router_param or 0.0)
                p_mat = make_poly_router_weights(mf.float(), rw_use, router_mode, rp)
                if p_proj_Q is not None and p_proj_m < 256:
                    Qm = p_proj_Q[L][:, :p_proj_m].to(dev)
                    p_mat = (p_mat @ Qm) @ Qm.T
                gm = float(layer_gain_mults[L]) if layer_gain_mults is not None else 1.0
                if neuron_masks is None:
                    co_f = eval_chunks_with_custom_weights(chunks_L, mf.float(), p_mat, sc_50_65[L] * float(scale_mult) * gm, poly_coeffs)
                else:
                    # Evaluate masked neurons exactly:
                    msk = neuron_masks[L].to(dev)
                    a0, a1, a2 = poly_coeffs
                    acc = torch.zeros_like(mf, dtype=torch.float32)
                    for ch in chunks_L:
                        e0, e1 = int(ch["e0"]), int(ch["e1"])
                        be = e1 - e0
                        C_ch = int(ch["dn_full"].shape[2])
                        xb = mf.to(ch["g_full"].dtype)
                        g = F.linear(xb, ch["g_full"].reshape(be * C_ch, D)).float().view(mf.shape[0], be, C_ch)
                        u = F.linear(xb, ch["u_full"].reshape(be * C_ch, D)).float().view(mf.shape[0], be, C_ch)
                        act = (a0 + a1 * g + a2 * g * g) * u * p_mat[:, e0:e1].unsqueeze(-1) * msk[e0:e1].float().unsqueeze(0)
                        y_ch = torch.bmm(act.permute(1, 0, 2).to(ch["dn_full"].dtype), ch["dn_full"].transpose(1, 2)).float().sum(dim=0)
                        acc.add_(y_ch)
                    co_f = acc * (sc_50_65[L] * float(scale_mult) * gm)
                del chunks_L
                if radial_mult != 1.0:
                    y_pa, y_pe = project_tangential_radial(co_f, mf.float())
                    co_f = float(radial_mult) * y_pa + y_pe
                if soft_cap_mult > 0.0:
                    co_f = apply_soft_mag_cap(co_f, float(soft_cap_mult) * med_y_norm_nat[L])
                co = co_f.to(engine.dtype)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if L in (14, 24, 39):
                hr = h_ref_40[L].to(dev)
                c_tot, hc_dl, ho_dl = [], [], []
                for i in range(18):
                    lp = lp_list[i]
                    c_tot.append(float(F.cosine_similarity(hp[i, : lp + 1].float(), hr[i, : lp + 1].float(), dim=-1).mean().item()))
                    hc_dl.append(hp[i, lp].float())
                    ho_dl.append(hr[i, lp].float())
                dcon = contrastive_cos(torch.stack(hc_dl, dim=0), torch.stack(ho_dl, dim=0))
                traj[f"L{L:02d}"] = f"{sum(c_tot)/18:.2f}(con={dcon:.2f})"
        lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        r = {
            "ch": round(100 * ov["choice_acc"], 1),
            "t1": round(100 * ov["top1_acc"], 1),
            "ded_t1": round(100 * sm["deduction"]["top1_acc"], 1),
            "cf_t1": round(100 * sm["counterfactual"]["top1_acc"], 1),
            "cs_t1": round(100 * sm["code_state"]["top1_acc"], 1),
            "p": round(ov["mean_prob"], 3),
            "m": round(ov["mean_margin"], 2),
            "triv": round(100 * tr["top1_acc"], 1),
            "col": round(100 * ov.get("top1_collapse_rate", 0.0), 1),
            "dom": ov.get("dominant_top1", ""),
            "traj": traj,
        }
        print(
            f"  [{label:<36}] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% (D={r['ded_t1']:3.0f} C={r['cf_t1']:3.0f} Py={r['cs_t1']:3.0f}) "
            f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r}) | L24={r['traj']['L24']}",
            flush=True,
        )
        return r

    @torch.no_grad()
    def eval_ops_variant(label: str, ops_25: List[nn.Module], tot_B: float) -> Dict[str, Any]:
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        traj: Dict[str, str] = {}
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            co = torch.zeros_like(mf) if L >= 25 else ops_25[L](mf.float(), rw_orig[L]).to(engine.dtype)
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            if L in (14, 24, 39):
                hr = h_ref_40[L].to(dev)
                c_tot, hc_dl, ho_dl = [], [], []
                for i in range(18):
                    lp = lp_list[i]
                    c_tot.append(float(F.cosine_similarity(hp[i, : lp + 1].float(), hr[i, : lp + 1].float(), dim=-1).mean().item()))
                    hc_dl.append(hp[i, lp].float())
                    ho_dl.append(hr[i, lp].float())
                dcon = contrastive_cos(torch.stack(hc_dl, dim=0), torch.stack(ho_dl, dim=0))
                traj[f"L{L:02d}"] = f"{sum(c_tot)/18:.2f}(con={dcon:.2f})"
        lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
        sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, tok)["summary"]
        ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
        r = {
            "tot_B": round(tot_B, 3),
            "ch": round(100 * ov["choice_acc"], 1),
            "t1": round(100 * ov["top1_acc"], 1),
            "ded_t1": round(100 * sm["deduction"]["top1_acc"], 1),
            "cf_t1": round(100 * sm["counterfactual"]["top1_acc"], 1),
            "cs_t1": round(100 * sm["code_state"]["top1_acc"], 1),
            "p": round(ov["mean_prob"], 3),
            "m": round(ov["mean_margin"], 2),
            "triv": round(100 * tr["top1_acc"], 1),
            "col": round(100 * ov.get("top1_collapse_rate", 0.0), 1),
            "dom": ov.get("dominant_top1", ""),
            "traj": traj,
        }
        print(
            f"  [{label:<36} | {tot_B:.3f}B] ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% (D={r['ded_t1']:3.0f} C={r['cf_t1']:3.0f} Py={r['cs_t1']:3.0f}) "
            f"p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% col={r['col']:4.1f}%({r['dom']!r}) | L24={r['traj']['L24']}",
            flush=True,
        )
        return r

    # =========================================================================
    # PART 1: PURE-MATH SMOOTH IDEAL SYNERGY (100% 0-HUMAN-DATA `med_y_norm_nat`)!
    # =========================================================================
    print("\n=== [PART 1: PURE-MATH SMOOTH IDEAL SYNERGY (`0` SiLU, `0` softmax, `0`-human-data SoftMagCap)] ===", flush=True)
    p1: Dict[str, Any] = {}
    p1["S1_SoftCap2p0_Nat"] = eval_streaming_variant("S1_SoftCap2p0_Native", soft_cap_mult=2.0)
    p1["S2_SoftCap2p0_LRR128"] = eval_streaming_variant("S2_SoftCap2p0_LRR128", router_rank=128, soft_cap_mult=2.0)
    p1["S3_Tang_SoftCap2p0_LRR128"] = eval_streaming_variant("S3_Tang_SoftCap2p0_LRR128", router_rank=128, radial_mult=0.0, soft_cap_mult=2.0)
    p1["S4_Deg2Pos_b1p0_SoftCap2p0"] = eval_streaming_variant("S4_Deg2Pos_b1p0_SoftCap2p0", router_mode="deg2_pos", router_param=1.0, soft_cap_mult=2.0)
    p1["S5_Deg2Pos_b1p25_SoftCap2p0"] = eval_streaming_variant("S5_Deg2Pos_b1p25_SoftCap2p0", router_mode="deg2_pos", router_param=1.25, soft_cap_mult=2.0)
    p1["S6_Deg2Pos_b1p0_LRR64_SC2"] = eval_streaming_variant("S6_Deg2Pos_b1p0_LRR64_SC2", router_mode="deg2_pos", router_param=1.0, router_rank=64, soft_cap_mult=2.0)
    p1["S7_Deg2Pos_b1p0_LRR32_SC2"] = eval_streaming_variant("S7_Deg2Pos_b1p0_LRR32_SC2", router_mode="deg2_pos", router_param=1.0, router_rank=32, soft_cap_mult=2.0)
    p1["S8_Deg2Pos_Tang_SC2"] = eval_streaming_variant("S8_Deg2Pos_b1p0_Tang_SC2", router_mode="deg2_pos", router_param=1.0, radial_mult=0.0, soft_cap_mult=2.0)
    p1["S9_LinDir_b2p5_sc0p75_SC2"] = eval_streaming_variant("S9_LinDir_b2p5_sc0p75_SC2", router_mode="linear_dir", router_param=2.5, scale_mult=0.75, soft_cap_mult=2.0)
    p1["S10_Poly1_SoftCap2p0"] = eval_streaming_variant("S10_Poly1_SoftCap2p0", poly_coeffs=c1, soft_cap_mult=2.0)

    # =========================================================================
    # PART 2: HOLISTIC ROUTER EIGEN-MODE COLLAPSE (`p(x) -> Q_m Q_m^T p(x)`)!
    # =========================================================================
    print("\n=== [PART 2: HOLISTIC ROUTER EIGEN-MODE COLLAPSE (`p(x) -> Q_m Q_m^T p(x)`, `m = 16..128`)] ===", flush=True)
    p2: Dict[str, Any] = {}
    for m_modes in (16, 32, 48, 64, 96, 128):
        p2[f"Soft_Q{m_modes}_SC2"] = eval_streaming_variant(
            f"HolisticSoft_Q{m_modes}_SC2", router_mode="softmax", soft_cap_mult=2.0, p_proj_Q=Q_soft_25, p_proj_m=m_modes,
        )
    for m_modes in (16, 32, 64, 96):
        p2[f"Deg2_Q{m_modes}_SC2"] = eval_streaming_variant(
            f"HolisticDeg2_Q{m_modes}_SC2", router_mode="deg2_pos", router_param=1.0, soft_cap_mult=2.0, p_proj_Q=Q_deg2_25, p_proj_m=m_modes,
        )

    # =========================================================================
    # PART 3: USER'S SPIKINESS (KURTOSIS) SUBTRACTION LAW vs NAIVE ENERGY PRUNING!
    # =========================================================================
    print("\n=== [PART 3: SPIKINESS (KURTOSIS) SUBTRACTION vs NAIVE ENERGY PRUNING (`50%`, `25%`, & `< 2.95B`)] ===", flush=True)
    p3: Dict[str, Any] = {}

    # Helper to compute exact MMSE native gain for a list of neuron masks across 25 layers (fast, ~6s!):
    @torch.no_grad()
    def make_masks_and_mmse_gains(mode: str, keep_count: int) -> Tuple[List[torch.Tensor], List[float]]:
        masks, gains = [], []
        for L in range(25):
            st = stats_25[L]
            en = st["en_routed"]
            ku = st["kurt"]
            tf = st["tang_frac"]
            E_l, C_l = int(en.shape[0]), int(en.shape[1])
            if mode == "drop_spikiest":
                # Literally keep the LOWEST kurtosis (smoothest!) neurons — ZERO energy ranking!
                # Exclude dead neurons (en <= 1e-12) so we don't pick dead zeros.
                score = (-ku).masked_fill(en <= 1e-12, -1e9)
            elif mode == "raw_energy":
                score = en
            elif mode == "smooth_energy":
                score = en / ku.clamp_min(1.0).pow(0.5)
            elif mode == "smooth_tang_energy":
                score = (en * tf.clamp_min(0.05)) / ku.clamp_min(1.0).pow(0.5)
            else:
                raise ValueError(mode)
            flat_idx = torch.topk(score.reshape(-1), k=keep_count).indices
            msk = torch.zeros((E_l, C_l), dtype=torch.bool)
            msk.reshape(-1)[flat_idx] = True
            masks.append(msk)

            # Calibrate exact native-manifold MMSE gain on 512 native tokens:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            Xc = X_nat_25[L][cal_idx].to(dev)
            Yc = Y_cal_25[L].to(dev)
            Pc = router_probs_any(Xc, rw_orig[L], T_50_65[L])
            a0, a1, a2 = c2
            msk_d = msk.to(dev)
            acc = torch.zeros_like(Xc)
            for ch in chunks_L:
                e0, e1 = int(ch["e0"]), int(ch["e1"])
                be = e1 - e0
                xb = Xc.to(ch["g_full"].dtype)
                g = F.linear(xb, ch["g_full"].reshape(be * C_l, D)).float().view(Xc.shape[0], be, C_l)
                u = F.linear(xb, ch["u_full"].reshape(be * C_l, D)).float().view(Xc.shape[0], be, C_l)
                act = (a0 + a1 * g + a2 * g * g) * u * Pc[:, e0:e1].unsqueeze(-1) * msk_d[e0:e1].float().unsqueeze(0)
                acc.add_(torch.bmm(act.permute(1, 0, 2).to(ch["dn_full"].dtype), ch["dn_full"].transpose(1, 2)).float().sum(dim=0))
            yh = acc * sc_50_65[L]
            yn2 = float(yh.pow(2).sum().clamp_min(1e-12).item())
            dot = float((yh * Yc).sum().item())
            gains.append(max(0.5, min(2.6, dot / yn2)))
            del chunks_L, Xc, Yc, Pc, msk_d, acc, yh
        return masks, gains

    for name, mode, k_cnt in [
        ("K1_DropSpikiest_50pct_65K", "drop_spikiest", 65536),
        ("K2_DropSpikiest_75pct_32K", "drop_spikiest", 32768),
        ("K3_SmoothEn_32K", "smooth_energy", 32768),
        ("K4_RawEn_32K", "raw_energy", 32768),
        ("K5_SmoothTangEn_32K", "smooth_tang_energy", 32768),
        ("K6_SmoothTangEn_8p35K_Sub3B", "smooth_tang_energy", 8350),
        ("K7_RawEn_8p35K_Sub3B", "raw_energy", 8350),
    ]:
        msks, gns = make_masks_and_mmse_gains(mode, k_cnt)
        res_k = eval_streaming_variant(name, soft_cap_mult=2.0, neuron_masks=msks, layer_gain_mults=gns)
        res_k["mean_mmse_gain"] = round(sum(gns) / 25.0, 3)
        p3[name] = res_k

    # =========================================================================
    # PART 4: TRUE `< 2.95B` EXACT ORTHONORMAL ACTIVE-CONE TANGENTIAL MINI-LENS (`BB_HC995_QKVZ997` `1.631B`!) + LIVE SOCRATIC!
    # =========================================================================
    print("\n=== [PART 4: TRUE `< 2.95B` EXACT ORTHONORMAL ACTIVE-CONE MINI-LENS (`BB_HC995_QKVZ997` `1.631B`)] ===", flush=True)
    bb_obj = torch.load(str(BB_V2_CACHE), map_location="cpu", weights_only=False)
    factors = bb_obj["factors"]
    for L in range(R):
        lay = engine.layers[L]
        m_map = {
            "ahc_d": lay.attn_hyper_connection.input_mix_weight_down,
            "ahc_u": lay.attn_hyper_connection.input_mix_weight_up,
            "mhc_d": lay.mlp_hyper_connection.input_mix_weight_down,
            "mhc_u": lay.mlp_hyper_connection.input_mix_weight_up,
        }
        if lay.layer_type == "linear_attention":
            m_map["qkv"] = lay.linear_attn.in_proj_qkv
            m_map["z"] = lay.linear_attn.in_proj_z
        else:
            m_map["q"] = lay.self_attn.q_proj
        for tag, mod in m_map.items():
            key = f"L{L:02d}.{tag}"
            if key in factors:
                Bf, Af = factors[key]
                mod.weight.data.copy_((Bf.float().to(dev) @ Af.float().to(dev)).to(mod.weight.dtype))
    base_B = float(bb_obj["base_B"])  # 1.631B honest!
    print(f"  [BB_HC995_QKVZ997 Applied] base_B = {base_B:.3f}B (free core budget <= {2.95 - base_B:.3f}B)", flush=True)

    p4: Dict[str, Any] = {}
    best_sub3b_score = -1.0
    best_sub3b_name = ""
    best_sub3b_ops: Optional[List[nn.Module]] = None

    cone_configs = [
        # (name, r_in, r_out, C_keep, router_mode, router_param, router_rank, smooth_select, tang_out)
        ("C1_OrthCone_r32_36_All512", 32, 36, 512, "softmax", None, 256, False, True),
        ("C2_OrthCone_r40_40_C256_Sm", 40, 40, 256, "softmax", None, 256, True, True),
        ("C3_OrthCone_r32_36_Deg2Pos", 32, 36, 512, "deg2_pos", 1.0, 256, False, True),
        ("C4_OrthCone_r32_36_LRR128", 32, 36, 512, "softmax", None, 128, False, True),
        ("C5_DIAG_OrthCone_r64_64_All512", 64, 64, 512, "softmax", None, 256, False, True),
        ("C6_DIAG_OrthCone_r96_96_All512", 96, 96, 512, "softmax", None, 256, False, True),
    ]

    for cname, r_in, r_out, C_keep, r_mode, r_par, r_rk, sm_sel, tang_out in cone_configs:
        ops_25: List[nn.Module] = []
        tot_core_p = 0
        cos_l, gain_l = [], []
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            X_sub = X_nat_25[L].to(dev)
            rw_use = rw_orig[L] if r_rk >= 256 else low_rank_router_w(rw_orig[L], r_rk)
            rp = T_50_65[L] if (r_mode == "softmax" and r_par is None) else float(r_par or 0.0)
            P_sub = make_poly_router_weights(X_sub, rw_use, r_mode, rp)
            st_dev = {k: v.to(dev) for k, v in stats_25[L].items()}
            op_L = build_orth_cone_minilens_layer(
                chunks_L, X_sub, P_sub, st_dev,
                r_in=r_in, r_out=r_out, C_keep=C_keep,
                router_mode=r_mode, router_param=rp, base_scale=sc_50_65[L],
                poly_coeffs=c2, soft_cap=2.0 * med_y_norm_nat[L],
                iso_alpha=0.12, tangential_out_cone=tang_out, preserve_op_point=True,
                smooth_select=sm_sel, rw_override=(rw_use if r_rk < 256 else None), dtype=torch.bfloat16,
            )
            # Calibrate exact native-manifold MMSE gain against Oracle Y_cal_25[L]:
            Xc = X_sub[cal_idx]
            Yc = Y_cal_25[L].to(dev)
            mult, cv, _ = calibrate_native_mmse_gain(op_L, Xc, rw_orig[L], Yc, max_mult=2.4)
            op_L.out_scale *= mult
            cos_l.append(cv)
            gain_l.append(mult)
            tot_core_p += op_L.param_count(include_router=True, router_rank=r_rk)
            ops_25.append(op_L)
            del chunks_L, X_sub, P_sub, st_dev, Xc, Yc

        tot_B = base_B + tot_core_p / 1e9
        res_c = eval_ops_variant(cname, ops_25, tot_B)
        res_c["mean_cone_cos"] = round(sum(cos_l) / 25.0, 4)
        res_c["mean_mmse_gain"] = round(sum(gain_l) / 25.0, 3)
        p4[cname] = res_c
        print(f"    -> mean_cone_cos={res_c['mean_cone_cos']:.4f}, mean_mmse_gain={res_c['mean_mmse_gain']:.3f}", flush=True)

        if tot_B < 2.95 and res_c["t1"] > best_sub3b_score:
            best_sub3b_score = res_c["t1"]
            best_sub3b_name = cname
            if best_sub3b_ops is not None:
                del best_sub3b_ops
            best_sub3b_ops = ops_25
        else:
            del ops_25
        torch.cuda.empty_cache()

    # Also build standalone `< 2.95B` Full-2048D SmoothTangEn `8.35K` on `BB_HC995_QKVZ997` if it beat `Cone` on Part 3!
    s3_sub3b_best = max(p3["K6_SmoothTangEn_8p35K_Sub3B"]["t1"], p3["K7_RawEn_8p35K_Sub3B"]["t1"])
    if s3_sub3b_best > best_sub3b_score and s3_sub3b_best >= 45.0:
        win_m = "smooth_tang_energy" if p3["K6_SmoothTangEn_8p35K_Sub3B"]["t1"] >= p3["K7_RawEn_8p35K_Sub3B"]["t1"] else "raw_energy"
        msks_w, gns_w = make_masks_and_mmse_gains(win_m, 8350)
        ops_w = []
        tot_p = 0
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            op_L = build_masked_full2048_layer(
                chunks_L, msks_w[L].to(dev), "softmax", T_50_65[L], sc_50_65[L] * gns_w[L],
                c2, soft_cap=2.0 * med_y_norm_nat[L], dtype=torch.bfloat16,
            )
            tot_p += op_L.param_count(include_router=True)
            ops_w.append(op_L)
            del chunks_L
        tot_B = base_B + tot_p / 1e9
        res_w = eval_ops_variant(f"S3_BestSub3B_{win_m}_8p35K", ops_w, tot_B)
        p4[f"S3_BestSub3B_{win_m}_8p35K"] = res_w
        if res_w["t1"] > best_sub3b_score:
            best_sub3b_score = res_w["t1"]
            best_sub3b_name = f"S3_BestSub3B_{win_m}_8p35K"
            best_sub3b_ops = ops_w

    # =========================================================================
    # PART 5: LIVE GREEDY SOCRATIC VERIFICATION ON BEST `< 2.95B` WINNER (IF `t1 >= 45%`)!
    # =========================================================================
    socratic_out: Dict[str, Any] = {}
    if best_sub3b_ops is not None and best_sub3b_score >= 45.0:
        print(f"\n=== [PART 5: LIVE GREEDY SOCRATIC DIALOGUE ON `{best_sub3b_name}` (t1={best_sub3b_score:.1f}%)] ===", flush=True)
        # Save checkpoint for instant reuse:
        torch.save({"name": best_sub3b_name, "state_dicts": [op.state_dict() for op in best_sub3b_ops]}, str(BEST_F6_CKPT))
        soc_res = eval_ops_list(
            engine, best_sub3b_ops, ids_p, am_p, lp_list, probes, h_ref_40,
            run_socratic=True, max_new_tokens=72,
        )
        socratic_out = soc_res.get("socratic", {})
        print(f"  [LIVE SOCRATIC mean_rep4={soc_res.get('mean_rep4', -1)}]", flush=True)
        for pr_name, pr_val in socratic_out.items():
            print(f"  [{pr_name:<16}] rep4={pr_val['rep4']:.3f} | {pr_val['text'][:220]!r}", flush=True)
    else:
        print(f"\n[PART 5 SKIPPED] Best <2.95B candidate `{best_sub3b_name}` reached t1={best_sub3b_score:.1f}% (<45% live threshold).", flush=True)

    out = {
        "phase": "zt_final_06_math_ideal_and_sub3b_breakthrough",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "base_B_lossless": round(base_B, 4),
        "p_spectrum": P_spec_info,
        "holistic_mode_spectrum": hol_spec_info,
        "p1_smooth_ideal_synergy": p1,
        "p2_holistic_eigenmode_collapse": p2,
        "p3_spikiness_vs_energy": p3,
        "p4_sub3b_orth_cone": p4,
        "best_sub3b": {"name": best_sub3b_name, "t1": best_sub3b_score},
        "p5_live_socratic": socratic_out,
    }
    _atomic_json_save(out, out_dir / "zt_final_06_math_ideal_and_sub3b_breakthrough.json")
    print(f"\n[DONE] ZT-Final 06 complete in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
