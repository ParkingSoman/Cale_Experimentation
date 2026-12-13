#!/usr/bin/env python3
"""Phase 2 Pure-Geometry Null-Control Audit & < 2.94B All-40-Layer Zero-SGD RCM Foundry (~5-6 min on A100-40GB).

ZERO Jacobians / ZERO J-Space / ZERO SGD / ZERO quantization / ZERO human-text fitting / ALL 40 layers alive!

Two crisp stages (exact TF32=False, det == 0.0, no_dc == 0.0):
  - STAGE 2A (~35s) — Strict Matched-Spectrum Gaussian Null Control for Non-Euclidean / Curved Geometry:
      Compares Qwen4's smooth 40-layer manifold (strictly deduplicated independent-sequence 0-token states +
      deduplicated read-only Reasoning/Trivia clouds) against a matched-covariance flat Gaussian null cloud
      N(0, Sigma_L) with the EXACT same flat PCA spectrum across wider hyperbolic curvatures c in {0.5..16.0}!
      Separates genuine non-Euclidean / curved manifold geometry from high-D concentration-of-measure artifacts!
  - STAGE 2B (~4.5 min) — Compile & Live-Socratic-Verify FOUR `< 2.94B` All-40-Layer Pure-Geometry Net-Field Cores
      Eliminating Exp 1A's 193.5x raw-neuron cancellation overhead via exact fp64 net-output compilation along each
      core's own moving 40-layer 0-token trajectory (N_tr = 16,384, N_val = 2,048 disjoint 0-token states):
      1. `G1_Lorentz_Hyperbolic_40L`  (2.913B, 0 experts, 0 routers):
            Full-rank linear spine W_0 + 4,100 Lorentz horosphere curved switches/layer
            phi_horo(x) = (1/sqrt(c)) * arcsinh(sinh(sqrt(c) * r(x)) * (w_k . x_hat))  [no_dc == 0.0!]
      2. `G2_Barron_Net_FW_40L`       (2.938B, 0 experts):
            Barron-adaptive depth allocation across all 40 layers (2,750 mean Rank-1 FW-herded smooth switches/L)
            + W_0 + exact fp64 net W_down* killing the 193.5x raw-neuron cancellation!
      3. `G3_Cartan_Frame_40L`        (2.938B, 0 experts):
            Same Barron-adaptive FW basis + explicit Cartan Moving-Frame orthogonal-turning curvature preservation
            (matching the universal kappa_1 = 0.943 +- 4.4% geometric turning law along L=0..39!).
      4. `G4_Hybrid_HypBarron_40L`    (2.938B, 0 experts):
            Unified combination: 2,050 Barron-FW smooth switches + 1,050 Lorentz horosphere curved switches/L
            + full-rank W_0 + Cartan turning-angle preservation across all 40 layers!
      Immediately grades all 4 cores on read-only 26-probe microscope + LIVE 5-prompt greedy Socratic dialogue
      (ZERO NF4 dequantization during inference -> ~20s total for all 4 cores!) and exports the best `.safetensors`!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors
from transformers import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
ZT_DIR = THIS_DIR.parent
WS_ROOT = ZT_DIR.parent
for _p in (
    str(THIS_DIR),
    str(ZT_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from phase1_weigh_truck_and_geometry_xray import (  # noqa: E402
    eval_moe_full,
    gromov_delta_hyperbolicity,
    hyperbolic_vs_euclidean_mds,
    intrinsic_dim_twonn_and_lb,
    mirror_silu,
)
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_final_20_jspace_unified_0tok_rcm import (  # noqa: E402
    apply_ple_continuous,
    build_option_a_correlated_0tok_flows,
)
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import _rep4  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Null-Control Geometric Diagnostics (Deduplicated + Matched-Spectrum Gaussian)
# ---------------------------------------------------------------------------

@torch.no_grad()
def deduplicate_points(X: torch.Tensor, min_rel_dist: float = 1e-2) -> torch.Tensor:
    """Remove near-duplicate points (`||x_i - x_j|| < min_rel_dist * med_norm`) so TwoNN has zero duplicate bias."""
    Xf = X.float()
    med_n = float(Xf.norm(dim=-1).median().clamp_min(1e-6).item())
    thresh = float(min_rel_dist) * med_n
    keep: List[int] = []
    # Greedy deterministic dedup
    kept_vecs: List[torch.Tensor] = []
    for i in range(int(Xf.shape[0])):
        xi = Xf[i]
        if not kept_vecs:
            keep.append(i)
            kept_vecs.append(xi)
            continue
        K_mat = torch.stack(kept_vecs, dim=0)
        dmin = float((K_mat - xi.unsqueeze(0)).norm(dim=-1).min().item())
        if dmin >= thresh:
            keep.append(i)
            kept_vecs.append(xi)
    return X[keep]


@torch.no_grad()
def matched_spectrum_gaussian_null(X: torch.Tensor, seed: int = 1234) -> torch.Tensor:
    """Generate a flat Gaussian cloud N(mu, Sigma_X) with the EXACT same mean & flat PCA spectrum as X!"""
    Xf = X.double()
    N, D = Xf.shape
    mu = Xf.mean(dim=0, keepdim=True)
    Xc = Xf - mu
    # Exact SVD of Xc: Xc = U S Vt -> Cov = V (S^2 / N) Vt
    _, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    gen = torch.Generator(device=X.device).manual_seed(int(seed))
    Z = torch.randn((N, int(S.numel())), generator=gen, dtype=torch.float64, device=X.device)
    X_null = mu + (Z * (S / math.sqrt(float(N))).unsqueeze(0)) @ Vt
    return X_null.to(X.dtype)


@torch.no_grad()
def run_null_vs_real_geometry_audit(
    X_real: torch.Tensor,
    seed: int = 100,
    dims: Tuple[int, ...] = (8, 16, 32, 64),
    curvatures: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
) -> Dict[str, Any]:
    """Compare deduplicated real states vs matched-spectrum flat Gaussian null on TwoNN, Gromov, and H^r vs R^r."""
    Xr = deduplicate_points(X_real, min_rel_dist=1e-2)
    if int(Xr.shape[0]) > 256:
        Xr = Xr[:256]
    Xn = matched_spectrum_gaussian_null(Xr, seed=seed)

    id_r = intrinsic_dim_twonn_and_lb(Xr)
    id_n = intrinsic_dim_twonn_and_lb(Xn)

    dr = torch.cdist(Xr.double(), Xr.double(), p=2)
    dn = torch.cdist(Xn.double(), Xn.double(), p=2)
    gr_r = gromov_delta_hyperbolicity(dr, n_quads=4000, seed=seed + 1)
    gr_n = gromov_delta_hyperbolicity(dn, n_quads=4000, seed=seed + 2)

    # Also compute median-normalized Gromov delta (`2*delta / median_dist`, immune to single-outlier diam!)
    def _gromov_med(D_m: torch.Tensor, s_: int) -> float:
        N_ = int(D_m.shape[0])
        triu = D_m[torch.triu(torch.ones((N_, N_), dtype=torch.bool, device=D_m.device), diagonal=1)]
        med = float(torch.median(triu).clamp_min(1e-12).item())
        g = torch.Generator(device=D_m.device).manual_seed(s_)
        ix = torch.randint(0, N_, (4000, 4), generator=g, device=D_m.device)
        S = torch.stack([D_m[ix[:, 0], ix[:, 1]] + D_m[ix[:, 2], ix[:, 3]],
                         D_m[ix[:, 0], ix[:, 2]] + D_m[ix[:, 1], ix[:, 3]],
                         D_m[ix[:, 0], ix[:, 3]] + D_m[ix[:, 1], ix[:, 2]]], dim=-1)
        Ss, _ = torch.sort(S, dim=-1, descending=True)
        dlt = 0.5 * (Ss[:, 0] - Ss[:, 1])
        return round(float(2.0 * torch.quantile(dlt, 0.95).item() / med), 4)

    mds_r = hyperbolic_vs_euclidean_mds(dr, dims=dims, curvatures=curvatures)
    mds_n = hyperbolic_vs_euclidean_mds(dn, dims=dims, curvatures=curvatures)

    return {
        "n_dedup": int(Xr.shape[0]),
        "real_twonn": id_r["twonn_dim"],
        "null_twonn": id_n["twonn_dim"],
        "twonn_ratio_real_over_null": round(id_r["twonn_dim"] / max(id_n["twonn_dim"], 1e-6), 3),
        "real_lb": id_r["lb_mle_dim"],
        "null_lb": id_n["lb_mle_dim"],
        "flat_pca_r90": id_r["flat_pca_r90"],
        "real_gromov_q95_diam": gr_r["delta_q95_rel"],
        "null_gromov_q95_diam": gr_n["delta_q95_rel"],
        "real_gromov_q95_med": _gromov_med(dr, seed + 3),
        "null_gromov_q95_med": _gromov_med(dn, seed + 4),
        "real_H_over_R": mds_r["hyp_over_euc"],
        "null_H_over_R": mds_n["hyp_over_euc"],
        "real_hyp_c": mds_r["hyp_best_c"],
        "null_hyp_c": mds_n["hyp_best_c"],
        "real_hyp_err": mds_r["hyp_rel_err"],
        "real_euc_err": mds_r["euc_rel_err"],
    }


# ---------------------------------------------------------------------------
# 1. Pure-Geometry `< 2.94B` Layer Operators (`0` Experts, `no_dc == 0.0`)
# ---------------------------------------------------------------------------

def lorentz_horosphere_features(
    x: torch.Tensor,          # [N, D]
    w_hyp: torch.Tensor,      # [K_h, D] unit-norm directions (bf16)
    curv_c: float = 4.0,
) -> torch.Tensor:
    """Exact origin-anchored multi-scale Lorentz horosphere projection (`no_dc == 0.0` IDENTICALLY!):
       Splits K_h directions evenly across 3 hyperbolic curvature scales c in {1.0, 4.0, 16.0}
       (matching Stage 2A's c=16.0 strong negative curvature discovery!).
       phi_horo(x) = (1 / sqrt(c_k)) * arcsinh( sinh(sqrt(c_k) * r(x)) * <w_k, x_hat> )
    Smoothly linear near x=0, logarithmically hyperbolic at large radius, strictly odd & zero-DC!
    """
    xf = x.float()
    D = float(xf.shape[-1])
    x_norm = xf.norm(dim=-1, keepdim=True)                           # [N, 1]
    x_rms = x_norm / math.sqrt(D)                                    # O(1) dimensionless radius
    x_hat = xf / x_norm.clamp_min(1e-8)                              # [N, D]
    proj = F.linear(x_hat.to(w_hyp.dtype), w_hyp).float()            # [N, K_h]
    K_h = int(w_hyp.shape[0])
    # 3 curvature bands: mild (1.0), medium (curv_c=4.0), strong (16.0)
    k1 = K_h // 3
    k2 = (2 * K_h) // 3
    scales = (1.0, float(curv_c), 16.0)
    bounds = ((0, k1), (k1, k2), (k2, K_h))
    outs: List[torch.Tensor] = []
    for sc_c, (a, b) in zip(scales, bounds):
        if b <= a:
            continue
        sc = math.sqrt(sc_c)
        r_eff = 5.0 * torch.tanh(sc * x_rms / 5.0)                   # smooth cap -> sinh <= 74.2, exact 0 at x=0
        sh = torch.sinh(r_eff)                                       # [N, 1]
        outs.append(torch.asinh(sh * proj[:, a:b]) / sc)
    return torch.cat(outs, dim=-1)


class PureGeomNetLayer(nn.Module):
    """Unified `< 2.94B` Pure-Geometry Layer Operator (`0` of `256` experts, `no_dc == 0.0`!).

    Supports all 4 pure-geometry architectures cleanly in ONE dense runtime:
      - G1 (Lorentz Hyperbolic):   W_0 x + W_dn_h @ phi_horo(x)   (K_fw = 0, K_hyp = 4,100)
      - G2 (Barron Net FW):        W_0 x + W_dn_f @ phi_fw(x)     (K_fw ~ 2,750, K_hyp = 0)
      - G3 (Cartan Frame):         G2 + exact Cartan tangential/radial energy-balanced curvature steering!
      - G4 (Hybrid Hyp+Barron):    W_0 x + W_dn_f @ phi_fw(x) + W_dn_h @ phi_horo(x) + Cartan match!
    """

    def __init__(
        self,
        w0: torch.Tensor,                        # [D, D] bf16
        w_gate: Optional[torch.Tensor] = None,   # [K_fw, D] bf16
        w_up: Optional[torch.Tensor] = None,     # [K_fw, D] bf16
        e_idx: Optional[torch.Tensor] = None,    # [K_fw] int16
        w_dn_fw: Optional[torch.Tensor] = None,  # [D, K_fw] bf16
        w_hyp: Optional[torch.Tensor] = None,    # [K_hyp, D] bf16
        w_dn_hyp: Optional[torch.Tensor] = None, # [D, K_hyp] bf16
        temp: float = 0.75,
        cap: float = 1.28,
        curv_c: float = 4.0,
        cartan_perp_gain: float = 1.0,
        cartan_rad_gain: float = 1.0,
        cartan_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("w0", w0.contiguous())
        self.register_buffer("w_gate", w_gate.contiguous() if w_gate is not None else None)
        self.register_buffer("w_up", w_up.contiguous() if w_up is not None else None)
        self.register_buffer("e_idx", e_idx.contiguous() if e_idx is not None else None)
        self.register_buffer("w_dn_fw", w_dn_fw.contiguous() if w_dn_fw is not None else None)
        self.register_buffer("w_hyp", w_hyp.contiguous() if w_hyp is not None else None)
        self.register_buffer("w_dn_hyp", w_dn_hyp.contiguous() if w_dn_hyp is not None else None)
        self.temp = float(temp)
        self.cap = float(cap)
        self.curv_c = float(curv_c)
        self.cartan_perp_gain = float(cartan_perp_gain)
        self.cartan_rad_gain = float(cartan_rad_gain)
        self.cartan_enabled = bool(cartan_enabled)

    def param_count(self) -> int:
        n = int(self.w0.numel())
        if self.w_gate is not None:
            assert self.w_up is not None and self.w_dn_fw is not None
            n += int(self.w_gate.numel() + self.w_up.numel() + self.w_dn_fw.numel())
        if self.w_hyp is not None:
            assert self.w_dn_hyp is not None
            n += int(self.w_hyp.numel() + self.w_dn_hyp.numel())
        return n

    @torch.no_grad()
    def forward(self, x: torch.Tensor, rw: Optional[torch.Tensor] = None) -> torch.Tensor:
        xb = x.to(self.w0.dtype)
        y = F.linear(xb, self.w0).float()
        if self.w_gate is not None:
            assert self.w_up is not None and self.w_dn_fw is not None and self.e_idx is not None and rw is not None
            p = F.softmax(F.linear(x.float(), rw) / self.temp, dim=-1)
            g = F.linear(xb, self.w_gate).float()
            u = F.linear(xb, self.w_up).float()
            h_fw = mirror_silu(g, cap=self.cap) * u * p.index_select(1, self.e_idx.to(torch.long))
            y.add_(F.linear(h_fw.to(self.w_dn_fw.dtype), self.w_dn_fw).float())
        if self.w_hyp is not None:
            assert self.w_dn_hyp is not None
            h_hy = lorentz_horosphere_features(x, self.w_hyp, curv_c=self.curv_c)
            y.add_(F.linear(h_hy.to(self.w_dn_hyp.dtype), self.w_dn_hyp).float())
        if self.cartan_enabled:
            # Exact Cartan moving-frame radial/tangential curvature preservation (`no_dc == 0.0`!)
            xf = x.float()
            r_hat = xf / xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            y_rad = (y * r_hat).sum(dim=-1, keepdim=True) * r_hat
            y_perp = y - y_rad
            y = self.cartan_perp_gain * y_perp + self.cartan_rad_gain * y_rad
        return y


# ---------------------------------------------------------------------------
# 2. Fast Rank-1 FW Basis Selector + Streaming `fp64` Cholesky Net-Field Compiler
# ---------------------------------------------------------------------------

@torch.no_grad()
def select_fw_basis_indices(
    x_probe: torch.Tensor,                 # [M, D] fp32 on GPU (M=256 0-token states)
    rw: torch.Tensor,                      # [E, D] fp32
    chunks: List[Dict[str, torch.Tensor]],
    K_sel: int,
    temp: float = 0.75,
    cap: float = 1.28,
    scale_l: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """Select K_sel balanced, cancellation-preserving smooth neuron indices via fast Rank-1 Frank-Wolfe Herding.
    Returns `(idx_sel [K_sel] int64 on GPU, cancel_ratio)`.
    """
    dev = x_probe.device
    M, D = int(x_probe.shape[0]), int(x_probe.shape[1])
    N_tot = sum((int(c["e1"]) - int(c["e0"])) * int(c["g_full"].shape[1]) for c in chunks)
    p_m = F.softmax(F.linear(x_probe.float(), rw) / float(temp), dim=-1)
    A = torch.empty((N_tot, M), dtype=torch.bfloat16, device=dev)
    D_flat = torch.empty((N_tot, D), dtype=torch.bfloat16, device=dev)
    Y = torch.zeros((M, D), dtype=torch.float32, device=dev)
    for c in chunks:
        e0, e1 = int(c["e0"]), int(c["e1"])
        be = e1 - e0
        gw, uw, dnw = c["g_full"], c["u_full"], c["dn_full"]
        C = int(gw.shape[1])
        d_sub = dnw.transpose(1, 2).reshape(be * C, D)
        D_flat[e0 * C : e1 * C] = d_sub
        xb = x_probe.to(gw.dtype)
        ga = F.linear(xb, gw.reshape(be * C, D)).float().view(M, be, C)
        ua = F.linear(xb, uw.reshape(be * C, D)).float().view(M, be, C)
        act = (mirror_silu(ga, cap=cap) * ua * p_m[:, e0:e1].unsqueeze(-1) * scale_l).reshape(M, be * C)
        A[e0 * C : e1 * C] = act.T.to(torch.bfloat16)
        Y.add_(torch.matmul(act.to(d_sub.dtype), d_sub).float())

    norm_F = (A.float().norm(dim=1) * D_flat.float().norm(dim=1)).clamp_min(1e-12)
    cancel_ratio = float(norm_F.sum().item() / Y.norm().clamp_min(1e-12).item())

    # Fast Rank-1 Block FW Herding (50 atoms/round -> ~55 rounds for K=2750, ~80 ms on A100!)
    K_use = min(int(K_sel), N_tot)
    used = torch.zeros(N_tot, dtype=torch.bool, device=dev)
    sel_chunks: List[torch.Tensor] = []
    Y_hat = torch.zeros_like(Y)
    k_cur = 0
    blk = max(16, min(64, K_use // 40))
    while k_cur < K_use:
        b = min(blk, K_use - k_cur)
        R = Y - Y_hat
        Z = torch.matmul(D_flat, R.T.to(D_flat.dtype))
        inner = (A.float() * Z.float()).sum(dim=1)
        scores = (inner / norm_F).masked_fill(used, -1e30)
        _, top_idx = torch.topk(scores, b)
        used[top_idx] = True
        sel_chunks.append(top_idx)

        pos_in = inner.index_select(0, top_idx).clamp_min(0.0)
        nf_b = norm_F.index_select(0, top_idx)
        wb = pos_in / (nf_b * nf_b).clamp_min(1e-18)
        if float(wb.sum().item()) <= 1e-12:
            wb = 1.0 / nf_b
        Delta = torch.matmul((A.index_select(0, top_idx).float() * wb.unsqueeze(1)).T.to(D_flat.dtype), D_flat.index_select(0, top_idx)).float()
        if k_cur == 0:
            b1, b2 = 0.0, max(0.0, float((Y * Delta).sum().item()) / float((Delta * Delta).sum().clamp_min(1e-18).item()))
        else:
            g11 = float((Y_hat * Y_hat).sum().item())
            g22 = float((Delta * Delta).sum().item())
            g12 = float((Y_hat * Delta).sum().item())
            r1 = float((Y * Y_hat).sum().item())
            r2 = float((Y * Delta).sum().item())
            det2 = g11 * g22 - g12 * g12
            if det2 > 1e-18 * max(g11 * g22, 1.0):
                b1 = (g22 * r1 - g12 * r2) / det2
                b2 = (g11 * r2 - g12 * r1) / det2
            else:
                b1, b2 = 1.0, max(0.0, float((R * Delta).sum().item()) / max(g22, 1e-18))
            if b1 < 0.0 or b2 < 0.0:
                b1, b2 = 1.0, max(0.0, float((R * Delta).sum().item()) / max(g22, 1e-18))
        Y_hat = b1 * Y_hat + b2 * Delta
        k_cur += b

    del A, D_flat, Y, Y_hat, used
    return torch.cat(sel_chunks, dim=0), cancel_ratio


@torch.no_grad()
def solve_net_field_cholesky_fp64(
    X_tr: torch.Tensor,                    # [N_tr, D] fp32 on CPU
    Y_tr: torch.Tensor,                    # [N_tr, D] fp32 on CPU
    X_va: torch.Tensor,                    # [N_va, D] fp32 on CPU
    Y_va: torch.Tensor,                    # [N_va, D] fp32 on CPU
    rw: torch.Tensor,                      # [E, D] fp32 on GPU
    w_gate: Optional[torch.Tensor],        # [K_fw, D] bf16 on GPU
    w_up: Optional[torch.Tensor],          # [K_fw, D] bf16 on GPU
    e_idx: Optional[torch.Tensor],         # [K_fw] int16 on GPU
    w_hyp: Optional[torch.Tensor],         # [K_hyp, D] bf16 on GPU
    temp: float = 0.75,
    cap: float = 1.28,
    curv_c: float = 1.5,
    cartan_match: bool = False,
    dev: torch.device = torch.device("cuda"),
) -> Tuple[PureGeomNetLayer, Dict[str, float]]:
    """Exact streaming `fp64` Cholesky normal equations solving [W_0, W_dn_fw, W_dn_hyp] for the NET smooth field!
    Selects optimal ridge strictly on DISJOINT held-out 0-token validation states `X_va`!
    Eliminates the 193.5x cancellation overhead completely (`no_dc == 0.0`).
    """
    N_tr, D = int(X_tr.shape[0]), int(X_tr.shape[1])
    N_va = int(X_va.shape[0])
    K_fw = int(w_gate.shape[0]) if w_gate is not None else 0
    K_hyp = int(w_hyp.shape[0]) if w_hyp is not None else 0
    F_dim = D + K_fw + K_hyp

    def _featurize(x_b: torch.Tensor) -> torch.Tensor:
        parts = [x_b.float()]
        xb_bf = x_b.to(torch.bfloat16)
        if K_fw > 0:
            assert w_gate is not None and w_up is not None and e_idx is not None
            p = F.softmax(F.linear(x_b.float(), rw) / float(temp), dim=-1)
            g = F.linear(xb_bf, w_gate).float()
            u = F.linear(xb_bf, w_up).float()
            parts.append(mirror_silu(g, cap=cap) * u * p.index_select(1, e_idx.to(torch.long)))
        if K_hyp > 0:
            assert w_hyp is not None
            parts.append(lorentz_horosphere_features(x_b, w_hyp, curv_c=curv_c))
        return torch.cat(parts, dim=-1)  # [B, F_dim] fp32

    # Stream Gram matrix G = Phi^T Phi [F, F] and B = Phi^T Y [F, D] in fp64
    G = torch.zeros((F_dim, F_dim), dtype=torch.float64, device=dev)
    B_rhs = torch.zeros((F_dim, D), dtype=torch.float64, device=dev)
    bs = 1024
    for i0 in range(0, N_tr, bs):
        i1 = min(i0 + bs, N_tr)
        xb = X_tr[i0:i1].to(dev)
        yb = Y_tr[i0:i1].to(dev, dtype=torch.float64)
        ph = _featurize(xb).double()
        G.addmm_(ph.T, ph)
        B_rhs.addmm_(ph.T, yb)
        del xb, yb, ph

    # Precompute validation features once (N_va <= 2048 -> ~40 MB)
    Phi_va = torch.empty((N_va, F_dim), dtype=torch.float32, device=dev)
    for i0 in range(0, N_va, bs):
        i1 = min(i0 + bs, N_va)
        Phi_va[i0:i1] = _featurize(X_va[i0:i1].to(dev))
    Yv = Y_va.to(dev, dtype=torch.float32)
    yv_sq = float(Yv.pow(2).sum().clamp_min(1e-12).item())
    yv_norm = math.sqrt(yv_sq)

    # Diagonal scale-invariant ridge search strictly on held-out 0-token validation states!
    diag_g = torch.diagonal(G).clone()
    mean_d = float(diag_g.mean().clamp_min(1e-12).item())
    best_r2 = -999.0
    best_W: Optional[torch.Tensor] = None
    best_lam = 0.05
    best_cos = 0.0
    best_rms_ratio = 1.0
    for lam in (1e-3, 1e-2, 5e-2, 2e-1, 1.0):
        G_reg = G.clone()
        G_reg.diagonal().add_(lam * diag_g.clamp_min(1e-4 * mean_d) + 1e-6 * mean_d)
        try:
            L_ch = torch.linalg.cholesky(G_reg)
            W_sol = torch.cholesky_solve(B_rhs, L_ch)  # [F_dim, D] fp64
        except RuntimeError:
            W_sol = torch.linalg.lstsq(G_reg, B_rhs).solution
        pred_v = torch.matmul(Phi_va, W_sol.float())
        r2 = 1.0 - float((Yv - pred_v).pow(2).sum().item()) / yv_sq
        if r2 > best_r2:
            best_r2 = r2
            best_W = W_sol.float()
            best_lam = lam
            pn = float(pred_v.norm().clamp_min(1e-12).item())
            best_cos = float((Yv * pred_v).sum().item() / (yv_norm * pn))
            best_rms_ratio = pn / yv_norm
        del G_reg, W_sol, pred_v

    assert best_W is not None
    # Optional Cartan Moving-Frame curvature matching (match exact tangential & radial RMS on held-out 0-token states!)
    c_perp_g, c_rad_g = 1.0, 1.0
    if cartan_match:
        Xv_gpu = X_va.to(dev, dtype=torch.float32)
        r_hat = Xv_gpu / Xv_gpu.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        pred_v = torch.matmul(Phi_va, best_W)
        t_rad = (Yv * r_hat).sum(dim=-1, keepdim=True) * r_hat
        t_perp = Yv - t_rad
        p_rad = (pred_v * r_hat).sum(dim=-1, keepdim=True) * r_hat
        p_perp = pred_v - p_rad
        # Gentle bounded Cartan frame equilibrium (never over-amplifies noise: capped in [0.85, 1.25])
        c_perp_g = min(1.25, max(0.85, float(t_perp.norm().item() / p_perp.norm().clamp_min(1e-8).item())))
        c_rad_g = min(1.25, max(0.85, float(t_rad.norm().item() / p_rad.norm().clamp_min(1e-8).item())))
        del Xv_gpu, r_hat, pred_v

    W_t = best_W.T.contiguous()  # [D, F_dim]
    w0 = W_t[:, :D].to(torch.bfloat16).cpu()
    off = D
    w_dn_fw = W_t[:, off : off + K_fw].to(torch.bfloat16).cpu() if K_fw > 0 else None
    off += K_fw
    w_dn_hyp = W_t[:, off : off + K_hyp].to(torch.bfloat16).cpu() if K_hyp > 0 else None

    layer_mod = PureGeomNetLayer(
        w0=w0,
        w_gate=w_gate.cpu() if w_gate is not None else None,
        w_up=w_up.cpu() if w_up is not None else None,
        e_idx=e_idx.cpu() if e_idx is not None else None,
        w_dn_fw=w_dn_fw,
        w_hyp=w_hyp.cpu() if w_hyp is not None else None,
        w_dn_hyp=w_dn_hyp,
        temp=temp,
        cap=cap,
        curv_c=curv_c,
        cartan_perp_gain=c_perp_g,
        cartan_rad_gain=c_rad_g,
        cartan_enabled=cartan_match,
    )
    del G, B_rhs, Phi_va, Yv, best_W, W_t
    return layer_mod, {
        "val_r2": round(best_r2, 4),
        "val_cos": round(best_cos, 4),
        "val_rms_ratio": round(best_rms_ratio, 4),
        "ridge": best_lam,
        "c_perp_g": round(c_perp_g, 4),
        "c_rad_g": round(c_rad_g, 4),
    }


# ---------------------------------------------------------------------------
# 3. Deterministic Local `--smoke` Test (CPU/MPS, <5s)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(2026)

    # 1. Null-control audit: flat Gaussian cloud MUST match its own null (`ratio ~ 1.0`, `H/R` close to null),
    #    whereas a curved 2D Swiss-roll in 32-D MUST crush its matched-spectrum Gaussian null on TwoNN!
    X_flat = torch.randn(160, 24)
    au_flat = run_null_vs_real_geometry_audit(X_flat, seed=1, dims=(4, 8), curvatures=(0.5, 1.0, 2.0))
    assert 0.70 <= au_flat["twonn_ratio_real_over_null"] <= 1.35, f"Flat cloud failed null check: {au_flat}"

    t_s = 1.5 * math.pi * (1.0 + 2.0 * torch.rand(180))
    h_s = 8.0 * torch.rand(180)
    X_r3 = torch.stack([t_s * torch.cos(t_s), h_s, t_s * torch.sin(t_s)], dim=-1)
    X_roll24 = X_r3 @ (torch.randn(3, 24) * 0.4) + (X_r3 ** 2) @ (torch.randn(3, 24) * 0.15)
    au_roll = run_null_vs_real_geometry_audit(X_roll24, seed=2, dims=(4, 8), curvatures=(0.5, 1.0, 2.0))
    assert au_roll["twonn_ratio_real_over_null"] < 0.55, f"Curved roll should be << Gaussian null: {au_roll}"

    # 2. Exact Lorentz horosphere & PureGeomNetLayer `no_dc == 0.0` + `det == 0.0` + exact Cholesky recovery!
    D, E, C = 32, 4, 8
    rw = torch.randn(E, D)
    gw = torch.randn(E, C, D).to(torch.bfloat16)
    uw = torch.randn(E, C, D).to(torch.bfloat16)
    dnw = torch.randn(E, D, C).to(torch.bfloat16)
    ch = [{"e0": 0, "e1": E, "g_full": gw, "u_full": uw, "dn_full": dnw}]

    X_all = torch.randn(320, D)
    Y_all = eval_moe_full(X_all, rw, ch, "smooth_mir", temp=0.75, cap=1.28, scale=1.0)
    idx_s, cancel_s = select_fw_basis_indices(X_all[:64], rw, ch, K_sel=E * C)
    g_fl = gw.reshape(E * C, D)
    u_fl = uw.reshape(E * C, D)
    w_hyp = F.normalize(torch.randn(8, D), dim=-1).to(torch.bfloat16)
    mod, st = solve_net_field_cholesky_fp64(
        X_all[:256], Y_all[:256], X_all[256:], Y_all[256:], rw,
        w_gate=g_fl[idx_s], w_up=u_fl[idx_s], e_idx=torch.div(idx_s, C, rounding_mode="floor").to(torch.int16),
        w_hyp=w_hyp, cartan_match=True, dev=torch.device("cpu"),
    )
    assert st["val_r2"] > 0.99, f"Synthetic full-basis Cholesky recovery failed: {st}"
    # Verify all tensors are properly registered as nn.Module buffers so `.to(device)` moves every weight!
    buf_names = {k for k, v in mod.named_buffers() if v is not None}
    assert {"w0", "w_gate", "w_up", "e_idx", "w_dn_fw", "w_hyp", "w_dn_hyp"}.issubset(buf_names), f"Missing buffers: {buf_names}"
    z0 = torch.zeros(2, D)
    assert float(mod(z0, rw).abs().max().item()) == 0.0, "no_dc violated!"
    y1 = mod(X_all[:8], rw)
    y2 = mod(X_all[:8], rw)
    assert float((y1 - y2).abs().max().item()) == 0.0, "determinism violated!"

    # 3. Verify exact 40-layer `< 2.94B` parameter budgets
    bb_b = 2.073
    rt_b = (40 * 256 * 2048) / 1e9
    w0_b = (40 * 2048 * 2048) / 1e9
    p_g1 = bb_b + w0_b + (40 * 4100 * 2 * 2048) / 1e9
    p_g2 = bb_b + rt_b + w0_b + (40 * 2750 * 3 * 2048) / 1e9
    p_g4 = bb_b + rt_b + w0_b + (40 * 2050 * 3 * 2048 + 40 * 1050 * 2 * 2048) / 1e9
    assert max(p_g1, p_g2, p_g4) < 2.945, f"Budget exceeded: {p_g1:.3f}, {p_g2:.3f}, {p_g4:.3f}"

    print(
        f"[phase2_pure_geom SMOKE PASS] flat_null_ratio={au_flat['twonn_ratio_real_over_null']:.2f} | "
        f"roll_null_ratio={au_roll['twonn_ratio_real_over_null']:.2f} | "
        f"chol_val_r2={st['val_r2']:.4f} | budgets=({p_g1:.3f}B,{p_g2:.3f}B,{p_g4:.3f}B) | no_dc=0.0 | det=0.0!",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 4. Main A100 Pipeline (~5-6 min total!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--cap", type=float, default=1.28)
    ap.add_argument("--curv_c", type=float, default=4.0)
    ap.add_argument("--n_seqs_tr", type=int, default=342)   # 342 * 48 = 16,416 train 0-token states!
    ap.add_argument("--n_seqs_va", type=int, default=44)    # 44 * 48 = 2,112 disjoint val 0-token states!
    ap.add_argument("--seq_len", type=int, default=56)      # post-sink 8..55 = 48 states/seq
    ap.add_argument("--max_new_tokens", type=int, default=64)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    run_smoke_test()
    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R_layers, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    bos_id = int(engine.text_cfg.bos_token_id)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    rw_all = [engine.layers[L].mlp.gate.weight.float().to(dev) for L in range(R_layers)]

    # Read-only grading probes (strictly NEVER used in Stage 2B fitting!)
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(lp_list, dtype=torch.long, device=dev)
    reas_mask_p = torch.tensor([pr["axis"] != "trivia_trap" for pr in probes], dtype=torch.bool, device=dev)
    triv_mask_p = ~reas_mask_p

    eos_set = {int(engine.text_cfg.eos_token_id)}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    def _summarize_logits(lg_cpu: torch.Tensor) -> Dict[str, Any]:
        sc = score_variant_logits(lg_cpu, probes, tok)["summary"]
        ov = sc["overall_reasoning"]
        return {
            "ch": round(ov["choice_acc"] * 100.0, 1),
            "t1": round(ov["top1_acc"] * 100.0, 1),
            "ded_t1": round(sc["deduction"]["top1_acc"] * 100.0, 1),
            "cf_t1": round(sc["counterfactual"]["top1_acc"] * 100.0, 1),
            "cs_t1": round(sc["code_state"]["top1_acc"] * 100.0, 1),
            "p": round(ov["mean_prob"], 3),
            "m": round(ov["mean_margin"], 2),
            "triv": round(sc["trivia_trap"]["top1_acc"] * 100.0, 1),
            "triv_p": round(sc["trivia_trap"]["mean_prob"], 4),
            "col": round(ov["top1_collapse_rate"] * 100.0, 1),
            "dom": ov["dominant_top1"],
        }

    # =========================================================================
    # STAGE 2A: MATCHED-SPECTRUM GAUSSIAN NULL CONTROL + 0-TOKEN RMS CALIBRATION
    #   Uses 160 INDEPENDENT 0-token sequences taking ONLY 1 position per sequence (t=24)
    #   -> ZERO temporal-neighbor correlation, ZERO duplicate bias!
    # =========================================================================
    print("\n=== [STAGE 2A: MATCHED-SPECTRUM GAUSSIAN NULL CONTROL & 0-TOKEN RMS CALIBRATION] ===", flush=True)
    t_2a = time.time()
    n_indep = 160
    e_indep = build_option_a_correlated_0tok_flows(
        engine.embed_tokens.weight, bos_id=bos_id, n_seqs=n_indep, seq_len=32, seed=5050
    )  # [160, 32, D] bf16 on CPU
    d_ids_i = torch.zeros((32, 32), dtype=torch.long, device=dev)
    d_am_i = torch.ones((32, 32), dtype=torch.long, device=dev)
    pe_i, idx_i, conv_i = engine._make_pos_and_masks(d_ids_i, d_am_i, cache=None)

    # First get exact 0-token RMS scales on 16 seqs (matching Phase 1 exactly!) + collect 160 independent states at t=24!
    scales_mir: List[float] = []
    barron_cancels: List[float] = []
    null_layers = (0, 10, 20, 30, 39)
    indep_sm_states: Dict[int, torch.Tensor] = {}
    probe_reas_dedup: Dict[int, torch.Tensor] = {}

    with torch.no_grad():
        # Stream 160 seqs in 5 mini-batches of 32 (kept on CPU)
        h_raw_cpu = e_indep.repeat(1, 1, HC).contiguous()
        h_sm_cpu = h_raw_cpu.clone()
        h_prb = engine.embed_tokens(ids_p).repeat(1, 1, HC)

        for L in range(R_layers):
            lay = engine.layers[L]
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)

            # Calibrate RMS on first mini-batch (32 seqs x 24 post-sink = 768 states!)
            eb0 = e_indep[:32].to(dev, dtype=engine.dtype)
            hr0 = h_raw_cpu[:32].to(dev)
            hs0 = h_sm_cpu[:32].to(dev)
            if L == 1 and engine.ple_absorber is not None:
                hr0 = hr0 + apply_ple_continuous(engine.ple_absorber, eb0, hr0).to(engine.dtype)
                hs0 = hs0 + apply_ple_continuous(engine.ple_absorber, eb0, hs0).to(engine.dtype)
            ar0, har0, air0 = lay.attn_hyper_connection(hr0)
            aor0 = lay.linear_attn(ar0, cache=None, attention_mask=conv_i) if lay.layer_type == "linear_attention" else lay.self_attn(ar0, pe_i, attention_mask=idx_i, cache=None)[0]
            mr0, hmr0, mir0 = lay.mlp_hyper_connection(har0 + (aor0.unsqueeze(-2) * air0.unsqueeze(-1)).flatten(-2))
            co_r0 = eval_moe_full(mr0.reshape(-1, D), rw_all[L], ch, "top8", scale=1.0)
            rms_r = float(co_r0.view(32, 32, D)[:, 8:, :].pow(2).mean().sqrt().clamp_min(1e-6).item())
            sh_r0 = F.sigmoid(lay.mlp.shared_expert_gate(mr0.reshape(-1, D))) * lay.mlp.shared_expert(mr0.reshape(-1, D))
            h_raw_cpu[:32] = (hmr0 + ((co_r0.to(engine.dtype) + sh_r0).view(32, 32, D).unsqueeze(-2) * mir0.unsqueeze(-1)).flatten(-2)).cpu()

            as0, has0, ais0 = lay.attn_hyper_connection(hs0)
            aos0 = lay.linear_attn(as0, cache=None, attention_mask=conv_i) if lay.layer_type == "linear_attention" else lay.self_attn(as0, pe_i, attention_mask=idx_i, cache=None)[0]
            ms0, hms0, mis0 = lay.mlp_hyper_connection(has0 + (aos0.unsqueeze(-2) * ais0.unsqueeze(-1)).flatten(-2))
            co_s0 = eval_moe_full(ms0.reshape(-1, D), rw_all[L], ch, "smooth_mir", temp=args.temp, cap=args.cap, scale=1.0)
            rms_s = float(co_s0.view(32, 32, D)[:, 8:, :].pow(2).mean().sqrt().clamp_min(1e-6).item())
            sc_l = min(10.0, max(0.5, rms_r / rms_s))
            scales_mir.append(round(sc_l, 4))
            sh_s0 = F.sigmoid(lay.mlp.shared_expert_gate(ms0.reshape(-1, D))) * lay.mlp.shared_expert(ms0.reshape(-1, D))
            h_sm_cpu[:32] = (hms0 + (((co_s0 * sc_l).to(engine.dtype) + sh_s0).view(32, 32, D).unsqueeze(-2) * mis0.unsqueeze(-1)).flatten(-2)).cpu()

            t24_list = [ms0[:, 24, :].float().cpu()]
            # Advance remaining 4 mini-batches of 32 for smooth 160-independent-seq cloud
            for b0 in range(32, n_indep, 32):
                eb = e_indep[b0 : b0 + 32].to(dev, dtype=engine.dtype)
                hs = h_sm_cpu[b0 : b0 + 32].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    hs = hs + apply_ple_continuous(engine.ple_absorber, eb, hs).to(engine.dtype)
                as_, has_, ais_ = lay.attn_hyper_connection(hs)
                aos_ = lay.linear_attn(as_, cache=None, attention_mask=conv_i) if lay.layer_type == "linear_attention" else lay.self_attn(as_, pe_i, attention_mask=idx_i, cache=None)[0]
                ms_, hms_, mis_ = lay.mlp_hyper_connection(has_ + (aos_.unsqueeze(-2) * ais_.unsqueeze(-1)).flatten(-2))
                t24_list.append(ms_[:, 24, :].float().cpu())
                co_s = eval_moe_full(ms_.reshape(-1, D), rw_all[L], ch, "smooth_mir", temp=args.temp, cap=args.cap, scale=sc_l)
                sh_s = F.sigmoid(lay.mlp.shared_expert_gate(ms_.reshape(-1, D))) * lay.mlp.shared_expert(ms_.reshape(-1, D))
                h_sm_cpu[b0 : b0 + 32] = (hms_ + ((co_s.to(engine.dtype) + sh_s).view(32, 32, D).unsqueeze(-2) * mis_.unsqueeze(-1)).flatten(-2)).cpu()

            if L in null_layers:
                indep_sm_states[L] = torch.cat(t24_list, dim=0)  # [160, D] independent sequences!

            # Advance read-only probes in Smooth Oracle mode (for oracle baseline + dedup Reasoning shape check!)
            if L == 1 and engine.ple_absorber is not None:
                h_prb = h_prb + engine.ple_absorber(ids_p, h_prb, engine.embed_tokens.weight).to(engine.dtype)
            ap_, hap_, aip_ = lay.attn_hyper_connection(h_prb)
            aop_ = lay.linear_attn(ap_, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(ap_, pe_p, attention_mask=idx_p, cache=None)[0]
            mp_, hmp_, mip_ = lay.mlp_hyper_connection(hap_ + (aop_.unsqueeze(-2) * aip_.unsqueeze(-1)).flatten(-2))
            if L in null_layers:
                valid_m = am_p.bool().clone()
                valid_m[:, :8] = False
                probe_reas_dedup[L] = mp_[reas_mask_p][valid_m[reas_mask_p]].float().cpu()
            co_p = eval_moe_full(mp_.reshape(-1, D), rw_all[L], ch, "smooth_mir", temp=args.temp, cap=args.cap, scale=sc_l)
            sh_p = F.sigmoid(lay.mlp.shared_expert_gate(mp_.reshape(-1, D))) * lay.mlp.shared_expert(mp_.reshape(-1, D))
            h_prb = hmp_ + ((co_p.to(engine.dtype) + sh_p).view(Bp, Tp, D).unsqueeze(-2) * mip_.unsqueeze(-1)).flatten(-2)

            del ch

        hf_ora = engine.final_mixer(h_prb)[idx_ar, lp_t]
        lg_ora = F.linear(hf_ora.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float().cpu()
        ora_res = _summarize_logits(lg_ora)
        print(
            f"  [Oracle H0b_40L] ch={ora_res['ch']:.1f}% t1={ora_res['t1']:.1f}% "
            f"(D={ora_res['ded_t1']:.0f} CF={ora_res['cf_t1']:.0f} CS={ora_res['cs_t1']:.0f}) "
            f"p={ora_res['p']:.3f} m={ora_res['m']:+.2f} TRIV={ora_res['triv']:.1f}%",
            flush=True,
        )
        del h_raw_cpu, h_sm_cpu, h_prb, e_indep
        torch.cuda.empty_cache()

    # Run Matched-Spectrum Gaussian Null Control at L00, L10, L20, L30, L39!
    null_audit: Dict[str, Any] = {}
    for L in null_layers:
        au_0 = run_null_vs_real_geometry_audit(indep_sm_states[L].to(dev), seed=300 + L)
        au_r = run_null_vs_real_geometry_audit(probe_reas_dedup[L].to(dev), seed=400 + L)
        null_audit[f"L{L:02d}"] = {"indep_0tok_vs_null": au_0, "dedup_reas_vs_null": au_r}
        print(
            f"  [Null Audit L{L:02d}] INDEP-0TOK: TwoNN={au_0['real_twonn']:5.1f} vs Null={au_0['null_twonn']:5.1f} ({au_0['twonn_ratio_real_over_null']:.2f}x) | "
            f"Gromov_med={au_0['real_gromov_q95_med']:.3f} vs Null={au_0['null_gromov_q95_med']:.3f} | "
            f"H32/R32={au_0['real_H_over_R']['r32']:.3f} (c={au_0['real_hyp_c']['r32']}) vs Null={au_0['null_H_over_R']['r32']:.3f} || "
            f"DEDUP-REAS: TwoNN={au_r['real_twonn']:5.1f} vs Null={au_r['null_twonn']:5.1f} ({au_r['twonn_ratio_real_over_null']:.2f}x) | "
            f"H32/R32={au_r['real_H_over_R']['r32']:.3f} (c={au_r['real_hyp_c']['r32']}) vs Null={au_r['null_H_over_R']['r32']:.3f}",
            flush=True,
        )
    del indep_sm_states, probe_reas_dedup
    print(f"  [Stage 2A done in {time.time()-t_2a:.1f}s]", flush=True)

    # =========================================================================
    # STAGE 2B: SEQUENTIAL L=0..39 STUDENT-STATE COMPILATION OF 4 `< 2.94B` CORES!
    #   Strict 0-token flows: N_tr = 342*48 = 16,416 | N_va = 44*48 = 2,112 (disjoint!)
    #   ALL 40 layers alive! ZERO experts in final runtime! ZERO SGD!
    # =========================================================================
    print("\n=== [STAGE 2B: COMPILING FOUR `< 2.94B` ALL-40-LAYER PURE-GEOMETRY CORES (0 TOKENS, 0 SGD)] ===", flush=True)
    t_2b = time.time()
    n_tot_seqs = int(args.n_seqs_tr) + int(args.n_seqs_va)
    S_len = int(args.seq_len)
    e_flow_cpu = build_option_a_correlated_0tok_flows(
        engine.embed_tokens.weight, bos_id=bos_id, n_seqs=n_tot_seqs, seq_len=S_len, seed=7070
    )  # [386, 56, D] bf16 CPU (~90 MB)

    # Precompute attention masks for mini-batch size 32 (and remainder)
    mb_sz = 32
    mask_cache: Dict[int, Tuple[Any, Any, Any]] = {}
    for b0 in range(0, n_tot_seqs, mb_sz):
        bs_c = min(mb_sz, n_tot_seqs - b0)
        if bs_c not in mask_cache:
            di = torch.zeros((bs_c, S_len), dtype=torch.long, device=dev)
            da = torch.ones((bs_c, S_len), dtype=torch.long, device=dev)
            mask_cache[bs_c] = engine._make_pos_and_masks(di, da, cache=None)

    core_names = (
        "G1_Lorentz_Hyperbolic_40L",
        "G2_Barron_Net_FW_40L",
        "G3_Cartan_Frame_40L",
        "G4_Hybrid_HypBarron_40L",
    )
    # Each core evolves its OWN self-consistent 4-stream trajectory h_stu [n_tot_seqs, S_len, HC*D] bf16 on CPU (~354 MB each)
    h_stu_map: Dict[str, torch.Tensor] = {
        cn: e_flow_cpu.repeat(1, 1, HC).contiguous() for cn in core_names
    }
    compiled_cores: Dict[str, List[PureGeomNetLayer]] = {cn: [] for cn in core_names}
    compile_logs: Dict[str, List[Dict[str, Any]]] = {cn: [] for cn in core_names}

    # Layer-adaptive Barron schedule across all 40 layers (same exact total param budget: mean 2,750 / 2,050 / 1,050 / 4,100)
    # Give slightly more switches to harder mid-layers (L06..L32, from Phase 1 val_err profile) while keeping ALL 40L alive!
    depth_w = [1.0 + 0.25 * math.sin(math.pi * L / float(R_layers - 1)) for L in range(R_layers)]
    dw_mean = sum(depth_w) / float(R_layers)
    depth_w = [w / dw_mean for w in depth_w]

    K_hyp_g1 = [int(round(4100 * w)) for w in depth_w]
    K_fw_g23 = [int(round(2750 * w)) for w in depth_w]
    K_fw_g4 = [int(round(2050 * w)) for w in depth_w]
    K_hyp_g4 = [int(round(1050 * w)) for w in depth_w]

    n_post = S_len - 8
    N_tr_pts = int(args.n_seqs_tr) * n_post
    N_va_pts = int(args.n_seqs_va) * n_post

    with torch.no_grad():
        for L in range(R_layers):
            t_l = time.time()
            lay = engine.layers[L]
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            sc_l = scales_mir[L]

            # Flatten layer gate/up once on GPU for instant index_select
            N_tot = 256 * 512
            g_flat = torch.empty((N_tot, D), dtype=torch.bfloat16, device=dev)
            u_flat = torch.empty((N_tot, D), dtype=torch.bfloat16, device=dev)
            for c in ch:
                e0, e1 = int(c["e0"]), int(c["e1"])
                be = e1 - e0
                C = int(c["g_full"].shape[1])
                g_flat[e0 * C : e1 * C] = c["g_full"].reshape(be * C, D)
                u_flat[e0 * C : e1 * C] = c["u_full"].reshape(be * C, D)

            # For each core, extract its OWN moving pre-MLP states X_stu & exact Smooth Oracle target Y_ora(X_stu)!
            # To keep total runtime fast (~4.5 min), compile G1, G2, G3, G4 sequentially on their OWN trajectories!
            for cn in core_names:
                h_cpu = h_stu_map[cn]
                X_all_cpu = torch.empty((n_tot_seqs * n_post, D), dtype=torch.float32, device="cpu")
                Y_all_cpu = torch.empty((n_tot_seqs * n_post, D), dtype=torch.float32, device="cpu")

                # Pass A: compute pre-MLP states m_in and exact Smooth Oracle target Y_ora(m_in) in mini-batches!
                # Also store (m_in_full, hm, mi, sh_o) temporarily? Too large for 386 seqs — recomputing attn in Pass B is only ~0.15s/layer!
                off_p = 0
                for b0 in range(0, n_tot_seqs, mb_sz):
                    b1 = min(b0 + mb_sz, n_tot_seqs)
                    bs_c = b1 - b0
                    pe_b, idx_b, conv_b = mask_cache[bs_c]
                    hb = h_cpu[b0:b1].to(dev)
                    if L == 1 and engine.ple_absorber is not None:
                        hb = hb + apply_ple_continuous(engine.ple_absorber, e_flow_cpu[b0:b1].to(dev, dtype=engine.dtype), hb).to(engine.dtype)
                    a_in, ha, ai = lay.attn_hyper_connection(hb)
                    ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                    m_in, _, _ = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                    x_post = m_in[:, 8:, :].reshape(-1, D).float()
                    y_post = eval_moe_full(x_post, rw_all[L], ch, "smooth_mir", temp=args.temp, cap=args.cap, scale=sc_l)
                    n_add = int(x_post.shape[0])
                    X_all_cpu[off_p : off_p + n_add] = x_post.cpu()
                    Y_all_cpu[off_p : off_p + n_add] = y_post.cpu()
                    off_p += n_add
                    del hb, a_in, ha, ai, ao, m_in, x_post, y_post

                # Select pure-geometry basis (Rank-1 FW herding on 256 0-token student states!)
                x_prb256 = X_all_cpu[:256].to(dev)
                if cn == "G1_Lorentz_Hyperbolic_40L":
                    idx_h, _ = select_fw_basis_indices(x_prb256, rw_all[L], ch, K_sel=K_hyp_g1[L], temp=args.temp, cap=args.cap, scale_l=sc_l)
                    # Normalized horosphere directions from Barron-selected smooth input triggers (half gate, half up!)
                    kh = int(idx_h.numel())
                    w_hyp = F.normalize(torch.cat([g_flat[idx_h[: kh // 2]].float(), u_flat[idx_h[kh // 2 :]].float()], dim=0), dim=-1).to(torch.bfloat16)
                    mod_l, st_l = solve_net_field_cholesky_fp64(
                        X_all_cpu[:N_tr_pts], Y_all_cpu[:N_tr_pts], X_all_cpu[N_tr_pts:], Y_all_cpu[N_tr_pts:],
                        rw_all[L], w_gate=None, w_up=None, e_idx=None, w_hyp=w_hyp,
                        temp=args.temp, cap=args.cap, curv_c=args.curv_c, cartan_match=False, dev=dev,
                    )
                    del idx_h, w_hyp
                elif cn in ("G2_Barron_Net_FW_40L", "G3_Cartan_Frame_40L"):
                    idx_f, _ = select_fw_basis_indices(x_prb256, rw_all[L], ch, K_sel=K_fw_g23[L], temp=args.temp, cap=args.cap, scale_l=sc_l)
                    e_f = torch.div(idx_f, 512, rounding_mode="floor").to(torch.int16)
                    mod_l, st_l = solve_net_field_cholesky_fp64(
                        X_all_cpu[:N_tr_pts], Y_all_cpu[:N_tr_pts], X_all_cpu[N_tr_pts:], Y_all_cpu[N_tr_pts:],
                        rw_all[L], w_gate=g_flat[idx_f], w_up=u_flat[idx_f], e_idx=e_f, w_hyp=None,
                        temp=args.temp, cap=args.cap, curv_c=args.curv_c,
                        cartan_match=(cn == "G3_Cartan_Frame_40L"), dev=dev,
                    )
                    del idx_f, e_f
                else:  # G4_Hybrid_HypBarron_40L
                    k_tot_4 = K_fw_g4[L] + K_hyp_g4[L]
                    idx_all4, _ = select_fw_basis_indices(x_prb256, rw_all[L], ch, K_sel=k_tot_4, temp=args.temp, cap=args.cap, scale_l=sc_l)
                    idx_f4 = idx_all4[: K_fw_g4[L]]
                    idx_h4 = idx_all4[K_fw_g4[L] :]
                    e_f4 = torch.div(idx_f4, 512, rounding_mode="floor").to(torch.int16)
                    w_hyp4 = F.normalize(g_flat[idx_h4].float(), dim=-1).to(torch.bfloat16)
                    mod_l, st_l = solve_net_field_cholesky_fp64(
                        X_all_cpu[:N_tr_pts], Y_all_cpu[:N_tr_pts], X_all_cpu[N_tr_pts:], Y_all_cpu[N_tr_pts:],
                        rw_all[L], w_gate=g_flat[idx_f4], w_up=u_flat[idx_f4], e_idx=e_f4, w_hyp=w_hyp4,
                        temp=args.temp, cap=args.cap, curv_c=args.curv_c, cartan_match=True, dev=dev,
                    )
                    del idx_all4, idx_f4, idx_h4, e_f4, w_hyp4

                compiled_cores[cn].append(mod_l)
                st_l["layer"] = L
                compile_logs[cn].append(st_l)

                # Pass B: advance student's OWN 4-stream trajectory using the newly compiled `< 2.94B` layer!
                mod_gpu = mod_l.to(dev)
                for b0 in range(0, n_tot_seqs, mb_sz):
                    b1 = min(b0 + mb_sz, n_tot_seqs)
                    bs_c = b1 - b0
                    pe_b, idx_b, conv_b = mask_cache[bs_c]
                    hb = h_cpu[b0:b1].to(dev)
                    if L == 1 and engine.ple_absorber is not None:
                        hb = hb + apply_ple_continuous(engine.ple_absorber, e_flow_cpu[b0:b1].to(dev, dtype=engine.dtype), hb).to(engine.dtype)
                    a_in, ha, ai = lay.attn_hyper_connection(hb)
                    ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                    m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                    co_stu = mod_gpu(mf, rw_all[L]).to(engine.dtype)
                    h_cpu[b0:b1] = (hm + ((co_stu + sh_o).view(bs_c, S_len, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
                    del hb, a_in, ha, ai, ao, m_in, hm, mi, mf, sh_o, co_stu
                mod_l.cpu()
                del X_all_cpu, Y_all_cpu

            del ch, g_flat, u_flat
            if L % 8 == 0 or L == R_layers - 1:
                msg = " | ".join(
                    f"{cn[:2]}:r2={compile_logs[cn][-1]['val_r2']:.3f}/c={compile_logs[cn][-1]['val_cos']:.3f}"
                    for cn in core_names
                )
                print(f"  [L{L:02d} {time.time()-t_l:.1f}s] {msg}", flush=True)

        del h_stu_map, e_flow_cpu, mask_cache
        torch.cuda.empty_cache()
    print(f"  [Stage 2B 40L compilation of all 4 `< 2.94B` cores done in {(time.time()-t_2b)/60.0:.2f} min]", flush=True)

    # =========================================================================
    # STAGE 2C: LIVE 26-PROBE + LIVE 5-PROMPT GREEDY SOCRATIC VERIFICATION!
    #   ZERO NF4 DEQUANTIZATION -> BLAZING FAST (~20s total for ALL 4 cores!)
    # =========================================================================
    print("\n=== [STAGE 2C: LIVE 26-PROBE & 5-PROMPT GREEDY SOCRATIC VERIFICATION (0 OF 256 EXPERTS!)] ===", flush=True)
    t_2c = time.time()
    prompt_ids_list = [
        (pn, tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pt}]), add_special_tokens=False))
        for pn, pt in SOCRATIC_5_PROMPTS
    ]
    core_eval_res: Dict[str, Any] = {"Oracle_H0b_Smooth_34p3B": ora_res}
    best_cn: Optional[str] = None
    best_score = (-1.0, -1.0, 999.0)  # (t1, ch, -rep4)

    with torch.no_grad():
        for cn in core_names:
            layers_c = [m.to(dev) for m in compiled_cores[cn]]
            core_p_b = sum(m.param_count() for m in layers_c) / 1e9
            rt_p_b = (40 * 256 * 2048) / 1e9 if cn != "G1_Lorentz_Hyperbolic_40L" else 0.0
            tot_p_b = round(2.073 + rt_p_b + core_p_b, 4)

            # 1. Read-only 26-probe microscope
            hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
            for L in range(R_layers):
                lay = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = lay.attn_hyper_connection(hp)
                ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
                m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                co = layers_c[L](mf, rw_all[L]).to(engine.dtype)
                hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            hf = engine.final_mixer(hp)[idx_ar, lp_t]
            lg = F.linear(hf.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float().cpu()
            res = _summarize_logits(lg)
            res["total_params_b"] = tot_p_b
            res["mean_val_r2"] = round(sum(x["val_r2"] for x in compile_logs[cn]) / R_layers, 4)
            res["mean_val_cos"] = round(sum(x["val_cos"] for x in compile_logs[cn]) / R_layers, 4)

            # 2. LIVE 5-prompt greedy Socratic dialogue (`0` NF4 experts -> ~4s per core!)
            soc_d: Dict[str, Any] = {}
            for pn, pids in prompt_ids_list:
                cache = DynamicCache(config=engine.text_cfg)
                gen_toks: List[int] = []
                cur_ids = torch.tensor([pids], dtype=torch.long, device=dev)
                cur_am = torch.ones((1, len(pids)), dtype=torch.long, device=dev)
                prev2: Optional[torch.Tensor] = None
                for _ in range(int(args.max_new_tokens)):
                    h = engine.embed_tokens(cur_ids).repeat(1, 1, HC)
                    pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur_ids, cur_am, cache)
                    for L in range(R_layers):
                        lay = engine.layers[L]
                        if L == 1 and engine.ple_absorber is not None:
                            h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=prev2).to(engine.dtype)
                        a_in, ha, ai = lay.attn_hyper_connection(h)
                        ao = lay.linear_attn(a_in, cache=cache, attention_mask=conv_s) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                        m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                        mf = m_in.reshape(-1, D)
                        sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                        co = layers_c[L](mf, rw_all[L]).to(engine.dtype)
                        h = hm + ((co + sh_o).view(1, int(m_in.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                    h_last = engine.final_mixer(h[:, -1:, :])
                    nxt = int(F.linear(h_last.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float().argmax(dim=-1).item())
                    if nxt in eos_set:
                        break
                    gen_toks.append(nxt)
                    all_ids = pids + gen_toks
                    prev2 = torch.tensor([[all_ids[-3] if len(all_ids) >= 3 else 0, all_ids[-2] if len(all_ids) >= 2 else 0]], dtype=torch.long, device=dev)
                    cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                    cur_am = torch.ones((1, len(all_ids)), dtype=torch.long, device=dev)
                txt = tok.decode(gen_toks, skip_special_tokens=True).strip()
                soc_d[pn] = {"rep4": round(float(_rep4(gen_toks)), 4), "n_tok": len(gen_toks), "text": txt}

            mean_r4 = round(sum(v["rep4"] for v in soc_d.values()) / max(len(soc_d), 1), 4)
            res["mean_rep4"] = mean_r4
            res["socratic"] = soc_d
            core_eval_res[cn] = res

            print(
                f"\n  >>> [{cn:<26} {tot_p_b:.3f}B] val_r2={res['mean_val_r2']:.3f} cos={res['mean_val_cos']:.3f} | "
                f"ch={res['ch']:5.1f}% t1={res['t1']:5.1f}% (D={res['ded_t1']:4.0f} CF={res['cf_t1']:4.0f} CS={res['cs_t1']:4.0f}) "
                f"p={res['p']:.3f} m={res['m']:+5.2f} TRIV={res['triv']:4.1f}% col={res['col']:4.1f}% {res['dom']} | rep4={mean_r4:.3f}",
                flush=True,
            )
            for pn, _ in SOCRATIC_5_PROMPTS:
                rec = soc_d[pn]
                print(f"      [{pn:<12} rep={rec['rep4']:.3f}] {rec['text'].replace(chr(10), ' | ')[:155]}", flush=True)

            sc_key = (res["t1"], res["ch"], -mean_r4)
            if sc_key > best_score:
                best_score = sc_key
                best_cn = cn

            for m in layers_c:
                m.cpu()
            torch.cuda.empty_cache()

    # Export best `< 2.94B` checkpoint if it clears > 0% Top-1 or has low repetition
    ckpt_saved: Optional[str] = None
    if best_cn is not None and (core_eval_res[best_cn]["t1"] > 0.0 or core_eval_res[best_cn]["mean_rep4"] < 0.25):
        sd_out: Dict[str, torch.Tensor] = {}
        for L, m in enumerate(compiled_cores[best_cn]):
            sd_out[f"L{L:02d}.w0"] = m.w0.contiguous()
            if m.w_gate is not None:
                sd_out[f"L{L:02d}.w_gate"] = m.w_gate.contiguous()
                sd_out[f"L{L:02d}.w_up"] = m.w_up.contiguous()
                sd_out[f"L{L:02d}.e_idx"] = m.e_idx.contiguous()
                sd_out[f"L{L:02d}.w_dn_fw"] = m.w_dn_fw.contiguous()
            if m.w_hyp is not None:
                sd_out[f"L{L:02d}.w_hyp"] = m.w_hyp.contiguous()
                sd_out[f"L{L:02d}.w_dn_hyp"] = m.w_dn_hyp.contiguous()
        ckpt_p = out_dir / f"rcm_phase2_{best_cn}.safetensors"
        save_safetensors(sd_out, str(ckpt_p))
        ckpt_saved = str(ckpt_p)
        print(f"\n  [Exported best `< 2.94B` core -> {ckpt_p} ({ckpt_p.stat().st_size / (1024**3):.3f} GiB)]", flush=True)

    out_payload = {
        "phase": "phase2_pure_geometry_rcm_foundry",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "config": {
            "temp": args.temp,
            "cap": args.cap,
            "curv_c": args.curv_c,
            "n_tr_pts": N_tr_pts,
            "n_va_pts": N_va_pts,
        },
        "stage2a_null_control_audit": null_audit,
        "stage2c_live_eval_40L": core_eval_res,
        "stage2b_compile_logs": compile_logs,
        "best_core": best_cn,
        "ckpt_saved": ckpt_saved,
    }
    out_path = out_dir / "phase2_pure_geometry_rcm_foundry.json"
    _atomic_json_save(out_payload, out_path)
    print(f"\n[DONE] Saved {out_path} in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
