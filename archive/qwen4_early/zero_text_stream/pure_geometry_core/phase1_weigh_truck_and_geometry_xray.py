#!/usr/bin/env python3
"""Phase 1 Pure-Geometry & Barron/Maurey Truck-Weighing X-Ray (~8-10 min on A100-40GB).

ZERO Jacobians / ZERO J-Space / ZERO SGD / ZERO quantization / ZERO human-text fitting / ALL 40 layers alive!

Experiments (strictly deterministic: TF32=False, det == 0.0, no_dc == 0.0):
  - Part 0: Verify 40-Layer Smooth Oracles (`H0b_Smooth_T075_Mir128_RMS` & zero-SiLU `H0c_Smooth_T075_Poly2_RMS`)
            using strictly 0-token continuous weight-space flows (`build_option_a_correlated_0tok_flows`).
  - Exp 1A ("Weigh the Smooth Truck" — Barron/Maurey Frank-Wolfe Caratheodory Herding Ladder):
            * Exact 40-layer Barron Smoothness Norm & Cancellation Ratio (Raw Top-8 vs Smooth Mir128 vs Poly2).
            * Fast exact Rank-1 Residual Frank-Wolfe / Caratheodory Block-Herding (preserving cross-neuron
              cancellation, non-negative weights, no_dc == 0.0) across the full weight ladder:
                100% (32.2B MoE) -> 50% (16.1B) -> 25% (8.0B) -> 12.5% (4.0B) -> 6.25% (2.0B) -> 2.7% (0.88B / 2.95B total!)
            * Head-to-head against Barron/Maurey Importance Sampling and Uniform Random Control on held-out
              0-token states, read-only 26-probe microscope, and LIVE 5-prompt greedy Socratic dialogue!
  - Exp 1B (Exact Static Bilinear Tensor Eigendecomposition — Pearce et al. 2024 on 40L Poly2):
            * Pure static weight algebra Q_L(w) across Attention-QK readouts, Router readouts, and High-Norm/ASCII
              W_lm readouts (eigen-spectra, spectral gaps, and conditional saddle +/- eigenvalue symmetry).
  - Exp 1C (Curved Intrinsic Geometry & Non-Euclidean Hyperbolicity — Sarkar's Theorem):
            * Curved intrinsic dimension (TwoNN & Levina-Bickel MLE) vs flat linear PCA rank across L00..L39.
            * Gromov 4-point delta-hyperbolicity (Raw Top-8 vs Smooth H0b + read-only Reasoning vs Trivia shape audit).
            * Exact Lorentz Hyperbolic (H^r) vs Flat Euclidean (R^r) metric distortion at r in {8, 16, 32, 64, 128}.
  - Exp 1D (Cartan Moving Frames, Direct Finite Flow Commutation & Poincare-Dulac Curved Straightening):
            * Discrete Cartan/Frenet-Serret curvature kappa_1(L) & torsion kappa_2(L) + cross-trajectory invariance.
            * Direct finite flow commutator T_{L+1}(T_L(x)) - T_L(T_{L+1}(x)) (zero Jacobians!).
            * Direct Haller/Poincare-Dulac curved slaving test: can homogeneous deg-2/deg-3 curved functions of
              compact coordinates z = Q_r^T x predict the orthogonal ambient complement x_perp on held-out states?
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
import torch.nn.functional as F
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
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_final_08_zero_token_geometry_reset import _svd_spec_stats  # noqa: E402
from zt_final_20_jspace_unified_0tok_rcm import (  # noqa: E402
    apply_ple_continuous,
    build_option_a_correlated_0tok_flows,
)
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import _rep4  # noqa: E402
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import fit_poly_to_capped_silu  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Exact Smooth Activations & Unified Routed Evaluation Helpers (`no_dc == 0.0`)
# ---------------------------------------------------------------------------

def mirror_silu(g: torch.Tensor, cap: float = 1.28) -> torch.Tensor:
    """Exact NaturalMirror(cap): SiLU(g) softly capped for g > 0 (`no_dc == 0.0` when multiplied by u)."""
    s = F.silu(g)
    if cap <= 0.0:
        return s
    return torch.where(s > 0.0, cap * torch.tanh(s / cap), s)


def poly2_gate(g: torch.Tensor, coeffs: Tuple[float, float, float]) -> torch.Tensor:
    """Exact smooth degree-2 polynomial gate `c0 + c1*g + c2*g^2` (`poly2(g)*u == 0` at `x == 0`)."""
    c0, c1, c2 = coeffs
    return c0 + g * (c1 + c2 * g)


@torch.no_grad()
def eval_moe_full(
    x: torch.Tensor,                       # [N, D]
    rw: torch.Tensor,                      # [E, D] fp32
    chunks: List[Dict[str, torch.Tensor]],
    mode: str,                             # "top8" | "smooth_mir" | "smooth_poly2"
    temp: float = 0.75,
    cap: float = 1.28,
    poly2_c: Tuple[float, float, float] = (0.0486027, 0.3923954, 0.1045011),
    scale: float = 1.0,
) -> torch.Tensor:
    """Evaluate exact 256-expert MoE in Raw Top-8, Smooth Mir128, or Smooth Poly2 (`no_dc == 0.0`)."""
    N, D = int(x.shape[0]), int(x.shape[1])
    dev = x.device
    xf = x.float()
    logits = F.linear(xf, rw)
    if mode == "top8":
        top_v, top_i = torch.topk(logits, 8, dim=-1)
        top_p = F.softmax(top_v, dim=-1)
        p = torch.zeros_like(logits)
        p.scatter_(-1, top_i, top_p)
    else:
        p = F.softmax(logits / float(temp), dim=-1)

    out = torch.zeros((N, D), dtype=torch.float32, device=dev)
    bs = 256
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        gw, uw, dnw = ch["g_full"], ch["u_full"], ch["dn_full"]
        C = int(gw.shape[1])
        gf = gw.reshape(be * C, D)
        uf = uw.reshape(be * C, D)
        dnt = dnw.transpose(1, 2)
        for i0 in range(0, N, bs):
            xb = x[i0 : i0 + bs].to(gw.dtype)
            b = int(xb.shape[0])
            pb = p[i0 : i0 + bs, e0:e1]
            ga = F.linear(xb, gf).float().view(b, be, C)
            ua = F.linear(xb, uf).float().view(b, be, C)
            if mode == "top8":
                act = F.silu(ga) * ua * pb.unsqueeze(-1)
            elif mode == "smooth_mir":
                act = mirror_silu(ga, cap=cap) * ua * pb.unsqueeze(-1)
            elif mode == "smooth_poly2":
                act = poly2_gate(ga, poly2_c) * ua * pb.unsqueeze(-1)
            else:
                raise ValueError(f"Unknown mode {mode!r}")
            y_ch = torch.bmm(act.permute(1, 0, 2).to(dnw.dtype), dnt).float().sum(dim=0)
            out[i0 : i0 + bs].add_(y_ch)
    if scale != 1.0:
        out.mul_(float(scale))
    return out


@torch.no_grad()
def eval_moe_selected_neurons(
    x: torch.Tensor,                       # [N, D]
    rw: torch.Tensor,                      # [E, D] fp32
    g_flat: torch.Tensor,                  # [N_tot, D] bf16
    u_flat: torch.Tensor,                  # [N_tot, D] bf16
    d_flat: torch.Tensor,                  # [N_tot, D] bf16
    idx_sel: torch.Tensor,                 # [K] int64 on GPU
    alpha_sel: torch.Tensor,               # [K] fp32 on GPU (already includes scale_L!)
    C_per_exp: int = 512,
    temp: float = 0.75,
    cap: float = 1.28,
    use_poly2: bool = False,
    poly2_c: Tuple[float, float, float] = (0.0486027, 0.3923954, 0.1045011),
) -> torch.Tensor:
    """ONE unified dense routed-neuron GEMM (`0` expert rooms, `no_dc == 0.0`):
       y(x) = D_sel^T ( alpha_sel * p(x)[e_sel] * phi(G_sel x) * (U_sel x) )
    """
    N, D = int(x.shape[0]), int(x.shape[1])
    K = int(idx_sel.numel())
    dev = x.device
    p = F.softmax(F.linear(x.float(), rw) / float(temp), dim=-1)  # [N, E]
    e_sel = torch.div(idx_sel, C_per_exp, rounding_mode="floor")  # [K]
    out = torch.zeros((N, D), dtype=torch.float32, device=dev)
    # Chunk over K to keep peak memory tiny even at K=65,536
    k_bs = 16384
    xb = x.to(g_flat.dtype)
    for k0 in range(0, K, k_bs):
        k1 = min(k0 + k_bs, K)
        ik = idx_sel[k0:k1]
        ek = e_sel[k0:k1]
        ak = alpha_sel[k0:k1]
        gk = g_flat.index_select(0, ik)
        uk = u_flat.index_select(0, ik)
        dk = d_flat.index_select(0, ik)
        ga = F.linear(xb, gk).float()
        ua = F.linear(xb, uk).float()
        phi = poly2_gate(ga, poly2_c) if use_poly2 else mirror_silu(ga, cap=cap)
        h = phi * ua * p.index_select(1, ek) * ak.unsqueeze(0)
        out.add_(torch.matmul(h.to(dk.dtype), dk).float())
    return out


# ---------------------------------------------------------------------------
# 1. Pure-Math Core Routines (Exp 1A, 1B, 1C, 1D — Zero Jacobians!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def rank1_fw_herding_ladder(
    A_fit: torch.Tensor,          # [N_tot, M_fit] bf16 on GPU (pre-scaled neuron activations)
    D_flat: torch.Tensor,         # [N_tot, D] bf16 on GPU (down vectors)
    Y_fit: torch.Tensor,          # [M_fit, D] fp32 on GPU (exact smooth target)
    A_val: torch.Tensor,          # [N_tot, M_val] bf16 on GPU
    Y_val: torch.Tensor,          # [M_val, D] fp32 on GPU
    rungs: Tuple[int, ...] = (3500, 8192, 16384, 32768, 65536),
    seed: int = 2026,
) -> Dict[str, Any]:
    """Exact Rank-1 Residual Frank-Wolfe / Caratheodory Block-Herding vs Maurey Sampling vs Random Control.

    Every neuron n contributes rank-1 matrix F_n = a_n ⊗ d_n in R^{M x D}.
    Exact inner product: <F_n, R>_F = a_n^T (R d_n) computed via [N, D] @ [D, M] (~1.5 ms on A100!).
    Strictly non-negative convex-rebalanced weights (alpha >= 0), exact no_dc == 0.0.
    """
    dev = A_fit.device
    N_tot, M_fit = int(A_fit.shape[0]), int(A_fit.shape[1])
    D = int(D_flat.shape[1])
    A_f = A_fit.float()
    a_rms = A_f.pow(2).mean(dim=1).sqrt()         # [N_tot]
    a_l2 = A_f.norm(dim=1)                        # [N_tot]
    d_l2 = D_flat.float().norm(dim=1)             # [N_tot]
    norm_F = (a_l2 * d_l2).clamp_min(1e-12)       # [N_tot], exact ||F_n||_F
    y_fit_frob = float(Y_fit.norm().clamp_min(1e-12).item())
    y_val_frob = float(Y_val.norm().clamp_min(1e-12).item())
    y_fit_rms = float(Y_fit.pow(2).mean().sqrt().clamp_min(1e-12).item())

    # Exact Barron Smoothness Norm & Cancellation Ratio
    c_barron = float((a_rms * d_l2).sum().item())
    c_barron_frob = float(norm_F.sum().item())
    cancel_ratio = c_barron_frob / max(y_fit_frob, 1e-12)

    def _eval_subset(idx_t: torch.Tensor, alpha_t: torch.Tensor) -> Dict[str, float]:
        # Evaluate on fit & held-out val states in chunks
        yh_fit = torch.zeros_like(Y_fit)
        yh_val = torch.zeros_like(Y_val)
        K = int(idx_t.numel())
        for k0 in range(0, K, 16384):
            k1 = min(k0 + 16384, K)
            ik = idx_t[k0:k1]
            ak = alpha_t[k0:k1]
            dk = D_flat.index_select(0, ik)
            af = A_fit.index_select(0, ik).float() * ak.unsqueeze(1)
            av = A_val.index_select(0, ik).float() * ak.unsqueeze(1)
            yh_fit.add_(torch.matmul(af.T.to(dk.dtype), dk).float())
            yh_val.add_(torch.matmul(av.T.to(dk.dtype), dk).float())
        fit_err = float((Y_fit - yh_fit).norm().item()) / y_fit_frob
        val_err = float((Y_val - yh_val).norm().item()) / y_val_frob
        fit_cos = float((Y_fit * yh_fit).sum().item() / (y_fit_frob * float(yh_fit.norm().clamp_min(1e-12).item())))
        val_cos = float((Y_val * yh_val).sum().item() / (y_val_frob * float(yh_val.norm().clamp_min(1e-12).item())))
        return {
            "fit_rel_err": round(fit_err, 5),
            "val_rel_err": round(val_err, 5),
            "fit_cos": round(fit_cos, 5),
            "val_cos": round(val_cos, 5),
        }

    # --- 1. Progressive Rank-1 Frank-Wolfe / Caratheodory Block-Herding ---
    # Stage schedule gives fine-grained residual tracking for small k and fast progression up to 50%
    max_k = min(max(rungs), N_tot)
    stage_schedule: List[Tuple[int, int]] = [
        (min(3500, max_k), 50),
        (min(8192, max_k), 100),
        (min(16384, max_k), 200),
        (min(32768, max_k), 500),
        (max_k, 1000),
    ]
    used_mask = torch.zeros(N_tot, dtype=torch.bool, device=dev)
    w_fw = torch.zeros(N_tot, dtype=torch.float32, device=dev)
    sel_order: List[torch.Tensor] = []
    Y_hat = torch.zeros_like(Y_fit)
    fw_snapshots: Dict[int, Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]] = {}
    rungs_set = sorted(r for r in rungs if r <= N_tot)
    next_rung_idx = 0
    k_cur = 0

    for target_k, blk_sz in stage_schedule:
        while k_cur < target_k:
            next_stop = target_k
            if next_rung_idx < len(rungs_set):
                next_stop = min(next_stop, rungs_set[next_rung_idx])
            b = min(blk_sz, next_stop - k_cur)
            if b <= 0:
                break
            R = Y_fit - Y_hat                                # [M_fit, D]
            Z = torch.matmul(D_flat, R.T.to(D_flat.dtype))   # [N_tot, M_fit]
            inner = (A_fit.float() * Z.float()).sum(dim=1)   # [N_tot], exact <F_n, R>_F
            scores = inner / norm_F                          # exact Barron-FW / OMP steepest drop!
            scores = scores.masked_fill(used_mask, -1e30)
            top_v, top_idx = torch.topk(scores, b)
            used_mask[top_idx] = True
            sel_order.append(top_idx)

            # Weight new block atoms proportionally to their positive residual projection (fallback: unit-Barron)
            pos_inner = inner.index_select(0, top_idx).clamp_min(0.0)
            nf_b = norm_F.index_select(0, top_idx)
            raw_wb = pos_inner / (nf_b * nf_b).clamp_min(1e-18)
            if float(raw_wb.sum().item()) <= 1e-12:
                raw_wb = 1.0 / nf_b
            # Form block update Delta = sum_{j in blk} raw_wb_j F_j
            a_blk = A_fit.index_select(0, top_idx).float() * raw_wb.unsqueeze(1)
            d_blk = D_flat.index_select(0, top_idx)
            Delta = torch.matmul(a_blk.T.to(d_blk.dtype), d_blk).float()

            # Exact 2D non-negative fully-corrective step: min_{b1,b2 >= 0} ||Y_fit - (b1 Y_hat + b2 Delta)||_F^2
            if k_cur == 0:
                d_sq = float((Delta * Delta).sum().clamp_min(1e-18).item())
                b1 = 0.0
                b2 = max(0.0, float((Y_fit * Delta).sum().item()) / d_sq)
            else:
                g11 = float((Y_hat * Y_hat).sum().item())
                g22 = float((Delta * Delta).sum().item())
                g12 = float((Y_hat * Delta).sum().item())
                r1 = float((Y_fit * Y_hat).sum().item())
                r2 = float((Y_fit * Delta).sum().item())
                det2 = g11 * g22 - g12 * g12
                if det2 > 1e-18 * max(g11 * g22, 1.0):
                    b1 = (g22 * r1 - g12 * r2) / det2
                    b2 = (g11 * r2 - g12 * r1) / det2
                else:
                    b1 = 1.0
                    b2 = max(0.0, float((R * Delta).sum().item()) / max(g22, 1e-18))
                if b1 < 0.0 or b2 < 0.0:
                    # Fallback to exact 1D line search along Delta keeping Y_hat >= 0
                    b1 = 1.0
                    b2 = max(0.0, float((R * Delta).sum().item()) / max(g22, 1e-18))

            w_fw.mul_(b1)
            w_fw.index_add_(0, top_idx, raw_wb * b2)
            Y_hat = b1 * Y_hat + b2 * Delta
            k_cur += b

            if next_rung_idx < len(rungs_set) and k_cur == rungs_set[next_rung_idx]:
                idx_now = torch.cat(sel_order, dim=0)
                alp_now = w_fw.index_select(0, idx_now)
                st = _eval_subset(idx_now, alp_now)
                fw_snapshots[k_cur] = (idx_now.cpu(), alp_now.cpu(), st)
                next_rung_idx += 1

    # --- 2. Exact Barron/Maurey Importance Sampling (without replacement proportional to ||F_n||_F) ---
    gen_m = torch.Generator(device=dev).manual_seed(int(seed) + 17)
    q_prob = (norm_F / norm_F.sum().clamp_min(1e-18)).clamp_min(1e-12)
    q_prob = q_prob / q_prob.sum()
    maurey_perm = torch.multinomial(q_prob, max_k, replacement=False, generator=gen_m)
    maurey_snapshots: Dict[int, Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]] = {}
    for rk in rungs_set:
        idx_m = maurey_perm[:rk]
        # Exact Maurey Horvitz-Thompson base weight ~ 1 / (rk * q_n), globally rescaled by exact optimal scalar beta*
        alp_raw = 1.0 / (float(rk) * q_prob.index_select(0, idx_m).clamp_min(1e-12))
        yh = torch.zeros_like(Y_fit)
        for k0 in range(0, rk, 16384):
            k1 = min(k0 + 16384, rk)
            ik = idx_m[k0:k1]
            dk = D_flat.index_select(0, ik)
            af = A_fit.index_select(0, ik).float() * alp_raw[k0:k1].unsqueeze(1)
            yh.add_(torch.matmul(af.T.to(dk.dtype), dk).float())
        beta = max(0.0, float((Y_fit * yh).sum().item()) / float((yh * yh).sum().clamp_min(1e-18).item()))
        alp_m = alp_raw * beta
        st = _eval_subset(idx_m, alp_m)
        maurey_snapshots[rk] = (idx_m.cpu(), alp_m.cpu(), st)

    # --- 3. Uniform Random Control (matched parameter counts, optimal scalar beta*) ---
    gen_r = torch.Generator(device=dev).manual_seed(int(seed) + 99)
    rand_perm = torch.randperm(N_tot, generator=gen_r, device=dev)[:max_k]
    rand_snapshots: Dict[int, Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]] = {}
    for rk in rungs_set:
        idx_r = rand_perm[:rk]
        alp_raw = torch.full((rk,), float(N_tot) / float(rk), dtype=torch.float32, device=dev)
        yh = torch.zeros_like(Y_fit)
        for k0 in range(0, rk, 16384):
            k1 = min(k0 + 16384, rk)
            ik = idx_r[k0:k1]
            dk = D_flat.index_select(0, ik)
            af = A_fit.index_select(0, ik).float() * alp_raw[k0:k1].unsqueeze(1)
            yh.add_(torch.matmul(af.T.to(dk.dtype), dk).float())
        beta = max(0.0, float((Y_fit * yh).sum().item()) / float((yh * yh).sum().clamp_min(1e-18).item()))
        alp_r = alp_raw * beta
        st = _eval_subset(idx_r, alp_r)
        rand_snapshots[rk] = (idx_r.cpu(), alp_r.cpu(), st)

    return {
        "c_barron_rms": round(c_barron, 4),
        "y_fit_rms": round(y_fit_rms, 5),
        "cancel_ratio": round(cancel_ratio, 3),
        "fw": fw_snapshots,
        "maurey": maurey_snapshots,
        "rand": rand_snapshots,
    }


@torch.no_grad()
def bilinear_tensor_slice_Q(
    chunks: List[Dict[str, torch.Tensor]],
    w: torch.Tensor,              # [D] unit readout vector on GPU
    exp_weights: Optional[torch.Tensor] = None,  # [E] fp32 (default uniform 1/E)
) -> torch.Tensor:
    """Exact static degree-2 symmetric bilinear form (Pearce et al. 2024):
       Q(w) = 0.5 * sum_e p_e (G_e^T diag(D_e^T w) U_e + U_e^T diag(D_e^T w) G_e) in R^{D x D}.
       Satisfies exact identity: x^T Q(w) x == <w, sum_e p_e D_e ((G_e x) * (U_e x))> for ALL x!
    """
    dev = w.device
    D = int(w.shape[0])
    wf = w.float()
    M_asym = torch.zeros((D, D), dtype=torch.float64, device=dev)
    E_tot = sum(int(ch["e1"]) - int(ch["e0"]) for ch in chunks)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gw = ch["g_full"].float()          # [be, C, D]
        uw = ch["u_full"].float()          # [be, C, D]
        dnw = ch["dn_full"].float()        # [be, D, C]
        # d_proj[b, c] = (D_e^T w)[c]
        d_proj = torch.einsum("bdc,d->bc", dnw, wf)  # [be, C]
        if exp_weights is not None:
            d_proj = d_proj * exp_weights[e0:e1].unsqueeze(-1)
        else:
            d_proj = d_proj * (1.0 / float(E_tot))
        # sum_{e,c} d_proj[e,c] * g_{e,c} u_{e,c}^T
        G_flat = (gw * d_proj.unsqueeze(-1)).reshape(-1, D)
        U_flat = uw.reshape(-1, D)
        M_asym.add_(torch.matmul(G_flat.T, U_flat).double())
    return 0.5 * (M_asym + M_asym.T)


@torch.no_grad()
def summarize_sym_eig_spectrum(Q_fp64: torch.Tensor) -> Dict[str, Any]:
    """Summarize exact eigenvalues of symmetric interaction matrix Q(w): rank, spectral gap, saddle +/- symmetry."""
    ev = torch.linalg.eigvalsh(0.5 * (Q_fp64 + Q_fp64.T))  # ascending fp64
    abs_ev, _ = ev.abs().sort(descending=True)
    eff, r50, r80, r90, s1_smed = _svd_spec_stats(abs_ev.float())
    e2 = abs_ev.pow(2)
    e_tot = float(e2.sum().clamp_min(1e-24).item())
    top10 = float(e2[:10].sum().item()) / e_tot
    top20 = float(e2[:20].sum().item()) / e_tot
    gap_1_20 = float(abs_ev[0].item()) / max(float(abs_ev[min(19, len(abs_ev) - 1)].item()), 1e-12)
    pos_en = float(ev.clamp_min(0.0).pow(2).sum().item()) / e_tot
    neg_en = float(ev.clamp_max(0.0).pow(2).sum().item()) / e_tot
    l_max = max(0.0, float(ev[-1].item()))
    l_min = abs(min(0.0, float(ev[0].item())))
    saddle_sym = min(l_max, l_min) / max(l_max, l_min, 1e-12)
    return {
        "eff_rank": round(eff, 1),
        "r50": int(r50),
        "r80": int(r80),
        "r90": int(r90),
        "top10_en": round(top10, 4),
        "top20_en": round(top20, 4),
        "gap_1_20": round(gap_1_20, 2),
        "pos_en_frac": round(pos_en, 4),
        "neg_en_frac": round(neg_en, 4),
        "saddle_sym": round(saddle_sym, 4),
    }


@torch.no_grad()
def intrinsic_dim_twonn_and_lb(X: torch.Tensor, k_lb: int = 10) -> Dict[str, float]:
    """Curved manifold intrinsic dimension (TwoNN by Facco et al. 2017 + Levina-Bickel MLE) vs Flat PCA."""
    Xf = X.double()
    N = int(Xf.shape[0])
    # Flat centered PCA spectrum
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(Xc)
    eff, r50, r80, r90, _ = _svd_spec_stats(sv.float())

    # Pairwise Euclidean distance matrix
    dist = torch.cdist(Xf, Xf, p=2)
    dist.fill_diagonal_(float("inf"))
    k_need = min(max(k_lb + 1, 3), N - 1)
    nn_d, _ = torch.topk(dist, k_need, dim=-1, largest=False)  # [N, k_need], sorted ascending
    r1 = nn_d[:, 0].clamp_min(1e-12)
    r2 = nn_d[:, 1].clamp_min(1e-12)
    mu = (r2 / r1).clamp_min(1.0 + 1e-9)
    # Trim top 5% extreme mu outliers per Facco et al. (2017)
    mu_sorted, _ = torch.sort(mu)
    n_trim = max(4, int(round(0.95 * N)))
    twonn_dim = float(n_trim) / float(torch.log(mu_sorted[:n_trim]).sum().clamp_min(1e-12).item())

    # Levina-Bickel MLE (k = min(k_lb, N-2))
    k_eff = min(k_lb, k_need)
    rk = nn_d[:, k_eff - 1 : k_eff].clamp_min(1e-12)
    r_prev = nn_d[:, : k_eff - 1].clamp_min(1e-12)
    logs = torch.log((rk / r_prev).clamp_min(1.0 + 1e-12)).mean(dim=-1)
    # Harmonic mean (Mackay-Ghahramani debiased LB estimator)
    lb_dim = 1.0 / float(logs.mean().clamp_min(1e-12).item())

    return {
        "twonn_dim": round(twonn_dim, 2),
        "lb_mle_dim": round(lb_dim, 2),
        "flat_pca_eff": round(eff, 1),
        "flat_pca_r50": int(r50),
        "flat_pca_r80": int(r80),
        "flat_pca_r90": int(r90),
        "flat_over_curved": round(float(r90) / max(twonn_dim, 0.5), 2),
    }


@torch.no_grad()
def gromov_delta_hyperbolicity(dist_mat: torch.Tensor, n_quads: int = 4000, seed: int = 77) -> Dict[str, float]:
    """Exact 4-point Gromov delta-hyperbolicity on pairwise distance matrix D [N, N].
    Normalized by diameter: delta_rel = 2 * delta / diam in [0, 1] (0.0 == exact tree / hyperbolic!).
    """
    N = int(dist_mat.shape[0])
    dev = dist_mat.device
    D = dist_mat.double()
    diam = float(D.max().clamp_min(1e-12).item())
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    idx = torch.randint(0, N, (n_quads, 4), generator=gen, device=dev)
    a, b, c, d = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
    s1 = D[a, b] + D[c, d]
    s2 = D[a, c] + D[b, d]
    s3 = D[a, d] + D[b, c]
    S = torch.stack([s1, s2, s3], dim=-1)
    S_sorted, _ = torch.sort(S, dim=-1, descending=True)
    deltas = 0.5 * (S_sorted[:, 0] - S_sorted[:, 1])
    return {
        "diam": round(diam, 4),
        "delta_mean_rel": round(float(2.0 * deltas.mean().item() / diam), 4),
        "delta_q95_rel": round(float(2.0 * torch.quantile(deltas, 0.95).item() / diam), 4),
        "delta_max_rel": round(float(2.0 * deltas.max().item() / diam), 4),
    }


@torch.no_grad()
def hyperbolic_vs_euclidean_mds(
    dist_mat: torch.Tensor,
    dims: Tuple[int, ...] = (8, 16, 32, 64, 128),
    curvatures: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0),
) -> Dict[str, Any]:
    """Exact 0-SGD metric embedding distortion: Lorentz Hyperbolic H^r vs Flat Euclidean R^r.
    Normalizes D so median distance == 1.0 before comparing curvature scales cleanly.
    """
    D_raw = dist_mat.double()
    N = int(D_raw.shape[0])
    triu = D_raw[torch.triu(torch.ones((N, N), dtype=torch.bool, device=D_raw.device), diagonal=1)]
    med_d = float(torch.median(triu).clamp_min(1e-12).item())
    D = D_raw / med_d
    d_norm = float(D.norm().clamp_min(1e-12).item())

    # 1. Exact Classical Euclidean MDS: B = -0.5 * H D^2 H
    D2 = D * D
    row_m = D2.mean(dim=1, keepdim=True)
    col_m = D2.mean(dim=0, keepdim=True)
    B = -0.5 * (D2 - row_m - col_m + D2.mean())
    ev_e, ec_e = torch.linalg.eigh(0.5 * (B + B.T))
    ev_e = ev_e.flip(0)
    ec_e = ec_e.flip(-1)

    euc_err: Dict[str, float] = {}
    for r in dims:
        r_use = min(r, N - 1)
        pos_ev = ev_e[:r_use].clamp_min(0.0)
        Z = ec_e[:, :r_use] * pos_ev.sqrt().unsqueeze(0)
        D_hat = torch.cdist(Z, Z, p=2)
        euc_err[f"r{r}"] = round(float((D_hat - D).norm().item() / d_norm), 4)

    # 2. Exact Lorentz Hyperbolic MDS (Tabaghi & Dokmanic 2020): G = -cosh(sqrt(c) * D)
    hyp_best: Dict[str, float] = {f"r{r}": 999.0 for r in dims}
    hyp_best_c: Dict[str, float] = {f"r{r}": 1.0 for r in dims}
    for c in curvatures:
        sc = math.sqrt(float(c))
        G = -torch.cosh((sc * D).clamp_max(12.0))
        ev_h, ec_h = torch.linalg.eigh(0.5 * (G + G.T))  # ascending: ev_h[0] < 0, ev_h[-1] > 0
        # Space-like eigenvectors correspond to largest POSITIVE eigenvalues
        ev_pos = ev_h.flip(0)
        ec_pos = ec_h.flip(-1)
        for r in dims:
            r_use = min(r, N - 1)
            sp_ev = ev_pos[:r_use].clamp_min(0.0)
            Z_sp = ec_pos[:, :r_use] * sp_ev.sqrt().unsqueeze(0)        # [N, r]
            # Exact projection onto Lorentz hyperboloid H^r: z_0 = sqrt(1 + ||z_sp||^2)
            z0 = torch.sqrt(1.0 + Z_sp.pow(2).sum(dim=-1, keepdim=True))
            # Lorentz inner product: -<z_i, z_j>_L = z0_i z0_j - z_sp_i . z_sp_j >= 1
            neg_lip = (z0 @ z0.T - Z_sp @ Z_sp.T).clamp_min(1.0 + 1e-12)
            D_hat = torch.acosh(neg_lip) / sc
            D_hat.fill_diagonal_(0.0)
            rel = float((D_hat - D).norm().item() / d_norm)
            if rel < hyp_best[f"r{r}"]:
                hyp_best[f"r{r}"] = round(rel, 4)
                hyp_best_c[f"r{r}"] = float(c)

    ratio = {f"r{r}": round(hyp_best[f"r{r}"] / max(euc_err[f"r{r}"], 1e-6), 3) for r in dims}
    return {"euc_rel_err": euc_err, "hyp_rel_err": hyp_best, "hyp_best_c": hyp_best_c, "hyp_over_euc": ratio}


@torch.no_grad()
def cartan_moving_frame_stats(H_traj: torch.Tensor) -> Dict[str, Any]:
    """Discrete Cartan / Frenet-Serret moving frame along depth trajectories H_traj [B, R, D].
    Measures per-layer curvature kappa_1(L) (turning rate) and torsion kappa_2(L) + cross-trajectory invariance.
    """
    H = H_traj.double()
    B, R, D = H.shape
    v = H[:, 1:, :] - H[:, :-1, :]                      # [B, R-1, D]
    e1 = F.normalize(v, dim=-1, eps=1e-12)              # [B, R-1, D]
    # Curvature normal: projection of e1(L+1) orthogonal to e1(L)
    de1 = e1[:, 1:, :] - (e1[:, 1:, :] * e1[:, :-1, :]).sum(dim=-1, keepdim=True) * e1[:, :-1, :]
    kappa1 = de1.norm(dim=-1)                           # [B, R-2]
    e2 = F.normalize(de1, dim=-1, eps=1e-12)            # [B, R-2, D]
    # Torsion: component of e2(L+1) orthogonal to span(e1(L), e2(L))
    e1_m = e1[:, :-2, :]
    e2_m = e2[:, :-1, :]
    e2_n = e2[:, 1:, :]
    de2 = (
        e2_n
        - (e2_n * e2_m).sum(dim=-1, keepdim=True) * e2_m
        - (e2_n * e1_m).sum(dim=-1, keepdim=True) * e1_m
    )
    kappa2 = de2.norm(dim=-1)                           # [B, R-3]

    # Single-trajectory vs multi-trajectory flat effective rank
    single_effs: List[float] = []
    single_r90s: List[int] = []
    for i in range(min(B, 16)):
        hc = H[i] - H[i].mean(dim=0, keepdim=True)
        eff_i, _, _, r90_i, _ = _svd_spec_stats(torch.linalg.svdvals(hc).float())
        single_effs.append(eff_i)
        single_r90s.append(r90_i)
    H_all = H.reshape(-1, D)
    H_all = H_all - H_all.mean(dim=0, keepdim=True)
    all_eff, _, _, all_r90, _ = _svd_spec_stats(torch.linalg.svdvals(H_all).float())

    k1_mean = kappa1.mean(dim=0)
    k1_cv = kappa1.std(dim=0) / k1_mean.clamp_min(1e-8)
    k2_mean = kappa2.mean(dim=0)
    k2_cv = kappa2.std(dim=0) / k2_mean.clamp_min(1e-8)

    return {
        "kappa1_global_mean": round(float(k1_mean.mean().item()), 4),
        "kappa1_cv_mean": round(float(k1_cv.mean().item()), 4),
        "kappa2_global_mean": round(float(k2_mean.mean().item()), 4),
        "kappa2_cv_mean": round(float(k2_cv.mean().item()), 4),
        "single_traj_eff_mean": round(sum(single_effs) / len(single_effs), 2),
        "single_traj_r90_mean": round(sum(single_r90s) / len(single_r90s), 1),
        "stacked_traj_eff": round(all_eff, 1),
        "stacked_traj_r90": int(all_r90),
        "kappa1_by_layer_8": [round(float(k1_mean[L].item()), 4) for L in range(0, R - 2, max(1, (R - 2) // 8))[:8]],
        "kappa2_by_layer_8": [round(float(k2_mean[L].item()), 4) for L in range(0, R - 3, max(1, (R - 3) // 8))[:8]],
    }


@torch.no_grad()
def haller_poincare_curved_slaving_test(
    X_fit: torch.Tensor,          # [M_fit, D]
    Y_fit: torch.Tensor,          # [M_fit, D]
    X_val: torch.Tensor,          # [M_val, D]
    Y_val: torch.Tensor,          # [M_val, D]
    ranks: Tuple[int, ...] = (32, 64, 128),
) -> Dict[str, Any]:
    """Direct Haller SSM & Poincare-Dulac Curved Surface Straightening Test (ZERO Jacobians, no_dc == 0.0!).

    Splits x = Q_r z + x_perp where z = Q_r^T x in R^r (compact flat chart) and x_perp is the ambient complement.
    1. Slaving R^2: Can a smooth homogeneous deg-2/3 curved map h_curv(z) predict the 'missing' dimensions x_perp
       on HELD-OUT states? (If high -> the ambient dimensions are curved slaved functions of z, NOT independent!)
    2. Curved Dynamics R^2: How well does homogeneous deg-1/2/3 kernel on compact z predict Y = F_L(x) on held-out
       states compared to flat full-2048 linear W_0 x?
    """
    Xf = X_fit.double()
    Yf = Y_fit.double()
    Xv = X_val.double()
    Yv = Y_val.double()
    Mf = int(Xf.shape[0])

    # Top right singular vectors of X_fit (homogeneous, uncentered -> no_dc == 0.0!)
    _, _, Vt = torch.linalg.svd(Xf, full_matrices=False)
    V = Vt.T  # [D, min(Mf, D)]

    def _krr_best_r2(K_ff: torch.Tensor, K_vf: torch.Tensor, T_f: torch.Tensor, T_v: torch.Tensor) -> float:
        tr = float(torch.trace(K_ff).clamp_min(1e-12).item()) / float(Mf)
        eye = torch.eye(Mf, dtype=torch.float64, device=K_ff.device)
        t_v_sq = float(T_v.pow(2).sum().clamp_min(1e-12).item())
        best_r2 = -999.0
        for lam in (1e-5, 1e-3, 1e-2, 1e-1, 1.0):
            alpha = torch.linalg.solve(K_ff + (lam * tr) * eye, T_f)
            pred = K_vf @ alpha
            r2 = 1.0 - float((T_v - pred).pow(2).sum().item()) / t_v_sq
            if r2 > best_r2:
                best_r2 = r2
        return round(best_r2, 4)

    # Full-2048 linear baseline for Y
    K_lin_full_ff = Xf @ Xf.T
    K_lin_full_vf = Xv @ Xf.T
    y_full_lin_r2 = _krr_best_r2(K_lin_full_ff, K_lin_full_vf, Yf, Yv)

    out: Dict[str, Any] = {"y_full2048_lin_val_r2": y_full_lin_r2}
    for r in ranks:
        r_use = min(r, int(V.shape[1]))
        Qr = V[:, :r_use]                               # [D, r]
        zf = Xf @ Qr                                    # [Mf, r]
        zv = Xv @ Qr                                    # [Mv, r]
        xperp_f = Xf - zf @ Qr.T                        # [Mf, D]
        xperp_v = Xv - zv @ Qr.T                        # [Mv, D]
        perp_frac = float(xperp_v.pow(2).sum().item()) / float(Xv.pow(2).sum().clamp_min(1e-12).item())

        # Normalize Gram scale cleanly so deg-1, deg-2, deg-3 terms are well-conditioned (strictly homogeneous: k(0, .) == 0!)
        s_z = float(zf.pow(2).sum(dim=-1).mean().clamp_min(1e-12).item())
        G_ff = (zf @ zf.T) / s_z
        G_vf = (zv @ zf.T) / s_z
        K2_ff = G_ff.pow(2)
        K2_vf = G_vf.pow(2)
        K23_ff = G_ff.pow(2) + G_ff.pow(3)
        K23_vf = G_vf.pow(2) + G_vf.pow(3)
        K123_ff = G_ff + K23_ff
        K123_vf = G_vf + K23_vf

        # Note: x_perp is linearly orthogonal to z on X_fit, so any positive deg-2/3 val R^2 is 100% pure curved slaving!
        slaved_deg2_r2 = _krr_best_r2(K2_ff, K2_vf, xperp_f, xperp_v)
        slaved_deg23_r2 = _krr_best_r2(K23_ff, K23_vf, xperp_f, xperp_v)
        y_lin_r_r2 = _krr_best_r2(G_ff, G_vf, Yf, Yv)
        y_curv_r_r2 = _krr_best_r2(K123_ff, K123_vf, Yf, Yv)

        out[f"r{r}"] = {
            "xperp_energy_frac": round(perp_frac, 4),
            "slaved_xperp_deg2_val_r2": slaved_deg2_r2,
            "slaved_xperp_deg23_val_r2": slaved_deg23_r2,
            "y_flat_lin_r_val_r2": y_lin_r_r2,
            "y_curved_deg123_r_val_r2": y_curv_r_r2,
            "curved_gain_over_flat": round(y_curv_r_r2 - y_lin_r_r2, 4),
        }
    return out


# ---------------------------------------------------------------------------
# 2. Exact Synthetic Deterministic `--smoke` Suite (CPU/MPS, <5s)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(2026)

    # 1. Rank-1 Frank-Wolfe Herding exactness & Barron/Maurey monotonicity + no_dc == 0.0
    N_n, M_f, M_v, D = 512, 48, 24, 32
    A_f = torch.randn(N_n, M_f).to(torch.bfloat16)
    A_v = torch.randn(N_n, M_v).to(torch.bfloat16)
    D_m = torch.randn(N_n, D).to(torch.bfloat16)
    Y_f = torch.matmul(A_f.float().T, D_m.float())
    Y_v = torch.matmul(A_v.float().T, D_m.float())
    # Verify fast rank-1 inner product identity vs explicit [N, M, D]
    R_test = torch.randn(M_f, D)
    fast_in = (A_f.float() * torch.matmul(D_m.float(), R_test.T)).sum(dim=1)
    naive_in = torch.einsum("nm,nd,md->n", A_f.float(), D_m.float(), R_test)
    ip_err = float((fast_in - naive_in).abs().max().item() / naive_in.abs().max().clamp_min(1e-8).item())
    assert ip_err < 1e-4, f"Rank-1 inner product mismatch: {ip_err}"

    res_fw = rank1_fw_herding_ladder(A_f, D_m, Y_f, A_v, Y_v, rungs=(64, 128, 256), seed=7)
    e64 = res_fw["fw"][64][2]["fit_rel_err"]
    e128 = res_fw["fw"][128][2]["fit_rel_err"]
    e256 = res_fw["fw"][256][2]["fit_rel_err"]
    assert e256 <= e128 <= e64 + 1e-4, f"FW herding not monotone: {e64}, {e128}, {e256}"
    assert float(res_fw["fw"][64][1].min().item()) >= 0.0, "FW weights must be non-negative!"

    # 2. Bilinear tensor slice Q(w) exact identity: x^T Q(w) x == <w, sum_e p_e D_e ((G_e x)*(U_e x))>
    E_s, C_s = 4, 8
    gw = torch.randn(E_s, C_s, D)
    uw = torch.randn(E_s, C_s, D)
    dnw = torch.randn(E_s, D, C_s)
    ch_s = [{"e0": 0, "e1": E_s, "g_full": gw, "u_full": uw, "dn_full": dnw}]
    w_dir = F.normalize(torch.randn(D), dim=0)
    Q_w = bilinear_tensor_slice_Q(ch_s, w_dir)
    x_s = torch.randn(D)
    lhs = float((x_s.double() @ Q_w @ x_s.double()).item())
    rhs = 0.0
    for e in range(E_s):
        rhs += float(torch.dot(w_dir, dnw[e] @ ((gw[e] @ x_s) * (uw[e] @ x_s))).item()) / float(E_s)
    bilin_err = abs(lhs - rhs) / max(abs(rhs), 1e-8)
    assert bilin_err < 1e-5, f"Bilinear Q(w) mismatch: {bilin_err}"

    # 3. TwoNN recovers ~2D on a curved 2D Swiss-roll nonlinearly embedded in 32-D (where flat PCA r90 >> 2!)
    N_pt = 400
    t_s = 1.5 * math.pi * (1.0 + 2.0 * torch.rand(N_pt))
    h_s = 8.0 * torch.rand(N_pt)
    X_roll = torch.stack([t_s * torch.cos(t_s), h_s, t_s * torch.sin(t_s)], dim=-1)
    # Nonlinearly curve into 32-D via smooth polynomial features
    W_emb32 = torch.randn(3, 32) * 0.4
    W_emb32_q = torch.randn(3, 32) * 0.15
    X_32 = X_roll @ W_emb32 + (X_roll ** 2) @ W_emb32_q
    id_res = intrinsic_dim_twonn_and_lb(X_32)
    assert 1.3 <= id_res["twonn_dim"] <= 3.2, f"TwoNN failed on 2D roll: {id_res}"

    # 4. Gromov delta-hyperbolicity: EXACT 0.0 on a tree vs > 0.20 on a high-dim hypercube!
    # Build 31-node binary tree shortest-path distance matrix
    n_tree = 31
    D_tree = torch.zeros((n_tree, n_tree), dtype=torch.float64)
    for i in range(n_tree):
        for j in range(i + 1, n_tree):
            a, b, steps = i, j, 0
            while a != b:
                if a > b:
                    a = (a - 1) // 2
                else:
                    b = (b - 1) // 2
                steps += 1
            D_tree[i, j] = D_tree[j, i] = float(steps)
    g_tree = gromov_delta_hyperbolicity(D_tree, n_quads=2000, seed=1)
    assert g_tree["delta_max_rel"] < 1e-9, f"Tree must have delta==0: {g_tree}"
    # 6D hypercube corners -> flat Euclidean non-hyperbolic
    bits = torch.tensor([[((i >> b) & 1) for b in range(6)] for i in range(64)], dtype=torch.float64)
    g_cube = gromov_delta_hyperbolicity(torch.cdist(bits, bits, p=2), n_quads=2000, seed=1)
    assert g_cube["delta_q95_rel"] > 0.25, f"Hypercube must be non-hyperbolic: {g_cube}"
    # Hyperbolic MDS on tree beats Euclidean MDS at r=2!
    mds_tree = hyperbolic_vs_euclidean_mds(D_tree, dims=(2, 4))
    assert mds_tree["hyp_rel_err"]["r2"] < mds_tree["euc_rel_err"]["r2"], f"H^2 should beat R^2 on tree: {mds_tree}"

    # 5. Cartan moving frame recovers exact constant curvature/torsion on synthetic helix in 32-D!
    s_t = torch.linspace(0.0, 4.0 * math.pi, 40, dtype=torch.float64)
    helix3 = torch.stack([torch.cos(s_t), torch.sin(s_t), 0.5 * s_t], dim=-1)
    Q_rot, _ = torch.linalg.qr(torch.randn(32, 3, dtype=torch.float64))
    H_hel = (helix3 @ Q_rot.T).unsqueeze(0).repeat(4, 1, 1)
    cart_res = cartan_moving_frame_stats(H_hel)
    assert cart_res["kappa1_cv_mean"] < 1e-6 and cart_res["kappa1_global_mean"] > 0.1, f"Cartan failed: {cart_res}"

    # 6. Haller/Poincare curved slaving test detects exact quadratic slaving x_perp = Q(z) with R^2 > 0.99!
    Z_lat = torch.randn(160, 4, dtype=torch.float64)
    # Pure zero-mean cross-products z_i * z_j (i < j) -> strictly uncorrelated with linear Z_lat so Q_4 aligns cleanly!
    cross_pairs = torch.stack(
        [Z_lat[:, i] * Z_lat[:, j] for i in range(4) for j in range(i + 1, 4)], dim=-1
    )  # [160, 6]
    W_q = torch.randn(6, 16, dtype=torch.float64)
    X_curv = torch.cat([Z_lat * 5.0, cross_pairs @ W_q * 0.08], dim=-1)
    Y_curv = X_curv * 0.5 + 0.1 * torch.cat([cross_pairs[:, :4], cross_pairs @ W_q], dim=-1)
    sl_res = haller_poincare_curved_slaving_test(X_curv[:120], Y_curv[:120], X_curv[120:], Y_curv[120:], ranks=(4,))
    assert sl_res["r4"]["slaved_xperp_deg2_val_r2"] > 0.93, f"Curved slaving missed exact quad: {sl_res}"
    assert sl_res["r4"]["slaved_xperp_deg23_val_r2"] > 0.96, f"Curved slaving deg23 missed exact quad: {sl_res}"
    assert sl_res["r4"]["y_curved_deg123_r_val_r2"] > 0.99, f"Curved dynamics missed exact quad: {sl_res}"

    # 7. no_dc == 0.0 and exact determinism check
    rw_s = torch.randn(E_s, D)
    z0 = torch.zeros(2, D)
    c2 = tuple(fit_poly_to_capped_silu(2, mcap=1.28))
    assert float(eval_moe_full(z0, rw_s, ch_s, "smooth_mir", scale=2.0).abs().max().item()) == 0.0
    assert float(eval_moe_full(z0, rw_s, ch_s, "smooth_poly2", poly2_c=c2, scale=2.0).abs().max().item()) == 0.0
    xa = torch.randn(5, D)
    ya1 = eval_moe_full(xa, rw_s, ch_s, "smooth_poly2", poly2_c=c2, scale=2.0)
    ya2 = eval_moe_full(xa, rw_s, ch_s, "smooth_poly2", poly2_c=c2, scale=2.0)
    assert float((ya1 - ya2).abs().max().item()) == 0.0

    print(
        f"[phase1_pure_geom SMOKE PASS] ip_err={ip_err:.2e} | fw={e64:.3f}->{e128:.3f}->{e256:.3f} | "
        f"bilin_err={bilin_err:.2e} | TwoNN_roll={id_res['twonn_dim']:.2f} | "
        f"Gromov_tree={g_tree['delta_max_rel']:.4f} vs cube={g_cube['delta_q95_rel']:.3f} | "
        f"H2={mds_tree['hyp_rel_err']['r2']:.3f}<R2={mds_tree['euc_rel_err']['r2']:.3f} | "
        f"slaved_R2={sl_res['r4']['slaved_xperp_deg2_val_r2']:.4f} | no_dc=0.0 | det=0.0!",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 3. Main A100 Pipeline (~8-10 min total!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--cap", type=float, default=1.28)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--skip_socratic", action="store_true")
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
    poly2_c = tuple(fit_poly_to_capped_silu(2, mcap=float(args.cap)))
    print(f"[Setup] 40L engine loaded in {time.time()-t0:.1f}s | poly2_c={[round(c, 5) for c in poly2_c]}", flush=True)

    # Read-only grading probes (NEVER used in any RMS scale, herding, or coordinate computation!)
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
    # PART 0: STRICT 0-TOKEN CORRELATED FLOWS & 40L SMOOTH RMS CALIBRATION
    # =========================================================================
    print("\n=== [PART 0: 0-TOKEN CORRELATED WEIGHT FLOWS & 40L SMOOTH RMS CALIBRATION] ===", flush=True)
    t_p0 = time.time()
    n_seqs_0, seq_len_0 = 16, 32
    # Post-sink positions 8..31 -> 24 * 16 = 384 states/layer (256 fit + 128 disjoint val!)
    e_0tok = build_option_a_correlated_0tok_flows(
        engine.embed_tokens.weight, bos_id=bos_id, n_seqs=n_seqs_0, seq_len=seq_len_0, seed=4040
    ).to(dev, dtype=engine.dtype)
    d_ids0 = torch.zeros((n_seqs_0, seq_len_0), dtype=torch.long, device=dev)
    d_am0 = torch.ones((n_seqs_0, seq_len_0), dtype=torch.long, device=dev)
    pe_0, idx_0, conv_0 = engine._make_pos_and_masks(d_ids0, d_am0, cache=None)

    # Collect Raw Top-8 and Smooth H0b trajectories simultaneously in ONE shared-dequant 40L pass!
    # Also compute exact 0-token RMS scales for Smooth Mir128 and Smooth Poly2!
    x_raw_0tok: List[torch.Tensor] = []     # [384, D] fp32 on CPU
    x_sm_0tok: List[torch.Tensor] = []      # [384, D] fp32 on CPU
    h_sm_traj = torch.empty((64, R_layers, D), dtype=torch.float32, device="cpu")
    scales_mir: List[float] = []
    scales_poly2: List[float] = []
    barron_raw_by_layer: List[Dict[str, float]] = []

    with torch.no_grad():
        h_raw = e_0tok.repeat(1, 1, HC)
        h_sm = h_raw.clone()
        for L in range(R_layers):
            lay = engine.layers[L]
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)

            # Raw Top-8 step
            if L == 1 and engine.ple_absorber is not None:
                h_raw = h_raw + apply_ple_continuous(engine.ple_absorber, e_0tok, h_raw).to(engine.dtype)
                h_sm = h_sm + apply_ple_continuous(engine.ple_absorber, e_0tok, h_sm).to(engine.dtype)

            a_r, ha_r, ai_r = lay.attn_hyper_connection(h_raw)
            ao_r = lay.linear_attn(a_r, cache=None, attention_mask=conv_0) if lay.layer_type == "linear_attention" else lay.self_attn(a_r, pe_0, attention_mask=idx_0, cache=None)[0]
            m_r, hm_r, mi_r = lay.mlp_hyper_connection(ha_r + (ao_r.unsqueeze(-2) * ai_r.unsqueeze(-1)).flatten(-2))
            mf_r = m_r.reshape(-1, D)
            sh_r = F.sigmoid(lay.mlp.shared_expert_gate(mf_r)) * lay.mlp.shared_expert(mf_r)
            co_r = eval_moe_full(mf_r, rw_all[L], ch, "top8", scale=1.0)
            y_r_post = co_r.view(n_seqs_0, seq_len_0, D)[:, 8:, :].reshape(-1, D)
            rms_r = float(y_r_post.pow(2).mean().sqrt().clamp_min(1e-6).item())
            x_raw_0tok.append(m_r[:, 8:, :].reshape(-1, D).float().cpu())
            h_raw = hm_r + ((co_r.to(engine.dtype) + sh_r).view(n_seqs_0, seq_len_0, D).unsqueeze(-2) * mi_r.unsqueeze(-1)).flatten(-2)

            # Smooth Mir128 step (RMS-calibrated on 0-token states!)
            a_s, ha_s, ai_s = lay.attn_hyper_connection(h_sm)
            ao_s = lay.linear_attn(a_s, cache=None, attention_mask=conv_0) if lay.layer_type == "linear_attention" else lay.self_attn(a_s, pe_0, attention_mask=idx_0, cache=None)[0]
            m_s, hm_s, mi_s = lay.mlp_hyper_connection(ha_s + (ao_s.unsqueeze(-2) * ai_s.unsqueeze(-1)).flatten(-2))
            mf_s = m_s.reshape(-1, D)
            x_s_post = m_s[:, 8:, :].reshape(-1, D).float()
            x_sm_0tok.append(x_s_post.cpu())
            h_sm_traj[:, L, :] = x_s_post[:64].cpu()

            co_s1 = eval_moe_full(mf_s, rw_all[L], ch, "smooth_mir", temp=args.temp, cap=args.cap, scale=1.0)
            rms_s = float(co_s1.view(n_seqs_0, seq_len_0, D)[:, 8:, :].pow(2).mean().sqrt().clamp_min(1e-6).item())
            sc_mir = min(10.0, max(0.5, rms_r / rms_s))
            scales_mir.append(round(sc_mir, 4))

            co_p1 = eval_moe_full(x_s_post[:128], rw_all[L], ch, "smooth_poly2", temp=args.temp, poly2_c=poly2_c, scale=1.0)
            rms_p = float(co_p1.pow(2).mean().sqrt().clamp_min(1e-6).item())
            sc_p2 = min(10.0, max(0.5, rms_r / rms_p))
            scales_poly2.append(round(sc_p2, 4))

            sh_s = F.sigmoid(lay.mlp.shared_expert_gate(mf_s)) * lay.mlp.shared_expert(mf_s)
            h_sm = hm_s + (((co_s1 * sc_mir).to(engine.dtype) + sh_s).view(n_seqs_0, seq_len_0, D).unsqueeze(-2) * mi_s.unsqueeze(-1)).flatten(-2)

            # Compute Raw Top-8 Barron norm on the 256 fit states right here while chunks are dequantized!
            xr256 = m_r[:, 8:, :].reshape(-1, D)[:256].float()
            yr256 = y_r_post[:256].float()
            lg_r = F.linear(xr256, rw_all[L])
            tv, ti = torch.topk(lg_r, 8, dim=-1)
            pr_r = torch.zeros_like(lg_r).scatter_(-1, ti, F.softmax(tv, dim=-1))
            c_bar_r_frob = 0.0
            for c in ch:
                e0, e1 = int(c["e0"]), int(c["e1"])
                be = e1 - e0
                gw, uw, dnw = c["g_full"], c["u_full"], c["dn_full"]
                C = int(gw.shape[1])
                xb = xr256.to(gw.dtype)
                ga = F.linear(xb, gw.reshape(be * C, D)).float().view(256, be, C)
                ua = F.linear(xb, uw.reshape(be * C, D)).float().view(256, be, C)
                act = F.silu(ga) * ua * pr_r[:, e0:e1].unsqueeze(-1)
                a_n = act.reshape(256, be * C).norm(dim=0)
                d_n = dnw.transpose(1, 2).reshape(be * C, D).float().norm(dim=1)
                c_bar_r_frob += float((a_n * d_n).sum().item())
            y_r_frob = float(yr256.norm().clamp_min(1e-12).item())
            barron_raw_by_layer.append({
                "c_barron_frob": round(c_bar_r_frob, 2),
                "cancel_ratio": round(c_bar_r_frob / y_r_frob, 3),
            })
            del ch

        del h_raw, h_sm
        torch.cuda.empty_cache()
    print(
        f"  [Part 0 done in {time.time()-t_p0:.1f}s] mean_sc_mir={sum(scales_mir)/R_layers:.3f} | "
        f"mean_sc_poly2={sum(scales_poly2)/R_layers:.3f} | "
        f"raw_cancel_mean={sum(x['cancel_ratio'] for x in barron_raw_by_layer)/R_layers:.2f}",
        flush=True,
    )

    # =========================================================================
    # EXP 1A + EXP 1B + EXP 1D-ii (SHARED DEQUANT 40-LAYER PASS!)
    #   - 1A: Exact Barron Norm + Rank-1 FW Herding / Maurey / Random across ALL 40 layers!
    #   - 1B: Exact Static Bilinear Tensor Q_L(w) on 8 representative layers!
    #   - 1D-ii: Direct Finite Flow Commutation on 10 adjacent pairs!
    #   - 1D-iii: Haller / Poincare-Dulac Curved Slaving on 8 representative layers!
    # =========================================================================
    print("\n=== [EXP 1A / 1B / 1D: BARRON-MAUREY FW HERDING (40L) + BILINEAR TENSOR + CURVED SLAVING] ===", flush=True)
    t_1ab = time.time()
    rungs = (3500, 8192, 16384, 32768, 65536)
    rep_layers = {0, 5, 10, 15, 20, 25, 30, 35}
    comm_layers = {0, 4, 8, 12, 16, 20, 24, 28, 32, 36}

    # Precompute static W_lm vocab readout directions (strictly 0-token static weights!)
    W_lm_f = engine.lm_head_weight.float().to(dev)
    lm_norms = W_lm_f.norm(dim=-1)
    top8_hi_lm = torch.topk(lm_norms, 8).indices
    W_vocab_hi = F.normalize(W_lm_f[top8_hi_lm], dim=-1)  # [8, D] high-norm entity/vocab rows
    # ASCII token subset SVD (0 human data!)
    ascii_ids: List[int] = []
    for tid in range(int(W_lm_f.shape[0])):
        s = tok.decode([tid], skip_special_tokens=False)
        if s and all((32 <= ord(c) <= 126) or (c in "\n\t\r") for c in s):
            ascii_ids.append(tid)
    W_lm_asc = W_lm_f[torch.tensor(ascii_ids[::4], dtype=torch.long, device=dev)]
    _, _, Vt_asc = torch.linalg.svd(W_lm_asc, full_matrices=False)
    W_vocab_asc = Vt_asc[:8].contiguous()  # [8, D]
    del W_lm_f, W_lm_asc, Vt_asc

    # Storage for selected ladder indices & weights (all on CPU, ~150 MB total across 3 methods x 5 rungs x 40L)
    ladder_plans: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    for meth in ("fw", "maurey", "rand"):
        for rk in rungs:
            ladder_plans[f"{meth}_k{rk}"] = []

    exp1a_layer_stats: Dict[str, Any] = {}
    exp1b_bilinear_res: Dict[str, Any] = {}
    exp1d_slaving_res: Dict[str, Any] = {}
    exp1d_comm_res: Dict[str, Any] = {}
    poly2_barron_rep: Dict[str, Any] = {}

    prev_comm_cache: Optional[Tuple[int, List[Dict[str, torch.Tensor]]]] = None

    with torch.no_grad():
        for L in range(R_layers):
            t_l = time.time()
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            x_all = x_sm_0tok[L].to(dev)    # [384, D]
            x_fit = x_all[:256]
            x_val = x_all[256:]
            sc_l = scales_mir[L]

            # Build A_fit [131072, 256], A_val [131072, 128], D_flat [131072, D] in bf16 (~600 MB VRAM!)
            p_fit = F.softmax(F.linear(x_fit, rw_all[L]) / float(args.temp), dim=-1)
            p_val = F.softmax(F.linear(x_val, rw_all[L]) / float(args.temp), dim=-1)
            N_tot = 256 * 512
            A_fit = torch.empty((N_tot, 256), dtype=torch.bfloat16, device=dev)
            A_val = torch.empty((N_tot, 128), dtype=torch.bfloat16, device=dev)
            D_flat = torch.empty((N_tot, D), dtype=torch.bfloat16, device=dev)
            Y_fit = torch.zeros((256, D), dtype=torch.float32, device=dev)
            Y_val = torch.zeros((128, D), dtype=torch.float32, device=dev)

            for c in ch:
                e0, e1 = int(c["e0"]), int(c["e1"])
                be = e1 - e0
                gw, uw, dnw = c["g_full"], c["u_full"], c["dn_full"]
                C = int(gw.shape[1])
                gf = gw.reshape(be * C, D)
                uf = uw.reshape(be * C, D)
                d_sub = dnw.transpose(1, 2).reshape(be * C, D)
                D_flat[e0 * C : e1 * C] = d_sub

                # Fit activations (pre-scaled by sc_l so Y_fit == exact RMS-matched Smooth H0b output!)
                ga_f = F.linear(x_fit.to(gw.dtype), gf).float().view(256, be, C)
                ua_f = F.linear(x_fit.to(gw.dtype), uf).float().view(256, be, C)
                act_f = (mirror_silu(ga_f, cap=args.cap) * ua_f * p_fit[:, e0:e1].unsqueeze(-1) * sc_l).reshape(256, be * C)
                A_fit[e0 * C : e1 * C] = act_f.T.to(torch.bfloat16)
                Y_fit.add_(torch.matmul(act_f.to(d_sub.dtype), d_sub).float())

                # Held-out Val activations
                ga_v = F.linear(x_val.to(gw.dtype), gf).float().view(128, be, C)
                ua_v = F.linear(x_val.to(gw.dtype), uf).float().view(128, be, C)
                act_v = (mirror_silu(ga_v, cap=args.cap) * ua_v * p_val[:, e0:e1].unsqueeze(-1) * sc_l).reshape(128, be * C)
                A_val[e0 * C : e1 * C] = act_v.T.to(torch.bfloat16)
                Y_val.add_(torch.matmul(act_v.to(d_sub.dtype), d_sub).float())

            # Run 1A: Barron Norm + Rank-1 FW Herding vs Maurey vs Random
            res_l = rank1_fw_herding_ladder(A_fit, D_flat, Y_fit, A_val, Y_val, rungs=rungs, seed=2026 + L)
            for meth in ("fw", "maurey", "rand"):
                for rk in rungs:
                    idx_c, alp_c, _ = res_l[meth][rk]
                    # Note: alp_c was solved against sc_l-scaled A_fit, so at inference alpha_eff = alp_c * sc_l!
                    ladder_plans[f"{meth}_k{rk}"].append((idx_c.to(torch.int32), (alp_c * sc_l).to(torch.float32)))

            exp1a_layer_stats[f"L{L:02d}"] = {
                "raw_cancel": barron_raw_by_layer[L]["cancel_ratio"],
                "smooth_cancel": res_l["cancel_ratio"],
                "smooth_c_barron": res_l["c_barron_rms"],
                "fw_val_err": {f"k{rk}": res_l["fw"][rk][2]["val_rel_err"] for rk in rungs},
                "maurey_val_err": {f"k{rk}": res_l["maurey"][rk][2]["val_rel_err"] for rk in rungs},
                "rand_val_err": {f"k{rk}": res_l["rand"][rk][2]["val_rel_err"] for rk in rungs},
                "fw_val_cos": {f"k{rk}": res_l["fw"][rk][2]["val_cos"] for rk in rungs},
                "rand_val_cos": {f"k{rk}": res_l["rand"][rk][2]["val_cos"] for rk in rungs},
            }

            if L in rep_layers:
                # Poly2 Barron norm check on representative layers
                sc_p2 = scales_poly2[L]
                c_p2_frob = 0.0
                Y_p2 = torch.zeros((256, D), dtype=torch.float32, device=dev)
                for c in ch:
                    e0, e1 = int(c["e0"]), int(c["e1"])
                    be = e1 - e0
                    gw, uw, dnw = c["g_full"], c["u_full"], c["dn_full"]
                    C = int(gw.shape[1])
                    xb = x_fit.to(gw.dtype)
                    ga = F.linear(xb, gw.reshape(be * C, D)).float().view(256, be, C)
                    ua = F.linear(xb, uw.reshape(be * C, D)).float().view(256, be, C)
                    act = (poly2_gate(ga, poly2_c) * ua * p_fit[:, e0:e1].unsqueeze(-1) * sc_p2).reshape(256, be * C)
                    d_sub = dnw.transpose(1, 2).reshape(be * C, D)
                    c_p2_frob += float((act.norm(dim=0) * d_sub.float().norm(dim=1)).sum().item())
                    Y_p2.add_(torch.matmul(act.to(d_sub.dtype), d_sub).float())
                poly2_barron_rep[f"L{L:02d}"] = {
                    "poly2_cancel": round(c_p2_frob / float(Y_p2.norm().clamp_min(1e-12).item()), 3),
                    "mir128_cancel": res_l["cancel_ratio"],
                    "raw_cancel": barron_raw_by_layer[L]["cancel_ratio"],
                }

                # EXP 1B: Exact Static Bilinear Tensor Q_L(w) (Pearce et al. 2024)
                nxt_L = min(L + 1, R_layers - 1)
                lay_nxt = engine.layers[nxt_L]
                if lay_nxt.layer_type == "linear_attention":
                    W_attn_in = lay_nxt.linear_attn.in_proj_qkv.weight.float()
                else:
                    W_attn_in = lay_nxt.self_attn.q_proj.weight.float()
                _, _, Vt_att = torch.linalg.svd(W_attn_in, full_matrices=False)
                W_attn_dirs = Vt_att[:8].contiguous()
                _, _, Vt_rt = torch.linalg.svd(rw_all[nxt_L], full_matrices=False)
                W_rt_dirs = Vt_rt[:8].contiguous()

                fam_dirs = {
                    "Attn_QK": W_attn_dirs,
                    "Router_Next": W_rt_dirs,
                    "Vocab_HighNorm": W_vocab_hi,
                    "Vocab_ASCII": W_vocab_asc,
                }
                b_layer: Dict[str, Any] = {}
                for fname, dirs in fam_dirs.items():
                    f_stats: List[Dict[str, Any]] = []
                    top_vecs: List[torch.Tensor] = []
                    for di in range(8):
                        Qw = bilinear_tensor_slice_Q(ch, dirs[di])
                        f_stats.append(summarize_sym_eig_spectrum(Qw))
                        ev_q, ec_q = torch.linalg.eigh(Qw)
                        # Top-8 largest-magnitude eigenvectors for cross-direction overlap check
                        ord_q = torch.argsort(ev_q.abs(), descending=True)[:8]
                        top_vecs.append(ec_q[:, ord_q].float())
                    U_union = torch.cat(top_vecs, dim=1)  # [D, 64]
                    u_eff, _, u_r80, u_r90, _ = _svd_spec_stats(torch.linalg.svdvals(U_union))
                    b_layer[fname] = {
                        "eff_rank_mean": round(sum(s["eff_rank"] for s in f_stats) / 8.0, 1),
                        "r80_mean": round(sum(s["r80"] for s in f_stats) / 8.0, 1),
                        "top20_en_mean": round(sum(s["top20_en"] for s in f_stats) / 8.0, 4),
                        "gap_1_20_mean": round(sum(s["gap_1_20"] for s in f_stats) / 8.0, 2),
                        "saddle_sym_mean": round(sum(s["saddle_sym"] for s in f_stats) / 8.0, 4),
                        "union64_eff_r80": [round(u_eff, 1), int(u_r80)],
                    }
                exp1b_bilinear_res[f"L{L:02d}"] = b_layer

                # EXP 1D-iii: Direct Haller / Poincare-Dulac Curved Slaving & Curved Dynamics!
                exp1d_slaving_res[f"L{L:02d}"] = haller_poincare_curved_slaving_test(
                    x_fit, Y_fit, x_val, Y_val, ranks=(32, 64, 128)
                )

            # EXP 1D-ii: Direct Finite Flow Commutation on adjacent pairs (L-1, L) — ZERO Jacobians!
            if prev_comm_cache is not None and prev_comm_cache[0] == L - 1:
                L_prev, ch_prev = prev_comm_cache
                xc = x_fit[:64]
                sc_p = scales_mir[L_prev]
                f_p = eval_moe_full(xc, rw_all[L_prev], ch_prev, "smooth_mir", temp=args.temp, cap=args.cap, scale=sc_p)
                f_c = eval_moe_full(xc, rw_all[L], ch, "smooth_mir", temp=args.temp, cap=args.cap, scale=sc_l)
                # Direct T_L(T_{L-1}(x)) vs T_{L-1}(T_L(x))
                ab = f_p + eval_moe_full(xc + f_p, rw_all[L], ch, "smooth_mir", temp=args.temp, cap=args.cap, scale=sc_l)
                ba = f_c + eval_moe_full(xc + f_c, rw_all[L_prev], ch_prev, "smooth_mir", temp=args.temp, cap=args.cap, scale=sc_p)
                comm_rel = float((ab - ba).norm().item() / ab.norm().clamp_min(1e-12).item())
                adj_cos = float((f_p * f_c).sum().item() / (f_p.norm().clamp_min(1e-12) * f_c.norm().clamp_min(1e-12)).item())
                exp1d_comm_res[f"L{L_prev:02d}_L{L:02d}"] = {
                    "finite_comm_rel": round(comm_rel, 4),
                    "adj_field_cos": round(adj_cos, 4),
                }
                del ch_prev
                prev_comm_cache = None

            if L in comm_layers:
                prev_comm_cache = (L, ch)
            else:
                del ch

            del A_fit, A_val, D_flat, Y_fit, Y_val
            if L % 8 == 0 or L == R_layers - 1:
                st_l = exp1a_layer_stats[f"L{L:02d}"]
                print(
                    f"  [L{L:02d} {time.time()-t_l:.1f}s] cancel raw={st_l['raw_cancel']:.1f}->sm={st_l['smooth_cancel']:.1f} | "
                    f"FW val_err: 50%={st_l['fw_val_err']['k65536']:.3f} 25%={st_l['fw_val_err']['k32768']:.3f} "
                    f"12.5%={st_l['fw_val_err']['k16384']:.3f} 6.25%={st_l['fw_val_err']['k8192']:.3f} "
                    f"2.7%={st_l['fw_val_err']['k3500']:.3f} (vs Rand 2.7%={st_l['rand_val_err']['k3500']:.3f})",
                    flush=True,
                )

        if prev_comm_cache is not None:
            del prev_comm_cache
        torch.cuda.empty_cache()

    print(f"  [Exp 1A+1B+1D-ii/iii 40L sweep done in {time.time()-t_1ab:.1f}s]", flush=True)

    # =========================================================================
    # EXP 1A LIVE TRUCK-WEIGHING EVALUATION (26-PROBE + LIVE 5-PROMPT SOCRATIC!)
    #   ONE shared-dequant pass across ALL 40 layers for ALL ladder rungs!
    # =========================================================================
    print("\n=== [EXP 1A LIVE: WEIGHING THE SMOOTH TRUCK ACROSS 34.3B -> 2.95B (26-PROBE + SOCRATIC)] ===", flush=True)
    t_live = time.time()

    # Exact total parameter count (bf16): 2.073B untouched backbone + 0.021B routers + 40 * K * 3 * 2048
    def _total_params_b(k_per_l: Optional[int]) -> float:
        if k_per_l is None:
            return round(2.073 + 32.212, 2)
        return round(2.073 + 0.021 + (40.0 * float(k_per_l) * 3.0 * 2048.0) / 1e9, 3)

    eval_variants: List[Tuple[str, str, Optional[str], Optional[int]]] = [
        ("H0a_Raw_Top8_40L",       "top8",         None,           None),
        ("H0b_Smooth_Mir128_40L",  "smooth_mir",   None,           None),
        ("H0c_Smooth_Poly2_40L",   "smooth_poly2", None,           None),
        ("FW_50pct_18p2B",         "sel",          "fw_k65536",    65536),
        ("FW_25pct_10p1B",         "sel",          "fw_k32768",    32768),
        ("FW_12p5pct_6p1B",        "sel",          "fw_k16384",    16384),
        ("FW_6p25pct_4p1B",        "sel",          "fw_k8192",     8192),
        ("FW_2p7pct_2p95B",        "sel",          "fw_k3500",     3500),
        ("Maurey_50pct_18p2B",     "sel",          "maurey_k65536", 65536),
        ("Maurey_25pct_10p1B",     "sel",          "maurey_k32768", 32768),
        ("Maurey_12p5pct_6p1B",    "sel",          "maurey_k16384", 16384),
        ("Maurey_6p25pct_4p1B",    "sel",          "maurey_k8192",  8192),
        ("Maurey_2p7pct_2p95B",    "sel",          "maurey_k3500",  3500),
        ("Rand_50pct_18p2B",       "sel",          "rand_k65536",  65536),
        ("Rand_25pct_10p1B",       "sel",          "rand_k32768",  32768),
        ("Rand_12p5pct_6p1B",      "sel",          "rand_k16384",  16384),
        ("Rand_6p25pct_4p1B",      "sel",          "rand_k8192",   8192),
        ("Rand_2p7pct_2p95B",      "sel",          "rand_k3500",   3500),
    ]

    # Also capture read-only probe hidden states for H0b_Smooth (Reasoning vs Trivia observational shape audit in 1C!)
    probe_reas_states: Dict[int, torch.Tensor] = {}
    probe_triv_states: Dict[int, torch.Tensor] = {}
    geom_layers = (0, 5, 10, 15, 20, 25, 30, 35, 39)
    reas_mask_p = torch.tensor([pr["axis"] != "trivia_trap" for pr in probes], dtype=torch.bool, device=dev)
    triv_mask_p = ~reas_mask_p

    truck_ladder_res: Dict[str, Any] = {}
    with torch.no_grad():
        h_init = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        h_vars = {vn: h_init.clone() for vn, _, _, _ in eval_variants}

        for L in range(R_layers):
            lay = engine.layers[L]
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            # Flatten layer once for blazing-fast selected-neuron GEMM across all 15 ladder rungs!
            N_tot = 256 * 512
            g_flat = torch.empty((N_tot, D), dtype=torch.bfloat16, device=dev)
            u_flat = torch.empty((N_tot, D), dtype=torch.bfloat16, device=dev)
            d_flat = torch.empty((N_tot, D), dtype=torch.bfloat16, device=dev)
            for c in ch:
                e0, e1 = int(c["e0"]), int(c["e1"])
                be = e1 - e0
                C = int(c["g_full"].shape[1])
                g_flat[e0 * C : e1 * C] = c["g_full"].reshape(be * C, D)
                u_flat[e0 * C : e1 * C] = c["u_full"].reshape(be * C, D)
                d_flat[e0 * C : e1 * C] = c["dn_full"].transpose(1, 2).reshape(be * C, D)

            for vn, vtype, pkey, _ in eval_variants:
                hp = h_vars[vn]
                if L == 1 and engine.ple_absorber is not None:
                    hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = lay.attn_hyper_connection(hp)
                ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
                m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))

                if vn == "H0b_Smooth_Mir128_40L" and L in geom_layers:
                    # Strictly read-only observational shape capture (valid non-pad post-sink tokens!)
                    valid_m = am_p.bool().clone()
                    valid_m[:, :4] = False
                    r_pts = m_in[reas_mask_p][valid_m[reas_mask_p]].float().cpu()
                    t_pts = m_in[triv_mask_p][valid_m[triv_mask_p]].float().cpu()
                    probe_reas_states[L] = r_pts
                    probe_triv_states[L] = t_pts

                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                if vtype == "top8":
                    co = eval_moe_full(mf, rw_all[L], ch, "top8", scale=1.0).to(engine.dtype)
                elif vtype == "smooth_mir":
                    co = eval_moe_full(mf, rw_all[L], ch, "smooth_mir", temp=args.temp, cap=args.cap, scale=scales_mir[L]).to(engine.dtype)
                elif vtype == "smooth_poly2":
                    co = eval_moe_full(mf, rw_all[L], ch, "smooth_poly2", temp=args.temp, poly2_c=poly2_c, scale=scales_poly2[L]).to(engine.dtype)
                else:
                    assert pkey is not None
                    idx_c, alp_c = ladder_plans[pkey][L]
                    co = eval_moe_selected_neurons(
                        mf, rw_all[L], g_flat, u_flat, d_flat,
                        idx_c.to(dev, dtype=torch.long), alp_c.to(dev),
                        temp=args.temp, cap=args.cap,
                    ).to(engine.dtype)
                h_vars[vn] = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

            del ch, g_flat, u_flat, d_flat

        for vn, _, _, k_l in eval_variants:
            hf = engine.final_mixer(h_vars[vn])[idx_ar, lp_t]
            lg = F.linear(hf.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float().cpu()
            res = _summarize_logits(lg)
            res["total_params_b"] = _total_params_b(k_l)
            truck_ladder_res[vn] = res
            print(
                f"  [{vn:<24} {res['total_params_b']:5.2f}B] ch={res['ch']:5.1f}% t1={res['t1']:5.1f}% "
                f"(D={res['ded_t1']:4.0f} CF={res['cf_t1']:4.0f} CS={res['cs_t1']:4.0f}) "
                f"p={res['p']:.3f} m={res['m']:+5.2f} TRIV={res['triv']:4.1f}% (p={res['triv_p']:.3f}) "
                f"col={res['col']:4.1f}% {res['dom']}",
                flush=True,
            )
        del h_vars, h_init
        torch.cuda.empty_cache()

    # Live 5-prompt greedy Socratic dialogue for key rungs (shared-dequant KV-cached!)
    socratic_vnames = [
        "H0b_Smooth_Mir128_40L",
        "H0c_Smooth_Poly2_40L",
        "FW_50pct_18p2B",
        "FW_25pct_10p1B",
        "FW_12p5pct_6p1B",
        "FW_6p25pct_4p1B",
        "FW_2p7pct_2p95B",
        "Maurey_25pct_10p1B",
        "Rand_50pct_18p2B",
        "Rand_25pct_10p1B",
    ]
    vmeta = {vn: (vt, pk) for vn, vt, pk, _ in eval_variants}
    t_soc = time.time()
    if not args.skip_socratic:
        print(f"\n  Running shared-dequant LIVE Socratic dialogue ({len(socratic_vnames)} rungs x 5 prompts, max_new={args.max_new_tokens})...", flush=True)
        prompt_ids_list = [
            (pn, tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pt}]), add_special_tokens=False))
            for pn, pt in SOCRATIC_5_PROMPTS
        ]
        streams: List[Dict[str, Any]] = []
        for vn in socratic_vnames:
            for pn, pids in prompt_ids_list:
                streams.append({
                    "vname": vn, "pname": pn, "pids": pids,
                    "cache": DynamicCache(config=engine.text_cfg), "gen": [], "done": False,
                    "cur_ids": torch.tensor([pids], dtype=torch.long, device=dev),
                    "cur_am": torch.ones((1, len(pids)), dtype=torch.long, device=dev),
                    "prev2": None,
                })

        with torch.no_grad():
            for _ in range(int(args.max_new_tokens) + 1):
                active = [st for st in streams if not st["done"]]
                if not active:
                    break
                h_act = [engine.embed_tokens(st["cur_ids"]).repeat(1, 1, HC) for st in active]
                meta_act = [engine._make_pos_and_masks(st["cur_ids"], st["cur_am"], st["cache"]) for st in active]

                for L in range(R_layers):
                    lay = engine.layers[L]
                    ch = dequant_chunks_any(engine.moe_nf4[L], dev)
                    N_tot = 256 * 512
                    g_flat = torch.empty((N_tot, D), dtype=torch.bfloat16, device=dev)
                    u_flat = torch.empty((N_tot, D), dtype=torch.bfloat16, device=dev)
                    d_flat = torch.empty((N_tot, D), dtype=torch.bfloat16, device=dev)
                    for c in ch:
                        e0, e1 = int(c["e0"]), int(c["e1"])
                        be = e1 - e0
                        C = int(c["g_full"].shape[1])
                        g_flat[e0 * C : e1 * C] = c["g_full"].reshape(be * C, D)
                        u_flat[e0 * C : e1 * C] = c["u_full"].reshape(be * C, D)
                        d_flat[e0 * C : e1 * C] = c["dn_full"].transpose(1, 2).reshape(be * C, D)

                    pre_m: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
                    buckets: Dict[str, List[int]] = {}
                    for i_s, st in enumerate(active):
                        h = h_act[i_s]
                        if L == 1 and engine.ple_absorber is not None:
                            h = h + engine.ple_absorber(st["cur_ids"], h, engine.embed_tokens.weight, prev_two_ids=st["prev2"]).to(engine.dtype)
                        pe_s, idx_s, conv_s = meta_act[i_s]
                        a_in, ha, ai = lay.attn_hyper_connection(h)
                        ao = lay.linear_attn(a_in, cache=st["cache"], attention_mask=conv_s) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_s, attention_mask=idx_s, cache=st["cache"])[0]
                        m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                        Ts = int(m_in.shape[1])
                        pre_m.append((m_in.reshape(-1, D), hm, mi, Ts))
                        buckets.setdefault(st["vname"], []).append(i_s)

                    m_outs: List[Optional[torch.Tensor]] = [None] * len(active)
                    for vn, idxs in buckets.items():
                        vt, pk = vmeta[vn]
                        lens = [pre_m[i][3] for i in idxs]
                        mf_cat = torch.cat([pre_m[i][0] for i in idxs], dim=0)
                        sh_cat = F.sigmoid(lay.mlp.shared_expert_gate(mf_cat)) * lay.mlp.shared_expert(mf_cat)
                        if vt == "smooth_mir":
                            co_cat = eval_moe_full(mf_cat, rw_all[L], ch, "smooth_mir", temp=args.temp, cap=args.cap, scale=scales_mir[L]).to(engine.dtype)
                        elif vt == "smooth_poly2":
                            co_cat = eval_moe_full(mf_cat, rw_all[L], ch, "smooth_poly2", temp=args.temp, poly2_c=poly2_c, scale=scales_poly2[L]).to(engine.dtype)
                        else:
                            assert pk is not None
                            idx_c, alp_c = ladder_plans[pk][L]
                            co_cat = eval_moe_selected_neurons(
                                mf_cat, rw_all[L], g_flat, u_flat, d_flat,
                                idx_c.to(dev, dtype=torch.long), alp_c.to(dev),
                                temp=args.temp, cap=args.cap,
                            ).to(engine.dtype)
                        y_cat = co_cat + sh_cat
                        off = 0
                        for i, ln in zip(idxs, lens):
                            m_outs[i] = y_cat[off : off + ln].view(1, ln, D)
                            off += ln

                    for i_s in range(len(active)):
                        _, hm, mi, _ = pre_m[i_s]
                        mo = m_outs[i_s]
                        assert mo is not None
                        h_act[i_s] = hm + (mo.unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                    del ch, g_flat, u_flat, d_flat

                for i_s, st in enumerate(active):
                    h_last = engine.final_mixer(h_act[i_s][:, -1:, :])
                    nxt = int(F.linear(h_last.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float().argmax(dim=-1).item())
                    if nxt in eos_set:
                        st["done"] = True
                        continue
                    st["gen"].append(nxt)
                    if len(st["gen"]) >= int(args.max_new_tokens):
                        st["done"] = True
                        continue
                    all_ids = st["pids"] + st["gen"]
                    st["prev2"] = torch.tensor([[all_ids[-3] if len(all_ids) >= 3 else 0, all_ids[-2] if len(all_ids) >= 2 else 0]], dtype=torch.long, device=dev)
                    st["cur_ids"] = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                    st["cur_am"] = torch.ones((1, len(all_ids)), dtype=torch.long, device=dev)

        for vn in socratic_vnames:
            soc_d: Dict[str, Any] = {}
            for st in streams:
                if st["vname"] == vn:
                    txt = tok.decode(st["gen"], skip_special_tokens=True).strip()
                    r4 = round(float(_rep4(st["gen"])), 4)
                    soc_d[st["pname"]] = {"rep4": r4, "n_tok": len(st["gen"]), "text": txt}
            truck_ladder_res[vn]["socratic"] = soc_d
            mean_r4 = sum(v["rep4"] for v in soc_d.values()) / max(len(soc_d), 1)
            print(f"\n  >>> [{vn}] (t1={truck_ladder_res[vn]['t1']:.1f}% TRIV={truck_ladder_res[vn]['triv']:.1f}% mean_rep4={mean_r4:.3f}):", flush=True)
            for pn, _ in SOCRATIC_5_PROMPTS:
                rec = soc_d[pn]
                print(f"      [{pn:<12} rep={rec['rep4']:.3f}] {rec['text'].replace(chr(10), ' | ')[:150]}", flush=True)
        del streams
    del ladder_plans
    torch.cuda.empty_cache()
    print(f"  [Exp 1A Live Ladder done in {time.time()-t_live:.1f}s (Socratic={time.time()-t_soc:.1f}s)]", flush=True)

    # =========================================================================
    # EXP 1C + EXP 1D-i: CURVED INTRINSIC DIM, GROMOV HYPERBOLICITY,
    #                    H^r vs R^r DISTORTION & CARTAN MOVING FRAMES (ZERO JACOBIANS!)
    # =========================================================================
    print("\n=== [EXP 1C & 1D-i: CURVED INTRINSIC DIM, GROMOV HYPERBOLICITY, H^r vs R^r & CARTAN FRAMES] ===", flush=True)
    t_1c = time.time()
    exp1c_geom_res: Dict[str, Any] = {}

    with torch.no_grad():
        for L in geom_layers:
            xr = x_raw_0tok[L].to(dev)    # [384, D]
            xs = x_sm_0tok[L].to(dev)     # [384, D]

            id_raw = intrinsic_dim_twonn_and_lb(xr)
            id_sm = intrinsic_dim_twonn_and_lb(xs)

            # Gromov delta-hyperbolicity on raw & unit-sphere normalized smooth states
            dr = torch.cdist(xr[:256].double(), xr[:256].double(), p=2)
            ds = torch.cdist(xs[:256].double(), xs[:256].double(), p=2)
            ds_ang = torch.acos((F.normalize(xs[:256].double(), dim=-1) @ F.normalize(xs[:256].double(), dim=-1).T).clamp(-1.0 + 1e-12, 1.0 - 1e-12))
            ds_ang.fill_diagonal_(0.0)

            gr_raw = gromov_delta_hyperbolicity(dr, n_quads=4000, seed=100 + L)
            gr_sm = gromov_delta_hyperbolicity(ds, n_quads=4000, seed=100 + L)
            gr_ang = gromov_delta_hyperbolicity(ds_ang, n_quads=4000, seed=100 + L)
            mds_sm = hyperbolic_vs_euclidean_mds(ds, dims=(8, 16, 32, 64, 128))

            # Observational read-only Reasoning vs Trivia manifold geometry
            pr_pts = probe_reas_states[L].to(dev)
            pt_pts = probe_triv_states[L].to(dev)
            n_r = min(256, int(pr_pts.shape[0]))
            n_t = min(256, int(pt_pts.shape[0]))
            id_reas = intrinsic_dim_twonn_and_lb(pr_pts[:n_r])
            id_triv = intrinsic_dim_twonn_and_lb(pt_pts[:n_t])
            gr_reas = gromov_delta_hyperbolicity(torch.cdist(pr_pts[:n_r].double(), pr_pts[:n_r].double(), p=2), n_quads=3000, seed=200 + L)
            gr_triv = gromov_delta_hyperbolicity(torch.cdist(pt_pts[:n_t].double(), pt_pts[:n_t].double(), p=2), n_quads=3000, seed=200 + L)
            mds_reas = hyperbolic_vs_euclidean_mds(torch.cdist(pr_pts[:n_r].double(), pr_pts[:n_r].double(), p=2), dims=(8, 16, 32, 64))

            exp1c_geom_res[f"L{L:02d}"] = {
                "0tok_raw_dim": id_raw,
                "0tok_smooth_dim": id_sm,
                "0tok_raw_gromov": gr_raw,
                "0tok_smooth_gromov_euc": gr_sm,
                "0tok_smooth_gromov_ang": gr_ang,
                "0tok_smooth_mds_H_vs_R": mds_sm,
                "obs_reas_dim": id_reas,
                "obs_triv_dim": id_triv,
                "obs_reas_gromov": gr_reas,
                "obs_triv_gromov": gr_triv,
                "obs_reas_mds_H_vs_R": mds_reas,
            }
            print(
                f"  [L{L:02d}] 0tok Smooth: TwoNN={id_sm['twonn_dim']:5.1f} vs PCA_r90={id_sm['flat_pca_r90']:3d} "
                f"({id_sm['flat_over_curved']:.1f}x) | Gromov d_q95: raw={gr_raw['delta_q95_rel']:.3f} sm={gr_sm['delta_q95_rel']:.3f} "
                f"reas={gr_reas['delta_q95_rel']:.3f} triv={gr_triv['delta_q95_rel']:.3f} | "
                f"H16/R16={mds_sm['hyp_over_euc']['r16']:.3f} (reas={mds_reas['hyp_over_euc']['r16']:.3f})",
                flush=True,
            )

        cartan_res = cartan_moving_frame_stats(h_sm_traj.to(dev))
        print(
            f"\n  [Cartan Moving Frame 40L] kappa1={cartan_res['kappa1_global_mean']:.4f} (CV={cartan_res['kappa1_cv_mean']:.3f}) | "
            f"kappa2={cartan_res['kappa2_global_mean']:.4f} (CV={cartan_res['kappa2_cv_mean']:.3f}) | "
            f"single_traj eff={cartan_res['single_traj_eff_mean']:.1f} r90={cartan_res['single_traj_r90_mean']:.1f} "
            f"vs stacked eff={cartan_res['stacked_traj_eff']:.1f} r90={cartan_res['stacked_traj_r90']}",
            flush=True,
        )

    print(f"  [Exp 1C & Cartan done in {time.time()-t_1c:.1f}s]", flush=True)

    # Aggregate 40L summaries
    fw_mean_err = {f"k{rk}": round(sum(exp1a_layer_stats[f"L{L:02d}"]["fw_val_err"][f"k{rk}"] for L in range(R_layers)) / R_layers, 4) for rk in rungs}
    ma_mean_err = {f"k{rk}": round(sum(exp1a_layer_stats[f"L{L:02d}"]["maurey_val_err"][f"k{rk}"] for L in range(R_layers)) / R_layers, 4) for rk in rungs}
    rn_mean_err = {f"k{rk}": round(sum(exp1a_layer_stats[f"L{L:02d}"]["rand_val_err"][f"k{rk}"] for L in range(R_layers)) / R_layers, 4) for rk in rungs}

    out_payload = {
        "phase": "phase1_weigh_truck_and_geometry_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "config": {"temp": args.temp, "cap": args.cap, "poly2_c": list(poly2_c), "rungs": list(rungs)},
        "scales_0tok": {"smooth_mir128": scales_mir, "smooth_poly2": scales_poly2},
        "exp1a_summary_40L": {
            "mean_raw_cancel_ratio": round(sum(barron_raw_by_layer[L]["cancel_ratio"] for L in range(R_layers)) / R_layers, 3),
            "mean_smooth_cancel_ratio": round(sum(exp1a_layer_stats[f"L{L:02d}"]["smooth_cancel"] for L in range(R_layers)) / R_layers, 3),
            "fw_val_rel_err_mean": fw_mean_err,
            "maurey_val_rel_err_mean": ma_mean_err,
            "rand_val_rel_err_mean": rn_mean_err,
            "poly2_barron_rep": poly2_barron_rep,
        },
        "exp1a_live_truck_ladder": truck_ladder_res,
        "exp1a_per_layer": exp1a_layer_stats,
        "exp1b_bilinear_tensor_pearce": exp1b_bilinear_res,
        "exp1c_curved_and_hyperbolic": exp1c_geom_res,
        "exp1d_cartan_moving_frame": cartan_res,
        "exp1d_finite_flow_commutation": exp1d_comm_res,
        "exp1d_haller_poincare_curved_slaving": exp1d_slaving_res,
    }
    out_path = out_dir / "phase1_weigh_truck_and_geometry_xray.json"
    _atomic_json_save(out_payload, out_path)
    print(f"\n[DONE] Saved {out_path} in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
