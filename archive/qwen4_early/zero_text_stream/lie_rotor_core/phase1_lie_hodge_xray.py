#!/usr/bin/env python3
"""Phase 1 Pure-Math Angular Geometry X-Ray (~4.5 min on A100-40GB):
Helmholtz-Hodge Split, Lie-Algebra so(d) Rotors, End-to-End Composed Jacobian Bottleneck,
and Pure-Weight Rotational Purity on Qwen4-35B-A3B.

Strict Invariants:
  - ZERO prompts / external tokens used for ANY decomposition, RMS calibration, or ranking
    (26-probe microscope & 5-prompt Socratic dialogue are strictly read-only grading!).
  - ZERO quantization (strict bf16 / fp32 / fp64 math).
  - ZERO SGD (pure differential geometry & Lie-algebraic operator analysis).
  - Exact TF32=False, det == 0.0, no_dc == 0.0.
  - Shared-dequant layer loop across all variants & Socratic streams (~30x faster!).

Tests:
  1. 40-Layer Skew-Symmetric (so(d) Rotation) vs Symmetric (Corner-Pull) Spectral Gradient:
     - Pure-weight 0-token M_e = D_e U_e split (A_e vs S_e) and average M_bar across all 40L.
     - Exact analytic nonlinear MoE Jacobian J_L(x) split on 0-token states (using 0-token RMS-matched Smooth Oracle).
     - Exact 0-token per-layer RMS norm calibration (`scale_L = rms(y_raw) / rms(y_mode)`) on 96 0-token states/layer
       so every Helmholtz-Hodge mode is compared at identical layer energy!
  2. Live Causal Helmholtz-Hodge Split (All 40 Layers, 0 PLE table):
     - Exact algebraic identity y(x) = y_skew(x) + y_sym(x), where y_skew(x) = (M(x) - M(x)^T) x / 2
       satisfies x^T y_skew(x) == 0 IDENTICALLY!
     - Tests BOTH real `Top-8` AND `Smooth T=0.75 Mir128` under `PureSkew`, `PureSym`, `Geodesic exp(A)x`,
       unscaled `1x` halves, `FullJacSkew`, and `L00-24` vs `L25-39` splits on 26-probe microscope +
       LIVE 5-prompt greedy Socratic dialogue (`max_new_tokens=64`)!
  3. End-to-End Composed Jacobian & Magnus-Folded Lie-Algebra Bottleneck (Fernando & Guitchounts, NeurIPS 2026):
     - Exact Magnus 1st/2nd-order Lie-algebra generators (Omega_1, Omega_2) across 4L/8L/25L/40L blocks.
     - Exact full-network 40L end-to-end composed autograd VJP randomized SVD (`K=64` orthonormal probes,
       batched B=8 passes with retain_graph=False) on the 0-token RMS-matched working Smooth Oracle!
  4. Pure-Weight (0-Token) Rotational Purity Separation vs Random-50% Control:
     - Tests Bivector sin^2(d, u), Expert Skew Fraction ||A_e||_F / ||M_e||_F, Expert Skew Norm,
       and Combined Bivector purity vs Random-50% control on BOTH `Top-8` and `Smooth_RMS`!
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
from torch.utils.checkpoint import checkpoint as grad_checkpoint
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


# ---------------------------------------------------------------------------
# 0. Exact Smooth Mirror Activation, Helmholtz-Hodge Operator & Spectral Stats
# ---------------------------------------------------------------------------

def mirror_silu(g: torch.Tensor, cap: float = 1.28) -> torch.Tensor:
    """Exact NaturalMirror(cap): SiLU(g) smoothly soft-capped at `cap` for g > 0 via `cap * tanh(SiLU(g)/cap)`."""
    s = F.silu(g)
    if cap <= 0.0:
        return s
    return torch.where(s > 0.0, cap * torch.tanh(s / cap), s)


def mirror_silu_and_deriv(g: torch.Tensor, cap: float = 1.28) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact value phi(g) and analytic derivative phi'(g) of NaturalMirror(cap)."""
    sig = torch.sigmoid(g)
    s = g * sig
    ds = sig * (1.0 + g * (1.0 - sig))
    if cap <= 0.0:
        return s, ds
    th = torch.tanh(s / cap)
    val = torch.where(s > 0.0, cap * th, s)
    dval = torch.where(s > 0.0, (1.0 - th * th) * ds, ds)
    return val, dval


def fast_skew_sym_frob_sq(D_mat: torch.Tensor, U_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Frobenius norms squared of M = D U, A = (M - M^T)/2, S = (M + M^T)/2 for batched D [B, D, C], U [B, C, D].

    Exact O(C^2 D) trace identities without forming [B, D, D]:
      ||M||_F^2 = tr((D^T D)(U U^T))
      tr(M^2)   = tr((U D)^2)
      ||A||_F^2 = (||M||_F^2 - tr(M^2)) / 2
      ||S||_F^2 = (||M||_F^2 + tr(M^2)) / 2
    """
    DtD = torch.bmm(D_mat.transpose(1, 2), D_mat)  # [B, C, C]
    UUt = torch.bmm(U_mat, U_mat.transpose(1, 2))  # [B, C, C]
    m_sq = (DtD * UUt).sum(dim=(-2, -1))           # [B]
    UD = torch.bmm(U_mat, D_mat)                   # [B, C, C]
    tr_m2 = (UD * UD.transpose(1, 2)).sum(dim=(-2, -1))  # [B]
    a_sq = 0.5 * (m_sq - tr_m2).clamp_min(0.0)
    s_sq = 0.5 * (m_sq + tr_m2).clamp_min(0.0)
    return m_sq, a_sq, s_sq


def exact_moe_jacobian_single(
    x: torch.Tensor,            # [D] fp32
    rw: torch.Tensor,           # [E, D] fp32
    chunks: List[Dict[str, Any]],
    temp: float = 0.75,
    cap: float = 1.28,
    use_top8: bool = False,
    scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact full [D, D] analytic Jacobian J = df/dx of MoE layer at single state x [D].

    Returns: (J_total [D, D], J_intra [D, D], J_router [D, D]) in fp32.
    """
    D = int(x.shape[0])
    dev = x.device
    logits = F.linear(x, rw)  # [E]
    if use_top8:
        tv, ti = torch.topk(logits, 8, dim=-1)
        p = torch.zeros_like(logits)
        p.scatter_(-1, ti, F.softmax(tv, dim=-1))
        active_set = set(ti.tolist())
    else:
        p = F.softmax(logits / float(temp), dim=-1)
        active_set = None

    J_int = torch.zeros((D, D), dtype=torch.float32, device=dev)
    y_exp = torch.zeros((rw.shape[0], D), dtype=torch.float32, device=dev)

    for c in chunks:
        e0, e1 = int(c["e0"]), int(c["e1"])
        gf = c["g_full"].float()                    # [be, C, D]
        uf = c["u_full"].float()                    # [be, C, D]
        df = c["dn_full"].float()                   # [be, D, C]
        pe = p[e0:e1]                               # [be]
        if active_set is not None and float(pe.sum().item()) == 0.0:
            continue
        ga = torch.einsum("ecd,d->ec", gf, x)       # [be, C]
        ua = torch.einsum("ecd,d->ec", uf, x)       # [be, C]
        phi, dphi = mirror_silu_and_deriv(ga, cap=cap)
        act = phi * ua                              # [be, C]
        ye = torch.einsum("edc,ec->ed", df, act)    # [be, D]
        y_exp[e0:e1] = ye

        # Intra-expert Jacobian: sum_e p_e * D_e @ (diag(phi) U_e + diag(dphi * u) G_e)
        w1 = (pe.unsqueeze(-1) * phi).unsqueeze(-1) * uf
        w2 = (pe.unsqueeze(-1) * (dphi * ua)).unsqueeze(-1) * gf
        J_int.add_(torch.bmm(df, w1 + w2).sum(dim=0))

    y_bar = (p.unsqueeze(-1) * y_exp).sum(dim=0)    # [D]
    r_bar = (p.unsqueeze(-1) * rw).sum(dim=0)       # [D]
    scale_t = 1.0 if use_top8 else (1.0 / float(temp))
    J_rot = scale_t * ((p.unsqueeze(-1) * y_exp).T @ rw - torch.outer(y_bar, r_bar))
    sc = float(scale)
    return sc * (J_int + J_rot), sc * J_int, sc * J_rot


def geodesic_step_on_sphere(x: torch.Tensor, v_tan: torch.Tensor, angle_cap: float = 1.2) -> torch.Tensor:
    """Exact spherical geodesic rotation exp(A)x - x along pure tangent vector v_tan (x^T v_tan == 0).

    Preserves ||x + delta|| == ||x|| IDENTICALLY!
      theta = angle_cap * tanh(||v_tan|| / (angle_cap * ||x||))  if angle_cap > 0 else ||v_tan|| / ||x||
      x_rot = cos(theta) * x + sin(theta) * ||x|| * (v_tan / ||v_tan||)
      delta = x_rot - x
    """
    xf = x.float()
    vf = v_tan.float()
    xn = xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    vn = vf.norm(dim=-1, keepdim=True)
    raw_theta = vn / xn
    if angle_cap > 0.0:
        theta = float(angle_cap) * torch.tanh(raw_theta / float(angle_cap))
    else:
        theta = raw_theta.clamp_max(math.pi * 0.5)
    v_hat = vf / vn.clamp_min(1e-8)
    safe = vn > 1e-8
    delta = (torch.cos(theta) - 1.0) * xf + torch.sin(theta) * xn * v_hat
    return torch.where(safe, delta, torch.zeros_like(xf))


def _svd_dict(sv: torch.Tensor) -> Dict[str, Any]:
    """Normalize `_svd_spec_stats` 5-tuple `(eff_rank, r50, r80, r90, s1_over_smed)` into a dict."""
    eff, r50, r80, r90, s1m = _svd_spec_stats(sv)
    return {"eff_rank": float(eff), "r50": int(r50), "r80": int(r80), "r90": int(r90), "s1_over_smed": float(s1m)}


def spectral_stats_square(M: torch.Tensor) -> Dict[str, Any]:
    """Exact singular spectrum + skew/sym/non-normality stats for square [D, D] fp32/fp64 matrix."""
    M64 = M.double()
    A = 0.5 * (M64 - M64.T)
    S = 0.5 * (M64 + M64.T)
    fn_m = float(M64.norm().item())
    fn_a = float(A.norm().item())
    fn_s = float(S.norm().item())
    skew_frac = fn_a / max(fn_m, 1e-12)
    skew_en_frac = (fn_a * fn_a) / max(fn_m * fn_m, 1e-24)
    comm = M64.T @ M64 - M64 @ M64.T
    non_normal = float(comm.norm().item()) / max(fn_m * fn_m, 1e-24)

    sv_m = torch.linalg.svdvals(M64).float()
    sv_a = torch.linalg.svdvals(A).float()
    sv_s = torch.linalg.svdvals(S).float()
    st_m = _svd_dict(sv_m)
    st_a = _svd_dict(sv_a)
    st_s = _svd_dict(sv_s)
    return {
        "frob_M": round(fn_m, 4),
        "frob_A": round(fn_a, 4),
        "frob_S": round(fn_s, 4),
        "skew_norm_frac": round(skew_frac, 4),
        "skew_energy_frac": round(skew_en_frac, 4),
        "non_normality": round(non_normal, 4),
        "M_eff_r80_r90": [round(st_m["eff_rank"], 1), st_m["r80"], st_m["r90"]],
        "A_eff_r80_r90": [round(st_a["eff_rank"], 1), st_a["r80"], st_a["r90"]],
        "S_eff_r80_r90": [round(st_s["eff_rank"], 1), st_s["r80"], st_s["r90"]],
    }


def eval_moe_hodge_mode(
    mf: torch.Tensor,            # [N, D]
    rw: torch.Tensor,            # [E, D]
    chunks: List[Dict[str, Any]],
    routing: str,                # "top8" | "soft"
    hodge: str,                  # "base" | "skew" | "sym" | "geodesic" | "fulljac_skew"
    temp: float = 0.75,
    cap: float = 1.28,
    scale: float = 1.0,
    expert_mask: Optional[torch.Tensor] = None,
    neuron_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact closed-form Helmholtz-Hodge Skew vs Symmetric forward on MoE weights (`0` approximations!).

    For M(x) = sum_{e,j} p_e(x) phi(g_j . x) d_j u_j^T:
      y(x)      = M(x) x   = sum p_e phi(g.x) (u.x) d
      y_T(x)    = M(x)^T x = sum p_e phi(g.x) (d.x) u
      y_skew(x) = (y(x) - y_T(x)) / 2   -->  IDENTICALLY x^T y_skew(x) == 0 (pure so(d) rotation!)
      y_sym(x)  = (y(x) + y_T(x)) / 2   -->  pure symmetric corner-pull!
    """
    mf_f = mf.float()
    N, D = mf_f.shape
    if N > 2048:
        out = torch.empty((N, D), dtype=torch.float32, device=mf.device)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            out[i0:i1] = eval_moe_hodge_mode(
                mf_f[i0:i1], rw, chunks, routing, hodge,
                temp=temp, cap=cap, scale=scale, expert_mask=expert_mask, neuron_mask=neuron_mask,
            )
        return out

    logits = F.linear(mf_f, rw)  # [N, E]
    if routing == "top8":
        if expert_mask is not None:
            logits = logits.masked_fill(~expert_mask.unsqueeze(0), -1e9)
        probs_all = F.softmax(logits, dim=-1)
        tv, ti = torch.topk(probs_all, k=8, dim=-1)
        tw = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p_mat = torch.zeros_like(logits)
        p_mat.scatter_(-1, ti, tw)
        use_cap = 0.0
    else:
        p_mat = F.softmax(logits / float(temp), dim=-1)
        if expert_mask is not None:
            p_sub = p_mat * expert_mask.unsqueeze(0).float()
            p_mat = p_sub / p_sub.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        use_cap = float(cap)

    need_yT = hodge in ("skew", "sym", "geodesic", "fulljac_skew")
    need_fulljac = hodge == "fulljac_skew"

    y_acc = torch.zeros((N, D), dtype=torch.float32, device=mf.device)
    yT_acc = torch.zeros((N, D), dtype=torch.float32, device=mf.device) if need_yT else None
    yg_acc = torch.zeros((N, D), dtype=torch.float32, device=mf.device) if need_fulljac else None
    yTg_acc = torch.zeros((N, D), dtype=torch.float32, device=mf.device) if need_fulljac else None

    for c in chunks:
        e0, e1 = int(c["e0"]), int(c["e1"])
        be = e1 - e0
        if expert_mask is not None and not bool(expert_mask[e0:e1].any().item()):
            continue
        pe = p_mat[:, e0:e1]  # [N, be]
        if routing == "top8" and float(pe.abs().max().item()) == 0.0:
            continue

        gf = c["g_full"]                  # [be, C, D]
        uf = c["u_full"]                  # [be, C, D]
        df = c["dn_full"]                 # [be, D, C]
        wdtype = gf.dtype
        mf_w = mf_f.to(wdtype)
        C = int(gf.shape[1])

        ga = F.linear(mf_w, gf.reshape(be * C, D)).float().view(N, be, C)
        ua = F.linear(mf_w, uf.reshape(be * C, D)).float().view(N, be, C)
        if need_fulljac:
            phi, dphi = mirror_silu_and_deriv(ga, cap=use_cap)
        else:
            phi = mirror_silu(ga, cap=use_cap)
            dphi = None

        if neuron_mask is not None:
            nm = neuron_mask[e0:e1].unsqueeze(0).float()
            phi = phi * nm
            if dphi is not None:
                dphi = dphi * nm

        w_phi = phi * pe.unsqueeze(-1)
        act = w_phi * ua
        df_t = df.transpose(1, 2).contiguous()  # [be, C, D]
        y_acc.add_(torch.bmm(act.permute(1, 0, 2).to(wdtype), df_t).float().sum(dim=0))

        if need_yT:
            assert yT_acc is not None
            da = F.linear(mf_w, df_t.reshape(be * C, D)).float().view(N, be, C)
            actT = w_phi * da
            yT_acc.add_(torch.bmm(actT.permute(1, 0, 2).to(wdtype), uf).float().sum(dim=0))
            if need_fulljac:
                assert yg_acc is not None and yTg_acc is not None and dphi is not None
                w_dphi = dphi * pe.unsqueeze(-1)
                act_g = w_dphi * ga * ua
                act_Tg = w_dphi * ua * da
                yg_acc.add_(torch.bmm(act_g.permute(1, 0, 2).to(wdtype), df_t).float().sum(dim=0))
                yTg_acc.add_(torch.bmm(act_Tg.permute(1, 0, 2).to(wdtype), gf).float().sum(dim=0))

    if hodge == "base":
        out = y_acc
    elif hodge == "skew":
        assert yT_acc is not None
        out = 0.5 * (y_acc - yT_acc)
    elif hodge == "sym":
        assert yT_acc is not None
        out = 0.5 * (y_acc + yT_acc)
    elif hodge == "geodesic":
        assert yT_acc is not None
        # Scale tangent velocity BEFORE exponentiating on the sphere so ||x + delta|| == ||x|| stays exact!
        return geodesic_step_on_sphere(mf_f, float(scale) * 0.5 * (y_acc - yT_acc), angle_cap=1.2)
    elif hodge == "fulljac_skew":
        assert yT_acc is not None and yg_acc is not None and yTg_acc is not None
        out = 0.5 * ((y_acc - yT_acc) + (yg_acc - yTg_acc))
    else:
        raise ValueError(f"Unknown hodge mode: {hodge}")

    if scale != 1.0:
        out = out * float(scale)
    return out


# ---------------------------------------------------------------------------
# 1. Local Mathematical Smoke Test
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(42)
    D, E, C, N = 32, 12, 16, 6
    x_batch = torch.randn(N, D)
    rw = torch.randn(E, D) * 0.2
    g_w = torch.randn(E, C, D) * 0.15
    u_w = torch.randn(E, C, D) * 0.15
    d_w = torch.randn(E, D, C) * 0.15
    chunks = [{"e0": 0, "e1": E, "g_full": g_w, "u_full": u_w, "dn_full": d_w}]

    # 1. Exact Frobenius skew/sym trace identity
    m_sq, a_sq, s_sq = fast_skew_sym_frob_sq(d_w.double(), u_w.double())
    M_full = torch.bmm(d_w.double(), u_w.double())
    A_full = 0.5 * (M_full - M_full.transpose(1, 2))
    S_full = 0.5 * (M_full + M_full.transpose(1, 2))
    err_a = float((a_sq - A_full.pow(2).sum(dim=(-2, -1))).abs().max().item())
    err_s = float((s_sq - S_full.pow(2).sum(dim=(-2, -1))).abs().max().item())
    assert err_a < 1e-11 and err_s < 1e-11

    # 2. Exact Helmholtz-Hodge split identity on BOTH soft and top8!
    for rt in ("soft", "top8"):
        yb = eval_moe_hodge_mode(x_batch, rw, chunks, rt, "base", temp=0.75, cap=1.28)
        ysk = eval_moe_hodge_mode(x_batch, rw, chunks, rt, "skew", temp=0.75, cap=1.28)
        ysy = eval_moe_hodge_mode(x_batch, rw, chunks, rt, "sym", temp=0.75, cap=1.28)
        rec = float(((ysk + ysy) - yb).abs().max().item())
        ort = float((x_batch * ysk).sum(dim=-1).abs().max().item())
        assert rec < 1e-5 and ort < 1e-5, f"{rt}: rec={rec} ort={ort}"

    # 3. Exact geodesic norm preservation ||x + delta|| == ||x||
    d_geo = eval_moe_hodge_mode(x_batch, rw, chunks, "soft", "geodesic", temp=0.75, cap=1.28, scale=2.5)
    norm_err = float(((x_batch + d_geo).norm(dim=-1) - x_batch.norm(dim=-1)).abs().max().item())
    assert norm_err < 1e-5

    # 4. Analytic Jacobian + exact fulljac_skew + spectral_stats_square
    x0 = x_batch[0].clone().detach().requires_grad_(True)
    def _f_single(xv: torch.Tensor) -> torch.Tensor:
        return eval_moe_hodge_mode(xv.unsqueeze(0), rw, chunks, "soft", "base", temp=0.75, cap=1.28, scale=2.0).squeeze(0)
    J_auto = torch.autograd.functional.jacobian(_f_single, x0)
    J_ana, J_int, _ = exact_moe_jacobian_single(x0.detach(), rw, chunks, temp=0.75, cap=1.28, use_top8=False, scale=2.0)
    jac_rel = float(((J_ana - J_auto).norm() / J_auto.norm().clamp_min(1e-8)).item())
    assert jac_rel < 1e-5
    fj_v = eval_moe_hodge_mode(x0.detach().unsqueeze(0), rw, chunks, "soft", "fulljac_skew", temp=0.75, cap=1.28, scale=2.0).squeeze(0)
    fj_err = float((fj_v - 0.5 * (J_int - J_int.T) @ x0.detach()).abs().max().item())
    fj_orth = float((x0.detach() * fj_v).sum().abs().item())
    assert fj_err < 1e-5 and fj_orth < 1e-5
    sp_st = spectral_stats_square(J_ana)
    assert 0.0 <= sp_st["skew_energy_frac"] <= 1.0001 and len(sp_st["A_eff_r80_r90"]) == 3

    # 5. Batched grad_checkpoint VJP parity (zero retain_graph=True!)
    Q_sm, _ = torch.linalg.qr(torch.randn((D, 8)))
    G_chk = torch.empty((8, D))
    with torch.enable_grad():
        for k0 in range(0, 8, 4):
            k1 = k0 + 4
            dl = torch.zeros((4, D), requires_grad=True)
            xin = x0.detach().unsqueeze(0).expand(4, -1) + dl
            def _ck_fn(z):
                return eval_moe_hodge_mode(z, rw, chunks, "soft", "base", temp=0.75, cap=1.28, scale=2.0)
            yout = grad_checkpoint(_ck_fn, xin, use_reentrant=False)
            (g_dl,) = torch.autograd.grad((yout * Q_sm[:, k0:k1].T).sum(), (dl,), retain_graph=False)
            G_chk[k0:k1] = g_dl.detach()
    vjp_err = float((G_chk - (Q_sm.T @ J_auto)).abs().max().item())
    assert vjp_err < 1e-5

    # 6. Exact determinism
    ya = eval_moe_hodge_mode(x_batch, rw, chunks, "top8", "skew", scale=1.414)
    yb2 = eval_moe_hodge_mode(x_batch, rw, chunks, "top8", "skew", scale=1.414)
    assert float((ya - yb2).abs().max().item()) == 0.0

    print(
        f"[phase1_lie_hodge SMOKE PASS] frob_err={max(err_a, err_s):.2e} | "
        f"hodge_rec={rec:.2e} | x.y_skew={ort:.2e} | geo_norm={norm_err:.2e} | "
        f"J_rel={jac_rel:.2e} | fj_err={fj_err:.2e} | chk_vjp={vjp_err:.2e} | det=0.0!",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 2. Main A100 Pipeline (~4.5 min total!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--cap", type=float, default=1.28)
    ap.add_argument("--e2e_probes", type=int, default=64)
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

    # Read-only grading probes (NEVER used in any decomposition, calibration, or ranking!)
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

    # =========================================================================
    # TEST 1: 40-LAYER SPECTRAL GRADIENT + 0-TOKEN PER-LAYER RMS CALIBRATION!
    # =========================================================================
    print("\n=== [TEST 1: 40-LAYER SKEW-VS-SYMMETRIC SPECTRAL GRADIENT & 0-TOKEN RMS CALIBRATION] ===", flush=True)
    t1 = time.time()

    # Strict 0-token correlated weight-space trajectories (4 seqs x 32 pos = 96 post-sink states/layer!)
    e_0tok = build_option_a_correlated_0tok_flows(
        engine.embed_tokens.weight, bos_id=bos_id, n_seqs=4, seq_len=32, seed=4040
    ).to(dev, dtype=engine.dtype)
    d_ids0 = torch.zeros((4, 32), dtype=torch.long, device=dev)
    d_am0 = torch.ones((4, 32), dtype=torch.long, device=dev)
    pe_0, idx_0, conv_0 = engine._make_pos_and_masks(d_ids0, d_am0, cache=None)

    # Collect 0-token states & raw Top-8 reference RMS across all 40 layers
    x_0tok_all: List[torch.Tensor] = []  # each [96, D] fp32 on CPU
    rms_raw_0tok: List[float] = []
    with torch.no_grad():
        h0 = e_0tok.repeat(1, 1, HC)
        for L in range(R_layers):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h0 = h0 + apply_ple_continuous(engine.ple_absorber, e_0tok, h0).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(h0)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_0) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_0, attention_mask=idx_0, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            x_post = m_in[:, 8:, :].reshape(-1, D).float()  # [96, D]
            x_0tok_all.append(x_post.detach().cpu())
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            co = eval_moe_hodge_mode(mf, rw_all[L], ch, "top8", "base", scale=1.0)
            y_post = co.view(4, 32, D)[:, 8:, :].reshape(-1, D)
            rms_raw_0tok.append(float(y_post.pow(2).mean().sqrt().clamp_min(1e-6).item()))
            del ch
            h0 = hm + ((co.to(engine.dtype) + sh_o).view(4, 32, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        del h0
        torch.cuda.empty_cache()

    # Primitive modes whose exact 0-token RMS scale (`r_raw / r_mode`) we compute per layer
    prim_defs: Dict[str, Tuple[str, str]] = {
        "top8_base":         ("top8", "base"),
        "top8_skew":         ("top8", "skew"),
        "top8_sym":          ("top8", "sym"),
        "smooth_base":       ("soft", "base"),
        "smooth_skew":       ("soft", "skew"),
        "smooth_sym":        ("soft", "sym"),
        "smooth_fulljac":    ("soft", "fulljac_skew"),
    }
    scales_0tok: Dict[str, List[float]] = {k: [] for k in prim_defs}

    layer_spectral_grad: Dict[str, Any] = {}
    exp_scores_rot: Dict[str, List[torch.Tensor]] = {
        "R1_BivectorSin_DU": [],
        "R2_ExpertSkewFrac": [],
        "R3_ExpertSkewNorm": [],
        "R4_BivectorSin_DUG": [],
        "R5_Random_Ctrl": [],
    }
    neu_scores_rot: Dict[str, List[torch.Tensor]] = {
        "R1_BivectorSin_DU": [],
        "R4_BivectorSin_DUG": [],
        "R5_Random_Ctrl": [],
    }
    A_mean_per_layer: List[torch.Tensor] = []
    J_mean_per_layer: List[torch.Tensor] = []
    gen_r = torch.Generator(device=dev).manual_seed(2026)

    with torch.no_grad():
        for L in range(R_layers):
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            # 1a. Exact 0-token RMS calibration for every Hodge primitive on 96 0-token states!
            xc = x_0tok_all[L].to(dev)
            r_raw = rms_raw_0tok[L]
            for pk, (rt, hg) in prim_defs.items():
                if pk == "top8_base":
                    scales_0tok[pk].append(1.0)
                    continue
                ym = eval_moe_hodge_mode(xc, rw_all[L], ch, rt, hg, temp=args.temp, cap=args.cap, scale=1.0)
                rm = float(ym.pow(2).mean().sqrt().clamp_min(1e-6).item())
                scales_0tok[pk].append(min(10.0, max(0.5, r_raw / rm)))

            # 1b. Pure-weight 0-token Frobenius skew/sym + bivector purity scores
            m_sq_all = torch.empty((256,), dtype=torch.float32, device=dev)
            a_sq_all = torch.empty((256,), dtype=torch.float32, device=dev)
            s_sq_all = torch.empty((256,), dtype=torch.float32, device=dev)
            sin_du_n = torch.empty((256, 512), dtype=torch.float32, device=dev)
            sin_dug_n = torch.empty((256, 512), dtype=torch.float32, device=dev)
            M_bar = torch.zeros((D, D), dtype=torch.float64, device=dev)

            for c in ch:
                e0, e1 = int(c["e0"]), int(c["e1"])
                gf = c["g_full"].float()
                uf = c["u_full"].float()
                df = c["dn_full"].float()
                df_t = df.transpose(1, 2)

                ms, asq, ssq = fast_skew_sym_frob_sq(df, uf)
                m_sq_all[e0:e1] = ms
                a_sq_all[e0:e1] = asq
                s_sq_all[e0:e1] = ssq
                M_bar.add_(torch.bmm(df, uf).double().sum(dim=0) / 256.0)

                gh = F.normalize(gf, dim=-1, eps=1e-8)
                uh = F.normalize(uf, dim=-1, eps=1e-8)
                dh = F.normalize(df_t, dim=-1, eps=1e-8)
                s_du = (1.0 - (dh * uh).sum(dim=-1).pow(2)).clamp_min(0.0)
                s_dg = (1.0 - (dh * gh).sum(dim=-1).pow(2)).clamp_min(0.0)
                sin_du_n[e0:e1] = s_du
                sin_dug_n[e0:e1] = s_du * s_dg

            exp_skew_en = a_sq_all / m_sq_all.clamp_min(1e-12)
            exp_scores_rot["R1_BivectorSin_DU"].append(sin_du_n.mean(dim=-1).cpu())
            exp_scores_rot["R2_ExpertSkewFrac"].append(exp_skew_en.cpu())
            exp_scores_rot["R3_ExpertSkewNorm"].append(a_sq_all.sqrt().cpu())
            exp_scores_rot["R4_BivectorSin_DUG"].append(sin_dug_n.mean(dim=-1).cpu())
            exp_scores_rot["R5_Random_Ctrl"].append(torch.randn((256,), generator=gen_r, device=dev).cpu())

            neu_scores_rot["R1_BivectorSin_DU"].append(sin_du_n.half().cpu())
            neu_scores_rot["R4_BivectorSin_DUG"].append(sin_dug_n.half().cpu())
            neu_scores_rot["R5_Random_Ctrl"].append(torch.randn((256, 512), generator=gen_r, device=dev).half().cpu())

            # 1c. Exact analytic Jacobian at 2 intrinsic 0-token states (using RMS-matched Smooth Oracle!)
            sc_sm = scales_0tok["smooth_base"][L]
            j_skew_fracs, j_nonnorms, j_rot_fracs = [], [], []
            J_sum = torch.zeros((D, D), dtype=torch.float32, device=dev)
            for idx_pt in (12, 60):  # post-sink pos 20 from seq 0 and seq 2
                J_tot, _, J_rot = exact_moe_jacobian_single(
                    xc[idx_pt], rw_all[L], ch, temp=args.temp, cap=args.cap, use_top8=False, scale=sc_sm
                )
                J_sum.add_(0.5 * J_tot)
                A_pt = 0.5 * (J_tot - J_tot.T)
                fn_j = float(J_tot.norm().item())
                fn_a = float(A_pt.norm().item())
                j_skew_fracs.append((fn_a * fn_a) / max(fn_j * fn_j, 1e-24))
                comm = J_tot.T @ J_tot - J_tot @ J_tot.T
                j_nonnorms.append(float(comm.norm().item()) / max(fn_j * fn_j, 1e-24))
                j_rot_fracs.append(float(J_rot.norm().item()) / max(fn_j, 1e-12))

            A_L_bar = 0.5 * (J_sum - J_sum.T)
            A_mean_per_layer.append(A_L_bar.cpu())
            J_mean_per_layer.append(J_sum.cpu())

            mbar_st = spectral_stats_square(M_bar)
            jsum_st = spectral_stats_square(J_sum)
            layer_spectral_grad[f"L{L:02d}"] = {
                "is_full_attn": int(engine.layers[L].layer_type != "linear_attention"),
                "scale_smooth_base": round(sc_sm, 3),
                "scale_top8_skew": round(scales_0tok["top8_skew"][L], 3),
                "scale_top8_sym": round(scales_0tok["top8_sym"][L], 3),
                "wt_exp_skew_en_mean": round(float(exp_skew_en.mean().item()), 4),
                "wt_exp_skew_en_std": round(float(exp_skew_en.std().item()), 4),
                "wt_Mbar_skew_en": mbar_st["skew_energy_frac"],
                "wt_Mbar_A_eff": mbar_st["A_eff_r80_r90"],
                "wt_Mbar_S_eff": mbar_st["S_eff_r80_r90"],
                "jac_0tok_skew_en_mean": round(sum(j_skew_fracs) / len(j_skew_fracs), 4),
                "jac_0tok_nonnorm_mean": round(sum(j_nonnorms) / len(j_nonnorms), 4),
                "jac_0tok_router_frac": round(sum(j_rot_fracs) / len(j_rot_fracs), 4),
                "jac_mean_J_eff": jsum_st["M_eff_r80_r90"],
                "jac_mean_A_eff": jsum_st["A_eff_r80_r90"],
                "jac_mean_S_eff": jsum_st["S_eff_r80_r90"],
            }
            del ch, M_bar, J_sum, A_L_bar, xc
            if L % 5 == 0 or L == R_layers - 1:
                st = layer_spectral_grad[f"L{L:02d}"]
                print(
                    f"  L{L:02d} ({'ATTN' if st['is_full_attn'] else 'DLTN'}) sc_sm={st['scale_smooth_base']:.2f} | "
                    f"wt_exp_skew={st['wt_exp_skew_en_mean']:.3f} wt_Mbar_skew={st['wt_Mbar_skew_en']:.3f} | "
                    f"J_skew={st['jac_0tok_skew_en_mean']:.3f} nonnorm={st['jac_0tok_nonnorm_mean']:.3f} | "
                    f"A_eff={st['jac_mean_A_eff']} S_eff={st['jac_mean_S_eff']}",
                    flush=True,
                )
    print(
        f"  [Test 1 done in {time.time()-t1:.1f}s] Mean 0-token RMS scales: "
        + ", ".join(f"{k}={sum(v)/R_layers:.2f}" for k, v in scales_0tok.items()),
        flush=True,
    )

    # =========================================================================
    # TEST 2: SHARED-DEQUANT LIVE CAUSAL HELMHOLTZ-HODGE SPLIT (26-PROBE + 5 SOCRATIC!)
    # =========================================================================
    print("\n=== [TEST 2: LIVE CAUSAL HELMHOLTZ-HODGE SPLIT (TOP-8 & SMOOTH, 0-TOKEN RMS-MATCHED)] ===", flush=True)
    t2 = time.time()

    # Each plan maps L -> (routing, hodge, scale_L) or ("zero", "zero", 0.0)
    def _mk_plan(fn):
        return [fn(L) for L in range(R_layers)]

    hodge_plans: Dict[str, List[Tuple[str, str, float]]] = {
        "H0a_Raw_Top8_40L":             _mk_plan(lambda L: ("top8", "base", 1.0)),
        "H0b_Smooth_T075_Mir128_RMS":   _mk_plan(lambda L: ("soft", "base", scales_0tok["smooth_base"][L])),
        "H1_Top8_PureSkew_RMS":         _mk_plan(lambda L: ("top8", "skew", scales_0tok["top8_skew"][L])),
        "H2_Top8_PureSym_RMS":          _mk_plan(lambda L: ("top8", "sym",  scales_0tok["top8_sym"][L])),
        "H3_Top8_GeodesicSkew_RMS":     _mk_plan(lambda L: ("top8", "geodesic", scales_0tok["top8_skew"][L])),
        "H4_Smooth_PureSkew_RMS":       _mk_plan(lambda L: ("soft", "skew", scales_0tok["smooth_skew"][L])),
        "H5_Smooth_PureSym_RMS":        _mk_plan(lambda L: ("soft", "sym",  scales_0tok["smooth_sym"][L])),
        "H6_Smooth_GeodesicSkew_RMS":   _mk_plan(lambda L: ("soft", "geodesic", scales_0tok["smooth_skew"][L])),
        "H7_Smooth_PureSkew_1x_Raw":    _mk_plan(lambda L: ("soft", "skew", scales_0tok["smooth_base"][L])),
        "H8_Smooth_PureSym_1x_Raw":     _mk_plan(lambda L: ("soft", "sym",  scales_0tok["smooth_base"][L])),
        "H9_Top8_SkewL00_24_Zero15":    _mk_plan(lambda L: ("top8", "skew", scales_0tok["top8_skew"][L]) if L < 25 else ("zero", "zero", 0.0)),
        "H10_Top8_SkewL00_24_Raw15":    _mk_plan(lambda L: ("top8", "skew", scales_0tok["top8_skew"][L]) if L < 25 else ("top8", "base", 1.0)),
        "H11_Smooth_FullJacSkew_RMS":   _mk_plan(lambda L: ("soft", "fulljac_skew", scales_0tok["smooth_fulljac"][L])),
    }
    socratic_vnames = [
        "H0a_Raw_Top8_40L",
        "H0b_Smooth_T075_Mir128_RMS",
        "H1_Top8_PureSkew_RMS",
        "H2_Top8_PureSym_RMS",
        "H3_Top8_GeodesicSkew_RMS",
        "H4_Smooth_PureSkew_RMS",
        "H5_Smooth_PureSym_RMS",
        "H6_Smooth_GeodesicSkew_RMS",
        "H11_Smooth_FullJacSkew_RMS",
    ]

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

    # 2A: ONE shared-dequant 26-probe pass for ALL 13 Hodge variants (~15s!)
    hodge_res: Dict[str, Any] = {}
    with torch.no_grad():
        h_init = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        h_vars = {vn: h_init.clone() for vn in hodge_plans}
        for L in range(R_layers):
            lay = engine.layers[L]
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            for vn, pl in hodge_plans.items():
                hp = h_vars[vn]
                if L == 1 and engine.ple_absorber is not None:
                    hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = lay.attn_hyper_connection(hp)
                ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
                m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                rt, hg, sc_l = pl[L]
                if rt == "zero":
                    co = torch.zeros_like(mf)
                else:
                    co = eval_moe_hodge_mode(mf, rw_all[L], ch, rt, hg, temp=args.temp, cap=args.cap, scale=sc_l).to(engine.dtype)
                h_vars[vn] = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            del ch

        for vn in hodge_plans:
            hf = engine.final_mixer(h_vars[vn])[idx_ar, lp_t]
            lg = F.linear(hf.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float().cpu()
            res = _summarize_logits(lg)
            hodge_res[vn] = res
            print(
                f"  [{vn:<30}] ch={res['ch']:5.1f}% t1={res['t1']:5.1f}% "
                f"(D={res['ded_t1']:4.0f} CF={res['cf_t1']:4.0f} CS={res['cs_t1']:4.0f}) "
                f"p={res['p']:.3f} m={res['m']:+5.2f} TRIV={res['triv']:4.1f}% (p={res['triv_p']:.3f}) "
                f"col={res['col']:4.1f}% {res['dom']}",
                flush=True,
            )
        del h_vars, h_init
        torch.cuda.empty_cache()

    # 2B: ONE shared-dequant bucketed KV-cached loop for ALL 9 live Socratic variants x 5 prompts (~45s!)
    print(f"\n  Running shared-dequant LIVE Socratic dialogue ({len(socratic_vnames)} variants x 5 prompts, max_new={args.max_new_tokens})...", flush=True)
    t2s = time.time()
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
                pre_m: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
                buckets: Dict[Tuple[str, str, float], List[int]] = {}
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
                    buckets.setdefault(hodge_plans[st["vname"]][L], []).append(i_s)

                m_outs: List[Optional[torch.Tensor]] = [None] * len(active)
                for (rt, hg, sc_l), idxs in buckets.items():
                    lens = [pre_m[i][3] for i in idxs]
                    mf_cat = torch.cat([pre_m[i][0] for i in idxs], dim=0)
                    sh_cat = F.sigmoid(lay.mlp.shared_expert_gate(mf_cat)) * lay.mlp.shared_expert(mf_cat)
                    if rt == "zero":
                        co_cat = torch.zeros_like(mf_cat)
                    else:
                        co_cat = eval_moe_hodge_mode(mf_cat, rw_all[L], ch, rt, hg, temp=args.temp, cap=args.cap, scale=sc_l).to(engine.dtype)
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
                del ch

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
        hodge_res[vn]["socratic"] = soc_d
        mean_r4 = sum(v["rep4"] for v in soc_d.values()) / max(len(soc_d), 1)
        print(f"\n  >>> [{vn}] (ch={hodge_res[vn]['ch']:.1f}% t1={hodge_res[vn]['t1']:.1f}% TRIV={hodge_res[vn]['triv']:.1f}% mean_rep4={mean_r4:.3f}):", flush=True)
        for pn, _ in SOCRATIC_5_PROMPTS:
            rec = soc_d[pn]
            print(f"      [{pn:<12} rep={rec['rep4']:.3f}] {rec['text'].replace(chr(10), ' | ')[:160]}", flush=True)
    del streams
    torch.cuda.empty_cache()
    print(f"  [Test 2 done in {time.time()-t2:.1f}s (Socratic={time.time()-t2s:.1f}s)]", flush=True)

    # =========================================================================
    # TEST 3: END-TO-END COMPOSED JACOBIAN & MAGNUS LIE-ALGEBRA BOTTLENECK!
    # =========================================================================
    print("\n=== [TEST 3: END-TO-END COMPOSED JACOBIAN BOTTLENECK & MAGNUS LIE-ALGEBRA FOLDING (0 TOKENS!)] ===", flush=True)
    t3 = time.time()

    magnus_res: Dict[str, Any] = {}
    block_defs = [
        ("Blk_L00_03_4L", 0, 4),
        ("Blk_L04_07_4L", 4, 8),
        ("Blk_L08_11_4L", 8, 12),
        ("Blk_L12_15_4L", 12, 16),
        ("Blk_L16_19_4L", 16, 20),
        ("Blk_L20_23_4L", 20, 24),
        ("Blk_L00_07_8L", 0, 8),
        ("Blk_L08_15_8L", 8, 16),
        ("Blk_L16_23_8L", 16, 24),
        ("Blk_L00_24_25L", 0, 25),
        ("Blk_L25_39_15L", 25, 40),
        ("Blk_L00_39_40L", 0, 40),
    ]
    with torch.no_grad():
        for bname, L0, L1 in block_defs:
            Om1 = torch.zeros((D, D), dtype=torch.float64, device=dev)
            Om2_corr = torch.zeros((D, D), dtype=torch.float64, device=dev)
            As = [A_mean_per_layer[L].double().to(dev) for L in range(L0, L1)]
            P_prod = torch.eye(D, dtype=torch.float64, device=dev)
            for idx_a, A_l in enumerate(As):
                Om1.add_(A_l)
                for j_prev in range(idx_a):
                    Om2_corr.add_(0.5 * (A_l @ As[j_prev] - As[j_prev] @ A_l))
                J_l = J_mean_per_layer[L0 + idx_a].double().to(dev)
                P_prod = (torch.eye(D, dtype=torch.float64, device=dev) + J_l) @ P_prod
            Om2 = Om1 + Om2_corr
            assert float((Om2 + Om2.T).abs().max().item()) < 1e-7
            st1 = _svd_dict(torch.linalg.svdvals(Om1).float())
            st2 = _svd_dict(torch.linalg.svdvals(Om2).float())
            stp = _svd_dict(torch.linalg.svdvals(P_prod - torch.eye(D, dtype=torch.float64, device=dev)).float())
            comm_ratio = float(Om2_corr.norm().item()) / max(float(Om1.norm().item()), 1e-12)
            magnus_res[bname] = {
                "Om1_eff_r80_r90": [round(st1["eff_rank"], 1), st1["r80"], st1["r90"]],
                "Om2_eff_r80_r90": [round(st2["eff_rank"], 1), st2["r80"], st2["r90"]],
                "comm_to_Om1_ratio": round(comm_ratio, 4),
                "Prod_minus_I_eff_r80_r90": [round(stp["eff_rank"], 1), stp["r80"], stp["r90"]],
            }
            print(
                f"  [{bname:<16}] Om1_eff={magnus_res[bname]['Om1_eff_r80_r90']} | "
                f"Om2_eff={magnus_res[bname]['Om2_eff_r80_r90']} (comm/Om1={comm_ratio:.3f}) | "
                f"(Prod-I)_eff={magnus_res[bname]['Prod_minus_I_eff_r80_r90']}",
                flush=True,
            )
            del As, Om1, Om2, Om2_corr, P_prod

    # 3B: Exact FULL-40L End-to-End Composed Autograd Jacobian J_e2e = d(h_final[t]) / d(h_L[t])
    # Uses RMS-matched Smooth Oracle (`scales_0tok["smooth_base"]`) + batched B=8 VJP passes (`retain_graph=False`)!
    K_probe = int(args.e2e_probes)
    print(f"  Running exact full-40L end-to-end composed VJP (K={K_probe} orthonormal probes, batched B=8, 0 tokens)...", flush=True)
    gen_q = torch.Generator(device=dev).manual_seed(3030)
    Q_probe, _ = torch.linalg.qr(torch.randn((D, K_probe), generator=gen_q, device=dev))
    e_one = e_0tok[:1].clone().detach()
    pos_probe = 20

    def _eval_smooth_moe_diff(moe_mod: Any, xf_in: torch.Tensor, rw_l: torch.Tensor, sc_l: float) -> torch.Tensor:
        N_, D_ = xf_in.shape
        E_ = int(moe_mod.num_experts)
        xf = xf_in.float()
        p_m = F.softmax(F.linear(xf, rw_l) / float(args.temp), dim=-1)
        acc = torch.zeros((N_, D_), dtype=torch.float32, device=dev)
        gpu_mod = moe_mod._to_gpu_mod() if hasattr(moe_mod, "_to_gpu_mod") else moe_mod
        for e0 in range(0, E_, 64):
            e1 = min(e0 + 64, E_)
            be = e1 - e0
            with torch.no_grad():
                e_ids = torch.arange(e0, e1, device=dev)
                gu = gpu_mod._dequant_subset(gpu_mod.gu_packed, gpu_mod.gu_scales, e_ids, torch.bfloat16)
                dn = gpu_mod._dequant_subset(gpu_mod.dn_packed, gpu_mod.dn_scales, e_ids, torch.bfloat16)
                gw, uw = gu.chunk(2, dim=1)
                C_ = int(gw.shape[1])
                gf = gw.reshape(be * C_, D_).contiguous()
                uf = uw.reshape(be * C_, D_).contiguous()
                dnt = dn.transpose(1, 2).contiguous()
                del gu, dn, gw, uw
            xb = xf_in.to(torch.bfloat16)
            ga = F.linear(xb, gf).float().view(N_, be, C_)
            ua = F.linear(xb, uf).float().view(N_, be, C_)
            act = mirror_silu(ga, cap=args.cap) * ua * p_m[:, e0:e1].unsqueeze(-1)
            acc = acc + torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), dnt).float().sum(dim=0)
            del gf, uf, dnt, ga, ua, act
        return acc * float(sc_l)

    ckpts = [0, 10, 20, 25, 30]
    G_e2e: Dict[int, torch.Tensor] = {c: torch.empty((K_probe, D), dtype=torch.float32, device=dev) for c in ckpts}
    vjp_bs = 8
    with torch.enable_grad():
        for k0 in range(0, K_probe, vjp_bs):
            k1 = min(k0 + vjp_bs, K_probe)
            bk = k1 - k0
            e_rep = e_one.expand(bk, -1, -1).contiguous()
            d_ids_b = torch.zeros((bk, 32), dtype=torch.long, device=dev)
            d_am_b = torch.ones((bk, 32), dtype=torch.long, device=dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(d_ids_b, d_am_b, cache=None)
            h_cur = e_rep.repeat(1, 1, HC).detach()
            inj_deltas: Dict[int, torch.Tensor] = {}
            for L in range(R_layers):
                lay = engine.layers[L]
                if L in ckpts:
                    dl = torch.zeros((bk, 32, D), dtype=engine.dtype, device=dev, requires_grad=True)
                    inj_deltas[L] = dl
                    h_in_L = h_cur + dl.repeat(1, 1, HC) / float(HC)
                else:
                    h_in_L = h_cur
                sc_L = scales_0tok["smooth_base"][L]

                def _step_fn(hx_, _L=L, _lay=lay, _er=e_rep, _pe=pe_b, _idx=idx_b, _cv=conv_b, _bk=bk, _sc=sc_L):
                    if _L == 1 and engine.ple_absorber is not None:
                        hx_ = hx_ + apply_ple_continuous(engine.ple_absorber, _er, hx_).to(engine.dtype)
                    a_in, ha, ai = _lay.attn_hyper_connection(hx_)
                    ao = _lay.linear_attn(a_in, cache=None, attention_mask=_cv) if _lay.layer_type == "linear_attention" else _lay.self_attn(a_in, _pe, attention_mask=_idx, cache=None)[0]
                    m_in, hm, mi = _lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(_lay.mlp.shared_expert_gate(mf)) * _lay.mlp.shared_expert(mf)
                    co = _eval_smooth_moe_diff(engine.moe_nf4[_L], mf, rw_all[_L], _sc).to(engine.dtype)
                    return hm + ((co + sh_o).view(_bk, 32, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

                h_cur = grad_checkpoint(_step_fn, h_in_L, use_reentrant=False)

            h_fin_pos = engine.final_mixer(h_cur)[:, pos_probe].float()
            delta_list = [inj_deltas[c] for c in ckpts]
            obj = (h_fin_pos * Q_probe[:, k0:k1].T).sum()
            grads = torch.autograd.grad(obj, delta_list, retain_graph=False, create_graph=False)
            for ci, cL in enumerate(ckpts):
                G_e2e[cL][k0:k1] = grads[ci][:, pos_probe].detach().float()
            del h_cur, h_fin_pos, inj_deltas, delta_list, grads, obj, e_rep
        torch.cuda.empty_cache()

    e2e_composed_res: Dict[str, Any] = {}
    with torch.no_grad():
        for cL in ckpts:
            sv = torch.linalg.svdvals(G_e2e[cL].double()).float()
            st = _svd_dict(sv)
            top10_frac = float((sv[:10].pow(2).sum() / sv.pow(2).sum().clamp_min(1e-12)).item())
            top1_frac = float((sv[:1].pow(2).sum() / sv.pow(2).sum().clamp_min(1e-12)).item())
            J_proj = G_e2e[cL].double() @ Q_probe.double()
            A_proj = 0.5 * (J_proj - J_proj.T)
            proj_skew_en = float(A_proj.pow(2).sum().item()) / max(float(J_proj.pow(2).sum().item()), 1e-24)
            e2e_composed_res[f"L{cL:02d}_to_L39"] = {
                "K_probes": K_probe,
                "eff_rank_in_K": round(st["eff_rank"], 2),
                "r50_r80_r90": [st["r50"], st["r80"], st["r90"]],
                "top1_energy_frac": round(top1_frac, 4),
                "top10_energy_frac": round(top10_frac, 4),
                "proj_skew_energy_frac": round(proj_skew_en, 4),
                "sv_top8": [round(float(x), 3) for x in sv[:8].tolist()],
            }
            print(
                f"  [E2E Composed L{cL:02d}->L39] eff_rank(K={K_probe})={st['eff_rank']:5.2f} "
                f"r50/80/90={[st['r50'], st['r80'], st['r90']]} | top1={top1_frac:.3f} top10={top10_frac:.3f} | "
                f"proj_skew={proj_skew_en:.3f}",
                flush=True,
            )
    print(f"  [Test 3 done in {time.time()-t3:.1f}s]", flush=True)

    # =========================================================================
    # TEST 4: PURE-WEIGHT (0-TOKEN) ROTATIONAL PURITY VS RANDOM-50% CONTROL!
    # (ONE shared-dequant pass for ALL 23 variants on BOTH Smooth_RMS & Top-8!)
    # =========================================================================
    print("\n=== [TEST 4: PURE-WEIGHT (0-TOKEN) ROTATIONAL PURITY SEPARATION VS RANDOM-50% CONTROL] ===", flush=True)
    t4 = time.time()

    def _make_expert_masks(scores_list: List[torch.Tensor], keep_k: int, top: bool = True) -> List[torch.Tensor]:
        out_m = []
        for s in scores_list:
            idx = torch.topk(s if top else -s, keep_k).indices
            m = torch.zeros(256, dtype=torch.bool)
            m[idx] = True
            out_m.append(m)
        return out_m

    def _make_neuron_masks(scores_list: List[torch.Tensor], keep_frac: float, top: bool = True) -> List[torch.Tensor]:
        out_m = []
        k_n = int(round(512 * keep_frac))
        for s in scores_list:
            sf = s.float()
            idx = torch.topk(sf if top else -sf, k_n, dim=-1).indices
            m = torch.zeros_like(sf, dtype=torch.bool)
            m.scatter_(-1, idx, True)
            out_m.append(m)
        return out_m

    # Variant specs: name -> (routing, emasks, nmasks, scale_mult)
    rot_specs: Dict[str, Tuple[str, Optional[List[torch.Tensor]], Optional[List[torch.Tensor]], float]] = {}
    for ax in ("R1_BivectorSin_DU", "R2_ExpertSkewFrac", "R3_ExpertSkewNorm", "R4_BivectorSin_DUG", "R5_Random_Ctrl"):
        rot_specs[f"SM_E128_TOP_{ax}"] = ("soft", _make_expert_masks(exp_scores_rot[ax], 128, True), None, 1.0)
        rot_specs[f"T8_E128_TOP_{ax}"] = ("top8", _make_expert_masks(exp_scores_rot[ax], 128, True), None, 1.0)
        if ax != "R5_Random_Ctrl":
            rot_specs[f"SM_E128_BOT_{ax}"] = ("soft", _make_expert_masks(exp_scores_rot[ax], 128, False), None, 1.0)
            rot_specs[f"T8_E128_BOT_{ax}"] = ("top8", _make_expert_masks(exp_scores_rot[ax], 128, False), None, 1.0)
    for ax in ("R1_BivectorSin_DU", "R4_BivectorSin_DUG", "R5_Random_Ctrl"):
        # For 50% neuron mask, multiply by 2.0 to preserve expected output norm!
        rot_specs[f"SM_N50_TOP_{ax}"] = ("soft", None, _make_neuron_masks(neu_scores_rot[ax], 0.50, True), 2.0)
        if ax != "R5_Random_Ctrl":
            rot_specs[f"SM_N50_BOT_{ax}"] = ("soft", None, _make_neuron_masks(neu_scores_rot[ax], 0.50, False), 2.0)

    rot_sep_res: Dict[str, Any] = {}
    with torch.no_grad():
        h_init = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        h_vars = {vn: h_init.clone() for vn in rot_specs}
        for L in range(R_layers):
            lay = engine.layers[L]
            ch = dequant_chunks_any(engine.moe_nf4[L], dev)
            sc_sm_l = scales_0tok["smooth_base"][L]
            for vn, (rt, ems, nms, smult) in rot_specs.items():
                hp = h_vars[vn]
                if L == 1 and engine.ple_absorber is not None:
                    hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = lay.attn_hyper_connection(hp)
                ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
                m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                em = ems[L].to(dev) if ems is not None else None
                nm = nms[L].to(dev) if nms is not None else None
                sc_eff = (sc_sm_l if rt == "soft" else 1.0) * smult
                co = eval_moe_hodge_mode(mf, rw_all[L], ch, rt, "base", temp=args.temp, cap=args.cap, scale=sc_eff, expert_mask=em, neuron_mask=nm).to(engine.dtype)
                h_vars[vn] = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            del ch

        for vn in rot_specs:
            hf = engine.final_mixer(h_vars[vn])[idx_ar, lp_t]
            lg = F.linear(hf.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float().cpu()
            res = _summarize_logits(lg)
            rot_sep_res[vn] = res
            print(
                f"  [{vn:<30}] ch={res['ch']:5.1f}% t1={res['t1']:5.1f}% "
                f"(D={res['ded_t1']:4.0f} CF={res['cf_t1']:4.0f} CS={res['cs_t1']:4.0f}) "
                f"p={res['p']:.3f} m={res['m']:+5.2f} TRIV={res['triv']:4.1f}% (p={res['triv_p']:.3f}) "
                f"col={res['col']:4.1f}% {res['dom']}",
                flush=True,
            )
        del h_vars, h_init
        torch.cuda.empty_cache()
    print(f"  [Test 4 done in {time.time()-t4:.1f}s]", flush=True)

    # Save exact JSON report
    out_json = out_dir / "phase1_lie_hodge_xray.json"
    _atomic_json_save(
        {
            "phase": "phase1_lie_hodge_xray_v2_rms_matched",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "config": {"temp": args.temp, "cap": args.cap, "e2e_probes": K_probe, "max_new_tokens": args.max_new_tokens},
            "scales_0tok_mean": {k: round(sum(v) / R_layers, 4) for k, v in scales_0tok.items()},
            "scales_0tok_per_layer": {k: [round(x, 4) for x in v] for k, v in scales_0tok.items()},
            "test1_spectral_gradient_40L": layer_spectral_grad,
            "test2_helmholtz_hodge_live": hodge_res,
            "test3a_magnus_blocks": magnus_res,
            "test3b_e2e_composed_jacobian": e2e_composed_res,
            "test4_rotational_purity_separation": rot_sep_res,
        },
        out_json,
    )
    print(f"\n[DONE] phase1_lie_hodge_xray COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
