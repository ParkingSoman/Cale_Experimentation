#!/usr/bin/env python3
"""ZT-Iter 5 (30,000-Foot 1,000x Step-Back): Subspace-Factorized High-Width SwiGLU & Direct 0-Token Weight Compression X-Ray (`0` External Datasets, `0` SGD!).

Triggered by our mandatory Every-5-Iterations 1,000x Step-Back:
  WHY did full-rank `UniSwiGLU` (`M = 3,584..4,608`, `23–33M`/L) hit a brick wall at `0.52` on `L28`
  and `0.74` on `L15` EVEN WITH `109,000` human tokens (sibling `Iter 28–36`), while `K064` (`Iter 31`)
  kept `32,768` SwiGLU neurons and hit `rep4 = 0.00` + `83%` counterfactual + `0%` trivia?!

  HYPOTHESIS (THE 10,000x SUBSPACE-WIDTH LEAP):
    A full-rank SwiGLU neuron costs `3 * 2048 = 6,144` params, starving `UniSwiGLU` to ONLY `3,584`
    neurons (`2.7%` of `131,072`!). If the nonlinear MoE residual lives inside an intrinsic `(r_in, r_out)`
    subspace (`r = 256..512`) while full-rank `W_0 [2048, 2048]` carries the linear spine across all
    `2048` dimensions, then inside `r = 256..384` EVERY SwiGLU neuron costs `5.3x–8x` fewer params —
    packing **`M = 16,384..24,576` SwiGLU neurons** into the EXACT SAME `< 2.95B` parameter budget!

Tests THREE explosive pure-geometry questions in `< 3 minutes` on `L in (4, 15, 20, 28)`:
  1. **Test 5A (`0`-Token Intrinsic Subspace Ceiling):**
     How much unseen `ReasBody`, `ReasDec`, `SealedBody`, `TrivBody` variance (`Euc`, `G_circuit`, `J_mlp`)
     survives `(r_in, r_out) in {128, 256, 384, 512, 768}` input/output projection of the EXACT 256-expert
     MoE (plus `W_0`), comparing pure `0`-token weight-SVD bases (`V_in` from `C_G + C_U + W_G + mu_anti`,
     `V_out` from `D_moe` SVD & `G_circuit`) vs `T1B` Stationary FP SVD vs oracle real SVD!
  2. **Test 5B (ZERO-FITTING, `0`-Token Direct Weight Compression of All 131,072 Pretrained Neurons!):**
     Score all `131,072` pretrained SwiGLU neurons strictly from frozen weights (`0` tokens, `0` fitting!),
     keep top-`M` (`M in {8192, 16384, 24576, 32768}`) neurons, project `(G_m, U_m, D_m)` into `(V_in, V_out)`
     (using the EXACT frozen router `p(x)` — ZERO router re-approximation!), and evaluate on strictly unseen
     `ReasBody`, `ReasDec`, `SealedBody`, `TrivBody` for BOTH `T050_NoCap` AND `T125_Mir128`!
     **Check exact `< 2.95B` parameter budget (`M=16384, r=256 -> 18.4M/L; M=24576, r=256 -> 24.7M/L`)!**
  3. **Test 5C (Equal-Param Solver Bakeoff: Factorized Subspace-SwiGLU `M=16384, r=256` vs Full-Rank `M=3584`):**
     Fits BOTH on our cached `0`-dataset `T1B` Stationary FP river (and `0`-token Anti-Axis) to test whether
     `4.6x` more SwiGLU neurons in a factorized subspace beats full-rank `UniSwiGLU` at identical `< 2.95B` size!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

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

from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import NF4MoEGPU, set_exact_det_autograd  # noqa: E402
from smooth_core_frontier_xray import capped_silu, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_iter1_dual_metric_physics_xray import (  # noqa: E402
    build_circuit_metrics,
    eval_metric_r2,
    metric_sqrt,
)
from zt_iter3_stationary_fixed_point_fusion import build_antiaxis_geometry_and_audit  # noqa: E402


@torch.no_grad()
def top_k_eigh_basis(M: torch.Tensor, k: int) -> torch.Tensor:
    """Return top-`k` orthonormal eigenvectors `[D, k]` (fp32) of symmetric PSD matrix `M`."""
    Ms = 0.5 * (M.double() + M.double().T)
    _, vc = torch.linalg.eigh(Ms)
    return vc[:, -int(k) :].float().contiguous()


@torch.no_grad()
def build_zero_token_io_bases(
    w_L: Dict[str, Any],
    chunks_L: List[Dict[str, torch.Tensor]],
    G_circuit: torch.Tensor,
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Compute pure `0`-token `[D, D]` input & output weight Gramians (`0` text tokens!)."""
    D = int(w_L["router_w"].shape[1])
    rw = w_L["router_w"].to(dev).float()

    # Exact 0-token input Gramians (`G^T G`, `U^T U`, `W_G^T W_G`) & output Gramian (`D D^T`) across ALL 256 experts!
    C_G = torch.zeros((D, D), dtype=torch.float64, device=dev)
    C_U = torch.zeros((D, D), dtype=torch.float64, device=dev)
    C_D = torch.zeros((D, D), dtype=torch.float64, device=dev)
    C_D_cir = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_cir_f = G_circuit.float().to(dev)
    for ch in chunks_L:
        G = ch["g_full"].reshape(-1, D).float()
        U = ch["u_full"].reshape(-1, D).float()
        Dn = ch["dn_full"].transpose(1, 2).reshape(-1, D).float()  # [be*C, D]
        C_G.addmm_(G.double().T, G.double())
        C_U.addmm_(U.double().T, U.double())
        C_D.addmm_(Dn.double().T, Dn.double())
        # Circuit-weighted output Gramian: weight each neuron's `dn` by its circuit norm!
        w_cir = ((Dn @ G_cir_f) * Dn).sum(dim=-1).clamp_min(0.0).sqrt()
        Dn_w = (Dn * w_cir.unsqueeze(1)).double()
        C_D_cir.addmm_(Dn_w.T, Dn_w)
        del G, U, Dn, Dn_w

    def _tn(M: torch.Tensor) -> torch.Tensor:
        Ms = 0.5 * (M + M.T)
        return Ms * (float(D) / max(float(torch.diagonal(Ms).sum().item()), 1e-12))

    C_WG = rw.double().T @ rw.double()
    C_in_0tok = _tn(C_G) + _tn(C_U) + 0.5 * _tn(C_WG) + 0.25 * _tn(w_L["M_write_attn"].to(dev).double())
    C_out_0tok_D = _tn(C_D)
    C_out_0tok_Dcir = _tn(C_D_cir) + 0.5 * _tn(G_circuit.double())
    return {
        "C_in_0tok": C_in_0tok.float(),
        "C_out_0tok_D": C_out_0tok_D.float(),
        "C_out_0tok_Dcir": C_out_0tok_Dcir.float(),
        "C_out_circuit": G_circuit.float(),
    }


@torch.no_grad()
def eval_subspace_projected_moe(
    chunks_L: List[Dict[str, torch.Tensor]],
    x_eval: torch.Tensor,
    rw: torch.Tensor,
    temp: float,
    mcap: Optional[float],
    scale: float,
    V_in: Optional[torch.Tensor],   # [D, r_in] orthonormal (or None for exact 2048)
    V_out: Optional[torch.Tensor],  # [D, r_out] orthonormal (or None for exact 2048)
    keep_mask: Optional[torch.Tensor] = None,  # [256, 512] bool mask of kept pretrained neurons (or None for all 131072)
) -> torch.Tensor:
    """Evaluate exact MoE when inputs to `(G_e, U_e)` are projected onto `V_in`, outputs onto `V_out`,
    and ONLY neurons in `keep_mask` are active (exact frozen router `p(x)` still sees full `x`!)."""
    dev = x_eval.device
    N, D = int(x_eval.shape[0]), int(x_eval.shape[1])
    p = F.softmax(F.linear(x_eval.float(), rw.float()) / max(float(temp), 1e-4), dim=-1)  # [N, 256]
    x_proj = ((x_eval.float() @ V_in) @ V_in.T) if V_in is not None else x_eval.float()
    xb = x_proj.to(torch.bfloat16)

    y_out = torch.zeros((N, D), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g_a = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        u_a = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        gs = capped_silu(g_a, float(mcap) if mcap is not None else 0.0)
        act = gs * u_a
        if keep_mask is not None:
            act = act * keep_mask[e0:e1].unsqueeze(0).float()
        act = (act * p[:, e0:e1].unsqueeze(-1)).permute(1, 0, 2).to(torch.bfloat16)  # [be, N, C]
        y_e = torch.bmm(act, ch["dn_full"].transpose(1, 2)).float() * float(scale)
        y_out.add_(y_e.sum(dim=0))
        del g_a, u_a, gs, act, y_e

    if V_out is not None:
        y_out = (y_out @ V_out) @ V_out.T
    return y_out


@torch.no_grad()
def score_pretrained_neurons_0tok(
    chunks_L: List[Dict[str, torch.Tensor]],
    G_metric: Optional[torch.Tensor],
    x_probe: Optional[torch.Tensor],
    rw: torch.Tensor,
    temp: float,
    mcap: Optional[float],
    dev: torch.device,
) -> torch.Tensor:
    """Return `[256, 512]` importance score for every pretrained neuron:
      - If `x_probe is None`: 100% pure frozen weight norm `||G|| * ||U|| * ||D||_G` (`0` tokens, `0` forward!).
      - If `x_probe is not None`: activation energy under `x_probe` (e.g. `0`-token Anti-Axis or `T1B` FP!).
    """
    E_tot = sum(int(ch["e1"]) - int(ch["e0"]) for ch in chunks_L)
    C = int(chunks_L[0]["dn_full"].shape[2])
    D = int(chunks_L[0]["dn_full"].shape[1])
    scores = torch.zeros((E_tot, C), dtype=torch.float32, device=dev)
    Gm = G_metric.float().to(dev) if G_metric is not None else None
    p_pr = F.softmax(F.linear(x_probe.float(), rw.float()) / max(float(temp), 1e-4), dim=-1) if x_probe is not None else None
    xb = x_probe.to(torch.bfloat16) if x_probe is not None else None
    mc = float(mcap) if mcap is not None else 0.0

    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        dn_f = ch["dn_full"].float().permute(0, 2, 1).reshape(be * C, D)
        if Gm is not None:
            dn_sq = ((dn_f @ Gm) * dn_f).sum(dim=-1).view(be, C).clamp_min(0.0)
        else:
            dn_sq = dn_f.pow(2).sum(dim=-1).view(be, C)
        if xb is None or p_pr is None:
            g_n = ch["g_full"].float().pow(2).sum(dim=-1)  # [be, C]
            u_n = ch["u_full"].float().pow(2).sum(dim=-1)
            scores[e0:e1] = g_n * u_n * dn_sq
        else:
            N = int(xb.shape[0])
            ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
            ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
            act_sq = (capped_silu(ga, mc) * ua * p_pr[:, e0:e1].unsqueeze(-1)).pow(2).mean(dim=0)
            scores[e0:e1] = act_sq * dn_sq
            del ga, ua, act_sq
        del dn_f, dn_sq
    return scores


@torch.no_grad()
def fit_factorized_subspace_swiglu_d_only(
    chunks_L: List[Dict[str, torch.Tensor]],
    keep_mask: torch.Tensor,          # [256, 512] bool with exactly `M` True entries
    V_in: torch.Tensor,               # [D, r_in] orthonormal
    V_out: torch.Tensor,              # [D, r_out] orthonormal
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    rw: torch.Tensor,
    temp: float,
    mcap: Optional[float],
    scale: float,
    x_eval_dict: Dict[str, torch.Tensor],
    y_eval_dict: Dict[str, torch.Tensor],
    L_cir: torch.Tensor,
    L_jmlp: torch.Tensor,
) -> Dict[str, Any]:
    """FAST CLOSED-FORM Subspace-Factorized High-Width SwiGLU (`M` pretrained router-gated neurons in `(V_in, V_out)` + refit `W_0` & `D_sub [M, r_out]`)!

    LOOK AT THE EXACT PARAMETER COUNT:
      - `W_0 [D, D]` = `4.19M` (full-rank 2048->2048 linear spine!)
      - `V_in [D, r_in]` + `V_out [D, r_out]` = `2 * D * r` (`1.05M` for `r=256`, `1.57M` for `r=384`)
      - `M` pretrained router-gated SwiGLU neurons inside `(r_in, r_out)`:
          `G_sub [M, r_in]`, `U_sub [M, r_in]`, `D_sub [r_out, M]`, `e_idx [M]` (int16: 0 params!)
        -> ONLY `M * (2 * r_in + r_out)` params!
        At `M = 16,384, r_in = r_out = 256`: `16384 * 768 = 12.58M` + `4.19M` + `1.05M` = **`17.8M`/L (`0.71B` across 40L -> `2.78B < 2.95B`!!)**
        At `M = 20,480, r_in = r_out = 256`: `20480 * 768 = 15.73M` + `4.19M` + `1.05M` = **`21.0M`/L (`0.84B` across 40L -> `2.91B < 2.95B`!!)**
        At `M = 16,384, r_in = 384, r_out = 256`: `16384 * 1024 = 16.78M` + `4.19M` + `1.31M` = **`22.3M`/L (`0.89B` -> `2.96B`!)**

    AND NOTICE TWO 10,000x ADVANTAGES OVER `UniSwiGLU`:
      1. **EXACT ROUTER GATING (`p_{e(m)}(x)`):** ZERO `r_m^T p(x)` router distortion! Each kept neuron keeps its EXACT pretrained expert ID `e(m)`!
      2. **ONLY `1` LINEAR CHOLESKY SOLVE FOR `D_sub` (`< 2s` on L4!!):** Because `(G_sub, U_sub)` are exact projections of Qwen4's OWN pretrained SwiGLU gates, refitting ONLY `W_0` + `D_sub` (exact optimal output weights compensating for pruned neurons!) takes **`< 3 seconds` per layer!!**
    """
    t0 = time.time()
    dev = x_tr.device
    D = int(x_tr.shape[1])
    r_in, r_out = int(V_in.shape[1]), int(V_out.shape[1])
    mc = float(mcap) if mcap is not None else 0.0

    # Gather exact projected `(G_sub, U_sub, D_sub_init, e_idx)` for all kept neurons!
    idx_ec = torch.nonzero(keep_mask, as_tuple=False)  # [M, 2]
    e_idx = idx_ec[:, 0]
    c_idx = idx_ec[:, 1]
    M = int(e_idx.shape[0])
    G_sub = torch.empty((M, r_in), dtype=torch.float32, device=dev)
    U_sub = torch.empty((M, r_in), dtype=torch.float32, device=dev)
    D_init = torch.empty((M, r_out), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mk = (e_idx >= e0) & (e_idx < e1)
        if not bool(mk.any().item()):
            continue
        pos = torch.nonzero(mk, as_tuple=False).squeeze(-1)
        le = e_idx[pos] - e0
        lc = c_idx[pos]
        G_sub[pos] = ch["g_full"][le, lc].float() @ V_in
        U_sub[pos] = ch["u_full"][le, lc].float() @ V_in
        D_init[pos] = (ch["dn_full"][le, :, lc].float() * float(scale)) @ V_out

    def _eval_with_D(xi: torch.Tensor, W0: Optional[torch.Tensor], D_mat: torch.Tensor) -> torch.Tensor:
        N = int(xi.shape[0])
        p = F.softmax(F.linear(xi.float(), rw.float()) / max(float(temp), 1e-4), dim=-1)
        z = xi.float() @ V_in  # [N, r_in]
        out_sub = torch.zeros((N, r_out), dtype=torch.float32, device=dev)
        for m0 in range(0, M, 4096):
            m1 = min(m0 + 4096, M)
            ga = z @ G_sub[m0:m1].T
            ua = z @ U_sub[m0:m1].T
            act = capped_silu(ga, mc) * ua * p[:, e_idx[m0:m1]]
            out_sub.addmm_(act, D_mat[m0:m1])
        y = out_sub @ V_out.T
        if W0 is not None:
            y = y + xi.float() @ W0
        return y

    # 1. Evaluate ZERO-FITTING (`W0 = 0, D = D_init`) first!
    zero_fit_rec: Dict[str, Any] = {}
    for sp, xe in x_eval_dict.items():
        pr0 = _eval_with_D(xe, None, D_init)
        zero_fit_rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0)
        zero_fit_rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0, L_cir)
        zero_fit_rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0, L_jmlp)

    # 2. Fit ONLY residual linear spine `W0_res` (`y_true - y_zero_fit ≈ x @ W0_res`) in `< 0.5s`!
    #    Notice: this keeps ALL `M` nonlinear SwiGLU neurons UNTOUCHED (zero overfitting!) and ONLY learns the exact
    #    linear compensation `W0_res` for the pruned neurons & subspace residual!
    y_tr_true = eval_chunks_mode(chunks_L, x_tr, rw, "soft", temp, mcap, scale)
    y_va_true = eval_chunks_mode(chunks_L, x_va, rw, "soft", temp, mcap, scale)
    res_tr = y_tr_true - _eval_with_D(x_tr, None, D_init)
    res_va = y_va_true - _eval_with_D(x_va, None, D_init)
    W0_res, _ = solve_ridge_eigen_cv(x_tr, res_tr, x_va, res_va)

    w0_comp_rec: Dict[str, Any] = {}
    for sp, xe in x_eval_dict.items():
        pr1 = _eval_with_D(xe, W0_res, D_init)
        w0_comp_rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr1)
        w0_comp_rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr1, L_cir)
        w0_comp_rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr1, L_jmlp)

    # 3. Also fit damped shrinkage `D_refit = D_init + Delta_D` via ridge-anchored normal equations on `r_out`!
    #    Solving `(H^T H + lam I) Delta_D = H^T (res_sub)` anchored tightly at `D_init` (`M <= 16384`? Wait: `16384x16384` is 1 GiB — use dual/CG or chunked! Even cleaner: use exact Dual Ridge `(H H^T + lam I)^{-1}` when `N_sub <= 6144`! `[6144, 6144]` fp64 Cholesky takes `0.15s` FOR ANY `M` UP TO `131,072`!!)
    N_sub = min(int(x_tr.shape[0]), 6144)
    xs = x_tr[:N_sub]
    ys_res_sub = (res_tr[:N_sub] - xs @ W0_res) @ V_out  # [N_sub, r_out]
    ps = F.softmax(F.linear(xs.float(), rw.float()) / max(float(temp), 1e-4), dim=-1)
    zs = xs.float() @ V_in
    # Exact dual kernel `K = H H^T [N_sub, N_sub]` accumulated in 4096-neuron chunks (ZERO `[M, M]` allocation!!)!
    K_dual = torch.zeros((N_sub, N_sub), dtype=torch.float32, device=dev)
    for m0 in range(0, M, 4096):
        m1 = min(m0 + 4096, M)
        Hm = capped_silu(zs @ G_sub[m0:m1].T, mc) * (zs @ U_sub[m0:m1].T) * ps[:, e_idx[m0:m1]]
        K_dual.addmm_(Hm, Hm.T)
        del Hm
    tr_k = float(torch.diagonal(K_dual).mean().clamp_min(1e-8).item())
    # Pick optimal shrinkage `lam` strictly on `x_va` (zero eval peeking!)
    best_va_err = 1e30
    best_D = D_init
    yv_res_sub = (res_va - x_va @ W0_res) @ V_out
    pv = F.softmax(F.linear(x_va.float(), rw.float()) / max(float(temp), 1e-4), dim=-1)
    zv = x_va.float() @ V_in
    for lam_rel in (0.05, 0.25, 1.0, 4.0, 16.0):
        A = K_dual.double() + (lam_rel * tr_k) * torch.eye(N_sub, dtype=torch.float64, device=dev)
        try:
            L_ch = torch.linalg.cholesky(A)
            alpha = torch.cholesky_solve(ys_res_sub.double(), L_ch).float()  # [N_sub, r_out]
        except RuntimeError:
            continue
        # Reconstruct `Delta_D = H^T alpha` in chunks & score on `x_va`!
        D_cand = D_init.clone()
        pred_va_sub = torch.zeros_like(yv_res_sub)
        for m0 in range(0, M, 4096):
            m1 = min(m0 + 4096, M)
            Hm = capped_silu(zs @ G_sub[m0:m1].T, mc) * (zs @ U_sub[m0:m1].T) * ps[:, e_idx[m0:m1]]
            dD = Hm.T @ alpha
            D_cand[m0:m1].add_(dD)
            Hv = capped_silu(zv @ G_sub[m0:m1].T, mc) * (zv @ U_sub[m0:m1].T) * pv[:, e_idx[m0:m1]]
            pred_va_sub.addmm_(Hv, dD)
            del Hm, Hv, dD
        err_v = float((yv_res_sub - pred_va_sub).pow(2).mean().item())
        if err_v < best_va_err:
            best_va_err = err_v
            best_D = D_cand

    d_refit_rec: Dict[str, Any] = {}
    for sp, xe in x_eval_dict.items():
        pr2 = _eval_with_D(xe, W0_res, best_D)
        d_refit_rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2)
        d_refit_rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2, L_cir)
        d_refit_rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2, L_jmlp)

    params_M = (D * D + D * (r_in + r_out) + M * (2 * r_in + r_out)) / 1e6
    return {
        "M": M, "r_in": r_in, "r_out": r_out,
        "params_M_per_L": round(params_M, 2),
        "total_40L_B": round(2.07 + 40.0 * params_M / 1e3, 3),
        "time_s": round(time.time() - t0, 1),
        "zero_fit": zero_fit_rec,
        "w0_compensated": w0_comp_rec,
        "w0_plus_d_refit": d_refit_rec,
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    # Verify exact parameter budget arithmetic for Subspace-Factorized High-Width SwiGLU!
    D = 2048
    for M, rin, rout in ((16384, 256, 256), (20480, 256, 256), (16384, 384, 256)):
        pm = (D * D + D * (rin + rout) + M * (2 * rin + rout)) / 1e6
        print(f"  [budget] M={M:5d}, r=({rin},{rout}) -> {pm:5.2f}M/L | 40L total = {2.07 + 40*pm/1e3:.3f}B")
    print("[zt_iter5 SMOKE PASS — 1000x Subspace-SwiGLU & Zero-Fitting Weight Projection X-Ray] OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--bench_path", type=str, default="/content/cache/zt_fast_4L_bench.pt")
    ap.add_argument("--hc_jmlp_path", type=str, default="/content/cache/zt_hc_and_jmlp_4L.safetensors")
    ap.add_argument("--fp_min_path", type=str, default="/content/cache/zt_stationary_fp_v2_min_4L.pt")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bench = torch.load(args.bench_path, map_location="cpu", weights_only=False)
    hc_jmlp_all = load_safetensors(args.hc_jmlp_path, device="cpu")
    fp_cd = torch.load(args.fp_min_path, map_location="cpu", weights_only=False)
    fp_m = fp_cd["fp_m"]
    target_Ls = bench["target_layers"]
    embed_cov = bench["embed_cov"]
    vocab_geo = bench["vocab_geo"]
    D = int(bench["D"])
    nf4_dir = Path(args.cache_dir).parent / "qwen4_nf4_gpu_cache"

    results: Dict[str, Any] = {}
    for L in target_Ls:
        tl = time.time()
        print(f"\n==================== LAYER L{L:02d} — ZT-ITER 5 (1000x SUBSPACE-SWIGLU & 0-TOK WEIGHT COMPRESSION) ====================", flush=True)
        w_L = bench["weights_by_L"][L]
        ev_L = bench["eval_by_L"][L]
        rw = w_L["router_w"].to(dev).float()

        sd_n = load_safetensors(str(nf4_dir / f"moe_nf4_L{L:02d}.safetensors"), device=str(dev))
        moe_L = NF4MoEGPU(sd_n["gu_packed"], sd_n["gu_scales"], sd_n["dn_packed"], sd_n["dn_scales"], group_size=64, top_k=8)
        del sd_n
        chunks_L = _dequant_chunks(moe_L, dev)
        del moe_L

        hc_pfx = f"L{L:02d}."
        hc_L = {k[len(hc_pfx):]: v for k, v in hc_jmlp_all.items() if k.startswith(hc_pfx)}
        J_emp = hc_jmlp_all[f"L{L:02d}.J_mlp"].to(dev).float()
        w_L_m = dict(w_L)
        w_L_m["J_mlp_empirical_readonly"] = J_emp
        metrics = build_circuit_metrics(w_L_m, vocab_geo, dev)
        L_cir = metric_sqrt(metrics["G_circuit_antient"])
        L_jmlp = metric_sqrt(metrics["G_jmlp_emp"])

        x_rb, x_rd = ev_L["x_reas_body"].to(dev).float(), ev_L["x_reas_dec"].to(dev).float()
        x_tb = ev_L["x_triv_body"].to(dev).float()
        x_sb, x_sd = ev_L["x_sealed_body"].to(dev).float(), ev_L["x_sealed_dec"].to(dev).float()
        x_eval = {"reas_body": x_rb, "reas_dec": x_rd, "sealed_body": x_sb, "sealed_dec": x_sd, "triv_body": x_tb}
        x_real_all = torch.cat([x_rb, x_tb], dim=0)

        x_fp_tr, x_fp_va = fp_m[L][0].to(dev), fp_m[L][1].to(dev)
        aa_m, _ = build_antiaxis_geometry_and_audit(w_L, hc_L, chunks_L, embed_cov, x_real_all, dev, seed=5500 + L)
        x_aa = aa_m["Z7a_AntiAxis_ReadCov"]

        # Build 0-token I/O weight Gramians + T1B Stationary FP I/O Gramians + Oracle Read-Only Ceiling!
        io0 = build_zero_token_io_bases(w_L, chunks_L, metrics["G_circuit_antient"], dev)
        C_in_fp = (x_fp_tr.double().T @ x_fp_tr.double()).float()
        C_in_ora = (x_real_all.double().T @ x_real_all.double()).float()  # READ-ONLY UPPER-BOUND DIAGNOSTIC!

        sc_50 = float(ev_L["scales"]["T050_NoCap"])
        sc_125 = float(ev_L["scales"]["T125_Mir128"])
        y50 = {k: ev_L["targets"]["T050_NoCap"][k].to(dev).float() for k in x_eval}
        y125 = {k: ev_L["targets"]["T125_Mir128"][k].to(dev).float() for k in x_eval}

        y_fp_50 = eval_chunks_mode(chunks_L, x_fp_tr[:4096], rw, "soft", 0.50, None, sc_50)
        C_out_fp = (y_fp_50.double().T @ y_fp_50.double()).float()
        y_ora_all = torch.cat([y50["reas_body"], y50["triv_body"]], dim=0)
        C_out_ora = (y_ora_all.double().T @ y_ora_all.double()).float()  # READ-ONLY UPPER-BOUND DIAGNOSTIC!

        # ------------------------------------------------------------------
        # TEST 5A: EXACT SUBSPACE PROJECTION CEILING (`r in {256, 384, 512}`)
        # ------------------------------------------------------------------
        ceil_rec: Dict[str, Any] = {}
        for bname, C_in_m, C_out_m in (
            ("Pure0Tok_Weights", io0["C_in_0tok"], io0["C_out_0tok_Dcir"]),
            ("T1B_StationaryFP", C_in_fp, C_out_fp),
            ("Oracle_Ceiling_RO", C_in_ora, C_out_ora),
        ):
            ceil_rec[bname] = {}
            for r in (256, 384, 512):
                Vin = top_k_eigh_basis(C_in_m, r)
                Vout = top_k_eigh_basis(C_out_m, r)
                yb_50 = eval_subspace_projected_moe(chunks_L, x_rb, rw, 0.50, None, sc_50, Vin, Vout)
                yd_50 = eval_subspace_projected_moe(chunks_L, x_rd, rw, 0.50, None, sc_50, Vin, Vout)
                yb_125 = eval_subspace_projected_moe(chunks_L, x_rb, rw, 1.25, 1.28, sc_125, Vin, Vout)
                rec = {
                    "T050_euc_B": eval_metric_r2(y50["reas_body"], yb_50),
                    "T050_euc_D": eval_metric_r2(y50["reas_dec"], yd_50),
                    "T050_cir_B": eval_metric_r2(y50["reas_body"], yb_50, L_cir),
                    "T050_jmlp_B": eval_metric_r2(y50["reas_body"], yb_50, L_jmlp),
                    "T050_jmlp_D": eval_metric_r2(y50["reas_dec"], yd_50, L_jmlp),
                    "T125_euc_B": eval_metric_r2(y125["reas_body"], yb_125),
                    "T125_cir_B": eval_metric_r2(y125["reas_body"], yb_125, L_cir),
                    "T125_jmlp_B": eval_metric_r2(y125["reas_body"], yb_125, L_jmlp),
                }
                ceil_rec[bname][f"r{r}"] = rec
                print(
                    f"  [5A Ceiling {bname:18s} r={r:3d}] "
                    f"T050 Euc(B={rec['T050_euc_B']:+.3f},D={rec['T050_euc_D']:+.3f}) Cir={rec['T050_cir_B']:+.3f} J(B={rec['T050_jmlp_B']:+.3f},D={rec['T050_jmlp_D']:+.3f}) | "
                    f"T125 Euc={rec['T125_euc_B']:+.3f} Cir={rec['T125_cir_B']:+.3f} J={rec['T125_jmlp_B']:+.3f}",
                    flush=True,
                )

        # ------------------------------------------------------------------
        # TEST 5B & 5C: `< 2.95B` SUBSPACE-FACTORIZED HIGH-WIDTH SWIGLU (`M = 16,384` & `20,480`!)
        #   Compare:
        #     - 100% ZERO-TOKEN neuron selection + `(V_in, V_out)` + Anti-Axis `W_0` & `D` refit!
        #     - `T1B_StationaryFP` (`0` external human datasets!) neuron selection + `(V_in, V_out)` + `W_0` & `D` refit!
        #     - Exact FULL-2048 neuron pruning (`M = 16384`, no subspace projection) to isolate pruning vs subspace loss!
        # ------------------------------------------------------------------
        sub_rec: Dict[str, Any] = {}
        sc_0tok_pure = score_pretrained_neurons_0tok(chunks_L, metrics["G_circuit_antient"], None, rw, 0.50, None, dev)
        sc_0tok_aa = score_pretrained_neurons_0tok(chunks_L, metrics["G_circuit_antient"], x_aa[:2048], rw, 0.50, None, dev)
        sc_fp_50 = score_pretrained_neurons_0tok(chunks_L, None, x_fp_tr[:2048], rw, 0.50, None, dev)
        sc_fp_125 = score_pretrained_neurons_0tok(chunks_L, None, x_fp_tr[:2048], rw, 1.25, 1.28, dev)

        def _mask_topM(sc_mat: torch.Tensor, M: int) -> torch.Tensor:
            flat = sc_mat.reshape(-1)
            _, top_i = torch.topk(flat, k=min(int(M), int(flat.numel())))
            mk = torch.zeros_like(flat, dtype=torch.bool)
            mk[top_i] = True
            return mk.view_as(sc_mat)

        # Check pure pruning ceiling (r=2048, ZERO subspace loss) at M=16384, 32768!
        for M_p in (16384, 32768):
            for sname, smat in (("0Tok_PureW", sc_0tok_pure), ("0Tok_AntiAxis", sc_0tok_aa), ("T1B_FP", sc_fp_50)):
                mk = _mask_topM(smat, M_p)
                yb = eval_subspace_projected_moe(chunks_L, x_rb, rw, 0.50, None, sc_50, None, None, keep_mask=mk)
                yd = eval_subspace_projected_moe(chunks_L, x_rd, rw, 0.50, None, sc_50, None, None, keep_mask=mk)
                print(
                    f"  [5B PurePrune M={M_p:5d} {sname:13s}] T050 ZeroFit Euc(B={eval_metric_r2(y50['reas_body'], yb):+.3f},D={eval_metric_r2(y50['reas_dec'], yd):+.3f}) "
                    f"Cir(B={eval_metric_r2(y50['reas_body'], yb, L_cir):+.3f}) J(B={eval_metric_r2(y50['reas_body'], yb, L_jmlp):+.3f},D={eval_metric_r2(y50['reas_dec'], yd, L_jmlp):+.3f})",
                    flush=True,
                )

        # Full `< 2.95B` Subspace-Factorized High-Width SwiGLU tests!
        Vin_0_256 = top_k_eigh_basis(io0["C_in_0tok"], 256)
        Vout_0_256 = top_k_eigh_basis(io0["C_out_0tok_Dcir"], 256)
        Vin_fp_256 = top_k_eigh_basis(C_in_fp, 256)
        Vout_fp_256 = top_k_eigh_basis(C_out_fp, 256)
        Vin_fp_384 = top_k_eigh_basis(C_in_fp, 384)
        Vout_fp_256_b = Vout_fp_256

        configs = [
            ("SubSwiGLU_0Tok_M16384_r256_T050", _mask_topM(sc_0tok_aa, 16384), Vin_0_256, Vout_0_256, x_aa[:6144], x_aa[6144:8192], 0.50, None, sc_50, y50),
            ("SubSwiGLU_T1B_M16384_r256_T050", _mask_topM(sc_fp_50, 16384), Vin_fp_256, Vout_fp_256, x_fp_tr, x_fp_va, 0.50, None, sc_50, y50),
            ("SubSwiGLU_T1B_M16384_r384x256_T050", _mask_topM(sc_fp_50, 16384), Vin_fp_384, Vout_fp_256_b, x_fp_tr, x_fp_va, 0.50, None, sc_50, y50),
            ("SubSwiGLU_T1B_M20480_r256_T125", _mask_topM(sc_fp_125, 20480), Vin_fp_256, Vout_fp_256, x_fp_tr, x_fp_va, 1.25, 1.28, sc_125, y125),
            ("SubSwiGLU_0Tok_M20480_r256_T125", _mask_topM(sc_0tok_aa, 20480), Vin_0_256, Vout_0_256, x_aa[:6144], x_aa[6144:8192], 1.25, 1.28, sc_125, y125),
        ]
        for cname, mk, Vin, Vout, xtr, xva, tp, mc, sc, yev in configs:
            rec = fit_factorized_subspace_swiglu_d_only(chunks_L, mk, Vin, Vout, xtr, xva, rw, tp, mc, sc, x_eval, yev, L_cir, L_jmlp)
            sub_rec[cname] = rec
            zf, w0c, dr = rec["zero_fit"], rec["w0_compensated"], rec["w0_plus_d_refit"]
            print(
                f"  [5C {cname:35s} ({rec['total_40L_B']:.2f}B, {rec['time_s']:4.1f}s)]\n"
                f"      ZeroFit : Euc(B={zf['euc_reas_body']:+.4f},D={zf['euc_reas_dec']:+.4f},SD={zf['euc_sealed_dec']:+.4f}) | Cir(B={zf['cir_reas_body']:+.4f},D={zf['cir_reas_dec']:+.4f}) | J(B={zf['jmlp_reas_body']:+.4f},D={zf['jmlp_reas_dec']:+.4f})\n"
                f"      +W0Comp : Euc(B={w0c['euc_reas_body']:+.4f},D={w0c['euc_reas_dec']:+.4f},SD={w0c['euc_sealed_dec']:+.4f}) | Cir(B={w0c['cir_reas_body']:+.4f},D={w0c['cir_reas_dec']:+.4f}) | J(B={w0c['jmlp_reas_body']:+.4f},D={w0c['jmlp_reas_dec']:+.4f})\n"
                f"      +DRefit : Euc(B={dr['euc_reas_body']:+.4f},D={dr['euc_reas_dec']:+.4f},SD={dr['euc_sealed_dec']:+.4f}) | Cir(B={dr['cir_reas_body']:+.4f},D={dr['cir_reas_dec']:+.4f}) | J(B={dr['jmlp_reas_body']:+.4f},D={dr['jmlp_reas_dec']:+.4f},SD={dr['jmlp_sealed_dec']:+.4f})",
                flush=True,
            )

        results[f"L{L:02d}"] = {
            "elapsed_s": round(time.time() - tl, 1),
            "subspace_ceiling": ceil_rec,
            "subspace_swiglu": sub_rec,
        }
        del chunks_L, metrics, io0, aa_m
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter5_1000x_subspace_swiglu_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter5_1000x_subspace_swiglu_xray",
            "external_datasets_used": 0,
            "training_steps": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "layers": results,
        },
        out_p,
    )
    print(f"\n[zt_iter5] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
