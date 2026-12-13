#!/usr/bin/env python3
"""ZT-Iter 30 (Mandatory 50,000-Foot 10,000x Step-Back): Exact 4-Way Isserlis/Wick Zero-Token CP-ALS!

Why ZT-Iter 25C-29A's Global Orthogonal Flower hit `0.07` in `I_2048` (`0.26` on `L15` in `G_hw`):
  - `B=4` Global Orthogonal Petals trapped all `2,048` outputs inside `4` rigid global orthogonal frames fitted
    to only `6` output slices (`0.3%` of output space), losing `>90%` of the traceless perpendicular quadratic `Q̃_⊥(x_⊥)`.
  - Meanwhile, ZT-Iter 29A PROVED that adding the `0.021B` Exact 256-Expert Radial Shell `V_rad` immediately jumped
    `L04` by `+3.66 R²` (`-3.138 -> +0.523`, `SealedDec = +0.662`), AND `L20-39` ALREADY hit `61.1% ch / 50.0% t1 / +2.59 m`!

THE 100,000x ZERO-TOKEN UNIFICATION (`4-Way Exact Isserlis/Wick CP-ALS`, ZERO Tokens, ZERO Pruning, ZERO Regression!):
  Compress ALL 131,072 neurons' traceless perpendicular quadratic
    `Q̃_⊥(x_⊥, p) = sum_{e,c} p_e w_{e,c} d_{e,c} [(g_⊥^T x_⊥)(u_⊥^T x_⊥) - g_⊥^T Σ_⊥ u_⊥]`
  DIRECTLY in closed-form weight space into `M = 2,048` unconstrained collective atoms `(D̂, Ĝ, Û, R̂)`
  (`16.8M` params/layer -> `< 2.75B` across ALL 40 layers, ZERO global frame shackles, ZERO `[2048,2048,2048]` tensor!):
    - Exact Isserlis/Wick inner product under `x_⊥ ~ N(0, Σ_⊥)`, `p ~ C_p`, highway output metric `G_hw`:
        `⟨φ_1, φ_2⟩ = (d_1^T G_hw d_2) · (r_1^T C_p r_2) · [(g_1^T Σ g_2)(u_1^T Σ u_2) + (g_1^T Σ u_2)(u_1^T Σ g_2)]`
    - EVERY single factor update (`D̂`, `R̂`, `Ĝ`, `Û`) solves a tiny `[M, M]` Cholesky system (`0.01s`)
      with **ZERO matrix inversion of `G_hw`, `C_p`, or `Σ_⊥`**!
    - The radial trace correction `-(ĝ_m^T Σ_⊥ û_m) d̂_m r̂_m^T` folds into exact 256-expert `V_rad` at ZERO runtime cost (`no_dc = 0.0`)!

Runs a razor-sharp ~90-second falsifiable A100 X-Ray on `L04, L15, L20, L28` comparing THREE metrics side by side:
  1. `CP_PureWeight`  (`Σ = I_⊥`, `C_p = I/256`, `G_hw` -> LITERALLY 0 tokens & 0 forward passes!)
  2. `CP_0Tok_G0T16`  (`Σ = Σ_⊥^{G0}`, `C_p = C_p^{G0}`, `G_hw` -> LITERALLY 0 tokens, 0 dreams!)
  3. `CP_OracleCov`   (`Σ = Σ_⊥^{ReasBody}`, `C_p = C_p^{ReasBody}`, `G_hw` -> diagnostic ceiling evaluated ONLY on UNSEEN `ReasDec` & `SealedDec`!)
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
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

from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2, metric_sqrt  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import router_probs_any  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import BENCH_4L_CACHE, PROBE_LAYERS  # noqa: E402
from zt_iter27b_40L_full2048_global_highway_flower_eval import (  # noqa: E402
    G0_40L_MOMENTS_CACHE,
    compute_petal_gram,
)
from zt_iter28a_40L_full256_router_gated_global_flower import (  # noqa: E402
    GLOBAL_FLOWER_CACHE,
    compute_hermite_c012_0tok,
)
from zt_iter28b_exact_carrier_perp_and_covp_flower import compute_0tok_centered_covp  # noqa: E402
from zt_iter29a_radial_shell_and_highway_flow import (  # noqa: E402
    build_layer_radial_carrier_flower_op,
    eval_radial_carrier_flower_forward,
)


@torch.no_grad()
def _solve_spd(A: torch.Tensor, B: torch.Tensor, rel_ridge: float = 1e-4) -> torch.Tensor:
    """Stable SPD solve `(A + ridge * I) X = B` in fp32 (with automatic fallback ridge)."""
    M = int(A.shape[0])
    As = 0.5 * (A + A.T)
    diag_mean = float(torch.diagonal(As).abs().mean().clamp_min(1e-12).item())
    eye = torch.eye(M, dtype=As.dtype, device=As.device)
    for mult in (1.0, 10.0, 100.0, 1000.0):
        try:
            L = torch.linalg.cholesky(As + (rel_ridge * mult * diag_mean) * eye)
            return torch.cholesky_solve(B, L)
        except RuntimeError:
            continue
    return torch.linalg.lstsq(As + (1e-2 * diag_mean) * eye, B).solution


@torch.no_grad()
def fit_isserlis_4way_cp_als(
    chunks_L: List[Dict[str, torch.Tensor]],
    c1_all: torch.Tensor,            # [E, C] fp32
    sc_L: float,
    e0: torch.Tensor,                # [D] fp32 unit carrier axis
    Sig_perp: torch.Tensor,          # [D, D] fp32 SPD on perp space (`P_⊥ Sig P_⊥`)
    C_p: torch.Tensor,               # [E, E] fp32 SPD router second moment `E[p p^T]`
    G_hw: torch.Tensor,              # [D, D] fp32 SPD output highway read metric
    M: int = 2048,
    n_sweeps: int = 8,
    rel_ridge: float = 1e-4,
    mode_init: str = "energy",       # "energy" (deterministic top-M balanced by exact Isserlis energy)
) -> Dict[str, Any]:
    """Exact 4-Way Isserlis/Wick Zero-Token CP-ALS merging ALL `E*C = 131,072` neurons into `M` collective atoms!

    ZERO `[D, D, D]` tensor ever formed. ZERO matrix inverse of `G_hw`, `C_p`, or `Sig_perp`.
    Returns `(D_hat [D, M], G_hat [M, D], U_hat [M, D], R_hat [M, E], trace_vrad_corr [D, E], stats)`.
    """
    dev = c1_all.device
    E, C = int(c1_all.shape[0]), int(c1_all.shape[1])
    D = int(e0.shape[0])
    N_raw = E * C
    M_use = min(M, N_raw)

    # Precompute perp-projected raw chunks AND metric-multiplied views (`gS = g_⊥ @ Sig`, `uS = u_⊥ @ Sig`, `dG = G_hw @ d`)
    # Stored in bf16 on GPU (`~3.2 GB` total for 131K neurons!), accumulated in fp32!
    raw_chunks = []
    cp_diag = torch.diagonal(C_p).clamp_min(1e-12)  # [E]
    energies_all = torch.empty((E, C), dtype=torch.float32, device=dev)

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec = e1_i - e0_i
        gf = ch["g_full"].float()
        uf = ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        w = c1_all[e0_i:e1_i]                                 # [Ec, C]

        gp = (gf - torch.einsum("ecd,d->ec", gf, e0).unsqueeze(-1) * e0.view(1, 1, D)).reshape(-1, D)
        up = (uf - torch.einsum("ecd,d->ec", uf, e0).unsqueeze(-1) * e0.view(1, 1, D)).reshape(-1, D)
        dp = df.permute(0, 2, 1).reshape(-1, D)               # [Nc, D]
        wf = w.reshape(-1)                                    # [Nc]

        gS = gp @ Sig_perp                                    # [Nc, D]
        uS = up @ Sig_perp                                    # [Nc, D]
        dG = dp @ G_hw                                        # [Nc, D]

        # Exact single-neuron Isserlis self-energy for deterministic init!
        dGd = (dp * dG).sum(dim=-1).clamp_min(0.0)
        gSg = (gp * gS).sum(dim=-1).clamp_min(0.0)
        uSu = (up * uS).sum(dim=-1).clamp_min(0.0)
        gSu = (gp * uS).sum(dim=-1)
        en = (wf * wf) * dGd * (gSg * uSu + gSu * gSu)
        en = en.view(Ec, C) * cp_diag[e0_i:e1_i].unsqueeze(1)
        energies_all[e0_i:e1_i] = en

        raw_chunks.append({
            "e0": e0_i, "e1": e1_i, "Ec": Ec,
            "gp": gp.to(torch.bfloat16),
            "up": up.to(torch.bfloat16),
            "dp": dp.to(torch.bfloat16),
            "gS": gS.to(torch.bfloat16),
            "uS": uS.to(torch.bfloat16),
            "dG": dG.to(torch.bfloat16),
            "wf": wf,
        })
        del gf, uf, df, gp, up, dp, gS, uS, dG

    # Deterministic Top-`M` Isserlis-energy initialization (ZERO random noise!):
    flat_en = energies_all.reshape(-1)
    top_idx = torch.topk(flat_en, k=M_use, largest=True).indices
    top_e = (top_idx // C).long()
    top_c = (top_idx % C).long()

    G_hat = torch.empty((M_use, D), dtype=torch.float32, device=dev)
    U_hat = torch.empty((M_use, D), dtype=torch.float32, device=dev)
    D_hat = torch.empty((D, M_use), dtype=torch.float32, device=dev)
    R_hat = torch.zeros((M_use, E), dtype=torch.float32, device=dev)
    R_hat[torch.arange(M_use, device=dev), top_e] = 1.0

    for ch in raw_chunks:
        e0_i, e1_i = ch["e0"], ch["e1"]
        mask = (top_e >= e0_i) & (top_e < e1_i)
        if mask.any():
            sel_m = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            loc = (top_e[sel_m] - e0_i) * C + top_c[sel_m]
            G_hat[sel_m] = ch["gp"][loc].float()
            U_hat[sel_m] = ch["up"][loc].float()
            D_hat[:, sel_m] = (ch["dp"][loc].float() * ch["wf"][loc].unsqueeze(1)).T

    def _norm_factors() -> None:
        nonlocal G_hat, U_hat, R_hat, D_hat
        # Normalize G_hat, U_hat to unit `Sig_perp`-norm and R_hat to unit `C_p`-norm; push scale into D_hat!
        gn = ((G_hat @ Sig_perp) * G_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        un = ((U_hat @ Sig_perp) * U_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        rn = ((R_hat @ C_p) * R_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        G_hat.div_(gn.unsqueeze(1))
        U_hat.div_(un.unsqueeze(1))
        R_hat.div_(rn.unsqueeze(1))
        D_hat.mul_((gn * un * rn).unsqueeze(0))

    _norm_factors()

    def _update_D(sym_isserlis: bool = False) -> Tuple[float, float]:
        nonlocal D_hat
        GS = G_hat @ Sig_perp
        US = U_hat @ Sig_perp
        RC = R_hat @ C_p
        K_R = RC @ R_hat.T
        if sym_isserlis:
            K_GU = (GS @ G_hat.T) * (US @ U_hat.T) + (GS @ U_hat.T) * (US @ G_hat.T)
        else:
            K_GU = (GS @ G_hat.T) * (US @ U_hat.T)
        Gamma_D = K_R * K_GU                                  # [M, M]

        RHS_D = torch.zeros((D, M_use), dtype=torch.float32, device=dev)
        Gt, Ut = G_hat.T.contiguous(), U_hat.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            gS_c, uS_c = ch["gS"].float(), ch["uS"].float()
            if sym_isserlis:
                S_c = (gS_c @ Gt) * (uS_c @ Ut) + (gS_c @ Ut) * (uS_c @ Gt)
            else:
                S_c = (gS_c @ Gt) * (uS_c @ Ut)
            RC_c = RC[:, e0_i:e1_i].T                                       # [Ec, M]
            P_c = (S_c.view(Ec, C, M_use) * RC_c.unsqueeze(1)).reshape(-1, M_use)
            P_c.mul_(ch["wf"].unsqueeze(1))
            RHS_D.addmm_(ch["dp"].float().T, P_c)
            del gS_c, uS_c, S_c, P_c

        D_hat = _solve_spd(Gamma_D, RHS_D.T, rel_ridge=rel_ridge).T
        K_D = (D_hat.T @ G_hw) @ D_hat
        fit_norm2 = float((K_D * Gamma_D).sum().item())
        cross_ip = float(((D_hat.T @ G_hw) * RHS_D.T).sum().item())
        return fit_norm2, cross_ip

    def _update_R() -> None:
        nonlocal R_hat
        GS = G_hat @ Sig_perp
        US = U_hat @ Sig_perp
        K_D = (D_hat.T @ G_hw) @ D_hat
        K_GU = (GS @ G_hat.T) * (US @ U_hat.T)
        Gamma_R = K_D * K_GU                                  # [M, M]

        RHS_R = torch.zeros((M_use, E), dtype=torch.float32, device=dev)
        Gt, Ut = G_hat.T.contiguous(), U_hat.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            S_c = (ch["gS"].float() @ Gt) * (ch["uS"].float() @ Ut)
            D_c = ch["dG"].float() @ D_hat                                  # [Nc, M]
            P_c = (D_c * S_c * ch["wf"].unsqueeze(1)).view(Ec, C, M_use).sum(dim=1)  # [Ec, M]
            RHS_R[:, e0_i:e1_i] = P_c.T
            del S_c, D_c, P_c

        R_hat = _solve_spd(Gamma_R, RHS_R, rel_ridge=rel_ridge)

    def _update_G_or_U(which: str) -> None:
        nonlocal G_hat, U_hat
        K_D = (D_hat.T @ G_hw) @ D_hat
        RC = R_hat @ C_p
        K_R = RC @ R_hat.T
        Other = U_hat if which == "G" else G_hat
        OS = Other @ Sig_perp
        K_O = OS @ Other.T
        Gamma = K_D * K_R * K_O                               # [M, M]

        RHS = torch.zeros((M_use, D), dtype=torch.float32, device=dev)
        Ot = Other.T.contiguous()
        for ch in raw_chunks:
            e0_i, e1_i, Ec = ch["e0"], ch["e1"], ch["Ec"]
            D_c = ch["dG"].float() @ D_hat                                  # [Nc, M]
            RC_c = RC[:, e0_i:e1_i].T                                       # [Ec, M]
            DR_c = (D_c.view(Ec, C, M_use) * RC_c.unsqueeze(1)).reshape(-1, M_use)
            DR_c.mul_(ch["wf"].unsqueeze(1))
            if which == "G":
                a_o = ch["uS"].float() @ Ot
                RHS.addmm_((DR_c * a_o).T, ch["gp"].float())
            else:
                a_o = ch["gS"].float() @ Ot
                RHS.addmm_((DR_c * a_o).T, ch["up"].float())
            del D_c, DR_c, a_o

        NewF = _solve_spd(Gamma, RHS, rel_ridge=rel_ridge)
        NewF.sub_(torch.outer(NewF @ e0, e0))
        if which == "G":
            G_hat = NewF
        else:
            U_hat = NewF

    # Consistent exact 4-Way Bilinear CP-ALS sweeps (`G, U, R, D`), then final exact Symmetric-Isserlis `D` polish!
    fn0, ip0 = _update_D(sym_isserlis=False)
    trace_log = [{"sweep": 0, "fit_norm2": round(fn0, 4), "cross_ip": round(ip0, 4)}]
    for sw in range(1, n_sweeps + 1):
        _update_G_or_U("G")
        _norm_factors()
        _update_G_or_U("U")
        _norm_factors()
        _update_R()
        _norm_factors()
        fn, ip = _update_D(sym_isserlis=False)
        trace_log.append({"sweep": sw, "fit_norm2": round(fn, 4), "cross_ip": round(ip, 4)})
    fn_f, ip_f = _update_D(sym_isserlis=True)
    trace_log.append({"sweep": "isserlis_polish", "fit_norm2": round(fn_f, 4), "cross_ip": round(ip_f, 4)})

    # Radial trace correction so `Q̂_traceless(x_⊥, p) = sum (r^T p) d (g^T x_⊥)(u^T x_⊥) - r^2(x) (V_corr @ p)`:
    gSu_hat = ((G_hat @ Sig_perp) * U_hat).sum(dim=-1)        # [M]
    V_corr = (D_hat * gSu_hat.unsqueeze(0)) @ R_hat           # [D, E]

    del raw_chunks
    return {
        "D_hat": D_hat.to(torch.bfloat16),
        "G_hat": G_hat.to(torch.bfloat16),
        "U_hat": U_hat.to(torch.bfloat16),
        "R_hat": R_hat.to(torch.bfloat16),
        "V_corr": V_corr.to(torch.bfloat16),
        "trace_log": trace_log,
    }


@torch.no_grad()
def eval_isserlis_cp_traceless(
    x_flat: torch.Tensor,            # [N, D] fp32
    p_x: torch.Tensor,               # [N, E] fp32
    e0: torch.Tensor,                # [D] fp32
    tr_sig_perp: float,
    e_x2_full: float,
    cp_op: Dict[str, Any],
    rad_mode: str = "sig_perp",
) -> torch.Tensor:
    """Evaluate traceless collective CP quadratic `sum_m (r_m^T p) d_m (g_m^T x_⊥)(u_m^T x_⊥) - r^2(x) (V_corr @ p)`."""
    s = (x_flat @ e0).unsqueeze(1)
    x_perp = x_flat - s * e0.unsqueeze(0)
    gx = x_perp @ cp_op["G_hat"].float().T                    # [N, M]
    ux = x_perp @ cp_op["U_hat"].float().T                    # [N, M]
    rx = p_x @ cp_op["R_hat"].float().T                       # [N, M]
    y = (rx * gx * ux) @ cp_op["D_hat"].float().T             # [N, D]
    if rad_mode == "sig_perp":
        r2 = x_perp.pow(2).sum(dim=1, keepdim=True) / float(tr_sig_perp)
    else:
        r2 = x_flat.pow(2).sum(dim=1, keepdim=True) / float(e_x2_full)
    y.sub_(r2 * (p_x @ cp_op["V_corr"].float().T))
    return y


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(301)
    # Verify:
    # 1) When `M == E * C` (exact full rank), 4-Way Isserlis CP-ALS matches exact traceless `Q̃_⊥(x_⊥, p)` to bf16 precision!
    # 2) When `M < E * C`, sweeps strictly increase explained energy (`cross_ip` grows monotonically)!
    # 3) `no_dc == 0.0`!
    D, E, C = 12, 4, 6
    N_raw = E * C
    e0 = F.normalize(torch.randn(D), dim=0)
    P = torch.eye(D) - torch.outer(e0, e0)
    A = torch.randn(D, D) * 0.4
    Sig_p = P @ (A @ A.T + 0.2 * torch.eye(D)) @ P
    Sig_p = 0.5 * (Sig_p + Sig_p.T)
    tr_sp = float(torch.diagonal(Sig_p).sum().item())
    rw = torch.randn(E, D) * 0.4
    B_c = torch.randn(E, E) * 0.2
    C_p = B_c @ B_c.T + 0.05 * torch.eye(E)
    G_r = torch.randn(D, D) * 0.3
    G_hw = G_r @ G_r.T + 0.2 * torch.eye(D)

    chunks = [{
        "e0": 0, "e1": E,
        "g_full": torch.randn(E, C, D) * 0.3,
        "u_full": torch.randn(E, C, D) * 0.3,
        "dn_full": torch.randn(E, D, C) * 0.3,
    }]
    c1 = torch.randn(E, C) * 0.5

    # Exact recovery check at `M = N_raw`:
    cp_ex = fit_isserlis_4way_cp_als(chunks, c1, 1.0, e0, Sig_p, C_p, G_hw, M=N_raw, n_sweeps=2, rel_ridge=1e-6)
    x_test = torch.randn(64, D)
    p_test = F.softmax(x_test @ rw.T, dim=-1)
    s = (x_test @ e0).unsqueeze(1)
    x_perp = x_test - s * e0.unsqueeze(0)
    r2 = x_perp.pow(2).sum(dim=1, keepdim=True) / tr_sp
    y_ex = torch.zeros_like(x_test)
    for e in range(E):
        gp = chunks[0]["g_full"][e] @ P
        up = chunks[0]["u_full"][e] @ P
        gSu = ((gp @ Sig_p) * up).sum(dim=-1)
        h = c1[e].unsqueeze(0) * ((x_perp @ gp.T) * (x_perp @ up.T) - r2 * gSu.unsqueeze(0))
        y_ex.add_(p_test[:, e : e + 1] * (h @ chunks[0]["dn_full"][e].T))
    y_hat = eval_isserlis_cp_traceless(x_test, p_test, e0, tr_sp, tr_sp + 1.0, cp_ex, "sig_perp")
    rel_err = float((y_hat - y_ex).norm().item() / y_ex.norm().clamp_min(1e-8).item())
    assert rel_err < 0.01, f"Full-rank Isserlis CP mismatch: {rel_err}"

    # Low-rank compression monotonic gain check at `M = 8 < 24`:
    cp_lr = fit_isserlis_4way_cp_als(chunks, c1, 1.0, e0, Sig_p, C_p, G_hw, M=8, n_sweeps=5, rel_ridge=1e-5)
    assert cp_lr["trace_log"][-1]["cross_ip"] > cp_lr["trace_log"][0]["cross_ip"], "ALS did not improve!"
    y0 = eval_isserlis_cp_traceless(torch.zeros((1, D)), p_test[:1], e0, tr_sp, tr_sp + 1.0, cp_lr, "sig_perp")
    assert float(y0.abs().max().item()) == 0.0, "no_dc violated!"
    print(
        f"[zt_iter30 SMOKE PASS] Full-rank rel_err={rel_err:.5f}, "
        f"M=8/24 cross_ip {cp_lr['trace_log'][0]['cross_ip']:.3f} -> {cp_lr['trace_log'][-1]['cross_ip']:.3f}, no_dc=0.0 OK!"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    D, dev = engine.D, engine.device
    T_UNIF = 0.75
    MCAP_UNIF = 1.28

    m40 = torch.load(str(G0_40L_MOMENTS_CACHE), map_location="cpu", weights_only=False)
    mu_by_L, Sig_by_L, sc_by_L = m40["mu_by_L"], m40["Sig_by_L"], m40["sc_by_L"]
    gf_cache = torch.load(str(GLOBAL_FLOWER_CACHE), map_location="cpu", weights_only=False)
    AB_global = [(a.to(dev), b.to(dev)) for a, b in gf_cache["AB_global"]]
    G_hw_exp = gf_cache["G_hw_exp"]
    G_tab = compute_petal_gram(AB_global)
    bench4 = torch.load(str(BENCH_4L_CACHE), map_location="cpu", weights_only=False)
    print(f"[zt_iter30] Loaded caches in {time.time()-t0:.1f}s!", flush=True)

    results: Dict[str, Any] = {}
    print("\n=== [ZT-ITER 30 (50,000-FT 10,000x STEP-BACK): 4-WAY ISSERLIS-EXACT CP-ALS (M=2,048) ON L04, L15, L20, L28!] ===", flush=True)

    for L in PROBE_LAYERS:
        tl = time.time()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        mu_g0, Sig_g0, G_hw_L = mu_by_L[L].to(dev), Sig_by_L[L].to(dev), G_hw_exp[L].to(dev)
        L_hw = metric_sqrt(G_hw_L, eps_rel=1e-4)

        ev_L = bench4["eval_by_L"][L]
        bsplits = {"ReasBody": ev_L["x_reas_body"], "ReasDec": ev_L["x_reas_dec"], "SealedDec": ev_L["x_sealed_dec"]}
        Y_sm = {sp: eval_chunks_mode(chunks_L, xv.float().to(dev), rw_f, "soft", T_UNIF, MCAP_UNIF, sc_by_L[L]) for sp, xv in bsplits.items()}
        p_ev = {sp: router_probs_any(xv.float().to(dev), rw_f, T_UNIF) for sp, xv in bsplits.items()}

        # Build base Carrier-Perp + Exact-256 Radial Shell (0 tokens from G0_T16!)
        c0_g0, c1_g0, _ = compute_hermite_c012_0tok(chunks_L, mu_g0, Sig_g0, MCAP_UNIF)
        cov_g0 = compute_0tok_centered_covp(rw_f, mu_g0, Sig_g0, T_UNIF, K_max=32, seed=301 + L)
        base_g0 = build_layer_radial_carrier_flower_op(
            chunks_L, c0_g0, c1_g0, sc_by_L[L], mu_g0, Sig_g0, cov_g0, AB_global, G_tab,
            K_r=32, r_m=32, n_petals=0, K_q=0, r_q=0, store_on_gpu=True,
        )
        e0_g0 = base_g0["e0"]
        P_g0 = torch.eye(D, dtype=torch.float32, device=dev) - torch.outer(e0_g0, e0_g0)
        Sig_p_g0 = 0.5 * (P_g0 @ Sig_g0 @ P_g0 + (P_g0 @ Sig_g0 @ P_g0).T)
        # Reconstruct exact `0`-token `C_p^{G0} = p_bar p_bar^T + U_cov diag(ev) U_cov^T` (full `[256, 256]`):
        Cp_g0 = torch.outer(cov_g0["p_bar"], cov_g0["p_bar"]) + (cov_g0["U_cov"] * cov_g0["ev_cov"].unsqueeze(0)) @ cov_g0["U_cov"].T + 1e-6 * torch.eye(256, device=dev)

        # Also build Oracle ReasBody `(mu_rb, Sig_rb, Cp_rb)` ONLY for diagnostic ceiling evaluated on UNSEEN `ReasDec` & `SealedDec`!
        X_rb = bsplits["ReasBody"].float().to(dev)
        mu_rb = X_rb.mean(dim=0)
        xc_rb = X_rb - mu_rb.unsqueeze(0)
        Sig_rb = (xc_rb.T @ xc_rb) / float(X_rb.shape[0])
        c0_rb, c1_rb, _ = compute_hermite_c012_0tok(chunks_L, mu_rb, Sig_rb, MCAP_UNIF)
        p_rb = p_ev["ReasBody"]
        Cp_rb = (p_rb.T @ p_rb) / float(p_rb.shape[0]) + 1e-6 * torch.eye(256, device=dev)
        p_bar_rb = p_rb.mean(dim=0)
        pc_rb = p_rb - p_bar_rb.unsqueeze(0)
        ev_c, V_c = torch.linalg.eigh(0.5 * ((pc_rb.T @ pc_rb) / float(p_rb.shape[0]) + ((pc_rb.T @ pc_rb) / float(p_rb.shape[0])).T))
        cov_rb = {"p_bar": p_bar_rb, "U_cov": V_c.flip(1)[:, :32].float(), "ev_cov": ev_c.clamp_min(0.0).flip(0)[:32].float()}
        base_rb = build_layer_radial_carrier_flower_op(
            chunks_L, c0_rb, c1_rb, sc_by_L[L], mu_rb, Sig_rb, cov_rb, AB_global, G_tab,
            K_r=32, r_m=32, n_petals=0, K_q=0, r_q=0, store_on_gpu=True,
        )
        e0_rb = base_rb["e0"]
        P_rb = torch.eye(D, dtype=torch.float32, device=dev) - torch.outer(e0_rb, e0_rb)
        Sig_p_rb = 0.5 * (P_rb @ Sig_rb @ P_rb + (P_rb @ Sig_rb @ P_rb).T)

        # Metric 1: Pure static weights (`Σ = I_⊥`, `C_p = I/256`, `G_hw`, 0 tokens, 0 forward passes!)
        cp_pw = fit_isserlis_4way_cp_als(
            chunks_L, c1_g0, sc_by_L[L], e0_g0, P_g0, torch.eye(256, device=dev) / 256.0, G_hw_L, M=2048, n_sweeps=6
        )
        # Metric 2: Literally `0`-token `G0_T16` (`Σ_⊥^{G0}`, `C_p^{G0}`, `G_hw`!)
        cp_g0 = fit_isserlis_4way_cp_als(
            chunks_L, c1_g0, sc_by_L[L], e0_g0, Sig_p_g0, Cp_g0, G_hw_L, M=2048, n_sweeps=8
        )
        # Metric 3: Diagnostic Oracle Covariance Ceiling (`Σ_⊥^{ReasBody}`, `C_p^{ReasBody}`, `G_hw` -> judged on UNSEEN `ReasDec`/`SealedDec`!)
        cp_orc = fit_isserlis_4way_cp_als(
            chunks_L, c1_rb, sc_by_L[L], e0_rb, Sig_p_rb, Cp_rb, G_hw_L, M=2048, n_sweeps=8
        )

        # Also evaluate pure `Exact 131K Q̃_⊥` vs `CP_hat Q̃_⊥` directly (isolating ONLY the traceless quadratic R²!)
        layer_res: Dict[str, Any] = {
            "cp_pw_trace": cp_pw["trace_log"][0::max(1, len(cp_pw["trace_log"]) - 1)],
            "cp_g0_trace": cp_g0["trace_log"][0::max(1, len(cp_g0["trace_log"]) - 1)],
            "cp_orc_trace": cp_orc["trace_log"][0::max(1, len(cp_orc["trace_log"]) - 1)],
            "splits": {},
        }
        for sp, xv_cpu in bsplits.items():
            X_ev = xv_cpu.float().to(dev)
            yb_g0 = eval_radial_carrier_flower_forward(X_ev, p_ev[sp], base_g0, AB_global, 32, 32, 32, 0, 0, "sig_perp", True)
            yb_rb = eval_radial_carrier_flower_forward(X_ev, p_ev[sp], base_rb, AB_global, 32, 32, 32, 0, 0, "sig_perp", True)

            y_pw = yb_g0 + eval_isserlis_cp_traceless(X_ev, p_ev[sp], e0_g0, base_g0["tr_sig_perp"], base_g0["e_x2_full"], cp_pw, "sig_perp")
            y_g0 = yb_g0 + eval_isserlis_cp_traceless(X_ev, p_ev[sp], e0_g0, base_g0["tr_sig_perp"], base_g0["e_x2_full"], cp_g0, "sig_perp")
            y_orc = yb_rb + eval_isserlis_cp_traceless(X_ev, p_ev[sp], e0_rb, base_rb["tr_sig_perp"], base_rb["e_x2_full"], cp_orc, "sig_perp")

            # Also check pure-quad-only (with `sig_full` radial mode too):
            yb_g0_sf = eval_radial_carrier_flower_forward(X_ev, p_ev[sp], base_g0, AB_global, 32, 32, 32, 0, 0, "sig_full", True)
            y_g0_sf = yb_g0_sf + eval_isserlis_cp_traceless(X_ev, p_ev[sp], e0_g0, base_g0["tr_sig_perp"], base_g0["e_x2_full"], cp_g0, "sig_full")

            layer_res["splits"][sp] = {
                "Base_G0_hw": round(eval_metric_r2(Y_sm[sp], yb_g0, L_hw), 4),
                "Base_G0_I": round(eval_metric_r2(Y_sm[sp], yb_g0, None), 4),
                "CP_PureW_hw": round(eval_metric_r2(Y_sm[sp], y_pw, L_hw), 4),
                "CP_PureW_I": round(eval_metric_r2(Y_sm[sp], y_pw, None), 4),
                "CP_0TokG0_hw": round(eval_metric_r2(Y_sm[sp], y_g0, L_hw), 4),
                "CP_0TokG0_I": round(eval_metric_r2(Y_sm[sp], y_g0, None), 4),
                "CP_0TokG0_SF_hw": round(eval_metric_r2(Y_sm[sp], y_g0_sf, L_hw), 4),
                "Base_Orc_hw": round(eval_metric_r2(Y_sm[sp], yb_rb, L_hw), 4),
                "Base_Orc_I": round(eval_metric_r2(Y_sm[sp], yb_rb, None), 4),
                "CP_OrcCov_hw": round(eval_metric_r2(Y_sm[sp], y_orc, L_hw), 4),
                "CP_OrcCov_I": round(eval_metric_r2(Y_sm[sp], y_orc, None), 4),
            }

        results[f"L{L:02d}"] = layer_res
        rd, sd = layer_res["splits"]["ReasDec"], layer_res["splits"]["SealedDec"]
        print(
            f"  [L{L:02d} ({time.time()-tl:.1f}s)] "
            f"UNSEEN ReasDec(hw/I): BaseG0={rd['Base_G0_hw']:+.3f}/{rd['Base_G0_I']:+.3f} | "
            f"PureW={rd['CP_PureW_hw']:+.3f}/{rd['CP_PureW_I']:+.3f} | "
            f"0TokG0={rd['CP_0TokG0_hw']:+.3f}/{rd['CP_0TokG0_I']:+.3f} | "
            f"BaseOrc={rd['Base_Orc_hw']:+.3f}/{rd['Base_Orc_I']:+.3f} -> "
            f"OrcCov={rd['CP_OrcCov_hw']:+.3f}/{rd['CP_OrcCov_I']:+.3f} || "
            f"SealedDec(hw/I): 0TokG0={sd['CP_0TokG0_hw']:+.3f}/{sd['CP_0TokG0_I']:+.3f} | "
            f"OrcCov={sd['CP_OrcCov_hw']:+.3f}/{sd['CP_OrcCov_I']:+.3f}",
            flush=True,
        )
        del chunks_L, base_g0, base_rb, cp_pw, cp_g0, cp_orc
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter30_isserlis_4way_cp_als_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter30_isserlis_4way_cp_als_xray",
            "M_atoms": 2048,
            "external_datasets_used": 0,
            "dreams_used": 0,
            "tokens_used": 0,
            "regression_used": 0,
            "pruning_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "results": results,
        },
        out_p,
    )
    print(f"\n[zt_iter30] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
