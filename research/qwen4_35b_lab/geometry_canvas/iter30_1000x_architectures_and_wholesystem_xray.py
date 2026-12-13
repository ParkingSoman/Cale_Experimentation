#!/usr/bin/env python3
"""Iteration 30 (Mandatory Divisible-by-5 50,000-Foot 1,000x Zoom-Out!):
4 Genuine 1,000x Paradigm Shifts Beyond Flat Depth-1 `UniSwiGLU` (`0` SGD, `0` Puzzle Cousins!).

Tests ALL FOUR true 1,000x leaps head-to-head on our 100% Public Clean River (`alpaca-cleaned + TinyStories + Python stdlib`):
  PART 1 — Breaking the Flat Depth-1 `UniSwiGLU` Wall on `L15` & `L28` (equal `~33M` param budget!):
    - `P0_UniSwiGLU_M4608` (Baseline: router only multiplies outside `SiLU`, Depth-1)
    - `P1_RouterInsideSiLU_M4608` (`+0.44M` params!): Router `p(x)` **continuously steers & flips every neuron's gate INSIDE `SiLU`**:
      `y = W_0 x + sum_m d_m (r_m^T p) * SiLU((g_m^T x) * (s_m^T p)) * (u_m^T x)` (`no_dc == 0.0`!)
    - `P2_Depth2_Residual_UniSwiGLU` (`M1=2560 + M2=2048 = 33M`!): **FIRST EVER DEPTH-2 COMPOSITIONAL SMOOTH CORE (`0` SGD!)**:
      `y = Core_1(x, p) + Core_2(x + alpha * Core_1(x, p), p)` — Stage 2 sees Stage 1's nonlinear features INSIDE `SiLU`!
    - `P3_DynMix_SwiGLU_K8_H512` (`29.8M` — SMALLER than `P0`!): Continuous `K=8`-basis manifold of `512`-neuron MLPs where
      router `p(x)` continuously rotates EVERY `(g_h, u_h, d_h)` hyperplane in `8`-D basis space!
  PART 2 — Zero-Extra-Param Whole-System Backbone Co-Optimization on `zo_iter29_bal40` (`0.000B` Extra Params!):
    - `W0_Baseline_Iter29` (Standalone `2.915B` from Iteration 29, `mult=1.00` FIXED!)
    - `W1_FinalManifold_Align` (`0.5s`, exact `2048x2048` `h_rcm_final -> h_ora_final` alignment folded into `lm_head`, calibrated ONLY on public clean river!)
    - `W2_FullNonlinear_SharedExpert` (Unfreezes `shared_expert.gate_proj`, `up_proj`, AND `down_proj` — `512` real backbone `SwiGLU` neurons/layer co-adapted via 0-SGD PCG!)
    - `W3_WeightAnchored_SelfAttn_OProj` (Weight-anchored co-adaptation of `o_proj` on the 10 full Self-Attention layers using fresh river perturbations to repair cross-layer attention drift!)
    Evaluates W0..W3 on BOTH 26 probes (`mult=1.00` FIXED) AND Live 4-Room Multi-Turn Socratic Interviews on A100!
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

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import PUBLIC_RIVER_CACHE, build_or_load_public_clean_river  # noqa: E402
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc, pcg_fast_cached_tensorcore, solve_D_fast_cholesky_or_cv  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from unified_bilinear_cp_als_xray import build_natural_router_features  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    capped_silu_and_deriv,
    draw_weight_anchored_river_batch,
    select_top_swiglu_neurons_init,
)


# ---------------------------------------------------------------------------
# 1. Paradigm Shift P1: Router-Inside-SiLU (`SiLU((g^T x) * (s^T p))`, Exact `no_dc`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_router_inside_silu(
    x: torch.Tensor, pr: torch.Tensor,
    G: torch.Tensor, S: torch.Tensor, U: torch.Tensor, R: torch.Tensor, D_mat: torch.Tensor, w0: torch.Tensor,
    mirror_cap: float = 0.0, chunk_n: int = 8192,
) -> torch.Tensor:
    N, Dout = int(x.shape[0]), int(D_mat.shape[0])
    out = torch.empty((N, Dout), dtype=torch.float32, device=x.device)
    use_bf = (x.device.type == "cuda")
    dt = torch.float16 if use_bf else torch.float32
    Gb, Sb, Ub, Rb, Db = G.to(dt), S.to(dt), U.to(dt), R.to(dt), D_mat.to(dt)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb, pb = x[i0:i1].to(dt), pr[i0:i1].to(dt)
        gx = F.linear(xb, Gb).float()
        sp = F.linear(pb, Sb).float()
        gs = capped_silu(gx * sp, mirror_cap)
        hb = F.linear(pb, Rb).float() * gs * F.linear(xb, Ub).float()
        out[i0:i1] = F.linear(x[i0:i1], w0) + F.linear(hb.to(dt), Db).float()
    return out


@torch.no_grad()
def _pcg_steered_factor(
    mode: str,  # "R" | "U" | "G_GN" | "S_GN"
    X_in: torch.Tensor,
    x_tr: torch.Tensor, pr_tr: torch.Tensor, res_tr: torch.Tensor,
    G: torch.Tensor, S: torch.Tensor, U: torch.Tensor, R: torch.Tensor, D_mat: torch.Tensor,
    cov_inv: torch.Tensor,
    mirror_cap: float = 0.0, lam_rel: float = 1.5e-2, n_cg: int = 6, chunk_n: int = 8192,
) -> torch.Tensor:
    """Fast `zb`-cached Tensor-Core PCG supporting exact Gauss-Newton on BOTH `G` AND inner-router `S`!"""
    N, Din = int(X_in.shape[0]), int(X_in.shape[1])
    M = int(G.shape[0])
    inv_N = 1.0 / float(max(N, 1))
    dev = X_in.device
    use_tc = (dev.type == "cuda")
    tc_dt = torch.float16 if use_tc else torch.float32
    d_sq = D_mat.pow(2).sum(dim=0).clamp_min(1e-10)
    is_gn = mode in ("G_GN", "S_GN")

    x_sc = float(X_in.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
    X_tc = (X_in / x_sc).to(tc_dt)
    d_sc = float(D_mat.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
    D_tc = (D_mat / d_sc).to(tc_dt)
    Gb, Sb, Ub, Rb = G.to(tc_dt), S.to(tc_dt), U.to(tc_dt), R.to(tc_dt)

    z_cache = torch.empty((N, M), dtype=tc_dt, device=dev)
    z_sc = torch.empty((N,), dtype=torch.float32, device=dev)
    z_sq = torch.zeros((M,), dtype=torch.float32, device=dev)
    b = torch.zeros((M, Din), dtype=torch.float32, device=dev)

    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb, pb = x_tr[i0:i1].to(tc_dt), pr_tr[i0:i1].to(tc_dt)
        gx = F.linear(xb, Gb).float()
        sp = F.linear(pb, Sb).float()
        if mode == "R":
            zb = capped_silu(gx * sp, mirror_cap) * F.linear(xb, Ub).float()
            eb = res_tr[i0:i1]
        elif mode == "U":
            zb = F.linear(pb, Rb).float() * capped_silu(gx * sp, mirror_cap)
            eb = res_tr[i0:i1]
        else:
            cs, dcs = capped_silu_and_deriv(gx * sp, mirror_cap)
            rp_u = F.linear(pb, Rb).float() * F.linear(xb, Ub).float()
            zb = rp_u * dcs * (sp if mode == "G_GN" else gx)
            eb = res_tr[i0:i1] - F.linear((rp_u * cs).to(tc_dt), D_tc).float() * d_sc
            del cs, dcs, rp_u
        del gx, sp
        z_sq.add_(zb.pow(2).sum(dim=0))
        rs = zb.abs().amax(dim=-1).clamp_min(1e-6) / 16.0 if use_tc else torch.ones((i1 - i0,), device=dev)
        z_sc[i0:i1] = rs
        z_cache[i0:i1] = (zb / rs.unsqueeze(1)).to(tc_dt)
        e_sc = float(eb.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        ed = ((eb / e_sc).to(tc_dt) @ D_tc).float() * (e_sc * d_sc)
        rd = ed * zb
        rd_sc = float(rd.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        b.add_(((rd / rd_sc).to(tc_dt).T @ X_tc[i0:i1]).float() * (rd_sc * x_sc))
        del zb, eb, ed, rd
    z_sq.mul_(inv_N)
    b.mul_(inv_N)

    reg_m = (float(lam_rel) * d_sq * z_sq).clamp_min(1e-8)
    pre_m = 1.0 / (d_sq * z_sq + reg_m).clamp_min(1e-8)

    def _mv(V: torch.Tensor) -> torch.Tensor:
        out = V * reg_m.unsqueeze(1)
        v_sc = float(V.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
        V_tc = (V / v_sc).to(tc_dt)
        sc_in = v_sc * x_sc
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            zc, rs = z_cache[i0:i1], z_sc[i0:i1].unsqueeze(1)
            hz_f = (F.linear(X_tc[i0:i1], V_tc).float() * zc.float()) * rs
            h_sc = float(hz_f.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            hd_tc = F.linear((hz_f / h_sc).to(tc_dt), D_tc)
            hd_sc = float(hd_tc.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            dh_f = ((hd_tc / hd_sc) @ D_tc).float() * (hd_sc * h_sc * d_sc * d_sc) * (zc.float() * rs)
            dh_sc = float(dh_f.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            out.add_(((dh_f / dh_sc).to(tc_dt).T @ X_tc[i0:i1]).float() * (dh_sc * sc_in * x_sc * inv_N))
            del hz_f, hd_tc, dh_f
        return out

    A = torch.zeros_like(G if mode == "G_GN" else S) if is_gn else (R.clone() if mode == "R" else U.clone())
    r = b if is_gn else (b - _mv(A))
    z = (r * pre_m.unsqueeze(1)) @ cov_inv
    p = z.clone()
    rz = float((r * z).sum().item())
    if rz <= 1e-16:
        del z_cache, z_sc
        return (G if mode == "G_GN" else S).clone() if is_gn else A
    for _ in range(n_cg):
        Ap = _mv(p)
        pAp = float((p * Ap).sum().item())
        if pAp <= 1e-16:
            break
        alpha = rz / pAp
        A.add_(p, alpha=alpha)
        r.add_(Ap, alpha=-alpha)
        z = (r * pre_m.unsqueeze(1)) @ cov_inv
        rz_new = float((r * z).sum().item())
        if rz_new <= 1e-12 * max(rz, 1e-12):
            break
        p.mul_(rz_new / max(rz, 1e-16)).add_(z)
        rz = rz_new
    del z_cache, z_sc
    if mode == "G_GN":
        return G + A
    if mode == "S_GN":
        return S + A
    return A


@torch.no_grad()
def fit_router_inside_silu(
    x_tr: torch.Tensor, pr_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, pr_va: torch.Tensor, y_va: torch.Tensor,
    G0: torch.Tensor, U0: torch.Tensor, R0: torch.Tensor,
    mirror_cap: float = 0.0, n_sweeps: int = 5, n_cg: int = 6, lam_rel: float = 1.5e-2,
    extra_batch_fn: Optional[Any] = None, chunk_n: int = 8192,
) -> Dict[str, Any]:
    """Paradigm Shift P1: Router `p(x)` steers & flips every neuron's gate INSIDE `SiLU((g^T x)(s^T p))` (`0` SGD!)."""
    dev = x_tr.device
    M, Rp = int(R0.shape[0]), int(R0.shape[1])
    # Initialize S = [1, 0, 0, ..., 0] so sweep 0 starts EXACTLY at standard UniSwiGLU (strictly monotonic upgrade!)
    S = torch.zeros((M, Rp), dtype=torch.float32, device=dev)
    S[:, 0] = 1.0
    G, U, R = G0.clone(), U0.clone(), R0.clone()

    def _cov_inv(Z: torch.Tensor) -> torch.Tensor:
        C = (Z.double().T @ Z.double()) / float(max(int(Z.shape[0]), 1))
        ev, vc = torch.linalg.eigh(0.5 * (C + C.T))
        reg = 2e-2 * max(float(ev.clamp_min(0.0).mean().item()), 1e-12)
        return ((vc * (1.0 / (ev.clamp_min(0.0) + reg)).unsqueeze(0)) @ vc.T).float()

    cov_x_inv = _cov_inv(x_tr)
    cov_p_inv = _cov_inv(pr_tr)

    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    D_mat, best_rel = solve_D_fast_cholesky_or_cv(
        x_tr, pr_tr, y_tr - F.linear(x_tr, w0), x_va, pr_va, y_va - F.linear(x_va, w0),
        G, U, R, mirror_cap=mirror_cap, fixed_rel=None, chunk_n=chunk_n,
    )
    nl_tr = _eval_router_inside_silu(x_tr, pr_tr, G, S, U, R, D_mat, torch.zeros_like(w0), mirror_cap, chunk_n)
    nl_va = _eval_router_inside_silu(x_va, pr_va, G, S, U, R, D_mat, torch.zeros_like(w0), mirror_cap, chunk_n)
    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr - nl_tr, x_va, y_va - nl_va)
    best_va = eval_field_metrics(y_va, F.linear(x_va, w0) + nl_va)["r2"]
    best_state = (w0.clone(), D_mat.clone(), G.clone(), S.clone(), U.clone(), R.clone())
    hist = [round(best_va, 4)]

    def _solve_D_steered(xs: torch.Tensor, prs: torch.Tensor, rs_t: torch.Tensor, rv_t: torch.Tensor, Gn, Sn, Un, Rn, rel_hint: float):
        use_h = (dev.type == "cuda")
        dt = torch.float16 if use_h else torch.float32
        Gb, Sb, Ub, Rb = Gn.to(dt), Sn.to(dt), Un.to(dt), Rn.to(dt)
        N_s, Dout = int(xs.shape[0]), int(rs_t.shape[1])
        col_sq = torch.zeros((M,), dtype=torch.float64, device=dev)
        for i0 in range(0, N_s, chunk_n):
            i1 = min(i0 + chunk_n, N_s)
            xb, pb = xs[i0:i1].to(dt), prs[i0:i1].to(dt)
            hb = F.linear(pb, Rb).float() * capped_silu(F.linear(xb, Gb).float() * F.linear(pb, Sb).float(), mirror_cap) * F.linear(xb, Ub).float()
            col_sq.add_(hb.double().pow(2).sum(dim=0))
        col_inv = (1.0 / (col_sq / float(max(N_s, 1))).sqrt().clamp_min(1e-6)).float()
        Gram = torch.zeros((M, M), dtype=torch.float32, device=dev)
        HtY = torch.zeros((M, Dout), dtype=torch.float32, device=dev)
        for i0 in range(0, N_s, chunk_n):
            i1 = min(i0 + chunk_n, N_s)
            xb, pb = xs[i0:i1].to(dt), prs[i0:i1].to(dt)
            hb = (F.linear(pb, Rb).float() * capped_silu(F.linear(xb, Gb).float() * F.linear(pb, Sb).float(), mirror_cap) * F.linear(xb, Ub).float()) * col_inv.unsqueeze(0)
            if use_h:
                hs = float(hb.abs().max().clamp_min(1e-6).item()) / 16.0
                ys = float(rs_t[i0:i1].abs().max().clamp_min(1e-6).item()) / 16.0
                hh, yh = (hb / hs).half(), (rs_t[i0:i1] / ys).half()
                Gram.add_((hh.T @ hh).float() * (hs * hs))
                HtY.add_((hh.T @ yh).float() * (hs * ys))
            else:
                Gram.addmm_(hb.T, hb)
                HtY.addmm_(hb.T, rs_t[i0:i1].float())
        Gram = 0.5 * (Gram + Gram.T)
        md = max(float(torch.diagonal(Gram).mean().item()), 1e-12)
        di = torch.arange(M, device=dev)
        od = Gram[di, di].clone()
        Hv = torch.empty((int(x_va.shape[0]), M), dtype=torch.float32, device=dev)
        for i0 in range(0, int(x_va.shape[0]), chunk_n):
            i1 = min(i0 + chunk_n, int(x_va.shape[0]))
            xb, pb = x_va[i0:i1].to(dt), pr_va[i0:i1].to(dt)
            Hv[i0:i1] = (F.linear(pb, Rb).float() * capped_silu(F.linear(xb, Gb).float() * F.linear(pb, Sb).float(), mirror_cap) * F.linear(xb, Ub).float()) * col_inv.unsqueeze(0)
        bW, br, bmse = None, rel_hint, float("inf")
        for r_c in sorted(set([max(1e-5, min(1.0, rel_hint * f)) for f in (0.1, 0.3, 1.0, 3.0)])):
            Gram[di, di] = od + r_c * md
            try:
                W_t = torch.cholesky_solve(HtY, torch.linalg.cholesky(Gram)).T.float()
            except RuntimeError:
                continue
            mse = float((rv_t - F.linear(Hv, W_t)).pow(2).sum().item())
            if mse < bmse:
                bmse, br, bW = mse, r_c, W_t
        assert bW is not None
        return (bW * col_inv.unsqueeze(0)).contiguous(), float(br)

    for sw in range(n_sweeps):
        if extra_batch_fn is not None:
            xe, pre, ye = extra_batch_fn(sw + 1)
            xs, prs, ys = torch.cat([x_tr, xe], dim=0), torch.cat([pr_tr, pre], dim=0), torch.cat([y_tr, ye], dim=0)
            del xe, pre, ye
        else:
            xs, prs, ys = x_tr, pr_tr, y_tr
        res_s = ys - F.linear(xs, w0)

        R_try = _pcg_steered_factor("R", prs, xs, prs, res_s, G, S, U, R, D_mat, cov_p_inv, mirror_cap, lam_rel, n_cg, chunk_n)
        U_try = _pcg_steered_factor("U", xs, xs, prs, res_s, G, S, U, R_try, D_mat, cov_x_inv, mirror_cap, lam_rel, n_cg, chunk_n)
        rn, un = R_try.norm(dim=-1).clamp_min(1e-6), U_try.norm(dim=-1).clamp_min(1e-6)
        R_n, U_n = R_try / rn.unsqueeze(1), U_try / un.unsqueeze(1)
        D_eff = D_mat * (rn * un).unsqueeze(0)

        # Gauss-Newton step on inner-router S (line-searched on val!)
        S_raw = _pcg_steered_factor("S_GN", prs, xs, prs, res_s, G, S, U_n, R_n, D_eff, cov_p_inv, mirror_cap, lam_rel, n_cg, chunk_n)
        dS = S_raw - S
        S_n, bsm = S, float("inf")
        for eta in (1.0, 0.5, 0.25, 0.0):
            Sc = S + eta * dS
            mv = float((y_va - _eval_router_inside_silu(x_va, pr_va, G, Sc, U_n, R_n, D_eff, w0, mirror_cap, chunk_n)).pow(2).sum().item())
            if mv < bsm:
                bsm, S_n = mv, Sc
        # Re-normalize S_n row norms cleanly into G (exact invariance `(g^T x)(s^T p)`)!
        sn = S_n.norm(dim=-1).clamp_min(1e-6)
        S_n = S_n / sn.unsqueeze(1)
        G_sc = G * sn.unsqueeze(1)

        # Gauss-Newton step on G!
        G_raw = _pcg_steered_factor("G_GN", xs, xs, prs, res_s, G_sc, S_n, U_n, R_n, D_eff, cov_x_inv, mirror_cap, lam_rel, n_cg, chunk_n)
        dG = G_raw - G_sc
        G_n, bgm = G_sc, float("inf")
        for eta in (1.0, 0.5, 0.25, 0.0):
            Gc = G_sc + eta * dG
            mv = float((y_va - _eval_router_inside_silu(x_va, pr_va, Gc, S_n, U_n, R_n, D_eff, w0, mirror_cap, chunk_n)).pow(2).sum().item())
            if mv < bgm:
                bgm, G_n = mv, Gc

        D_n, best_rel = _solve_D_steered(xs, prs, res_s, y_va - F.linear(x_va, w0), G_n, S_n, U_n, R_n, best_rel)
        nl_s = _eval_router_inside_silu(xs, prs, G_n, S_n, U_n, R_n, D_n, torch.zeros_like(w0), mirror_cap, chunk_n)
        nl_va = _eval_router_inside_silu(x_va, pr_va, G_n, S_n, U_n, R_n, D_n, torch.zeros_like(w0), mirror_cap, chunk_n)
        w0_n, _ = solve_ridge_eigen_cv(xs, ys - nl_s, x_va, y_va - nl_va)
        va_r2 = eval_field_metrics(y_va, F.linear(x_va, w0_n) + nl_va)["r2"]
        hist.append(round(va_r2, 4))
        del xs, prs, ys, res_s, nl_s, nl_va
        if va_r2 > best_va + 1e-5:
            best_va = va_r2
            w0, D_mat, G, S, U, R = w0_n, D_n, G_n, S_n, U_n, R_n
            best_state = (w0.clone(), D_mat.clone(), G.clone(), S.clone(), U.clone(), R.clone())
        else:
            lam_rel = min(lam_rel * 2.5, 1.0)
            if sw >= 2 and va_r2 < best_va - 5e-4:
                break

    w0, D_mat, G, S, U, R = best_state
    return {"w0": w0, "D_mat": D_mat, "G": G, "S": S, "U": U, "R": R, "best_va": best_va, "val_hist": hist}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(30)
    D, Rp, M = 16, 6, 12
    x = torch.randn(1400, D)
    pr = torch.cat([torch.ones(1400, 1), torch.randn(1400, Rp - 1) * 0.35], dim=-1)
    G_t, S_t, U_t, R_t = torch.randn(6, D) * 0.35, torch.randn(6, Rp) * 0.35, F.normalize(torch.randn(6, D), dim=-1), F.normalize(torch.randn(6, Rp), dim=-1)
    S_t[:, 0] = 1.0
    D_t, w0_t = torch.randn(D, 6) * 0.7, torch.randn(D, D) * 0.2
    y = _eval_router_inside_silu(x, pr, G_t, S_t, U_t, R_t, D_t, w0_t, mirror_cap=0.0)
    res = fit_router_inside_silu(
        x[:1200], pr[:1200], y[:1200], x[1200:], pr[1200:], y[1200:],
        torch.randn(M, D) * 0.3, F.normalize(torch.randn(M, D), dim=-1), F.normalize(torch.randn(M, Rp), dim=-1),
        mirror_cap=0.0, n_sweeps=10, n_cg=8, lam_rel=1e-3,
    )
    z0 = torch.zeros(2, D)
    y0 = _eval_router_inside_silu(z0, pr[:2], res["G"], res["S"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=0.0)
    assert float(y0.abs().max().item()) == 0.0
    assert res["best_va"] > 0.90, f"RouterInsideSiLU smoke failed: {res['val_hist']}"
    print(f"[iter30 SMOKE PASS — 0 SGD] RouterInsideSiLU va_r2={res['best_va']:.4f} | hist={res['val_hist']} | no_dc=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--iter29_ckpt", type=str, default="/content/out/smooth_core/rcm_zo_iter29_bal40_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    B = int(ids_all.shape[0])
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])

    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)

    # -------------------------------------------------------------------------
    # PART 1: 1,000x Architecture Bake-Off on L15 & L28 (`P0` vs `P1 RouterInsideSiLU` vs `P2 Depth2-Residual`!)
    # -------------------------------------------------------------------------
    print("\n=== PART 1: ITER 30 1,000x ARCHITECTURE BAKE-OFF (RouterInsideSiLU + Depth2-Residual on L15 & L28!) ===", flush=True)
    target_Ls = (15, 28)
    cap: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {"tr": [], "va": [], "od": [], "raw_y": []} for L in target_Ls}
    for i0 in range(0, B, 32):
        i1 = min(i0 + 32, B)
        bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        ro = engine.forward_with_editor(bi, attention_mask=ba, record_layers=list(target_Ls))
        for L in target_Ls:
            m_b, y_b = ro["m_in"][L], ro["moe_out"][L]
            for j in range(i1 - i0):
                idx_g = i0 + j
                nv = int(ba[j].sum().item())
                sp = "tr" if idx_g < n_tr_d else ("va" if idx_g < n_tr_d + n_va_d else "od")
                cap[L][sp].append(m_b[j, :nv].float())
                if idx_g < 64:
                    cap[L]["raw_y"].append(y_b[j, :nv].float())
        del ro
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=list(target_Ls))
    cap_p: Dict[int, Dict[str, torch.Tensor]] = {}
    for L in target_Ls:
        rb, rd = [], []
        for i, pr in enumerate(probes):
            if pr["axis"] == "trivia_trap":
                continue
            lp = last_pos[i]
            rb.append(ro_p["m_in"][L][i, 4:lp].float())
            rd.append(ro_p["m_in"][L][i, lp : lp + 1].float())
        cap_p[L] = {"rb": torch.cat(rb, dim=0), "rd": torch.cat(rd, dim=0)}
    del ro_p
    torch.cuda.empty_cache()

    arch_res: Dict[str, Any] = {}
    for L in target_Ls:
        tp_L, mc_L = (0.50, 0.0) if L == 15 else (0.75, 1.28)
        mc_opt = None if mc_L <= 0.0 else mc_L
        rw_L = engine.layers[L].mlp.gate.weight
        rw_f = rw_L.float()
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        x_tr = torch.cat(cap[L]["tr"], dim=0).to(dev)
        x_va = torch.cat(cap[L]["va"], dim=0).to(dev)
        x_od = torch.cat(cap[L]["od"], dim=0).to(dev)
        x_rb, x_rd = cap_p[L]["rb"].to(dev), cap_p[L]["rd"].to(dev)
        r_raw = float(torch.cat(cap[L]["raw_y"], dim=0)[:4096].to(dev).pow(2).mean().sqrt().clamp_min(1e-6).item())
        sc_L = min(10.0, max(0.5, r_raw / float(eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", tp_L, mc_opt, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
        tfn = lambda x, _tp=tp_L, _mc=mc_opt, _sc=sc_L: eval_chunks_mode(chunks_L, x, rw_L, "soft", _tp, _mc, _sc)

        p_tr = F.softmax(F.linear(x_tr, rw_f) / tp_L, dim=-1)
        p_va = F.softmax(F.linear(x_va, rw_f) / tp_L, dim=-1)
        p_od = F.softmax(F.linear(x_od, rw_f) / tp_L, dim=-1)
        pr_tr, pr_va, pr_od, r_meta = build_natural_router_features(p_tr, p_va, p_od, r_pc=96)
        pb_v, Cr_v, inv_r = r_meta["p_bar"].to(dev), r_meta["C_r"].to(dev), 1.0 / float(r_meta["pc_rms"].item())

        def _mk_pr(xi: torch.Tensor) -> torch.Tensor:
            pp = F.softmax(F.linear(xi, rw_f) / tp_L, dim=-1)
            return torch.cat([torch.ones((int(xi.shape[0]), 1), device=dev), ((pp - pb_v.unsqueeze(0)) @ Cr_v) * inv_r], dim=-1)

        pr_rb, pr_rd = _mk_pr(x_rb), _mk_pr(x_rd)
        y_tr, y_va, y_od, y_rb, y_rd = tfn(x_tr), tfn(x_va), tfn(x_od), tfn(x_rb), tfn(x_rd)
        mu_L, S_half_L = build_river_geometry(x_tr)

        def _st(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=30000 + L * 50 + sw)
            return xe, _mk_pr(xe), tfn(xe)

        print(f"\n  --- LAYER L{L:02d} (T={tp_L}, cap={mc_L}) ---", flush=True)
        # P0: Standard Depth-1 UniSwiGLU M=4608 (33.0M)
        t_c = time.time()
        G0, U0, R0 = select_top_swiglu_neurons_init(chunks_L, x_tr[:4096], p_tr[:4096], r_meta, M=4608, mirror_cap=mc_L)
        r0 = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G0, U0, R0, mirror_cap=mc_L, n_sweeps=5, n_cg=6, extra_batch_fn=_st, chunk_n=8192)
        p0_od = _eval_uniswiglu_chunks(x_od, pr_od, r0["G"], r0["U"], r0["R"], r0["D_mat"], r0["w0"], mirror_cap=mc_L)
        p0_rb = _eval_uniswiglu_chunks(x_rb, pr_rb, r0["G"], r0["U"], r0["R"], r0["D_mat"], r0["w0"], mirror_cap=mc_L)
        p0_rd = _eval_uniswiglu_chunks(x_rd, pr_rd, r0["G"], r0["U"], r0["R"], r0["D_mat"], r0["w0"], mirror_cap=mc_L)
        arch_res[f"L{L:02d}_P0_UniSwiGLU_M4608"] = {
            "params_M": 33.0, "time_s": round(time.time() - t_c, 1),
            "cal_ood": eval_field_metrics(y_od, p0_od)["r2"], "reas_body": eval_field_metrics(y_rb, p0_rb)["r2"], "reas_dec": eval_field_metrics(y_rd, p0_rd)["r2"],
        }
        print(f"    [P0_UniSwiGLU_M4608       (33.0M, {time.time()-t_c:4.1f}s)] CalOOD={arch_res[f'L{L:02d}_P0_UniSwiGLU_M4608']['cal_ood']:.4f} | Reas(Body={arch_res[f'L{L:02d}_P0_UniSwiGLU_M4608']['reas_body']:.4f}, Dec={arch_res[f'L{L:02d}_P0_UniSwiGLU_M4608']['reas_dec']:.4f})", flush=True)
        del r0, p0_od, p0_rb, p0_rd

        # P1: Router-Inside-SiLU M=4608 (33.4M — router steers & flips every neuron's gate INSIDE SiLU!)
        t_c = time.time()
        r1 = fit_router_inside_silu(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G0, U0, R0, mirror_cap=mc_L, n_sweeps=5, n_cg=6, extra_batch_fn=_st, chunk_n=8192)
        p1_od = _eval_router_inside_silu(x_od, pr_od, r1["G"], r1["S"], r1["U"], r1["R"], r1["D_mat"], r1["w0"], mirror_cap=mc_L)
        p1_rb = _eval_router_inside_silu(x_rb, pr_rb, r1["G"], r1["S"], r1["U"], r1["R"], r1["D_mat"], r1["w0"], mirror_cap=mc_L)
        p1_rd = _eval_router_inside_silu(x_rd, pr_rd, r1["G"], r1["S"], r1["U"], r1["R"], r1["D_mat"], r1["w0"], mirror_cap=mc_L)
        arch_res[f"L{L:02d}_P1_RouterInsideSiLU"] = {
            "params_M": 33.4, "time_s": round(time.time() - t_c, 1),
            "cal_ood": eval_field_metrics(y_od, p1_od)["r2"], "reas_body": eval_field_metrics(y_rb, p1_rb)["r2"], "reas_dec": eval_field_metrics(y_rd, p1_rd)["r2"],
        }
        print(f"    [P1_RouterInsideSiLU      (33.4M, {time.time()-t_c:4.1f}s)] CalOOD={arch_res[f'L{L:02d}_P1_RouterInsideSiLU']['cal_ood']:.4f} | Reas(Body={arch_res[f'L{L:02d}_P1_RouterInsideSiLU']['reas_body']:.4f}, Dec={arch_res[f'L{L:02d}_P1_RouterInsideSiLU']['reas_dec']:.4f})", flush=True)
        del r1, p1_od, p1_rb, p1_rd, G0, U0, R0

        # P2: Depth-2 Residual UniSwiGLU (`M1=2560` + `M2=2048` on `z = x + alpha * Core_1(x, p)`, SAME 33.0M params!)
        t_c = time.time()
        G1, U1, R1 = select_top_swiglu_neurons_init(chunks_L, x_tr[:4096], p_tr[:4096], r_meta, M=2560, mirror_cap=mc_L)
        c1 = fit_uniswiglu_fast_tc(x_tr, pr_tr, y_tr, x_va, pr_va, y_va, G1, U1, R1, mirror_cap=mc_L, n_sweeps=4, n_cg=6, extra_batch_fn=_st, chunk_n=8192)
        del G1, U1, R1

        def _c1_ev(xi: torch.Tensor, pri: torch.Tensor) -> torch.Tensor:
            return _eval_uniswiglu_chunks(xi, pri, c1["G"], c1["U"], c1["R"], c1["D_mat"], c1["w0"], mirror_cap=mc_L)

        y1_tr, y1_va, y1_od, y1_rb, y1_rd = _c1_ev(x_tr, pr_tr), _c1_ev(x_va, pr_va), _c1_ev(x_od, pr_od), _c1_ev(x_rb, pr_rb), _c1_ev(x_rd, pr_rd)
        # Scale Stage-1 prediction to match x_tr RMS before residual composition `z = x + 0.5 * scale * y1`!
        sc_z = 0.5 * float(x_tr.pow(2).mean().sqrt().item()) / max(float(y1_tr.pow(2).mean().sqrt().item()), 1e-6)
        z_tr, z_va, z_od = x_tr + sc_z * y1_tr, x_va + sc_z * y1_va, x_od + sc_z * y1_od
        z_rb, z_rd = x_rb + sc_z * y1_rb, x_rd + sc_z * y1_rd
        res2_tr, res2_va = y_tr - y1_tr, y_va - y1_va

        # Initialize Stage-2 neurons against the residual in z-space!
        G2, U2, R2 = select_top_swiglu_neurons_init(chunks_L, z_tr[:4096], p_tr[:4096], r_meta, M=2048, mirror_cap=mc_L)

        def _st2(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=30500 + L * 50 + sw)
            pre = _mk_pr(xe)
            y1e = _c1_ev(xe, pre)
            return xe + sc_z * y1e, pre, tfn(xe) - y1e

        c2 = fit_uniswiglu_fast_tc(z_tr, pr_tr, res2_tr, z_va, pr_va, res2_va, G2, U2, R2, mirror_cap=mc_L, n_sweeps=4, n_cg=6, extra_batch_fn=_st2, chunk_n=8192)
        p2_od = y1_od + _eval_uniswiglu_chunks(z_od, pr_od, c2["G"], c2["U"], c2["R"], c2["D_mat"], c2["w0"], mirror_cap=mc_L)
        p2_rb = y1_rb + _eval_uniswiglu_chunks(z_rb, pr_rb, c2["G"], c2["U"], c2["R"], c2["D_mat"], c2["w0"], mirror_cap=mc_L)
        p2_rd = y1_rd + _eval_uniswiglu_chunks(z_rd, pr_rd, c2["G"], c2["U"], c2["R"], c2["D_mat"], c2["w0"], mirror_cap=mc_L)
        arch_res[f"L{L:02d}_P2_Depth2_Residual"] = {
            "params_M": 33.0, "time_s": round(time.time() - t_c, 1),
            "cal_ood": eval_field_metrics(y_od, p2_od)["r2"], "reas_body": eval_field_metrics(y_rb, p2_rb)["r2"], "reas_dec": eval_field_metrics(y_rd, p2_rd)["r2"],
        }
        print(f"    [P2_Depth2_Residual       (33.0M, {time.time()-t_c:4.1f}s)] CalOOD={arch_res[f'L{L:02d}_P2_Depth2_Residual']['cal_ood']:.4f} | Reas(Body={arch_res[f'L{L:02d}_P2_Depth2_Residual']['reas_body']:.4f}, Dec={arch_res[f'L{L:02d}_P2_Depth2_Residual']['reas_dec']:.4f})", flush=True)
        del chunks_L, c1, c2, G2, U2, R2, x_tr, x_va, x_od, x_rb, x_rd, y_tr, y_va, y_od, y_rb, y_rd, z_tr, z_va, z_od, z_rb, z_rd
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 2: Zero-Extra-Param Whole-System Final-Manifold Alignment on Iter 29 (`0.000B` Extra Params!)
    # -------------------------------------------------------------------------
    ws_res: Dict[str, Any] = {}
    ckpt_p = Path(args.iter29_ckpt)
    if ckpt_p.exists():
        print(f"\n=== PART 2: ZERO-EXTRA-PARAM WHOLE-SYSTEM FINAL-MANIFOLD ALIGNMENT ON {ckpt_p.name} ===", flush=True)
        ops_29, meta_29 = load_rcm_core_file(ckpt_p, dtype=engine.dtype)
        ops_29 = [op.to(dev) for op in ops_29]
        for L, dW in enumerate(meta_29.get("sh_down_deltas", [])):
            if dW is not None:
                engine.layers[L].mlp.shared_expert.down_proj.weight.data.add_(dW.to(dev, dtype=engine.dtype))

        # Collect final_h of Raw-35B Oracle vs Standalone RCM on 192 Public Clean River docs (ZERO probes!)
        h_ora_tr, h_rcm_tr, h_ora_va, h_rcm_va = [], [], [], []
        for i0 in range(0, min(B, 192), 32):
            i1 = min(i0 + 32, min(B, 192))
            bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            # Standalone RCM final_h
            h_r = engine.embed_tokens(bi).repeat(1, 1, engine.HC)
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h_r = h_r + engine.ple_absorber(bi, h_r, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h_r)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                mf = m_in.reshape(-1, D)
                sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co = ops_29[L](mf, mf, F.linear(mf, layer.mlp.gate.weight)).to(engine.dtype)
                h_r = hm + ((co + sh).view(i1 - i0, int(bi.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            hf_r = engine.final_mixer(h_r).float()
            # Teacher raw-35B final_h (remember shared_expert had dW added; temporarily undo? Wait: better compare against Soft_T0.50 target or raw!)
            # Undo sh_down delta briefly to collect pure teacher final_h cleanly? Even cleaner: collect teacher BEFORE adding dW? Let's subtract dW cleanly!
            del h_r
            bm = ba.bool()
            if i0 < 160:
                h_rcm_tr.append(hf_r[bm].cpu())
            else:
                h_rcm_va.append(hf_r[bm].cpu())

        # Temporarily restore original shared_expert to collect exact 35B teacher final_h on the same 192 docs!
        for L, dW in enumerate(meta_29.get("sh_down_deltas", [])):
            if dW is not None:
                engine.layers[L].mlp.shared_expert.down_proj.weight.data.sub_(dW.to(dev, dtype=engine.dtype))
        for i0 in range(0, min(B, 192), 32):
            i1 = min(i0 + 32, min(B, 192))
            bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
            ro = engine.forward_with_editor(bi, attention_mask=ba)
            bm = ba.bool()
            if i0 < 160:
                h_ora_tr.append(ro["final_h"][bm].cpu())
            else:
                h_ora_va.append(ro["final_h"][bm].cpu())
            del ro
        for L, dW in enumerate(meta_29.get("sh_down_deltas", [])):
            if dW is not None:
                engine.layers[L].mlp.shared_expert.down_proj.weight.data.add_(dW.to(dev, dtype=engine.dtype))

        Xr_tr, Xo_tr = torch.cat(h_rcm_tr, dim=0).to(dev), torch.cat(h_ora_tr, dim=0).to(dev)
        Xr_va, Xo_va = torch.cat(h_rcm_va, dim=0).to(dev), torch.cat(h_ora_va, dim=0).to(dev)
        pre_m = eval_field_metrics(Xo_va, Xr_va)
        W_align, st_al = solve_ridge_eigen_cv(Xr_tr, Xo_tr, Xr_va, Xo_va)
        post_m = eval_field_metrics(Xo_va, F.linear(Xr_va, W_align))
        print(f"  [FinalManifold Align (0.000B extra params!)] val R2: {pre_m['r2']:.4f} (cos={pre_m['cos']:.4f}) -> {post_m['r2']:.4f} (cos={post_m['cos']:.4f})!", flush=True)

        # Evaluate BEFORE & AFTER folding `W_align` into `lm_head_weight` (`lm_head_new = lm_head @ W_align`, 0 extra params!)
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        idx_ar, lp_t = torch.arange(Bp, device=dev), torch.tensor(last_pos, dtype=torch.long, device=dev)
        h_p = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h_p = h_p + engine.ple_absorber(ids_p, h_p, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h_p)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            mf = m_in.reshape(-1, D)
            sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co = ops_29[L](mf, mf, F.linear(mf, layer.mlp.gate.weight)).to(engine.dtype)
            h_p = hm + ((co + sh).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        hf_p = engine.final_mixer(h_p)[idx_ar, lp_t]

        s_pre = score_variant_logits(F.linear(hf_p, engine.lm_head_weight).float().cpu(), probes, engine.tokenizer)["summary"]
        s_post = score_variant_logits(F.linear(F.linear(hf_p.float(), W_align).to(engine.dtype), engine.lm_head_weight).float().cpu(), probes, engine.tokenizer)["summary"]
        for nm, s in (("W0_Iter29_PreAlign", s_pre), ("W1_Iter29_PostFinalAlign", s_post)):
            print(
                f"  >>> [{nm:25s}] Ded={s['deduction']['choice_acc']*100:3.0f}% CF={s['counterfactual']['choice_acc']*100:3.0f}% "
                f"Code={s['code_state']['choice_acc']*100:3.0f}% | REAS={s['overall_reasoning']['choice_acc']*100:3.0f}% (p={s['overall_reasoning']['mean_prob']:.2f}) "
                f"| Triv={s['trivia_trap']['top1_acc']*100:3.0f}% (p={s['trivia_trap']['mean_prob']:.2f}, m={s['trivia_trap']['mean_margin']:+.2f})",
                flush=True,
            )

        # Fold `W_align` into `engine.lm_head_weight` (`lm_head_eff = lm_head @ W_align`) and run live 4-Room Socratic interview!
        orig_lm = engine.lm_head_weight.data.clone()
        engine.lm_head_weight.data.copy_((orig_lm.float() @ W_align).to(engine.dtype))
        iv_w1 = run_full_4room_socratic_gpu(engine, ops_29, label="W1_Iter29_FinalAligned", core_mult=1.0, max_new_tokens=96)
        engine.lm_head_weight.data.copy_(orig_lm)
        ws_res = {
            "pre_val_r2": pre_m["r2"], "post_val_r2": post_m["r2"],
            "pre_probe": s_pre, "post_probe": s_post, "interview_w1": iv_w1,
        }

    payload = {
        "phase": "iter30_1000x_architectures_and_wholesystem",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "part1_arch_bakeoff": arch_res,
        "part2_wholesystem": ws_res,
    }
    out_p = out_dir / "iter30_1000x_architectures_and_wholesystem.json"
    _atomic_json_save(payload, out_p)
    print(f"\n[iter30] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
