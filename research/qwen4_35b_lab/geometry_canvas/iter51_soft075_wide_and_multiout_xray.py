#!/usr/bin/env python3
"""Iteration 51 (~4.5 min on A100):
Pillar-1 `Soft_T0.75` (`77.8% REAS, p=0.84` Winner!) Compressibility + 10,000x Pillar-2 Iso-Param Bake-Off on `L15` & `L02`:

Races SIX genuinely distinct zero-SGD, zero-256-room, strict `no_dc == 0.0` operators at EXACT `42.6M` core parity:
  - `M0_UniSwiGLU_M6656` (`42.6M` baseline)
  - `M0b_UniSwiGLU_M6656_plus_C1_RouterThresh` (`44.3M`, Iter 49 `+0.059 ReasDec` winner!)
  - `M1_SubspaceWide_r512_o768_M17408` (`42.5M` — `2.62x` MORE SwiGLU neurons, FIXED zero-OOM Cholesky!)
  - `M2_SubspaceWide_r768_o1024_M13312` (`42.6M` — `80%` spectral ceiling + `2.0x` MORE SwiGLU neurons!)
  - `M3_MultiOut_K2_M4896` (`42.6M` — 100% FULL-2048-D! `9,792` router-gated nonlinear output paths sharing `4,896` `(g,u)` gates!)
  - `M4_MultiOut_K4_M3200` (`42.6M` — 100% FULL-2048-D! `12,800` router-gated nonlinear output paths sharing `3,200` `(g,u)` gates!)
  - `M5_Full2048_Wide_M9216` (`59.0M` — scaling check for critical hard layers!)

Tested on:
  1. `L15` under `Soft_T0.50` vs `Soft_T0.75` (does our NEW `77.8% / p=0.84` Pillar-1 champion jump `CalOOD` from `0.56 -> 0.70+`?!)
  2. `L02` under `Soft_T0.50` vs `Soft_T0.75` (pinpointing why `L00-L03` dropped `p: 0.67 -> 0.49` in Iter 50!)
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import eval_centered_metrics  # noqa: E402
from iter49_oracle_4room_zo34_and_10kx_cores_xray import (  # noqa: E402
    eval_router_thresh_uniswiglu,
    fit_router_thresh_refinement,
)
from iter50_50k_zoomout_phase_despike_tucker_xray import (  # noqa: E402
    eval_subspace_wide_uniswiglu,
    fit_subspace_wide_uniswiglu,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from pure_weight_space_and_zero_text_xray import (  # noqa: E402
    fit_uniswiglu_fast_tc,
    pcg_fast_cached_tensorcore,
    solve_D_fast_cholesky_or_cv,
)
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    capped_silu_and_deriv,
    draw_weight_anchored_river_batch,
)


# ---------------------------------------------------------------------------
# 1. Exact Zero-SGD `MultiOutUniSwiGLU(K_out, M)` (`100%` Full-2048-D, `no_dc == 0.0`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_multiout_uniswiglu(
    x: torch.Tensor, p: torch.Tensor,
    G: torch.Tensor, U: torch.Tensor, R_all: torch.Tensor, D_all: torch.Tensor, w0: torch.Tensor,
    K_out: int, mirror_cap: float = 0.0, chunk_n: int = 8192,
) -> torch.Tensor:
    """`y = W0 x + sum_{k=0}^{K_out-1} D_k ((R_k p) * SiLU(G x) * (U x))`, strictly `y(0, p) == 0.0`!"""
    N, Dout = int(x.shape[0]), int(D_all.shape[0])
    M = int(G.shape[0])
    dt = torch.float16 if x.device.type == "cuda" else torch.float32
    Gb, Ub, Rb, Db = G.to(dt), U.to(dt), R_all.to(dt), D_all.to(dt)
    out = torch.empty((N, Dout), dtype=torch.float32, device=x.device)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb, pb = x[i0:i1].to(dt), p[i0:i1].to(dt)
        a = capped_silu(F.linear(xb, Gb).float(), mirror_cap) * F.linear(xb, Ub).float()  # [nb, M]
        rp = F.linear(pb, Rb).float().view(i1 - i0, K_out, M)
        h = (rp * a.unsqueeze(1)).reshape(i1 - i0, K_out * M)
        h_sc = float(h.abs().max().clamp_min(1e-6).item()) / 16.0 if x.device.type == "cuda" else 1.0
        out[i0:i1] = F.linear(x[i0:i1].float(), w0.float()) + F.linear((h / h_sc).to(dt), Db).float() * h_sc
    return out


@torch.no_grad()
def fit_multiout_uniswiglu(
    x_tr: torch.Tensor, p_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, p_va: torch.Tensor, y_va: torch.Tensor,
    G_init: torch.Tensor, U_init: torch.Tensor, R_init: torch.Tensor,
    K_out: int = 2,
    mirror_cap: float = 0.0,
    n_sweeps: int = 4,
    n_cg: int = 6,
    lam_rel: float = 1.5e-2,
    extra_batch_fn: Optional[Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    chunk_n: int = 8192,
) -> Dict[str, Any]:
    """Exact 0-SGD Multi-Output-Head `UniSwiGLU` solver: shares `(G, U)` across `K_out` independent `(R_k, D_k)` heads!"""
    t0 = time.time()
    dev = x_tr.device
    M, Din = int(G_init.shape[0]), int(G_init.shape[1])
    Dout = int(y_tr.shape[1])
    E = int(R_init.shape[1])
    KM = K_out * M
    use_tc = (dev.type == "cuda")
    tc_dt = torch.float16 if use_tc else torch.float32

    def _cov_inv(Z: torch.Tensor, eps_r: float = 2e-2) -> torch.Tensor:
        C = (Z.double().T @ Z.double()) / float(max(int(Z.shape[0]), 1))
        C = 0.5 * (C + C.T)
        ev, vc = torch.linalg.eigh(C)
        reg = eps_r * max(float(ev.clamp_min(0.0).mean().item()), 1e-12)
        return ((vc * (1.0 / (ev.clamp_min(0.0) + reg)).unsqueeze(0)) @ vc.T).float()

    cov_x_inv = _cov_inv(x_tr)
    cov_p_inv = _cov_inv(p_tr)

    G = G_init.clone()
    U = U_init.clone()
    # Initialize `K_out` distinct router heads: head 0 = exact active-energy 1-hot `R_init`, heads 1..K-1 = top router PCs + deterministic orthogonal spread
    C_p = (p_tr.double().T @ p_tr.double()) / float(max(int(p_tr.shape[0]), 1))
    _, ev_p = torch.linalg.eigh(0.5 * (C_p + C_p.T))
    pcs_p = ev_p[:, -min(32, E):].flip(1).float()  # [E, 32]
    R_heads = [R_init.clone()]
    gen = torch.Generator(device=dev)
    gen.manual_seed(5100 + K_out)
    for k in range(1, K_out):
        # Mix deterministic random linear combination of top-32 router PCs so every head starts active on the river!
        coef = torch.randn((M, pcs_p.shape[1]), generator=gen, device=dev) * (1.0 / math.sqrt(pcs_p.shape[1]))
        rk = F.normalize(coef @ pcs_p.T, dim=-1) * 0.5
        R_heads.append(rk)
    R_all = torch.cat(R_heads, dim=0).contiguous()  # [K*M, E]
    del C_p, ev_p, pcs_p, R_heads

    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    G_exp = G.repeat(K_out, 1)
    U_exp = U.repeat(K_out, 1)
    D_all, best_d_rel = solve_D_fast_cholesky_or_cv(
        x_tr, p_tr, y_tr - F.linear(x_tr, w0), x_va, p_va, y_va - F.linear(x_va, w0),
        G_exp, U_exp, R_all, mirror_cap=mirror_cap, fixed_rel=1e-2 if KM > 9000 else None, chunk_n=chunk_n,
    )
    nl_tr = eval_multiout_uniswiglu(x_tr, p_tr, G, U, R_all, D_all, torch.zeros_like(w0), K_out, mirror_cap, chunk_n)
    nl_va = eval_multiout_uniswiglu(x_va, p_va, G, U, R_all, D_all, torch.zeros_like(w0), K_out, mirror_cap, chunk_n)
    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr - nl_tr, x_va, y_va - nl_va)
    best_va = eval_field_metrics(y_va, F.linear(x_va, w0) + nl_va)["r2"]
    best_st = (w0.clone(), D_all.clone(), G.clone(), U.clone(), R_all.clone())
    del nl_tr, nl_va, G_exp, U_exp

    def _pcg_shared_GU(mode: str, xs: torch.Tensor, prs: torch.Tensor, res_s: torch.Tensor) -> torch.Tensor:
        """Exact Tensor-Core Gauss-Newton PCG for shared `U` or `G` across all `K_out` heads!"""
        N = int(xs.shape[0])
        inv_N = 1.0 / float(max(N, 1))
        is_gn = (mode == "G_GN")
        x_sc = float(xs.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        X_tc = (xs / x_sc).to(tc_dt)
        D_k = D_all.view(Dout, K_out, M)  # [Dout, K, M]
        Gb, Ub, Rb = G.to(tc_dt), U.to(tc_dt), R_all.to(tc_dt)

        # Compute exact RHS `b [M, Din]` and diagonal preconditioner `h_diag [M]` via exact per-head summation!
        b = torch.zeros((M, Din), dtype=torch.float32, device=dev)
        h_diag = torch.zeros((M,), dtype=torch.float32, device=dev)
        # Cache effective per-sample per-neuron sensitivity `s_n [N, M]`? Wait: different heads have DIFFERENT `D_k`!
        # Exact Jacobian wrt `u_m`: `J_m(x_n) = sum_k d_{m,k} * (r_{m,k}^T p_n) * phi_m(x_n) * x_n^T`.
        # Cache `phi_cache [N, M]` (ONLY 1x M!) and `rp_cache [N, K, M]`? Better: recompute tiny `[nb, K, M]` in chunks (super fast!)
        d_k_sq = D_k.pow(2).sum(dim=0)  # [K, M]
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb, pb = xs[i0:i1].to(tc_dt), prs[i0:i1].to(tc_dt)
            gx = F.linear(xb, Gb).float()
            ux = F.linear(xb, Ub).float()
            rp = F.linear(pb, Rb).float().view(i1 - i0, K_out, M)
            if is_gn:
                cs, dcs = capped_silu_and_deriv(gx, mirror_cap)
                phi = dcs * ux
                pred_h = (rp * (cs * ux).unsqueeze(1)).reshape(i1 - i0, KM)
                h_sc = float(pred_h.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
                eb = res_s[i0:i1] - F.linear((pred_h / h_sc).to(tc_dt), D_all.to(tc_dt)).float() * h_sc
            else:
                phi = capped_silu(gx, mirror_cap)
                eb = res_s[i0:i1]
            # Project residual onto all `K*M` heads: `ed [nb, K, M]`
            e_sc = float(eb.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
            d_sc = float(D_all.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
            ed = ((eb / e_sc).to(tc_dt) @ (D_all / d_sc).to(tc_dt)).float() * (e_sc * d_sc)
            ed = ed.view(i1 - i0, K_out, M)
            w_m = (ed * rp).sum(dim=1) * phi  # [nb, M]
            w_sc = float(w_m.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
            b.add_(((w_m / w_sc).to(tc_dt).T @ X_tc[i0:i1]).float() * (w_sc * x_sc))
            h_diag.add_(((rp.pow(2) * d_k_sq.unsqueeze(0)).sum(dim=1) * phi.pow(2)).sum(dim=0))
            del gx, ux, rp, phi, eb, ed, w_m
        b.mul_(inv_N)
        h_diag.mul_(inv_N)
        reg_m = (float(lam_rel) * h_diag).clamp_min(1e-8)
        pre_m = 1.0 / (h_diag + reg_m).clamp_min(1e-8)
        d_sc = float(D_all.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        D_tc = (D_all / d_sc).to(tc_dt)

        def _mv(V: torch.Tensor) -> torch.Tensor:
            out = V * reg_m.unsqueeze(1)
            v_sc = float(V.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            V_tc = (V / v_sc).to(tc_dt)
            sc_in = v_sc * x_sc
            for i0 in range(0, N, chunk_n):
                i1 = min(i0 + chunk_n, N)
                xb, pb = xs[i0:i1].to(tc_dt), prs[i0:i1].to(tc_dt)
                gx = F.linear(xb, Gb).float()
                rp = F.linear(pb, Rb).float().view(i1 - i0, K_out, M)
                if is_gn:
                    _, dcs = capped_silu_and_deriv(gx, mirror_cap)
                    phi = dcs * F.linear(xb, Ub).float()
                else:
                    phi = capped_silu(gx, mirror_cap)
                vx = F.linear(X_tc[i0:i1], V_tc).float() * phi  # [nb, M]
                hz = (rp * vx.unsqueeze(1)).reshape(i1 - i0, KM)
                h_sc = float(hz.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
                hd = F.linear((hz / h_sc).to(tc_dt), D_tc)  # [nb, Dout]
                hd_sc = float(hd.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
                ed = ((hd / hd_sc) @ D_tc).float() * (hd_sc * h_sc * d_sc * d_sc)
                wm = (ed.view(i1 - i0, K_out, M) * rp).sum(dim=1) * phi
                w_sc = float(wm.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
                out.add_(((wm / w_sc).to(tc_dt).T @ X_tc[i0:i1]).float() * (w_sc * sc_in * x_sc * inv_N))
            return out

        A = torch.zeros((M, Din), dtype=torch.float32, device=dev)
        r = b.clone()
        z = (r * pre_m.unsqueeze(1)) @ cov_x_inv
        p = z.clone()
        rz = float((r * z).sum().item())
        for _ in range(n_cg):
            Ap = _mv(p)
            pAp = float((p * Ap).sum().item())
            if pAp <= 1e-16:
                break
            alpha = rz / pAp
            A.add_(p, alpha=alpha)
            r.add_(Ap, alpha=-alpha)
            z = (r * pre_m.unsqueeze(1)) @ cov_x_inv
            rz_new = float((r * z).sum().item())
            if rz_new <= 1e-12 * max(rz, 1e-12):
                break
            p.mul_(rz_new / max(rz, 1e-16)).add_(z)
            rz = rz_new
        return (G + A) if is_gn else A

    for sw in range(n_sweeps):
        if extra_batch_fn is not None:
            xe, pe, ye = extra_batch_fn(sw + 1)
            xs, prs, ys = torch.cat([x_tr, xe], dim=0), torch.cat([p_tr, pe], dim=0), torch.cat([y_tr, ye], dim=0)
            del xe, pe, ye
        else:
            xs, prs, ys = x_tr, p_tr, y_tr
        res_s = ys - F.linear(xs, w0)

        # 1. Exact PCG update for ALL `K_out * M` router rows simultaneously!
        G_exp = G.repeat(K_out, 1)
        U_exp = U.repeat(K_out, 1)
        R_try = pcg_fast_cached_tensorcore("R", prs, xs, prs, res_s, G_exp, U_exp, R_all, D_all, cov_p_inv, mirror_cap=mirror_cap, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        rn = R_try.norm(dim=-1).clamp_min(1e-6)
        R_all = R_try / rn.unsqueeze(1)
        D_all = D_all * rn.unsqueeze(0)
        del G_exp, U_exp, R_try, rn

        # 2. Exact shared `U` PCG update across all `K_out` heads!
        U_try = _pcg_shared_GU("U", xs, prs, res_s)
        un = U_try.norm(dim=-1).clamp_min(1e-6)
        U = U_try / un.unsqueeze(1)
        D_all = (D_all.view(Dout, K_out, M) * un.view(1, 1, M)).reshape(Dout, KM)
        del U_try, un

        # 3. Exact shared `G` Gauss-Newton PCG update + line search!
        G_raw = _pcg_shared_GU("G_GN", xs, prs, res_s)
        dG = G_raw - G
        best_gc, best_gm = G, float("inf")
        for eta in (1.0, 0.5, 0.25):
            Gc = G + eta * dG
            pv = eval_multiout_uniswiglu(x_va, p_va, Gc, U, R_all, D_all, w0, K_out, mirror_cap, chunk_n)
            mv = float((y_va - pv).pow(2).sum().item())
            if mv < best_gm:
                best_gm, best_gc = mv, Gc
        G = best_gc

        # 4. Exact fast Cholesky D_all solve + W0 refresh!
        G_exp = G.repeat(K_out, 1)
        U_exp = U.repeat(K_out, 1)
        D_all, best_d_rel = solve_D_fast_cholesky_or_cv(
            xs, prs, ys - F.linear(xs, w0), x_va, p_va, y_va - F.linear(x_va, w0),
            G_exp, U_exp, R_all, mirror_cap=mirror_cap, fixed_rel=best_d_rel, chunk_n=chunk_n,
        )
        del G_exp, U_exp
        nl_s = eval_multiout_uniswiglu(xs, prs, G, U, R_all, D_all, torch.zeros_like(w0), K_out, mirror_cap, chunk_n)
        nl_v = eval_multiout_uniswiglu(x_va, p_va, G, U, R_all, D_all, torch.zeros_like(w0), K_out, mirror_cap, chunk_n)
        w0, _ = solve_ridge_eigen_cv(xs, ys - nl_s, x_va, y_va - nl_v)
        r2_va = eval_field_metrics(y_va, F.linear(x_va, w0) + nl_v)["r2"]
        if r2_va > best_va:
            best_va = r2_va
            best_st = (w0.clone(), D_all.clone(), G.clone(), U.clone(), R_all.clone())
        del nl_s, nl_v, res_s
        if extra_batch_fn is not None:
            del xs, prs, ys

    w0_b, D_b, G_b, U_b, R_b = best_st
    n_params = Dout * Din + M * (2 * Din + K_out * (Dout + E))
    return {
        "w0": w0_b,
        "D_all": D_b,
        "G": G_b,
        "U": U_b,
        "R_all": R_b,
        "K_out": K_out,
        "n_params_M": round(n_params / 1e6, 2),
        "time_s": round(time.time() - t0, 2),
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(51)
    N, D, E, M, K = 1000, 24, 12, 16, 2
    x = torch.randn(N, D)
    p = F.softmax(torch.randn(N, E), dim=-1)
    G_t, U_t = torch.randn(M, D) * 0.4, torch.randn(M, D) * 0.4
    R_t = torch.randn(K * M, E) * 0.5
    D_t = torch.randn(D, K * M) * 0.3
    W_t = torch.randn(D, D) * 0.1
    y = eval_multiout_uniswiglu(x, p, G_t, U_t, R_t, D_t, W_t, K_out=K, mirror_cap=0.0)
    fit = fit_multiout_uniswiglu(x[:800], p[:800], y[:800], x[800:], p[800:], y[800:], G_t + 0.05 * torch.randn_like(G_t), U_t + 0.05 * torch.randn_like(U_t), R_t[:M], K_out=K, mirror_cap=0.0, n_sweeps=3, n_cg=6)
    p1 = eval_multiout_uniswiglu(x[800:], p[800:], fit["G"], fit["U"], fit["R_all"], fit["D_all"], fit["w0"], K_out=K, mirror_cap=0.0)
    p2 = eval_multiout_uniswiglu(x[800:], p[800:], fit["G"], fit["U"], fit["R_all"], fit["D_all"], fit["w0"], K_out=K, mirror_cap=0.0)
    r2 = eval_field_metrics(y[800:], p1)["r2"]
    det = float((p1 - p2).abs().max().item())
    dc = float(eval_multiout_uniswiglu(torch.zeros(4, D), p[:4], fit["G"], fit["U"], fit["R_all"], fit["D_all"], fit["w0"], K_out=K, mirror_cap=0.0).abs().max().item())
    assert r2 > 0.80 and det == 0.0 and dc == 0.0, f"MultiOut smoke failed: r2={r2} det={det} dc={dc}"
    print(f"[iter51 SMOKE PASS] MultiOut(K=2) R2={r2:.4f} det={det} no_dc={dc}!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter51_soft075_wide_and_multiout_xray.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        if p["axis"] != "trivia_trap":
            if len(s) > 4:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True

    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B_rv = int(ids_all.shape[0])

    test_layers = [2, 15]
    x_tr_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    x_va_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    x_od_L: Dict[int, List[torch.Tensor]] = {L: [] for L in test_layers}
    raw_sq_L: Dict[int, float] = {L: 0.0 for L in test_layers}
    raw_cnt_L: Dict[int, int] = {L: 0 for L in test_layers}
    for i0 in range(0, B_rv, 16):
        i1 = min(i0 + 16, B_rv)
        ro = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=test_layers)
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= 4:
                continue
            for L in test_layers:
                xm = ro["m_in"][L][bi, 4:sl].float().cpu()
                ym = ro["moe_out"][L][bi, 4:sl].float()
                if di < 64:
                    raw_sq_L[L] += float(ym.pow(2).sum().item())
                    raw_cnt_L[L] += int(ym.numel())
                if di < n_tr_d:
                    x_tr_L[L].append(xm)
                elif di < n_tr_d + n_va_d:
                    x_va_L[L].append(xm)
                else:
                    x_od_L[L].append(xm)
        del ro
    ro_p = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=test_layers)
    x_rb_L = {L: ro_p["m_in"][L][is_reas_body].float().to(dev) for L in test_layers}
    x_rd_L = {L: ro_p["m_in"][L][is_reas_dec].float().to(dev) for L in test_layers}
    del ro_p
    torch.cuda.empty_cache()
    print(f"[iter51] Collected clean river + probe states in {time.time() - t_all:.1f}s!", flush=True)

    results: Dict[str, Any] = {}
    cases = [
        (15, "Soft_T0.50", 0.50),
        (15, "Soft_T0.75", 0.75),
        (2, "Soft_T0.50", 0.50),
        (2, "Soft_T0.75", 0.75),
    ]
    for L_cur, tname, ttemp in cases:
        ckey = f"L{L_cur:02d}_{tname}"
        print(f"\n=== {ckey} (EXACT ~42.6M ABOVE-W0 ISO-PARAM BAKE-OFF!) ===", flush=True)
        x_tr = torch.cat(x_tr_L[L_cur], dim=0).to(dev)
        x_va = torch.cat(x_va_L[L_cur], dim=0).to(dev)
        x_od = torch.cat(x_od_L[L_cur], dim=0).to(dev)
        x_rb, x_rd = x_rb_L[L_cur], x_rd_L[L_cur]
        chunks_L = _dequant_chunks(engine.moe_nf4[L_cur], dev)
        rw_L = engine.layers[L_cur].mlp.gate.weight
        rw_f = rw_L.float()
        mu_L, S_half_L = build_river_geometry(x_tr)
        r_raw_L = math.sqrt(max(raw_sq_L[L_cur] / max(raw_cnt_L[L_cur], 1), 1e-12))

        sc_t = min(10.0, max(0.5, r_raw_L / float(eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", ttemp, None, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
        pfn = lambda xx, _tt=ttemp: F.softmax(F.linear(xx, rw_f) / _tt, dim=-1)
        tfn = lambda xx, _tt=ttemp, _sc=sc_t: eval_chunks_mode(chunks_L, xx, rw_L, "soft", _tt, None, _sc)

        y_tr, y_va, y_od = tfn(x_tr), tfn(x_va), tfn(x_od)
        y_rb, y_rd = tfn(x_rb), tfn(x_rd)
        p_tr, p_va, p_od, p_rb, p_rd = pfn(x_tr), pfn(x_va), pfn(x_od), pfn(x_rb), pfn(x_rd)

        def _extra_fn(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=5151 + L_cur * 100 + sw)
            return xe, pfn(xe), tfn(xe)

        c_rec: Dict[str, Any] = {}

        def _report(mname: str, params_M: float, sec: float, p_od_m: torch.Tensor, p_rb_m: torch.Tensor, p_rd_m: torch.Tensor) -> None:
            m_od = eval_field_metrics(y_od, p_od_m)
            m_rb = eval_field_metrics(y_rb, p_rb_m)
            m_rd = eval_field_metrics(y_rd, p_rd_m)
            c_rd = eval_centered_metrics(y_rd, p_rd_m)
            print(
                f"  [{mname:42s}] {params_M:5.1f}M {sec:5.1f}s | CalOOD={m_od['r2']:.4f} (cos={m_od['cos']:.4f}) | "
                f"Body={m_rb['r2']:.4f} | ReasDec={m_rd['r2']:.4f} (dCos={c_rd['cos_delta']:.4f})",
                flush=True,
            )
            c_rec[mname] = {
                "params_M": params_M,
                "time_s": round(sec, 1),
                "cal_ood_r2": round(m_od["r2"], 4),
                "cal_ood_cos": round(m_od["cos"], 4),
                "body_r2": round(m_rb["r2"], 4),
                "reas_dec_r2": round(m_rd["r2"], 4),
                "reas_dec_cos_delta": round(c_rd["cos_delta"], 4),
            }

        # Pre-select top 17,408 active-energy neurons once for all methods!
        G17, U17, R17 = select_top_swiglu_full256_init(chunks_L, x_tr[:8192], p_tr[:8192], M=17408, mirror_cap=0.0)

        # M0: Baseline UniSwiGLU M=6,656 (46.8M incl W0)
        t_m = time.time()
        fit_m0 = fit_uniswiglu_fast_tc(x_tr, p_tr, y_tr, x_va, p_va, y_va, G17[:6656], U17[:6656], R17[:6656], mirror_cap=0.0, n_sweeps=4, n_cg=6, extra_batch_fn=_extra_fn)
        t_m0 = time.time() - t_m
        _report(
            "M0_UniSwiGLU_M6656",
            46.8,
            t_m0,
            _eval_uniswiglu_chunks(x_od, p_od, fit_m0["G"], fit_m0["U"], fit_m0["R"], fit_m0["D_mat"], fit_m0["w0"], 0.0),
            _eval_uniswiglu_chunks(x_rb, p_rb, fit_m0["G"], fit_m0["U"], fit_m0["R"], fit_m0["D_mat"], fit_m0["w0"], 0.0),
            _eval_uniswiglu_chunks(x_rd, p_rd, fit_m0["G"], fit_m0["U"], fit_m0["R"], fit_m0["D_mat"], fit_m0["w0"], 0.0),
        )

        # M0b: + C1_RouterThresh (`+1.7M`, Iter 49 winner!)
        t_m = time.time()
        fit_m0b = fit_router_thresh_refinement(x_tr, p_tr, y_tr, x_va, p_va, y_va, fit_m0, mirror_cap=0.0, n_sweeps=2, n_cg=6, extra_batch_fn=_extra_fn)
        _report(
            "M0b_UniSwiGLU_M6656_plus_C1_RouterThresh",
            48.5,
            t_m0 + (time.time() - t_m),
            eval_router_thresh_uniswiglu(x_od, p_od, fit_m0b["G"], fit_m0b["U"], fit_m0b["R"], fit_m0b["R_g"], fit_m0b["D_mat"], fit_m0b["w0"], 0.0),
            eval_router_thresh_uniswiglu(x_rb, p_rb, fit_m0b["G"], fit_m0b["U"], fit_m0b["R"], fit_m0b["R_g"], fit_m0b["D_mat"], fit_m0b["w0"], 0.0),
            eval_router_thresh_uniswiglu(x_rd, p_rd, fit_m0b["G"], fit_m0b["U"], fit_m0b["R"], fit_m0b["R_g"], fit_m0b["D_mat"], fit_m0b["w0"], 0.0),
        )
        del fit_m0, fit_m0b
        torch.cuda.empty_cache()

        # M1: SubspaceWide r512->o768 M=17,408 (42.5M total — ZERO-OOM Cholesky!)
        fit_m1 = fit_subspace_wide_uniswiglu(x_tr, p_tr, y_tr, x_va, p_va, y_va, G17, U17, R17, r_in=512, r_out=768, mirror_cap=0.0, n_sweeps=3, n_cg=6, extra_batch_fn=_extra_fn)
        _report(
            "M1_SubspaceWide_r512_o768_M17408",
            fit_m1["n_params_M"],
            fit_m1["time_s"],
            eval_subspace_wide_uniswiglu(x_od, p_od, fit_m1, 0.0),
            eval_subspace_wide_uniswiglu(x_rb, p_rb, fit_m1, 0.0),
            eval_subspace_wide_uniswiglu(x_rd, p_rd, fit_m1, 0.0),
        )
        del fit_m1
        torch.cuda.empty_cache()

        # M2: SubspaceWide r768->o1024 M=13,312 (46.8M total — 80% spectral ceiling + 2.0x MORE neurons!)
        fit_m2 = fit_subspace_wide_uniswiglu(x_tr, p_tr, y_tr, x_va, p_va, y_va, G17[:13312], U17[:13312], R17[:13312], r_in=768, r_out=1024, mirror_cap=0.0, n_sweeps=3, n_cg=6, extra_batch_fn=_extra_fn)
        _report(
            "M2_SubspaceWide_r768_o1024_M13312",
            fit_m2["n_params_M"],
            fit_m2["time_s"],
            eval_subspace_wide_uniswiglu(x_od, p_od, fit_m2, 0.0),
            eval_subspace_wide_uniswiglu(x_rb, p_rb, fit_m2, 0.0),
            eval_subspace_wide_uniswiglu(x_rd, p_rd, fit_m2, 0.0),
        )
        del fit_m2
        torch.cuda.empty_cache()

        # M3: MultiOut K=2, M=4,896 (46.8M total — 100% FULL-2048-D, 9,792 router-gated output paths!)
        fit_m3 = fit_multiout_uniswiglu(x_tr, p_tr, y_tr, x_va, p_va, y_va, G17[:4896], U17[:4896], R17[:4896], K_out=2, mirror_cap=0.0, n_sweeps=3, n_cg=6, extra_batch_fn=_extra_fn)
        _report(
            "M3_MultiOut_K2_M4896_Full2048",
            fit_m3["n_params_M"],
            fit_m3["time_s"],
            eval_multiout_uniswiglu(x_od, p_od, fit_m3["G"], fit_m3["U"], fit_m3["R_all"], fit_m3["D_all"], fit_m3["w0"], 2, 0.0),
            eval_multiout_uniswiglu(x_rb, p_rb, fit_m3["G"], fit_m3["U"], fit_m3["R_all"], fit_m3["D_all"], fit_m3["w0"], 2, 0.0),
            eval_multiout_uniswiglu(x_rd, p_rd, fit_m3["G"], fit_m3["U"], fit_m3["R_all"], fit_m3["D_all"], fit_m3["w0"], 2, 0.0),
        )
        del fit_m3
        torch.cuda.empty_cache()

        # M4: MultiOut K=4, M=3,200 (46.8M total — 100% FULL-2048-D, 12,800 router-gated output paths!)
        fit_m4 = fit_multiout_uniswiglu(x_tr, p_tr, y_tr, x_va, p_va, y_va, G17[:3200], U17[:3200], R17[:3200], K_out=4, mirror_cap=0.0, n_sweeps=3, n_cg=6, extra_batch_fn=_extra_fn)
        _report(
            "M4_MultiOut_K4_M3200_Full2048",
            fit_m4["n_params_M"],
            fit_m4["time_s"],
            eval_multiout_uniswiglu(x_od, p_od, fit_m4["G"], fit_m4["U"], fit_m4["R_all"], fit_m4["D_all"], fit_m4["w0"], 4, 0.0),
            eval_multiout_uniswiglu(x_rb, p_rb, fit_m4["G"], fit_m4["U"], fit_m4["R_all"], fit_m4["D_all"], fit_m4["w0"], 4, 0.0),
            eval_multiout_uniswiglu(x_rd, p_rd, fit_m4["G"], fit_m4["U"], fit_m4["R_all"], fit_m4["D_all"], fit_m4["w0"], 4, 0.0),
        )
        del fit_m4
        torch.cuda.empty_cache()

        # M5: Full-2048 Scaling Check M=9,216 (63.2M total — uses fast Cholesky > 9000!)
        t_m = time.time()
        fit_m5 = fit_uniswiglu_fast_tc(x_tr, p_tr, y_tr, x_va, p_va, y_va, G17[:9216], U17[:9216], R17[:9216], mirror_cap=0.0, n_sweeps=3, n_cg=6, extra_batch_fn=_extra_fn)
        _report(
            "M5_Full2048_Wide_M9216",
            63.2,
            time.time() - t_m,
            _eval_uniswiglu_chunks(x_od, p_od, fit_m5["G"], fit_m5["U"], fit_m5["R"], fit_m5["D_mat"], fit_m5["w0"], 0.0),
            _eval_uniswiglu_chunks(x_rb, p_rb, fit_m5["G"], fit_m5["U"], fit_m5["R"], fit_m5["D_mat"], fit_m5["w0"], 0.0),
            _eval_uniswiglu_chunks(x_rd, p_rd, fit_m5["G"], fit_m5["U"], fit_m5["R"], fit_m5["D_mat"], fit_m5["w0"], 0.0),
        )
        del fit_m5, G17, U17, R17, x_tr, x_va, x_od, y_tr, y_va, y_od, y_rb, y_rd, p_tr, p_va, p_od, p_rb, p_rd, chunks_L
        torch.cuda.empty_cache()
        results[ckey] = c_rec

    payload = {
        "phase": "iter51_soft075_wide_and_multiout_xray",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "results": results,
    }
    _atomic_json_save(out_json, payload)
    print(f"\n[iter51] COMPLETE in {(time.time() - t_all)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
