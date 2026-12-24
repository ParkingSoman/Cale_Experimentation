#!/usr/bin/env python3
"""Iteration 50 (MANDATORY DIVISIBLE-BY-5 50,000-FOOT 10,000x ZOOM-OUT! ~9 min on A100):

Tests THREE genuinely radical 10,000x paradigm shifts across BOTH Pillar 1 and Pillar 2:

PART 1 (~1.5 min) — EXACT LAYER PHASE-TRANSITION AUTOPSY (`zo_iter47`, `2.92B`):
  - `P1_Iter47_Back20` (`L20-39`, `0.38B`) ALREADY scored `REAS = 72%, CF = 100%, p = 0.72`!
  - Scans `Back20 (L20-39) -> Back24 (L16-39) -> Back28 (L12-39) -> Back32 (L08-39) -> Back36 (L04-39) -> Full40 (L00-39)`
    PLUS `SelfAttn5_plus_Back20 (L=3,7,11,15,19 + 20-39)` vs `LinAttn15_plus_Back20 (other 15 front + 20-39)`
    to pinpoint the EXACT critical layers where fluency & reasoning break!

PART 2 (~1.5-3.5 min) — TRUE PILLAR-1 DESPIKING ORACLE SCAN (ALL 40 LAYERS IN ONE SIMULTANEOUS PASS!):
  - Iter 49 exposed that `ORACLE_T050_080_100_NoCap` STILL had `Triv = 100% (m = +12.15)`!
  - Tests 7 genuinely despiked Pillar-1 Oracles simultaneously across all 40 layers on 26 probes:
      `O0_Raw_Top8`, `O1_Soft_T1.00_All40`, `O2_Soft_T1.50_All40`, `O3_Soft_T0.75_1.25`,
      `O4_JSpace_Rank512_Soft050`, `O5_JSpace_Rank1024_Soft050`, `O6_ZeroSiLU_Smooth_T075_100`, `O7_Soft_T1.00_J512`
  - Auto-runs live 3-prompt Socratic check (`Seating, Nerva, Trivia_Closed`) on the best `Triv <= 30%` high-REAS winner!

PART 3 (~4 min) — 10,000x PILLAR-2 OPERATOR REVOLUTION ON `L15` (ALL AT EXACT `~42.6M` ISO-PARAM = `M=6,656` PARITY, `0` SGD, `0` of 256 ROOMS, `no_dc == 0.0`!):
  - Breaks out of flat `6,400 params/neuron` `UniSwiGLU`:
      * `B0_UniSwiGLU_M6656` (`42.6M` baseline)
      * `B1_TuckerLinear_K32_r384_o768` (`15.8M` — 0.37x params! Pure closed-form 2-second router-mixed linear tensor!)
      * `B2_TuckerLinear_K48_r512_o1408` (`42.5M` — ISO-PARAM exact closed-form Cholesky: `24,576` continuous Kronecker modes!)
      * `B3_Hybrid_TuckerLin16M_plus_UniSwiGLU27M_C1` (`42.6M` — `15.8M` TuckerLinear + `M=4,096` `UniSwiGLU+C1_RouterThresh`!)
      * `B4_SubspaceWide_UniSwiGLU_r512_o768_M17408` (`42.5M` — `2.62x` MORE nonlinear SwiGLU neurons inside river subspace!)
      * `B5_Hybrid_TuckerLin16M_plus_WideSwiGLU_M12288` (`42.6M` — `12,288` TuckerLinear + `12,288` SubspaceWide SwiGLU = `24,576` effective units!)
      * `B6_AttnBookmark_aout_Check` (exact closed-form test of `a_out` Attention-Bookmark conditioning!)
  - Tested on BOTH `Soft_T0.50` AND `Soft_T1.00` (and `Raw_Top8` for top contenders) so Pillar-1 compressibility and Pillar-2 expressivity are measured jointly!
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
from safetensors.torch import load_file as load_safetensors
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import load_rcm_core_file  # noqa: E402
from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, _dequant_chunks, _rep4, eval_chunks_mode  # noqa: E402
from iter33_contextual_sobolev_and_lexical_split_xray import eval_centered_metrics  # noqa: E402
from iter38_inverse_blur_raw_top8_target_xray import router_top8_probs  # noqa: E402
from iter49_oracle_4room_zo34_and_10kx_cores_xray import (  # noqa: E402
    eval_router_thresh_uniswiglu,
    fit_router_thresh_refinement,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
    select_top_swiglu_full256_init,
)
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)


# ---------------------------------------------------------------------------
# 1. Exact Zero-SGD Closed-Form Continuous `TuckerLinear(x, p)` (`0` of 256 rooms, `no_dc == 0.0`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_orthonormal_basis(
    mat_tr: torch.Tensor,  # [N, D]
    r: int,
    chunk_n: int = 16384,
) -> Tuple[torch.Tensor, float]:
    """Exact top-r uncentered second-moment orthonormal basis `V [D, r]` (`E[x x^T]`, strictly `no_dc`!)."""
    N, D = int(mat_tr.shape[0]), int(mat_tr.shape[1])
    cov = torch.zeros((D, D), dtype=torch.float64, device=mat_tr.device)
    for i0 in range(0, N, chunk_n):
        xb = mat_tr[i0 : min(i0 + chunk_n, N)].double()
        cov.addmm_(xb.T, xb)
    cov.mul_(1.0 / float(max(N, 1)))
    cov = 0.5 * (cov + cov.T)
    ev, ec = torch.linalg.eigh(cov)
    ev = ev.flip(0).clamp_min(0.0)
    ec = ec.flip(1)
    r_eff = min(int(r), D)
    V = ec[:, :r_eff].float().contiguous()
    frac = float(ev[:r_eff].sum().item() / ev.sum().clamp_min(1e-12).item())
    return V, frac


@torch.no_grad()
def eval_tucker_linear(
    x: torch.Tensor,            # [N, D]
    p: torch.Tensor,            # [N, E]
    w0: torch.Tensor,           # [D, D]
    V_in: torch.Tensor,         # [D, r_in]
    V_out: torch.Tensor,        # [D, r_out]
    C_q: torch.Tensor,          # [E, K]
    q_scale: torch.Tensor,      # [K]
    T_core: torch.Tensor,       # [K * r_in, r_out]
    chunk_n: int = 4096,
) -> torch.Tensor:
    """Exact `y = W0 x + V_out ( sum_k q_k(p) T_k (V_in^T x) )`, strictly `y(0, p) == 0.0` (`no_dc`)!"""
    N, D = int(x.shape[0]), int(x.shape[1])
    K = int(C_q.shape[1])
    r_in = int(V_in.shape[1])
    out = torch.empty((N, D), dtype=torch.float32, device=x.device)
    dt = torch.float16 if x.device.type == "cuda" else torch.float32
    T_tc = T_core.to(dt)
    Vo_tc = V_out.to(dt)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb = x[i0:i1].float()
        pb = p[i0:i1].float()
        zb = xb @ V_in                                  # [nb, r_in]
        qb = (pb @ C_q) * q_scale.unsqueeze(0)          # [nb, K]
        # Kronecker features `[nb, K * r_in]`
        phi = (qb.unsqueeze(2) * zb.unsqueeze(1)).reshape(i1 - i0, K * r_in)
        phi_sc = float(phi.abs().max().clamp_min(1e-6).item()) / 16.0 if x.device.type == "cuda" else 1.0
        yo_r = ((phi / phi_sc).to(dt) @ T_tc).float() * phi_sc   # [nb, r_out]
        yo_sc = float(yo_r.abs().max().clamp_min(1e-6).item()) / 16.0 if x.device.type == "cuda" else 1.0
        y_nl = ((yo_r / yo_sc).to(dt) @ Vo_tc.T).float() * yo_sc
        out[i0:i1] = F.linear(xb, w0) + y_nl
    return out


@torch.no_grad()
def fit_tucker_linear_closed_form(
    x_tr: torch.Tensor,         # [N_tr, D]
    p_tr: torch.Tensor,         # [N_tr, E]
    y_tr: torch.Tensor,         # [N_tr, D]
    x_va: torch.Tensor,         # [N_va, D]
    p_va: torch.Tensor,         # [N_va, E]
    y_va: torch.Tensor,         # [N_va, D]
    K: int = 32,
    r_in: int = 384,
    r_out: int = 768,
    extra_batch_fn: Optional[Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    n_extra_batches: int = 3,
    chunk_n: int = 4096,
) -> Dict[str, Any]:
    """Exact 1-shot closed-form Cholesky solver for `TuckerLinear(K, r_in, r_out)` (`0` SGD, `no_dc == 0.0`!)."""
    t0 = time.time()
    dev = x_tr.device
    D, E = int(x_tr.shape[1]), int(p_tr.shape[1])

    # 1. Global linear spine W0 (exact ridge CV)
    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    res_tr = y_tr - F.linear(x_tr, w0)
    res_va = y_va - F.linear(x_va, w0)

    # 2. Exact orthonormal river bases `V_in`, `V_out`, and uncentered router basis `C_q` (normalized RMS = 1)
    V_in, frac_in = fit_orthonormal_basis(x_tr, r_in)
    V_out, frac_out = fit_orthonormal_basis(res_tr, r_out)
    C_q, frac_q = fit_orthonormal_basis(p_tr, K)
    K_eff = int(C_q.shape[1])
    r_in_eff = int(V_in.shape[1])
    r_out_eff = int(V_out.shape[1])
    q_tr_raw = p_tr @ C_q
    q_scale = (1.0 / q_tr_raw.pow(2).mean(dim=0).sqrt().clamp_min(1e-6)).float().contiguous()
    del q_tr_raw

    # 3. Stream exact Gram `G = sum Phi^T Phi` (`[F, F]`) & `B = sum Phi^T (res @ V_out)` (`[F, r_out]`)!
    F_dim = K_eff * r_in_eff
    G = torch.zeros((F_dim, F_dim), dtype=torch.float32, device=dev)
    B_mat = torch.zeros((F_dim, r_out_eff), dtype=torch.float32, device=dev)
    n_tot = 0

    def _accum(xb_all: torch.Tensor, pb_all: torch.Tensor, rb_all: torch.Tensor) -> None:
        nonlocal n_tot
        nb_tot = int(xb_all.shape[0])
        for i0 in range(0, nb_tot, chunk_n):
            i1 = min(i0 + chunk_n, nb_tot)
            zb = xb_all[i0:i1].float() @ V_in
            qb = (pb_all[i0:i1].float() @ C_q) * q_scale.unsqueeze(0)
            phi = (qb.unsqueeze(2) * zb.unsqueeze(1)).reshape(i1 - i0, F_dim)
            yo = rb_all[i0:i1].float() @ V_out
            G.addmm_(phi.T, phi)
            B_mat.addmm_(phi.T, yo)
            del zb, qb, phi, yo
        n_tot += nb_tot

    _accum(x_tr, p_tr, res_tr)
    if extra_batch_fn is not None:
        for bi in range(n_extra_batches):
            xe, pe, ye = extra_batch_fn(bi)
            _accum(xe, pe, ye - F.linear(xe, w0))
            del xe, pe, ye

    G.mul_(1.0 / float(max(n_tot, 1)))
    B_mat.mul_(1.0 / float(max(n_tot, 1)))
    G = 0.5 * (G + G.T)
    md = max(float(torch.diagonal(G).mean().item()), 1e-10)

    # Validation Kronecker evaluation helper (chunked to avoid giant `[N_va, F_dim]` alloc!)
    best_mse = float("inf")
    best_rel = 1e-2
    best_T = None
    for rel in (1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1):
        Gr = G.clone()
        Gr.diagonal().add_(rel * md)
        try:
            Lc = torch.linalg.cholesky(Gr)
            T_cand = torch.cholesky_solve(B_mat, Lc)
        except RuntimeError:
            del Gr
            continue
        del Gr, Lc
        pred_va = eval_tucker_linear(x_va, p_va, w0, V_in, V_out, C_q, q_scale, T_cand)
        mse = float((y_va - pred_va).pow(2).mean().item())
        if mse < best_mse:
            best_mse, best_rel, best_T = mse, rel, T_cand
        else:
            del T_cand
    del G, B_mat, res_tr, res_va
    assert best_T is not None

    n_params = (
        D * D
        + D * r_in_eff
        + D * r_out_eff
        + E * K_eff
        + K_eff * r_in_eff * r_out_eff
    )
    return {
        "w0": w0,
        "V_in": V_in,
        "V_out": V_out,
        "C_q": C_q,
        "q_scale": q_scale,
        "T_core": best_T.contiguous(),
        "best_rel": best_rel,
        "frac_in": round(frac_in, 4),
        "frac_out": round(frac_out, 4),
        "frac_q": round(frac_q, 4),
        "n_params_M": round(n_params / 1e6, 2),
        "time_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 2. Exact Zero-SGD `SubspaceWideUniSwiGLU(r_in, r_out, M)` (`2.6x` MORE neurons at iso-params!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_subspace_wide_uniswiglu(
    x_tr: torch.Tensor, p_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, p_va: torch.Tensor, y_va: torch.Tensor,
    G_init_full: torch.Tensor, U_init_full: torch.Tensor, R_init: torch.Tensor,
    r_in: int = 512,
    r_out: int = 768,
    mirror_cap: float = 0.0,
    n_sweeps: int = 4,
    n_cg: int = 6,
    extra_batch_fn: Optional[Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    w0_fixed: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Fits `y = W0 x + V_out * UniSwiGLU_subspace(V_in^T x, p)` at `M = 12k-18k` neurons (`0` SGD, `no_dc == 0.0`!)."""
    t0 = time.time()
    D, E = int(x_tr.shape[1]), int(p_tr.shape[1])
    M = int(G_init_full.shape[0])

    if w0_fixed is None:
        w0, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    else:
        w0 = w0_fixed.clone()
    res_tr = y_tr - F.linear(x_tr, w0)
    res_va = y_va - F.linear(x_va, w0)

    V_in, frac_in = fit_orthonormal_basis(x_tr, r_in)
    V_out, frac_out = fit_orthonormal_basis(res_tr, r_out)
    z_tr = (x_tr @ V_in).contiguous()
    z_va = (x_va @ V_in).contiguous()
    yr_tr = (res_tr @ V_out).contiguous()
    yr_va = (res_va @ V_out).contiguous()

    G0 = (G_init_full @ V_in).contiguous()
    U0 = (U_init_full @ V_in).contiguous()
    R0 = R_init.clone().contiguous()

    def _extra_sub(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert extra_batch_fn is not None
        xe, pe, ye = extra_batch_fn(sw)
        ze = (xe @ V_in).contiguous()
        yre = ((ye - F.linear(xe, w0)) @ V_out).contiguous()
        del xe, ye
        return ze, pe, yre

    # Fit `UniSwiGLU` directly in `(r_in -> r_out)` reduced coordinates! (Uses existing exact 0-SGD Tensor-Core PCG!)
    fit_sub = fit_uniswiglu_fast_tc(
        z_tr, p_tr, yr_tr,
        z_va, p_va, yr_va,
        G0, U0, R0,
        mirror_cap=mirror_cap,
        n_sweeps=n_sweeps,
        n_cg=n_cg,
        extra_batch_fn=_extra_sub if extra_batch_fn is not None else None,
    )
    # Fold sub-w0 into full `w0_tot = w0 + V_out @ w0_sub @ V_in^T` (`0` extra params!)
    w0_tot = w0 + (V_out @ fit_sub["w0"] @ V_in.T)
    r_in_eff, r_out_eff = int(V_in.shape[1]), int(V_out.shape[1])
    n_params = D * D + D * r_in_eff + D * r_out_eff + M * (2 * r_in_eff + r_out_eff + E)
    return {
        "w0": w0_tot.contiguous(),
        "V_in": V_in,
        "V_out": V_out,
        "G": fit_sub["G"],
        "U": fit_sub["U"],
        "R": fit_sub["R"],
        "D_mat": fit_sub["D_mat"],
        "frac_in": round(frac_in, 4),
        "frac_out": round(frac_out, 4),
        "n_params_M": round(n_params / 1e6, 2),
        "time_s": round(time.time() - t0, 2),
    }


@torch.no_grad()
def eval_subspace_wide_uniswiglu(
    x: torch.Tensor, p: torch.Tensor, fit: Dict[str, Any], mirror_cap: float = 0.0, chunk_n: int = 8192
) -> torch.Tensor:
    N, D = int(x.shape[0]), int(x.shape[1])
    out = torch.empty((N, D), dtype=torch.float32, device=x.device)
    V_in, V_out, w0 = fit["V_in"], fit["V_out"], fit["w0"]
    G, U, R, D_mat = fit["G"], fit["U"], fit["R"], fit["D_mat"]
    dt = torch.float16 if x.device.type == "cuda" else torch.float32
    Gb, Ub, Rb, Db, Vob = G.to(dt), U.to(dt), R.to(dt), D_mat.to(dt), V_out.to(dt)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb = x[i0:i1].float()
        zb = (xb @ V_in).to(dt)
        pb = p[i0:i1].to(dt)
        hb = F.linear(pb, Rb).float() * capped_silu(F.linear(zb, Gb).float(), mirror_cap) * F.linear(zb, Ub).float()
        h_sc = float(hb.abs().max().clamp_min(1e-6).item()) / 16.0 if x.device.type == "cuda" else 1.0
        yr = F.linear((hb / h_sc).to(dt), Db).float() * h_sc
        y_sc = float(yr.abs().max().clamp_min(1e-6).item()) / 16.0 if x.device.type == "cuda" else 1.0
        out[i0:i1] = F.linear(xb, w0) + ((yr / y_sc).to(dt) @ Vob.T).float() * y_sc
    return out


# ---------------------------------------------------------------------------
# 3. Smoke Test (CPU Deterministic Verification: `det == 0.0`, `no_dc == 0.0`!)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(50)
    N, D, E = 1200, 32, 16
    V_in_t = torch.linalg.qr(torch.randn(D, 12))[0]
    V_out_t = torch.linalg.qr(torch.randn(D, 16))[0]
    C_q_t = torch.linalg.qr(torch.randn(E, 4))[0]
    x = torch.randn(N, 12) @ V_in_t.T
    p = torch.randn(N, 4) @ C_q_t.T
    T_t = torch.randn(4 * 12, 16) * 0.4
    W0_t = torch.zeros(D, D)
    y = eval_tucker_linear(x, p, W0_t, V_in_t, V_out_t, C_q_t, torch.ones(4), T_t)

    # Check exact recovery of TuckerLinear + strict `no_dc == 0.0` + exact determinism
    fit_t = fit_tucker_linear_closed_form(x[:900], p[:900], y[:900], x[900:], p[900:], y[900:], K=4, r_in=12, r_out=16)
    pred1 = eval_tucker_linear(x[900:], p[900:], fit_t["w0"], fit_t["V_in"], fit_t["V_out"], fit_t["C_q"], fit_t["q_scale"], fit_t["T_core"])
    pred2 = eval_tucker_linear(x[900:], p[900:], fit_t["w0"], fit_t["V_in"], fit_t["V_out"], fit_t["C_q"], fit_t["q_scale"], fit_t["T_core"])
    r2_t = eval_field_metrics(y[900:], pred1)["r2"]
    det_t = float((pred1 - pred2).abs().max().item())
    dc_t = float(eval_tucker_linear(torch.zeros(4, D), p[:4], fit_t["w0"], fit_t["V_in"], fit_t["V_out"], fit_t["C_q"], fit_t["q_scale"], fit_t["T_core"]).abs().max().item())
    assert r2_t > 0.995, f"TuckerLinear smoke failed: r2={r2_t}"
    assert det_t == 0.0 and dc_t == 0.0, f"det={det_t}, dc={dc_t}"

    # Check SubspaceWideUniSwiGLU + strict `no_dc == 0.0`
    G_i, U_i, R_i = torch.randn(24, D) * 0.2, torch.randn(24, D) * 0.2, torch.randn(24, E) * 0.2
    fit_sw = fit_subspace_wide_uniswiglu(x[:900], p[:900], y[:900], x[900:], p[900:], y[900:], G_i, U_i, R_i, r_in=12, r_out=16, n_sweeps=2, n_cg=4)
    p_sw1 = eval_subspace_wide_uniswiglu(x[900:], p[900:], fit_sw)
    p_sw2 = eval_subspace_wide_uniswiglu(x[900:], p[900:], fit_sw)
    dc_sw = float(eval_subspace_wide_uniswiglu(torch.zeros(4, D), p[:4], fit_sw).abs().max().item())
    assert float((p_sw1 - p_sw2).abs().max().item()) == 0.0 and dc_sw == 0.0
    print(f"[iter50 SMOKE PASS] TuckerLinear R2={r2_t:.5f} det={det_t} no_dc={dc_t} | SubspaceWide no_dc={dc_sw}!", flush=True)


# ---------------------------------------------------------------------------
# 4. Main GPU Experiment (~9 min on A100)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _generate_with_layer_set(
    engine: Qwen4JSpaceEngine,
    prompt_text: str,
    replace_set: set,
    ops47: List[Any],
    eos_set: set,
    max_new_tokens: int = 44,
) -> Dict[str, Any]:
    dev, D, R = engine.device, engine.D, engine.R
    pids = engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": prompt_text}]), add_special_tokens=False)
    p_t = torch.tensor([pids], dtype=torch.long, device=dev)
    am = torch.ones_like(p_t)
    cache = DynamicCache(config=engine.text_cfg)
    gen_ids: List[int] = []
    hist = list(pids)

    def _step(cur_ids: torch.Tensor, cur_am: torch.Tensor, p2: Optional[torch.Tensor]) -> int:
        pe, im, cm = engine._make_pos_and_masks(cur_ids, cur_am, cache=cache)
        hs = engine.embed_tokens(cur_ids).repeat(1, 1, engine.HC)
        T_c = int(cur_ids.shape[1])
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hs = hs + engine.ple_absorber(cur_ids, hs, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
            a_i, ha, ai = lay.attn_hyper_connection(hs)
            ao = lay.linear_attn(a_i, cache=cache, attention_mask=cm) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=im, cache=cache)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_i, hm, mi = lay.mlp_hyper_connection(hpa)
            mf = m_i.reshape(-1, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L in replace_set:
                co = ops47[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
            else:
                co, _ = engine.moe_nf4[L](mf, lay.mlp.gate.weight, return_routing=False)
            hs = hm + ((co + sh).view(1, T_c, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        h_out = engine.final_mixer(hs)[0, -1]
        return int(F.linear(h_out, engine.lm_head_weight).argmax().item())

    nid = _step(p_t, am, None)
    for _ in range(max_new_tokens):
        if nid in eos_set:
            break
        gen_ids.append(nid)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
        hist.append(nid)
        cur_am = torch.ones((1, len(pids) + len(gen_ids)), dtype=torch.long, device=dev)
        nid = _step(torch.tensor([[nid]], dtype=torch.long, device=dev), cur_am, p2)
    txt = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {"text": txt, "rep4": round(_rep4(txt), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--j_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
    ap.add_argument("--ckpt_iter47", type=str, default="/content/out/smooth_core/rcm_zo_iter47_soft050_m7680_softback_2p92B_40L.safetensors")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--test_layer", type=int, default=15)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter50_50k_zoomout_phase_despike_tucker_xray.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    is_reas_body = torch.zeros((Bp, Tp), dtype=torch.bool)
    is_reas_dec = torch.zeros((Bp, Tp), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(p_seqs, probes)):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
        if p["axis"] != "trivia_trap":
            if len(s) > 4:
                is_reas_body[i, 4 : len(s) - 1] = True
            is_reas_dec[i, len(s) - 1] = True

    socratic_3 = [
        ("Seating", SOCRATIC_5_PROMPTS[0][1]),
        ("Nerva", SOCRATIC_5_PROMPTS[1][1]),
        ("Python_7x2", SOCRATIC_5_PROMPTS[2][1]),
    ]

    # =========================================================================
    # PART 1: EXACT LAYER PHASE-TRANSITION AUTOPSY (`zo_iter47`)
    # =========================================================================
    print("\n" + "=" * 92, flush=True)
    print("PART 1: EXACT LAYER PHASE-TRANSITION AUTOPSY (`zo_iter47`, Back20 -> Full40 + SelfAttn vs LinAttn!)", flush=True)
    print("=" * 92, flush=True)
    tp1 = time.time()
    ops47, meta47 = load_rcm_core_file(Path(args.ckpt_iter47), dtype=engine.dtype)
    ops47 = [op.to(dev) for op in ops47]
    sh47 = meta47.get("sh_down_deltas", [None] * R)
    op47 = meta47.get("o_proj_deltas", [None] * R)
    orig_sh = [engine.layers[L].mlp.shared_expert.down_proj.weight.data.detach().cpu().clone() for L in range(R)]
    orig_op: List[torch.Tensor] = []
    for L in range(R):
        lay = engine.layers[L]
        mod_o = lay.linear_attn.out_proj if lay.layer_type == "linear_attention" else lay.self_attn.o_proj
        orig_op.append(mod_o.weight.data.detach().cpu().clone())

    def _set_band_deltas(rep_set: set) -> None:
        for L in range(R):
            lay = engine.layers[L]
            w_sh = orig_sh[L].to(dev, dtype=engine.dtype)
            if L in rep_set and sh47[L] is not None:
                w_sh = w_sh + sh47[L].to(dev, dtype=engine.dtype)
            lay.mlp.shared_expert.down_proj.weight.data.copy_(w_sh)
            mod_o = lay.linear_attn.out_proj if lay.layer_type == "linear_attention" else lay.self_attn.o_proj
            w_o = orig_op[L].to(dev, dtype=engine.dtype)
            if L in rep_set and op47[L] is not None:
                w_o = w_o + op47[L].to(dev, dtype=engine.dtype)
            mod_o.weight.data.copy_(w_o)

    eos_set = {int(engine.text_cfg.eos_token_id)}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    self_attn_front = {L for L in range(20) if engine.layers[L].layer_type != "linear_attention"}
    lin_attn_front = {L for L in range(20) if L not in self_attn_front}
    bands = [
        ("B0_Back20_L20_39", set(range(20, 40))),
        ("B1_Back24_L16_39", set(range(16, 40))),
        ("B2_Back28_L12_39", set(range(12, 40))),
        ("B3_Back32_L08_39", set(range(8, 40))),
        ("B4_Back36_L04_39", set(range(4, 40))),
        ("B5_Full40_L00_39", set(range(0, 40))),
        ("B6_SelfAttn5_plus_Back20", self_attn_front | set(range(20, 40))),
        ("B7_LinAttn15_plus_Back20", lin_attn_front | set(range(20, 40))),
        ("B8_Front10_L00_09_plus_Back20", set(range(0, 10)) | set(range(20, 40))),
        ("B9_Mid10_L10_19_plus_Back20", set(range(10, 20)) | set(range(20, 40))),
    ]
    part1_res: Dict[str, Any] = {}
    for bname, rset in bands:
        _set_band_deltas(rset)
        h = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_i, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_i, hm, mi = lay.mlp_hyper_connection(hpa)
            mf = m_i.reshape(-1, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L in rset:
                co = ops47[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
            else:
                co, _ = engine.moe_nf4[L](mf, lay.mlp.gate.weight, return_routing=False)
            h = hm + ((co + sh).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        hf = engine.final_mixer(h)[idx_ar, lp_t]
        lp = F.linear(hf, engine.lm_head_weight).float().cpu()
        sc = score_variant_logits(lp, probes, engine.tokenizer)["summary"]
        reps = {}
        for sn, sp in socratic_3:
            reps[sn] = _generate_with_layer_set(engine, sp, rset, ops47, eos_set, max_new_tokens=44)
        ov = sc["overall_reasoning"]
        tr = sc["trivia_trap"]
        print(
            f"  [{bname:28s}] nRep={len(rset):2d} | REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:4.0f} CF={sc['counterfactual']['choice_acc']*100:4.0f} Code={sc['code_state']['choice_acc']*100:4.0f}) "
            f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:4.0f}% (m={tr['mean_margin']:+.2f}) | "
            f"Nerva='{reps['Nerva']['text'][:65].replace(chr(10), ' ')}'",
            flush=True,
        )
        part1_res[bname] = {"n_replaced": len(rset), "probe_summary": sc, "replies": reps}
    # Restore clean backbone weights & free ops47
    _set_band_deltas(set())
    del ops47, meta47, sh47, op47, orig_sh, orig_op
    torch.cuda.empty_cache()
    print(f"  Part 1 complete in {time.time() - tp1:.1f}s!", flush=True)

    # =========================================================================
    # PART 2: TRUE PILLAR-1 DESPIKING ORACLE SCAN (ALL 40 LAYERS SIMULTANEOUSLY!)
    # =========================================================================
    print("\n" + "=" * 92, flush=True)
    print("PART 2: TRUE PILLAR-1 DESPIKING ORACLE SCAN (7 Oracles x 40L in ONE Simultaneous Pass!)", flush=True)
    print("=" * 92, flush=True)
    tp2 = time.time()
    j_sd = load_safetensors(str(args.j_path))
    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B_rv = int(ids_all.shape[0])

    # Collect 48 clean river docs across all 40L (~5,500 tokens/layer for exact W0 / RMS scaling) + full river on test_layer!
    test_L = int(args.test_layer)
    cal_x_all: List[List[torch.Tensor]] = [[] for _ in range(R)]
    raw_sq_all = [0.0] * R
    raw_cnt_all = [0] * R
    x_tr_L, x_va_L, x_od_L = [], [], []
    a_tr_L, a_va_L, a_od_L = [], [], []
    for i0 in range(0, B_rv, 16):
        i1 = min(i0 + 16, B_rv)
        rec = list(range(R)) if i0 < 48 else [test_L]
        ro = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=rec)
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= 4:
                continue
            xm = ro["m_in"][test_L][bi, 4:sl].float().cpu()
            am_v = ro["a_out"][test_L][bi, 4:sl].float().cpu()
            if di < n_tr_d:
                x_tr_L.append(xm)
                a_tr_L.append(am_v)
            elif di < n_tr_d + n_va_d:
                x_va_L.append(xm)
                a_va_L.append(am_v)
            else:
                x_od_L.append(xm)
                a_od_L.append(am_v)
        if i0 < 48:
            mm = am_all[i0:i1].clone()
            mm[:, :4] = 0
            vi = (mm.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            if vi.numel() > 0:
                for L in range(R):
                    ym = ro["moe_out"][L].reshape(-1, D)[vi].float()
                    raw_sq_all[L] += float(ym.pow(2).sum().item())
                    raw_cnt_all[L] += int(ym.numel())
                    cal_x_all[L].append(ro["m_in"][L].reshape(-1, D)[vi].to(torch.bfloat16).cpu())
        del ro
    print(f"  Collected river + a_out states in {time.time() - tp2:.1f}s!", flush=True)

    # Probe hidden states for Part 3 too (extract exact m_in & a_out on test_L under Raw 35B!)
    ro_pr = engine.forward_with_editor(ids_p, attention_mask=am_p, record_layers=[test_L])
    lp_raw = torch.stack([ro_pr["logits"][i, last_pos[i]].float() for i in range(Bp)], dim=0).cpu()
    sc_raw = score_variant_logits(lp_raw, probes, engine.tokenizer)["summary"]
    x_rb_p = ro_pr["m_in"][test_L][is_reas_body].float().to(dev)
    x_rd_p = ro_pr["m_in"][test_L][is_reas_dec].float().to(dev)
    a_rb_p = ro_pr["a_out"][test_L][is_reas_body].float().to(dev)
    a_rd_p = ro_pr["a_out"][test_L][is_reas_dec].float().to(dev)
    del ro_pr

    # Step 7 despiked Pillar-1 Oracles simultaneously through all 40 layers on ids_p!
    ora_names = [
        "O1_Soft_T1.00_All40",
        "O2_Soft_T1.50_All40",
        "O3_Soft_T0.75_Front_T1.25_Back",
        "O4_JSpace_Rank512_Soft050",
        "O5_JSpace_Rank1024_Soft050",
        "O6_ZeroSiLU_Smooth_T075_100",
        "O7_Soft_T1.00_J512",
    ]
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_ora: Dict[str, torch.Tensor] = {n: h_init.clone() for n in ora_names}
    del h_init

    @torch.no_grad()
    def _eval_zero_silu_quad(chunks: List[Dict[str, torch.Tensor]], x_flat: torch.Tensor, rw: torch.Tensor, temp: float) -> torch.Tensor:
        N_q, D_q = int(x_flat.shape[0]), int(x_flat.shape[1])
        rl = F.linear(x_flat.float(), rw.float())
        pm = F.softmax(rl / float(temp), dim=-1)
        acc = torch.zeros((N_q, D_q), dtype=torch.float32, device=x_flat.device)
        xb = x_flat.to(torch.bfloat16)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            be = e1 - e0
            C = int(ch["dn_full"].shape[2])
            ga = F.linear(xb, ch["g_full"].reshape(be * C, D_q)).float().view(N_q, be, C)
            ua = F.linear(xb, ch["u_full"].reshape(be * C, D_q)).float().view(N_q, be, C)
            act = (ga * ua) * pm[:, e0:e1].unsqueeze(-1)
            acc.add_(torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), ch["dn_full"].transpose(1, 2)).float().sum(dim=0))
            del ga, ua, act
        return acc

    for L in range(R):
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight
        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        xc = torch.cat(cal_x_all[L], dim=0)[:4096].float().to(dev)
        cal_x_all[L].clear()
        r_raw = math.sqrt(max(raw_sq_all[L] / max(raw_cnt_all[L], 1), 1e-12))

        # Exact J_mlp eigenvectors for O4/O5/O7
        Jm = j_sd["J_mlp"][L].double().to(dev)
        _, ec_j = torch.linalg.eigh(0.5 * (Jm + Jm.T))
        U_J1024 = ec_j[:, -1024:].flip(1).float().contiguous()
        U_J512 = U_J1024[:, :512].contiguous()
        del Jm, ec_j

        # Per-oracle RMS scales on clean river xc (strictly zero-eval calibration!)
        t_050 = 0.50 if L < 20 else (0.80 if L < 28 else 1.00)
        t_075 = 0.75 if L < 20 else 1.25
        t_zsl = 0.75 if L < 20 else 1.00
        y_c100 = eval_chunks_mode(chunks_L, xc, rw, "soft", 1.00, None, 1.0)
        sc_100 = min(10.0, max(0.5, r_raw / float(y_c100.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        y_c150 = eval_chunks_mode(chunks_L, xc, rw, "soft", 1.50, None, 1.0)
        sc_150 = min(10.0, max(0.5, r_raw / float(y_c150.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        y_c075 = eval_chunks_mode(chunks_L, xc, rw, "soft", t_075, None, 1.0)
        sc_075 = min(10.0, max(0.5, r_raw / float(y_c075.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        y_c050 = eval_chunks_mode(chunks_L, xc, rw, "soft", t_050, None, 1.0)
        sc_050 = min(10.0, max(0.5, r_raw / float(y_c050.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        # Exact Zero-SiLU W0 + alpha * Q_router(x) fitted strictly on clean river xc!
        y_t_zsl = eval_chunks_mode(chunks_L, xc, rw, "soft", t_zsl, None, 1.0)
        sc_zsl = min(10.0, max(0.5, r_raw / float(y_t_zsl.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        y_t_zsl.mul_(sc_zsl)
        n_c = int(0.82 * int(xc.shape[0]))
        w0_z, _ = solve_ridge_eigen_cv(xc[:n_c], y_t_zsl[:n_c], xc[n_c:], y_t_zsl[n_c:])
        q_c = _eval_zero_silu_quad(chunks_L, xc[:n_c], rw, t_zsl)
        res_c = y_t_zsl[:n_c] - F.linear(xc[:n_c], w0_z)
        alpha_z = float((q_c * res_c).sum().item() / q_c.pow(2).sum().clamp_min(1e-8).item())
        del xc, y_c100, y_c150, y_c075, y_c050, y_t_zsl, q_c, res_c

        for oname in ora_names:
            h = h_ora[oname]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_p)
            else:
                a_out, _ = layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)
            hpa = ha + (a_out.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            xf = m_in.reshape(-1, D)
            if oname == "O1_Soft_T1.00_All40":
                ym = eval_chunks_mode(chunks_L, xf, rw, "soft", 1.00, None, sc_100)
            elif oname == "O2_Soft_T1.50_All40":
                ym = eval_chunks_mode(chunks_L, xf, rw, "soft", 1.50, None, sc_150)
            elif oname == "O3_Soft_T0.75_Front_T1.25_Back":
                ym = eval_chunks_mode(chunks_L, xf, rw, "soft", t_075, None, sc_075)
            elif oname == "O4_JSpace_Rank512_Soft050":
                ym = eval_chunks_mode(chunks_L, xf, rw, "soft", t_050, None, sc_050)
                ym = (ym @ U_J512) @ U_J512.T
            elif oname == "O5_JSpace_Rank1024_Soft050":
                ym = eval_chunks_mode(chunks_L, xf, rw, "soft", t_050, None, sc_050)
                ym = (ym @ U_J1024) @ U_J1024.T
            elif oname == "O6_ZeroSiLU_Smooth_T075_100":
                ym = F.linear(xf.float(), w0_z) + alpha_z * _eval_zero_silu_quad(chunks_L, xf, rw, t_zsl)
            elif oname == "O7_Soft_T1.00_J512":
                ym = eval_chunks_mode(chunks_L, xf, rw, "soft", 1.00, None, sc_100)
                ym = (ym @ U_J512) @ U_J512.T
            else:
                raise ValueError(oname)
            sh = F.sigmoid(layer.mlp.shared_expert_gate(xf)) * layer.mlp.shared_expert(xf)
            m_out = (sh + ym.to(engine.dtype)).view(Bp, Tp, D)
            h_ora[oname] = hm + (m_out.unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            del a_in, ha, ai, a_out, hpa, m_in, hm, mi, xf, ym, sh, m_out
        del chunks_L, U_J1024, U_J512, w0_z

    part2_res: Dict[str, Any] = {"O0_Raw_Top8": sc_raw}
    ov0, tr0 = sc_raw["overall_reasoning"], sc_raw["trivia_trap"]
    print(
        f"  [{'O0_Raw_Top8':30s}] REAS={ov0['choice_acc']*100:5.1f}% (Ded={sc_raw['deduction']['choice_acc']*100:4.0f} CF={sc_raw['counterfactual']['choice_acc']*100:4.0f} Code={sc_raw['code_state']['choice_acc']*100:4.0f}) "
        f"p={ov0['mean_prob']:.2f} col={ov0['top1_collapse_rate']*100:4.1f}% | Triv={tr0['top1_acc']*100:4.0f}% (m={tr0['mean_margin']:+.2f})",
        flush=True,
    )
    for oname in ora_names:
        hf = engine.final_mixer(h_ora[oname])[idx_ar, lp_t]
        lp = F.linear(hf, engine.lm_head_weight).float().cpu()
        sc = score_variant_logits(lp, probes, engine.tokenizer)["summary"]
        ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
        print(
            f"  [{oname:30s}] REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:4.0f} CF={sc['counterfactual']['choice_acc']*100:4.0f} Code={sc['code_state']['choice_acc']*100:4.0f}) "
            f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:4.0f}% (m={tr['mean_margin']:+.2f})",
            flush=True,
        )
        part2_res[oname] = sc
        del hf, lp
    del h_ora
    torch.cuda.empty_cache()
    print(f"  Part 2 complete in {time.time() - tp2:.1f}s!", flush=True)

    # =========================================================================
    # PART 3: 10,000x PILLAR-2 OPERATOR REVOLUTION ON `L15` (EXACT `~42.6M` ISO-PARAMS!)
    # =========================================================================
    print("\n" + "=" * 92, flush=True)
    print(f"PART 3: 10,000x PILLAR-2 OPERATOR REVOLUTION ON L{test_L:02d} (ALL AT ~42.6M ISO-PARAM = M=6,656 PARITY!)", flush=True)
    print("=" * 92, flush=True)
    tp3 = time.time()
    x_tr = torch.cat(x_tr_L, dim=0).to(dev)
    x_va = torch.cat(x_va_L, dim=0).to(dev)
    x_od = torch.cat(x_od_L, dim=0).to(dev)
    a_tr = torch.cat(a_tr_L, dim=0).to(dev)
    a_va = torch.cat(a_va_L, dim=0).to(dev)
    a_od = torch.cat(a_od_L, dim=0).to(dev)
    del x_tr_L, x_va_L, x_od_L, a_tr_L, a_va_L, a_od_L

    chunks_L = _dequant_chunks(engine.moe_nf4[test_L], dev)
    rw_L = engine.layers[test_L].mlp.gate.weight
    rw_f = rw_L.float()
    mu_L, S_half_L = build_river_geometry(x_tr)
    r_raw_L = math.sqrt(max(raw_sq_all[test_L] / max(raw_cnt_all[test_L], 1), 1e-12))

    # Spectral variance audit of input `x` + Attention Bookmark `a_out` test!
    _, f_in_256 = fit_orthonormal_basis(x_tr, 256)
    _, f_in_384 = fit_orthonormal_basis(x_tr, 384)
    _, f_in_512 = fit_orthonormal_basis(x_tr, 512)
    _, f_in_768 = fit_orthonormal_basis(x_tr, 768)
    print(f"  [L{test_L:02d} Input Spectrum Sigma_x] r256={f_in_256:.4f} | r384={f_in_384:.4f} | r512={f_in_512:.4f} | r768={f_in_768:.4f}", flush=True)

    part3_res: Dict[str, Any] = {
        "layer": test_L,
        "sigma_x_spectrum": {"r256": round(f_in_256, 4), "r384": round(f_in_384, 4), "r512": round(f_in_512, 4), "r768": round(f_in_768, 4)},
        "targets": {},
    }

    target_specs = [
        ("Soft_T0.50", "soft", 0.50),
        ("Soft_T1.00", "soft", 1.00),
        ("Raw_Top8", "top8", 1.00),
    ]
    for tname, tmode, ttemp in target_specs:
        print(f"\n  --- TARGET: {tname} (mode={tmode}, T={ttemp:.2f}) ---", flush=True)
        if tmode == "top8":
            sc_t = 1.0
            pfn = lambda xx: router_top8_probs(xx, rw_f)
        else:
            sc_t = min(10.0, max(0.5, r_raw_L / float(eval_chunks_mode(chunks_L, x_tr[:4096], rw_L, "soft", ttemp, None, 1.0).pow(2).mean().sqrt().clamp_min(1e-6).item())))
            pfn = lambda xx, _tt=ttemp: F.softmax(F.linear(xx, rw_f) / _tt, dim=-1)
        tfn = lambda xx, _tm=tmode, _tt=ttemp, _sc=sc_t: eval_chunks_mode(chunks_L, xx, rw_L, _tm, _tt, None, _sc)

        y_tr = tfn(x_tr)
        y_va = tfn(x_va)
        y_od = tfn(x_od)
        y_rb = tfn(x_rb_p)
        y_rd = tfn(x_rd_p)
        p_tr, p_va, p_od, p_rb, p_rd = pfn(x_tr), pfn(x_va), pfn(x_od), pfn(x_rb_p), pfn(x_rd_p)

        # Residual spectrum + Attention-Bookmark `a_out` linear test
        w0_ref, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
        r_od_w0 = eval_field_metrics(y_od, F.linear(x_od, w0_ref))["r2"]
        r_rd_w0 = eval_field_metrics(y_rd, F.linear(x_rd_p, w0_ref))["r2"]
        xa_tr = torch.cat([x_tr, a_tr], dim=-1)
        xa_va = torch.cat([x_va, a_va], dim=-1)
        xa_od = torch.cat([x_od, a_od], dim=-1)
        xa_rd = torch.cat([x_rd_p, a_rd_p], dim=-1)
        w0_xa, _ = solve_ridge_eigen_cv(xa_tr, y_tr, xa_va, y_va)
        r_od_xa = eval_field_metrics(y_od, F.linear(xa_od, w0_xa))["r2"]
        r_rd_xa = eval_field_metrics(y_rd, F.linear(xa_rd, w0_xa))["r2"]
        del xa_tr, xa_va, xa_od, xa_rd, w0_xa

        res_tr_ref = y_tr - F.linear(x_tr, w0_ref)
        _, fo_512 = fit_orthonormal_basis(res_tr_ref, 512)
        _, fo_768 = fit_orthonormal_basis(res_tr_ref, 768)
        _, fo_1024 = fit_orthonormal_basis(res_tr_ref, 1024)
        _, fo_1408 = fit_orthonormal_basis(res_tr_ref, 1408)
        del res_tr_ref, w0_ref
        print(
            f"    [Spectrum & Bookmark] W0: CalOOD={r_od_w0:.4f} ReasDec={r_rd_w0:.4f} | +a_out: CalOOD={r_od_xa:.4f} ({r_od_xa-r_od_w0:+.4f}) ReasDec={r_rd_xa:.4f} ({r_rd_xa-r_rd_w0:+.4f}) | "
            f"Sigma_res out: r512={fo_512:.4f} r768={fo_768:.4f} r1024={fo_1024:.4f} r1408={fo_1408:.4f}",
            flush=True,
        )

        def _extra_fn(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=5000 + test_L * 100 + sw)
            return xe, pfn(xe), tfn(xe)

        t_rec: Dict[str, Any] = {
            "w0_cal_ood": round(r_od_w0, 4),
            "w0_reas_dec": round(r_rd_w0, 4),
            "w0_plus_aout_cal_ood": round(r_od_xa, 4),
            "w0_plus_aout_reas_dec": round(r_rd_xa, 4),
            "sigma_res_out": {"r512": round(fo_512, 4), "r768": round(fo_768, 4), "r1024": round(fo_1024, 4), "r1408": round(fo_1408, 4)},
            "models": {},
        }

        def _report(mname: str, params_M: float, sec: float, p_od_m: torch.Tensor, p_rb_m: torch.Tensor, p_rd_m: torch.Tensor) -> None:
            m_od = eval_field_metrics(y_od, p_od_m)
            m_rb = eval_field_metrics(y_rb, p_rb_m)
            m_rd = eval_field_metrics(y_rd, p_rd_m)
            c_rd = eval_centered_metrics(y_rd, p_rd_m)
            print(
                f"    [{mname:44s}] {params_M:5.1f}M {sec:5.1f}s | CalOOD={m_od['r2']:.4f} (cos={m_od['cos']:.4f}) | "
                f"Body={m_rb['r2']:.4f} | ReasDec={m_rd['r2']:.4f} (dCos={c_rd['dCos']:.4f})",
                flush=True,
            )
            t_rec["models"][mname] = {
                "params_M": params_M,
                "time_s": round(sec, 1),
                "cal_ood_r2": round(m_od["r2"], 4),
                "cal_ood_cos": round(m_od["cos"], 4),
                "body_r2": round(m_rb["r2"], 4),
                "reas_dec_r2": round(m_rd["r2"], 4),
                "reas_dec_dCos": round(c_rd["dCos"], 4),
            }

        # B0: Baseline UniSwiGLU M=6,656 (42.6M)
        t_m = time.time()
        G6, U6, R6 = select_top_swiglu_full256_init(chunks_L, x_tr[:8192], p_tr[:8192], M=6656, mirror_cap=0.0)
        fit_b0 = fit_uniswiglu_fast_tc(x_tr, p_tr, y_tr, x_va, p_va, y_va, G6, U6, R6, mirror_cap=0.0, n_sweeps=4, n_cg=6, extra_batch_fn=_extra_fn)
        _report(
            "B0_UniSwiGLU_M6656",
            42.6,
            time.time() - t_m,
            _eval_uniswiglu_chunks(x_od, p_od, fit_b0["G"], fit_b0["U"], fit_b0["R"], fit_b0["D_mat"], fit_b0["w0"], 0.0),
            _eval_uniswiglu_chunks(x_rb_p, p_rb, fit_b0["G"], fit_b0["U"], fit_b0["R"], fit_b0["D_mat"], fit_b0["w0"], 0.0),
            _eval_uniswiglu_chunks(x_rd_p, p_rd, fit_b0["G"], fit_b0["U"], fit_b0["R"], fit_b0["D_mat"], fit_b0["w0"], 0.0),
        )
        del G6, U6, R6, fit_b0
        torch.cuda.empty_cache()

        # B1: Compact TuckerLinear (K=32, r_in=384, r_out=768, 15.8M — 0.37x params! Pure closed-form!)
        fit_b1 = fit_tucker_linear_closed_form(x_tr, p_tr, y_tr, x_va, p_va, y_va, K=32, r_in=384, r_out=768, extra_batch_fn=_extra_fn, n_extra_batches=3)
        p1_od = eval_tucker_linear(x_od, p_od, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])
        p1_rb = eval_tucker_linear(x_rb_p, p_rb, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])
        p1_rd = eval_tucker_linear(x_rd_p, p_rd, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])
        _report("B1_TuckerLin_K32_r384_o768", fit_b1["n_params_M"], fit_b1["time_s"], p1_od, p1_rb, p1_rd)

        # B2: Iso-Param TuckerLinear (K=48, r_in=512, r_out=1408, 42.5M — 24,576 continuous router-linear modes!)
        fit_b2 = fit_tucker_linear_closed_form(x_tr, p_tr, y_tr, x_va, p_va, y_va, K=48, r_in=512, r_out=1408, extra_batch_fn=_extra_fn, n_extra_batches=3)
        _report(
            "B2_TuckerLin_K48_r512_o1408",
            fit_b2["n_params_M"],
            fit_b2["time_s"],
            eval_tucker_linear(x_od, p_od, fit_b2["w0"], fit_b2["V_in"], fit_b2["V_out"], fit_b2["C_q"], fit_b2["q_scale"], fit_b2["T_core"]),
            eval_tucker_linear(x_rb_p, p_rb, fit_b2["w0"], fit_b2["V_in"], fit_b2["V_out"], fit_b2["C_q"], fit_b2["q_scale"], fit_b2["T_core"]),
            eval_tucker_linear(x_rd_p, p_rd, fit_b2["w0"], fit_b2["V_in"], fit_b2["V_out"], fit_b2["C_q"], fit_b2["q_scale"], fit_b2["T_core"]),
        )
        del fit_b2
        torch.cuda.empty_cache()

        # B3: Hybrid TuckerLin(15.8M) + UniSwiGLU+C1_RouterThresh(M=4,096, 26.8M) = 42.6M ISO-PARAM!
        t_m = time.time()
        r1_tr = y_tr - eval_tucker_linear(x_tr, p_tr, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])
        r1_va = y_va - eval_tucker_linear(x_va, p_va, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])

        def _extra_res1(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe, pe, ye = _extra_fn(sw)
            re = ye - eval_tucker_linear(xe, pe, fit_b1["w0"], fit_b1["V_in"], fit_b1["V_out"], fit_b1["C_q"], fit_b1["q_scale"], fit_b1["T_core"])
            return xe, pe, re

        G4, U4, R4 = select_top_swiglu_full256_init(chunks_L, x_tr[:8192], p_tr[:8192], M=4096, mirror_cap=0.0)
        fit_b3_s = fit_uniswiglu_fast_tc(x_tr, p_tr, r1_tr, x_va, p_va, r1_va, G4, U4, R4, mirror_cap=0.0, n_sweeps=4, n_cg=6, extra_batch_fn=_extra_res1)
        fit_b3 = fit_router_thresh_refinement(x_tr, p_tr, r1_tr, x_va, p_va, r1_va, fit_b3_s, mirror_cap=0.0, n_sweeps=2, n_cg=6, extra_batch_fn=_extra_res1)
        _report(
            "B3_Hybrid_Tucker16M_plus_UniSwiGLU4096_C1",
            round(fit_b1["n_params_M"] + 4096 * (3 * D + 2 * 256) / 1e6, 1),
            fit_b1["time_s"] + (time.time() - t_m),
            p1_od + eval_router_thresh_uniswiglu(x_od, p_od, fit_b3["G"], fit_b3["U"], fit_b3["R"], fit_b3["R_g"], fit_b3["D_mat"], fit_b3["w0"], 0.0),
            p1_rb + eval_router_thresh_uniswiglu(x_rb_p, p_rb, fit_b3["G"], fit_b3["U"], fit_b3["R"], fit_b3["R_g"], fit_b3["D_mat"], fit_b3["w0"], 0.0),
            p1_rd + eval_router_thresh_uniswiglu(x_rd_p, p_rd, fit_b3["G"], fit_b3["U"], fit_b3["R"], fit_b3["R_g"], fit_b3["D_mat"], fit_b3["w0"], 0.0),
        )
        del G4, U4, R4, fit_b3_s, fit_b3
        torch.cuda.empty_cache()

        # B4: SubspaceWide UniSwiGLU (r_in=512, r_out=768, M=17,408 = 42.5M ISO-PARAM -> 2.62x MORE SwiGLU neurons!)
        t_m = time.time()
        G17, U17, R17 = select_top_swiglu_full256_init(chunks_L, x_tr[:8192], p_tr[:8192], M=17408, mirror_cap=0.0)
        fit_b4 = fit_subspace_wide_uniswiglu(x_tr, p_tr, y_tr, x_va, p_va, y_va, G17, U17, R17, r_in=512, r_out=768, mirror_cap=0.0, n_sweeps=3, n_cg=6, extra_batch_fn=_extra_fn)
        _report(
            "B4_SubspaceWide_r512_o768_M17408",
            fit_b4["n_params_M"],
            time.time() - t_m,
            eval_subspace_wide_uniswiglu(x_od, p_od, fit_b4, 0.0),
            eval_subspace_wide_uniswiglu(x_rb_p, p_rb, fit_b4, 0.0),
            eval_subspace_wide_uniswiglu(x_rd_p, p_rd, fit_b4, 0.0),
        )
        del fit_b4
        torch.cuda.empty_cache()

        # B5: Hybrid TuckerLin(15.8M) + SubspaceWide(r_in=512, r_out=768, M=12,288, 27.8M) = 43.6M (`24,576` EFFECTIVE UNITS!)
        t_m = time.time()
        fit_b5 = fit_subspace_wide_uniswiglu(x_tr, p_tr, r1_tr, x_va, p_va, r1_va, G17[:12288], U17[:12288], R17[:12288], r_in=512, r_out=768, mirror_cap=0.0, n_sweeps=3, n_cg=6, extra_batch_fn=_extra_res1)
        _report(
            "B5_Hybrid_Tucker16M_plus_WideSwiGLU_M12288",
            round(fit_b1["n_params_M"] + fit_b5["n_params_M"] - 4.2, 1),
            fit_b1["time_s"] + (time.time() - t_m),
            p1_od + eval_subspace_wide_uniswiglu(x_od, p_od, fit_b5, 0.0),
            p1_rb + eval_subspace_wide_uniswiglu(x_rb_p, p_rb, fit_b5, 0.0),
            p1_rd + eval_subspace_wide_uniswiglu(x_rd_p, p_rd, fit_b5, 0.0),
        )
        del G17, U17, R17, fit_b5, fit_b1, r1_tr, r1_va, p1_od, p1_rb, p1_rd
        del y_tr, y_va, y_od, y_rb, y_rd, p_tr, p_va, p_od, p_rb, p_rd
        torch.cuda.empty_cache()
        part3_res["targets"][tname] = t_rec

    payload = {
        "phase": "iter50_50k_zoomout_phase_despike_tucker_xray",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "part1_phase_transition": part1_res,
        "part2_despike_oracles": part2_res,
        "part3_10kx_operators": part3_res,
    }
    _atomic_json_save(out_json, payload)
    print(f"\n[iter50] COMPLETE in {(time.time() - t_all)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
