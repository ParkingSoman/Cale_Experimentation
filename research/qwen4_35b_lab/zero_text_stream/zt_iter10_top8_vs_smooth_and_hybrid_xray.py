#!/usr/bin/env python3
"""ZT-Iter 10 (Mandatory 30,000-Foot 1,000x Step-Back): Unblurred `y_top8` Ground-Truth X-Ray + Inverse-Blur `ExactPrune` + Unified Hybrid `ExactPrune + RouterResidual` (`0` Human Datasets, `0` SGD, `< 2.93B`)!

Context from our 30,000-foot synthesis of `ZT-Iter 1–9` + sibling `Iter 38/40`:
  1. `ZT-Iter 9` proved Chat-Wrapped `loss_mask=1` Clean Assistant FP (`0` human datasets!) + Full-Rank
     `ExactPrune` (`M=2,816 + W_0`, `2.93B`, `5.8s`/layer) crushed `UniSwiGLU` AND beat `109k` human tokens
     on ALL 4 layers (`L04 Dec J=+0.940/+0.958`, `L15 Body=+0.760 / Dec J=+0.964`, `L20 Body=+0.750 / Dec=+0.726`,
     `L28 Body=+0.541 / SD=+0.578`) — when measured against Smooth `T=0.50`!
  2. Sibling `Iter 38/40` exposed TWO critical whole-system truths:
     - The frozen backbone expects the UNBLURRED `Top-8` teacher output `y_top8` (at least in the front half `L00–19`,
       where `L00–09` lexical assembly broke Nerva when blurred/distorted by `UniSwiGLU`, whereas `L20–39` smooth
       kept 100% of Nerva/Seating/Python while melting trivia to `0%`!).
     - Even `109k` human tokens with `UniSwiGLU M7` only hit `L15 vs_raw_top8: ReasBody=+0.451, ReasDec=+0.606, ReasDec_J=-0.780`
       and `L28 vs_raw_top8: ReasBody=+0.212, ReasDec=+0.043, ReasDec_J=-0.243`!

Tests SEVEN `< 2.93B` zero-external-dataset operators on `L04, L15, L20, L28`, scoring EVERY operator directly
against the TRUE UNBLURRED `y_top8` TEACHER OUTPUT (in Euclidean, `G_circuit`, AND empirical `J_mlp`) as well as
`y_soft050` and `y_soft075` + `TrivBody` suppression ratio:
  - `A0_EP_Top8_to_Top8`: Exact sparse `Top-8` (`chart_temp=-1.0`) `ExactPrune` (`M=2816`, `0` blur, `0` distortion!)
  - `A1_EP_Soft035_to_Top8`: Inverse-Blur `ExactPrune` (`chart_temp=0.35` -> `y_top8`, `M=2816`)
  - `A2_EP_Soft050_to_Top8`: Inverse-Blur `ExactPrune` (`chart_temp=0.50` -> `y_top8`, `M=2816`)
  - `A3_EP_Soft050_to_Soft050`: `ZT-Iter 9` champion (`chart_temp=0.50` -> `y_soft050`, scored vs `y_top8`!)
  - `A4_EP_Soft075_Mir128`: Trivia-melting back-layer champion (`chart_temp=0.75, cap=1.28`, scored vs `y_top8`!)
  - `A5a_Hybrid_EP2304_RLR512_Top8`: 1,000x Unified Hybrid (`2304` 1-hot `ExactPrune` + `512` Router-Conditioned Residual in ONE native `UniSwiGLUCoreOp`, `Top-8` -> `y_top8`!)
  - `A5b_Hybrid_EP2304_RLR512_Soft050`: Same Unified Hybrid with `Soft(T=0.50)` -> `y_top8`!
  - `A6_EP_Top8_Plus_VocabT1`: Does adding our cached `0`-text `T0-VocabT1` lexical tokens boost `L04` `vs y_top8`?
"""
from __future__ import annotations

import argparse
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
from pure_weight_space_and_zero_text_xray import fit_uniswiglu_fast_tc  # noqa: E402
from smooth_core_frontier_xray import capped_silu, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    _eval_uniswiglu_chunks,
    build_river_geometry,
    draw_weight_anchored_river_batch,
)
from zt_iter1_dual_metric_physics_xray import (  # noqa: E402
    build_circuit_metrics,
    eval_metric_r2,
    metric_sqrt,
)
from zt_iter8_scale_invariant_sink_and_allocation import (  # noqa: E402
    compute_scale_inv_weights,
    select_mask_balanced,
)


@torch.no_grad()
def router_probs_any(x: torch.Tensor, rw: torch.Tensor, chart_temp: float) -> torch.Tensor:
    """Exact router probability field matching `UniSwiGLUCoreOp`: `chart_temp < 0` => exact sparse Top-8, else `softmax(logits / T)`."""
    logits = F.linear(x.float(), rw.float())
    if chart_temp < 0.0:
        probs = F.softmax(logits, dim=-1)
        tv, ti = torch.topk(probs, k=8, dim=-1)
        tw = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p = torch.zeros_like(probs)
        p.scatter_(1, ti, tw)
        return p
    return F.softmax(logits / max(float(chart_temp), 1e-4), dim=-1)


@torch.no_grad()
def eval_true_top8_chunks(
    chunks_L: List[Dict[str, torch.Tensor]],
    x: torch.Tensor,
    rw: torch.Tensor,
    mcap: Optional[float] = None,
) -> torch.Tensor:
    """Exact ground-truth `Qwen4` Top-8 MoE teacher output (`0` blur, `scale = 1.0`)!"""
    dev = x.device
    N, D = int(x.shape[0]), int(x.shape[1])
    mc = float(mcap) if mcap is not None else 0.0
    p = router_probs_any(x, rw, chart_temp=-1.0)  # [N, 256] exact normalized Top-8!
    y = torch.zeros((N, D), dtype=torch.float32, device=dev)
    xb = x.to(torch.bfloat16)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        # Chunk over tokens for small peak VRAM
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            nb = i1 - i0
            pb = p[i0:i1, e0:e1]  # [nb, be]
            # Only compute experts that actually have non-zero routing in this chunk? Even dense BF16 GEMM is ~2ms!
            ga = F.linear(xb[i0:i1], ch["g_full"].reshape(be * C, D)).float().view(nb, be, C)
            ua = F.linear(xb[i0:i1], ch["u_full"].reshape(be * C, D)).float().view(nb, be, C)
            hb = (capped_silu(ga, mc) * ua * pb.unsqueeze(-1)).to(torch.bfloat16)  # [nb, be, C]
            # Contract over (be, C): sum_e hb[:, e, :] @ dn[e].T
            yb = torch.einsum("nbc,edc->nd", hb, ch["dn_full"]) if False else torch.zeros((nb, D), dtype=torch.float32, device=dev)
            # Fast bmm over experts in chunk: [be, nb, C] @ [be, C, D] -> [be, nb, D] -> sum(dim=0)
            hb_e = hb.permute(1, 0, 2).contiguous()  # [be, nb, C]
            dn_e = ch["dn_full"].permute(0, 2, 1).contiguous()  # [be, C, D]
            yb = torch.bmm(hb_e, dn_e).float().sum(dim=0)
            y[i0:i1].add_(yb)
            del ga, ua, hb, hb_e, dn_e, yb
    return y


@torch.no_grad()
def score_neurons_general(
    chunks_L: List[Dict[str, torch.Tensor]],
    x_probe: torch.Tensor,
    y_probe: torch.Tensor,
    rw: torch.Tensor,
    chart_temp: float,
    mcap: Optional[float],
    scale_inv_power: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Score all `256 x 512` pretrained neurons under `router_probs_any(chart_temp)` (supports exact `Top-8` AND smooth `T`!)."""
    dev = x_probe.device
    E_tot = sum(int(ch["e1"]) - int(ch["e0"]) for ch in chunks_L)
    C = int(chunks_L[0]["dn_full"].shape[2])
    D = int(chunks_L[0]["dn_full"].shape[1])
    N = int(x_probe.shape[0])
    mc = float(mcap) if mcap is not None else 0.0

    p_pr = router_probs_any(x_probe, rw, chart_temp)  # [N, 256]
    p_mean = p_pr.mean(dim=0)
    w_tok = compute_scale_inv_weights(y_probe, power=scale_inv_power).pow(2) if scale_inv_power > 0.0 else torch.ones((N,), device=dev)
    w_tok = w_tok / w_tok.mean().clamp_min(1e-8)

    scores = torch.zeros((E_tot, C), dtype=torch.float32, device=dev)
    xb = x_probe.to(torch.bfloat16)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        dn_f = ch["dn_full"].float().permute(0, 2, 1).reshape(be * C, D)
        dn_sq = dn_f.pow(2).sum(dim=-1).view(be, C)
        acc = torch.zeros((be, C), dtype=torch.float64, device=dev)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            nb = i1 - i0
            ga = F.linear(xb[i0:i1], ch["g_full"].reshape(be * C, D)).float().view(nb, be, C)
            ua = F.linear(xb[i0:i1], ch["u_full"].reshape(be * C, D)).float().view(nb, be, C)
            act2 = (capped_silu(ga, mc) * ua * p_pr[i0:i1, e0:e1].unsqueeze(-1)).pow(2)
            acc.add_((act2 * w_tok[i0:i1].view(nb, 1, 1)).double().sum(dim=0))
            del ga, ua, act2
        scores[e0:e1] = (acc / float(N)).float() * dn_sq
        del dn_f, dn_sq, acc
    return scores, p_mean


@torch.no_grad()
def fit_exact_prune_and_optional_hybrid(
    chunks_L: List[Dict[str, torch.Tensor]],
    keep_mask: torch.Tensor,
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_tr_t: torch.Tensor,
    y_va_t: torch.Tensor,
    rw: torch.Tensor,
    chart_temp: float,
    mcap: Optional[float],
    d_init_scale: float,
    x_eval_dict: Dict[str, torch.Tensor],
    y_eval_top8: Dict[str, torch.Tensor],
    y_eval_target: Dict[str, torch.Tensor],
    L_cir: torch.Tensor,
    L_jmlp: torch.Tensor,
    scale_inv_power: float = 0.5,
    m_res: int = 0,          # if > 0, fits `m_res` Router-Conditioned Residual UniSwiGLU slots on `y_res = y_t - y_EP`!
    res_seed: int = 10000,
) -> Dict[str, Any]:
    """ExactPrune (`p_any(chart_temp)[:, e_idx]` + `W_0` + anchored `D_refit`) + optional Unified Hybrid `M_res` Router-Residual!"""
    t0 = time.time()
    dev = x_tr.device
    D = int(x_tr.shape[1])
    mc = float(mcap) if mcap is not None else 0.0

    idx_ec = torch.nonzero(keep_mask, as_tuple=False)
    e_idx, c_idx = idx_ec[:, 0], idx_ec[:, 1]
    M = int(e_idx.shape[0])
    G_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    U_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    D_init = torch.empty((M, D), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mk = (e_idx >= e0) & (e_idx < e1)
        if not bool(mk.any().item()):
            continue
        pos = torch.nonzero(mk, as_tuple=False).squeeze(-1)
        le, lc = e_idx[pos] - e0, c_idx[pos]
        G_f[pos] = ch["g_full"][le, lc].float()
        U_f[pos] = ch["u_full"][le, lc].float()
        D_init[pos] = ch["dn_full"][le, :, lc].float() * float(d_init_scale)

    def _hidden(xi: torch.Tensor) -> torch.Tensor:
        p = router_probs_any(xi, rw, chart_temp)
        return capped_silu(F.linear(xi.float(), G_f), mc) * F.linear(xi.float(), U_f) * p[:, e_idx]

    def _eval_ep(xi: torch.Tensor, W0: Optional[torch.Tensor], D_mat: torch.Tensor) -> torch.Tensor:
        N = int(xi.shape[0])
        y = torch.zeros((N, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, 4096):
            i1 = min(i0 + 4096, N)
            y[i0:i1] = _hidden(xi[i0:i1]) @ D_mat
        if W0 is not None:
            y = y + F.linear(xi.float(), W0.float())
        return y

    sw_tr = compute_scale_inv_weights(y_tr_t, power=scale_inv_power) if scale_inv_power > 0.0 else torch.ones((int(x_tr.shape[0]),), device=dev)
    sw_va = compute_scale_inv_weights(y_va_t, power=scale_inv_power) if scale_inv_power > 0.0 else torch.ones((int(x_va.shape[0]),), device=dev)

    # Step 1: W_0 residual -> Anchored Delta_D -> Final W_0!
    res_tr = y_tr_t - _eval_ep(x_tr, None, D_init)
    res_va = y_va_t - _eval_ep(x_va, None, D_init)
    W0_1, _ = solve_ridge_eigen_cv(x_tr * sw_tr.unsqueeze(1), res_tr * sw_tr.unsqueeze(1), x_va * sw_va.unsqueeze(1), res_va * sw_va.unsqueeze(1))

    res2_tr = res_tr - F.linear(x_tr.float(), W0_1.float())
    res2_va = res_va - F.linear(x_va.float(), W0_1.float())
    Gram = torch.zeros((M, M), dtype=torch.float64, device=dev)
    rhs = torch.zeros((M, D), dtype=torch.float64, device=dev)
    for i0 in range(0, int(x_tr.shape[0]), 4096):
        i1 = min(i0 + 4096, int(x_tr.shape[0]))
        swb = sw_tr[i0:i1].unsqueeze(1)
        hb = (_hidden(x_tr[i0:i1]) * swb).double()
        Gram.addmm_(hb.T, hb)
        rhs.addmm_(hb.T, (res2_tr[i0:i1] * swb).double())
        del hb
    Gram = 0.5 * (Gram + Gram.T)
    tr_g = float(torch.diagonal(Gram).mean().clamp_min(1e-8).item())

    H_va_w = _hidden(x_va) * sw_va.unsqueeze(1)
    r2_va_w = res2_va * sw_va.unsqueeze(1)
    best_err = float(r2_va_w.pow(2).mean().item())
    best_D = D_init
    for lam_rel in (0.02, 0.1, 0.5, 2.0, 8.0, 32.0):
        A = Gram + (lam_rel * tr_g) * torch.eye(M, dtype=torch.float64, device=dev)
        try:
            dD = torch.cholesky_solve(rhs, torch.linalg.cholesky(A)).float()
        except RuntimeError:
            continue
        ev = float((r2_va_w - H_va_w @ dD).pow(2).mean().item())
        if ev < best_err:
            best_err = ev
            best_D = D_init + dD

    res_p_tr = y_tr_t - _eval_ep(x_tr, None, best_D)
    res_p_va = y_va_t - _eval_ep(x_va, None, best_D)
    W0_f, _ = solve_ridge_eigen_cv(x_tr * sw_tr.unsqueeze(1), res_p_tr * sw_tr.unsqueeze(1), x_va * sw_va.unsqueeze(1), res_p_va * sw_va.unsqueeze(1))

    def _score_preds(preds: Dict[str, torch.Tensor], y_ref: Dict[str, torch.Tensor]) -> Dict[str, float]:
        rec = {}
        for sp, pr in preds.items():
            rec[f"euc_{sp}"] = eval_metric_r2(y_ref[sp], pr)
            rec[f"cir_{sp}"] = eval_metric_r2(y_ref[sp], pr, L_cir)
            rec[f"jmlp_{sp}"] = eval_metric_r2(y_ref[sp], pr, L_jmlp)
            # Also track decision cosine similarity (directly comparable to sibling Iter 38/40!)
            if sp.endswith("_dec"):
                rec[f"cos_{sp}"] = round(float(F.cosine_similarity(y_ref[sp], pr, dim=-1).mean().item()), 4)
        return rec

    ep_preds = {sp: _eval_ep(xe, W0_f, best_D) for sp, xe in x_eval_dict.items()}
    out: Dict[str, Any] = {
        "M_exact": M,
        "M_res": m_res,
        "ep_vs_top8": _score_preds(ep_preds, y_eval_top8),
        "ep_vs_target": _score_preds(ep_preds, y_eval_target),
    }

    if m_res > 0:
        # Step 2 (1,000x Unified Hybrid): Fit `m_res` router-conditioned residual UniSwiGLU slots STRICTLY on `y_res = y_t - y_EP`!
        # Packs natively alongside `M_exact` 1-hot slots inside ONE `UniSwiGLUCoreOp`!
        y_res_tr = y_tr_t - _eval_ep(x_tr, W0_f, best_D)
        y_res_va = y_va_t - _eval_ep(x_va, W0_f, best_D)
        p_tr = router_probs_any(x_tr, rw, chart_temp)
        p_rms = float(p_tr.pow(2).mean().sqrt().clamp_min(1e-6).item())
        inv_p = 1.0 / p_rms

        def _mk_pr(xi: torch.Tensor) -> torch.Tensor:
            return router_probs_any(xi, rw, chart_temp) * inv_p

        # Initialize residual slots from the NEXT top-`m_res` dropped neurons (so `G0, U0, R0` start right on the dropped physics!)
        # We compute residual scores quickly via `chunks_L` weighted by dropped mask `~keep_mask`!
        # Even faster & cleaner: initialize `G0` along the residual SVD + `mu_tr` (`SiLU` always active = router-conditioned linear!)
        # Half slots = router-conditioned linear (`G0 = +3 * mu_hat`), half slots = top dropped SwiGLU neurons!
        mu_hat = F.normalize(x_tr.mean(dim=0), dim=0)  # [D]
        gen_r = torch.Generator(device=dev).manual_seed(res_seed)
        m_lin = m_res // 2
        m_sw = m_res - m_lin
        # Pick top `m_sw` random-seeded SVD/dropped directions for nonlinear slots
        G0_lin = (3.0 * mu_hat.unsqueeze(0) + 0.05 * torch.randn((m_lin, D), generator=gen_r, device=dev))
        U0_lin = F.normalize(torch.randn((m_lin, D), generator=gen_r, device=dev), dim=-1) * 0.25
        R0_lin = F.normalize(torch.randn((m_lin, 256), generator=gen_r, device=dev), dim=-1) * (p_rms * 2.0)

        # Remaining `m_sw` from next-best dropped neurons (approx via random subset of dropped chunks weighted by norm)
        G0_sw = F.normalize(torch.randn((m_sw, D), generator=gen_r, device=dev), dim=-1) * 0.35
        U0_sw = F.normalize(torch.randn((m_sw, D), generator=gen_r, device=dev), dim=-1) * 0.35
        R0_sw = F.normalize(torch.randn((m_sw, 256), generator=gen_r, device=dev), dim=-1) * (p_rms * 2.0)

        G0_r = torch.cat([G0_lin, G0_sw], dim=0).contiguous()
        U0_r = torch.cat([U0_lin, U0_sw], dim=0).contiguous()
        R0_r = torch.cat([R0_lin, R0_sw], dim=0).contiguous()

        mu_u, S_u = build_river_geometry(x_tr)

        def _st_res(sw_i: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_tr, mu_u, S_u, n_local=12288, n_global=2048, sigma_local=0.20, seed=res_seed + sw_i * 17)
            yt_e = eval_true_top8_chunks(chunks_L, xe, rw, mcap=mcap) if chart_temp < 0.0 else eval_chunks_mode(chunks_L, xe, rw, "soft", chart_temp, mcap, d_init_scale)
            if chart_temp > 0.0 and abs(d_init_scale - 1.0) < 1e-6:
                # Inverse-blur mode: target is `y_top8`!
                yt_e = eval_true_top8_chunks(chunks_L, xe, rw, mcap=mcap)
            return xe, _mk_pr(xe), yt_e - _eval_ep(xe, W0_f, best_D)

        res_u = fit_uniswiglu_fast_tc(
            x_tr, _mk_pr(x_tr), y_res_tr, x_va, _mk_pr(x_va), y_res_va,
            G0_r, U0_r, R0_r, mirror_cap=mc, n_sweeps=4, n_cg=6, lam_rel=2e-2, extra_batch_fn=_st_res, chunk_n=8192,
        )
        hyb_preds = {
            sp: ep_preds[sp] + _eval_uniswiglu_chunks(xe, _mk_pr(xe), res_u["G"], res_u["U"], res_u["R"], res_u["D_mat"], res_u["w0"], mirror_cap=mc)
            for sp, xe in x_eval_dict.items()
        }
        out["hyb_vs_top8"] = _score_preds(hyb_preds, y_eval_top8)
        out["hyb_vs_target"] = _score_preds(hyb_preds, y_eval_target)
        del res_u

    out["time_s"] = round(time.time() - t0, 1)
    return out


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(10)
    x = torch.randn(32, 64)
    rw = torch.randn(256, 64) * 0.1
    p_top8 = router_probs_any(x, rw, -1.0)
    assert ((p_top8 > 0).sum(dim=-1) == 8).all(), "Top-8 sparsity check failed!"
    assert torch.allclose(p_top8.sum(dim=-1), torch.ones(32), atol=1e-5), "Top-8 sum-to-1 failed!"
    p_soft = router_probs_any(x, rw, 0.50)
    assert torch.allclose(p_soft.sum(dim=-1), torch.ones(32), atol=1e-5)
    # Budget verification: 2816 ExactPrune (with 1-hot R inside UniSwiGLUCoreOp) OR 2304 EP + 512 RLR = 2816!
    # Wait: check exact param budget with full 256-col `r_mat`:
    # M=2752: 2048^2 + 2752*(3*2048 + 256) = 4.194M + 17.613M = 21.807M/L -> 2.07 + 40*0.021807 = 2.942B < 2.95B!
    pm_2752 = (2048 * 2048 + 2752 * (3 * 2048 + 256)) / 1e6
    tot_2752 = 2.07 + 40.0 * pm_2752 / 1e3
    assert tot_2752 < 2.95
    print(f"[zt_iter10 SMOKE PASS] Top-8 & Soft router parity OK | M=2752 w/ 256-col R = {pm_2752:.2f}M/L -> {tot_2752:.3f}B < 2.95B!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--bench_path", type=str, default="/content/cache/zt_fast_4L_bench.pt")
    ap.add_argument("--hc_jmlp_path", type=str, default="/content/cache/zt_hc_and_jmlp_4L.safetensors")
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
    cw_cd = torch.load("/content/cache/zt_asst_chatwrap_v4_min_4L.pt", map_location="cpu", weights_only=False)
    asst_cd = torch.load("/content/cache/zt_asst_fp_v3_min_4L.pt", map_location="cpu", weights_only=False)
    t0t1_cd = torch.load("/content/cache/zt_iter3_t0t1_m_in_v1.pt", map_location="cpu", weights_only=False)

    target_Ls = bench["target_layers"]
    vocab_geo = bench["vocab_geo"]
    nf4_dir = Path(args.cache_dir).parent / "qwen4_nf4_gpu_cache"

    results: Dict[str, Any] = {}
    for L in target_Ls:
        tl = time.time()
        print(f"\n==================== LAYER L{L:02d} — ZT-ITER 10 (UNBLURRED TOP-8 GROUND-TRUTH X-RAY + HYBRID!) ====================", flush=True)
        w_L = bench["weights_by_L"][L]
        ev_L = bench["eval_by_L"][L]
        rw = w_L["router_w"].to(dev).float()

        sd_n = load_safetensors(str(nf4_dir / f"moe_nf4_L{L:02d}.safetensors"), device=str(dev))
        moe_L = NF4MoEGPU(sd_n["gu_packed"], sd_n["gu_scales"], sd_n["dn_packed"], sd_n["dn_scales"], group_size=64, top_k=8)
        del sd_n
        chunks_L = _dequant_chunks(moe_L, dev)
        del moe_L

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

        # EXACT UNBLURRED GROUND-TRUTH `y_top8` ON ALL EVAL SPLITS!
        y_top8_ev = {k: eval_true_top8_chunks(chunks_L, xe, rw, mcap=None) for k, xe in x_eval.items()}
        sc_50 = float(ev_L["scales"]["T050_NoCap"])
        sc_75 = float(ev_L["scales"]["T075_Mir128"])
        y50_ev = {k: ev_L["targets"]["T050_NoCap"][k].to(dev).float() for k in x_eval}
        y75_ev = {k: ev_L["targets"]["T075_Mir128"][k].to(dev).float() for k in x_eval}

        # Check Smooth Oracle ceiling vs True `y_top8`!
        ora_vs_top8 = {}
        for oname, y_o in (("Oracle_Soft050", y50_ev), ("Oracle_Soft075_Mir128", y75_ev)):
            ora_vs_top8[oname] = {
                "euc_B": eval_metric_r2(y_top8_ev["reas_body"], y_o["reas_body"]),
                "euc_D": eval_metric_r2(y_top8_ev["reas_dec"], y_o["reas_dec"]),
                "jmlp_B": eval_metric_r2(y_top8_ev["reas_body"], y_o["reas_body"], L_jmlp),
                "jmlp_D": eval_metric_r2(y_top8_ev["reas_dec"], y_o["reas_dec"], L_jmlp),
                "euc_T": eval_metric_r2(y_top8_ev["triv_body"], y_o["triv_body"]),
            }
            print(f"  [{oname:22s} vs TRUE y_top8] {ora_vs_top8[oname]}", flush=True)

        # Zero-External-Dataset ChatWrap train/val states
        x_cw_b_tr, x_cw_b_va = cw_cd["body_m"][L][0].to(dev), cw_cd["body_m"][L][1].to(dev)
        x_cw_d_tr, x_cw_d_va = cw_cd["dec_m"][L][0].to(dev), cw_cd["dec_m"][L][1].to(dev)
        x_asst_tr = asst_cd["asst_m"][L][0].to(dev)
        x_tr = torch.cat([x_cw_b_tr, x_cw_d_tr.repeat(4, 1), x_asst_tr], dim=0)
        x_va = torch.cat([x_cw_b_va, x_cw_d_va.repeat(4, 1)], dim=0)

        # Also prepare VocabT1-augmented pool (`0` external human text!) to test lexical coverage boost on L04!
        x_voc = t0t1_cd["t0_vocab_m"][L].to(dev).float() if "t0_vocab_m" in t0t1_cd else t0t1_cd["wg_m"][L][0][:4096].to(dev).float()
        x_tr_voc = torch.cat([x_tr, x_voc[:4096]], dim=0)

        y_tr_top8 = eval_true_top8_chunks(chunks_L, x_tr, rw, mcap=None)
        y_va_top8 = eval_true_top8_chunks(chunks_L, x_va, rw, mcap=None)
        y_tr_top8_voc = torch.cat([y_tr_top8, eval_true_top8_chunks(chunks_L, x_voc[:4096], rw, mcap=None)], dim=0)
        y_tr_50 = eval_chunks_mode(chunks_L, x_tr, rw, "soft", 0.50, None, sc_50)
        y_va_50 = eval_chunks_mode(chunks_L, x_va, rw, "soft", 0.50, None, sc_50)
        y_tr_75 = eval_chunks_mode(chunks_L, x_tr, rw, "soft", 0.75, 1.28, sc_75)
        y_va_75 = eval_chunks_mode(chunks_L, x_va, rw, "soft", 0.75, 1.28, sc_75)

        sc_top8, pm_top8 = score_neurons_general(chunks_L, x_tr, y_tr_top8, rw, -1.0, None, scale_inv_power=0.5)
        sc_top8_voc, pm_voc = score_neurons_general(chunks_L, x_tr_voc, y_tr_top8_voc, rw, -1.0, None, scale_inv_power=0.5)
        sc_035, pm_035 = score_neurons_general(chunks_L, x_tr, y_tr_top8, rw, 0.35, None, scale_inv_power=0.5)
        sc_050, pm_050 = score_neurons_general(chunks_L, x_tr, y_tr_50, rw, 0.50, None, scale_inv_power=0.5)
        sc_075, pm_075 = score_neurons_general(chunks_L, x_tr, y_tr_75, rw, 0.75, 1.28, scale_inv_power=0.5)

        exp_rec: Dict[str, Any] = {}
        specs = [
            # (name, scores, pm, M_ep, m_res, xtr, xva, ytr, yva, yev_tgt, chart_temp, mcap, d_sc, spow)
            ("A0_EP_Top8_to_Top8_M2752", sc_top8, pm_top8, 2752, 0, x_tr, x_va, y_tr_top8, y_va_top8, y_top8_ev, -1.0, None, 1.0, 0.5),
            ("A0b_EP_Top8_to_Top8_M3584", sc_top8, pm_top8, 3584, 0, x_tr, x_va, y_tr_top8, y_va_top8, y_top8_ev, -1.0, None, 1.0, 0.5),
            ("A1_EP_Soft035_to_Top8_M2752", sc_035, pm_035, 2752, 0, x_tr, x_va, y_tr_top8, y_va_top8, y_top8_ev, 0.35, None, 1.0, 0.5),
            ("A2_EP_Soft050_to_Top8_M2752", sc_050, pm_050, 2752, 0, x_tr, x_va, y_tr_top8, y_va_top8, y_top8_ev, 0.50, None, 1.0, 0.5),
            ("A3_EP_Soft050_to_Soft050_M2752", sc_050, pm_050, 2752, 0, x_tr, x_va, y_tr_50, y_va_50, y50_ev, 0.50, None, sc_50, 0.5),
            ("A4_EP_Soft075_Mir128_M2752", sc_075, pm_075, 2752, 0, x_tr, x_va, y_tr_75, y_va_75, y75_ev, 0.75, 1.28, sc_75, 0.5),
            ("A5a_Hyb_EP2240_RLR512_Top8", sc_top8, pm_top8, 2240, 512, x_tr, x_va, y_tr_top8, y_va_top8, y_top8_ev, -1.0, None, 1.0, 0.5),
            ("A5b_Hyb_EP2240_RLR512_Soft050", sc_050, pm_050, 2240, 512, x_tr, x_va, y_tr_top8, y_va_top8, y_top8_ev, 0.50, None, 1.0, 0.5),
            ("A6_EP_Top8_PlusVocab_M2752", sc_top8_voc, pm_voc, 2752, 0, x_tr_voc, x_va, y_tr_top8_voc, y_va_top8, y_top8_ev, -1.0, None, 1.0, 0.5),
        ]
        for cname, smat, pm, m_ep, m_r, xtr_c, xva_c, ytr_c, yva_c, yev_t, ctp, mc_c, d_sc, spw in specs:
            mk, astats = select_mask_balanced(smat, pm, M=m_ep, alpha_debias=0.0, min_per_expert=0)
            rec = fit_exact_prune_and_optional_hybrid(
                chunks_L, mk, xtr_c, xva_c, ytr_c, yva_c, rw, ctp, mc_c, d_sc,
                x_eval, y_top8_ev, yev_t, L_cir, L_jmlp, scale_inv_power=spw, m_res=m_r, res_seed=10000 + L * 100,
            )
            rec["alloc_stats"] = astats
            exp_rec[cname] = rec
            t8 = rec["ep_vs_top8"]
            print(
                f"  [{cname:30s} ({rec['time_s']:4.1f}s)] "
                f"vs_TOP8: Euc(B={t8['euc_reas_body']:+.4f},D={t8['euc_reas_dec']:+.4f},S={t8['euc_sealed_body']:+.4f},SD={t8['euc_sealed_dec']:+.4f},T={t8['euc_triv_body']:+.4f}) | "
                f"J(B={t8['jmlp_reas_body']:+.4f},D={t8['jmlp_reas_dec']:+.4f},SD={t8['jmlp_sealed_dec']:+.4f}) cosD={t8['cos_reas_dec']:.3f}",
                flush=True,
            )
            if "hyb_vs_top8" in rec:
                h8 = rec["hyb_vs_top8"]
                print(
                    f"      +RLR512 HYB ->             "
                    f"vs_TOP8: Euc(B={h8['euc_reas_body']:+.4f},D={h8['euc_reas_dec']:+.4f},S={h8['euc_sealed_body']:+.4f},SD={h8['euc_sealed_dec']:+.4f},T={h8['euc_triv_body']:+.4f}) | "
                    f"J(B={h8['jmlp_reas_body']:+.4f},D={h8['jmlp_reas_dec']:+.4f},SD={h8['jmlp_sealed_dec']:+.4f}) cosD={h8['cos_reas_dec']:.3f}",
                    flush=True,
                )

        results[f"L{L:02d}"] = {
            "elapsed_s": round(time.time() - tl, 1),
            "oracle_vs_top8": ora_vs_top8,
            "variants": exp_rec,
        }
        del chunks_L, metrics, x_tr, x_va, x_tr_voc, y_tr_top8, y_va_top8, y_tr_top8_voc, y_tr_50, y_va_50, y_tr_75, y_va_75
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter10_top8_vs_smooth_and_hybrid_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter10_top8_vs_smooth_and_hybrid_xray",
            "external_datasets_used": 0,
            "training_steps": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "layers": results,
        },
        out_p,
    )
    print(f"\n[zt_iter10] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
