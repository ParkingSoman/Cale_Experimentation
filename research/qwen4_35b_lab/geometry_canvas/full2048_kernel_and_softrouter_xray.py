#!/usr/bin/env python3
"""Iteration 7: 1,000x Full-2048-D MoE Product-Kernel & SoftRouter-SwiGLU Breakthrough (`0` SGD!).

Directly tests WHY `ExactPoly2(r=128)` & `GB3(Q=24)` both hit `0.46` at `L28` and `0.60` at `L20`
(especially `Python = 0.30`), by pitting FIVE genuinely different FULL-`2048`-D + ALL-`256`-EXPERT
continuous-field `0`-SGD operators head-to-head on `L00, L12, L20, L28, L36` (< 5 min on A100!):

  1. `K1_Full2048_Poly2_6k`     : Pure degree-2 full-`2048`-D Nystrom `(x^T c_m)^2` (`M=6,144`, `no_dc`, `0.68B@K512`)
  2. `K2_Full2048_SphRBF_6k`    : Universal scale-homogeneous Spherical-RBF `||x|| * exp(-(1 - x_hat^T c_m)/sig^2)`
                                  (`M=6,144`, multi-scale `sigma=(0.35, 0.70, 1.40)`, `no_dc`, `0.68B@K512`)
  3. `K3a_MoE_Router_LinQuad`   : EXACT 256-expert x Full-2048-D Product Kernel:
                                  `[(p(x)^T p(c_m))*(x^T c_m), (p(x)^T p(c_m))*(x^T c_m)^2]` (`M=3,072 -> 6,144`, `0.55B`)
  4. `K3b_MoE_Router_SphRBF`    : EXACT 256-expert x Universal Spherical-RBF Product Kernel:
                                  `||x|| * (p(x)^T p(c_m)) * exp(-(1 - x_hat^T c_m)/sig^2)` (`M=6,144`, `0.74B`)
  5. `K4_SoftRouter_SwiGLU_3k`  : `3,072` highest-smooth-energy teacher `(g_m, u_m)` neurons modulated by
                                  continuous `C^inf` Softmax router `p_{e(m)}^{(T)}(x)` (`0` hard Top-8 spikes!)
                                  + exact closed-form `W_down` & `W_0*` (`0` SGD, `0.78B@K512`)!
  6. `K5_Hybrid_ProdKern_SwiGLU`: Unified `< 0.80B` combination of `K3b` + `K4` (`6,144` features)!

Logs `(tr_r2, va_r2, ood_ALL, ood_chat, ood_python, ood_prose_clean, ood_prose_relab, eff_df, K99/K95/K90)`
on BOTH `Soft_T0.75_Mir128` AND `Soft_T1.00_Mir128` so we cleanly separate:
  - Input-truncation bottleneck (`r=128` vs full `2,048`-D),
  - Router-rank bottleneck (`12` charts vs all `256` continuous charts),
  - Sample-density / overfitting (`tr_r2` vs `ood_r2`),
  - Residual target spikiness (`T=0.75` vs `T=1.00`)!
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

from eigen_smoothness_and_100pct_core_xray import (  # noqa: E402
    build_tagged_3split_corpus,
    compute_eigen_smoothness_spectrum,
)
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from smooth_core_frontier_xray import (  # noqa: E402
    capped_silu,
    eval_field_metrics,
    solve_ridge_eigen_cv,
)
from smooth_core_oracle_curve import eval_nf4_moe_smooth  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Generic Zero-Materialization Streaming Ridge Solver for Any Continuous Feature Map
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_streaming_feature_ridge(
    feat_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],  # (x_b, p_b) -> [nb, P] fp32
    P: int,
    x_tr: torch.Tensor,
    p_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    p_va: torch.Tensor,
    y_va: torch.Tensor,
    x_od: torch.Tensor,
    p_od: torch.Tensor,
    w0_init: torch.Tensor,
    k_out: int = 2048,
    chunk_n: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Solve `W_0* x + NL(x)` in ONE exact streaming fp64 eigen-ridge CV (`0` SGD, `no_dc`).

    Returns `(pred_tr_sub, pred_va, pred_od, meta)` where `pred_tr_sub` is evaluated on first 4096 balanced train tokens!
    """
    t0 = time.time()
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    N_va = int(x_va.shape[0])
    K = min(int(k_out), D)

    r_tr = y_tr - F.linear(x_tr, w0_init)
    r_va = y_va - F.linear(x_va, w0_init)
    if K < D:
        c_r = (r_tr.double().T @ r_tr.double()) / float(max(N_tr, 1))
        _, vr = torch.linalg.eigh(0.5 * (c_r + c_r.T))
        u_out = vr[:, -K:].flip(1).float().contiguous()
        r_tr_u = r_tr @ u_out
        r_va_u = r_va @ u_out
    else:
        u_out = None
        r_tr_u = r_tr
        r_va_u = r_va

    # Standardize feature columns to unit RMS on train so one ridge lambda is optimal across multi-scale blocks
    col_sq = torch.zeros((P,), dtype=torch.float64, device=dev)
    xtx = torch.zeros((D, D), dtype=torch.float64, device=dev)
    xtp = torch.zeros((D, P), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        xb_d = x_tr[i0:i1].double()
        fb_d = feat_fn(x_tr[i0:i1], p_tr[i0:i1]).double()
        col_sq.add_(fb_d.pow(2).sum(dim=0))
        xtx.add_(xb_d.T @ xb_d)
        xtp.add_(xb_d.T @ fb_d)
        del xb_d, fb_d
    col_inv = (1.0 / (col_sq / float(max(N_tr, 1))).sqrt().clamp_min(1e-5)).float()

    # Exact Frisch-Waugh-Lovell (FWL) linear projection `B_fwl = (X^T X + eps I)^{-1} (X^T Phi_scaled)`
    # Guarantees `Phi_perp = Phi_scaled - X B_fwl` is 100% orthogonal to `W_0 x` -> EXACT JOINT OPTIMUM `(W_0*, W_feat*)`!
    xtx = 0.5 * (xtx + xtx.T)
    xtx.diagonal().add_(1e-6 * max(float(torch.diagonal(xtx).mean().item()), 1e-12))
    B_fwl = torch.linalg.solve(xtx, xtp * col_inv.double().unsqueeze(0))  # [D, P] fp64
    del xtx, xtp

    G = torch.zeros((P, P), dtype=torch.float64, device=dev)
    XtY = torch.zeros((P, K), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        pb = (feat_fn(x_tr[i0:i1], p_tr[i0:i1]) * col_inv.unsqueeze(0)).double() - (x_tr[i0:i1].double() @ B_fwl)
        yb = r_tr_u[i0:i1].double()
        G.add_(pb.T @ pb)
        XtY.add_(pb.T @ yb)
        del pb, yb
    G = 0.5 * (G + G.T)
    md = max(float(torch.diagonal(G).mean().item()), 1e-12)
    evals, evecs = torch.linalg.eigh(G)
    del G
    evals = evals.clamp_min(0.0)
    qt_xty = evecs.T @ XtY
    del XtY

    xv_q = torch.empty((N_va, P), dtype=torch.float64, device=dev)
    for i0 in range(0, N_va, chunk_n):
        i1 = min(i0 + chunk_n, N_va)
        pv = (feat_fn(x_va[i0:i1], p_va[i0:i1]) * col_inv.unsqueeze(0)).double() - (x_va[i0:i1].double() @ B_fwl)
        xv_q[i0:i1] = pv @ evecs
        del pv

    y_tr_sq = max(float(r_tr_u.double().pow(2).sum().item()), 1e-12)
    b_sq = qt_xty.pow(2).sum(dim=1)
    best_rel, best_mse, best_df, best_res_tr_r2 = 1e-8, float("inf"), 0.0, 0.0
    for rel in (1e-8, 1e-6, 1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0):
        inv = 1.0 / (evals + rel * md)
        coef = inv.unsqueeze(1) * qt_xty
        mse = 0.0
        for i0 in range(0, N_va, chunk_n):
            i1 = min(i0 + chunk_n, N_va)
            mse += float((r_va_u[i0:i1].double() - xv_q[i0:i1] @ coef).pow(2).sum().item())
        if mse < best_mse:
            best_mse = mse
            best_rel = rel
            best_df = float((evals * inv).sum().item())
            tr_red = float(((2.0 * inv - evals * inv.pow(2)) * b_sq).sum().item())
            best_res_tr_r2 = 1.0 - max(0.0, y_tr_sq - tr_red) / y_tr_sq
    del xv_q, B_fwl

    w_feat = (evecs @ ((1.0 / (evals + best_rel * md)).unsqueeze(1) * qt_xty)).T.float().contiguous()  # [K, P]
    del evals, evecs, qt_xty

    def _eval_nl(xin: torch.Tensor, pin: torch.Tensor) -> torch.Tensor:
        out_u = torch.empty((int(xin.shape[0]), K), dtype=torch.float32, device=dev)
        for i0 in range(0, int(xin.shape[0]), chunk_n):
            i1 = min(i0 + chunk_n, int(xin.shape[0]))
            pb = feat_fn(xin[i0:i1], pin[i0:i1]) * col_inv.unsqueeze(0)
            out_u[i0:i1] = F.linear(pb, w_feat)
        return (out_u @ u_out.T) if u_out is not None else out_u

    nl_tr = _eval_nl(x_tr, p_tr)
    nl_va = _eval_nl(x_va, p_va)
    nl_od = _eval_nl(x_od, p_od)

    # Exact final FWL joint CV polish of full-rank W_0* against (Y - NL)
    # Note: because `w_feat` was solved on `Phi_perp = Phi - X B_fwl`, `w0_star` cleanly absorbs `-B_fwl @ w_feat^T`
    # when `ridge_grid` starts at `1e-10`!
    w0_star, _ = solve_ridge_eigen_cv(
        x_tr, y_tr - nl_tr, x_va, y_va - nl_va,
        ridge_grid=(1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 1.0),
    )
    n_tr_chk = min(4096, N_tr)
    pred_tr_sub = F.linear(x_tr[:n_tr_chk], w0_star) + nl_tr[:n_tr_chk]
    pred_va = F.linear(x_va, w0_star) + nl_va
    pred_od = F.linear(x_od, w0_star) + nl_od
    del nl_tr, nl_va, nl_od
    return pred_tr_sub, pred_va, pred_od, {
        "P": P,
        "best_rel_lam": best_rel,
        "eff_df": round(best_df, 1),
        "res_tr_r2": round(best_res_tr_r2, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# 2. Anchor Selection (Stratified Diverse Manifold Centers) & SoftRouter Neuron Extractor
# ---------------------------------------------------------------------------

@torch.no_grad()
def select_nystrom_anchors(
    x_tr: torch.Tensor,          # [N_tr, D] fp32
    p_tr: torch.Tensor,          # [N_tr, E] fp32
    M: int,
    seed: int = 2026,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select `M` diverse unit-normalized anchors `(C [M, D], P_C [M, E])` covering train manifold evenly.

    Uses stratified sampling by dominant router expert (so EVERY active expert gets anchors proportional to
    its smooth mass, never starving rare Python/Logic experts!). Strictly `0` SGD, zero leakage!
    """
    N_tr = int(x_tr.shape[0])
    M_eff = min(int(M), N_tr)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Stratified by argmax(p_tr) with balanced sqrt quota + random fill
    top_e = p_tr.argmax(dim=-1).cpu()
    E = int(p_tr.shape[1])
    buckets: List[torch.Tensor] = []
    counts = torch.bincount(top_e, minlength=E)
    active = (counts > 0).nonzero(as_tuple=False).reshape(-1)
    # Proportional to count^0.7 so rare code/logic experts get strong anchor coverage!
    w = counts[active].float().pow(0.7)
    quotas = torch.clamp((w / w.sum() * M_eff).round().long(), min=1)
    # Cap each expert quota at its available count
    quotas = torch.minimum(quotas, counts[active])
    chosen: List[torch.Tensor] = []
    for i_a, e_id in enumerate(active.tolist()):
        idxs = (top_e == e_id).nonzero(as_tuple=False).reshape(-1)
        q = int(quotas[i_a].item())
        perm = idxs[torch.randperm(idxs.numel(), generator=gen)[:q]]
        chosen.append(perm)
    idx_all = torch.cat(chosen, dim=0)
    if idx_all.numel() > M_eff:
        idx_all = idx_all[torch.randperm(idx_all.numel(), generator=gen)[:M_eff]]
    elif idx_all.numel() < M_eff:
        mask = torch.ones(N_tr, dtype=torch.bool)
        mask[idx_all] = False
        rem = mask.nonzero(as_tuple=False).reshape(-1)
        add = rem[torch.randperm(rem.numel(), generator=gen)[: M_eff - idx_all.numel()]]
        idx_all = torch.cat([idx_all, add], dim=0)
    idx_g = idx_all.to(x_tr.device)
    C_unit = F.normalize(x_tr[idx_g], dim=-1).contiguous()
    P_C = p_tr[idx_g].contiguous()
    return C_unit, P_C


@torch.no_grad()
def extract_softrouter_swiglu_neurons(
    moe_layer: Any,              # NF4MoEGPU or (g_w, u_w, d_w) tuple
    p_tr: torch.Tensor,          # [N_tr, E] fp32
    x_tr: torch.Tensor,          # [N_tr, D] fp32
    M: int = 3072,
    mirror_cap: float = 1.28,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract `M` highest ACTUAL SMOOTH ENERGY `(g_m, u_m, parent_e_m)` neurons (`0` SGD, zero task labels!).

    Unlike raw Frobenius norm, scores every neuron `(e, c)` by its TRUE smooth activity contribution:
        score(e, c) = ||d_{e,c}||_2 * RMS_x( p_e^{(T)}(x) * cap_silu(g_{e,c}^T x) * (u_{e,c}^T x) )
    measured on a small 2,048-token sample of `x_tr`! Takes `< 0.7s` per layer on A100!
    """
    dev = x_tr.device
    xs = x_tr[:2048]
    ps = p_tr[:2048]
    if isinstance(moe_layer, tuple):
        g_all, u_all, d_all = moe_layer
        E, C = int(g_all.shape[0]), int(g_all.shape[1])
    else:
        E, C = int(moe_layer.num_experts), int(moe_layer.gu_packed.shape[1]) // 2
        g_all = None

    M_eff = min(int(M), E * C)
    scores_all = torch.empty((E, C), dtype=torch.float32, device=dev)

    if g_all is not None:
        for e in range(E):
            ge, ue, de = g_all[e].float(), u_all[e].float(), d_all[e].float()
            act = capped_silu(F.linear(xs, ge), mirror_cap) * F.linear(xs, ue)  # [2048, C]
            act_w = act * ps[:, e : e + 1]
            scores_all[e] = de.norm(dim=0) * act_w.pow(2).mean(dim=0).sqrt()
    else:
        xs_bf = xs.bfloat16()
        for e0 in range(0, E, 32):
            e1 = min(e0 + 32, E)
            be = e1 - e0
            e_ids = torch.arange(e0, e1, device=dev, dtype=torch.long)
            gu_blk = moe_layer._dequant_subset(moe_layer.gu_packed, moe_layer.gu_scales, e_ids, torch.bfloat16)
            dn_blk = moe_layer._dequant_subset(moe_layer.dn_packed, moe_layer.dn_scales, e_ids, torch.bfloat16)
            g_w, u_w = gu_blk.chunk(2, dim=1)  # [be, C, D]
            g_act = F.linear(xs_bf, g_w.reshape(be * C, -1)).float().view(int(xs.shape[0]), be, C)
            u_act = F.linear(xs_bf, u_w.reshape(be * C, -1)).float().view(int(xs.shape[0]), be, C)
            act = capped_silu(g_act, mirror_cap) * u_act
            act_w = act * ps[:, e0:e1].unsqueeze(-1)
            dn_n = dn_blk.float().norm(dim=1)  # [be, C]
            scores_all[e0:e1] = dn_n * act_w.pow(2).mean(dim=0).sqrt()
            del gu_blk, dn_blk, g_w, u_w, g_act, u_act, act, act_w

    # Globally pick top-M_eff neurons across all 131,072 smooth-energy-ranked neurons!
    flat_top = torch.topk(scores_all.reshape(-1), k=M_eff).indices
    parent_e = (flat_top // C).long()
    child_c = (flat_top % C).long()

    # Gather `(W_gate, W_up)` cleanly grouped by expert
    D = int(x_tr.shape[1])
    wg_out = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    wu_out = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    if g_all is not None:
        wg_out = g_all[parent_e, child_c].float().contiguous()
        wu_out = u_all[parent_e, child_c].float().contiguous()
    else:
        for e0 in range(0, E, 32):
            e1 = min(e0 + 32, E)
            m_blk = (parent_e >= e0) & (parent_e < e1)
            if not bool(m_blk.any().item()):
                continue
            idx_m = m_blk.nonzero(as_tuple=False).reshape(-1)
            e_ids = torch.arange(e0, e1, device=dev, dtype=torch.long)
            gu_blk = moe_layer._dequant_subset(moe_layer.gu_packed, moe_layer.gu_scales, e_ids, torch.bfloat16).float()
            loc_e = parent_e[idx_m] - e0
            loc_c = child_c[idx_m]
            wg_out[idx_m] = gu_blk[loc_e, loc_c, :]
            wu_out[idx_m] = gu_blk[loc_e, C + loc_c, :]
            del gu_blk

    return wg_out, wu_out, parent_e


# ---------------------------------------------------------------------------
# 3. Local Smoke Test
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(17)
    D, E, C = 32, 8, 16
    x_tr = torch.randn(1200, D) * 0.5
    x_va = torch.randn(300, D) * 0.5
    x_od = torch.randn(300, D) * 0.5
    rw = F.normalize(torch.randn(E, D), dim=-1)
    g_w = torch.randn(E, C, D) * 0.25
    u_w = torch.randn(E, C, D) * 0.25
    d_w = torch.randn(E, D, C) * 0.25

    def _moe(x):
        p = F.softmax(F.linear(x, rw) / 0.75, dim=-1)
        y = torch.zeros_like(x)
        for e in range(E):
            act = capped_silu(F.linear(x, g_w[e]), 1.28) * F.linear(x, u_w[e])
            y.add_(p[:, e : e + 1] * F.linear(act, d_w[e]))
        return y

    y_tr, y_va, y_od = _moe(x_tr), _moe(x_va), _moe(x_od)
    p_tr = F.softmax(F.linear(x_tr, rw) / 0.75, dim=-1)
    p_va = F.softmax(F.linear(x_va, rw) / 0.75, dim=-1)
    p_od = F.softmax(F.linear(x_od, rw) / 0.75, dim=-1)
    w0_i, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)

    C_u, P_c = select_nystrom_anchors(x_tr, p_tr, M=192)
    x_rms = float(x_tr.norm(dim=-1).pow(2).mean().sqrt().clamp_min(1e-5).item())
    # Test K3a (Router x Lin+Quad), K3b (Router x Radial-Matched SphRBF), & K4 (SoftRouter-SwiGLU)
    def _k3b(xb, pb):
        xn = xb.norm(dim=-1, keepdim=True)
        xh = xb / xn.clamp_min(1e-6)
        rad = xn * torch.tanh(xn / x_rms)  # quadratic near 0, linear at large ||x||, matching capped_silu!
        dot = xh @ C_u.T
        pdot = pb @ P_c.T
        return rad * pdot * torch.exp(-(1.0 - dot).clamp_min(0.0) / (0.85 ** 2))

    _, pva_3b, pod_3b, _ = solve_streaming_feature_ridge(_k3b, 192, x_tr, p_tr, y_tr, x_va, p_va, y_va, x_od, p_od, w0_i, k_out=D)
    wg, wu, pe = extract_softrouter_swiglu_neurons((g_w, u_w, d_w), p_tr, x_tr, M=E * C)
    def _k4(xb, pb):
        return pb[:, pe] * capped_silu(F.linear(xb, wg), 1.28) * F.linear(xb, wu)
    _, pva_4, pod_4, _ = solve_streaming_feature_ridge(_k4, E * C, x_tr, p_tr, y_tr, x_va, p_va, y_va, x_od, p_od, w0_i, k_out=D)

    r2_3b = eval_field_metrics(y_od, pod_3b)["r2"]
    r2_4 = eval_field_metrics(y_od, pod_4)["r2"]
    assert r2_4 > 0.999, f"SoftRouter-SwiGLU exact recovery failed: {r2_4}"
    assert r2_3b > 0.15, f"MoE Product Kernel smoke too low: {r2_3b}"
    # Verify strict no_dc!
    z0 = torch.zeros((4, D))
    p0 = torch.full((4, E), 1.0 / E)
    assert float(_k3b(z0, p0).abs().max().item()) == 0.0
    assert float(_k4(z0, p0).abs().max().item()) == 0.0
    print(f"[iter7 SMOKE PASS — 0 SGD] K3b_RouterSphRBF={r2_3b:.4f} | K4_SoftRouterSwiGLU={r2_4:.4f} | no_dc=0.0!")


# ---------------------------------------------------------------------------
# 4. Main A100 Iteration-7 Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--n_chat", type=int, default=220)
    ap.add_argument("--n_py", type=int, default=120)
    ap.add_argument("--n_prose", type=int, default=100)
    ap.add_argument("--max_len", type=int, default=144)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    D, dev = engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    tr_s, va_s, ood_s, c_meta = build_tagged_3split_corpus(
        engine.tokenizer, engine.V, n_chat=args.n_chat, n_py=args.n_py, n_prose=args.n_prose, max_len=args.max_len
    )
    all_tagged = tr_s + va_s + ood_s
    n_tr_d, n_va_d = len(tr_s), len(va_s)
    B = len(all_tagged)
    T_max = max(len(s) for _, s in all_tagged)
    ids_all = torch.full((B, T_max), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T_max), dtype=torch.long)
    for i, (_, s) in enumerate(all_tagged):
        ids_all[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_all[i, : len(s)] = 1

    probe_L = [0, 12, 20, 28, 36]
    skip_sink = 4
    p_x_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_va: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_od: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    od_tags: List[str] = []

    print(f"[iter7] Collecting hidden states across {B} tagged docs on {probe_L}...", flush=True)
    for i0 in range(0, B, 16):
        i1 = min(i0 + 16, B)
        out = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=probe_L)
        for bi in range(i1 - i0):
            di = i0 + bi
            tag = all_tagged[di][0]
            sl = int(am_all[di].sum().item())
            if sl <= skip_sink:
                continue
            for L in probe_L:
                xm = out["m_in"][L][bi, skip_sink:sl].float()
                if di < n_tr_d:
                    p_x_tr[L].append(xm)
                elif di < n_tr_d + n_va_d:
                    p_x_va[L].append(xm)
                else:
                    p_x_od[L].append(xm)
                    if L == probe_L[0]:
                        od_tags.extend([tag] * (sl - skip_sink))
        del out
    print(f"[iter7] Collected in {time.time()-t0:.1f}s!", flush=True)

    dom_masks = {
        dom: torch.tensor([t == dom for t in od_tags], dtype=torch.bool, device=dev)
        for dom in ("chat", "python", "prose_clean", "prose_relab")
    }

    def _dom_r2(y_o: torch.Tensor, p_o: torch.Tensor) -> Dict[str, float]:
        out_d = {"ALL": eval_field_metrics(y_o, p_o)["r2"]}
        for dn, dm in dom_masks.items():
            if int(dm.sum().item()) > 10:
                out_d[dn] = eval_field_metrics(y_o[dm], p_o[dm])["r2"]
        return out_d

    results_L: Dict[str, Any] = {}
    for L in probe_L:
        xtr = torch.cat(p_x_tr[L], dim=0).to(dev)
        xva = torch.cat(p_x_va[L], dim=0).to(dev)
        xod = torch.cat(p_x_od[L], dim=0).to(dev)
        rw = engine.layers[L].mlp.gate.weight.float().to(dev)
        moe = engine.moe_nf4[L]
        print(f"\n==================== LAYER L{L:02d} (N_tr={xtr.shape[0]}, N_va={xva.shape[0]}, N_ood={xod.shape[0]}) ====================", flush=True)

        layer_rec: Dict[str, Any] = {}
        for tname, temp in [("Soft_T0.75_Mir128", 0.75), ("Soft_T1.00_Mir128", 1.00)]:
            print(f"  --- Target: {tname} ---", flush=True)
            ytr = eval_nf4_moe_smooth(moe, xtr.bfloat16(), rw, routing_mode="soft", temp=temp, mirror_cap=1.28).float()
            yva = eval_nf4_moe_smooth(moe, xva.bfloat16(), rw, routing_mode="soft", temp=temp, mirror_cap=1.28).float()
            yod = eval_nf4_moe_smooth(moe, xod.bfloat16(), rw, routing_mode="soft", temp=temp, mirror_cap=1.28).float()
            ptr = F.softmax(F.linear(xtr, rw) / temp, dim=-1)
            pva = F.softmax(F.linear(xva, rw) / temp, dim=-1)
            pod = F.softmax(F.linear(xod, rw) / temp, dim=-1)
            w0_init, w0_cv = solve_ridge_eigen_cv(xtr, ytr, xva, yva)
            C6k, P6k = select_nystrom_anchors(xtr, ptr, M=6144, seed=2026 + L)
            C3k, P3k = C6k[:3072], P6k[:3072]
            x_rms = float(xtr.norm(dim=-1).pow(2).mean().sqrt().clamp_min(1e-5).item())

            # Build all 7 Full-2048-D / All-256-Expert Continuous Operators!
            t_rec: Dict[str, Any] = {"W0_ood": _dom_r2(yod, F.linear(xod, w0_init))}

            # 1. K1: Full-2048-D Pure Quadratic Nystrom `(x^T c_m)^2` (`M=6,144`)
            def _f_k1(xb, pb):
                return (xb @ C6k.T).pow(2)

            # 2. K2: Full-2048-D Multi-Scale Radial-Matched Spherical-RBF (`M=6,144`, 3 scales x 2,048!)
            def _f_k2(xb, pb):
                xn = xb.norm(dim=-1, keepdim=True)
                xh = xb / xn.clamp_min(1e-6)
                rad = xn * torch.tanh(xn / x_rms)
                d0 = (1.0 - xh @ C6k[:2048].T).clamp_min(0.0)
                d1 = (1.0 - xh @ C6k[2048:4096].T).clamp_min(0.0)
                d2 = (1.0 - xh @ C6k[4096:6144].T).clamp_min(0.0)
                return rad * torch.cat([
                    torch.exp(-d0 / (0.45 ** 2)),
                    torch.exp(-d1 / (0.85 ** 2)),
                    torch.exp(-d2 / (1.50 ** 2)),
                ], dim=-1)

            # 3. K3a: EXACT 256-Expert x Full-2048-D Linear+Quadratic Product Kernel (`M=3,072 -> 6,144`!)
            def _f_k3a(xb, pb):
                xdot = xb @ C3k.T
                pdot = pb @ P3k.T
                return torch.cat([pdot * xdot, pdot * xdot.pow(2)], dim=-1)

            # 4. K3b: EXACT 256-Expert x Multi-Scale Radial-Matched Spherical-RBF Product Kernel (`M=6,144`!)
            def _f_k3b(xb, pb):
                xn = xb.norm(dim=-1, keepdim=True)
                xh = xb / xn.clamp_min(1e-6)
                rad = xn * torch.tanh(xn / x_rms)
                pdot = pb @ P6k.T
                d0 = (1.0 - xh @ C6k[:2048].T).clamp_min(0.0)
                d1 = (1.0 - xh @ C6k[2048:4096].T).clamp_min(0.0)
                d2 = (1.0 - xh @ C6k[4096:6144].T).clamp_min(0.0)
                ker = torch.cat([
                    torch.exp(-d0 / (0.45 ** 2)),
                    torch.exp(-d1 / (0.85 ** 2)),
                    torch.exp(-d2 / (1.50 ** 2)),
                ], dim=-1)
                return rad * pdot * ker

            # 5. K4: `3,072` Highest-Smooth-Energy Teacher SwiGLU Neurons with `C^inf` Softmax Router `p_{e(m)}(x)`!
            wg_3k, wu_3k, pe_3k = extract_softrouter_swiglu_neurons(moe, ptr, xtr, M=3072, mirror_cap=1.28)
            def _f_k4(xb, pb):
                return pb[:, pe_3k] * capped_silu(F.linear(xb, wg_3k), 1.28) * F.linear(xb, wu_3k)

            # 6. K4b: `6,144` Highest-Smooth-Energy Teacher SwiGLU Neurons with `C^inf` Softmax Router!
            wg_6k, wu_6k, pe_6k = extract_softrouter_swiglu_neurons(moe, ptr, xtr, M=6144, mirror_cap=1.28)
            def _f_k4b(xb, pb):
                return pb[:, pe_6k] * capped_silu(F.linear(xb, wg_6k), 1.28) * F.linear(xb, wu_6k)

            # 7. K5: Unified Hybrid `3,072 SoftRouter-SwiGLU + 3,072 MoE Router x Radial-Matched SphRBF` (`P=6,144`!)
            def _f_k5(xb, pb):
                sw = pb[:, pe_3k] * capped_silu(F.linear(xb, wg_3k), 1.28) * F.linear(xb, wu_3k)
                xn = xb.norm(dim=-1, keepdim=True)
                xh = xb / xn.clamp_min(1e-6)
                rad = xn * torch.tanh(xn / x_rms)
                pdot = pb @ P3k.T
                dist = (1.0 - xh @ C3k.T).clamp_min(0.0)
                rbf = rad * pdot * torch.exp(-dist / (0.80 ** 2))
                return torch.cat([sw, rbf], dim=-1)

            ops_list = [
                ("K1_Full2048_Poly2_6k",     _f_k1,  6144, "0.68B@K512"),
                ("K2_Full2048_SphRBF_6k",    _f_k2,  6144, "0.68B@K512"),
                ("K3a_MoE_Router_LinQuad_6k", _f_k3a, 6144, "0.55B@K512"),
                ("K3b_MoE_Router_SphRBF_6k",  _f_k3b, 6144, "0.74B@K512"),
                ("K4_SoftRouter_SwiGLU_3k",   _f_k4,  3072, "0.78B@K512"),
                ("K4b_SoftRouter_SwiGLU_6k",  _f_k4b, 6144, "1.39B@K512/0.78B@r1k"),
                ("K5_Hybrid_Swi3k_ProdRBF3k", _f_k5,  6144, "1.09B@K512"),
            ]

            best_name, best_ood_r2, best_pva, best_pod = "", -9.0, None, None
            for oname, ofn, oP, osize in ops_list:
                # Only run K4b/K5 on T0.75 to keep runtime blazing fast (~4.5 min total!)
                if temp > 0.8 and oname in ("K1_Full2048_Poly2_6k", "K2_Full2048_SphRBF_6k", "K4b_SoftRouter_SwiGLU_6k"):
                    continue
                ptr_s, pva_s, pod_s, meta_s = solve_streaming_feature_ridge(
                    ofn, oP, xtr, ptr, ytr, xva, pva, yva, xod, pod, w0_init, k_out=D
                )
                tr_r2 = eval_field_metrics(ytr[:4096], ptr_s)["r2"]
                va_r2 = eval_field_metrics(yva, pva_s)["r2"]
                dom_o = _dom_r2(yod, pod_s)
                t_rec[oname] = {
                    **meta_s,
                    "size_note": osize,
                    "tr_r2": tr_r2,
                    "va_r2": va_r2,
                    "ood_dom": dom_o,
                    "gap_tr_ood": round(tr_r2 - dom_o["ALL"], 4),
                }
                print(
                    f"    [{oname:<26} {meta_s['elapsed_s']:4.1f}s df={meta_s['eff_df']:6.1f}] "
                    f"tr={tr_r2:.4f} va={va_r2:.4f} | OOD={dom_o['ALL']:.4f} "
                    f"(chat={dom_o['chat']:.4f} py={dom_o['python']:.4f} clean={dom_o['prose_clean']:.4f} relab={dom_o['prose_relab']:.4f}) "
                    f"gap={tr_r2 - dom_o['ALL']:+.4f}",
                    flush=True,
                )
                if dom_o["ALL"] > best_ood_r2:
                    best_ood_r2 = dom_o["ALL"]
                    best_name = oname
                    best_pva = pva_s
                    best_pod = pod_s
                del ptr_s
                torch.cuda.empty_cache()

            if best_pva is not None and best_pod is not None:
                _, spec = compute_eigen_smoothness_spectrum(yva, best_pva, yod, best_pod)
                t_rec["best_op"] = best_name
                t_rec["eig_smooth_best"] = spec
                print(
                    f"    >>> [BEST {tname}: {best_name} OOD={best_ood_r2:.4f}] "
                    f"EigK99={spec['max_K_cum_r2_ge_0.99']} K95={spec['max_K_cum_r2_ge_0.95']} K90={spec['max_K_cum_r2_ge_0.90']} | "
                    f"K256={spec['curve']['256']['eig_smooth_ood_r2']:.4f}(PCA {spec['curve']['256']['naive_pca_ood_r2']:.4f}) | "
                    f"K512={spec['curve']['512']['eig_smooth_ood_r2']:.4f}(PCA {spec['curve']['512']['naive_pca_ood_r2']:.4f})",
                    flush=True,
                )
            layer_rec[tname] = t_rec
            del ytr, yva, yod, ptr, pva, pod, C6k, P6k, wg_3k, wu_3k, pe_3k, wg_6k, wu_6k, pe_6k
            torch.cuda.empty_cache()

        results_L[f"L{L:02d}"] = layer_rec
        del xtr, xva, xod
        p_x_tr[L] = p_x_va[L] = p_x_od[L] = []
        torch.cuda.empty_cache()

    out_json = out_dir / "full2048_kernel_and_softrouter_xray.json"
    _atomic_json_save(
        {
            "phase": "iter7_full2048_kernel_and_softrouter_xray",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "corpus_meta": c_meta,
            "layers": results_L,
        },
        out_json,
    )
    print(f"\n[iter7] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
