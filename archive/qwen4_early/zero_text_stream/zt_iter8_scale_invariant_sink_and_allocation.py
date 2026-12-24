#!/usr/bin/env python3
"""ZT-Iter 8: Scale-Invariant (`1 / ||y_i||^2`) Sink-Hijack Fix + Expert-Balanced Allocation + ExactPrune Polish (`0` Human Datasets, `0` SGD, `< 2.93B`!).

Tests the two surgical hypotheses raised by ZT-Iter 7 (where `< 2.93B` `ExactPrune` beat `UniSwiGLU` 8/8 times
and hit `L20 J_mlp = +0.695 / +0.693`, yet `L04` & `L15` lagged on `ReasBody` while spiking on `ReasDec`):
  1. **Hypothesis 1 (Sink-Token L2 Hijack on `L04` & `L15`):**
     Audit the exact `||y_i||` distribution (`p50, p95, p99, max`) of `x_asst`, `x_fp`, `x_wg`, and `x_rb`!
     If 1–3% sink/header tokens have `10x–100x` `||y_i||` (`100x–10,000x` squared L2 vote!), then
     **Scale-Invariant Relative-Error Weighting** `w_i = 1 / (||y_i||^2 + med_y^2)` gives EVERY token 1 equal vote
     in BOTH neuron selection AND `W_0` / `D` / `UniSwiGLU` fitting!
  2. **Hypothesis 2 (Hub-Expert Starvation in Global Top-M):**
     Audit how many of the `256` experts receive `0` neurons under global Top-`2,816` selection, and test
     **De-Biased / Balanced Allocation** (`score_bal = score / (p_bar_e^alpha)` + optional `min_per_expert` floor)
     so hub/sink experts cannot starve the reasoning experts!
  3. **Tests `< 2.93B` (`M = 2,816 + W_0`) across `L04, L15, L20, L28` on `T050_NoCap`, `T075_Mir128`, and `T125_Mir128`,**
     including **Scale-Invariant `ExactPrune`** vs **Scale-Invariant `UniSwiGLU` (`M=3584`)** AND **`0`-Token Scale-Invariant Anti-Axis**!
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
from zt_iter2_router_tilted_gauge_solver import select_top_swiglu_circuit_init  # noqa: E402
from zt_iter3_stationary_fixed_point_fusion import build_antiaxis_geometry_and_audit  # noqa: E402


@torch.no_grad()
def norm_stats(t: torch.Tensor) -> Dict[str, float]:
    n = t.float().norm(dim=-1)
    return {
        "p50": round(float(torch.quantile(n, 0.50).item()), 3),
        "p95": round(float(torch.quantile(n, 0.95).item()), 3),
        "p99": round(float(torch.quantile(n, 0.99).item()), 3),
        "max": round(float(n.max().item()), 3),
        "p99_over_p50": round(float(torch.quantile(n, 0.99).item() / max(float(torch.quantile(n, 0.50).item()), 1e-6)), 2),
        "max_over_p50": round(float(n.max().item() / max(float(torch.quantile(n, 0.50).item()), 1e-6)), 2),
    }


@torch.no_grad()
def compute_scale_inv_weights(y: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    """Per-token sqrt-weight `sw_i = (med / sqrt(||y_i||^2 + med^2))^power` so giant sink tokens cannot hijack L2!"""
    yn2 = y.float().pow(2).sum(dim=-1)  # [N]
    med2 = float(torch.median(yn2).clamp_min(1e-8).item())
    # Weight on squared error is `w_i = (med2 / (yn2 + med2))^power`; return `sqrt(w_i)` to multiply `(x_i, y_i)`!
    w = (med2 / (yn2 + med2)).clamp(1e-4, 2.0).pow(float(power))
    return w.sqrt().contiguous()


@torch.no_grad()
def score_neurons_scale_invariant(
    chunks_L: List[Dict[str, torch.Tensor]],
    x_probe: torch.Tensor,
    y_probe: torch.Tensor,
    rw: torch.Tensor,
    temp: float,
    mcap: Optional[float],
    G_metric: Optional[torch.Tensor] = None,
    scale_inv_power: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(scores [256, 512], p_mean [256])` with exact per-token scale-invariant weighting `w_i`!"""
    dev = x_probe.device
    E_tot = sum(int(ch["e1"]) - int(ch["e0"]) for ch in chunks_L)
    C = int(chunks_L[0]["dn_full"].shape[2])
    D = int(chunks_L[0]["dn_full"].shape[1])
    N = int(x_probe.shape[0])
    mc = float(mcap) if mcap is not None else 0.0
    Gm = G_metric.float().to(dev) if G_metric is not None else None

    p_pr = F.softmax(F.linear(x_probe.float(), rw.float()) / max(float(temp), 1e-4), dim=-1)  # [N, 256]
    p_mean = p_pr.mean(dim=0)  # [256]
    w_tok = (compute_scale_inv_weights(y_probe, power=scale_inv_power).pow(2) if scale_inv_power > 0.0 else torch.ones((N,), device=dev))
    w_tok = w_tok / w_tok.mean().clamp_min(1e-8)

    scores = torch.zeros((E_tot, C), dtype=torch.float32, device=dev)
    xb = x_probe.to(torch.bfloat16)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        dn_f = ch["dn_full"].float().permute(0, 2, 1).reshape(be * C, D)
        dn_sq = (((dn_f @ Gm) * dn_f).sum(dim=-1).view(be, C).clamp_min(0.0) if Gm is not None else dn_f.pow(2).sum(dim=-1).view(be, C))
        # Accumulate weighted mean in 2048-token chunks!
        acc = torch.zeros((be, C), dtype=torch.float64, device=dev)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            nb = i1 - i0
            ga = F.linear(xb[i0:i1], ch["g_full"].reshape(be * C, D)).float().view(nb, be, C)
            ua = F.linear(xb[i0:i1], ch["u_full"].reshape(be * C, D)).float().view(nb, be, C)
            act2 = (capped_silu(ga, mc) * ua * p_pr[i0:i1, e0:e1].unsqueeze(-1)).pow(2)  # [nb, be, C]
            acc.add_((act2 * w_tok[i0:i1].view(nb, 1, 1)).double().sum(dim=0))
            del ga, ua, act2
        scores[e0:e1] = (acc / float(N)).float() * dn_sq
        del dn_f, dn_sq, acc
    return scores, p_mean


@torch.no_grad()
def select_mask_balanced(
    scores: torch.Tensor,         # [256, 512]
    p_mean: torch.Tensor,         # [256]
    M: int,
    alpha_debias: float = 0.0,    # divides expert score by `(p_mean + eps)^alpha` to stop hub-expert hogging!
    min_per_expert: int = 0,      # optional guaranteed minimum top neurons per expert!
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    E, C = int(scores.shape[0]), int(scores.shape[1])
    adj = scores.clone()
    if alpha_debias > 0.0:
        pm_norm = (p_mean / p_mean.mean().clamp_min(1e-8)).clamp_min(0.05)
        adj = adj / pm_norm.pow(float(alpha_debias)).unsqueeze(1)
    mk = torch.zeros((E, C), dtype=torch.bool, device=scores.device)
    if min_per_expert > 0:
        _, top_e = torch.topk(adj, k=min(int(min_per_expert), C), dim=1)
        mk.scatter_(1, top_e, True)
    rem = int(M) - int(mk.sum().item())
    if rem > 0:
        adj_rem = adj.masked_fill(mk, -1.0).reshape(-1)
        _, top_r = torch.topk(adj_rem, k=min(rem, int(adj_rem.numel())))
        mk_flat = mk.reshape(-1)
        mk_flat[top_r] = True
        mk = mk_flat.view(E, C)
    cnts = mk.sum(dim=1)
    stats = {
        "n_zero_experts": int((cnts == 0).sum().item()),
        "max_per_expert": int(cnts.max().item()),
        "p50_per_expert": int(cnts.median().item()),
        "top5_experts_share": round(float(torch.topk(cnts, k=5).values.sum().item() / max(int(M), 1)), 3),
    }
    return mk, stats


@torch.no_grad()
def fit_exact_prune_scale_invariant(
    chunks_L: List[Dict[str, torch.Tensor]],
    keep_mask: torch.Tensor,
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_tr_t: torch.Tensor,
    y_va_t: torch.Tensor,
    rw: torch.Tensor,
    temp: float,
    mcap: Optional[float],
    scale: float,
    x_eval_dict: Dict[str, torch.Tensor],
    y_eval_dict: Dict[str, torch.Tensor],
    L_cir: torch.Tensor,
    L_jmlp: torch.Tensor,
    scale_inv_power: float = 1.0,
) -> Dict[str, Any]:
    """Scale-Invariant (`w_i = 1/(||y_i||^2 + med^2)^p`) Bug-Fixed ExactPrune (`M + W_0 + Anchored D_refit`)!"""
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
        D_init[pos] = ch["dn_full"][le, :, lc].float() * float(scale)

    def _hidden(xi: torch.Tensor) -> torch.Tensor:
        p = F.softmax(F.linear(xi.float(), rw.float()) / max(float(temp), 1e-4), dim=-1)
        return capped_silu(F.linear(xi.float(), G_f), mc) * F.linear(xi.float(), U_f) * p[:, e_idx]

    def _eval(xi: torch.Tensor, W0: Optional[torch.Tensor], D_mat: torch.Tensor) -> torch.Tensor:
        N = int(xi.shape[0])
        y = torch.zeros((N, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, 4096):
            i1 = min(i0 + 4096, N)
            y[i0:i1] = _hidden(xi[i0:i1]) @ D_mat
        if W0 is not None:
            y = y + F.linear(xi.float(), W0.float())
        return y

    zf_rec = {}
    for sp, xe in x_eval_dict.items():
        pr0 = _eval(xe, None, D_init)
        zf_rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0)
        zf_rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0, L_cir)
        zf_rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0, L_jmlp)

    # Scale-invariant sqrt-weights on training & validation tokens!
    sw_tr = compute_scale_inv_weights(y_tr_t, power=scale_inv_power) if scale_inv_power > 0.0 else torch.ones((int(x_tr.shape[0]),), device=dev)
    sw_va = compute_scale_inv_weights(y_va_t, power=scale_inv_power) if scale_inv_power > 0.0 else torch.ones((int(x_va.shape[0]),), device=dev)

    res_tr = y_tr_t - _eval(x_tr, None, D_init)
    res_va = y_va_t - _eval(x_va, None, D_init)
    # Weighted ridge for W0: `min || sw * (res - F.linear(x, W0)) ||^2` == `solve_ridge(sw*x, sw*res)`!!
    W0_res, _ = solve_ridge_eigen_cv(x_tr * sw_tr.unsqueeze(1), res_tr * sw_tr.unsqueeze(1), x_va * sw_va.unsqueeze(1), res_va * sw_va.unsqueeze(1))

    # Weighted anchored ridge for `Delta_D`!
    res2_tr = res_tr - F.linear(x_tr.float(), W0_res.float())
    res2_va = res_va - F.linear(x_va.float(), W0_res.float())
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

    res_post_tr = y_tr_t - _eval(x_tr, None, best_D)
    res_post_va = y_va_t - _eval(x_va, None, best_D)
    W0_final, _ = solve_ridge_eigen_cv(x_tr * sw_tr.unsqueeze(1), res_post_tr * sw_tr.unsqueeze(1), x_va * sw_va.unsqueeze(1), res_post_va * sw_va.unsqueeze(1))

    dr_rec = {}
    for sp, xe in x_eval_dict.items():
        pr2 = _eval(xe, W0_final, best_D)
        dr_rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2)
        dr_rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2, L_cir)
        dr_rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2, L_jmlp)

    return {"time_s": round(time.time() - t0, 1), "zero_fit": zf_rec, "w0_plus_d_refit": dr_rec}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    # Verify scale-invariant weights crush a 100x outlier spike down to ~1 equal vote!
    y = torch.randn(1000, 32)
    y[0] *= 100.0
    sw = compute_scale_inv_weights(y, power=1.0)
    eff_vote_0 = float((y[0] * sw[0]).pow(2).sum().item())
    eff_vote_med = float((y[1:] * sw[1:].unsqueeze(1)).pow(2).sum(dim=-1).median().item())
    assert eff_vote_0 < 3.0 * eff_vote_med, f"Outlier not tamed: {eff_vote_0} vs {eff_vote_med}"
    print(f"[zt_iter8 SMOKE PASS] Scale-invariant weighting tamed 10,000x energy spike to {eff_vote_0/eff_vote_med:.2f}x median!")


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
    asst_cd = torch.load("/content/cache/zt_asst_fp_v3_min_4L.pt", map_location="cpu", weights_only=False)
    fp_cd = torch.load("/content/cache/zt_stationary_fp_v2_min_4L.pt", map_location="cpu", weights_only=False)
    wg_cd = torch.load("/content/cache/zt_iter3_t0t1_m_in_v1.pt", map_location="cpu", weights_only=False)

    target_Ls = bench["target_layers"]
    embed_cov = bench["embed_cov"]
    vocab_geo = bench["vocab_geo"]
    D = int(bench["D"])
    nf4_dir = Path(args.cache_dir).parent / "qwen4_nf4_gpu_cache"

    results: Dict[str, Any] = {}
    for L in target_Ls:
        tl = time.time()
        print(f"\n==================== LAYER L{L:02d} — ZT-ITER 8 (SINK-SPIKE AUDIT + SCALE-INVARIANT BALANCED EXACT-PRUNE!) ====================", flush=True)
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
        sc_50 = float(ev_L["scales"]["T050_NoCap"])
        sc_75 = float(ev_L["scales"]["T075_Mir128"])
        sc_125 = float(ev_L["scales"]["T125_Mir128"])
        y50 = {k: ev_L["targets"]["T050_NoCap"][k].to(dev).float() for k in x_eval}
        y75 = {k: ev_L["targets"]["T075_Mir128"][k].to(dev).float() for k in x_eval}
        y125 = {k: ev_L["targets"]["T125_Mir128"][k].to(dev).float() for k in x_eval}

        x_asst_tr, x_asst_va = asst_cd["asst_m"][L][0].to(dev), asst_cd["asst_m"][L][1].to(dev)
        x_fp_tr, x_fp_va = fp_cd["fp_m"][L][0].to(dev), fp_cd["fp_m"][L][1].to(dev)
        x_wg_tr = wg_cd["wg_m"][L][0].to(dev)
        x_pool_tr = torch.cat([x_asst_tr, x_asst_tr, x_fp_tr, x_wg_tr[:8192]], dim=0)
        x_pool_va = torch.cat([x_asst_va, x_fp_va], dim=0)

        y_asst_tr50 = eval_chunks_mode(chunks_L, x_asst_tr, rw, "soft", 0.50, None, sc_50)
        y_pool_tr50 = eval_chunks_mode(chunks_L, x_pool_tr, rw, "soft", 0.50, None, sc_50)
        y_pool_va50 = eval_chunks_mode(chunks_L, x_pool_va, rw, "soft", 0.50, None, sc_50)
        y_asst_va50 = eval_chunks_mode(chunks_L, x_asst_va, rw, "soft", 0.50, None, sc_50)

        # 1. SINK-SPIKE NORM AUDIT (exposes exact `max/p50` ratio on every river!)
        sink_audit = {
            "y_reas_body": norm_stats(y50["reas_body"]),
            "y_reas_dec": norm_stats(y50["reas_dec"]),
            "y_asst_tr": norm_stats(y_asst_tr50),
            "y_pool_tr": norm_stats(y_pool_tr50),
        }
        print(f"  [SINK-SPIKE AUDIT ||y||] ReasBody={sink_audit['y_reas_body']} | ReasDec={sink_audit['y_reas_dec']} | AsstTr={sink_audit['y_asst_tr']} | PoolTr={sink_audit['y_pool_tr']}", flush=True)

        # 2. COMPARE UNWEIGHTED vs SCALE-INVARIANT (`p=1.0`) vs EXPERT-BALANCED (`alpha=0.5, 1.0`, `min=4`) ON `T050`!
        sc_raw, pm_raw = score_neurons_scale_invariant(chunks_L, x_pool_tr[:6144], y_pool_tr50[:6144], rw, 0.50, None, scale_inv_power=0.0)
        sc_sinv, pm_sinv = score_neurons_scale_invariant(chunks_L, x_pool_tr[:6144], y_pool_tr50[:6144], rw, 0.50, None, scale_inv_power=1.0)
        # Also filter out extreme outlier tokens (`||y|| > 2.5 * p50`) purely by their own `||y||` (0 eval info!)
        yn_p = y_pool_tr50.norm(dim=-1)
        med_p = float(torch.median(yn_p).item())
        clean_idx = yn_p <= (2.5 * med_p)
        x_clean_tr, y_clean_tr50 = x_pool_tr[clean_idx], y_pool_tr50[clean_idx]
        yn_v = y_pool_va50.norm(dim=-1)
        clean_v = yn_v <= (2.5 * med_p)
        x_clean_va, y_clean_va50 = x_pool_va[clean_v], y_pool_va50[clean_v]
        print(f"  [Outlier Filter <=2.5*med] Kept {int(clean_idx.sum())}/{int(yn_p.numel())} ({100.0*float(clean_idx.float().mean()):.1f}%) train tokens! Clean max/p50={norm_stats(y_clean_tr50)['max_over_p50']}", flush=True)

        exp_rec: Dict[str, Any] = {}
        variants = [
            ("V0_Raw_GlobalTop2816", sc_raw, 0.0, 0, x_pool_tr, x_pool_va, y_pool_tr50, y_pool_va50, 0.0),
            ("V1_ScaleInv_GlobalTop2816", sc_sinv, 0.0, 0, x_pool_tr, x_pool_va, y_pool_tr50, y_pool_va50, 1.0),
            ("V2_ScaleInv_Debias05_M2816", sc_sinv, 0.5, 0, x_pool_tr, x_pool_va, y_pool_tr50, y_pool_va50, 1.0),
            ("V3_ScaleInv_Debias10_Min4", sc_sinv, 1.0, 4, x_pool_tr, x_pool_va, y_pool_tr50, y_pool_va50, 1.0),
            ("V4_CleanBody_ScaleInv_M2816", sc_sinv, 0.5, 0, x_clean_tr, x_clean_va, y_clean_tr50, y_clean_va50, 1.0),
        ]
        for vname, smat, alp, mpe, xtr, xva, ytr, yva, spow in variants:
            mk, astats = select_mask_balanced(smat, pm_sinv, M=2816, alpha_debias=alp, min_per_expert=mpe)
            rec = fit_exact_prune_scale_invariant(chunks_L, mk, xtr, xva, ytr, yva, rw, 0.50, None, sc_50, x_eval, y50, L_cir, L_jmlp, scale_inv_power=spow)
            rec["alloc_stats"] = astats
            exp_rec[vname] = rec
            zf, dr = rec["zero_fit"], rec["w0_plus_d_refit"]
            print(
                f"  [{vname:27s} | 0exp={astats['n_zero_experts']:3d} top5={astats['top5_experts_share']:.2f} ({rec['time_s']:4.1f}s)]\n"
                f"      ZeroFit: Euc(B={zf['euc_reas_body']:+.4f},D={zf['euc_reas_dec']:+.4f}) | J(B={zf['jmlp_reas_body']:+.4f},D={zf['jmlp_reas_dec']:+.4f})\n"
                f"      +DRefit: Euc(B={dr['euc_reas_body']:+.4f},D={dr['euc_reas_dec']:+.4f},S={dr['euc_sealed_body']:+.4f},SD={dr['euc_sealed_dec']:+.4f},T={dr['euc_triv_body']:+.4f}) | "
                f"Cir(B={dr['cir_reas_body']:+.4f},D={dr['cir_reas_dec']:+.4f}) | J(B={dr['jmlp_reas_body']:+.4f},D={dr['jmlp_reas_dec']:+.4f},SD={dr['jmlp_sealed_dec']:+.4f})",
                flush=True,
            )

        # 3. ALSO TEST SCALE-INVARIANT CLEAN-BODY ON `T075_Mir128`, `T125_Mir128`, AND `UniSwiGLU M=3584`!!
        for tname, tp, mc_opt, sc, yt in (("T075_Mir128", 0.75, 1.28, sc_75, y75), ("T125_Mir128", 1.25, 1.28, sc_125, y125)):
            y_cl_tr = eval_chunks_mode(chunks_L, x_clean_tr, rw, "soft", tp, mc_opt, sc)
            y_cl_va = eval_chunks_mode(chunks_L, x_clean_va, rw, "soft", tp, mc_opt, sc)
            sc_t, pm_t = score_neurons_scale_invariant(chunks_L, x_clean_tr[:6144], y_cl_tr[:6144], rw, tp, mc_opt, scale_inv_power=1.0)
            mk_t, astats_t = select_mask_balanced(sc_t, pm_t, M=2816, alpha_debias=0.5, min_per_expert=0)
            rec_t = fit_exact_prune_scale_invariant(chunks_L, mk_t, x_clean_tr, x_clean_va, y_cl_tr, y_cl_va, rw, tp, mc_opt, sc, x_eval, yt, L_cir, L_jmlp, scale_inv_power=1.0)
            rec_t["alloc_stats"] = astats_t
            exp_rec[f"V4_CleanBody_{tname}"] = rec_t
            dr = rec_t["w0_plus_d_refit"]
            print(
                f"  [V4_CleanBody_{tname:11s} | 0exp={astats_t['n_zero_experts']:3d} ({rec_t['time_s']:4.1f}s)] "
                f"Euc(B={dr['euc_reas_body']:+.4f},D={dr['euc_reas_dec']:+.4f},S={dr['euc_sealed_body']:+.4f},SD={dr['euc_sealed_dec']:+.4f}) | "
                f"Cir(B={dr['cir_reas_body']:+.4f},D={dr['cir_reas_dec']:+.4f}) | J(B={dr['jmlp_reas_body']:+.4f},D={dr['jmlp_reas_dec']:+.4f},SD={dr['jmlp_sealed_dec']:+.4f})",
                flush=True,
            )

        # 4. ALSO CHECK `UniSwiGLU` ON `x_clean_tr` (NO SINK SPIKES!) ON `T050_NoCap`!
        ta = time.time()
        p_cl = F.softmax(F.linear(x_clean_tr, rw) / 0.50, dim=-1)
        p_rms = float(p_cl.pow(2).mean().sqrt().clamp_min(1e-6).item())
        inv_p = 1.0 / p_rms
        mu_u, S_u = build_river_geometry(x_clean_tr)

        def _mk_pr(xi: torch.Tensor) -> torch.Tensor:
            return F.softmax(F.linear(xi, rw) / 0.50, dim=-1) * inv_p

        def _st(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xe = draw_weight_anchored_river_batch(x_clean_tr, mu_u, S_u, n_local=16384, n_global=4096, sigma_local=0.20, seed=98000 + L * 100 + sw)
            return xe, _mk_pr(xe), eval_chunks_mode(chunks_L, xe, rw, "soft", 0.50, None, sc_50)

        G0, U0, R0 = select_top_swiglu_circuit_init(chunks_L, x_clean_tr[:4096], p_cl[:4096], metrics["G_euclid"], M=3584, mirror_cap=0.0)
        res_u = fit_uniswiglu_fast_tc(
            x_clean_tr, _mk_pr(x_clean_tr), y_clean_tr50, x_clean_va, _mk_pr(x_clean_va), y_clean_va50,
            G0, U0, R0 * p_rms, mirror_cap=0.0, n_sweeps=5, n_cg=6, lam_rel=1.5e-2, extra_batch_fn=_st, chunk_n=8192,
        )
        ru = {"time_s": round(time.time() - ta, 1)}
        for sp, xe in x_eval.items():
            pr_u = _eval_uniswiglu_chunks(xe, _mk_pr(xe), res_u["G"], res_u["U"], res_u["R"], res_u["D_mat"], res_u["w0"], mirror_cap=0.0)
            ru[f"euc_{sp}"] = eval_metric_r2(y50[sp], pr_u)
            ru[f"cir_{sp}"] = eval_metric_r2(y50[sp], pr_u, L_cir)
            ru[f"jmlp_{sp}"] = eval_metric_r2(y50[sp], pr_u, L_jmlp)
        exp_rec["UniSwiGLU_CleanBody_M3584_T050"] = ru
        print(
            f"  [UniSwiGLU_CleanBody_T050    ({ru['time_s']:4.1f}s)] "
            f"Euc(B={ru['euc_reas_body']:+.4f},D={ru['euc_reas_dec']:+.4f},S={ru['euc_sealed_body']:+.4f},SD={ru['euc_sealed_dec']:+.4f},T={ru['euc_triv_body']:+.4f}) | "
            f"Cir(B={ru['cir_reas_body']:+.4f},D={ru['cir_reas_dec']:+.4f}) | J(B={ru['jmlp_reas_body']:+.4f},D={ru['jmlp_reas_dec']:+.4f},SD={ru['jmlp_sealed_dec']:+.4f})",
            flush=True,
        )

        results[f"L{L:02d}"] = {
            "elapsed_s": round(time.time() - tl, 1),
            "sink_audit": sink_audit,
            "variants": exp_rec,
        }
        del chunks_L, metrics, x_pool_tr, x_pool_va, x_clean_tr, x_clean_va, res_u
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter8_scale_invariant_sink_and_allocation.json"
    _atomic_json_save(
        {
            "phase": "zt_iter8_scale_invariant_sink_and_allocation",
            "external_datasets_used": 0,
            "training_steps": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "layers": results,
        },
        out_p,
    )
    print(f"\n[zt_iter8] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
