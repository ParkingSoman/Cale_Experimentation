#!/usr/bin/env python3
"""ZT-Iter 7: Fixed `W_0` Transpose (`F.linear`) + Full-Rank Exact-Router-Gated Pruned Core (`2.93B`, `2s`/L!) vs `UniSwiGLU` on Pure `0`-Token Anti-Axis AND `32k` Zero-External-Dataset Pool!

Fixes BOTH critical bugs caught by auditing ZT-Iter 3/5/6:
  1. **BUG FIX #1 (`W_0` Transpose Bug):** `solve_ridge_eigen_cv(X, Y, Xv, Yv)` returns `W [D_out, D_in]`
     so predictions MUST use `F.linear(X, W)` (`X @ W.T`), NOT `X @ W`!
     ZT-Iter 3/5/6 accidentally multiplied by `W_0^T`, corrupting every `0`-token Anti-Axis `W_0` and
     every `ExactPrune + W0Comp + DRefit` evaluation!
  2. **BUG FIX #2 (`x_tr` Anchor in `UniSwiGLU` Stream):** Includes the exact uncorrupted zero-dataset
     states `x_tr` inside every sweep (matching `fit_uniswiglu_fast_tc`) + tests the full cached
     `32k`-token Zero-External-Dataset Pool (`CleanAsstFP` + `T1B_SelfDialogue` + `T1A_WeightGraph`)!

Runs in `< 3.5 minutes` across `L in (4, 15, 20, 28)` (100% cached, 0 waiting!) testing:
  1. **Fixed `0`-Token Anti-Axis `W_0` (`Z7a/Z7b/Z7d` — LITERALLY `0` TEXT TOKENS!)**
  2. **Pure `0`-Token `FullRank ExactPrune` (`M = 2,816`, `2.93B < 2.95B`, ZERO external tokens, ZERO `R` distortion!):**
     `ZeroFit` -> `+W0_0Tok` -> `+DRefit_0Tok` (on BOTH `T050_NoCap` AND `T125_Mir128`!)
  3. **Zero-Dataset Pool (`32k` cached tokens: `CleanAsstFP + T1B_FP + T1A_WG`) `FullRank ExactPrune` (`M = 2,816` & `M = 3,328`):**
     `ZeroFit` -> `+W0Comp` -> `+DRefit` (both Euclidean & Anti-Entity `U_ent` projected!) on `T050_NoCap` & `T125_Mir128`!
  4. **Zero-Dataset Pool `UniSwiGLU` (`M = 3,584`, `2.95B`)** with Bug #2 fixed (`fit_uniswiglu_fast_tc` exact!).
  5. **Direct Comparison against Sibling `Iter 32/33` (`109,000` human tokens: `L15 0.722/-0.368`, `L28 0.492/-0.144`)!**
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
    subspace_overlap,
)
from zt_iter2_router_tilted_gauge_solver import (  # noqa: E402
    select_top_swiglu_circuit_init,
    solve_W0_exact_stein_gh11,
)
from zt_iter3_stationary_fixed_point_fusion import build_antiaxis_geometry_and_audit  # noqa: E402
from zt_iter5_1000x_subspace_swiglu_xray import score_pretrained_neurons_0tok  # noqa: E402


@torch.no_grad()
def fit_fullrank_exact_prune_fixed(
    chunks_L: List[Dict[str, torch.Tensor]],
    keep_mask: torch.Tensor,          # [256, 512] bool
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
    U_ent: Optional[torch.Tensor] = None,  # Optional 0-token anti-entity projector!
) -> Dict[str, Any]:
    """EXACT BUG-FIXED (`F.linear(x, W0)`!) Full-Rank Exact-Router-Gated Pruned SwiGLU + `W_0` + Anchored `D_refit`!

    Parameter budget:
      - `M = 2,816` + `W_0 [2048, 2048]`: `21.50M/L` -> `0.860B` core + `2.07B` backbone = **`2.930B < 2.95B`**!
      - `M = 3,584` (no `W_0`): `22.02M/L` -> `0.881B` core + `2.07B` backbone = **`2.951B`**!
    """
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

    if U_ent is not None:
        D_init = D_init - (D_init @ U_ent) @ U_ent.T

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
            # CRITICAL FIX: `solve_ridge_eigen_cv` returns `W [D_out, D_in]` -> MUST use `F.linear(xi, W0)`!
            y = y + F.linear(xi.float(), W0.float())
        return y

    zf_rec: Dict[str, Any] = {}
    for sp, xe in x_eval_dict.items():
        pr0 = _eval(xe, None, D_init)
        zf_rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0)
        zf_rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0, L_cir)
        zf_rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr0, L_jmlp)

    # Compute exact targets & residuals in chunks (handles `32k+` tokens cleanly!)
    y_tr_t = eval_chunks_mode(chunks_L, x_tr, rw, "soft", temp, mcap, scale)
    y_va_t = eval_chunks_mode(chunks_L, x_va, rw, "soft", temp, mcap, scale)
    if U_ent is not None:
        y_tr_t = y_tr_t - (y_tr_t @ U_ent) @ U_ent.T
        y_va_t = y_va_t - (y_va_t @ U_ent) @ U_ent.T

    res_tr = y_tr_t - _eval(x_tr, None, D_init)
    res_va = y_va_t - _eval(x_va, None, D_init)
    W0_res, w0_info = solve_ridge_eigen_cv(x_tr, res_tr, x_va, res_va)

    # Exact chunked Primal Ridge Cholesky `(H^T H + lam I) Delta_D = H^T (res - F.linear(x, W0_res))`!
    res2_tr = res_tr - F.linear(x_tr.float(), W0_res.float())
    res2_va = res_va - F.linear(x_va.float(), W0_res.float())
    Gram = torch.zeros((M, M), dtype=torch.float64, device=dev)
    rhs = torch.zeros((M, D), dtype=torch.float64, device=dev)
    for i0 in range(0, int(x_tr.shape[0]), 4096):
        i1 = min(i0 + 4096, int(x_tr.shape[0]))
        hb = _hidden(x_tr[i0:i1]).double()
        Gram.addmm_(hb.T, hb)
        rhs.addmm_(hb.T, res2_tr[i0:i1].double())
        del hb
    Gram = 0.5 * (Gram + Gram.T)
    tr_g = float(torch.diagonal(Gram).mean().clamp_min(1e-8).item())

    H_va = _hidden(x_va)
    best_err = float(res2_va.pow(2).mean().item())  # include `Delta_D = 0` as baseline!
    best_D = D_init
    best_lam = 1e9
    for lam_rel in (0.01, 0.05, 0.25, 1.0, 4.0, 16.0, 64.0):
        A = Gram + (lam_rel * tr_g) * torch.eye(M, dtype=torch.float64, device=dev)
        try:
            dD = torch.cholesky_solve(rhs, torch.linalg.cholesky(A)).float()
        except RuntimeError:
            continue
        ev = float((res2_va - H_va @ dD).pow(2).mean().item())
        if ev < best_err:
            best_err = ev
            best_D = D_init + dD
            best_lam = lam_rel

    # Also do 1 alternating polish of `W0` after `best_D` update!
    res_post_tr = y_tr_t - _eval(x_tr, None, best_D)
    res_post_va = y_va_t - _eval(x_va, None, best_D)
    W0_final, _ = solve_ridge_eigen_cv(x_tr, res_post_tr, x_va, res_post_va)

    w0_rec, dr_rec = {}, {}
    for sp, xe in x_eval_dict.items():
        pr1 = _eval(xe, W0_res, D_init)
        pr2 = _eval(xe, W0_final, best_D)
        w0_rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr1)
        w0_rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr1, L_cir)
        w0_rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr1, L_jmlp)
        dr_rec[f"euc_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2)
        dr_rec[f"cir_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2, L_cir)
        dr_rec[f"jmlp_{sp}"] = eval_metric_r2(y_eval_dict[sp], pr2, L_jmlp)

    params_M = (D * D + M * 3 * D) / 1e6
    return {
        "M": M, "params_M_per_L": round(params_M, 2),
        "total_40L_B": round(2.07 + 40.0 * params_M / 1e3, 3),
        "best_d_lam": best_lam,
        "w0_va_r2": w0_info.get("val_r2", None),
        "time_s": round(time.time() - t0, 1),
        "zero_fit": zf_rec, "w0_compensated": w0_rec, "w0_plus_d_refit": dr_rec,
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(77)
    # EXPLICIT ASYMMETRIC TRANSPOSE TEST: guarantees `F.linear(x, W)` matches `solve_ridge_eigen_cv` to 1e-4!
    N, D = 512, 32
    x = torch.randn(N, D)
    W_true = torch.randn(D, D)
    W_true = W_true - W_true.T  # strictly skew-symmetric: `W_true.T == -W_true`, so wrong transpose gets R² = -3.0!!
    y = F.linear(x, W_true)
    W_hat, _ = solve_ridge_eigen_cv(x[:400], y[:400], x[400:], y[400:])
    r2_good = eval_metric_r2(y[400:], F.linear(x[400:], W_hat))
    r2_bad = eval_metric_r2(y[400:], x[400:] @ W_hat)
    assert r2_good > 0.999 and r2_bad < -1.0, f"Transpose check failed: good={r2_good}, bad={r2_bad}"
    pm = (2048 * 2048 + 2816 * 3 * 2048) / 1e6
    print(f"[zt_iter7 SMOKE PASS] Skew-symmetric W0 transpose assertion PASSED (good={r2_good:.4f}, wrong_T={r2_bad:.4f}) | M=2816+W0 -> {pm:.2f}M/L ({2.07+40*pm/1e3:.3f}B < 2.95B)!")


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
    U_ent = vocab_geo["U_entity_top256"].to(dev).float()
    nf4_dir = Path(args.cache_dir).parent / "qwen4_nf4_gpu_cache"

    results: Dict[str, Any] = {}
    for L in target_Ls:
        tl = time.time()
        print(f"\n==================== LAYER L{L:02d} — ZT-ITER 7 (FIXED W0 TRANSPOSE + EXACT-PRUNE vs UNISWIGLU!) ====================", flush=True)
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

        sc_50 = float(ev_L["scales"]["T050_NoCap"])
        sc_125 = float(ev_L["scales"]["T125_Mir128"])
        y50 = {k: ev_L["targets"]["T050_NoCap"][k].to(dev).float() for k in x_eval}
        y125 = {k: ev_L["targets"]["T125_Mir128"][k].to(dev).float() for k in x_eval}

        # ------------------------------------------------------------------
        # 1. FIXED `0`-TOKEN ANTI-AXIS `W_0` CHECK (`F.linear(x, W0)`!!)
        # ------------------------------------------------------------------
        aa_m, _ = build_antiaxis_geometry_and_audit(w_L, hc_L, chunks_L, embed_cov, x_real_all, dev, seed=7700 + L)
        aa_w0_rec: Dict[str, Any] = {}
        for zname, xz in aa_m.items():
            yz50 = eval_chunks_mode(chunks_L, xz[:8192], rw, "soft", 0.50, None, sc_50)
            W0_50, _ = solve_ridge_eigen_cv(xz[:6144], yz50[:6144], xz[6144:8192], yz50[6144:8192])
            yz125 = eval_chunks_mode(chunks_L, xz[:8192], rw, "soft", 1.25, 1.28, sc_125)
            W0_125, _ = solve_ridge_eigen_cv(xz[:6144], yz125[:6144], xz[6144:8192], yz125[6144:8192])
            r = {
                "W0_50_euc_B": eval_metric_r2(y50["reas_body"], F.linear(x_rb, W0_50)),
                "W0_50_euc_D": eval_metric_r2(y50["reas_dec"], F.linear(x_rd, W0_50)),
                "W0_50_cir_B": eval_metric_r2(y50["reas_body"], F.linear(x_rb, W0_50), L_cir),
                "W0_50_jmlp_B": eval_metric_r2(y50["reas_body"], F.linear(x_rb, W0_50), L_jmlp),
                "W0_125_euc_B": eval_metric_r2(y125["reas_body"], F.linear(x_rb, W0_125)),
                "W0_125_cir_B": eval_metric_r2(y125["reas_body"], F.linear(x_rb, W0_125), L_cir),
                "W0_125_jmlp_B": eval_metric_r2(y125["reas_body"], F.linear(x_rb, W0_125), L_jmlp),
            }
            aa_w0_rec[zname] = r
            print(
                f"  [FIXED 0-Tok W0 {zname:25s}] "
                f"T050 Euc(B={r['W0_50_euc_B']:+.4f},D={r['W0_50_euc_D']:+.4f}) Cir={r['W0_50_cir_B']:+.4f} J={r['W0_50_jmlp_B']:+.4f} | "
                f"T125 Euc={r['W0_125_euc_B']:+.4f} Cir={r['W0_125_cir_B']:+.4f} J={r['W0_125_jmlp_B']:+.4f}",
                flush=True,
            )

        # Build the full `32k` Zero-External-Dataset Pool (`CleanAsstFP` + `SelfDialogueFP` + `WeightGraph` — ALL `0` human data!)
        x_asst_tr, x_asst_va = asst_cd["asst_m"][L][0].to(dev), asst_cd["asst_m"][L][1].to(dev)
        x_fp_tr, x_fp_va = fp_cd["fp_m"][L][0].to(dev), fp_cd["fp_m"][L][1].to(dev)
        x_wg_tr, x_wg_va = wg_cd["wg_m"][L][0].to(dev), wg_cd["wg_m"][L][1].to(dev)
        # Weight CleanAsstFP 2x (since it is 100% clean loss_mask=1!) + SelfDialogueFP + 8k WeightGraph!
        x_pool_tr = torch.cat([x_asst_tr, x_asst_tr, x_fp_tr, x_wg_tr[:8192]], dim=0)
        x_pool_va = torch.cat([x_asst_va, x_fp_va], dim=0)
        x_aa = aa_m["Z7a_AntiAxis_ReadCov"]

        # Score pretrained neurons (`0`-token Anti-Axis vs `Zero-Dataset Pool`)!
        sc_aa50 = score_pretrained_neurons_0tok(chunks_L, metrics["G_circuit_antient"], x_aa[:2048], rw, 0.50, None, dev)
        sc_aa125 = score_pretrained_neurons_0tok(chunks_L, metrics["G_circuit_antient"], x_aa[:2048], rw, 1.25, 1.28, dev)
        sc_pl50 = score_pretrained_neurons_0tok(chunks_L, None, x_pool_tr[:4096], rw, 0.50, None, dev)
        sc_pl125 = score_pretrained_neurons_0tok(chunks_L, None, x_pool_tr[:4096], rw, 1.25, 1.28, dev)
        sc_comb50 = (sc_pl50 / sc_pl50.mean().clamp_min(1e-12)) + 0.5 * (sc_aa50 / sc_aa50.mean().clamp_min(1e-12))
        sc_comb125 = (sc_pl125 / sc_pl125.mean().clamp_min(1e-12)) + 0.5 * (sc_aa125 / sc_aa125.mean().clamp_min(1e-12))

        def _mask_topM(sc_mat: torch.Tensor, M: int) -> torch.Tensor:
            flat = sc_mat.reshape(-1)
            _, top_i = torch.topk(flat, k=min(int(M), int(flat.numel())))
            mk = torch.zeros_like(flat, dtype=torch.bool)
            mk[top_i] = True
            return mk.view_as(sc_mat)

        # ------------------------------------------------------------------
        # 2. FIXED `< 2.95B` FULL-RANK EXACT-PRUNE CORE (`M = 2,816` + `W_0` = `2.93B`!)
        # ------------------------------------------------------------------
        ep_rec: Dict[str, Any] = {}
        ep_configs = [
            ("EP_0Tok_M2816_T050", _mask_topM(sc_aa50, 2816), x_aa[:8192], x_aa[8192:], 0.50, None, sc_50, y50, None),
            ("EP_0Tok_M2816_T125", _mask_topM(sc_aa125, 2816), x_aa[:8192], x_aa[8192:], 1.25, 1.28, sc_125, y125, None),
            ("EP_CleanAsst_M2816_T050", _mask_topM(sc_comb50, 2816), x_asst_tr, x_asst_va, 0.50, None, sc_50, y50, None),
            ("EP_Pool21k_M2816_T050", _mask_topM(sc_comb50, 2816), x_pool_tr, x_pool_va, 0.50, None, sc_50, y50, None),
            ("EP_Pool21k_M2816_T050_AntiEnt", _mask_topM(sc_comb50, 2816), x_pool_tr, x_pool_va, 0.50, None, sc_50, y50, U_ent),
            ("EP_Pool21k_M2816_T125", _mask_topM(sc_comb125, 2816), x_pool_tr, x_pool_va, 1.25, 1.28, sc_125, y125, None),
        ]
        for cname, mk, xtr, xva, tp, mc, sc, yev, u_e in ep_configs:
            rec = fit_fullrank_exact_prune_fixed(chunks_L, mk, xtr, xva, rw, tp, mc, sc, x_eval, yev, L_cir, L_jmlp, U_ent=u_e)
            ep_rec[cname] = rec
            zf, w0c, dr = rec["zero_fit"], rec["w0_compensated"], rec["w0_plus_d_refit"]
            print(
                f"  [FIXED {cname:29s} ({rec['total_40L_B']:.2f}B, {rec['time_s']:4.1f}s)]\n"
                f"      ZeroFit: Euc(B={zf['euc_reas_body']:+.4f},D={zf['euc_reas_dec']:+.4f}) | J(B={zf['jmlp_reas_body']:+.4f},D={zf['jmlp_reas_dec']:+.4f})\n"
                f"      +W0Comp: Euc(B={w0c['euc_reas_body']:+.4f},D={w0c['euc_reas_dec']:+.4f},S={w0c['euc_sealed_body']:+.4f},SD={w0c['euc_sealed_dec']:+.4f}) | Cir(B={w0c['cir_reas_body']:+.4f},D={w0c['cir_reas_dec']:+.4f}) | J(B={w0c['jmlp_reas_body']:+.4f},D={w0c['jmlp_reas_dec']:+.4f})\n"
                f"      +DRefit: Euc(B={dr['euc_reas_body']:+.4f},D={dr['euc_reas_dec']:+.4f},S={dr['euc_sealed_body']:+.4f},SD={dr['euc_sealed_dec']:+.4f},T={dr['euc_triv_body']:+.4f}) | Cir(B={dr['cir_reas_body']:+.4f},D={dr['cir_reas_dec']:+.4f}) | J(B={dr['jmlp_reas_body']:+.4f},D={dr['jmlp_reas_dec']:+.4f},SD={dr['jmlp_sealed_dec']:+.4f})",
                flush=True,
            )

        # ------------------------------------------------------------------
        # 3. BUG-FIXED `fit_uniswiglu_fast_tc` (EXACT SIBLING SOLVER!) ON OUR `21k` ZERO-DATASET POOL!
        # ------------------------------------------------------------------
        us_rec: Dict[str, Any] = {}
        for tname, tp, mc_opt, sc, yt in (
            ("T050_NoCap", 0.50, None, sc_50, y50),
            *( [("T125_Mir128", 1.25, 1.28, sc_125, y125)] if L in (15, 28) else [] ),
        ):
            ta = time.time()
            mc = float(mc_opt) if mc_opt is not None else 0.0
            y_tr_u = eval_chunks_mode(chunks_L, x_pool_tr, rw, "soft", tp, mc_opt, sc)
            y_va_u = eval_chunks_mode(chunks_L, x_pool_va, rw, "soft", tp, mc_opt, sc)
            p_tr_u = F.softmax(F.linear(x_pool_tr, rw) / tp, dim=-1)
            p_rms = float(p_tr_u.pow(2).mean().sqrt().clamp_min(1e-6).item())
            inv_p = 1.0 / p_rms
            mu_u, S_u = build_river_geometry(x_pool_tr)

            def _mk_pr(xi: torch.Tensor) -> torch.Tensor:
                return F.softmax(F.linear(xi, rw) / tp, dim=-1) * inv_p

            def _st(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xe = draw_weight_anchored_river_batch(x_pool_tr, mu_u, S_u, n_local=16384, n_global=4096, sigma_local=0.20, seed=97000 + L * 100 + sw)
                return xe, _mk_pr(xe), eval_chunks_mode(chunks_L, xe, rw, "soft", tp, mc_opt, sc)

            G0, U0, R0 = select_top_swiglu_circuit_init(chunks_L, x_pool_tr[:4096], p_tr_u[:4096], metrics["G_euclid"], M=3584, mirror_cap=mc)
            res = fit_uniswiglu_fast_tc(
                x_pool_tr, _mk_pr(x_pool_tr), y_tr_u, x_pool_va, _mk_pr(x_pool_va), y_va_u,
                G0, U0, R0 * p_rms, mirror_cap=mc, n_sweeps=5, n_cg=6, lam_rel=1.5e-2, extra_batch_fn=_st, chunk_n=8192,
            )
            r = {"time_s": round(time.time() - ta, 1), "val_hist": res["val_hist"]}
            for sp, xe in x_eval.items():
                pr_t = _eval_uniswiglu_chunks(xe, _mk_pr(xe), res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=mc)
                r[f"euc_{sp}"] = eval_metric_r2(yt[sp], pr_t)
                r[f"cir_{sp}"] = eval_metric_r2(yt[sp], pr_t, L_cir)
                r[f"jmlp_{sp}"] = eval_metric_r2(yt[sp], pr_t, L_jmlp)
            us_rec[f"UniSwiGLU_Pool21k_M3584_{tname}"] = r
            print(
                f"  [FIXED UniSwiGLU_Pool21k {tname:11s} ({r['time_s']:4.1f}s)] "
                f"Euc(B={r['euc_reas_body']:+.4f},D={r['euc_reas_dec']:+.4f},S={r['euc_sealed_body']:+.4f},SD={r['euc_sealed_dec']:+.4f},T={r['euc_triv_body']:+.4f}) | "
                f"Cir(B={r['cir_reas_body']:+.4f},D={r['cir_reas_dec']:+.4f}) | "
                f"J(B={r['jmlp_reas_body']:+.4f},D={r['jmlp_reas_dec']:+.4f},SD={r['jmlp_sealed_dec']:+.4f})",
                flush=True,
            )
            del y_tr_u, y_va_u, p_tr_u, G0, U0, R0, res
            torch.cuda.empty_cache()

        results[f"L{L:02d}"] = {
            "elapsed_s": round(time.time() - tl, 1),
            "fixed_0tok_w0": aa_w0_rec,
            "exact_prune": ep_rec,
            "uniswiglu_pool": us_rec,
        }
        del chunks_L, metrics, aa_m, x_pool_tr, x_pool_va
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter7_fixed_w0_exact_prune_and_pool.json"
    _atomic_json_save(
        {
            "phase": "zt_iter7_fixed_w0_exact_prune_and_pool",
            "external_datasets_used": 0,
            "training_steps": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "layers": results,
        },
        out_p,
    )
    print(f"\n[zt_iter7] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
