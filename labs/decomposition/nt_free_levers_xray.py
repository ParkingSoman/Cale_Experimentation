#!/usr/bin/env python3
"""Zero-Extra-Parameter First-Principles Levers X-Ray (`nt_free_levers_xray.py`).

Measures exact HELD-OUT Half-B `rel_chol` on `L15` (and `L19`) across 4 orthogonal,
zero-SGD, zero-extra-parameter mathematical levers in ~2-3 min on M5 Metal:

  1. Router Softmax Temperature `T` (`softmax(logits / T)`) + `top_k_live` (`24, 64, all`) + `renorm_live`:
     Tests whether softening sharp 256-way competition un-chokes surviving experts #4..#24 so
     Cholesky can reconstruct deleted experts without ridge shrinkage!
  2. Thick vs Wide Expert Allocation (`max_tiles_per_expert in {1, 2, 4, 8, 16}`) at fixed `8,704` ch.
  3. Dense Gate-Folded (`D1`) & Two-Tier (`R3`) vs Pure Routed (`R1`) at `8,704` ch.
  4. **Exact Closed-Form Bilinear `up_proj` ALS (`U`-step -> `D`-step, ZERO SGD, ZERO extra params!):**
     For fixed `G` (nonlinear gate `s_j(x) = r_j(x) * SiLU(g_j^T x)`) and `D`, `y(x)` is 100%
     LINEAR in `up_proj` `U`! Tests rotating `shared_expert.up_proj` (and top routed experts'
     `up_proj`) via exact closed-form ridge on Half-A, then refitting `D` on Half-A, evaluated
     strictly on HELD-OUT Half-B!

Usage:
  python3 nt_free_levers_xray.py --self-test
  out/fast/env/bin/python -Bu nt_free_levers_xray.py --layer 15 --ch 8704
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TREE_WAIT", "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_avengers_build import solve_split_half_cholesky_lowmem
from nt_clean_sub3b import select_ragged_tiles_for_layer
from nt_heart_lab import compute_fast_pullback_energy_layer
from nt_routing_bakeoff import _load_balanced_buckets, fit_layer_dense_gate_fold_params
from nt_routing_xray import D_MODEL, DEFAULT_CORPUS, FAST_OUT, N_EXPERTS, _silu_np

OUT_DIR = FAST_OUT / "avengers_fp/free_levers_xray"


# =============================================================================
# 1. Exact Closed-Form Bilinear `up_proj` ALS Step (Pure Linear Algebra, 0 SGD!)
# =============================================================================

def solve_up_proj_als_block(
    X_A: np.ndarray,       # (N_A, D) float32  (unweighted input x)
    S_A: np.ndarray,       # (N_A, K) float32  (fixed gate * inv_rms * route_w * sqrt_w)
    U0: np.ndarray,        # (K, D) float32    (initial up_proj rows)
    D_mat: np.ndarray,     # (K, D) float32    (current down_proj rows: y = (S * (X @ U^T)) @ D)
    R_target_A: np.ndarray,# (N_A, D) float32  (weighted target residual `R_w` to match by this block!)
    *,
    ridge_u: float = 2.0,
    ridge_pinv: float = 0.05,
) -> np.ndarray:
    """Closed-form update `U_new` (`(K, D)`) minimizing:
        `|| (S_A * (X_A @ U^T)) @ D_mat - R_target_A ||_F^2 + ridge_u * ||U - U0||_F^2`
    using exact target pullback onto `D_mat` (`A_star = R_target @ D^T (D D^T + eps I)^{-1}`)
    followed by exact per-channel ridge regression on `z_t = S_{t,k} * X_t`!

    Zero Kronecker blowup (`O(K * D^2)`), 100% closed-form, shrinks cleanly to `U0`!
    """
    K, D = U0.shape
    # Step 1: Project target residual into the K-dim activation space of D_mat
    DDt = (D_mat @ D_mat.T).astype(np.float64)  # (K, K)
    tr_d = max(float(np.trace(DDt)) / max(K, 1), 1e-8)
    DDt[np.diag_indices(K)] += float(ridge_pinv) * tr_d + 1e-6
    # A_delta_star = (R_target_A - Y0_A) @ D_mat^T @ inv(DDt)
    # First compute current block prediction Y0_A
    A0 = S_A * (X_A @ U0.T)  # (N_A, K)
    Res_A = R_target_A - A0 @ D_mat  # (N_A, D)
    RHS_pinv = (D_mat @ Res_A.T).astype(np.float64)  # (K, N_A)
    dA_star = cho_solve(cho_factor(DDt, overwrite_a=True, check_finite=False), RHS_pinv, check_finite=False).T.astype(np.float32)  # (N_A, K)

    # Step 2: Solve exact channel-wise ridge for `dU_k`: `min || (S[:,k] * X) dU_k - dA_star[:,k] ||^2 + lam ||dU_k||^2`
    # Vectorized in batches using weighted Gram!
    X32 = X_A.astype(np.float32)
    U_new = U0.copy()
    for k in range(K):
        sk = S_A[:, k]
        s2 = sk * sk
        if float(s2.sum()) < 1e-10:
            continue
        # Weighted Gram: X^T diag(s^2) X
        Xw = X32 * sk[:, None]
        G_k = (Xw.T @ Xw).astype(np.float32)
        b_k = (Xw.T @ dA_star[:, k]).astype(np.float32)
        dg = np.maximum(np.diag(G_k).astype(np.float64), 0.0)
        tau = max(1e-6, 0.20 * float(np.median(dg[dg > 1e-12])) if np.any(dg > 1e-12) else 1.0)
        G_k[np.diag_indices(D)] += (float(ridge_u) * np.maximum(dg, tau) + 1e-5).astype(np.float32)
        dU_k = cho_solve(cho_factor(G_k, overwrite_a=True, check_finite=False), b_k, check_finite=False)
        U_new[k] = U0[k] + dU_k.astype(np.float32)
    return U_new


def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_free_levers_xray.py ===", flush=True)
    rng = np.random.default_rng(42)
    N, D, K = 600, 32, 16
    X = rng.standard_normal((N, D)).astype(np.float32)
    S = rng.standard_normal((N, K)).astype(np.float32)
    U_true = rng.standard_normal((K, D)).astype(np.float32) * 0.3
    D_true = rng.standard_normal((K, D)).astype(np.float32) * 0.3
    Y_true = (S * (X @ U_true.T)) @ D_true
    # Perturb U0 away from U_true and verify ALS recovers Y_true sharply on held-out test set!
    U0 = U_true + rng.standard_normal((K, D)).astype(np.float32) * 0.25
    err0 = float(np.linalg.norm(Y_true - (S * (X @ U0.T)) @ D_true) / np.linalg.norm(Y_true))
    U1 = solve_up_proj_als_block(X[:400], S[:400], U0, D_true, Y_true[:400], ridge_u=0.05, ridge_pinv=1e-4)
    err1_val = float(np.linalg.norm(Y_true[400:] - (S[400:] * (X[400:] @ U1.T)) @ D_true) / np.linalg.norm(Y_true[400:]))
    print(f"  [PASS] Closed-form U-ALS held-out rel_err: {err0:.4f} -> {err1_val:.4f}", flush=True)
    assert err1_val < 0.25 * err0
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


def run_xray(target_layer: int = 15, ch_budget: int = 8704, max_traces: int = 86, k_sweep: bool = False) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, _router_topk, fast_resident
    from tree_run import worker

    t0 = time.monotonic()
    n_tiles = ch_budget // 32
    buckets = _load_balanced_buckets(DEFAULT_CORPUS, max_seq_len=768, batch_size=8, max_traces=max_traces, dedup_prefixes=True)
    pb_path = FAST_OUT / "importance/pullback_grams_f32_philo_eos14_philo5.npz"
    pb_npz = np.load(pb_path, mmap_mode="r") if pb_path.exists() else None
    G_pull_L = np.asarray(pb_npz[f"G_L{target_layer:02d}"], dtype=np.float32) if (pb_npz is not None and f"G_L{target_layer:02d}" in pb_npz) else None

    results: Dict[str, Any] = dict(layer=target_layer, ch_budget=ch_budget, experiments={})

    with worker():
        mx.set_cache_limit(128 << 20)
        e = fast_resident()
        e._ple_off = False
        net = e.model.model

        h_T, ids_mx = [], []
        for bk in buckets:
            z = mx.array(bk["ids_np"])
            he = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(he)
            ids_mx.append(z)
            h_T.append(he)

        pos_cache: Dict[Tuple[int, int], Any] = {}
        def _get_pos(B_b: int, T_b: int):
            if (B_b, T_b) not in pos_cache:
                pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
            return pos_cache[(B_b, T_b)]

        print(f"Advancing Teacher to L{target_layer:02d}...", flush=True)
        for l in range(target_layer):
            b = net.layers[l]
            att = b.linear_attn if b.is_linear else b.self_attn
            for bi, bk in enumerate(buckets):
                z = ids_mx[bi]
                B_b, T_b = bk["B"], bk["T"]
                ht = h_T[bi]
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
                a_in, ha, ia = b.attn_hyper_connection(ht)
                a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(
                    a_in, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                )
                xt, hxt, mit = b.mlp_hyper_connection(ha, write=(a_out, ia))
                ht_next = hxt + (b.mlp(xt)[..., None, :] * mit[..., None]).reshape(hxt.shape)
                mx.eval(ht_next)
                h_T[bi] = ht_next
            if (l + 1) % 4 == 0:
                mx.clear_cache()

        # Capture exact inputs/targets at `target_layer`
        b = net.layers[target_layer]
        att = b.linear_attn if b.is_linear else b.self_attn
        sw = b.mlp.switch_mlp
        sh = b.mlp.shared_expert
        w_sh0 = 512

        x_list, ys_w_list, sc_list, lg_list, act0_w_list, sh_g_w_list = [], [], [], [], [], []
        for bi, bk in enumerate(buckets):
            z = ids_mx[bi]
            B_b, T_b = bk["B"], bk["T"]
            ht = h_T[bi]
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(ht)
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(
                a_in, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
            )
            xt, hxt, mit = b.mlp_hyper_connection(ha, write=(a_out, ia))
            lg = b.mlp.gate(xt).astype(mx.float32)
            idx_o, prob_o = _router_topk(lg, b.mlp.norm_topk_prob)
            y_moe_T = mx.sum(sw(xt, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            sc0_raw = mx.sigmoid(b.mlp.shared_expert_gate(xt).astype(mx.float32))
            g0 = sh.gate_proj(xt).astype(mx.float32)
            silu_g0 = g0 * mx.sigmoid(g0)
            act0 = silu_g0 * sh.up_proj(xt).astype(mx.float32)
            rms = mx.sqrt(mx.mean(hxt.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            inv_rms = (1.0 / mx.maximum(rms, 1e-4)).reshape(-1, 1)
            ys_w = (y_moe_T.reshape(-1, D_MODEL) * inv_rms).astype(mx.bfloat16)
            a0_w = (act0.reshape(-1, w_sh0) * sc0_raw.reshape(-1, 1) * inv_rms).astype(mx.bfloat16)
            sg0_w = (silu_g0.reshape(-1, w_sh0) * sc0_raw.reshape(-1, 1) * inv_rms).astype(mx.bfloat16)
            mx.eval(xt, ys_w, inv_rms, lg, a0_w, sg0_w)
            x_list.append(xt)
            ys_w_list.append(ys_w)
            sc_list.append(inv_rms.astype(mx.float16))
            lg_list.append(lg.reshape(-1, N_EXPERTS))
            act0_w_list.append(a0_w)
            sh_g_w_list.append(sg0_w)
            h_T[bi] = None
        del h_T, ids_mx
        mx.clear_cache()

        score_ec = compute_fast_pullback_energy_layer(sw, x_list, lg_list, sc_list, G_pull_L)

        def _extract_kept(drop_r: np.ndarray):
            keep_l = ~drop_r
            live_ids = np.flatnonzero(keep_l.any(axis=1)).astype(np.int32)
            g_l, u_l, d_l, es_l = [], [], [], []
            for st in range(0, len(live_ids), 32):
                sub_e = live_ids[st : min(len(live_ids), st + 32)].tolist()
                g_m, u_m, d_m = _dequant_experts(sw, sub_e)
                mx.eval(g_m, u_m, d_m)
                g_np, u_np, d_np = np.asarray(g_m, dtype=np.float32), np.asarray(u_m, dtype=np.float32), np.asarray(d_m, dtype=np.float32)
                for j_loc, ex in enumerate(sub_e):
                    ch_ids = np.flatnonzero(keep_l[ex])
                    g_l.append(g_np[j_loc, ch_ids]); u_l.append(u_np[j_loc, ch_ids]); d_l.append(d_np[j_loc, ch_ids])
                    es_l.append(np.full(len(ch_ids), st + j_loc, dtype=np.int32))
                del g_m, u_m, d_m
            return (
                live_ids,
                np.concatenate(g_l, axis=0),
                np.concatenate(u_l, axis=0),
                np.concatenate(d_l, axis=0),
                np.concatenate(es_l, axis=0),
            )

        def _eval_routing_config(
            label: str,
            live_ids: np.ndarray,
            G_np: np.ndarray,
            U_np: np.ndarray,
            D_init: np.ndarray,
            exp_slot: np.ndarray,
            *,
            mode: str = "sink_topk",  # "sink_topk" | "sink_all" | "renorm_topk" | "dense_naive" | "dense_fold"
            temp: float = 1.0,
            top_k_live: int = 24,
            custom_act0_w_list=None,
            custom_ys_w_list=None,
        ) -> Tuple[float, float, np.ndarray]:
            tl = time.monotonic()
            M_L = G_np.shape[0]
            E_live = len(live_ids)
            P = M_L + w_sh0
            live_ids_mx = mx.array(live_ids, dtype=mx.int32)
            slot_mx = mx.array(exp_slot, dtype=mx.int32)
            G_mx = mx.array(G_np.T.astype(np.float32)).astype(mx.bfloat16)
            U_mx = mx.array(U_np.T.astype(np.float32)).astype(mx.bfloat16)
            D_init_mx = mx.array(D_init.astype(np.float32)).astype(mx.bfloat16)
            b_dense_mx = None

            if mode == "dense_fold":
                # Fit gate-fold params on Half-A subsample
                rng_s = np.random.default_rng(77)
                X_sub, LG_sub = [], []
                for bi, bk in enumerate(buckets):
                    vA = bk["valid_A"]
                    if len(vA) == 0: continue
                    pick = np.sort(rng_s.choice(vA, size=min(len(vA), 256), replace=False))
                    pmx = mx.array(pick, dtype=mx.int32)
                    xp = x_list[bi].reshape(-1, D_MODEL)[pmx].astype(mx.float32)
                    lp = lg_list[bi][pmx].astype(mx.float32)
                    mx.eval(xp, lp)
                    X_sub.append(np.asarray(xp)); LG_sub.append(np.asarray(lp))
                W_gate_np = np.asarray(b.mlp.gate.weight.astype(mx.float32), dtype=np.float32)
                gf = fit_layer_dense_gate_fold_params(
                    np.concatenate(X_sub), np.concatenate(LG_sub), W_gate_np, G_np, U_np, live_ids, exp_slot,
                    fold_mode="gate_fold", norm_topk_prob=bool(b.mlp.norm_topk_prob),
                )
                G_mx = mx.array(gf["G_new"].T.astype(np.float32)).astype(mx.bfloat16)
                b_dense_mx = mx.array(gf["b_new"].astype(np.float32))
                D_init = (D_init * gf["gamma_init"][:, None]).astype(np.float32)
                D_init_mx = mx.array(D_init).astype(mx.bfloat16)

            G_A = np.zeros((P, P), dtype=np.float32)
            B_A = np.zeros((P, D_MODEL), dtype=np.float32)
            G_B = np.zeros((P, P), dtype=np.float32)
            B_B = np.zeros((P, D_MODEL), dtype=np.float32)
            yB_sq = 0.0; yB_tot_sq = 0.0
            a0_src = custom_act0_w_list if custom_act0_w_list is not None else act0_w_list
            ys_src = custom_ys_w_list if custom_ys_w_list is not None else ys_w_list

            for bi, bk in enumerate(buckets):
                xc_f = x_list[bi].reshape(-1, D_MODEL)
                sc_f = sc_list[bi].astype(mx.float32)
                ys_w = ys_src[bi].astype(mx.float32)
                gr = (xc_f.astype(mx.bfloat16) @ G_mx).astype(mx.float32)
                if b_dense_mx is not None:
                    gr = gr + b_dense_mx
                ur = (xc_f.astype(mx.bfloat16) @ U_mx).astype(mx.float32)
                h_r = (gr * mx.sigmoid(gr) * ur) * sc_f

                if mode not in ("dense_naive", "dense_fold"):
                    lg_mx = lg_list[bi].astype(mx.float32) / float(temp)
                    p_full = mx.softmax(lg_mx, axis=-1, precise=True)
                    t_inds = mx.argpartition(p_full, kth=-8, axis=-1)[..., -8:]
                    t_p = mx.take_along_axis(p_full, t_inds, axis=-1)
                    t_sum = mx.maximum(t_p.sum(axis=-1, keepdims=True), 1e-20)
                    p_live = p_full[:, live_ids_mx]
                    if mode == "sink_all":
                        rw_live = p_live / t_sum
                    elif mode == "nofallback":
                        # Exact teacher top-8 ONLY (zero off-route experts #9..#24!)
                        kth_t8 = mx.partition(p_full, kth=-8, axis=-1)[:, -8:-7]
                        p_t8_live = mx.where(p_live >= kth_t8, p_live, 0.0)
                        rw_live = p_t8_live / t_sum
                    elif mode == "sink_topk":
                        kl = min(int(top_k_live), E_live)
                        if kl >= E_live:
                            rw_live = p_live / t_sum
                        else:
                            kth_val = mx.partition(p_live, kth=-kl, axis=-1)[:, -kl : -kl + 1]
                            rw_live = mx.where(p_live >= kth_val, p_live / t_sum, 0.0)
                    elif mode == "renorm_topk":
                        kl = min(int(top_k_live), E_live)
                        if kl >= E_live:
                            w_l = p_live
                        else:
                            kth_val = mx.partition(p_live, kth=-kl, axis=-1)[:, -kl : -kl + 1]
                            w_l = mx.where(p_live >= kth_val, p_live, 0.0)
                        rw_live = w_l / mx.maximum(w_l.sum(axis=-1, keepdims=True), 1e-20)
                    else:
                        raise ValueError(mode)
                    h_r = h_r * rw_live[:, slot_mx]

                r_w = ys_w - (h_r.astype(mx.bfloat16) @ D_init_mx).astype(mx.float32)
                phi = mx.concatenate([h_r, a0_src[bi].astype(mx.float32)], axis=-1)
                sw_mx = mx.array(bk["sqrt_w_flat"], dtype=mx.float32)
                phi = phi * sw_mx; r_w = r_w * sw_mx; ys_eff = ys_w * sw_mx

                for is_a, v_idx in ((True, bk["valid_A"]), (False, bk["valid_B"])):
                    if len(v_idx) == 0: continue
                    vi_mx = mx.array(v_idx, dtype=mx.int32)
                    ph_v = phi[vi_mx]; rw_v = r_w[vi_mx]
                    gb = ph_v.T @ ph_v; bb = ph_v.T @ rw_v
                    if not is_a:
                        rb2 = mx.sum(rw_v * rw_v); yt2 = mx.sum(ys_eff[vi_mx] * ys_eff[vi_mx])
                        mx.eval(gb, bb, rb2, yt2)
                        G_B += np.asarray(gb, dtype=np.float32); B_B += np.asarray(bb, dtype=np.float32)
                        yB_sq += float(rb2.item()); yB_tot_sq += float(yt2.item())
                    else:
                        mx.eval(gb, bb)
                        G_A += np.asarray(gb, dtype=np.float32); B_A += np.asarray(bb, dtype=np.float32)

            dW_sol, vinfo = solve_split_half_cholesky_lowmem(
                G_A, B_A, G_B, B_B, yB_sq, [(0, M_L, 0.30), (M_L, P, 0.60)], mult_grid=(0.5, 2.0, 6.0, 18.0)
            )
            rel_raw = float(np.sqrt(yB_sq / max(yB_tot_sq, 1e-24)))
            rel_chol = float(np.sqrt(max(yB_sq * (1.0 - vinfo["val_gain"]), 0.0) / max(yB_tot_sq, 1e-24)))
            print(f"  [{label:36s}] {time.monotonic()-tl:4.1f}s | live_e={E_live:3d} | rel_raw={rel_raw:.4f} -> rel_chol={rel_chol:.4f} (mult={vinfo['best_mult']})", flush=True)
            results["experiments"][label] = dict(live_e=E_live, rel_raw=round(rel_raw, 4), rel_chol=round(rel_chol, 4), mult=vinfo["best_mult"])
            mx.clear_cache()
            return rel_raw, rel_chol, dW_sol

        if k_sweep:
            print(f"\n=== K-SWEEP & WIDTH SCALING AT L{target_layer:02d} (max_tiles=16, UNRESTRICTED!) ===", flush=True)
            for ch_try in (4352, 8704, 13056):
                nt = ch_try // 32
                dm = select_ragged_tiles_for_layer(score_ec, nt, tile=32, max_tiles_per_expert=16)
                lm, Gm, Um, Dm, sm = _extract_kept(dm)
                _eval_routing_config(f"ch={ch_try:5d} nofallback (exact top8)", lm, Gm, Um, Dm, sm, mode="nofallback", temp=1.0)
                for k_try in (8, 12, 16, 24):
                    _eval_routing_config(f"ch={ch_try:5d} sink_k{k_try:02d}", lm, Gm, Um, Dm, sm, mode="sink_topk", temp=1.0, top_k_live=k_try)
            del e
            gc.collect()
            mx.clear_cache()
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            out_p = OUT_DIR / f"ksweep_L{target_layer:02d}.json"
            out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"\nDONE k-sweep in {time.monotonic()-t0:.1f}s -> {out_p}", flush=True)
            return results

        # === SWEEP 1: Router Temperature T, top_k_live, renorm vs sink, Dense Folded (fixed max_tiles=4) ===
        print(f"\n=== SWEEP 1: ROUTING / TEMPERATURE / DENSE AT L{target_layer:02d} (ch={ch_budget}, max_tiles=4) ===", flush=True)
        drop4 = select_ragged_tiles_for_layer(score_ec, n_tiles, tile=32, max_tiles_per_expert=4)
        live4, G4, U4, D4, slot4 = _extract_kept(drop4)

        _, rel_base, dW_base = _eval_routing_config("R1_sink_k24_T1.0 (base)", live4, G4, U4, D4, slot4, mode="sink_topk", temp=1.0, top_k_live=24)
        for T_try in (1.5, 2.0, 3.0):
            _eval_routing_config(f"R1_sink_k24_T{T_try:.1f}", live4, G4, U4, D4, slot4, mode="sink_topk", temp=T_try, top_k_live=24)
        _eval_routing_config("R1_sink_all_T1.0", live4, G4, U4, D4, slot4, mode="sink_all", temp=1.0)
        _eval_routing_config("R1_sink_all_T2.0", live4, G4, U4, D4, slot4, mode="sink_all", temp=2.0)
        _eval_routing_config("R1_renorm_k24_T1.0", live4, G4, U4, D4, slot4, mode="renorm_topk", temp=1.0, top_k_live=24)
        _eval_routing_config("R1_renorm_k24_T2.0", live4, G4, U4, D4, slot4, mode="renorm_topk", temp=2.0, top_k_live=24)
        _eval_routing_config("D1_dense_gatefold", live4, G4, U4, D4, slot4, mode="dense_fold")

        # === SWEEP 2: max_tiles_per_expert (1=32ch wide .. 16=512ch full experts) ===
        print(f"\n=== SWEEP 2: EXPERT WIDTH vs BREADTH AT L{target_layer:02d} (ch={ch_budget}, R1_sink_k24_T1.0) ===", flush=True)
        for mt in (1, 2, 8, 16):
            dm = select_ragged_tiles_for_layer(score_ec, n_tiles, tile=32, max_tiles_per_expert=mt)
            lm, Gm, Um, Dm, sm = _extract_kept(dm)
            _eval_routing_config(f"R1_sink_k24_maxTiles={mt:2d}", lm, Gm, Um, Dm, sm, mode="sink_topk", temp=1.0, top_k_live=24)

        # === SWEEP 3: Exact Closed-Form Bilinear `shared_expert.up_proj` ALS (ZERO EXTRA PARAMS!) ===
        print(f"\n=== SWEEP 3: CLOSED-FORM BILINEAR `shared_expert.up_proj` ALS AT L{target_layer:02d} ===", flush=True)
        from nt_backbone_diet import dequantize_linear_f32_mlx

        U_sh0 = dequantize_linear_f32_mlx(sh.up_proj)    # (512, 2048)
        D_sh0 = dequantize_linear_f32_mlx(sh.down_proj).T # (512, 2048)
        D_sh_cur = D_sh0 + dW_base[len(G4):]              # (512, 2048)
        # Collect Half-A unweighted X, weighted gate S_sh, and residual after routed experts!
        W_r_base_mx = mx.array((D4 + dW_base[: len(G4)]).astype(np.float32)).astype(mx.bfloat16)
        G4_mx = mx.array(G4.T.astype(np.float32)).astype(mx.bfloat16)
        U4_mx = mx.array(U4.T.astype(np.float32)).astype(mx.bfloat16)
        live4_mx = mx.array(live4, dtype=mx.int32)
        slot4_mx = mx.array(slot4, dtype=mx.int32)

        XA_p, SA_p, RA_p = [], [], []
        for bi, bk in enumerate(buckets):
            vA = bk["valid_A"]
            if len(vA) == 0: continue
            vi_mx = mx.array(vA, dtype=mx.int32)
            xc_f = x_list[bi].reshape(-1, D_MODEL)[vi_mx]
            sc_f = sc_list[bi].astype(mx.float32)[vi_mx]
            ys_w = ys_w_list[bi].astype(mx.float32)[vi_mx]
            sw_v = mx.array(bk["sqrt_w_flat"], dtype=mx.float32)[vi_mx]
            lg_v = lg_list[bi][vi_mx].astype(mx.float32)
            p_full = mx.softmax(lg_v, axis=-1, precise=True)
            t_inds = mx.argpartition(p_full, kth=-8, axis=-1)[..., -8:]
            t_sum = mx.maximum(mx.take_along_axis(p_full, t_inds, axis=-1).sum(axis=-1, keepdims=True), 1e-20)
            p_live = p_full[:, live4_mx]
            kl = min(24, len(live4))
            kth_v = mx.partition(p_live, kth=-kl, axis=-1)[:, -kl : -kl + 1]
            rw = mx.where(p_live >= kth_v, p_live / t_sum, 0.0)[:, slot4_mx]
            gr = (xc_f.astype(mx.bfloat16) @ G4_mx).astype(mx.float32)
            ur = (xc_f.astype(mx.bfloat16) @ U4_mx).astype(mx.float32)
            hr = (gr * mx.sigmoid(gr) * ur) * rw * sc_f
            y_r_w = (hr.astype(mx.bfloat16) @ W_r_base_mx).astype(mx.float32)
            # Target for shared_expert delta + base = ys_w - y_r_w + y_sh_orig_w
            sg_v = sh_g_w_list[bi].astype(mx.float32)[vi_mx] * sw_v
            a0_v = act0_w_list[bi].astype(mx.float32)[vi_mx] * sw_v
            y_sh_orig = (a0_v.astype(mx.bfloat16) @ mx.array(D_sh0).astype(mx.bfloat16)).astype(mx.float32)
            res_sh = (ys_w - y_r_w) * sw_v + y_sh_orig
            mx.eval(xc_f, sg_v, res_sh)
            XA_p.append(np.asarray(xc_f.astype(mx.float32)))
            SA_p.append(np.asarray(sg_v))
            RA_p.append(np.asarray(res_sh))
        XA_all = np.concatenate(XA_p); SA_all = np.concatenate(SA_p); RA_all = np.concatenate(RA_p)
        # Subsample 20k tokens on Half-A if huge for <8s solve
        if len(XA_all) > 20000:
            step = len(XA_all) // 20000
            XA_all, SA_all, RA_all = XA_all[::step], SA_all[::step], RA_all[::step]

        for r_u in (1.0, 4.0):
            tl = time.monotonic()
            U_sh_new = solve_up_proj_als_block(XA_all, SA_all, U_sh0, D_sh_cur, RA_all, ridge_u=r_u, ridge_pinv=0.10)
            U_sh_new_mx = mx.array(U_sh_new.T.astype(np.float32)).astype(mx.bfloat16)
            # Build new act0_w using updated U_sh_new (delta from orig shared_expert accounted for in y_star!)
            # Note: since we test replacing sh.up_proj with U_sh_new AND refitting D_sh_new,
            # the residual relative to orig sh(x) is: ys_w + y_sh_orig_w - y_sh_new_init_w; simpler:
            # test exact rel_chol when sh.up_proj = U_sh_new (just replacing act0_w with sg_w * (x @ U_sh_new^T)!)
            D_sh0_mx = mx.array(D_sh0.astype(np.float32)).astype(mx.bfloat16)
            new_a0_list = []
            new_ys_list = []
            for bi in range(len(buckets)):
                xc_f = x_list[bi].reshape(-1, D_MODEL).astype(mx.bfloat16)
                a0_new = (sh_g_w_list[bi].astype(mx.float32) * (xc_f @ U_sh_new_mx).astype(mx.float32)).astype(mx.bfloat16)
                # Exact total-MLP preservation: y_moe_T + (y_sh_orig - a0_new @ D_sh0)
                delta_sh = ((act0_w_list[bi] - a0_new) @ D_sh0_mx).astype(mx.float32)
                ys_adj = (ys_w_list[bi].astype(mx.float32) + delta_sh).astype(mx.bfloat16)
                mx.eval(a0_new, ys_adj)
                new_a0_list.append(a0_new)
                new_ys_list.append(ys_adj)
            _eval_routing_config(
                f"R1_sink_k24 + ShUp_ALS(r={r_u:.0f})", live4, G4, U4, D4, slot4,
                mode="sink_topk", temp=1.0, top_k_live=24,
                custom_act0_w_list=new_a0_list, custom_ys_w_list=new_ys_list,
            )

        del e
        gc.collect()
        mx.clear_cache()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"xray_L{target_layer:02d}_ch{ch_budget}.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.monotonic()-t0:.1f}s -> {out_p}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--ch", type=int, default=8704)
    ap.add_argument("--max-traces", type=int, default=86)
    ap.add_argument("--k-sweep", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    run_xray(target_layer=args.layer, ch_budget=args.ch, max_traces=args.max_traces, k_sweep=args.k_sweep)


if __name__ == "__main__":
    main()
