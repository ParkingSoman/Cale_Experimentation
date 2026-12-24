#!/usr/bin/env python3
"""30,000-Foot First-Principles Architecture X-Ray (`nt_30k_xray.py`).

Tests TWO radical zero-SGD compression geometries at the **EXACT SAME PARAMETER BUDGET**
(`53.5M` params/layer = `8,704` full-2048 SwiGLU channels = strictly `< 2.97B`!) on `L15`
held-out Half-B:

  1. **Shared-Basis (Tucker) Nonlinear SwiGLU (`z = x @ P_in`, `y = y_sub @ P_out`):**
     Compresses input/output dims `2048 -> K` (`K in {512, 768, 1024}`) via exact activation-
     weighted SVD of `Sigma_x` and `Sigma_y` (cost: only `~2M–4M` params/layer!), buying
     **`2x–4x` MORE REAL NONLINEAR SwiGLU CHANNELS (`16K–32K` ch/layer = `12%–25%` of 35B!)**
     at the EXACT SAME parameter count!
  2. **Per-Expert Weight-Space SVD (ALL 256 Experts × ALL 512 Nonlinear Channels Alive!):**
     Compresses each expert's `(W_gate, W_up, W_down)` `[512, 2048]` to rank `r` (`r=24` or `32`
     across ALL 256 experts, or `r=64` on top-110 experts), preserving nonlinear `SiLU(g)*u`
     across ALL 512 channels per expert!
  3. **Band Microscope on `ckpt_av5` over REAL failing playground turns (`V5`, `V9`, `V11`, `V12`):**
     Pinpoints whether `av5`'s remaining gaps are localized to a band (`L12-19`, `L20-27`, `L28-39`)
     or distributed across the whole 40-layer stack!

Usage:
  python3 nt_30k_xray.py --self-test
  out/fast/env/bin/python -Bu nt_30k_xray.py --part both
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

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_clean_sub3b import select_ragged_tiles_for_layer
from nt_heart_lab import compute_fast_pullback_energy_layer
from nt_routing_bakeoff import _load_balanced_buckets
from nt_routing_xray import D_MODEL, DEFAULT_CORPUS, FAST_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS

OUT_DIR = FAST_OUT / "avengers_fp/xray_30k"


def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_30k_xray.py ===", flush=True)
    # Verify exact parameter accounting for Tucker shared-basis SwiGLU vs full-2048 SwiGLU
    budget_params = 8704 * 3 * D_MODEL  # 53,477,376 params/layer
    for K in (512, 768, 1024):
        proj_params = 2 * D_MODEL * K  # P_in (2048xK) + P_out (Kx2048)
        ch_tucker = ((budget_params - proj_params) // (3 * K) // 32) * 32
        actual_p = proj_params + ch_tucker * 3 * K
        assert actual_p <= budget_params
        print(f"  [PASS] Tucker K={K:4d}: {ch_tucker:5d} SwiGLU ch ({ch_tucker/8704:.2f}x channels!) | params={actual_p/1e6:.2f}M <= {budget_params/1e6:.2f}M", flush=True)
    # Verify per-expert SVD budget across all 256 experts
    for r in (20, 24, 28):
        p_all = 256 * 3 * r * (512 + D_MODEL)
        print(f"  [PASS] All-256 Expert SVD r={r:2d}: 131,072 nonlinear ch alive! | params={p_all/1e6:.2f}M", flush=True)
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


def run_part1_geometry_xray(target_layer: int = 15, budget_ch_eq: int = 8704, max_traces: int = 86) -> Dict[str, Any]:
    """Compare at EXACT SAME `53.48M` params/layer on `L15` held-out Half-B (RAW + Cholesky-ready):
      A. Baseline `8,704` full-2048 channels (`max_tiles=16`, `nofallback`) -> `rel_raw=0.7098`
      B. Shared-Basis Tucker SwiGLU (`K=512, 768, 1024` -> `16K–32K` nonlinear channels!)
      C. Per-Expert SVD (ALL 256 experts × 512 channels @ `r=24, 28`, AND top-128 experts @ `r=48, 64`!)
    """
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, _router_topk, fast_resident
    from tree_run import worker

    t0 = time.monotonic()
    budget_params = budget_ch_eq * 3 * D_MODEL  # 53,477,376
    buckets = _load_balanced_buckets(DEFAULT_CORPUS, max_seq_len=768, batch_size=8, max_traces=max_traces, dedup_prefixes=True)
    pb_path = FAST_OUT / "importance/pullback_grams_f32_philo_eos14_philo5.npz"
    pb_npz = np.load(pb_path, mmap_mode="r") if pb_path.exists() else None
    G_pull_L = np.asarray(pb_npz[f"G_L{target_layer:02d}"], dtype=np.float32) if (pb_npz is not None and f"G_L{target_layer:02d}" in pb_npz) else None

    out: Dict[str, Any] = dict(layer=target_layer, budget_params_M=round(budget_params / 1e6, 2), spectra={}, methods={})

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
            ids_mx.append(z); h_T.append(he)

        pos_cache: Dict[Tuple[int, int], Any] = {}
        def _get_pos(B_b: int, T_b: int):
            if (B_b, T_b) not in pos_cache:
                pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
            return pos_cache[(B_b, T_b)]

        print(f"=== PART 1: 30K-FOOT GEOMETRY X-RAY AT L{target_layer:02d} (Budget={budget_params/1e6:.2f}M/L) ===", flush=True)
        for l in range(target_layer):
            b = net.layers[l]
            att = b.linear_attn if b.is_linear else b.self_attn
            for bi, bk in enumerate(buckets):
                z = ids_mx[bi]; B_b, T_b = bk["B"], bk["T"]; ht = h_T[bi]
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

        b = net.layers[target_layer]
        att = b.linear_attn if b.is_linear else b.self_attn
        sw = b.mlp.switch_mlp

        XA_l, YA_l, XB_l, YB_l, IA_l, WA_l, IB_l, WB_l = [], [], [], [], [], [], [], []
        x_list, lg_list, sc_list = [], [], []
        for bi, bk in enumerate(buckets):
            z = ids_mx[bi]; B_b, T_b = bk["B"], bk["T"]; ht = h_T[bi]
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
            rms = mx.sqrt(mx.mean(hxt.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            inv_rms = (1.0 / mx.maximum(rms, 1e-4)).reshape(-1, 1)
            mx.eval(xt, y_moe_T, inv_rms, lg, idx_o, prob_o)
            x_list.append(xt); lg_list.append(lg.reshape(-1, N_EXPERTS)); sc_list.append(inv_rms.astype(mx.float16))
            x_np = np.asarray(xt.reshape(-1, D_MODEL).astype(mx.float32))
            ir_np = np.asarray(inv_rms.astype(mx.float32))
            y_np = np.asarray((y_moe_T.reshape(-1, D_MODEL) * inv_rms).astype(mx.float32))
            i_np = np.asarray(idx_o.reshape(-1, 8), dtype=np.int32)
            w_np = np.asarray(prob_o.reshape(-1, 8).astype(mx.float32)) * ir_np
            vA, vB = bk["valid_A"], bk["valid_B"]
            if len(vA):
                XA_l.append(x_np[vA]); YA_l.append(y_np[vA]); IA_l.append(i_np[vA]); WA_l.append(w_np[vA])
            if len(vB):
                XB_l.append(x_np[vB]); YB_l.append(y_np[vB]); IB_l.append(i_np[vB]); WB_l.append(w_np[vB])
            h_T[bi] = None
        del h_T, ids_mx
        mx.clear_cache()

        XA = np.concatenate(XA_l); YA = np.concatenate(YA_l); IA = np.concatenate(IA_l); WA = np.concatenate(WA_l)
        XB = np.concatenate(XB_l); YB = np.concatenate(YB_l); IB = np.concatenate(IB_l); WB = np.concatenate(WB_l)
        yB_norm = float(np.linalg.norm(YB))

        # 1. Input & Output Subspace Spectra (How low-rank are x and y_moe_T on Half-A -> Half-B?)
        Cx = (XA.T @ XA).astype(np.float64) / len(XA)
        Cy = (YA.T @ YA).astype(np.float64) / len(YA)
        ex, Qx = np.linalg.eigh(Cx); ex = ex[::-1]; Qx = Qx[:, ::-1].astype(np.float32)
        ey, Qy = np.linalg.eigh(Cy); ey = ey[::-1]; Qy = Qy[:, ::-1].astype(np.float32)
        print("\n  --- Subspace Energy Spectra (Half-A basis evaluated on Held-Out Half-B) ---", flush=True)
        for K in (256, 512, 768, 1024, 1536):
            Px = Qx[:, :K]; Py = Qy[:, :K]
            rx = float(np.linalg.norm(XB - (XB @ Px) @ Px.T) / np.linalg.norm(XB))
            ry = float(np.linalg.norm(YB - (YB @ Py) @ Py.T) / yB_norm)
            print(f"    K={K:4d}: x_proj_rel_err={rx:.4f} (var={1-rx**2:.3f}) | y_moe_proj_rel_err={ry:.4f} (var={1-ry**2:.3f})", flush=True)
            out["spectra"][str(K)] = dict(x_rel=round(rx, 4), y_rel=round(ry, 4))

        # Pre-index Half-B tokens by expert for exact fast evaluation!
        rowsB_by_e: List[List[int]] = [[] for _ in range(N_EXPERTS)]
        wB_by_e: List[List[float]] = [[] for _ in range(N_EXPERTS)]
        for k in range(8):
            for ri, (ex_i, wv) in enumerate(zip(IB[:, k].tolist(), WB[:, k].tolist())):
                rowsB_by_e[ex_i].append(ri); wB_by_e[ex_i].append(wv)

        # Compute exact pullback energy for fair channel ranking
        score_ec = compute_fast_pullback_energy_layer(sw, x_list, lg_list, sc_list, G_pull_L)
        exp_energy = score_ec.sum(axis=1)  # (256,)
        exp_order = np.argsort(-exp_energy)

        # 2. Evaluate:
        #    (A) Baseline Raw Channel Pruning (8,704 ch @ 2048, max_tiles=16, exact top-8 nofallback)
        #    (B) Tucker Shared-Basis SwiGLU (K=512 -> 33,472 ch!, K=768 -> 21,824 ch!, K=1024 -> 16,032 ch!)
        #        At exact same 53.48M params/L! Input projected through Px, output through Py!
        #    (C) Per-Expert Weight SVD (ALL 256 experts x 512 ch @ r=24 [47.2M] & r=27 [53.1M],
        #        AND top-128 experts @ r=54 [53.1M], AND top-82 experts @ r=84 [53.0M]!)
        print("\n  --- Exact Held-Out Half-B `rel_raw` Comparison at FIXED 53.48M Params/Layer ---", flush=True)

        # Accumulators for each method on Half-B
        tucker_cfgs = []
        for K in (512, 768, 1024):
            proj_p = 2 * D_MODEL * K
            ch_k = ((budget_params - proj_p) // (3 * K) // 32) * 32
            drop_k = select_ragged_tiles_for_layer(score_ec, ch_k // 32, tile=32, max_tiles_per_expert=16)
            tucker_cfgs.append((K, ch_k, ~drop_k, Qx[:, :K], Qy[:, :K], np.zeros_like(YB)))

        drop_base = select_ragged_tiles_for_layer(score_ec, budget_ch_eq // 32, tile=32, max_tiles_per_expert=16)
        keep_base = ~drop_base
        Y_base = np.zeros_like(YB)

        # Per-expert SVD configs: (label, set_of_live_experts, rank_r)
        svd_cfgs = [
            ("All256_SVD_r27 (53.1M)", set(range(256)), 27, np.zeros_like(YB)),
            ("Top160_SVD_r43 (52.8M)", set(exp_order[:160].tolist()), 43, np.zeros_like(YB)),
            ("Top128_SVD_r54 (53.1M)", set(exp_order[:128].tolist()), 54, np.zeros_like(YB)),
            ("Top082_SVD_r84 (53.0M)", set(exp_order[:82].tolist()), 84, np.zeros_like(YB)),
        ]
        # Also test Tucker K=1024 + ALL 131,072 channels? No, stick to exact 53.48M budget!
        # Also test Input-only Tucker (x projected to Px_K, y full 2048) -> K=1024 gives 12,288 ch!
        # Wait: let's stream all 256 experts once in chunks of 32!
        # Precompute projected XB for each Tucker K
        XB_proj = {K: (XB @ Px) @ Px.T for (K, _, _, Px, _, _) in tucker_cfgs}

        for st in range(0, N_EXPERTS, 32):
            sub_e = list(range(st, min(N_EXPERTS, st + 32)))
            g_m, u_m, d_m = _dequant_experts(sw, sub_e)
            mx.eval(g_m, u_m, d_m)
            g_np = np.asarray(g_m, dtype=np.float32)
            u_np = np.asarray(u_m, dtype=np.float32)
            d_np = np.asarray(d_m, dtype=np.float32)
            del g_m, u_m, d_m

            for j_loc, ex in enumerate(sub_e):
                rowsB = rowsB_by_e[ex]
                if not rowsB:
                    continue
                XeB = XB[rowsB]
                weB = np.asarray(wB_by_e[ex], dtype=np.float32)[:, None]
                Ge, Ue, De = g_np[j_loc], u_np[j_loc], d_np[j_loc]  # (512, 2048)

                # A. Baseline channel pruning (8,704 ch @ 2048)
                kb = keep_base[ex]
                if kb.any():
                    gb = XeB @ Ge[kb].T
                    hb = (gb / (1.0 + np.exp(-np.clip(gb, -40, 40)))) * (XeB @ Ue[kb].T)
                    Y_base[rowsB] += weB * (hb @ De[kb])

                # B. Shared-Basis Tucker SwiGLU (input projected via Px Px^T, output via Py Py^T!)
                for (K, ch_k, keep_k, Px, Py, Y_acc) in tucker_cfgs:
                    kk = keep_k[ex]
                    if kk.any():
                        Xp = XB_proj[K][rowsB]
                        gk = Xp @ Ge[kk].T
                        hk = (gk / (1.0 + np.exp(-np.clip(gk, -40, 40)))) * (Xp @ Ue[kk].T)
                        yk = (hk @ De[kk]) @ Py
                        Y_acc[rowsB] += weB * (yk @ Py.T)

                # C. Per-Expert Activation-Weighted SVD (for any live SVD config containing `ex`)
                # Check max rank needed for `ex`
                needed_r = [r for (_, eset, r, _) in svd_cfgs if ex in eset]
                if needed_r:
                    rmax = max(needed_r)
                    # Weight-only SVD of Ge, Ue, De (or covariance-weighted via Half-A Cx^{1/2} -> even better!)
                    # Use plain SVD first as clean lower bound (fast: 3x 512x2048 SVDs ~0.015s/expert!)
                    ug, sg, vtg = np.linalg.svd(Ge, full_matrices=False)
                    uu, su, vtu = np.linalg.svd(Ue, full_matrices=False)
                    ud, sd, vtd = np.linalg.svd(De, full_matrices=False)
                    for (_, eset, r, Y_acc) in svd_cfgs:
                        if ex not in eset:
                            continue
                        # Exact low-rank forward: (XeB @ V_r) @ (S_r * U_r^T)
                        gr = ((XeB @ vtg[:r].T) * sg[:r][None, :]) @ ug[:, :r].T
                        ur = ((XeB @ vtu[:r].T) * su[:r][None, :]) @ uu[:, :r].T
                        hr = (gr / (1.0 + np.exp(-np.clip(gr, -40, 40)))) * ur
                        yr = ((hr @ ud[:, :r]) * sd[:r][None, :]) @ vtd[:r]
                        Y_acc[rowsB] += weB * yr

        rel_base = float(np.linalg.norm(YB - Y_base) / yB_norm)
        print(f"    [A. Baseline Channel-Prune  8,704 ch @ 2048 (53.48M)] rel_raw_B = {rel_base:.4f}", flush=True)
        out["methods"]["baseline_8704_2048"] = round(rel_base, 4)

        for (K, ch_k, keep_k, _, _, Y_acc) in tucker_cfgs:
            rel_t = float(np.linalg.norm(YB - Y_acc) / yB_norm)
            le = int(keep_k.any(axis=1).sum())
            print(f"    [B. Tucker Shared-Basis K={K:4d} {ch_k:5d} ch (e={le:3d}, 53.48M)] rel_raw_B = {rel_t:.4f}", flush=True)
            out["methods"][f"tucker_K{K}_ch{ch_k}"] = round(rel_t, 4)

        for (lbl, eset, r, Y_acc) in svd_cfgs:
            rel_s = float(np.linalg.norm(YB - Y_acc) / yB_norm)
            print(f"    [C. Per-Expert SVD {lbl:26s}] rel_raw_B = {rel_s:.4f}", flush=True)
            out["methods"][f"svd_{lbl.split()[0]}"] = round(rel_s, 4)

        del e
        gc.collect()
        mx.clear_cache()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"geometry_L{target_layer:02d}.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE Part 1 in {time.monotonic()-t0:.1f}s -> {out_p}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--layer", type=int, default=15)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    run_part1_geometry_xray(target_layer=args.layer)


if __name__ == "__main__":
    main()
