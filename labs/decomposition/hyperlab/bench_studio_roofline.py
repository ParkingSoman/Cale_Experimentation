#!/usr/bin/env python3
"""Studio Roofline Micro-Profiler (`bench_studio_roofline.py`).

Read-only diagnostic benchmark on Apple M5 Max that measures exact per-component
timings across:
  1. Decode (`B = 1, 2, 4, 8, 12, 24, 44`): full model, PLE lookup, MoE Metal kernel
     vs. sorted `mx.gather_qmm`, and Lightning MTP (`draft_k = 0, 2, 3, 4, 5`).
  2. OBS Layer L08 (`N = 32,768`): `.npz` load, CPU vs GPU `int8-g64` unpack, `H_x`/`U_x`,
     teacher `gather_qmm(d_mod)` vs exact algebraic `(A_stu^T A_orig) W_dn`,
     Cholesky (`4` vs `14` threads vs MLX batched), and `W_gu` OBS.

Never modifies checkpoints, vaults, or running daemons.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import CKPT_ROOT, D_MODEL, DECOMP_DIR, N_CHANNELS, N_EXPERTS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))


def _pick_child_ckpt() -> Path:
    for name in (
        "core_6b_recovery_r2_fullh_a05",
        "core_6b_recovery_r2_a05",
        "core_6b_pivot6b_v1_winner",
        "obs_6b_v8_reanchored",
    ):
        p = CKPT_ROOT / name
        if p.exists() and (p / "meta.json").exists():
            return p
    cands = sorted(CKPT_ROOT.glob("*/meta.json"))
    if cands:
        return cands[-1].parent
    raise FileNotFoundError(f"No checkpoints found in {CKPT_ROOT}")


def bench_mlx_linalg() -> Dict[str, Any]:
    print("\n=== [1] MLX / CPU Cholesky Roofline (256 x 128 x 128) ===", flush=True)
    rng = np.random.default_rng(7)
    A = rng.standard_normal((256, 128, 128)).astype(np.float32) * 0.05
    H = np.einsum("eik,ejk->eij", A, A) + np.eye(128, dtype=np.float32)[None, :, :] * 1.0
    out: Dict[str, Any] = {}

    from scipy.linalg import cholesky, solve_triangular
    eye = np.eye(128, dtype=np.float32)

    def _one_cho(i: int):
        L = cholesky(H[i], lower=True, overwrite_a=False, check_finite=False)
        Li = solve_triangular(L, eye, lower=True, check_finite=False)
        return Li.T @ Li

    for nw in (1, 4, 8, 14, 18):
        t0 = time.perf_counter()
        if nw == 1:
            _ = [_one_cho(i) for i in range(256)]
        else:
            with ThreadPoolExecutor(max_workers=nw) as pool:
                _ = list(pool.map(_one_cho, range(256)))
        dt = (time.perf_counter() - t0) * 1000.0
        out[f"scipy_threads_{nw}_ms"] = round(dt, 2)
        print(f"  SciPy Cholesky inv (256x128x128) workers={nw:2d}: {dt:6.1f} ms", flush=True)

    if HAS_MLX and mx is not None:
        H_mx = mx.array(H)
        mx.eval(H_mx)
        for label, stream in (("mlx_cpu", mx.cpu), ("mlx_gpu", mx.gpu)):
            try:
                # Warmup
                L = mx.linalg.cholesky(H_mx, stream=stream)
                Li = mx.linalg.tri_inv(L, upper=False, stream=stream)
                G = mx.matmul(mx.swapaxes(Li, -1, -2), Li)
                mx.eval(G)
                t0 = time.perf_counter()
                for _ in range(3):
                    L = mx.linalg.cholesky(H_mx, stream=stream)
                    Li = mx.linalg.tri_inv(L, upper=False, stream=stream)
                    G = mx.matmul(mx.swapaxes(Li, -1, -2), Li)
                    mx.eval(G)
                dt = (time.perf_counter() - t0) / 3.0 * 1000.0
                out[f"{label}_batched_cho_inv_ms"] = round(dt, 2)
                print(f"  {label} batched cholesky+tri_inv (256x128x128): {dt:6.1f} ms", flush=True)
            except Exception as ex:
                out[f"{label}_err"] = str(ex)
                print(f"  {label} batched cholesky failed: {ex}", flush=True)
    return out


def bench_obs_layer_breakdown(e: Any, parent_mlps: List[Any]) -> Dict[str, Any]:
    print("\n=== [2] OBS Single-Layer (L08, N=32,768) Breakdown ===", flush=True)
    from .fast_obs import (
        _unpack_int8_g64_mlx,
        compute_obs_hessian_and_inv_fast,
        coupled_moe_obs_layer_fast,
        obs_prune_matrix_fast,
    )
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_moe import pack_bucketed_1shot
    from .hyper_vault import unpack_int8_g64_np

    vault_dir = VAULT_ROOT / "vault_69babafcc456"
    li = 8
    out: Dict[str, Any] = {}

    t0 = time.perf_counter()
    tz = np.load(vault_dir / "tokens.npz")
    va = np.asarray(tz["valid_A"], dtype=np.int32)
    sel_idx = va[np.linspace(0, len(va) - 1, 32768, dtype=np.int64)]
    vz = np.load(vault_dir / f"L{li:02d}.npz")
    x_q = np.array(vz["x_q"][sel_idx], copy=False)
    x_s = np.array(vz["x_s"][sel_idx], copy=False)
    inv_rms = np.array(vz["inv_rms"][sel_idx], dtype=np.float32)
    top8_idx = np.array(vz["top8_idx"][sel_idx], copy=False)
    top8_w = np.array(vz["top8_w"][sel_idx], copy=False)
    score_e = np.array(vz["score_energy"], dtype=np.float32)
    vz.close()
    tz.close()
    out["npz_load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    print(f"  npz load L08 (32K): {out['npz_load_ms']:.1f} ms", flush=True)

    t0 = time.perf_counter()
    _ = unpack_int8_g64_np(x_q, x_s)
    out["cpu_unpack_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    t0 = time.perf_counter()
    X_f32 = _unpack_int8_g64_mlx(x_q, x_s, out_dtype=mx.float32)
    mx.eval(X_f32)
    out["gpu_unpack_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    print(f"  unpack int8-g64 (32K x 2048): CPU={out['cpu_unpack_ms']:.1f} ms vs GPU={out['gpu_unpack_ms']:.1f} ms", flush=True)

    tok_w = inv_rms.astype(np.float64) ** 2
    h32 = compute_obs_hessian_and_inv_fast(X_f32, weights=tok_w, damp=0.05, accum_dtype="float32", return_H_inv=False, use_gpu=True)
    h16 = compute_obs_hessian_and_inv_fast(X_f32, weights=tok_w, damp=0.05, accum_dtype="bfloat16", return_H_inv=False, use_gpu=True)
    out["hx_fp32_ms"] = h32.dt_ms
    out["hx_bf16_ms"] = h16.dt_ms
    print(f"  H_x + U_x (32K x 2048): fp32={h32.dt_ms:.1f} ms | bf16={h16.dt_ms:.1f} ms", flush=True)
    del X_f32

    sw_orig = ensure_parent_switch_mlp(parent_mlps[li])
    t0 = time.perf_counter()
    obs_res = coupled_moe_obs_layer_fast(
        (x_q, x_s),
        top8_idx,
        top8_w,
        sw_orig=sw_orig,
        tok_weights=tok_w,
        G_pull=np.eye(D_MODEL, dtype=np.float32),
        keep_channels_total=32768,
        min_ch_per_expert=4,
        channel_selector="obs",
        precomputed_channel_scores=score_e,
        density_gu=0.40,
        density_dn=0.65,
        damp_x=0.05,
        damp_act=0.25,
        coupled_down_refit=True,
        down_refit_alpha=5.0,
        scale_comp=True,
        scale_mode="global_norm",
        compute_weight_spectra=False,
        use_gpu=True,
    )
    out["coupled_obs_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    t0 = time.perf_counter()
    _ = pack_bucketed_1shot(
        sw_orig,
        obs_res.drop_mask,
        obs_res.W_down,
        gate_override=obs_res.W_gate,
        up_override=obs_res.W_up,
        bits=4,
        gu_bits=4,
        group_size=64,
        boundaries=(64, 192, 512),
    )
    out["pack_bucketed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    print(
        f"  coupled_moe_obs_layer_fast L08: {out['coupled_obs_total_ms']:.1f} ms | "
        f"pack_bucketed_1shot: {out['pack_bucketed_ms']:.1f} ms | "
        f"40L extrap: {(out['npz_load_ms'] + out['coupled_obs_total_ms'] + out['pack_bucketed_ms']) * 40 / 1000:.1f}s",
        flush=True,
    )
    return out


def bench_decode_and_moe(e: Any, parent_mlps: List[Any], ckpt_p: Path) -> Dict[str, Any]:
    print(f"\n=== [3] Decode & MoE Kernel Roofline ({ckpt_p.name}) ===", flush=True)
    from .fast_obs import load_sharded_packed_moe_fast
    from .hyper_mtp import generate_single_with_mtp
    from .hyper_prefix import merge_single_caches

    load_sharded_packed_moe_fast(e, ckpt_p, parent_mlps=parent_mlps, free_parent_switch=False, verbose=True)
    out: Dict[str, Any] = {}

    # 3A. Single-layer MoE comparison across B = 1, 2, 4, 8, 12, 24, 44
    from .hyper_moe import unwrap_hyper_mlp
    sw = unwrap_hyper_mlp(e.model.model.layers[8].mlp).switch_mlp
    rng = np.random.default_rng(42)
    print("  --- Layer 08 MoE forward_weighted: Custom Metal vs Filtered gather_qmm vs Dummy 1-shot ---", flush=True)
    moe_rows = {}
    for B in (1, 2, 4, 8, 12, 24, 44):
        x = mx.array(rng.standard_normal((B, 1, D_MODEL)).astype(np.float32), dtype=mx.bfloat16)
        idx = mx.array(rng.integers(0, 256, size=(B, 1, 8), dtype=np.int32), dtype=mx.uint32)
        sc = mx.full((B, 1, 8), 0.125, dtype=mx.float32)
        mx.eval(x, idx, sc)

        # Path 1: Current custom metal (buckets_forward_weighted_metal)
        sw.decode_max_ntok = 128
        sw.use_skip_dummy_metal = True
        mx.eval(sw.forward_weighted(x, idx, sc))
        t0 = time.perf_counter()
        for _ in range(20):
            mx.eval(sw.forward_weighted(x, idx, sc))
        dt_metal = (time.perf_counter() - t0) / 20 * 1000.0

        # Path 2: MLX gather_qmm dummy-broadcast (no CPU sync!)
        sw.decode_max_ntok = 128
        sw.use_skip_dummy_metal = False
        mx.eval(sw.forward_weighted(x, idx, sc))
        t0 = time.perf_counter()
        for _ in range(20):
            mx.eval(sw.forward_weighted(x, idx, sc))
        dt_qmm_dummy = (time.perf_counter() - t0) / 20 * 1000.0

        # Path 3: Filtered sorted gather_qmm (current prefill path)
        sw.decode_max_ntok = 0
        mx.eval(sw.forward_weighted(x, idx, sc))
        t0 = time.perf_counter()
        for _ in range(20):
            mx.eval(sw.forward_weighted(x, idx, sc))
        dt_qmm_sorted = (time.perf_counter() - t0) / 20 * 1000.0

        sw.decode_max_ntok = 128
        sw.use_skip_dummy_metal = True
        moe_rows[f"B={B}"] = dict(
            metal_ms=round(dt_metal, 3),
            qmm_dummy_ms=round(dt_qmm_dummy, 3),
            qmm_sorted_ms=round(dt_qmm_sorted, 3),
            metal_40l_ms=round(dt_metal * 40, 1),
            qmm_sorted_40l_ms=round(dt_qmm_sorted * 40, 1),
        )
        print(
            f"    B={B:2d} | custom_metal={dt_metal:6.3f}ms ({dt_metal*40:5.1f}ms/40L) | "
            f"qmm_dummy={dt_qmm_dummy:6.3f}ms | qmm_sorted={dt_qmm_sorted:6.3f}ms ({dt_qmm_sorted*40:5.1f}ms/40L)",
            flush=True,
        )
    out["moe_l08"] = moe_rows

    # 3B. Full 40L Decode throughput across B = 1, 4, 12, 24, 44 + PLE timing
    print("  --- Full 40L Model Decode Throughput & PLE Overhead ---", flush=True)
    e.effort = "low"
    prompt = e.tok.encode_chat([{"role": "user", "content": "Prove that 3^k != 2^m for positive integers k, m."}], add_generation_prompt=True)
    ple_emb = e.ple
    full_rows = {}
    for B in (1, 4, 12, 24, 44):
        arr = mx.array(np.tile(np.asarray(prompt, dtype=np.int32)[None, :], (B, 1)), dtype=mx.int32)
        c = e.model.make_cache()
        if hasattr(e.model, "_rope_deltas"):
            e.model._rope_deltas = None
        lg = e.model(arr, cache=c, logits_to_keep=1).logits[:, -1, :]
        nxt = mx.argmax(lg, axis=-1).astype(mx.int32)
        mx.eval(nxt)

        # Time PLE directly for B tokens
        ple_ids = mx.array(np.full((B, 1), 1000, dtype=np.int32), dtype=mx.int32)
        t_ple0 = time.perf_counter()
        for _ in range(10):
            _ = ple_emb(ple_ids)
        dt_ple = (time.perf_counter() - t_ple0) / 10 * 1000.0

        # Warmup 3 steps
        for _ in range(3):
            lg = e.model(nxt[:, None], cache=c, logits_to_keep=1).logits[:, -1, :]
            nxt = mx.argmax(lg, axis=-1).astype(mx.int32)
            mx.eval(nxt)

        n_steps = 20
        t0 = time.perf_counter()
        for _ in range(n_steps):
            lg = e.model(nxt[:, None], cache=c, logits_to_keep=1).logits[:, -1, :]
            nxt = mx.argmax(lg, axis=-1).astype(mx.int32)
            mx.eval(nxt)
        dt_step = (time.perf_counter() - t0) / n_steps * 1000.0
        agg_tps = B * 1000.0 / dt_step
        per_slot_tps = 1000.0 / dt_step
        full_rows[f"B={B}"] = dict(
            step_ms=round(dt_step, 2),
            per_slot_tps=round(per_slot_tps, 1),
            agg_tps=round(agg_tps, 1),
            ple_1tok_ms=round(dt_ple, 2),
        )
        print(
            f"    B={B:2d} | step={dt_step:6.2f}ms | per_slot={per_slot_tps:6.1f} tok/s | "
            f"AGG={agg_tps:7.1f} tok/s | PLE_gather={dt_ple:.2f}ms",
            flush=True,
        )
        del c
    out["full_decode"] = full_rows

    # 3C. Lightning MTP on 4-bit 5.9B student (`draft_k = 0, 2, 3, 4, 5`)
    print("  --- Lightning MTP Speculative Decode on 5.9B Child (B=1, 160 toks) ---", flush=True)
    mtp_rows = {}
    ref_ids = None
    for dk in (0, 2, 3, 4, 5):
        res, _, _ = generate_single_with_mtp(
            e, prompt, 160, draft_k=max(dk, 1), enable_mtp=(dk > 0), repeat_loop_k=8
        )
        if dk == 0:
            ref_ids = res["gen_ids"]
        exact = (res["gen_ids"] == ref_ids)
        mtp_rows[f"k={dk}"] = dict(
            tok_s=res["batch_tok_per_s"],
            decode_s=res["decode_s"],
            n_gen=res["n_gen"],
            exact=exact,
            mtp=res["mtp"],
        )
        print(
            f"    draft_k={dk} | {res['batch_tok_per_s']:6.1f} tok/s ({res['decode_s']:.2f}s, {res['n_gen']}t) | "
            f"exact={exact} | accept={res['mtp'].get('accept_rate')}",
            flush=True,
        )
    out["mtp"] = mtp_rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Studio M5 Max Roofline Micro-Profiler")
    ap.add_argument("--skip-obs", action="store_true")
    ap.add_argument("--skip-decode", action="store_true")
    args = ap.parse_args()

    assert HAS_MLX, "Run on Apple Silicon MLX"
    from .hardware_profile import apply_metal_profile
    from .hyper_daemon import load_hyper_engine

    print("=== APPLE M5 MAX STUDIO ROOFLINE PROFILER ===", flush=True)
    print(f"MLX device_info: {json.dumps(mx.device_info(), default=str)}", flush=True)
    mx.set_cache_limit(16 << 30)  # 16 GiB for roofline check

    report: Dict[str, Any] = {}
    report["linalg"] = bench_mlx_linalg()

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=True)
    mx.set_cache_limit(16 << 30)

    if not args.skip_obs:
        report["obs_l08"] = bench_obs_layer_breakdown(e, parent_mlps)

    if not args.skip_decode:
        ckpt_p = _pick_child_ckpt()
        report["decode"] = bench_decode_and_moe(e, parent_mlps, ckpt_p)

    print("\n=== ROOFLINE SUMMARY JSON ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
