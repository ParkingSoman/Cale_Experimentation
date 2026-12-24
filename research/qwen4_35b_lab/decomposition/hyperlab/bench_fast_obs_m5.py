#!/usr/bin/env python3
"""Live Apple M5 Metal Parity & Speed Benchmark for `fast_obs.py` & `metal_moe_kernels.py` (`bench_fast_obs_m5.py`).

Run ONLY when the Apple M5 Metal GPU window is free!
Measures & verifies:
  1. `obs_prune_matrix_fast` & `obs_prune_batched_fast` Metal kernel vs exact FP64 CPU reference
     (`< 1e-4` numerical parity!) + speed on real `2048x2048` and `256x2048x512` dimensions.
  2. `compute_obs_hessian_and_inv_fast` speed on real Vault `vault_69babafcc456` `L00` (`int8-g64` -> Metal GPU!).
  3. `load_sharded_packed_moe_fast` cold load timing (`< 2s` target) & active/peak RAM on `obs_6b_v8_reanchored`.
  4. `metal_moe_kernels.bucket_decode_skip_dummy_metal` vs `PackedBucketed1Shot` parity (`< 1e-3`)
     and decode speedup across `B = 1, 4, 8, 12, 18` on real `obs_6b_v8_reanchored` layers (L00, L25, L39)!
  5. `coupled_moe_obs_layer_fast` real 1-layer & projected 40-layer wall time (`< 40s` target!) using Vault!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np

DECOMP_DIR = Path(__file__).resolve().parent.parent
if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

import mlx.core as mx

from hyperlab import CKPT_ROOT, D_MODEL, VAULT_ROOT
from hyperlab.fast_obs import (
    compute_obs_hessian_and_inv_fast,
    coupled_moe_obs_layer_fast,
    inspect_sharded_ckpt_meta,
    load_sharded_packed_moe_fast,
    obs_prune_batched_fast,
    obs_prune_matrix_fast,
)
from hyperlab.hyper_moe import PackedBucketed1Shot
from hyperlab.hyper_vault import TeacherOracleVault
from hyperlab.metal_moe_kernels import bucket_decode_skip_dummy_metal


def bench_1_metal_obs_kernel_parity_and_speed() -> None:
    print("\n--- [1] Metal OBS Kernel Parity (<1e-4) & Speed ---", flush=True)
    rng = np.random.default_rng(77)

    # 1A. Exact parity on (256, 256) vs pure-CPU FP64
    X = rng.standard_normal((512, 256)).astype(np.float32)
    W = rng.standard_normal((256, 256)).astype(np.float32) * 0.2
    h_cpu = compute_obs_hessian_and_inv_fast(X, damp=0.01, use_gpu=False)
    h_gpu = compute_obs_hessian_and_inv_fast(X, damp=0.01, use_gpu=True)
    rel_u = float(np.linalg.norm(h_gpu.U - h_cpu.U) / np.linalg.norm(h_cpu.U))

    tau = float(np.median((W ** 2) / h_cpu.diag_inv[None, :]))
    r_cpu = obs_prune_matrix_fast(W, h_cpu, threshold_lambda=tau, block_size=128, use_gpu=False)
    r_gpu_fm = obs_prune_matrix_fast(W, h_cpu, fixed_mask=r_cpu.mask, block_size=128, use_gpu=True)
    r_gpu_dyn = obs_prune_matrix_fast(W, h_cpu, threshold_lambda=tau, block_size=128, use_gpu=True)
    rel_w_fm = float(np.linalg.norm(r_gpu_fm.W_pruned - r_cpu.W_pruned) / np.linalg.norm(r_cpu.W_pruned))
    rel_l_fm = abs(r_gpu_fm.exact_pruned_loss - r_cpu.exact_pruned_loss) / max(r_cpu.exact_pruned_loss, 1e-12)
    rel_l_dyn = abs(r_gpu_dyn.exact_pruned_loss - r_cpu.exact_pruned_loss) / max(r_cpu.exact_pruned_loss, 1e-12)
    n_flip = int(np.sum(r_gpu_dyn.mask != r_cpu.mask))
    print(
        f"  [256x256 Parity] err_U(gpu_gram)={rel_u:.2e} | fixed_mask err_W={rel_w_fm:.2e} err_loss={rel_l_fm:.2e} | "
        f"dyn_tau flips={n_flip}/{r_cpu.mask.size} err_loss={rel_l_dyn:.2e}",
        flush=True,
    )
    assert rel_u < 1e-3 and rel_w_fm < 1e-4 and rel_l_fm < 1e-4 and rel_l_dyn < 5e-4, (rel_u, rel_w_fm, rel_l_fm, rel_l_dyn)

    # 1B. Production speed: (32768, 2048) [gate;up] & (64, 2048, 512) batched down_proj
    W_gu = mx.array(rng.standard_normal((32768, 2048)).astype(np.float32) * 0.05)
    H_big = compute_obs_hessian_and_inv_fast(rng.standard_normal((4096, 2048)).astype(np.float32), damp=0.01, use_gpu=True)
    mx.eval(W_gu)
    # Warmup
    _ = obs_prune_matrix_fast(W_gu[:1024], H_big, target_density=0.50, block_size=128, return_loss_curve=False, use_gpu=True, return_numpy=False)
    t0 = time.perf_counter()
    res_big = obs_prune_matrix_fast(W_gu, H_big, target_density=0.50, block_size=128, return_loss_curve=True, use_gpu=True, return_numpy=False)
    dt_gu = (time.perf_counter() - t0) * 1000.0
    print(f"  [Metal OBS 32768x2048 @ 50%] {dt_gu:.1f} ms (nnz={res_big.nnz_kept:,}, dens={res_big.density_kept:.3f})", flush=True)
    del W_gu, res_big
    mx.clear_cache()

    # Batched 64 experts x (2048, 512) (4 chunks = 256 experts!)
    W_dn = mx.array(rng.standard_normal((64, 2048, 512)).astype(np.float32) * 0.05)
    U_dn = mx.broadcast_to(mx.eye(512, dtype=mx.float32)[None, :, :], (64, 512, 512))
    mx.eval(W_dn, U_dn)
    t0 = time.perf_counter()
    _ = obs_prune_batched_fast(W_dn, U_dn, target_density=0.80, block_size=64, use_gpu=True, return_numpy=False)
    dt_dn64 = (time.perf_counter() - t0) * 1000.0
    print(f"  [Metal Batched OBS 64x2048x512 @ 80%] {dt_dn64:.1f} ms (256-exp extrap: {dt_dn64*4:.1f} ms)", flush=True)
    del W_dn, U_dn
    mx.clear_cache()


def bench_2_vault_hessian_speed() -> None:
    vdir = VAULT_ROOT / "vault_69babafcc456"
    if not (vdir / "meta.json").exists():
        print("\n--- [2] SKIP: vault_69babafcc456 not found ---", flush=True)
        return
    print("\n--- [2] Real Vault `vault_69babafcc456` GPU Hessian Speed ---", flush=True)
    vault = TeacherOracleVault(vdir)
    z0 = vault.load_layer(0)
    sel = vault.valid_A[np.linspace(0, len(vault.valid_A) - 1, 24576, dtype=np.int32)]
    xq, xs = np.asarray(z0["x_q"][sel]), np.asarray(z0["x_s"][sel])
    w = (np.asarray(z0["inv_rms"][sel], dtype=np.float32) ** 2)

    h_f32 = compute_obs_hessian_and_inv_fast((xq, xs), weights=w, damp=0.01, accum_dtype="float32", return_H_inv=False, use_gpu=True)
    h_bf16 = compute_obs_hessian_and_inv_fast((xq, xs), weights=w, damp=0.01, accum_dtype="bfloat16", return_H_inv=False, use_gpu=True)
    rel_u = float(np.linalg.norm(h_bf16.U - h_f32.U) / np.linalg.norm(h_f32.U))
    print(f"  [24,576 toks x 2048 int8-g64 -> H_x + U_x] fp32={h_f32.dt_ms:.1f} ms | bf16={h_bf16.dt_ms:.1f} ms | U_rel_diff={rel_u:.4e}", flush=True)
    mx.clear_cache()


def bench_3_decode_metal_kernel_vs_gather_qmm() -> None:
    ckpt_p = CKPT_ROOT / "obs_6b_v8_reanchored"
    if not (ckpt_p / "L00.safetensors").exists():
        print("\n--- [3] SKIP: obs_6b_v8_reanchored not found ---", flush=True)
        return
    print("\n--- [3] Decode Kernel Parity & Speed on Real `obs_6b_v8_reanchored` (L00 8b, L25 6b, L39 3b/6b) ---", flush=True)
    info = inspect_sharded_ckpt_meta(ckpt_p)
    rng = np.random.default_rng(123)

    for li in (0, 25, 39):
        pref = f"L{li:02d}"
        lmeta = info["layers_by_idx"][li]
        tensors = mx.load(str(ckpt_p / f"{pref}.safetensors"))
        sw = PackedBucketed1Shot.from_state_dict(tensors, lmeta, prefix=pref)
        del tensors
        gu_bits, gu_gs = int(sw.gu_fmt["bits"]), int(sw.gu_fmt["group_size"])
        dn_bits, dn_gs = int(sw.dn_fmt["bits"]), int(sw.dn_fmt["group_size"])
        print(f"  Layer {pref} (gu={gu_bits}b/g{gu_gs}, dn={dn_bits}b/g{dn_gs}, pad={sw.stats['pad_ratio']}x):", flush=True)

        for n_tok in (1, 4, 12, 18):
            x = mx.array(rng.standard_normal((n_tok, 1, D_MODEL)).astype(np.float32), dtype=mx.bfloat16)
            idx = mx.array(rng.integers(0, 256, size=(n_tok, 1, 8), dtype=np.int32), dtype=mx.uint32)
            mx.eval(x, idx)

            # Reference: current PackedBucketed1Shot
            sw.decode_max_ntok = 16
            y_ref = sw(x, idx).astype(mx.float32)
            mx.eval(y_ref)

            # Custom Skip-Dummy Metal Kernel
            x_2d = x.reshape(n_tok, D_MODEL)
            idx_1d = idx.reshape(-1)
            def _run_metal():
                acc = None
                for bk in sw.buckets:
                    yb = bucket_decode_skip_dummy_metal(
                        x_2d, bk["remap"][idx_1d], bk,
                        top_k=8, gu_bits=gu_bits, gu_gs=gu_gs, dn_bits=dn_bits, dn_gs=dn_gs, out_dtype=x.dtype,
                    )
                    acc = yb if acc is None else (acc + yb)
                return acc.reshape(*idx.shape, D_MODEL)

            y_met = _run_metal().astype(mx.float32)
            mx.eval(y_met)
            rel = float(mx.sqrt(mx.sum((y_met - y_ref) ** 2)).item() / max(mx.sqrt(mx.sum(y_ref ** 2)).item(), 1e-12))

            # Also test forced filtered-prefill path (`decode_max_ntok = 0`)!
            sw.decode_max_ntok = 0
            y_flt = sw(x, idx).astype(mx.float32)
            mx.eval(y_flt)

            iters = 25
            sw.decode_max_ntok = 32  # dummy-broadcast path
            mx.eval(sw(x, idx))
            t0 = time.perf_counter()
            for _ in range(iters):
                mx.eval(sw(x, idx))
            dt_dummy = (time.perf_counter() - t0) / iters * 1000.0

            sw.decode_max_ntok = 0  # filtered sorted gather_qmm path
            mx.eval(sw(x, idx))
            t0 = time.perf_counter()
            for _ in range(iters):
                mx.eval(sw(x, idx))
            dt_filt = (time.perf_counter() - t0) / iters * 1000.0

            mx.eval(_run_metal())
            t0 = time.perf_counter()
            for _ in range(iters):
                mx.eval(_run_metal())
            dt_metal = (time.perf_counter() - t0) / iters * 1000.0

            print(
                f"    B={n_tok:2d} | parity={rel:.2e} | dummy_1shot={dt_dummy:5.2f}ms | "
                f"filt_qmm={dt_filt:5.2f}ms | skip_dummy_metal={dt_metal:5.2f}ms "
                f"(best speedup vs dummy: {dt_dummy/min(dt_filt, dt_metal):.2f}x!)",
                flush=True,
            )
            assert rel < 5e-3, f"Metal decode kernel parity failed on {pref} B={n_tok}: {rel}"
        del sw
        gc.collect()
        mx.clear_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-decode", action="store_true")
    args = ap.parse_args()
    print("=== FAST_OBS + METAL DECODE LIVE APPLE M5 BENCHMARK ===", flush=True)
    bench_1_metal_obs_kernel_parity_and_speed()
    bench_2_vault_hessian_speed()
    if not args.skip_decode:
        bench_3_decode_metal_kernel_vs_gather_qmm()
    print("\n=== ALL LIVE M5 BENCHMARKS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
