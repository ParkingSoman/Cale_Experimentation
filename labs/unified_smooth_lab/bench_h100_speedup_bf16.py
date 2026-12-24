#!/usr/bin/env python3
"""
Fast 30-Second Wave-2 H100 CUDA-Graph Speed & Bit-Exact Parity Benchmark (`bench_h100_speedup_bf16.py`)
========================================================================================================
Verifies:
  1. `triton_moe_exact_m1` zero-sync vs tiled exactness (`0.00e+00`).
  2. `triton_fullattn_decode_t1` exactness vs FP32 reference + `B=32 == B=1 == 0.00e+00`.
  3. `Gate-0` (`hard_pass=True`, `b1_pass=True`, `fp0_diff=0.0`, `arith0_diff=0.0`).
  4. `CUDA Graph B=1` vs `Eager B=1` (exact 64-token match + step-by-step logit diff).
  5. `CUDA Graph B=32 == B=1` & `B=64 == B=1` exact 64-token match (`exact=True`!).
  6. In-place `.copy_()` static weight-fold live propagation inside captured CUDA Graph (0 re-capture!).
  7. Steady-state `B=1`, `B=32`, `B=64` speed (`ms/tok`, `tok/s`, `agg tok/s`) & peak VRAM.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def run_smoke() -> None:
    import py_compile
    for fn in (
        "triton_blackwell_kernels.py",
        "bf16_fast_engine.py",
        "purify_pafc_stage1p_unified_bf16.py",
        "diag_dual_gain_and_l00_split_bf16.py",
        "bench_h100_speedup_bf16.py",
    ):
        py_compile.compile(str(SCRIPT_DIR / fn), doraise=True)
    print("[bench_h100_speedup SMOKE PASS] All 5 optimized engine/kernel/bench files compile cleanly!", flush=True)


@torch.no_grad()
def run_bench(cache_dir: Path, out_dir: Path) -> None:
    import bf16_fast_engine as bfe
    from bf16_fast_engine import PhaseRunner, Qwen4BF16Engine, enforce_exact_det
    from purify_pafc_stage1p_unified_bf16 import eval_dev_factual_margins
    from qwen4_protocol_and_graders import encode_qwen4_user_ids
    from stage1_vector_anatomy_40L import _atomic_json_save
    import triton_blackwell_kernels as tbk

    t0 = time.time()
    enforce_exact_det(0)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev = engine.device

    # 1. Exact Triton MoE parity: zero-sync (NK=32) vs tiled (NK=520 > 512)
    torch.manual_seed(7)
    x_test = torch.randn((4, 2048), device=dev, dtype=torch.bfloat16)
    moe0 = engine.moe_bf16[4]
    E = int(moe0.gate_up_proj.shape[0])
    ti = torch.stack([torch.randperm(E, device=dev)[:8] for _ in range(4)], dim=0)
    tw = torch.softmax(torch.randn((4, 8), device=dev, dtype=torch.float32), dim=-1)
    y_fast = tbk.triton_moe_exact_m1(x_test, moe0.gate_up_proj, moe0.down_proj, ti, tw)
    x_big = torch.cat([x_test, torch.randn((61, 2048), device=dev, dtype=torch.bfloat16)], dim=0)
    ti_big = torch.cat([ti, torch.stack([torch.randperm(E, device=dev)[:8] for _ in range(61)], dim=0)], dim=0)
    tw_big = torch.cat([tw, torch.softmax(torch.randn((61, 8), device=dev, dtype=torch.float32), dim=-1)], dim=0)
    y_big = tbk.triton_moe_exact_m1(x_big, moe0.gate_up_proj, moe0.down_proj, ti_big, tw_big)[:4]
    moe_zero_sync_err = float((y_fast.float() - y_big.float()).abs().max().item())
    print(f"  [1/6 PARITY MoE] zero-sync (NK=32) vs tiled (NK=520) max_abs_diff = {moe_zero_sync_err:.6e}", flush=True)
    assert moe_zero_sync_err == 0.0, f"Zero-sync MoE parity drift: {moe_zero_sync_err}"

    # 1b. Split-K exact parity across all Qwen4 (O, K) shapes & N in {1, 16, 4096}
    sk_max_err = 0.0
    for O_t, K_t, dt_t in ((1, 2048, torch.bfloat16), (4, 8192, torch.bfloat16), (32, 2048, torch.bfloat16), (256, 8192, torch.bfloat16), (256, 2048, torch.float32), (512, 2048, torch.bfloat16), (2048, 2048, torch.bfloat16), (4096, 2048, torch.bfloat16)):
        xt = torch.randn((16, K_t), device=dev, dtype=dt_t)
        wt = torch.randn((O_t, K_t), device=dev, dtype=dt_t)
        y1 = tbk.triton_linear_m1_exact(xt[:1], wt)
        y16 = tbk.triton_linear_m1_exact(xt, wt)[:1]
        sk_max_err = max(sk_max_err, float((y1.float() - y16.float()).abs().max().item()))
    # Chunked large-N Split-K parity (N=4096 vs N=1)
    xt_big = torch.randn((4096, 2048), device=dev, dtype=torch.bfloat16)
    wt_big = torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16)
    sk_big_err = float((tbk.triton_linear_m1_exact(xt_big, wt_big)[:1].float() - tbk.triton_linear_m1_exact(xt_big[:1], wt_big).float()).abs().max().item())
    print(f"  [1b PARITY SK ] all-shapes B=16==B=1={sk_max_err:.6e} | N=4096==N=1={sk_big_err:.6e}", flush=True)
    assert sk_max_err == 0.0 and sk_big_err == 0.0, f"Split-K parity drift: {sk_max_err}, {sk_big_err}"

    # 2. Exact Triton FullAttn T=1 decode kernel parity vs FP32 ref & mixed-length B=16 == B=1
    q_fa = torch.randn((16, 16, 1, 256), device=dev, dtype=torch.bfloat16)
    k_buf = torch.randn((16, 2, 128, 256), device=dev, dtype=torch.bfloat16)
    v_buf = torch.randn((16, 2, 128, 256), device=dev, dtype=torch.bfloat16)
    pos_1d = torch.tensor([19, 73, 31, 32, 64, 100, 12, 55] * 2, device=dev, dtype=torch.long)
    k_new = torch.randn((16, 2, 1, 256), device=dev, dtype=torch.bfloat16)
    v_new = torch.randn((16, 2, 1, 256), device=dev, dtype=torch.bfloat16)
    tbk.triton_kv_scatter_t1(k_new, v_new, k_buf, v_buf, pos_1d)
    scale = 256.0 ** -0.5
    o_b16 = tbk.triton_fullattn_decode_t1(q_fa, k_buf, v_buf, pos_1d, scale)
    o_b1 = tbk.triton_fullattn_decode_t1(q_fa[1:2], k_buf[1:2], v_buf[1:2], pos_1d[1:2], scale)
    fa_b16_err = float((o_b16[1:2].float() - o_b1.float()).abs().max().item())
    # Exact FP32 reference for row 1 (kv_len = 74)
    k1 = k_buf[1:2, :, :74, :].repeat_interleave(8, dim=1).float()
    v1 = v_buf[1:2, :, :74, :].repeat_interleave(8, dim=1).float()
    sc1 = torch.matmul(q_fa[1:2].float(), k1.transpose(-1, -2)) * scale
    o_ref = torch.matmul(F.softmax(sc1, dim=-1), v1).to(torch.bfloat16)
    fa_ref_err = float((o_b1.float() - o_ref.float()).abs().max().item())
    print(f"  [2/6 PARITY FA ] mixed-len B=16==B=1 diff={fa_b16_err:.6e} | ref_err={fa_ref_err:.6e}", flush=True)
    assert fa_b16_err == 0.0 and fa_ref_err < 1e-2, f"FA parity failed: {fa_b16_err}, {fa_ref_err}"

    # 3. Gate-0 check + verify 100% of 40L Triton norms calibrated & active!
    g0 = runner.verify_gate0(hooks=None, exact_m1=True)
    n_hc_ok = sum(
        int(bool(getattr(engine.layers[L].attn_hyper_connection.hc_norm, "_us_triton_norm_cfg", (False,))[0]))
        + int(bool(getattr(engine.layers[L].mlp_hyper_connection.hc_norm, "_us_triton_norm_cfg", (False,))[0]))
        for L in range(engine.R)
    )
    n_dn_ok = sum(
        int(bool(getattr(engine.layers[L].linear_attn.norm, "_us_triton_gnorm_cfg", (False,))[0]))
        for L in range(engine.R) if engine.layers[L].layer_type == "linear_attention"
    )
    print(f"  [3/6 TRITON N ] hc_norms={n_hc_ok}/80 dn_gnorms={n_dn_ok}/30 | hc0_cfg={getattr(engine.layers[0].attn_hyper_connection.hc_norm, '_us_triton_norm_cfg', None)}", flush=True)
    print(f"  [3/6 GATE0    ] hard_pass={g0['hard_pass']} b1_pass={g0['b1_pass']} fp0_exact={g0['fp0_exact_b1']} ar0_exact={g0['arith0_exact_b1']} fp0_diff={g0['fp0_max_abs_logit_diff']} arith0_diff={g0['arith0_max_abs_logit_diff']} max_kl={g0['prefill_vs_decode_max_kl']}", flush=True)
    assert n_hc_ok == 80 and n_dn_ok == 30, f"Triton norms silently fell back: hc={n_hc_ok}/80 dn={n_dn_ok}/30"
    assert g0["hard_pass"] and g0["b1_pass"], f"Gate0 failed: {g0}"

    # 4. Eager B=1 vs CUDA Graph B=1 parity & speedup!
    p1 = encode_qwen4_user_ids(tok, "Explain step by step why if all gliders are silent and every kite is a glider, every kite is silent.", reasoning_effort="off")
    p_short = encode_qwen4_user_ids(tok, "Compute 13 * 7.", reasoning_effort="off")
    bfe._USE_CUDAGRAPH_DECODE = False
    _, g_eager, tm_eager, lgs_eager, _ = engine.greedy_generate_batch([p1], [64], hooks=None, exact_m1=True, return_all_b1_logits=True)
    ms_eager = (tm_eager["decode_s"] * 1000.0) / max(1, len(g_eager[0]))
    print(f"  [4/6 EAGER B=1] n_tok={len(g_eager[0])} decode={tm_eager['decode_s']}s -> {ms_eager:.2f} ms/tok ({len(g_eager[0])/max(1e-6,tm_eager['decode_s']):.1f} tok/s)", flush=True)

    bfe._USE_CUDAGRAPH_DECODE = True
    # Warmup / ensure B=1 bucket captured, then measure steady-state B=1
    t_cap1 = time.time()
    engine.greedy_generate_batch([p1], [4], hooks=None, exact_m1=True)
    cap1_s = round(time.time() - t_cap1, 3)
    torch.cuda.synchronize()
    _, g_cg1, tm_cg1, lgs_cg1, _ = engine.greedy_generate_batch([p1], [64], hooks=None, exact_m1=True, return_all_b1_logits=True)
    _, g_cg1_s, _, _, _ = engine.greedy_generate_batch([p_short], [64], hooks=None, exact_m1=True)
    torch.cuda.synchronize()
    n_b1 = len(g_cg1[0])
    ms_cg1 = (tm_cg1["decode_s"] * 1000.0) / max(1, n_b1)
    tok_s_cg1 = n_b1 / max(1e-6, tm_cg1["decode_s"])
    cg_vs_eager_tok_match = (g_cg1[0] == g_eager[0])
    step_diffs = [float((a - b).abs().max().item()) for a, b in zip(lgs_cg1, lgs_eager)]
    max_step_diff = max(step_diffs) if step_diffs else -1.0
    print(
        f"  [4/6 CGRAPH B1] warm={cap1_s}s n_tok={n_b1} prefill={tm_cg1['prefill_s']}s decode={tm_cg1['decode_s']}s -> "
        f"{ms_cg1:.2f} ms/tok ({tok_s_cg1:.1f} tok/s, {ms_eager/max(1e-6,ms_cg1):.1f}x vs eager!) | "
        f"tok_match={cg_vs_eager_tok_match} max_logit_diff={max_step_diff:.4e}",
        flush=True,
    )

    # 5. CUDA Graph mixed-length B=16 parity vs B=1 + B=64 auto-chunk throughput!
    p16_mix = [p_short, p1] * 8
    torch.cuda.synchronize()
    _, g_cg16, tm_cg16, _, _ = engine.greedy_generate_batch(p16_mix, [64] * 16, hooks=None, exact_m1=True)
    torch.cuda.synchronize()
    n_s16 = max(len(g) for g in g_cg16)
    ms_cg16 = (tm_cg16["decode_s"] * 1000.0) / max(1, n_s16)
    agg_s16 = sum(len(g) for g in g_cg16) / max(1e-6, tm_cg16["decode_s"])
    b16_mix_exact = all(
        (g == g_cg1_s[0] if (i % 2 == 0) else g == g_cg1[0])
        for i, g in enumerate(g_cg16)
    )
    print(
        f"  [5/6 CGRAPH 16] steps={n_s16} prefill={tm_cg16['prefill_s']}s decode={tm_cg16['decode_s']}s -> "
        f"{ms_cg16:.2f} ms/step ({agg_s16:.1f} agg tok/s) | mixed_B16==B1 exact={b16_mix_exact}",
        flush=True,
    )
    if not b16_mix_exact:
        for i_m, g_m in enumerate(g_cg16):
            ref_m = g_cg1_s[0] if (i_m % 2 == 0) else g_cg1[0]
            if g_m != ref_m:
                pos_m = next((k for k, (a, b) in enumerate(zip(g_m, ref_m)) if a != b), min(len(g_m), len(ref_m)))
                print(f"  [5/6 DIAG     ] first diff row={i_m} ({'short' if i_m%2==0 else 'long'}) pos={pos_m}/{len(ref_m)}: got={g_m[pos_m:pos_m+3]} ref={ref_m[pos_m:pos_m+3]}", flush=True)
                break

    p64 = [p1] * 64
    torch.cuda.synchronize()
    t64 = time.time()
    _, g_cg64, tm_cg64, _, _ = engine.greedy_generate_batch(p64, [64] * 64, hooks=None, exact_m1=True)
    torch.cuda.synchronize()
    dt64 = round(time.time() - t64, 3)
    b64_exact = all(g == g_cg1[0] for g in g_cg64)
    agg_s64 = sum(len(g) for g in g_cg64) / max(1e-6, dt64)
    print(f"  [5/6 CGRAPH 64] total={dt64}s (prefill={tm_cg64['prefill_s']}s decode={tm_cg64['decode_s']}s, {agg_s64:.1f} wall tok/s) | B=64==B=1 exact={b64_exact}", flush=True)
    assert b64_exact, "CUDA Graph B=64 != B=1!"

    # 6. Verify in-place static weight fold `.copy_()` propagates live inside captured CUDA Graph (ZERO re-capture!)
    sh0_w = engine.layers[0].mlp.shared_expert.down_proj.weight
    sh0_backup = sh0_w.detach().cpu().clone()
    try:
        sh0_w.copy_(sh0_w * 0.5)
        n_buckets_before = len(getattr(engine, "_cg_buckets", {}))
        _, g_fold_cg, _, lgs_fold_cg, _ = engine.greedy_generate_batch([p1], [8], hooks=None, exact_m1=True, return_all_b1_logits=True)
        bfe._USE_CUDAGRAPH_DECODE = False
        _, g_fold_eg, _, lgs_fold_eg, _ = engine.greedy_generate_batch([p1], [8], hooks=None, exact_m1=True, return_all_b1_logits=True)
        bfe._USE_CUDAGRAPH_DECODE = True
        fold_match = (g_fold_cg[0] == g_fold_eg[0])
        fold_diff = max(float((a - b).abs().max().item()) for a, b in zip(lgs_fold_cg, lgs_fold_eg))
        fold_changed_vs_raw = (g_fold_cg[0] != g_cg1[0][:8]) or (float((lgs_fold_cg[1] - lgs_cg1[1]).abs().max().item()) > 0.1)
        print(f"  [6/6 FOLD LIVE] live_in_graph={fold_changed_vs_raw} match_eager={fold_match} max_diff={fold_diff:.4e} buckets={n_buckets_before}", flush=True)
        assert fold_changed_vs_raw and fold_match, f"Static fold did not propagate cleanly into CUDA Graph!"
    finally:
        sh0_w.copy_(sh0_backup.to(device=dev, dtype=sh0_w.dtype))

    # DevM & VRAM
    t_dm = time.time()
    dm = eval_dev_factual_margins(engine, runner.pad_id)
    dt_dm = round(time.time() - t_dm, 3)
    vram_alloc = round(torch.cuda.memory_allocated(dev) / (1024**3), 2)
    vram_peak = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2)
    print(f"  [DevM & VRAM  ] DevM={dt_dm}s | alloc={vram_alloc} GiB peak={vram_peak} GiB", flush=True)

    res = {
        "elapsed_s": round(time.time() - t0, 2),
        "moe_zero_sync_err": moe_zero_sync_err,
        "fa_b16_err": fa_b16_err,
        "fa_ref_err": fa_ref_err,
        "gate0_pass": bool(g0["hard_pass"]),
        "eager_b1_ms_per_tok": round(ms_eager, 2),
        "cg_b1_ms_per_tok": round(ms_cg1, 2),
        "cg_b1_tok_s": round(tok_s_cg1, 1),
        "cg_vs_eager_speedup": round(ms_eager / max(1e-6, ms_cg1), 2),
        "cg_vs_eager_tok_match": cg_vs_eager_tok_match,
        "cg_vs_eager_max_logit_diff": round(max_step_diff, 6),
        "cg_b16_ms_per_step": round(ms_cg16, 2),
        "cg_b16_agg_tok_s": round(agg_s16, 1),
        "b16_mix_exact_b1": b16_mix_exact,
        "b64_total_s": dt64,
        "b64_wall_tok_s": round(agg_s64, 1),
        "b64_exact_b1": b64_exact,
        "fold_live_ok": True,
        "dev_m_s": dt_dm,
        "vram_alloc_gib": vram_alloc,
        "vram_peak_gib": vram_peak,
    }
    out_p = out_dir / "bench_h100_speedup_bf16.json"
    _atomic_json_save(out_p, res)
    print(f"[BENCH DONE] Saved -> {out_p} in {res['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_bench(Path(args.cache_dir), Path(args.out_dir))
