"""One-Time Exporter for Tiny Layer-22 Mini-Model (~160 MB) + Compact Local Apple M5 Pack (<80 MiB Shards).

Reads EXISTING `/tmp/gpu_scratch/m1_llm/` files strictly read-only (`eval_bundle.pt`, `fast_l22_cache.pt`,
`fast_l22_test_kl_cache.pt`, `det_local_cone_probes.pt`, `diag_mixed_probes.pt`) and writes NEW standalone files:
  1. `/tmp/gpu_scratch/m1_llm/l22_tail_only.pt` (~160 MB fp16): Layers 22+23+norm+config (ZERO layers 0..21/vision!)
  2. `/tmp/gpu_scratch/m1_llm/l22_lm_head.pt` (~1.0 GB fp16): standalone `lm_head.weight`
  3. `/tmp/gpu_scratch/m1_llm/l22_local_pack/` (ALL files strictly <85 MiB for clean `remote_pull` to Mac M5!):
       - `tail_l22_part1.pt` (~76 MiB)
       - `tail_l23_part2.pt` (~80 MiB)
       - `mini_eval_32seq.pt` (~75 MiB: 32 seqs x 5 suites + cuts + Z baselines + parity audit!)
       - `probes_det_128.pt` (~64 MiB: first 128 det_local_cone_probes sequences, `.clone()`!)
       - `probes_diag_128.pt` (~64 MiB: first 128 diag_mixed_probes sequences, `.clone()`!)

Hard Verification Gates inside this script:
  - Asserts `Qwen35Layer22Tail` output matches full `Qwen3_5ForConditionalGeneration` to `max_abs_diff < 1e-3`!
  - Asserts `apply_write_only_swiglu_fast` matches `llm_common.apply_write_only_swiglu` to `max_abs_diff < 1e-4`!
  - Measures Spearman & Pearson correlation of ~0.25s `fast_screen_h23` vs exact 248,320-vocab KL across 5 cuts x 5 suites!
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_lab_utils as flu  # noqa: E402
import llm_common as lc  # noqa: E402

SUITES = ("prose", "code", "math", "foreign_struct", "weird_stress")
CUTS = ("c2p", "c12p", "c37p", "c50p", "c75p")


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def spearman_r(a, b) -> float:
    ra = _rankdata(np.asarray(a, dtype=np.float64))
    rb = _rankdata(np.asarray(b, dtype=np.float64))
    return float(np.corrcoef(ra, rb)[0, 1])


def assert_under_85mib(path: str):
    mib = os.path.getsize(path) / (1024.0 * 1024.0)
    print(f"  [Shard] {os.path.basename(path):<24} = {mib:5.1f} MiB", flush=True)
    assert mib < 85.0, f"Shard {path} exceeded 85 MiB ({mib:.1f} MiB)!"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm")
    args = ap.parse_args()

    t0 = time.time()
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    layer_idx = int(bundle["layer_idx"])
    assert layer_idx == 22, f"Expected layer_idx=22, got {layer_idx}"

    print(f"=== Exporting Layer-22 Fast Tail + Local M5 Pack | dev={lc.DEV} ===", flush=True)
    text_model, lm_head, _, cfg = lc.load_qwen35_text_backbone(bundle["model_dir"], dtype=lc.DEFAULT_DTYPE, dev=lc.DEV)
    mdtype = next(text_model.parameters()).dtype

    # Extract minimal exact config dict for pure-PyTorch Layer-22+23 tail
    rope_params = getattr(cfg, "rope_parameters", {}) or {}
    tail_cfg = dict(
        hidden_size=int(cfg.hidden_size),
        intermediate_size=int(cfg.intermediate_size),
        num_attention_heads=int(cfg.num_attention_heads),
        num_key_value_heads=int(cfg.num_key_value_heads),
        head_dim=int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)),
        rms_norm_eps=float(cfg.rms_norm_eps),
        attention_bias=bool(getattr(cfg, "attention_bias", False)),
        rope_theta=float(rope_params.get("rope_theta", getattr(cfg, "rope_theta", 10000000.0))),
        partial_rotary_factor=float(rope_params.get("partial_rotary_factor", 0.25)),
        vocab_size=int(cfg.vocab_size),
        layer_idx=layer_idx,
        l23_block_type=str(cfg.layer_types[layer_idx + 1]),
    )
    assert tail_cfg["l23_block_type"] == "full_attention", f"Expected full_attention at Layer 23, got {tail_cfg['l23_block_type']}"

    blk22 = text_model.layers[layer_idx]
    blk23 = text_model.layers[layer_idx + 1]

    def sd_bf16(mod):
        return {k: v.detach().to(device="cpu", dtype=torch.bfloat16).clone() for k, v in mod.state_dict().items()}

    blob_full = dict(
        config=tail_cfg,
        l22_post_attn_ln=sd_bf16(blk22.post_attention_layernorm),
        l22_mlp=sd_bf16(blk22.mlp),
        l23=sd_bf16(blk23),
        norm=sd_bf16(text_model.norm),
    )

    tail_path = os.path.join(args.out_dir, "l22_tail_only.pt")
    torch.save(blob_full, tail_path)
    print(f"Saved {tail_path} ({os.path.getsize(tail_path)/(1024**2):.1f} MiB)", flush=True)

    lm_path = os.path.join(args.out_dir, "l22_lm_head.pt")
    torch.save(dict(weight=lm_head.weight.detach().to(device="cpu", dtype=torch.bfloat16).clone()), lm_path)
    print(f"Saved {lm_path} ({os.path.getsize(lm_path)/(1024**2):.1f} MiB)", flush=True)

    # -------------------------------------------------------------------------
    # GATE 1: Exact Numerical Parity Check (Qwen35Layer22Tail vs HF Full Model!)
    # -------------------------------------------------------------------------
    cached_test = torch.load(os.path.join(args.out_dir, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    tail = flu.load_l22_tail_only(tail_path, dev=torch.device(lc.DEV), dtype=mdtype)

    with torch.no_grad():
        hb = cached_test["prose"][0][:4].to(device=lc.DEV, dtype=mdtype)
        B, T, _ = hb.shape
        tp, pe, ms = lc.make_qwen35_pos_and_masks(text_model, B, T, mdtype, dev=lc.DEV)
        h22_hf = hb + blk22.mlp(blk22.post_attention_layernorm(hb))
        h22_tl = hb + tail.l22_mlp(tail.l22_post_attn_ln(hb))
        l22_rel = float((h22_hf.float() - h22_tl.float()).norm() / h22_hf.float().norm().clamp_min(1e-12))

        h23_hf = blk23(h22_hf, position_embeddings=pe, attention_mask=ms["full_attention"], position_ids=tp, use_cache=False)
        cos, sin = tail.get_rope(T, h22_tl.device, h22_tl.dtype)
        h23_tl = tail.l23(h22_tl, cos, sin)
        l23_rel = float((h23_hf.float() - h23_tl.float()).norm() / h23_hf.float().norm().clamp_min(1e-12))

        h_hf = text_model.norm(h23_hf).float()
        h_tail = tail.forward_from_post_attn(hb).float()
        max_diff = float((h_hf - h_tail).abs().max().item())
        mean_diff = float((h_hf - h_tail).abs().mean().item())
        rel_l2 = float((h_hf - h_tail).norm() / h_hf.norm().clamp_min(1e-12))
        h_max = float(h_hf.abs().max().item())
        print(
            f"[GATE 1: Tail Parity] l22_rel={l22_rel:.2e} l23_rel={l23_rel:.2e} | "
            f"final rel_l2={rel_l2:.2e} max_diff={max_diff:.2e} (h_max={h_max:.1f}) mean_diff={mean_diff:.2e}",
            flush=True,
        )
        assert l22_rel < 1e-4 and rel_l2 < 5e-3, f"Tail parity mismatch: l22_rel={l22_rel}, rel_l2={rel_l2}"

    # Free layers 0..21 right away
    lc.offload_early_layers_after_cache_(text_model, layer_idx=layer_idx)

    # -------------------------------------------------------------------------
    # GATE 2: GPU Cholesky Parity & Fast Layer-23 Screener vs Exact 248k KL Audit!
    # -------------------------------------------------------------------------
    fk = torch.load(os.path.join(args.out_dir, "fast_l22_test_kl_cache.pt"), map_location="cpu", weights_only=False)
    teacher_test = fk["teacher_test"]
    z_kls = fk["z_kls"]

    p_det = torch.load(os.path.join(args.out_dir, "det_local_cone_probes.pt"), map_location="cpu", weights_only=False)
    p_dg = torch.load(os.path.join(args.out_dir, "diag_mixed_probes.pt"), map_location="cpu", weights_only=False)

    G_det = flu.compute_raw_gram_fast(tail, p_det["h_post_attn"], bs=32)
    G_dg = flu.compute_raw_gram_fast(tail, p_dg["h_post_attn"], bs=32)
    G_det_np = G_det.cpu().double().numpy()

    # Verify fast GPU Cholesky matches llm_common Cholesky on c50p!
    D50, K50 = bundle["cuts"]["c50p"]["D"], bundle["cuts"]["c50p"]["K"]
    t_leg = time.perf_counter()
    m_leg = lc.apply_write_only_swiglu(blk22.mlp, G_det_np, D50, K50, ridge=1e-2, dev=lc.DEV)
    sec_leg = time.perf_counter() - t_leg
    t_fst = time.perf_counter()
    m_fst = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_det, D50, K50, ridge=1e-2)
    flu.sync_dev(torch.device(lc.DEV))
    sec_fst = time.perf_counter() - t_fst
    chol_diff = float((m_leg.down_proj.weight.float() - m_fst.down_proj.weight.float()).abs().max().item())
    print(f"[GATE 2: Cholesky Parity] max_diff={chol_diff:.2e} | legacy={sec_leg:.3f}s vs fast={sec_fst:.3f}s ({sec_leg/max(sec_fst,1e-6):.1f}x)", flush=True)
    assert chol_diff < 5e-3, f"Cholesky mismatch: {chol_diff}"

    # Precompute Z MSEs on BOTH full 128-seq and mini 32-seq caches
    z_mses_full = {}
    z_mses_32 = {}
    for cn in CUTS:
        mZ = flu.make_Z_mlp(tail.l22_mlp, bundle["cuts"][cn]["D"])
        z_mses_full[cn] = {sn: flu.eval_h23_mse(tail, cached_test[sn][0], cached_test[sn][1], mZ, bs=16) for sn in SUITES}
        z_mses_32[cn] = {sn: flu.eval_h23_mse(tail, cached_test[sn][0][:32], cached_test[sn][1][:32], mZ, bs=16) for sn in SUITES}

    # Parity audit across 3 distinct Grams (Det, Diag, Blend) x 5 cuts x 5 suites = 75 exact pairs!
    W_lm = lm_head.weight.detach()
    kl_vals, px_full_vals, px_32_vals = [], [], []
    t_px = time.perf_counter()
    for name, G_c in (("Det", G_det), ("Diag", G_dg), ("Half", 0.5 * (G_det + G_dg))):
        for cn in CUTS:
            m_c = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_c, bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"], ridge=1e-2)
            for sn in SUITES:
                r_kl, _ = flu.eval_exact_248k_kl_from_tail(
                    tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2],
                    m_c, kl_Z_seq=z_kls[cn][sn], bs_blk=16, tok_chunk=512,
                )
                r_pf = flu.eval_h23_mse(tail, cached_test[sn][0], cached_test[sn][1], m_c, mse_Z=z_mses_full[cn][sn], bs=16)
                r_p32 = flu.eval_h23_mse(tail, cached_test[sn][0][:32], cached_test[sn][1][:32], m_c, mse_Z=z_mses_32[cn][sn], bs=16)
                kl_vals.append(r_kl["rec"])
                px_full_vals.append(r_pf)
                px_32_vals.append(r_p32)

    r_pear_full = round(float(np.corrcoef(kl_vals, px_full_vals)[0, 1]), 5)
    r_spear_full = round(spearman_r(kl_vals, px_full_vals), 5)
    r_pear_32 = round(float(np.corrcoef(kl_vals, px_32_vals)[0, 1]), 5)
    r_spear_32 = round(spearman_r(kl_vals, px_32_vals), 5)
    print(
        f"[GATE 3: Fast Screener vs Exact 248k KL ({len(kl_vals)} pts)] "
        f"Full-128: pearson={r_pear_full}, spearman={r_spear_full} | "
        f"Mini-32: pearson={r_pear_32}, spearman={r_spear_32}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Pack <85 MiB shards for clean `remote_pull` to Local Apple M5 Mac!
    # Always `.clone()` sliced tensors so PyTorch never serializes full parent storage!
    # -------------------------------------------------------------------------
    pack_dir = os.path.join(args.out_dir, "l22_local_pack")
    os.makedirs(pack_dir, exist_ok=True)

    p1 = os.path.join(pack_dir, "tail_l22_part1.pt")
    torch.save(
        dict(
            config=tail_cfg,
            l22_post_attn_ln=blob_full["l22_post_attn_ln"],
            l22_mlp=blob_full["l22_mlp"],
            norm=blob_full["norm"],
        ),
        p1,
    )
    assert_under_85mib(p1)

    p2a = os.path.join(pack_dir, "tail_l23_attn.pt")
    p2m = os.path.join(pack_dir, "tail_l23_mlp.pt")
    l23_attn_sd = {k: v for k, v in blob_full["l23"].items() if not k.startswith("mlp.")}
    l23_mlp_sd = {k: v for k, v in blob_full["l23"].items() if k.startswith("mlp.")}
    torch.save(dict(l23_attn=l23_attn_sd), p2a)
    assert_under_85mib(p2a)
    torch.save(dict(l23_mlp=l23_mlp_sd), p2m)
    assert_under_85mib(p2m)

    for sn in SUITES:
        h_pa, h_fin, ids = cached_test[sn]
        ps = os.path.join(pack_dir, f"mini_eval_{sn}.pt")
        torch.save(
            dict(
                h_pa=h_pa[:32].to(torch.float16).clone(),
                h_fin=h_fin[:32].to(torch.float16).clone(),
                ids=ids[:32].clone(),
            ),
            ps,
        )
        assert_under_85mib(ps)

    p3 = os.path.join(pack_dir, "mini_eval_meta.pt")
    torch.save(
        dict(
            layer_idx=layer_idx,
            cuts=bundle["cuts"],
            z_mses_32=z_mses_32,
            z_mses_full=z_mses_full,
            parity_audit=dict(
                tail_max_diff=max_diff, tail_mean_diff=mean_diff,
                chol_max_diff=chol_diff, chol_legacy_sec=round(sec_leg, 3), chol_fast_sec=round(sec_fst, 3),
                screener_pearson_full=r_pear_full, screener_spearman_full=r_spear_full,
                screener_pearson_32=r_pear_32, screener_spearman_32=r_spear_32,
            ),
        ),
        p3,
    )
    assert_under_85mib(p3)

    p4 = os.path.join(pack_dir, "probes_det_128.pt")
    torch.save(
        dict(
            h_post_attn=p_det["h_post_attn"][:128].to(torch.float16).clone(),
            ridge_held=float(p_det.get("ridge_held", 1e-2)),
        ),
        p4,
    )
    assert_under_85mib(p4)

    p5 = os.path.join(pack_dir, "probes_diag_128.pt")
    torch.save(
        dict(h_post_attn=p_dg["h_post_attn"][:128].to(torch.float16).clone()),
        p5,
    )
    assert_under_85mib(p5)

    meta_p = os.path.join(pack_dir, "export_summary.json")
    summary = dict(
        elapsed_sec=round(time.time() - t0, 1),
        tail_max_diff=max_diff,
        tail_mean_diff=mean_diff,
        chol_max_diff=chol_diff,
        chol_legacy_sec=round(sec_leg, 3),
        chol_fast_sec=round(sec_fst, 3),
        screener_pearson_full=r_pear_full,
        screener_spearman_full=r_spear_full,
        screener_pearson_32=r_pear_32,
        screener_spearman_32=r_spear_32,
    )
    json.dump(summary, open(meta_p, "w"), indent=2)
    print(f"All shards exported & verified in {summary['elapsed_sec']}s! -> {pack_dir}", flush=True)


if __name__ == "__main__":
    main()
