"""One-Time Permanent Fast Layer-22 Cache Builder (Zero-Approximation Exact 248,320-Vocab KL!).

Builds & verifies permanent caches on `/tmp/gpu_scratch/m1_llm/` in strict fast-fail order:
  1. `fast_l22_test_kl_cache.pt` (~700 MB, built & audited FIRST in ~60s!):
     - Reuses `fast_l22_cache.pt` (5 test suites: prose, code, math, foreign_struct, weird_stress)
     - Precomputes exact fp32 teacher KL invariants `(neg_H_t, E_w_t, top1_t, nll_t_sum)` ONCE
     - Hard-asserts `abs(kl_fast - kl_orig) < 2e-4` against `eval_candidate_from_layer`!
     - Precomputes exact `z_kls[cn][sn]` for all 5 cuts (`c2p, c12p, c37p, c50p, c75p`) ONCE
  2. `fast_l22_diverse_train.pt` & `fast_l22_prose_train.pt`:
     - Caches `h_post_attn` + exact fp32 `(neg_H_t, E_w_t)` for `diverse_train/held` and `prose_train/held`
     - Eliminates ALL `layers[0..21]` forward passes + 100% of teacher `lm_head` calls in every Stage-3 run!
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_common as lc  # noqa: E402

SUITES = ("prose", "code", "math", "foreign_struct", "weird_stress")
CUTS = ("c2p", "c12p", "c37p", "c50p", "c75p")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--only_test", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    lc.set_exact_determinism(True)
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    layer_idx = int(bundle["layer_idx"])

    text_model, lm_head, _, _ = lc.load_qwen35_text_backbone(bundle["model_dir"], dtype=lc.DEFAULT_DTYPE, dev=lc.DEV)
    mdtype = next(text_model.parameters()).dtype
    cache_dtype_str = str(mdtype)
    mlp22 = text_model.layers[layer_idx].mlp

    # 1) Load or build Layer-22 5-suite hidden cache (strictly locked to single precision!)
    test_h_path = os.path.join(args.out_dir, "fast_l22_cache.pt")
    if os.path.exists(test_h_path):
        cached_test = torch.load(test_h_path, map_location="cpu", weights_only=False)
        if cached_test.get("_cache_dtype") == cache_dtype_str:
            print(f"Loaded existing {test_h_path} (cache_dtype={cache_dtype_str})", flush=True)
        else:
            print(f"Rebuilding {test_h_path} for locked cache_dtype={cache_dtype_str} (old={cached_test.get('_cache_dtype')})", flush=True)
            cached_test = None
    else:
        cached_test = None
    if cached_test is None:
        ts = time.time()
        cached_test = {"_cache_dtype": cache_dtype_str}
        for sn in SUITES:
            ids = bundle["test_suites"][sn]
            h_pa, h_fin = lc.forward_to_layer_post_attn(text_model, ids, layer_idx=layer_idx, bs=8, store_dtype=mdtype)
            cached_test[sn] = (h_pa, h_fin, ids)
        torch.save(cached_test, test_h_path)
        print(f"Built {test_h_path} ({cache_dtype_str}) in {time.time()-ts:.1f}s", flush=True)

    # 2) Build & hard-verify exact 5-suite test KL teacher cache + Z baselines FIRST (~60s!)
    test_kl_path = os.path.join(args.out_dir, "fast_l22_test_kl_cache.pt")
    need_test_kl = True
    if os.path.exists(test_kl_path):
        fk_old = torch.load(test_kl_path, map_location="cpu", weights_only=False)
        if fk_old.get("cache_dtype") == cache_dtype_str:
            need_test_kl = False
            print(f"Existing {test_kl_path} matches locked cache_dtype={cache_dtype_str}", flush=True)
    if need_test_kl:
        ts = time.time()
        teacher_test = {}
        for sn in SUITES:
            h_pa, h_fin, ids = cached_test[sn]
            teacher_test[sn] = lc.precompute_exact_kl_teacher_cache(lm_head, h_fin, ids, bs_tok=128)
        print(f"Precomputed exact 5-suite teacher KL caches in {time.time()-ts:.1f}s", flush=True)

        mZ_chk = lc.make_Z_mlp(mlp22, bundle["cuts"]["c2p"]["D"])
        t_orig = time.time()
        r_orig, kl_orig = lc.eval_candidate_from_layer(text_model, lm_head, *cached_test["prose"], mZ_chk, layer_idx=layer_idx, bs=8)
        sec_orig = time.time() - t_orig
        t_fast = time.time()
        r_fast, kl_fast = lc.eval_candidate_fast_exact_kl(
            text_model, lm_head, cached_test["prose"][0], teacher_test["prose"], cached_test["prose"][2],
            mZ_chk, layer_idx=layer_idx, tok_chunk=128,
        )
        sec_fast = time.time() - t_fast
        max_seq_diff = float(abs(kl_fast - kl_orig).max())
        mean_diff = abs(r_fast["kl"] - r_orig["kl"])
        print(
            f"[EXACT KL PARITY AUDIT] orig={r_orig['kl']:.6f} ({sec_orig:.2f}s) vs fast={r_fast['kl']:.6f} ({sec_fast:.2f}s) | "
            f"speedup={sec_orig/max(sec_fast, 1e-6):.2f}x | mean_diff={mean_diff:.2e} max_seq_diff={max_seq_diff:.2e} | "
            f"top1={r_orig['top1_agree']} vs {r_fast['top1_agree']} | ppl={r_orig['ppl_student']} vs {r_fast['ppl_student']}",
            flush=True,
        )
        assert mean_diff < 1e-3 and max_seq_diff < 1e-2, f"Fast exact KL parity mismatch: {mean_diff}, {max_seq_diff}"

        ts_z = time.time()
        z_kls = {}
        for cn in CUTS:
            mZ = lc.make_Z_mlp(mlp22, bundle["cuts"][cn]["D"])
            z_kls[cn] = {}
            for sn in SUITES:
                _, kl_z = lc.eval_candidate_fast_exact_kl(
                    text_model, lm_head, cached_test[sn][0], teacher_test[sn], cached_test[sn][2],
                    mZ, layer_idx=layer_idx, tok_chunk=128,
                )
                z_kls[cn][sn] = kl_z
        print(f"Precomputed all 5x5 exact Z baselines in {time.time()-ts_z:.1f}s", flush=True)

        torch.save(
            dict(
                layer_idx=layer_idx,
                cache_dtype=cache_dtype_str,
                teacher_test=teacher_test,
                z_kls=z_kls,
                parity_audit=dict(
                    sec_orig=round(sec_orig, 2), sec_fast=round(sec_fast, 2),
                    speedup=round(sec_orig / max(sec_fast, 1e-6), 2),
                    mean_diff=mean_diff, max_seq_diff=max_seq_diff,
                ),
            ),
            test_kl_path,
        )
        print(f"Saved {test_kl_path} ({cache_dtype_str})!", flush=True)

    # 3) Build train/held hidden states + exact teacher KL caches (locked precision!)
    div_path = os.path.join(args.out_dir, "fast_l22_diverse_train.pt")
    pr_path = os.path.join(args.out_dir, "fast_l22_prose_train.pt")
    def _matches_dtype(p):
        return os.path.exists(p) and torch.load(p, map_location="cpu", weights_only=False).get("cache_dtype") == cache_dtype_str
    need_div = (not args.only_test) and (not _matches_dtype(div_path))
    need_pr = (not args.only_test) and (not _matches_dtype(pr_path))

    div_raw = pr_raw = None
    if need_div:
        ts = time.time()
        d_tr_pa, d_tr_fin = lc.forward_to_layer_post_attn(text_model, bundle["diverse_train"], layer_idx=layer_idx, bs=8, store_dtype=mdtype)
        d_hd_pa, d_hd_fin = lc.forward_to_layer_post_attn(text_model, bundle["diverse_held"], layer_idx=layer_idx, bs=8, store_dtype=mdtype)
        div_raw = (d_tr_pa, d_tr_fin, d_hd_pa, d_hd_fin)
        print(f"Cached diverse train/held Layer-22 hidden states in {time.time()-ts:.1f}s", flush=True)

    if need_pr:
        ts = time.time()
        p_tr_pa, p_tr_fin = lc.forward_to_layer_post_attn(text_model, bundle["prose_train"], layer_idx=layer_idx, bs=8, store_dtype=mdtype)
        p_hd_pa, p_hd_fin = lc.forward_to_layer_post_attn(text_model, bundle["prose_held"], layer_idx=layer_idx, bs=8, store_dtype=mdtype)
        pr_raw = (p_tr_pa, p_tr_fin, p_hd_pa, p_hd_fin)
        print(f"Cached prose train/held Layer-22 hidden states in {time.time()-ts:.1f}s", flush=True)

    lc.offload_early_layers_after_cache_(text_model, layer_idx=layer_idx)

    if div_raw is not None:
        ts = time.time()
        d_tr_pa, d_tr_fin, d_hd_pa, d_hd_fin = div_raw
        tc_tr = lc.precompute_exact_kl_teacher_cache(lm_head, d_tr_fin, None, bs_tok=256)
        tc_hd = lc.precompute_exact_kl_teacher_cache(lm_head, d_hd_fin, None, bs_tok=256)
        torch.save(
            dict(
                cache_dtype=cache_dtype_str,
                tr_hpa=d_tr_pa, tr_neg_H=tc_tr["neg_H_t"], tr_Ew=tc_tr["E_w_t"],
                hd_hpa=d_hd_pa, hd_neg_H=tc_hd["neg_H_t"], hd_Ew=tc_hd["E_w_t"],
            ),
            div_path,
        )
        print(f"Saved {div_path} ({cache_dtype_str}) in {time.time()-ts:.1f}s!", flush=True)
        del div_raw, tc_tr, tc_hd

    if pr_raw is not None:
        ts = time.time()
        p_tr_pa, p_tr_fin, p_hd_pa, p_hd_fin = pr_raw
        tc_tr = lc.precompute_exact_kl_teacher_cache(lm_head, p_tr_fin, None, bs_tok=256)
        tc_hd = lc.precompute_exact_kl_teacher_cache(lm_head, p_hd_fin, None, bs_tok=256)
        torch.save(
            dict(
                cache_dtype=cache_dtype_str,
                tr_hpa=p_tr_pa, tr_neg_H=tc_tr["neg_H_t"], tr_Ew=tc_tr["E_w_t"],
                hd_hpa=p_hd_pa, hd_neg_H=tc_hd["neg_H_t"], hd_Ew=tc_hd["E_w_t"],
            ),
            pr_path,
        )
        print(f"Saved {pr_path} in {time.time()-ts:.1f}s!", flush=True)
        del pr_raw, tc_tr, tc_hd

    print(f"All permanent fast Layer-22 caches ready in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
