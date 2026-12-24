"""Bonus Scaling Check: Does scaling Zero-Text Deterministic Self-Rollouts from N=512 -> 1,024 -> 2,048
(`65,536 -> 262,144` tokens, ~43 tokens/neuron across 6,144 SwiGLU neurons!) close the remaining gap to
4-domain real text (`Diag_MixedText`) on Qwen3.5-2B Layer 22?

100% zero random seed (`run1 == run2 == 0.0`), zero external text, reuses the exact first 512 sequences
already saved in `det_local_cone_probes.pt` and extends deterministically from `start_seq=512..2047`!
Grades `W0_WriteOnly` and `Unified_1Hop_L22Only` across `c2p, c37p, c75p` x all 5 test suites.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_common as lc  # noqa: E402
from exp1b_frontdoor_det_wiring import (  # noqa: E402
    make_det_self_rollout,
    summarize_suite_scores,
    usable_vocab_ids,
)
from exp2_unified_solver import solve_unified_swiglu_lbfgs_gpu  # noqa: E402

SUITES = ("prose", "code", "math", "foreign_struct", "weird_stress")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--probes", default="/tmp/gpu_scratch/m1_llm/det_local_cone_probes.pt")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--n_target", type=int, default=2048)
    ap.add_argument("--max_iter", type=int, default=35)
    args = ap.parse_args()

    t0 = time.time()
    lc.set_exact_determinism(True)
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    p_old = torch.load(args.probes, map_location="cpu", weights_only=False)
    layer_idx = int(bundle["layer_idx"])
    seq_len = int(bundle["seq_len"])
    ridge = float(p_old["ridge_held"])

    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(bundle["model_dir"], dtype=lc.DEFAULT_DTYPE, dev=lc.DEV)
    mdtype = next(text_model.parameters()).dtype
    M = int(cfg.intermediate_size)
    mlp22 = text_model.layers[layer_idx].mlp
    v_ids = usable_vocab_ids(cfg, tok)
    small_vram = torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 14.0)
    bs_fwd = 4 if small_vram else 16
    bs_lbfgs = 8 if small_vram else 32

    h_list = [p_old["h_post_attn"]]
    n_have = len(p_old["h_post_attn"])
    print(f"=== Bonus Rollout Scaling: {n_have} -> {args.n_target} zero-text deterministic rollouts ===", flush=True)

    # Extend in 512-sequence chunks cleanly
    while n_have < args.n_target:
        chunk = min(512, args.n_target - n_have)
        ts = time.time()
        toks_new = make_det_self_rollout(text_model, lm_head, v_ids, chunk, seq_len, start_seq=n_have, bs=8 if small_vram else 32)
        h_new, _ = lc.forward_to_layer_post_attn(text_model, toks_new, layer_idx=layer_idx, bs=bs_fwd)
        h_list.append(h_new)
        n_have += chunk
        print(f"  Generated + forwarded up to N={n_have} ({n_have*seq_len:,} tok) in {time.time()-ts:.1f}s", flush=True)

    h_all = torch.cat(h_list, dim=0)
    del h_list
    torch.save(dict(h_post_attn=h_all, layer_idx=layer_idx, seq_len=seq_len, ridge_held=ridge, source=f"Det_SelfRollout_N{len(h_all)}"),
               os.path.join(args.out_dir, f"det_rollout_N{len(h_all)}_probes.pt"))

    # Cache 5 test suites once, then offload early layers 0..21!
    cached_test = {}
    for sn in SUITES:
        ids = bundle["test_suites"][sn]
        h_pa, h_fin = lc.forward_to_layer_post_attn(text_model, ids, layer_idx=layer_idx, bs=bs_fwd)
        cached_test[sn] = (h_pa, h_fin, ids)
    lc.offload_early_layers_after_cache_(text_model, layer_idx=layer_idx)

    cuts = ["c2p", "c37p", "c75p"]
    z_kls = {}
    for cn in cuts:
        mZ = lc.make_Z_mlp(mlp22, bundle["cuts"][cn]["D"])
        z_kls[cn] = {sn: lc.eval_candidate_from_layer(text_model, lm_head, *cached_test[sn], mZ, layer_idx=layer_idx, bs=8)[1] for sn in SUITES}

    def grade(cn, m_cand):
        assert lc.verify_deleted_zero_mlp(m_cand, bundle["cuts"][cn]["D"]) == 0.0
        row = {sn: lc.eval_candidate_from_layer(text_model, lm_head, *cached_test[sn], m_cand, layer_idx=layer_idx, kl_Z_seq=z_kls[cn][sn], bs=8)[0]["rec"] for sn in SUITES}
        return summarize_suite_scores(row)

    out = dict(model_id=bundle["model_id"], layer_idx=layer_idx, ckpts={})
    R_prev = None
    for n_ck in (512, 1024, 2048):
        if n_ck > len(h_all):
            continue
        acc = lc.StreamingSwiGLUGram(M=M, dev=lc.DEV)
        with torch.no_grad():
            blk = text_model.layers[layer_idx]
            for i in range(0, n_ck, 16):
                hb = h_all[i:i + 16].to(device=lc.DEV, dtype=mdtype)
                u = blk.post_attention_layernorm(hb)
                acc.update(mlp22.act_fn(mlp22.gate_proj(u)) * mlp22.up_proj(u))
        G_n, R_n, inf_n = acc.finalize()
        conv = lc.compare_pair_matrices(R_prev, R_n) if R_prev is not None else None
        R_prev = R_n
        row_ck = dict(n_tokens=n_ck * seq_len, info=inf_n, vs_prev=conv, cuts={})
        for cn in cuts:
            D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
            m_w0 = lc.apply_write_only_swiglu(mlp22, G_n, D, K, ridge=ridge, dev=lc.DEV)
            sc_w0 = grade(cn, m_w0)
            if small_vram:
                lm_head.to("cpu"); torch.cuda.empty_cache()
            try:
                m_1h, _, inf_1h = solve_unified_swiglu_lbfgs_gpu(
                    text_model, m_w0, h_all[:n_ck], D, K, layer_idx=layer_idx,
                    mode="post_L1_l22only", max_iter=args.max_iter, bs=bs_lbfgs,
                )
            finally:
                if small_vram:
                    lm_head.to(lc.DEV)
            sc_1h = grade(cn, m_1h)
            row_ck["cuts"][cn] = dict(W0=sc_w0, Unified_1Hop_L22Only=sc_1h, meta=inf_1h)
            print(
                f"  [N={n_ck:4d} {cn:<4}] W0 A4={sc_w0['avg_all4']*100:5.2f}% A5={sc_w0['avg_all5']*100:5.2f}% | "
                f"1Hop Pr={sc_1h['prose']*100:5.2f} Co={sc_1h['code']*100:5.2f} Ma={sc_1h['math']*100:5.2f} "
                f"Fo={sc_1h['foreign_struct']*100:5.2f} Wr={sc_1h['weird_stress']*100:5.2f} | A4={sc_1h['avg_all4']*100:5.2f} A5={sc_1h['avg_all5']*100:5.2f}",
                flush=True,
            )
            del m_w0, m_1h
            torch.cuda.empty_cache()
        out["ckpts"][str(n_ck)] = row_ck

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = os.path.join(args.out_dir, "exp1c_rollout_scaling.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"Saved {out_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
