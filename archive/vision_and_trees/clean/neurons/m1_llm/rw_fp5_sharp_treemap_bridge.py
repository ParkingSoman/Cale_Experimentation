#!/usr/bin/env python3
"""
Phase 5 Bridge: Plug our Zero-Constant Tree-Map-Balanced Read+Write Law & Pure 2-Step
Coupled Direct Formula (`rw_fp4`) directly onto the upgraded `80.6%`-Sharp Non-Looping
Zero-Text Tree Map (`math_treemap_phase3`) across `c2p`, `c37p`, `c75p`!

Two cleanly separated stages (100% isolated under `rw_fp5_*` filenames):
  Stage 1 (`--build_cache`):
    - Generates `N=16,384` Half-A/Half-B paired sharp non-looping trajectories (`seq_len=24`,
      `393,216` zero-text tokens) using `math_treemap_phase3_certify.py`'s exact
      `build_paired_dictionary_seeds` (all `6,144 x 2 = 12,288` pure-weight trigger keys
      + `4,096` matched vocabulary pairs) and `0.0`-deterministic Weyl sampling
      (`temps=(0.45, 0.60, 0.75, 0.90)`, `top_p=0.88`, `top_k=96`, `repeat_pen=1.5`).
    - Verifies bit-for-bit `0.0` determinism on a 32-sequence double-run.
    - Records full sequence `h_post_attn` `(16384, 24, 2048)` bf16 (`~1.6 GB`), exact
      Half-A/Half-B sibling Gram matrices `G_flat_A`, `G_flat_B`, `G_flat_full`, and
      per-position open-word clarity (`top16_mass`, `top32_mass`).
    - Saves to `/tmp/gpu_scratch/m1_llm/rw_fp5_sharp24_hpa.pt`.

  Stage 2 (`--cut c2p|c37p|c75p`):
    - Loads `/tmp/gpu_scratch/m1_llm/rw_fp5_sharp24_hpa.pt` (ZERO external text!).
    - Runs our exact zero-constant laws with full coupled 1-hop Rung-23 attention + MLP + skip:
        1) `W0_Flat_Sharp24` (and `W0_Flat_P3Gram` from `math_treemap_p3_certified_gram.pt`)
        2) `NatWhitened_WO25_Sharp24` (Write-Only, 0 takeovers)
        3) `NatWhitened_UpW25_Sharp24` (Linear Message Door + Writing, Latch 100% frozen!)
        4) `NatWhitened_RW25_Sharp24` + Split-Half (`HalfA` vs `HalfB` -> exact creep, RAW cos,
           Per-Neuron Spearman, and LIVE signal split-half agreement!)
        5) `ExactGN_RW_Sharp24` (Pure 2-step `step=1.00` coupled direct formula, ZERO L-BFGS!)
    - Grades every method on exact locked-bf16 248,320-word 5-suite recovery, job faithfulness +
      takeovers, AND direct weight / per-neuron / live-signal / word-for-word parity against
      400-step `Train_RW_Div262k` (`rw_fp1`)!

Usage:
  Local smoke test (CPU, ~15s):
    python3 research/clean/neurons/m1_llm/rw_fp5_sharp_treemap_bridge.py --smoke --device cpu
  Cluster Stage 1 (build sharp 16384x24 zero-text cache, ~3 min on 1 GPU):
    python3 rw_fp5_sharp_treemap_bridge.py --build_cache
  Cluster Stage 2 (parallel per cut across 3 GPUs):
    python3 rw_fp5_sharp_treemap_bridge.py --cut c75p --out_json /tmp/gpu_scratch/m1_llm/rw_fp5_sharp24_c75p.json
"""
import argparse
import copy
import gc
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import fast_lab_utils as flu
import exp2b_wordpicker_autopsy as wp
import exp2f_zero_constant_wiener as e2f
import rw_fp1_apples_to_apples as fp1
import rw_fp_direct_weight_microscope as mic
import rw_fp4_exact_law_verify as fp4

SUITES = ("prose", "code", "math", "foreign_struct", "weird_stress")


def set_exact_det():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def stream_build_sharp24_cache(
    text_model,
    lm_head,
    seeds_all: np.ndarray,
    half_is_A: np.ndarray,
    seq_len: int = 24,
    temps=(0.45, 0.60, 0.75, 0.90),
    top_p: float = 0.88,
    top_k: int = 96,
    repeat_pen: float = 1.5,
    bs: int = 256,
    dev: torch.device = torch.device("cuda"),
) -> Dict:
    """Single-pass 0.0-deterministic sharp non-looping Weyl generator recording full (N, T, d) h_post_attn."""
    t0 = time.perf_counter()
    N = len(seeds_all)
    l22_mlp = text_model.layers[22].mlp
    l22_post_ln = text_model.layers[22].post_attention_layernorm
    M = l22_mlp.gate_proj.out_features
    d = l22_mlp.gate_proj.in_features
    prime_fracs = flu._prime_sqrt_fracs(256)

    h_pa_out = torch.empty((N, seq_len, d), dtype=torch.bfloat16, device="cpu")
    G_A = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_B = torch.zeros((M, M), dtype=torch.float64, device=dev)
    nA, nB = 0, 0

    # Track per-step clarity (all steps vs step>=1 vs mature step>=8)
    p16_step = np.zeros(seq_len, dtype=np.float64)
    p32_step = np.zeros(seq_len, dtype=np.float64)
    cnt_step = np.zeros(seq_len, dtype=np.int64)

    hook_buf = {}
    def hk_l22_pa(_m, inp):
        hook_buf["h22_pa"] = inp[0][:, -1, :]
    def hk_l22_u(_m, inp):
        hook_buf["u22"] = inp[0][:, -1, :]

    h0 = l22_post_ln.register_forward_pre_hook(hk_l22_pa)
    h1 = l22_mlp.register_forward_pre_hook(hk_l22_u)

    try:
        for st in range(0, N, bs):
            cur = min(bs, N - st)
            is_A = torch.from_numpy(half_is_A[st:st + cur]).to(device=dev, dtype=torch.bool)
            tau_vec = torch.as_tensor(
                [temps[(st + b) % len(temps)] for b in range(cur)],
                device=dev, dtype=torch.float32,
            ).unsqueeze(1)

            cur_in = torch.from_numpy(seeds_all[st:st + cur]).to(device=dev, dtype=torch.long).unsqueeze(1)
            prev_tok = cur_in[:, 0].clone()
            prev2_tok = prev_tok.clone()
            h_batch = torch.empty((cur, seq_len, d), dtype=torch.bfloat16, device=dev)

            pkv = None
            for step in range(seq_len):
                out = text_model(input_ids=cur_in, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                h_last = out.last_hidden_state[:, -1, :]
                logits = lm_head(h_last).float()

                h_batch[:, step, :] = hook_buf["h22_pa"].to(torch.bfloat16)

                topv_c, _ = torch.topk(logits, k=32, dim=-1, sorted=True)
                lse_c = torch.logsumexp(logits, dim=-1, keepdim=True)
                pt_c = (topv_c - lse_c).exp()
                p16_step[step] += float(pt_c[:, :16].sum().item())
                p32_step[step] += float(pt_c.sum().item())
                cnt_step[step] += cur

                u22 = hook_buf["u22"]
                a22 = (F.silu(l22_mlp.gate_proj(u22)) * l22_mlp.up_proj(u22)).float()
                aA = a22[is_A]
                aB = a22[~is_A]
                if len(aA) > 0:
                    G_A.add_((aA.T @ aA).double()); nA += len(aA)
                if len(aB) > 0:
                    G_B.add_((aB.T @ aB).double()); nB += len(aB)

                if step < seq_len - 1:
                    if repeat_pen > 0.0:
                        b_ar = torch.arange(cur, device=dev)
                        logits[b_ar, prev_tok] -= repeat_pen
                        logits[b_ar, prev2_tok] -= (0.5 * repeat_pen)
                    top_vals_raw, top_idx_raw = torch.topk(logits, k=top_k, dim=-1, sorted=True)
                    probs = F.softmax(top_vals_raw / tau_vec, dim=-1)
                    cdf = torch.cumsum(probs, dim=-1)
                    keep = (cdf - probs) < top_p
                    keep[:, 0] = True
                    probs_p = torch.where(keep, probs, torch.zeros_like(probs))
                    probs_p = probs_p / probs_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    cdf_p = torch.cumsum(probs_p, dim=-1)

                    g_idx = np.arange(st, st + cur, dtype=np.int64)
                    alphas = np.asarray([prime_fracs[int(g) % len(prime_fracs)] for g in g_idx], dtype=np.float64)
                    u_raw = np.modf(((g_idx * seq_len + step + 1) * alphas + 0.314159265))[0]
                    u_t = torch.from_numpy(np.clip(u_raw, 1e-6, 1.0 - 1e-6).astype(np.float32)).to(dev).unsqueeze(1)
                    pick_pos = (cdf_p < u_t).sum(dim=-1).clamp_max(top_k - 1)
                    nxt = top_idx_raw[torch.arange(cur, device=dev), pick_pos]
                    prev2_tok = prev_tok
                    prev_tok = nxt
                    cur_in = nxt.unsqueeze(1)
                    del top_vals_raw, top_idx_raw
                del logits
            h_pa_out[st:st + cur] = h_batch.cpu()
            del pkv, h_batch
            if (st // bs) % 16 == 0 or (st + cur) == N:
                el = time.perf_counter() - t0
                p16_all = float(p16_step.sum() / max(cnt_step.sum(), 1))
                p16_m = float(p16_step[8:].sum() / max(cnt_step[8:].sum(), 1))
                print(f"    [sharp24 stream {st+cur:5d}/{N}] top16_all={p16_all:.4f} top16_step8+={p16_m:.4f} ({el:.1f}s)", flush=True)
    finally:
        h0.remove(); h1.remove()

    GA_n = (0.5 * (G_A + G_A.T) / max(nA, 1)).float().cpu()
    GB_n = (0.5 * (G_B + G_B.T) / max(nB, 1)).float().cpu()
    GF_n = 0.5 * (GA_n + GB_n)

    p16_by_step = [round(float(p16_step[s] / max(cnt_step[s], 1)), 4) for s in range(seq_len)]
    stats = dict(
        n_seq=N, seq_len=seq_len, n_tok_A=nA, n_tok_B=nB,
        top16_all=round(float(p16_step.sum() / max(cnt_step.sum(), 1)), 4),
        top32_all=round(float(p32_step.sum() / max(cnt_step.sum(), 1)), 4),
        top16_step1p=round(float(p16_step[1:].sum() / max(cnt_step[1:].sum(), 1)), 4),
        top16_step8p=round(float(p16_step[8:].sum() / max(cnt_step[8:].sum(), 1)), 4),
        top32_step8p=round(float(p32_step[8:].sum() / max(cnt_step[8:].sum(), 1)), 4),
        top16_by_step=p16_by_step,
        sec=round(time.perf_counter() - t0, 2),
    )
    return dict(
        h_post_attn=h_pa_out,
        is_half_A=torch.from_numpy(half_is_A.astype(bool)),
        G_flat_A=GA_n,
        G_flat_B=GB_n,
        G_flat_full=GF_n,
        stats=stats,
    )


def run_build_cache(args):
    import llm_common as lc
    import exp1b_frontdoor_det_wiring as e1b
    import math_treemap_phase2_atpg_cone as p2
    import math_treemap_phase3_certify as p3

    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[rw_fp5 BUILD CACHE] n_seq={args.n_seq} seq_len={args.seq_len} dev={dev} dtype={mdtype}", flush=True)

    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    W_lm = lm_head.weight.detach()
    v_ids = e1b.usable_vocab_ids(cfg, tok)
    g_fin = 1.0 + text_model.norm.weight.detach().float()

    seeds, halves = p3.build_paired_dictionary_seeds(
        text_model.embed_tokens.weight.detach(), text_model.layers[22].mlp, g_fin, W_lm, v_ids, n_total=args.n_seq,
    )
    print(f"  Built {len(seeds)} paired dictionary seeds (HalfA={int(halves.sum())}, HalfB={int((~halves).sum())})", flush=True)

    # Bit-for-bit determinism check on 32 sequences
    c1 = stream_build_sharp24_cache(text_model, lm_head, seeds[:32], halves[:32], seq_len=args.seq_len, bs=32, dev=dev)
    c2 = stream_build_sharp24_cache(text_model, lm_head, seeds[:32], halves[:32], seq_len=args.seq_len, bs=32, dev=dev)
    det_h = float((c1["h_post_attn"].float() - c2["h_post_attn"].float()).abs().max().item())
    det_g = float((c1["G_flat_full"] - c2["G_flat_full"]).abs().max().item())
    print(f"  [Determinism Check] max_diff_hpa={det_h:.2e} max_diff_G={det_g:.2e}", flush=True)
    assert det_h == 0.0 and det_g == 0.0, f"Non-deterministic stream: h={det_h} G={det_g}"
    del c1, c2

    pack = stream_build_sharp24_cache(text_model, lm_head, seeds, halves, seq_len=args.seq_len, bs=args.bs_gen, dev=dev)
    aud, _ = p2.draconian_audit_f64(pack["G_flat_A"].to(dev), pack["G_flat_B"].to(dev))
    pack["sibling_cert"] = aud
    pack["det_diff"] = dict(hpa=det_h, G=det_g)
    print(f"  [Sharp24 Sibling Cert] off_corr={aud['global_offdiag_corr']:.6f} flips05={aud['sign_flips_gt05']} "
          f"flips15={aud['sign_flips_gt15']} min_row={aud['row_corr_min']:.4f} med={aud['row_corr_med']:.4f} "
          f"ge99={aud['n_neurons_ge_099']}/6144 | top16_all={pack['stats']['top16_all']} top16_step8+={pack['stats']['top16_step8p']}", flush=True)

    os.makedirs(os.path.dirname(args.cache_path), exist_ok=True)
    tmp = args.cache_path + ".tmp"
    torch.save(pack, tmp)
    os.replace(tmp, args.cache_path)
    meta_json = args.cache_path.replace(".pt", "_meta.json")
    flu.save_json_atomic(meta_json, dict(stats=pack["stats"], sibling_cert=aud, det_diff=pack["det_diff"]))
    print(f"[rw_fp5 CACHE SAVED] -> {args.cache_path} ({os.path.getsize(args.cache_path)/1e9:.2f} GB)", flush=True)


def run_cut_bridge(args):
    set_exact_det()
    t0 = time.time()
    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    base = args.data_dir
    cn = args.cut
    ckpt_dir = os.path.join(base, "rw_fp_ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"[rw_fp5 SHARP24 BRIDGE] cut={cn} dev={dev} dtype={mdtype}", flush=True)

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
    eval_hpa_sub = {sn: cached_test[sn][0][:32] for sn in SUITES}

    teacher_test, z_kls, id_kls = {}, {}, {}
    m_Z = flu.make_Z_mlp(tail.l22_mlp, D)
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        r_id, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], tail.l22_mlp)
        id_kls[sn] = round(float(r_id["kl"]), 6)
        assert abs(r_id["kl"]) < 1e-4
        _, z_kls[sn] = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)

    def eval_rec(m: nn.Module) -> dict:
        assert flu.verify_deleted_zero(m, D) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row)

    # Load Phase-1 400-step Train_RW & Train_WO reference checkpoints for direct weight/signal/parity comparison
    m_tr_wo = fp1.load_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_Train_WO_Div262k.pt"), tail.l22_mlp, D)
    m_tr_rw = fp1.load_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_Train_RW_Div262k.pt"), tail.l22_mlp, D)

    # Load Sharp24 zero-text cache
    pack = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    h_pa = pack["h_post_attn"].clone()  # (16384, 24, 2048) bf16
    is_A = pack["is_half_A"].bool()
    GA = pack["G_flat_A"].to(dev)
    GB = pack["G_flat_B"].to(dev)
    GF = pack["G_flat_full"].to(dev)
    cache_stats = pack["stats"]
    sib_cert = pack["sibling_cert"]
    del pack
    gc.collect()

    results = dict(
        cut=cn, nD=len(D), nK=len(K), identity_kls=id_kls,
        cache_stats=cache_stats, sibling_cert=sib_cert,
        whitener_stats={}, methods={}, live_vs_train={}, split_half_live={},
    )

    def save_atomic():
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out_json)

    # 1) W0_Flat from Sharp24 stream & comparison vs P3 certified gram
    m_w0, w0_info = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, GA, GB, GF, D, K)
    del GA, GB, GF

    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    W_lm_f32 = W_lm.float()

    def grade_and_log(tag: str, m_cand: nn.Module, info: dict, m_ref_tr: nn.Module):
        fp1.save_mlp_ckpt(os.path.join(ckpt_dir, f"{cn}_{tag}.pt"), m_cand, info)
        sc = eval_rec(m_cand)
        jf = fp1.eval_job_faithfulness(tail, cached_test, m_cand, K)
        wd = mic.compare_weights_detailed(tail.l22_mlp, m_cand, m_ref_tr, K)
        fs = mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, tail.l22_mlp, m_cand, m_ref_tr, K, k_open=32)
        results["methods"][tag] = dict(scores=sc, job_faith=jf, info=info)
        results["live_vs_train"][tag] = dict(weights=wd, functional=fs)
        p = fs["pooled_all_suites"]
        ps = fs["per_suite"]
        kls = [ps[s]["direct_kl_B_to_A"] for s in ("prose", "code", "math", "foreign_struct")]
        t1s = [ps[s]["direct_top1_agree"] for s in ("prose", "code", "math", "foreign_struct")]
        print(f"  [{tag:28s}] A4={sc['avg_all4']*100:5.2f}% A5={sc['avg_all5']*100:5.2f}% Wr={sc['weird_stress']*100:5.2f}% | "
              f"P={sc['prose']*100:5.2f}% C={sc['code']*100:5.2f}% M={sc['math']*100:5.2f}% F={sc['foreign_struct']*100:5.2f}% | "
              f"faith={jf['worst_median']:.4f} to={jf['worst_takeovers']:3d} | "
              f"LIVE vs Train: dg={p['dg_sig']['cos']:.3f}({p['dg_sig']['norm_A']:.0f}/{p['dg_sig']['norm_B']:.0f}) "
              f"du={p['du_sig']['cos']:.3f}({p['du_sig']['norm_A']:.0f}/{p['du_sig']['norm_B']:.0f}) "
              f"daK={p['daK_all']['cos']:.3f} dhfin={p['dhfin_shift']['cos']:.3f} dz={p['dz_open_shift']['cos']:.3f} | "
              f"KL={sum(kls)/4:.5f} top1={sum(t1s)/4*100:.2f}%", flush=True)
        save_atomic()

    grade_and_log("W0_Flat_Sharp24", m_w0, w0_info, m_tr_wo)

    p3_gram_path = os.path.join(base, "math_treemap_p3_certified_gram.pt")
    if os.path.exists(p3_gram_path):
        pg = torch.load(p3_gram_path, map_location=dev, weights_only=False)
        m_w0_p3, w0_p3_info = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, pg["G_A"], pg["G_B"], pg["G_full"], D, K)
        del pg
        grade_and_log("W0_Flat_P3Gram", m_w0_p3, w0_p3_info, m_tr_wo)
        del m_w0_p3

    # 2) Zero-Constant Natural-Metric Whiteners on Sharp24 (ZERO hand-picked constants!)
    idx_A = torch.where(is_A)[0].long()
    idx_B = torch.where(~is_A)[0].long()
    wh = fp4.compute_zero_constant_whiteners(tail, h_pa, K, idx_A, idx_B, include_last_tok=True, bs=128)
    results["whitener_stats"]["sharp24"] = wh["stats"]
    print(f"  [Whiteners Sharp24] Gu cond {wh['stats']['Gu_F']['cond_raw_p90']}->{wh['stats']['Gu_F']['cond_reg']} (lam={wh['stats']['Gu_F']['lam']}) | "
          f"Gk cond {wh['stats']['Gk_F']['cond_raw_p90']}->{wh['stats']['Gk_F']['cond_reg']} (lam={wh['stats']['Gk_F']['lam']}) ({wh['stats']['sec']}s)", flush=True)
    save_atomic()

    # Precompute exact Top-32 Open + 1 Merged Asleep Tail cache on all 393,216 sharp zero-text tokens
    ot_s24 = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, h_pa, k_open=args.k_open, include_last_tok=True, bs_blk=128, tok_chunk=512)

    # A) NatWhitened_WO25_Sharp24 (Write-Only)
    m_wo, i_wo = fp4.solve_natural_whitened_lbfgs_fp32(tail_f, W_lm_f32, m_w0, h_pa, ot_s24, wh["Pu_F"], wh["Pk_F"], D, K, scope="write_only", max_iter=25, bs=128)
    grade_and_log("NatWhitened_WO25_Sharp24", m_wo, i_wo, m_tr_wo)
    del m_wo

    # B) NatWhitened_UpW25_Sharp24 (Linear Message Door + Writing, Latch 100% Frozen!)
    m_upw, i_upw = fp4.solve_natural_whitened_lbfgs_fp32(tail_f, W_lm_f32, m_w0, h_pa, ot_s24, wh["Pu_F"], wh["Pk_F"], D, K, scope="up_write", max_iter=25, bs=128)
    grade_and_log("NatWhitened_UpW25_Sharp24", m_upw, i_upw, m_tr_rw)
    del m_upw

    # C) NatWhitened_RW25_Sharp24 + Split-Half
    m_rw, i_rw = fp4.solve_natural_whitened_lbfgs_fp32(tail_f, W_lm_f32, m_w0, h_pa, ot_s24, wh["Pu_F"], wh["Pk_F"], D, K, scope="cut_layer", max_iter=25, bs=128)
    grade_and_log("NatWhitened_RW25_Sharp24", m_rw, i_rw, m_tr_rw)
    del m_rw

    m_rwA, _ = fp4.solve_natural_whitened_lbfgs_fp32(tail_f, W_lm_f32, m_w0, h_pa, ot_s24, wh["Pu_A"], wh["Pk_A"], D, K, scope="cut_layer", max_iter=25, bs=128, seq_idx=idx_A)
    m_rwB, _ = fp4.solve_natural_whitened_lbfgs_fp32(tail_f, W_lm_f32, m_w0, h_pa, ot_s24, wh["Pu_B"], wh["Pk_B"], D, K, scope="cut_layer", max_iter=25, bs=128, seq_idx=idx_B)
    scA, scB = eval_rec(m_rwA), eval_rec(m_rwB)
    wd_sh = mic.compare_weights_detailed(m_w0, m_rwA, m_rwB, K)
    fs_sh = mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, m_w0, m_rwA, m_rwB, K, k_open=32)
    p_sh = fs_sh["pooled_all_suites"]
    results["split_half_live"]["NatWhitened_RW25_Sharp24"] = dict(
        halfA=scA, halfB=scB,
        creep_all4=round(results["methods"]["NatWhitened_RW25_Sharp24"]["scores"]["avg_all4"] - 0.5 * (scA["avg_all4"] + scB["avg_all4"]), 5),
        weights=wd_sh, functional=fs_sh,
    )
    print(f"  [SplitHalf NatWhitened_RW25_Sharp24] creep={results['split_half_live']['NatWhitened_RW25_Sharp24']['creep_all4']*100:+.2f}% | "
          f"RAW cos(g/u/d)={wd_sh['dWg']['matrix_cos']:.3f}/{wd_sh['dWu']['matrix_cos']:.3f}/{wd_sh['dWd']['matrix_cos']:.3f} | "
          f"Sp(g/u/d)={wd_sh['dWg']['neuron_norm_spearman']:.3f}/{wd_sh['dWu']['neuron_norm_spearman']:.3f}/{wd_sh['dWd']['neuron_norm_spearman']:.3f} | "
          f"LIVE cos: dg={p_sh['dg_sig']['cos']:.3f} du={p_sh['du_sig']['cos']:.3f} daK={p_sh['daK_all']['cos']:.3f} "
          f"dhfin={p_sh['dhfin_shift']['cos']:.3f} dz={p_sh['dz_open_shift']['cos']:.3f}", flush=True)
    del m_rwA, m_rwB
    save_atomic()

    # D) Pure 2-Step Coupled Direct Formula ExactGN_RW_Sharp24 (ZERO L-BFGS, ZERO LR!)
    m_gn, i_gn = fp4.solve_natural_gn_rw_fp32(tail_f, W_lm_f32, m_w0, h_pa, ot_s24, wh["Pu_F"], wh["Pk_F"], D, K, n_outer=2, n_cg=10, bs=64)
    grade_and_log("ExactGN_RW_Sharp24", m_gn, i_gn, m_tr_rw)
    del m_gn

    results["elapsed_sec"] = round(time.time() - t0, 1)
    save_atomic()
    print(f"\n[rw_fp5 DONE {cn}] ({results['elapsed_sec']}s) -> {args.out_json}", flush=True)


def run_smoke_local(args):
    """Fast local CPU smoke test verifying sharp24 whitener + solvers + 0.0 determinism."""
    set_exact_det()
    t0 = time.time()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    h_pa = pack["h_det_128"][:6, :12, :].to(dtype)
    D, K = pack["cuts"]["c75p"]["D"], pack["cuts"]["c75p"]["K"]
    d = tail.norm.weight.shape[0]
    idx_A = torch.tensor([0, 2, 4], dtype=torch.long)
    idx_B = torch.tensor([1, 3, 5], dtype=torch.long)

    wh = fp4.compute_zero_constant_whiteners(tail, h_pa, K, idx_A, idx_B, include_last_tok=True, bs=3)
    torch.manual_seed(0)
    W_lm = torch.randn((128, d), device=dev, dtype=torch.float32) * 0.05
    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    for p in tail_f.parameters():
        p.requires_grad_(False)
    G = flu.compute_raw_gram_fast(tail, h_pa, bs=3)
    m_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G, D, K, ridge=1e-2)
    ot = fp1.precompute_open_plus_tail_cache(tail_f, W_lm, h_pa, k_open=16, include_last_tok=True, bs_blk=3, tok_chunk=48)
    m1, i1 = fp4.solve_natural_whitened_lbfgs_fp32(tail_f, W_lm, m_w0, h_pa, ot, wh["Pu_F"], wh["Pk_F"], D, K, scope="cut_layer", max_iter=2, bs=3)
    m2, _ = fp4.solve_natural_whitened_lbfgs_fp32(tail_f, W_lm, m_w0, h_pa, ot, wh["Pu_F"], wh["Pk_F"], D, K, scope="cut_layer", max_iter=2, bs=3)
    det = float((m1.up_proj.weight - m2.up_proj.weight).abs().max().item())
    assert det == 0.0
    assert i1["loss_end"] < i1["loss_start"]
    print(f"[rw_fp5 SMOKE PASS] loss {i1['loss_start']}->{i1['loss_end']} det={det:.1e} ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--build_cache", action="store_true")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--cache_path", default="/tmp/gpu_scratch/m1_llm/rw_fp5_sharp24_hpa.pt")
    ap.add_argument("--n_seq", type=int, default=16384)
    ap.add_argument("--seq_len", type=int, default=24)
    ap.add_argument("--bs_gen", type=int, default=256)
    ap.add_argument("--cut", default="c75p")
    ap.add_argument("--k_open", type=int, default=32)
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/rw_fp5_sharp24_c75p.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    elif args.build_cache:
        run_build_cache(args)
    else:
        run_cut_bridge(args)


if __name__ == "__main__":
    main()
