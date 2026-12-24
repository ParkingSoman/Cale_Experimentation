"""Draconian Tree Mapping Engine (Microchip 0.999+ / 0-Flip Bar) on Qwen3.5-2B Layer 22.

Attacks the ROOT CAUSE of N-probing creep directly instead of slapping statistical noise filters
onto an under-sampled schematic:

  1. Audits our existing `1,024 x 128` long-rollout schematic (`det_cont_temp_probes.pt`, `512A` vs `512B`)
     against the exact draconian microchip bar across ALL `18,871,296` off-diagonal pairs & `6,144` neurons:
       - `offdiag_corr`, `MAE`, `sign_flips(|R| > 0.05)`, `sign_flips(|R| > 0.10)`,
       - `top-32 sibling overlap`, and per-neuron row-correlation quantiles (`min / p01 / p10 / med`).
  2. Wide-Short Dictionary-Covering Continuations (`16,384` seeds x `16` tokens = `262,144` tokens covering
     `16x` more distinct corners of Qwen's `248,320`-word dictionary in ~2 minutes via parallel `bs=256` KV decode,
     bit-for-bit `0.0` deterministic, ZERO external text, ZERO random seeds!).
     Streams directly on GPU into exact `Half A` (even seeds) and `Half B` (odd seeds) Grams at checkpoints
     `N = 2,048 -> 4,096 -> 8,192 -> 16,384` — tracking BOTH draconian convergence AND exact 248,320-word
     Write-Only surgical repair (`c2p, c37p, c75p`, ZERO shrinkage crutches!) at every doubling!
  3. Wide + Deep Multi-Scale Tree Map (`16,384 x 16` wide dictionary coverage + `1,024 x 128` long-context depth)
     so we explicitly verify whether short `16`-token continuations miss any long-context circuits vs combining both!
  4. Per-Neuron ATPG Counterexample Closure (True Microchip FRAIG/SAT Sweeping):
     Finds the exact worst-converged Layer-22 neurons (`row_corr(G_A, G_B)` bottom 256), locates their top
     triggering dictionary tokens directly from the model's own frozen activations/weights, and runs targeted
     counterexample continuations (`2,048 x 16`) specifically aimed at closing those exact under-excited neurons!
  5. Exports the certified draconian Layer-22 Tree Map (`draconian_tree_map_gram.pt`) to `/tmp/gpu_scratch/m1_llm/`
     with verified `0.0` determinism!
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_lab_utils as flu  # noqa: E402
import exp1d_cont_temp_rollouts as e1d  # noqa: E402
import exp2b_wordpicker_autopsy as wp  # noqa: E402
import llm_common as lc  # noqa: E402

SUITES = flu.SUITES


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def draconian_schematic_audit(G_A: torch.Tensor, G_B: torch.Tensor) -> Dict:
    """Exact microchip-standard half-to-half audit across ALL 18.87M off-diagonal pairs & 6,144 neurons!"""
    M = G_A.shape[0]
    dev = G_A.device

    def to_corr(G: torch.Tensor) -> torch.Tensor:
        d = G.diagonal().clamp_min(1e-12).sqrt()
        return (G / (d.unsqueeze(1) * d.unsqueeze(0))).clamp(-1.0, 1.0)

    R_A = to_corr(G_A.float())
    R_B = to_corr(G_B.float())
    R_avg = 0.5 * (R_A + R_B)

    # Off-diagonal mask via triu
    iu = torch.triu_indices(M, M, offset=1, device=dev)
    a = R_A[iu[0], iu[1]]
    b = R_B[iu[0], iu[1]]
    m_avg = 0.5 * (a + b)

    # Overall off-diagonal Pearson corr & MAE
    a_c = a - a.mean()
    b_c = b - b.mean()
    offdiag_corr = float((a_c @ b_c).item() / max(float(a_c.norm().item() * b_c.norm().item()), 1e-12))
    mae = float((a - b).abs().mean().item())
    max_abs = float((a - b).abs().max().item())

    # Exact sign flips on pairs whose true (average) magnitude exceeds 0.05 and 0.10 (matching ResNet det2!)
    mask_05 = m_avg.abs() > 0.05
    n_gt_05 = int(mask_05.sum().item())
    flips_05 = int(((a[mask_05] * b[mask_05]) < 0.0).sum().item()) if n_gt_05 > 0 else 0

    mask_10 = m_avg.abs() > 0.10
    n_gt_10 = int(mask_10.sum().item())
    flips_10 = int(((a[mask_10] * b[mask_10]) < 0.0).sum().item()) if n_gt_10 > 0 else 0

    # Per-neuron row correlation across all M=6,144 neurons (zero diagonal so self=1 doesn't inflate!)
    eye = torch.eye(M, device=dev, dtype=torch.bool)
    RA_z = R_A.masked_fill(eye, 0.0)
    RB_z = R_B.masked_fill(eye, 0.0)
    num = (RA_z * RB_z).sum(dim=1)
    den = (RA_z.norm(dim=1) * RB_z.norm(dim=1)).clamp_min(1e-12)
    row_corr = (num / den).cpu().numpy()

    # Top-32 sibling overlap across all M=6,144 neurons
    ia = torch.topk(RA_z.abs(), 32, dim=1).indices.cpu().numpy()
    ib = torch.topk(RB_z.abs(), 32, dim=1).indices.cpu().numpy()
    top32_ov = float(np.mean([len(set(ia[i]) & set(ib[i])) / 32.0 for i in range(M)]))

    # Diagonal RMS agreement
    rms_A = G_A.diagonal().clamp_min(1e-12).sqrt().float()
    rms_B = G_B.diagonal().clamp_min(1e-12).sqrt().float()
    rms_rel_err = float(((rms_A - rms_B).abs() / (0.5 * (rms_A + rms_B)).clamp_min(1e-12)).median().item())

    worst_neurons = np.argsort(row_corr)[:256].tolist()
    return dict(
        offdiag_corr=round(offdiag_corr, 6),
        offdiag_mae=round(mae, 6),
        offdiag_max_diff=round(max_abs, 5),
        n_pairs_gt_005=n_gt_05,
        sign_flips_gt_005=flips_05,
        flip_rate_gt_005=round(flips_05 / max(n_gt_05, 1), 6),
        n_pairs_gt_010=n_gt_10,
        sign_flips_gt_010=flips_10,
        flip_rate_gt_010=round(flips_10 / max(n_gt_10, 1), 6),
        top32_sibling_overlap=round(top32_ov, 4),
        rms_med_rel_err=round(rms_rel_err, 5),
        row_corr_min=round(float(row_corr.min()), 4),
        row_corr_p01=round(float(np.percentile(row_corr, 1)), 4),
        row_corr_p05=round(float(np.percentile(row_corr, 5)), 4),
        row_corr_p10=round(float(np.percentile(row_corr, 10)), 4),
        row_corr_med=round(float(np.percentile(row_corr, 50)), 4),
        n_neurons_row_corr_gt_099=int(np.sum(row_corr >= 0.99)),
        n_neurons_row_corr_gt_095=int(np.sum(row_corr >= 0.95)),
        worst_256_neurons=worst_neurons,
    )


@torch.no_grad()
def stream_wide_short_tree_map(
    text_model,
    lm_head,
    tail: flu.Qwen35Layer22Tail,
    seeds_all: np.ndarray,
    layer_idx: int,
    seq_len: int = 16,
    bs_gen: int = 256,
    temps=(0.60, 0.80, 1.00, 1.20, 1.40),
    top_p: float = 0.92,
    top_k: int = 128,
    checkpoints=(2048, 4096, 8192, 16384),
    track_top_toks_for: Optional[Sequence[int]] = None,
    dev: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Dict:
    """Fast GPU-streaming Wide-Short Deterministic Tree Mapping (`run1 == run2 == 0.0`).

    Generates `N` short continuations of length `seq_len` in large parallel batches (`bs_gen=256`),
    immediately hooks Layer 22 post-attention input during a single fast forward pass, and streams
    into exact `G_A` (even seqs) and `G_B` (odd seqs) on GPU with O(1) memory!
    """
    n_total = len(seeds_all)
    M = tail.l22_mlp.gate_proj.out_features
    prime_fracs = flu._prime_sqrt_fracs(256)

    G_A_sum = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_B_sum = torch.zeros((M, M), dtype=torch.float64, device=dev)
    tok_A = 0
    tok_B = 0
    uniq_mask = torch.zeros(int(lm_head.weight.shape[0]), dtype=torch.bool, device="cpu")

    # Optional: track top activating seed tokens for every neuron so ATPG knows how to wake up weak neurons!
    track_n = M
    best_act = torch.full((track_n,), -1e9, dtype=torch.float32, device=dev)
    best_tok = torch.zeros((track_n,), dtype=torch.long, device=dev)

    # Register hook on Layer `layer_idx`'s `post_attention_layernorm` input to capture exact `h_post_attn`!
    cap = {}
    def _hook(mod, inp, out):
        cap["u22"] = out.detach()  # ALREADY post-attention RMSNorm output `u22`!
    handle = text_model.layers[layer_idx].post_attention_layernorm.register_forward_hook(_hook)

    ckpt_set = set(checkpoints)
    ckpt_results = {}
    t_start = time.perf_counter()

    try:
        for st in range(0, n_total, bs_gen):
            cur = min(bs_gen, n_total - st)
            seed_toks = torch.from_numpy(seeds_all[st:st + cur]).to(device=dev, dtype=torch.long).unsqueeze(1)
            tau_vec = torch.as_tensor(
                [temps[(st + b) % len(temps)] for b in range(cur)],
                device=dev, dtype=torch.float32,
            ).unsqueeze(1)

            # Fast parallel KV-cache generation of `seq_len` tokens (only `seq_len - 1` steps!)
            seq_buf = [seed_toks]
            cur_in = seed_toks
            pkv = None
            for step in range(seq_len - 1):
                out = text_model(input_ids=cur_in, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                logits = lm_head(out.last_hidden_state[:, -1, :]).float()
                top_vals, top_idx = torch.topk(logits / tau_vec, k=top_k, dim=-1, sorted=True)
                probs = F.softmax(top_vals, dim=-1)
                cdf = torch.cumsum(probs, dim=-1)
                keep = (cdf - probs) < top_p
                keep[:, 0] = True
                probs_p = torch.where(keep, probs, torch.zeros_like(probs))
                probs_p = probs_p / probs_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                cdf_p = torch.cumsum(probs_p, dim=-1)

                # Vectorized exact Weyl u_{s,t} in (0,1)
                g_idx = np.arange(st, st + cur, dtype=np.int64)
                alphas = np.asarray([prime_fracs[int(g) % len(prime_fracs)] for g in g_idx], dtype=np.float64)
                u_raw = np.modf(((g_idx * seq_len + step + 1) * alphas + 0.314159265))[0]
                u_t = torch.from_numpy(np.clip(u_raw, 1e-6, 1.0 - 1e-6).astype(np.float32)).to(dev).unsqueeze(1)
                pick_pos = (cdf_p < u_t).sum(dim=-1).clamp_max(top_k - 1)
                nxt = top_idx[torch.arange(cur, device=dev), pick_pos].unsqueeze(1)
                seq_buf.append(nxt)
                cur_in = nxt
            del pkv

            ids_b = torch.cat(seq_buf, dim=1)  # (cur, seq_len)
            uniq_mask[ids_b.cpu().reshape(-1)] = True

            # Single parallel forward pass through Layers 0..22 to capture exact `u22` -> SwiGLU activations `a`
            cap.clear()
            _ = text_model(input_ids=ids_b, use_cache=False)
            u22 = cap["u22"]  # (cur, seq_len, d)
            a = (F.silu(tail.l22_mlp.gate_proj(u22)) * tail.l22_mlp.up_proj(u22)).float()  # (cur, seq_len, M)

            # Track strongest triggering token per neuron (for ATPG counterexample closure!)
            a_abs = a.abs().reshape(cur * seq_len, M)
            ids_flat = ids_b.reshape(cur * seq_len)
            mx_v, mx_i = a_abs.max(dim=0)
            better = mx_v > best_act
            best_act = torch.where(better, mx_v, best_act)
            best_tok = torch.where(better, ids_flat[mx_i], best_tok)

            # Split even vs odd sequences into exact Half A and Half B Grams!
            a_even = a[0::2].reshape(-1, M)
            a_odd = a[1::2].reshape(-1, M)
            if a_even.shape[0] > 0:
                G_A_sum.add_((a_even.T @ a_even).double())
                tok_A += int(a_even.shape[0])
            if a_odd.shape[0] > 0:
                G_B_sum.add_((a_odd.T @ a_odd).double())
                tok_B += int(a_odd.shape[0])

            done_n = st + cur
            if done_n in ckpt_set:
                GA = (G_A_sum / max(tok_A, 1)).float()
                GB = (G_B_sum / max(tok_B, 1)).float()
                GA = 0.5 * (GA + GA.T)
                GB = 0.5 * (GB + GB.T)
                aud = draconian_schematic_audit(GA, GB)
                elapsed = round(time.perf_counter() - t_start, 1)
                n_uniq = int(uniq_mask.sum().item())
                print(f"  [WideShort N={done_n:5d} x {seq_len} | {elapsed:5.1f}s | uniq_toks={n_uniq:6d}] "
                      f"offdiag_corr={aud['offdiag_corr']:.5f} MAE={aud['offdiag_mae']:.5f} "
                      f"flips(>0.05)={aud['sign_flips_gt_005']}/{aud['n_pairs_gt_005']} "
                      f"flips(>0.10)={aud['sign_flips_gt_010']}/{aud['n_pairs_gt_010']} "
                      f"top32_ov={aud['top32_sibling_overlap']:.4f} "
                      f"row_corr(p01/p10/med)={aud['row_corr_p01']:.3f}/{aud['row_corr_p10']:.3f}/{aud['row_corr_med']:.3f}", flush=True)
                ckpt_results[done_n] = dict(
                    audit=aud,
                    uniq_toks=n_uniq,
                    elapsed_sec=elapsed,
                    G_A=GA.cpu(),
                    G_B=GB.cpu(),
                )
    finally:
        handle.remove()

    return dict(
        checkpoints=ckpt_results,
        G_A_sum=G_A_sum,
        G_B_sum=G_B_sum,
        tok_A=tok_A,
        tok_B=tok_B,
        best_tok=best_tok.cpu(),
        best_act=best_act.cpu(),
        uniq_mask=uniq_mask,
    )


def run_smoke_local(args):
    """Fast local unit test of draconian_schematic_audit on synthetic correlated matrices."""
    t0 = time.time()
    gen = torch.Generator().manual_seed(0)
    X = torch.randn((512, 128), generator=gen)
    G1 = (X[:256].T @ X[:256]) / 256.0
    G2 = (X[256:].T @ X[256:]) / 256.0
    aud = draconian_schematic_audit(G1, G2)
    print(f"[smoke] draconian_audit synthetic: corr={aud['offdiag_corr']} mae={aud['offdiag_mae']} flips05={aud['sign_flips_gt_005']} top32={aud['top32_sibling_overlap']}", flush=True)
    # Exact self-audit must be 1.000000 and 0 flips!
    aud_id = draconian_schematic_audit(G1, G1)
    assert aud_id["offdiag_corr"] == 1.0 and aud_id["sign_flips_gt_005"] == 0 and aud_id["offdiag_mae"] == 0.0
    print(f"[smoke] Exact self-audit passed (corr=1.0, flips=0, mae=0.0) in {time.time()-t0:.2f}s!", flush=True)


def run_cluster(args):
    t0 = time.perf_counter()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    print(f"[exp3a] DRACONIAN TREE MAPPING LAB | dev={dev} dtype={dtype} n_wide={args.n_wide} seq_len={args.seq_len}", flush=True)

    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    layer_idx = int(bundle["layer_idx"])
    cuts_all = bundle["cuts"]
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)

    # Load tail + lm_head first for exact 248k evaluation + baseline audit of existing 1,024 x 128 rollouts!
    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=dtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=dtype)

    teacher_test = {}
    for sn in SUITES:
        teacher_test[sn] = wp.precompute_teacher_kl_for_hpa(
            tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False,
        )
    z_kls = {}
    for cut in ("c2p", "c37p", "c75p"):
        m_Z = flu.make_Z_mlp(tail.l22_mlp, cuts_all[cut]["D"])
        z_kls[cut] = {}
        for sn in SUITES:
            _, klz = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_Z)
            z_kls[cut][sn] = klz

    def grade_w0(G_cpu: torch.Tensor, cut: str, ridge: float = 1e-2) -> dict:
        D, K = cuts_all[cut]["D"], cuts_all[cut]["K"]
        mw = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_cpu.to(dev), D, K, ridge=ridge)
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mw, kl_Z_seq=z_kls[cut][sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row)

    # 1. BASELINE AUDIT: Existing `1,024 x 128` Long Rollouts (`det_cont_temp_probes.pt`)
    print("\n=== [PART 1] Baseline Audit: Existing 1,024 x 128 Long Rollouts (512A vs 512B) ===", flush=True)
    p_long = torch.load(os.path.join(base, "det_cont_temp_probes.pt"), map_location="cpu", weights_only=False)["h_post_attn"][:1024]
    G_long_A = flu.compute_raw_gram_fast(tail, p_long[0::2], bs=32)
    G_long_B = flu.compute_raw_gram_fast(tail, p_long[1::2], bs=32)
    G_long_full = 0.5 * (G_long_A + G_long_B)
    aud_long = draconian_schematic_audit(G_long_A, G_long_B)
    print(f"  [Long 1024x128] offdiag_corr={aud_long['offdiag_corr']:.5f} MAE={aud_long['offdiag_mae']:.5f} "
          f"flips(>0.05)={aud_long['sign_flips_gt_005']}/{aud_long['n_pairs_gt_005']} "
          f"flips(>0.10)={aud_long['sign_flips_gt_010']}/{aud_long['n_pairs_gt_010']} "
          f"top32_ov={aud_long['top32_sibling_overlap']:.4f} "
          f"row_corr(p01/p10/med)={aud_long['row_corr_p01']:.3f}/{aud_long['row_corr_p10']:.3f}/{aud_long['row_corr_med']:.3f}", flush=True)
    long_w0 = {}
    for cut in ("c2p", "c37p", "c75p"):
        sA = grade_w0(G_long_A.cpu(), cut)
        sB = grade_w0(G_long_B.cpu(), cut)
        sF = grade_w0(G_long_full.cpu(), cut)
        h4 = 0.5 * (sA["avg_all4"] + sB["avg_all4"])
        long_w0[cut] = dict(half_all4=round(h4, 5), full=sF, creep_all4=round(sF["avg_all4"] - h4, 5))
        print(f"  [Long W0 {cut}] N512={h4*100:5.2f}% -> N1024={sF['avg_all4']*100:5.2f}% (creep={(sF['avg_all4']-h4)*100:+5.2f} pts) | all5={sF['avg_all5']*100:5.2f}% weird={sF['weird_stress']*100:5.2f}%", flush=True)
    G_long_A_cpu, G_long_B_cpu = G_long_A.cpu(), G_long_B.cpu()
    del p_long, G_long_A, G_long_B, G_long_full
    torch.cuda.empty_cache()

    # 2. Load Qwen3.5-2B backbone for Wide-Short Dictionary-Covering Continuations + ATPG Closure!
    # Offload W_lm temporarily to CPU while backbone runs if VRAM <= 24GB so we stay <12GB VRAM!
    W_lm_cpu = W_lm.cpu()
    del W_lm
    torch.cuda.empty_cache()

    text_model, lm_head_bb, tok, cfg = lc.load_qwen35_text_backbone(bundle["model_dir"], dtype=dtype, dev=str(dev))
    v_ids = e1d.usable_vocab_ids(cfg, tok)
    clusters = e1d.build_weight_clusters_embed(text_model.embed_tokens.weight, v_ids, n_clusters=256, dev=str(dev))
    seeds_wide = e1d.pick_cluster_stratified_seeds(clusters, args.n_wide, start_seq=0)
    print(f"\n=== [PART 2] Wide-Short Dictionary-Covering Tree Mapping ({args.n_wide} seeds x {args.seq_len} tok, 256 weight clusters) ===", flush=True)

    # Exact bit-for-bit determinism check on first 32 wide-short sequences!
    chk1 = stream_wide_short_tree_map(text_model, lm_head_bb, tail, seeds_wide[:32], layer_idx, seq_len=args.seq_len, bs_gen=32, checkpoints=(32,), dev=str(dev), dtype=dtype)
    chk2 = stream_wide_short_tree_map(text_model, lm_head_bb, tail, seeds_wide[:32], layer_idx, seq_len=args.seq_len, bs_gen=32, checkpoints=(32,), dev=str(dev), dtype=dtype)
    det_diff = float((chk1["checkpoints"][32]["G_A"] - chk2["checkpoints"][32]["G_A"]).abs().max().item())
    assert det_diff == 0.0, f"Wide-short determinism failed: {det_diff}"
    print(f"  [Determinism OK] Wide-Short exact run1==run2 max_diff={det_diff:.1e}", flush=True)
    del chk1, chk2

    ckpts = tuple(c for c in (2048, 4096, 8192, 16384, 32768) if c <= args.n_wide)
    ws_out = stream_wide_short_tree_map(
        text_model, lm_head_bb, tail, seeds_wide, layer_idx,
        seq_len=args.seq_len, bs_gen=args.bs_gen, checkpoints=ckpts, dev=str(dev), dtype=dtype,
    )

    # 3. PER-NEURON ATPG COUNTEREXAMPLE CLOSURE (True Microchip FRAIG/SAT Sweeping!)
    # Take the exact worst-converged 256 neurons from N=args.n_wide, gather their strongest triggering tokens,
    # and run 2,048 targeted counterexample continuations (8 per worst neuron, split evenly across Half A & Half B)!
    print(f"\n=== [PART 3] Per-Neuron ATPG Counterexample Closure ({args.n_atpg} targeted continuations on worst 256 neurons) ===", flush=True)
    last_n = ckpts[-1]
    worst_256 = ws_out["checkpoints"][last_n]["audit"]["worst_256_neurons"]
    best_tok_np = ws_out["best_tok"].numpy()
    # Deterministic 8x replication with distinct Weyl streams across the 256 worst-converged neurons
    atpg_seeds = np.asarray([int(best_tok_np[worst_256[i % len(worst_256)]]) for i in range(args.n_atpg)], dtype=np.int64)
    atpg_out = stream_wide_short_tree_map(
        text_model, lm_head_bb, tail, atpg_seeds, layer_idx,
        seq_len=args.seq_len, bs_gen=args.bs_gen, checkpoints=(args.n_atpg,), dev=str(dev), dtype=dtype,
    )

    # Combine Wide-Short + ATPG counterexamples cleanly into exact Half A & Half B!
    G_ws_atpg_A = ((ws_out["G_A_sum"] + atpg_out["G_A_sum"]) / max(ws_out["tok_A"] + atpg_out["tok_A"], 1)).float()
    G_ws_atpg_B = ((ws_out["G_B_sum"] + atpg_out["G_B_sum"]) / max(ws_out["tok_B"] + atpg_out["tok_B"], 1)).float()
    G_ws_atpg_A = 0.5 * (G_ws_atpg_A + G_ws_atpg_A.T)
    G_ws_atpg_B = 0.5 * (G_ws_atpg_B + G_ws_atpg_B.T)
    aud_atpg = draconian_schematic_audit(G_ws_atpg_A, G_ws_atpg_B)
    print(f"  [WideShort + ATPG] offdiag_corr={aud_atpg['offdiag_corr']:.5f} MAE={aud_atpg['offdiag_mae']:.5f} "
          f"flips(>0.05)={aud_atpg['sign_flips_gt_005']}/{aud_atpg['n_pairs_gt_005']} "
          f"flips(>0.10)={aud_atpg['sign_flips_gt_010']}/{aud_atpg['n_pairs_gt_010']} "
          f"top32_ov={aud_atpg['top32_sibling_overlap']:.4f} "
          f"row_corr(p01/p10/med)={aud_atpg['row_corr_p01']:.3f}/{aud_atpg['row_corr_p10']:.3f}/{aud_atpg['row_corr_med']:.3f}", flush=True)

    # Also build Wide + Deep Multi-Scale Tree Map (50/50 token-normalized mix of WideShort+ATPG and Long 1024x128!)
    G_wd_A = 0.5 * (G_ws_atpg_A + G_long_A_cpu.to(dev))
    G_wd_B = 0.5 * (G_ws_atpg_B + G_long_B_cpu.to(dev))
    aud_wd = draconian_schematic_audit(G_wd_A, G_wd_B)
    print(f"  [Wide+ATPG + LongDeep] offdiag_corr={aud_wd['offdiag_corr']:.5f} MAE={aud_wd['offdiag_mae']:.5f} "
          f"flips(>0.05)={aud_wd['sign_flips_gt_005']}/{aud_wd['n_pairs_gt_005']} "
          f"flips(>0.10)={aud_wd['sign_flips_gt_010']}/{aud_wd['n_pairs_gt_010']} "
          f"top32_ov={aud_wd['top32_sibling_overlap']:.4f} "
          f"row_corr(p01/p10/med)={aud_wd['row_corr_p01']:.3f}/{aud_wd['row_corr_p10']:.3f}/{aud_wd['row_corr_med']:.3f}", flush=True)

    G_ws_atpg_A_cpu, G_ws_atpg_B_cpu = G_ws_atpg_A.cpu(), G_ws_atpg_B.cpu()
    G_wd_A_cpu, G_wd_B_cpu = G_wd_A.cpu(), G_wd_B.cpu()

    # Unload full backbone and bring W_lm back to GPU for exact 248,320-word surgical grading!
    del text_model, lm_head_bb, ws_out["G_A_sum"], ws_out["G_B_sum"], atpg_out
    torch.cuda.empty_cache()
    W_lm = W_lm_cpu.to(dev)

    # 4. EXACT 248,320-WORD SURGICAL GRADING + DOUBLING CREEP AT EVERY CHECKPOINT (ZERO WIENER CRUTCHES!)
    print("\n=== [PART 4] Exact 248,320-Word Surgical Grading & Doubling Creep (Pure W0, ZERO Wiener Crutches) ===", flush=True)
    ws_summary = {}
    for n_c in ckpts:
        c_rec = ws_out["checkpoints"][n_c]
        GA_c, GB_c = c_rec["G_A"], c_rec["G_B"]
        GF_c = 0.5 * (GA_c + GB_c)
        cut_scores = {}
        for cut in ("c2p", "c37p", "c75p"):
            sA = grade_w0(GA_c, cut)
            sB = grade_w0(GB_c, cut)
            sF = grade_w0(GF_c, cut)
            h4 = 0.5 * (sA["avg_all4"] + sB["avg_all4"])
            cut_scores[cut] = dict(half_all4=round(h4, 5), full=sF, creep_all4=round(sF["avg_all4"] - h4, 5))
            print(f"  [WideShort N={n_c:5d} {cut}] N/2={h4*100:5.2f}% -> N={sF['avg_all4']*100:5.2f}% (creep={(sF['avg_all4']-h4)*100:+5.2f} pts) | all5={sF['avg_all5']*100:5.2f}% weird={sF['weird_stress']*100:5.2f}%", flush=True)
        aud_clean = {k: v for k, v in c_rec["audit"].items() if k != "worst_256_neurons"}
        ws_summary[str(n_c)] = dict(
            uniq_toks=c_rec["uniq_toks"],
            elapsed_sec=c_rec["elapsed_sec"],
            draconian_audit=aud_clean,
            w0_scores=cut_scores,
        )

    def grade_pair(GA_c, GB_c, tag):
        GF_c = 0.5 * (GA_c + GB_c)
        out_c = {}
        for cut in ("c2p", "c37p", "c75p"):
            sA = grade_w0(GA_c, cut)
            sB = grade_w0(GB_c, cut)
            sF = grade_w0(GF_c, cut)
            h4 = 0.5 * (sA["avg_all4"] + sB["avg_all4"])
            out_c[cut] = dict(half_all4=round(h4, 5), full=sF, creep_all4=round(sF["avg_all4"] - h4, 5))
            print(f"  [{tag:18s} {cut}] N/2={h4*100:5.2f}% -> N={sF['avg_all4']*100:5.2f}% (creep={(sF['avg_all4']-h4)*100:+5.2f} pts) | all5={sF['avg_all5']*100:5.2f}% weird={sF['weird_stress']*100:5.2f}%", flush=True)
        return out_c

    atpg_w0 = grade_pair(G_ws_atpg_A_cpu, G_ws_atpg_B_cpu, "WideShort+ATPG")
    wd_w0 = grade_pair(G_wd_A_cpu, G_wd_B_cpu, "Wide+ATPG+LongDeep")

    # Export certified draconian Layer-22 Gram to /tmp/gpu_scratch/m1_llm/draconian_tree_map_gram.pt!
    gram_save_path = os.path.join(base, "draconian_tree_map_gram.pt")
    torch.save(dict(
        G_wide_atpg=0.5 * (G_ws_atpg_A_cpu + G_ws_atpg_B_cpu),
        G_wide_deep=0.5 * (G_wd_A_cpu + G_wd_B_cpu),
        draconian_audit_wide_atpg={k: v for k, v in aud_atpg.items() if k != "worst_256_neurons"},
        draconian_audit_wide_deep={k: v for k, v in aud_wd.items() if k != "worst_256_neurons"},
        n_wide=args.n_wide,
        n_atpg=args.n_atpg,
        seq_len=args.seq_len,
    ), gram_save_path)
    print(f"\n[exp3a] Exported certified Gram -> {gram_save_path}", flush=True)

    out = dict(
        device=str(dev),
        dtype=str(dtype),
        determinism_max_diff=det_diff,
        n_wide=args.n_wide,
        n_atpg=args.n_atpg,
        seq_len=args.seq_len,
        baseline_long_1024x128=dict(
            draconian_audit={k: v for k, v in aud_long.items() if k != "worst_256_neurons"},
            w0_scores=long_w0,
        ),
        wide_short_scaling=ws_summary,
        wide_short_plus_atpg=dict(
            draconian_audit={k: v for k, v in aud_atpg.items() if k != "worst_256_neurons"},
            w0_scores=atpg_w0,
        ),
        wide_atpg_plus_long_deep=dict(
            draconian_audit={k: v for k, v in aud_wd.items() if k != "worst_256_neurons"},
            w0_scores=wd_w0,
        ),
        elapsed_sec=round(time.perf_counter() - t0, 1),
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[exp3a] ALL DONE in {out['elapsed_sec']}s -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/exp3a_draconian_tree_mapping.json")
    ap.add_argument("--n_wide", type=int, default=16384)
    ap.add_argument("--n_atpg", type=int, default=2048)
    ap.add_argument("--seq_len", type=int, default=16)
    ap.add_argument("--bs_gen", type=int, default=256)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
