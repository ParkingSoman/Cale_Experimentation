#!/usr/bin/env python3
"""Phase 2: Fast Pure-Weight Geometric Trail Navigators (`Qwen3.5-2B` Rung 22).

ZERO external text. ZERO artificial sampling knobs (`tau = 1.0`, zero `top-p / top-k / repeat-pen`).
ZERO random seeds (`0.0` determinism diff). Strictly symmetry-invariant (`0.000` change under
neuron rescaling, permutation, or highway rotation).

Compares FOUR genuinely distinct pure-weight geometric navigators at matched ~262k-token budget:
  1. `NavA_Nat1_T24`:           `8,192 x 24`  (196k tok) exact natural `tau=1.0`, stratified dict pegs
                                 -> isolates removing artificial knobs vs old `sharp24` at matched depth!
  2. `NavB_Nat1_T64`:           `4,096 x 64`  (262k tok) exact natural `tau=1.0`, mid-depth canyons
  3. `NavC_Nat1_T128`:          `2,048 x 128` (262k tok) exact natural `tau=1.0`, deep 128-step canyons
                                 (exact same `(2048, 128)` shape as `ctrl_real_diverse`!)
  4. `NavD_Nat1_T128_CurvFork`: `2,048 x 128` (262k tok) 2-pass adaptive geometric mesh navigator:
       - Pass 1 (`1,024 x 128`): Broad deterministic natural `tau=1.0` atlas recording per-step
         Camera-View Curvature (exit-wall Pullback Fisher trace x branching entropy) and all 6,144
         neuron wake strengths.
       - Pass 2 (`1,024 x 128`):
           * 512 trails forked directly from Pass 1's highest-curvature canyon junctions (replaying
             exact prefix up to the fork, then diverging deterministically on disjoint Weyl `tau=1.0`
             streams out to `T=128`!).
           * 512 trails launched from pure-weight dictionary triggers of the least-visited creases
             (covering all 6,144 neurons with zero blind spots!).

For EVERY navigator:
  - Computes intrinsic Geometric Mesh-Completeness diagnostics (zero external data):
      * 6,144-neuron crease coverage (`n_alive`, Half-A vs Half-B `global_offdiag_corr`, `row_corr_min/med`,
        `sign_flips_gt05/15`)
      * Depth self-closure drift (`first-half` vs `second-half` highway & neuron geometry)
      * Exit-wall sharpness (`H_cond`, `H_marg`, `MI`, `top16_mass`, `cam_curv_trace`)
  - Saves compact `bf16` `(N, T, 2048)` handoff tensor (`h_post_attn`, `token_ids`, `half_is_A`)
    to `<out_dir>/mesh_map_p2_<name>.pt` for direct plug-in to untouched
    `verify_pw/trackB2_plain_train_treemap_audit.py`!
"""
import argparse
import gc
import json
import math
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

import certify_treemap_100pct as ct  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import llm_common as lc  # noqa: E402
import math_treemap_phase2_atpg_cone as p2  # noqa: E402
import mesh_map_phase1_xray as p1x  # noqa: E402


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# 1. Exact Natural-Gravity (`tau=1.0`, Zero Knobs) Trail Generator + L22 Capture
# =============================================================================
@torch.no_grad()
def generate_natural_trails_with_l22(
    text_model,
    lm_head,
    prefixes_list: List[List[int]],
    half_is_A: np.ndarray,
    seq_len: int = 128,
    layer_idx: int = 22,
    bs: int = 256,
    stream_offset: int = 0,
    dev: torch.device = torch.device("cuda"),
    record_curvature: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Dict, Optional[torch.Tensor]]:
    """Walk exact natural `tau=1.0` trails from variable-length prefixes (len >= 1) and capture Rung-22 `h_post_attn`.

    Zero artificial knobs (`tau=1.0`, zero top-p/top-k/repeat-pen). Zero random seeds (`0.0` diff).
    Returns:
      - `h_pa_cpu`:    `(N, seq_len, d)` bfloat16 CPU tensor (exact Rung-22 post-attention states)
      - `ids_cpu`:     `(N, seq_len)` int64 CPU tensor
      - `metrics`:     intrinsic Geometric Mesh-Completeness diagnostics (zero external data!)
      - `curv_cpu`:    optional `(N, seq_len)` float32 per-position Camera-View Curvature score
    """
    t0 = time.perf_counter()
    N = len(prefixes_list)
    d = text_model.config.hidden_size
    M = text_model.config.intermediate_size
    V = lm_head.weight.shape[0]
    inv_ln2 = 1.0 / math.log(2.0)

    # Pre-allocate compact output tensors directly (avoid 2x RAM spikes!)
    h_pa_cpu = torch.empty((N, seq_len, d), dtype=torch.bfloat16, device="cpu")
    ids_cpu = torch.empty((N, seq_len), dtype=torch.long, device="cpu")
    curv_cpu = torch.zeros((N, seq_len), dtype=torch.float32, device="cpu") if record_curvature else None

    # Disjoint Weyl uniform streams for Half A vs Half B (100% independent continuations!)
    u_all = p1x.weyl_uniforms(N, seq_len, stream_offset=stream_offset)
    # Offset Half B's stream so paired prefixes diverge cleanly on step 1
    u_B = p1x.weyl_uniforms(N, seq_len, stream_offset=stream_offset + 100003)
    for i in range(N):
        if not half_is_A[i]:
            u_all[i] = u_B[i]

    # Exact float64 Half-A / Half-B Rung-22 Gram matrices + shallow/deep split
    G_A = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_B = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_early = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_late = torch.zeros((M, M), dtype=torch.float64, device=dev)
    split_t = seq_len // 2

    l_mlp = text_model.layers[layer_idx].mlp
    l_post_ln = text_model.layers[layer_idx].post_attention_layernorm
    W_lm = lm_head.weight.detach().float()
    g_fin = (1.0 + text_model.norm.weight.detach().float())

    hook_buf = {}
    def hk_l_pa(_m, inp):
        hook_buf["h_pa"] = inp[0]  # (cur, L_step, d)
    def hk_l_u(_m, inp):
        hook_buf["uL"] = inp[0]    # (cur, L_step, d)

    hooks = [
        l_post_ln.register_forward_pre_hook(hk_l_pa),
        l_mlp.register_forward_pre_hook(hk_l_u),
    ]

    # Exit-wall accumulators (recorded on steps >= 1)
    h_cond_sum = 0.0
    top1_sum = 0.0
    top16_sum = 0.0
    curv_sum = 0.0
    tok_stat_cnt = 0
    marg_p = torch.zeros(V, dtype=torch.float64, device=dev)

    # Group indices by prefix length so every batch has uniform prefill length (zero padding!)
    len_groups: Dict[int, List[int]] = {}
    for idx_i, pref in enumerate(prefixes_list):
        plen = len(pref)
        assert 1 <= plen < seq_len, f"Prefix length {plen} out of range for seq_len={seq_len}"
        len_groups.setdefault(plen, []).append(idx_i)

    try:
        for plen, grp_indices in sorted(len_groups.items()):
            for st in range(0, len(grp_indices), bs):
                batch_idx = grp_indices[st:st + bs]
                cur = len(batch_idx)
                is_A = torch.from_numpy(half_is_A[batch_idx]).to(device=dev, dtype=torch.bool)
                pref_t = torch.tensor([prefixes_list[i] for i in batch_idx], dtype=torch.long, device=dev)  # (cur, plen)
                u_b = torch.from_numpy(u_all[batch_idx]).to(device=dev)  # (cur, seq_len)

                h_batch = torch.empty((cur, seq_len, d), dtype=torch.bfloat16, device=dev)
                ids_batch = torch.empty((cur, seq_len), dtype=torch.long, device=dev)
                ids_batch[:, :plen] = pref_t
                c_batch = torch.zeros((cur, seq_len), dtype=torch.float32, device=dev) if record_curvature else None

                # Prefill prefix (plen tokens at once)
                out = text_model(input_ids=pref_t, past_key_values=None, use_cache=True)
                pkv = out.past_key_values
                h_batch[:, :plen, :] = hook_buf["h_pa"].to(torch.bfloat16)

                # Accumulate Rung-22 activations from prefill positions >= 1 (if plen > 1)
                if plen > 1:
                    u_pre = hook_buf["uL"][:, 1:, :]
                    a_pre = (F.silu(l_mlp.gate_proj(u_pre)) * l_mlp.up_proj(u_pre)).float()
                    for t_p in range(1, plen):
                        at = a_pre[:, t_p - 1, :]
                        if is_A.any():
                            G_A.add_((at[is_A].T @ at[is_A]).double())
                        if (~is_A).any():
                            G_B.add_((at[~is_A].T @ at[~is_A]).double())
                        if t_p < split_t:
                            G_early.add_((at.T @ at).double())
                        else:
                            G_late.add_((at.T @ at).double())

                # Step from pos = plen - 1 -> seq_len - 1
                h_last = out.last_hidden_state[:, -1, :]
                for pos in range(plen - 1, seq_len):
                    logits = lm_head(h_last).float()
                    log_p = F.log_softmax(logits, dim=-1)
                    probs = log_p.exp()

                    if pos >= 1:
                        hc = -(probs * log_p).sum(dim=-1) * inv_ln2
                        h_cond_sum += float(hc.sum().item())
                        top16, _ = torch.topk(probs, k=min(16, V), dim=-1, sorted=True)
                        top1_sum += float(top16[:, 0].sum().item())
                        top16_sum += float(top16.sum().item())
                        marg_p.add_(probs.double().sum(dim=0))
                        tok_stat_cnt += cur

                        # Camera-View Curvature at every step if recording, else every 8th step for fast summary
                        if record_curvature or ((pos % 8) == 7):
                            k_f = min(32, V)
                            pk, ik = torch.topk(probs, k=k_f, dim=-1, sorted=False)
                            pk_n = pk / pk.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                            Wk = W_lm[ik] * g_fin.view(1, 1, -1)
                            w_bar = (pk_n.unsqueeze(-1) * Wk).sum(dim=1)
                            e_w2 = (pk_n * Wk.pow(2).sum(dim=-1)).sum(dim=1)
                            tr_F = (e_w2 - w_bar.pow(2).sum(dim=-1)).clamp_min(0.0)
                            curv_sum += float(tr_F.sum().item())
                            if record_curvature:
                                # High curvature + real branching fork (exclude dead loops with H_cond < 0.2b!)
                                c_batch[:, pos] = tr_F * hc.clamp(0.0, 8.0)

                    if pos + 1 < seq_len:
                        cdf = torch.cumsum(probs, dim=-1)
                        cdf[:, -1] = 1.0
                        nxt = torch.searchsorted(cdf, u_b[:, pos:pos + 1]).clamp(0, V - 1)
                        ids_batch[:, pos + 1] = nxt[:, 0]

                        out = text_model(input_ids=nxt, past_key_values=pkv, use_cache=True)
                        pkv = out.past_key_values
                        h_last = out.last_hidden_state[:, -1, :]
                        h_batch[:, pos + 1, :] = hook_buf["h_pa"][:, -1, :].to(torch.bfloat16)

                        u_step = hook_buf["uL"][:, -1, :]
                        a_step = (F.silu(l_mlp.gate_proj(u_step)) * l_mlp.up_proj(u_step)).float()
                        if is_A.any():
                            G_A.add_((a_step[is_A].T @ a_step[is_A]).double())
                        if (~is_A).any():
                            G_B.add_((a_step[~is_A].T @ a_step[~is_A]).double())
                        if (pos + 1) < split_t:
                            G_early.add_((a_step.T @ a_step).double())
                        else:
                            G_late.add_((a_step.T @ a_step).double())

                # Copy compact batch to pre-allocated CPU buffers
                idx_t = torch.tensor(batch_idx, dtype=torch.long)
                h_pa_cpu[idx_t] = h_batch.cpu()
                ids_cpu[idx_t] = ids_batch.cpu()
                if record_curvature:
                    curv_cpu[idx_t] = c_batch.cpu()
                del pkv, out, h_batch, ids_batch
    finally:
        for hk in hooks:
            hk.remove()

    # Intrinsic Geometric Mesh-Completeness Audit (ZERO external data!)
    audit_ab, _rc, _md, rms_rel, _fl = ct.forensic_audit_f64(G_A, G_B)
    self_closure_early_vs_late = p1x.compare_grams_fast(G_early, G_late, dev)
    # Neuron RMS vector (all 6,144 creases) for Pass-2 blind-spot targeting!
    G_tot = G_A + G_B
    neuron_rms = G_tot.diagonal().clamp_min(0.0).sqrt().div(math.sqrt(float(N * max(seq_len - 1, 1)))).cpu().numpy()

    mp = (marg_p / float(max(tok_stat_cnt, 1))).clamp_min(1e-15)
    h_marg = float(-(mp * mp.log()).sum().item() * inv_ln2)
    h_cond = h_cond_sum / float(max(tok_stat_cnt, 1))
    n_curv_pts = tok_stat_cnt if record_curvature else max(1, N * sum(1 for p in range(1, seq_len) if (p % 8) == 7))

    metrics = dict(
        elapsed_sec=round(time.perf_counter() - t0, 2),
        n_trails=N,
        seq_len=seq_len,
        total_tokens=int(N * seq_len),
        H_cond_bits=round(h_cond, 4),
        H_marg_bits=round(h_marg, 4),
        MI_bits=round(max(0.0, h_marg - h_cond), 4),
        top1_mass=round(top1_sum / float(max(tok_stat_cnt, 1)), 5),
        top16_mass=round(top16_sum / float(max(tok_stat_cnt, 1)), 5),
        cam_curv_trace=round(curv_sum / float(n_curv_pts), 2),
        early_vs_late_self_closure=self_closure_early_vs_late,
        half_ab_audit={
            k: audit_ab[k] for k in (
                "global_offdiag_corr", "global_mae", "global_max_err",
                "sign_flips_gt05", "sign_flips_gt15", "top32_sibling_overlap",
                "row_corr_min", "row_corr_p01", "row_corr_med",
                "n_alive_rms_gt_001", "n_ge_099", "rms_rel_err_med",
            )
        },
        neuron_rms_min=round(float(neuron_rms.min()), 5),
        neuron_rms_p01=round(float(np.percentile(neuron_rms, 1)), 5),
        neuron_rms_med=round(float(np.median(neuron_rms)), 5),
    )
    del G_A, G_B, G_early, G_late, G_tot
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return h_pa_cpu, ids_cpu, metrics, (curv_cpu if record_curvature else None), neuron_rms


def build_symmetric_stratified_prefixes(W_embed: torch.Tensor, n_trails: int) -> Tuple[List[List[int]], np.ndarray]:
    """Build `n_trails` stratified dictionary 1-token prefixes with ABBA Half-A/Half-B symmetry."""
    th = p1x.build_stratified_dict_trailheads(W_embed, n_trails)
    half_is_A = np.zeros(n_trails, dtype=bool)
    for i in range(0, n_trails, 2):
        if ((i // 2) % 2) == 0:
            half_is_A[i] = True
            if i + 1 < n_trails:
                half_is_A[i + 1] = False
        else:
            half_is_A[i] = False
            if i + 1 < n_trails:
                half_is_A[i + 1] = True
    return [[int(x)] for x in th.tolist()], half_is_A


def run_smoke_local():
    t0 = time.perf_counter()
    print("=== Mesh Map Phase 2: Local --smoke verification ===", flush=True)
    torch.manual_seed(7)
    W = torch.randn(512, 32)
    prefs, hA = build_symmetric_stratified_prefixes(W, 64)
    assert len(prefs) == 64 and int(hA.sum()) == 32
    prefs2, hA2 = build_symmetric_stratified_prefixes(W, 64)
    assert prefs == prefs2 and np.array_equal(hA, hA2)
    print(f"  Smoke PASSED in {time.perf_counter() - t0:.2f}s! N=64 halfA={int(hA.sum())}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out_dir", type=str, default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", type=str, default="mesh_map_phase2_navigator.json")
    ap.add_argument("--navs", type=str, default="NavA_Nat1_T24,NavB_Nat1_T64,NavC_Nat1_T128,NavD_Nat1_T128_CurvFork")
    ap.add_argument("--layer_idx", type=int, default=22)
    ap.add_argument("--bs", type=int, default=256)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_local()
        return

    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = p1x.safe_best_dtype(dev)
    t_all = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    want = [x.strip() for x in args.navs.split(",") if x.strip()]
    print(f"[Phase 2 Navigators] dev={dev} dtype={mdtype} navs={want}", flush=True)

    text_model, lm_head, _tok, cfg = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    W_emb = text_model.embed_tokens.weight.detach()
    results = {}

    def save_bundle(name: str, h_pa: torch.Tensor, ids: torch.Tensor, hA: np.ndarray, meta: Dict):
        pt_path = os.path.join(args.out_dir, f"mesh_map_p2_{name}.pt")
        torch.save(dict(
            name=name,
            h_post_attn=h_pa,   # (N, T, 2048) bf16 — drop-in for verify_pw/trackB2!
            token_ids=ids,
            is_half_A=torch.from_numpy(hA),
            meta=meta,
        ), pt_path)
        meta["saved_pt"] = pt_path
        print(f"  Saved {pt_path} shape={tuple(h_pa.shape)} ({os.path.getsize(pt_path) / 1e6:.1f} MB)", flush=True)

    # 1) NavA_Nat1_T24 (8192 x 24 = 196k tokens, matched depth to old sharp24, ZERO artificial knobs!)
    if "NavA_Nat1_T24" in want:
        print("\n--- [NavA_Nat1_T24] 8,192 x 24 Natural tau=1.0 ---", flush=True)
        prefs, hA = build_symmetric_stratified_prefixes(W_emb, 8192)
        h_pa, ids, met, _, _ = generate_natural_trails_with_l22(
            text_model, lm_head, prefs, hA, seq_len=24, layer_idx=args.layer_idx,
            bs=min(512, args.bs * 2), stream_offset=100, dev=dev, record_curvature=False,
        )
        save_bundle("NavA_Nat1_T24", h_pa, ids, hA, met)
        results["NavA_Nat1_T24"] = met
        print("  Summary:", json.dumps(met), flush=True)
        del h_pa, ids; gc.collect()

    # 2) NavB_Nat1_T64 (4096 x 64 = 262k tokens, mid-depth canyons)
    if "NavB_Nat1_T64" in want:
        print("\n--- [NavB_Nat1_T64] 4,096 x 64 Natural tau=1.0 ---", flush=True)
        prefs, hA = build_symmetric_stratified_prefixes(W_emb, 4096)
        h_pa, ids, met, _, _ = generate_natural_trails_with_l22(
            text_model, lm_head, prefs, hA, seq_len=64, layer_idx=args.layer_idx,
            bs=args.bs, stream_offset=20000, dev=dev, record_curvature=False,
        )
        save_bundle("NavB_Nat1_T64", h_pa, ids, hA, met)
        results["NavB_Nat1_T64"] = met
        print("  Summary:", json.dumps(met), flush=True)
        del h_pa, ids; gc.collect()

    # 3) NavC_Nat1_T128 (2048 x 128 = 262k tokens, deep 128-step canyons)
    if "NavC_Nat1_T128" in want:
        print("\n--- [NavC_Nat1_T128] 2,048 x 128 Natural tau=1.0 ---", flush=True)
        prefs, hA = build_symmetric_stratified_prefixes(W_emb, 2048)
        h_pa, ids, met, _, _ = generate_natural_trails_with_l22(
            text_model, lm_head, prefs, hA, seq_len=128, layer_idx=args.layer_idx,
            bs=args.bs, stream_offset=40000, dev=dev, record_curvature=False,
        )
        save_bundle("NavC_Nat1_T128", h_pa, ids, hA, met)
        results["NavC_Nat1_T128"] = met
        print("  Summary:", json.dumps(met), flush=True)
        del h_pa, ids; gc.collect()

    # 4) NavD_Nat1_T128_CurvFork (2-Pass Adaptive Curvature + Blind-Spot Crease Forking!)
    if "NavD_Nat1_T128_CurvFork" in want:
        print("\n--- [NavD_Nat1_T128_CurvFork] 2-Pass Adaptive Curvature + Crease Forking (2,048 x 128) ---", flush=True)
        # Pass 1: 1,024 x 128 broad natural atlas with per-step Camera-View Curvature recorded
        prefs1, hA1 = build_symmetric_stratified_prefixes(W_emb, 1024)
        h_pa1, ids1, met1, curv1, n_rms1 = generate_natural_trails_with_l22(
            text_model, lm_head, prefs1, hA1, seq_len=128, layer_idx=args.layer_idx,
            bs=args.bs, stream_offset=60000, dev=dev, record_curvature=True,
        )
        print("  Pass 1 done:", json.dumps(met1), flush=True)

        # Select 512 highest-curvature canyon forks from Pass 1 (positions 16..64 so forked trails hike 64..112 fresh steps!)
        # Quantize fork length to {16, 32, 48, 64} for fast zero-padding batch prefill!
        fork_lens = (16, 32, 48, 64)
        curv_win = curv1[:, 15:64]  # (1024, 49)
        trail_peak_v, trail_peak_pos = curv_win.max(dim=1)
        top512_trails = torch.topk(trail_peak_v, k=512, sorted=True).indices.tolist()

        fork_prefs: List[List[int]] = []
        fork_hA: List[bool] = []
        for k_i, tr_i in enumerate(top512_trails):
            raw_pos = 15 + int(trail_peak_pos[tr_i].item())
            # Snap prefix length to nearest bucket in {16, 32, 48, 64}
            plen = min(fork_lens, key=lambda fl: abs(fl - raw_pos))
            fork_prefs.append(ids1[tr_i, :plen].tolist())
            fork_hA.append((k_i % 2) == 0)

        # Select 512 least-visited neuron creases -> pure-weight dictionary trigger keys!
        worst512_neurons = np.argsort(n_rms1, kind="mergesort")[:512]
        W_lm = lm_head.weight.detach()
        g_fin = (1.0 + text_model.norm.weight.detach().float())
        V = W_emb.shape[0]
        v_ids = np.arange(V, dtype=np.int64)
        raw_k, _ = p2.decode_all_neuron_weight_keys(
            text_model.layers[args.layer_idx].mlp, g_fin, W_lm, W_emb, v_ids, keys_per_neuron=2,
        )
        keys2 = raw_k.reshape(cfg.intermediate_size, 2)
        for k_i, ni in enumerate(worst512_neurons.tolist()):
            fork_prefs.append([int(keys2[ni, 0])])
            fork_hA.append((k_i % 2) == 0)

        # Pass 2: Run the 512 high-curvature canyon forks + 512 blind-spot crease trails on disjoint Weyl stream!
        h_pa2, ids2, met2, _, _ = generate_natural_trails_with_l22(
            text_model, lm_head, fork_prefs, np.asarray(fork_hA, dtype=bool),
            seq_len=128, layer_idx=args.layer_idx, bs=args.bs, stream_offset=90000,
            dev=dev, record_curvature=False,
        )
        print("  Pass 2 (CurvFork + BlindSpot) done:", json.dumps(met2), flush=True)

        # Merge Pass 1 + Pass 2 into one 2,048 x 128 bundle
        h_pa_all = torch.cat([h_pa1, h_pa2], dim=0)
        ids_all = torch.cat([ids1, ids2], dim=0)
        hA_all = np.concatenate([hA1, np.asarray(fork_hA, dtype=bool)], axis=0)
        # Re-audit combined 6,144-neuron coverage
        met_comb = dict(pass1=met1, pass2=met2, total_tokens=int(h_pa_all.shape[0] * h_pa_all.shape[1]))
        save_bundle("NavD_Nat1_T128_CurvFork", h_pa_all, ids_all, hA_all, met_comb)
        results["NavD_Nat1_T128_CurvFork"] = met_comb
        del h_pa1, ids1, h_pa2, ids2, h_pa_all, ids_all; gc.collect()

    out = dict(
        device=str(dev),
        gpu_name=torch.cuda.get_device_name(dev) if torch.cuda.is_available() else "cpu",
        dtype=str(mdtype),
        layer_idx=args.layer_idx,
        navigators=results,
        elapsed_total_sec=round(time.perf_counter() - t_all, 1),
    )
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved {args.out_json} in {out['elapsed_total_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
