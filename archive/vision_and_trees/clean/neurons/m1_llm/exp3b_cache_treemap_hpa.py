"""Step 1: Cache Exact Certified Draconian Tree-Map Operating Stream (`16,384 x 16`)
& Compact Single-Token Blueprint (`16k` & `32k` snapshots) on Qwen3.5-2B Tree Rung 22.

Reproduces the peer session's exact bit-for-bit `Wide8k x 16 + PureWtATPG8k x 16`
(`0.0` determinism, `0 / 878,185` strong sign flips, `0.9973` directed P2C) in ONE
streaming pass (~3 min on RTX 4000 Ada), saving:
  1. `/tmp/gpu_scratch/m1_llm/draconian_treemap_l22_hpa.pt` (~1.07 GB):
       - `h_post_attn`: (16384, 16, 2048) bfloat16 (exact input to Layer-22 post-attn LN)
       - `is_half_A`:   (16384,) bool (exact Half-A vs Half-B certification split)
       - `is_atpg`:     (16384,) bool (first 8192 wide dictionary, next 8192 pure-weight ATPG)
       - `wp_weight`:   (16384, 16) float32 (exact top-128 live word-picker curvature per token)
       - `parity_check`: exact cross-check against peer session's `draconian_treemap_l22.pt`
  2. `/tmp/gpu_scratch/m1_llm/draconian_treemap_l22_protos.pt` (~380 MB):
       - Compact single-token operating snapshots (`P=16,384` = 1 tok/seq AND `P=32,768` = 2 toks/seq
         spanning ALL 16,384 certified sequences with frozen teacher `l23.self_attn` and exact
         float32 teacher `(h_fin_f32, neg_H_f32, E_w_f32)` so `L-BFGS strong_wolfe` has `0.000000`
         identity loss and ZERO step-0 stalls!).
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1d_cont_temp_rollouts as e1d  # noqa: E402
import exp_draconian_tree_map as dtm  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import llm_common as lc  # noqa: E402


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def stream_and_capture_hpa(
    text_model,
    lm_head,
    W_lm_norm2: torch.Tensor,
    seeds_all: np.ndarray,
    half_is_A_all: np.ndarray,
    seq_len: int,
    acc: dtm.StreamingTreeMapAccumulator,
    bs: int = 128,
    start_seq_offset: int = 0,
    temps=(0.60, 0.80, 1.00, 1.20, 1.40),
    top_p: float = 0.92,
    top_k: int = 128,
    dev: torch.device = torch.device("cuda"),
) -> Dict:
    """Bit-for-bit identical to `exp_draconian_tree_map.stream_wide_short_treemap`,
    while ALSO capturing exact `h_post_attn` (input to `layers[22].post_attention_layernorm`)
    and `wp_weight` on CPU RAM in ONE pass!
    """
    t0 = time.perf_counter()
    N = len(seeds_all)
    d = int(text_model.layers[22].mlp.gate_proj.in_features)
    prime_fracs = flu._prime_sqrt_fracs(256)
    l22_post_ln = text_model.layers[22].post_attention_layernorm
    l22_mlp = text_model.layers[22].mlp

    h_pa_out = torch.empty((N, seq_len, d), dtype=torch.bfloat16, device="cpu")
    wp_w_out = torch.empty((N, seq_len), dtype=torch.float32, device="cpu")

    hook_buf = {}

    def hk_l22_pa_pre(_mod, inp):
        hook_buf["h_pa"] = inp[0][:, -1, :]  # (cur, d)

    def hk_l22_mlp_pre(_mod, inp):
        hook_buf["u22"] = inp[0][:, -1, :]  # (cur, d)

    h0 = l22_post_ln.register_forward_pre_hook(hk_l22_pa_pre)
    h1 = l22_mlp.register_forward_pre_hook(hk_l22_mlp_pre)

    try:
        for st in range(0, N, bs):
            cur = min(bs, N - st)
            seed_toks = torch.from_numpy(seeds_all[st:st + cur]).to(device=dev, dtype=torch.long).unsqueeze(1)
            is_A_batch = torch.from_numpy(half_is_A_all[st:st + cur]).to(device=dev, dtype=torch.bool)
            tau_vec = torch.as_tensor(
                [temps[(start_seq_offset + st + b) % len(temps)] for b in range(cur)],
                device=dev, dtype=torch.float32,
            ).unsqueeze(1)

            cur_in = seed_toks
            pkv = None

            for step in range(seq_len):
                out = text_model(input_ids=cur_in, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                h_last = out.last_hidden_state[:, -1, :]
                logits = lm_head(h_last).float()

                top_vals_raw, top_idx_raw = torch.topk(logits, k=top_k, dim=-1, sorted=True)
                pt_top = F.softmax(top_vals_raw, dim=-1)
                e_n2 = (pt_top * W_lm_norm2[top_idx_raw]).sum(dim=-1)
                W_top = lm_head.weight[top_idx_raw].float()
                ew_top = (pt_top.unsqueeze(-1) * W_top).sum(dim=1)
                tr_f = (e_n2 - ew_top.pow(2).sum(dim=-1)).clamp_min(0.0)
                rms_fin2 = h_last.float().pow(2).mean(dim=-1).clamp_min(1e-6)
                wp_w = tr_f / rms_fin2

                h_pa_out[st:st + cur, step, :] = hook_buf["h_pa"].to(torch.bfloat16).cpu()
                wp_w_out[st:st + cur, step] = wp_w.cpu()

                u22 = hook_buf["u22"]
                a22 = (F.silu(l22_mlp.gate_proj(u22)) * l22_mlp.up_proj(u22)).float()
                acc.add_batch(a22, is_A_batch, wp_w=wp_w)

                if step < seq_len - 1:
                    top_vals = top_vals_raw / tau_vec
                    probs = F.softmax(top_vals, dim=-1)
                    cdf = torch.cumsum(probs, dim=-1)
                    keep = (cdf - probs) < top_p
                    keep[:, 0] = True
                    probs_p = torch.where(keep, probs, torch.zeros_like(probs))
                    probs_p = probs_p / probs_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    cdf_p = torch.cumsum(probs_p, dim=-1)

                    u_vals = np.empty(cur, dtype=np.float32)
                    for b in range(cur):
                        g = start_seq_offset + st + b
                        alpha = prime_fracs[g % len(prime_fracs)]
                        u = math.modf(((g * seq_len + step + 1) * alpha + 0.314159265))[0]
                        u_vals[b] = min(max(u, 1e-6), 1.0 - 1e-6)
                    u_t = torch.from_numpy(u_vals).to(device=dev, dtype=torch.float32).unsqueeze(1)
                    pick_pos = (cdf_p < u_t).sum(dim=-1).clamp_max(top_k - 1)
                    nxt = top_idx_raw[torch.arange(cur, device=dev), pick_pos].unsqueeze(1)
                    cur_in = nxt

                del logits, top_vals_raw, top_idx_raw, W_top, ew_top

            del pkv
    finally:
        h0.remove()
        h1.remove()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return dict(
        h_post_attn=h_pa_out,
        wp_weight=wp_w_out,
        sec=round(time.perf_counter() - t0, 2),
    )


@torch.no_grad()
def build_exact_fp32_token_prototypes(
    tail: flu.Qwen35Layer22Tail,
    W_lm: torch.Tensor,
    h_pa_cpu: torch.Tensor,       # (N, T, d) bf16
    is_half_A: torch.Tensor,      # (N,) bool
    wp_w_cpu: torch.Tensor,       # (N, T) fp32
    toks_per_seq: int = 2,
    bs_blk: int = 128,
    tok_chunk: int = 512,
) -> Dict:
    """Build deterministic single-token operating snapshots spanning ALL N=16,384 certified
    sequences, freezing teacher `l23.self_attn` and computing EXACT `fp32` teacher Bregman
    `(h_fin_f32, neg_H_f32, E_w_f32)` so `L-BFGS strong_wolfe` has `0.000000` identity loss!
    """
    t0 = time.perf_counter()
    dev = tail.norm.weight.device
    N, T, d = h_pa_cpu.shape
    P = N * toks_per_seq

    # Deterministic per-sequence curvature quantile picks (zero randomness!)
    # For toks_per_seq=1 -> pick the median-high (rank 11/16) or top-curvature token?
    # Better: partition T=16 into `toks_per_seq` equal curvature bins and pick bin representative!
    pos_tb = torch.arange(T, dtype=torch.float32) * 1e-9
    order = torch.argsort(wp_w_cpu + pos_tb.unsqueeze(0), dim=1)  # (N, T)
    bins = np.array_split(np.arange(T), toks_per_seq)
    pick_ranks = [int(b[-1]) if bi == len(bins) - 1 else int(b[len(b) // 2]) for bi, b in enumerate(bins)]
    pick_pos = order[:, pick_ranks]  # (N, toks_per_seq)

    tail_f = copy.deepcopy(tail).to(device=dev, dtype=torch.float32).eval()
    cos, sin = tail_f.get_rope(T, dev, torch.float32)

    sel_u22 = torch.empty((P, d), dtype=torch.float16)
    sel_h23f = torch.empty((P, d), dtype=torch.float16)
    sel_half_A = torch.empty(P, dtype=torch.bool)
    sel_seq = torch.empty(P, dtype=torch.int32)
    h_fin_f32 = torch.empty((P, d), dtype=torch.float32)

    ptr = 0
    for st in range(0, N, bs_blk):
        ed = min(N, st + bs_blk)
        B = ed - st
        hb = h_pa_cpu[st:ed].to(device=dev, dtype=torch.float32)
        u22 = tail_f.l22_post_attn_ln(hb)
        mlp22_out = tail_f.l22_mlp(u22)
        h22 = hb + mlp22_out
        att23_out = tail_f.l23.self_attn(tail_f.l23.input_layernorm(h22), cos, sin)
        h23_fixed = hb + att23_out  # exact teacher anchor so h23_mid = h23_fixed + mlp22_cand(u22)!
        # Gather selected token positions per sequence
        pp = pick_pos[st:ed].to(dev)  # (B, K)
        b_idx = torch.arange(B, device=dev).unsqueeze(1).expand(B, toks_per_seq)
        u_sel = u22[b_idx, pp].reshape(B * toks_per_seq, d)
        anc_sel = h23_fixed[b_idx, pp].reshape(B * toks_per_seq, d)
        # Recompute exact teacher h_fin_f32 directly from saved fp16 (u_sel, anc_sel) so identity == 0.000000!
        u_q = u_sel.to(torch.float16)
        anc_q = anc_sel.to(torch.float16)
        h23_mid = anc_q.float() + tail_f.l22_mlp(u_q.float())
        h23 = h23_mid + tail_f.l23.mlp(tail_f.l23.post_attention_layernorm(h23_mid))
        hf = tail_f.norm(h23)

        cnt = B * toks_per_seq
        sel_u22[ptr:ptr + cnt] = u_q.cpu()
        sel_h23f[ptr:ptr + cnt] = anc_q.cpu()
        h_fin_f32[ptr:ptr + cnt] = hf.cpu()
        sel_half_A[ptr:ptr + cnt] = is_half_A[st:ed].unsqueeze(1).expand(B, toks_per_seq).reshape(cnt)
        sel_seq[ptr:ptr + cnt] = torch.arange(st, ed, dtype=torch.int32).unsqueeze(1).expand(B, toks_per_seq).reshape(cnt)
        ptr += cnt

    del tail_f
    torch.cuda.empty_cache()

    W_lm_f32 = W_lm.to(device=dev, dtype=torch.float32)
    V_tot = W_lm_f32.shape[0]
    neg_H_f32 = torch.empty(P, dtype=torch.float32)
    E_w_f32 = torch.empty((P, d), dtype=torch.float32)
    for st in range(0, P, tok_chunk):
        ed = min(P, st + tok_chunk)
        hc = h_fin_f32[st:ed].to(dev)
        zt = F.linear(hc, W_lm_f32)
        lse = torch.logsumexp(zt, dim=-1, keepdim=True)
        pt = (zt - lse).exp()
        ew = torch.zeros((ed - st, d), device=dev, dtype=torch.float32)
        for v0 in range(0, V_tot, 32768):
            v1 = min(V_tot, v0 + 32768)
            ew += pt[:, v0:v1] @ W_lm_f32[v0:v1]
        neg_H_f32[st:ed] = ((hc * ew).sum(dim=-1) - lse.squeeze(-1)).cpu()
        E_w_f32[st:ed] = ew.cpu()
        del zt, lse, pt, ew
    del W_lm_f32
    torch.cuda.empty_cache()

    # Exact identity verification on first 256 prototypes
    hc0 = h_fin_f32[:256].to(dev)
    W_lm_f32 = W_lm.to(device=dev, dtype=torch.float32)
    z0 = F.linear(hc0, W_lm_f32)
    id_err = float((neg_H_f32[:256].to(dev) + torch.logsumexp(z0, dim=-1) - (hc0 * E_w_f32[:256].to(dev)).sum(dim=-1)).abs().max().item())
    del W_lm_f32, z0

    return dict(
        u22=sel_u22,
        h23_fixed=sel_h23f,
        h_fin_f32=h_fin_f32,
        neg_H_f32=neg_H_f32,
        E_w_f32=E_w_f32,
        is_half_A=sel_half_A,
        seq_id=sel_seq,
        toks_per_seq=toks_per_seq,
        n_proto=P,
        id_max_err=round(id_err, 8),
        sec=round(time.perf_counter() - t0, 2),
    )


def run_smoke_local(args):
    t0 = time.time()
    set_exact_det()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    tail = pack["tail"]
    h_det = pack["h_det_128"][:16, :16, :].to(torch.bfloat16)  # (16, 16, d)
    is_A = torch.tensor([(i % 2) == 0 for i in range(16)], dtype=torch.bool)
    wp_w = torch.linspace(0.5, 2.0, 16 * 16).view(16, 16)
    d = tail.norm.weight.shape[0]
    W_lm_dummy = torch.randn((512, d), device=dev, dtype=dtype) * 0.05

    p1 = build_exact_fp32_token_prototypes(tail, W_lm_dummy, h_det, is_A, wp_w, toks_per_seq=2, bs_blk=8, tok_chunk=16)
    p2 = build_exact_fp32_token_prototypes(tail, W_lm_dummy, h_det, is_A, wp_w, toks_per_seq=2, bs_blk=8, tok_chunk=16)
    diff = float((p1["E_w_f32"] - p2["E_w_f32"]).abs().max().item())
    assert diff == 0.0 and p1["id_max_err"] < 1e-5, f"diff={diff} id_err={p1['id_max_err']}"
    print(f"[exp3b-smoke] OK! P={p1['n_proto']} id_max_err={p1['id_max_err']:.2e} det_diff={diff:.1e} in {time.time()-t0:.2f}s", flush=True)


def run_cluster(args):
    t0 = time.time()
    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = args.data_dir
    print(f"[exp3b] CACHE CERTIFIED DRACONIAN TREE-MAP STREAM | dev={dev} dtype={mdtype}", flush=True)

    bundle = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(bundle["model_dir"], dtype=mdtype, dev=str(dev))
    v_ids = e1d.usable_vocab_ids(cfg, tok)
    clusters = e1d.build_weight_clusters_embed(text_model.embed_tokens.weight, v_ids, n_clusters=256, dev=str(dev))
    W_lm_norm2 = lm_head.weight.float().pow(2).sum(dim=-1)
    M22 = text_model.layers[22].mlp.gate_proj.out_features
    M23 = text_model.layers[23].mlp.gate_proj.out_features
    g_fin = 1.0 + text_model.norm.weight.float()

    # 1. Exact determinism check on 16 seqs x 16 toks
    chk_s = e1d.pick_cluster_stratified_seeds(clusters, 16, start_seq=0)
    chk_h = np.asarray([(i % 2) == 0 for i in range(16)], dtype=bool)
    r1 = stream_and_capture_hpa(text_model, lm_head, W_lm_norm2, chk_s, chk_h, 16, dtm.StreamingTreeMapAccumulator(M22, M23, dev=dev, track_p2c=False), bs=16, dev=dev)
    r2 = stream_and_capture_hpa(text_model, lm_head, W_lm_norm2, chk_s, chk_h, 16, dtm.StreamingTreeMapAccumulator(M22, M23, dev=dev, track_p2c=False), bs=16, dev=dev)
    det_diff = float((r1["h_post_attn"].float() - r2["h_post_attn"].float()).abs().max().item())
    assert det_diff == 0.0, f"Determinism failed: {det_diff}"
    print(f"  [Determinism OK] h_post_attn max_diff={det_diff:.1e}", flush=True)
    del r1, r2

    # 2. Wide 8,192 x 16
    acc = dtm.StreamingTreeMapAccumulator(M22, M23, dev=dev, track_p2c=False)
    seeds_w = e1d.pick_cluster_stratified_seeds(clusters, 8192, start_seq=0)
    hA_w = np.asarray([(i % 2) == 0 for i in range(8192)], dtype=bool)
    out_w = stream_and_capture_hpa(text_model, lm_head, W_lm_norm2, seeds_w, hA_w, 16, acc, bs=128, start_seq_offset=0, dev=dev)
    g_8k = acc.get_grams()
    sib_8k, rc_8k = dtm.certify_sibling_tree_map(g_8k["G_A"], g_8k["G_B"], acc.fire_A, acc.fire_B)
    print(f"  [Wide 8192x16] {out_w['sec']}s | corr={sib_8k['global_offdiag_corr']} flips(>0.15)={sib_8k['sign_flips_gt15']}", flush=True)

    # 3. Pure-Weight ATPG 8,192 x 16 (EXACT same selection as exp_draconian_tree_map.py!)
    unconv_idx = np.where(rc_8k < 0.99)[0]
    order_worst = np.argsort(rc_8k)
    n_target = min(max(len(unconv_idx), 512), 1024)
    target_neurons = order_worst[:n_target].tolist()
    atpg_seeds, atpg_hA = dtm.decode_pure_weight_atpg_keys(
        text_model.layers[22].mlp, g_fin.to(dev), lm_head.weight, text_model.embed_tokens.weight,
        v_ids, target_neurons, keys_per_neuron=8,
    )
    out_a = stream_and_capture_hpa(text_model, lm_head, W_lm_norm2, atpg_seeds, atpg_hA, 16, acc, bs=128, start_seq_offset=100000, dev=dev)
    g_16k = acc.get_grams()
    sib_16k, _ = dtm.certify_sibling_tree_map(g_16k["G_A"], g_16k["G_B"], acc.fire_A, acc.fire_B)
    print(f"  [+ATPG 8192x16] {out_a['sec']}s | corr={sib_16k['global_offdiag_corr']} flips(>0.15)={sib_16k['sign_flips_gt15']} min_row={sib_16k['per_neuron_row_corr_min']}", flush=True)

    h_pa_all = torch.cat([out_w["h_post_attn"], out_a["h_post_attn"]], dim=0)   # (16384, 16, d) bf16
    wp_w_all = torch.cat([out_w["wp_weight"], out_a["wp_weight"]], dim=0)       # (16384, 16) fp32
    is_A_all = torch.from_numpy(np.concatenate([hA_w, atpg_hA])).to(torch.bool)
    is_atpg_all = torch.zeros(len(h_pa_all), dtype=torch.bool)
    is_atpg_all[8192:] = True

    # Unload full model & verify single-source parity with peer session's draconian_treemap_l22.pt!
    G_A_stream = g_16k["G_A"].cpu()
    G_B_stream = g_16k["G_B"].cpu()
    del text_model, lm_head, acc, out_w, out_a, g_8k, g_16k
    torch.cuda.empty_cache()

    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)

    # Recompute Gram straight from saved h_post_attn to confirm 0.0 single-source parity!
    G_re_A = flu.compute_raw_gram_fast(tail, h_pa_all[is_A_all], bs=256).cpu()
    G_re_B = flu.compute_raw_gram_fast(tail, h_pa_all[~is_A_all], bs=256).cpu()
    stream_vs_hpa_diff = max(
        float((G_re_A - G_A_stream).abs().max().item()),
        float((G_re_B - G_B_stream).abs().max().item()),
    )

    peer_path = os.path.join(base, "draconian_treemap_l22.pt")
    peer_diff = None
    if os.path.exists(peer_path):
        peer = torch.load(peer_path, map_location="cpu", weights_only=False)
        dA = float((G_A_stream - peer["G_flat_A"].float()).abs().max().item())
        dB = float((G_B_stream - peer["G_flat_B"].float()).abs().max().item())
        cA = float(F.cosine_similarity(G_A_stream.reshape(1, -1), peer["G_flat_A"].float().reshape(1, -1)).item())
        cB = float(F.cosine_similarity(G_B_stream.reshape(1, -1), peer["G_flat_B"].float().reshape(1, -1)).item())
        peer_diff = dict(max_diff_A=round(dA, 7), max_diff_B=round(dB, 7), cos_A=round(cA, 7), cos_B=round(cB, 7))
        print(f"  [Peer TreeMap Parity] {peer_diff} | stream_vs_hpa_diff={stream_vs_hpa_diff:.2e}", flush=True)
        del peer

    hpa_path = os.path.join(base, "draconian_treemap_l22_hpa.pt")
    torch.save(dict(
        h_post_attn=h_pa_all,
        wp_weight=wp_w_all,
        is_half_A=is_A_all,
        is_atpg=is_atpg_all,
        G_flat_A=G_re_A,
        G_flat_B=G_re_B,
        G_flat_full=0.5 * (G_re_A + G_re_B),
        sibling_cert=sib_16k,
        determinism_max_diff=det_diff,
        stream_vs_hpa_diff=stream_vs_hpa_diff,
        peer_parity=peer_diff,
    ), hpa_path)
    print(f"  Saved certified h_post_attn -> {hpa_path} ({os.path.getsize(hpa_path)/1e6:.1f} MB)", flush=True)

    # 4. Build Compact Single-Token Prototypes (P=16,384 = 1/seq AND P=32,768 = 2/seq) with exact fp32 Bregman!
    proto_16k = build_exact_fp32_token_prototypes(tail, W_lm, h_pa_all, is_A_all, wp_w_all, toks_per_seq=1, bs_blk=128, tok_chunk=512)
    print(f"  [Proto 16k] {proto_16k['sec']}s | id_max_err={proto_16k['id_max_err']:.2e}", flush=True)
    proto_32k = build_exact_fp32_token_prototypes(tail, W_lm, h_pa_all, is_A_all, wp_w_all, toks_per_seq=2, bs_blk=128, tok_chunk=512)
    print(f"  [Proto 32k] {proto_32k['sec']}s | id_max_err={proto_32k['id_max_err']:.2e}", flush=True)

    proto_path = os.path.join(base, "draconian_treemap_l22_protos.pt")
    torch.save(dict(proto_16k=proto_16k, proto_32k=proto_32k), proto_path)
    print(f"  Saved compact single-token prototypes -> {proto_path} ({os.path.getsize(proto_path)/1e6:.1f} MB)", flush=True)

    summary = dict(
        device=str(dev),
        dtype=str(mdtype),
        n_seqs=int(len(h_pa_all)),
        seq_len=16,
        determinism_max_diff=det_diff,
        stream_vs_hpa_diff=round(stream_vs_hpa_diff, 8),
        peer_parity=peer_diff,
        sibling_cert_16k=sib_16k,
        proto_16k_meta=dict(n_proto=proto_16k["n_proto"], id_max_err=proto_16k["id_max_err"], sec=proto_16k["sec"]),
        proto_32k_meta=dict(n_proto=proto_32k["n_proto"], id_max_err=proto_32k["id_max_err"], sec=proto_32k["sec"]),
        elapsed_sec=round(time.time() - t0, 1),
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[exp3b] ALL DONE in {summary['elapsed_sec']}s -> {args.out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/m1_llm/exp3b_cache_treemap_hpa.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_local(args)
    else:
        run_cluster(args)


if __name__ == "__main__":
    main()
