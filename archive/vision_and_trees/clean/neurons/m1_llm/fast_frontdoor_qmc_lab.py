"""ResNet-Adapted Zero-Decoding Front-Door Deterministic Probing Lab (Qwen3.5-2B, Layer 22).

Adapts ResNet's proven `DetB` multi-scale front-door QMC + `Engine B2` deterministic probing directly to
Qwen3.5-2B WITHOUT slow 128-step autoregressive decoding and WITHOUT brute-force scaling `N`:
  - Uses our permanent zero-approximation fast exact-KL cache (`fast_l22_cache.pt` + `fast_l22_test_kl_cache.pt`)
    -> grades ALL 5 cuts x 5 suites in ~12 seconds per candidate!
  - Tests 5 pure-weights, zero-seed (`0.0` diff), ZERO-external-text, ZERO-decoding parallel front-door engines:
      1. `Det_Front_MultiScale_ContQMC`:  Exact 1-to-1 ResNet `qmc_multiscale_x0` analog in `embed_tokens` subspace
                                          `(mu_E, S_E)` fed straight into Layer 0 (`inputs_embeds`, 1 parallel pass!).
      2. `Det_Front_Discrete_MS_Walk`:    Multi-scale continuous QMC snapped to exact discrete `embed_tokens` rows
                                          (smooth semantic clusters + crisp transitions, 1 parallel pass!).
      3. `Det_Front_Motif_Induction`:     Attention-sink BOS + multi-scale recurring motifs + semantic neighbors
                                          (wakes up induction/copying heads & DeltaNet memory in 1 parallel pass!).
      4. `Det_Front_BOS_Strided`:         Control: uniform strided vocab with built-in BOS attention-sink token.
      5. `Det_Front_Cont_Plus_Motif`:     Neutral 50/50 union of Continuous Multi-Scale QMC + Discrete Motif Induction.
  - Also benchmarks `Ref_Raw_MixedText_256`, `Ref_Raw_Rollout_512`, `Ref_Raw_Rollout_64`, and verifies:
      * Exact `0.0` run1==run2 determinism
      * Exact `N=128 -> N=256` convergence (`corr`, `MAE`, sign flips!)
      * `0.15s` Layer-23 hidden-state proxy correlation vs EXACT 248,320-vocab KL!
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_common as lc  # noqa: E402
from exp1b_frontdoor_det_wiring import (  # noqa: E402
    make_det_vocab_strided,
    summarize_suite_scores,
    usable_vocab_ids,
)
from fast_corridor_lab import extract_u_corridor, fast_eval_h23_proxy  # noqa: E402

SUITES = ("prose", "code", "math", "foreign_struct", "weird_stress")
CUTS = ("c2p", "c12p", "c37p", "c50p", "c75p")


@torch.no_grad()
def forward_embeds_to_layer22(text_model, embeds_cpu: torch.Tensor, layer_idx: int = 22, bs: int = 8):
    """Run frozen `layers[0..layer_idx-1]` + `layers[layer_idx]` token-mixer ONCE on continuous `inputs_embeds`!"""
    N, T, d = embeds_cpu.shape
    dev = next(text_model.parameters()).device
    mdtype = next(text_model.parameters()).dtype
    if dev.type == "cuda" and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 14.0):
        bs = min(bs, 2)
    out_list = []
    for i in range(0, N, bs):
        h = embeds_cpu[i:i + bs].to(device=dev, dtype=mdtype)
        B = h.shape[0]
        text_pos, pos_emb, masks = lc.make_qwen35_pos_and_masks(text_model, B, T, mdtype, dev=dev)
        for li in range(layer_idx):
            blk = text_model.layers[li]
            h = blk(
                h,
                position_embeddings=pos_emb,
                attention_mask=masks[text_model.config.layer_types[li]],
                position_ids=text_pos,
                use_cache=False,
            )
        blk_cut = text_model.layers[layer_idx]
        res = h
        hn = blk_cut.input_layernorm(h)
        if blk_cut.block_type == "linear_attention":
            hm = blk_cut.linear_attn(hidden_states=hn, cache_params=None, attention_mask=masks["linear_attention"])
        else:
            hm, _ = blk_cut.self_attn(
                hidden_states=hn,
                attention_mask=masks["full_attention"],
                position_ids=text_pos,
                past_key_values=None,
                position_embeddings=pos_emb,
            )
        out_list.append((res + hm).to(dtype=torch.float16).cpu())
    return torch.cat(out_list, dim=0)


@torch.no_grad()
def build_embed_geometry(text_model, v_ids: np.ndarray, dev: str):
    """Extract exact `(mu_E, S_E, mean_norm, E_dict, dict_ids)` purely from frozen `embed_tokens.weight`."""
    W_emb = text_model.embed_tokens.weight.detach()  # (V, d)
    V_use = len(v_ids)
    # Deterministic strided sample of 16,384 usable vocab embeddings for exact O(1) covariance & discrete dictionary
    step = max(1, V_use // 16384)
    dict_ids = v_ids[::step][:16384]
    E_sub = W_emb[torch.as_tensor(dict_ids, dtype=torch.long, device=dev)].float()  # (M_d, d)
    mu_E = E_sub.mean(dim=0)
    Ec = E_sub - mu_E.unsqueeze(0)
    Cov_E = (Ec.T @ Ec) / float(len(E_sub))
    Cov_E = 0.5 * (Cov_E + Cov_E.T)
    ev, V = torch.linalg.eigh(Cov_E.double())
    S_E = (V * ev.clamp_min(1e-10).sqrt().unsqueeze(0)).float()  # (d, d)
    mean_rms = float(E_sub.pow(2).mean(dim=-1).sqrt().mean().item())
    E_dict_norm = F.normalize(E_sub, dim=-1)  # (M_d, d)
    return mu_E, S_E, mean_rms, E_dict_norm, torch.as_tensor(dict_ids, dtype=torch.long, device=dev)


@torch.no_grad()
def make_multiscale_embed_qmc(
    text_model,
    mu_E: torch.Tensor,
    S_E: torch.Tensor,
    mean_rms: float,
    sink_tok_id: int,
    n_seqs: int,
    seq_len: int,
    start_seq: int = 0,
    dev: str = lc.DEV,
) -> torch.Tensor:
    """Exact 1-to-1 ResNet `qmc_multiscale_x0_batch` analog in `embed_tokens` space (ZERO random seeds!).

    Combines 3 deterministic temporal scales per sequence:
      - White token-level (crisp transitions)
      - Medium-scale (4-token phrase smooth)
      - Long-scale (16-token topic drift)
    Mapped cleanly into `embed_tokens` geometry `(mu_E, S_E)` + exact model sink token at `t=0`!
    """
    d = mu_E.shape[0]
    St = S_E.T.contiguous()
    e_sink = text_model.embed_tokens.weight[sink_tok_id].detach().float()  # (d,)
    out = torch.empty((n_seqs, seq_len, d), dtype=torch.float16)

    bs = 32
    for i in range(0, n_seqs, bs):
        cur = min(bs, n_seqs - i)
        s0 = start_seq + i
        # Scale 1: crisp token-local QMC
        z1 = lc.qmc_normal_tensor(s0 * seq_len, cur * seq_len, d, dev=dev).view(cur, seq_len, d)
        # Scale 2: 4-token phrase smooth
        t4 = max(2, seq_len // 4)
        z2_r = lc.qmc_normal_tensor(10_000_000 + s0 * t4, cur * t4, d, dev=dev).view(cur, t4, d)
        z2 = F.interpolate(z2_r.permute(0, 2, 1), size=seq_len, mode="linear", align_corners=False).permute(0, 2, 1)
        # Scale 3: 16-token topic smooth
        t16 = max(2, seq_len // 16)
        z3_r = lc.qmc_normal_tensor(20_000_000 + s0 * t16, cur * t16, d, dev=dev).view(cur, t16, d)
        z3 = F.interpolate(z3_r.permute(0, 2, 1), size=seq_len, mode="linear", align_corners=False).permute(0, 2, 1)

        # Normalize each temporal scale to unit variance before equal 1/3 blend
        z2 = z2 / z2.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        z3 = z3 / z3.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        z = (z1 + z2 + z3) / math.sqrt(3.0)

        emb = mu_E.view(1, 1, d) + torch.matmul(z, St)
        # Match exact per-token RMS of frozen `embed_tokens.weight`
        emb = emb * (mean_rms / emb.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6))
        emb[:, 0, :] = e_sink.unsqueeze(0)
        out[i:i + cur] = emb.half().cpu()
    return out


@torch.no_grad()
def make_discrete_ms_walk_ids(
    mu_E: torch.Tensor,
    S_E: torch.Tensor,
    E_dict_norm: torch.Tensor,
    dict_ids: torch.Tensor,
    sink_tok_id: int,
    n_seqs: int,
    seq_len: int,
    start_seq: int = 0,
    dev: str = lc.DEV,
) -> torch.Tensor:
    """Snap multi-scale continuous QMC trajectories cleanly to exact discrete rows of `embed_tokens.weight`!

    Cycles deterministically through top-8 semantic neighbors `(rank = t % 8)` so consecutive tokens stay
    in coherent semantic neighborhoods WITHOUT collapsing into identical repeated tokens!
    """
    d = mu_E.shape[0]
    St = S_E.T.contiguous()
    ids_out = torch.empty((n_seqs, seq_len), dtype=torch.long)
    bs = 16
    for i in range(0, n_seqs, bs):
        cur = min(bs, n_seqs - i)
        s0 = start_seq + i
        # Smooth multi-scale topic + phrase trajectory
        t4 = max(2, seq_len // 4)
        t16 = max(2, seq_len // 16)
        z1 = lc.qmc_normal_tensor(30_000_000 + s0 * seq_len, cur * seq_len, d, dev=dev).view(cur, seq_len, d)
        z2 = F.interpolate(
            lc.qmc_normal_tensor(40_000_000 + s0 * t4, cur * t4, d, dev=dev).view(cur, t4, d).permute(0, 2, 1),
            size=seq_len, mode="linear", align_corners=False,
        ).permute(0, 2, 1)
        z3 = F.interpolate(
            lc.qmc_normal_tensor(50_000_000 + s0 * t16, cur * t16, d, dev=dev).view(cur, t16, d).permute(0, 2, 1),
            size=seq_len, mode="linear", align_corners=False,
        ).permute(0, 2, 1)
        # Emphasize phrase + topic coherence so semantic neighborhoods stay realistic across tokens!
        z = 0.35 * z1 + 0.55 * z2 + 0.75 * z3
        emb = F.normalize(mu_E.view(1, 1, d) + torch.matmul(z, St), dim=-1)  # (cur, T, d)
        # Exact cosine similarity against 16,384 vocab dictionary -> top-8 nearest tokens
        sims = torch.matmul(emb.reshape(-1, d), E_dict_norm.T)  # (cur*T, M_d)
        top8 = sims.topk(k=8, dim=-1).indices.view(cur, seq_len, 8)
        rank_t = (torch.arange(seq_len, device=dev) + torch.arange(s0, s0 + cur, device=dev).unsqueeze(1)) % 8
        chosen_pos = top8.gather(-1, rank_t.unsqueeze(-1)).squeeze(-1)
        chosen_ids = dict_ids[chosen_pos]
        chosen_ids[:, 0] = sink_tok_id
        ids_out[i:i + cur] = chosen_ids.cpu()
    return ids_out


@torch.no_grad()
def make_motif_induction_ids(
    E_dict_norm: torch.Tensor,
    dict_ids: torch.Tensor,
    sink_tok_id: int,
    n_seqs: int,
    seq_len: int,
    start_seq: int = 0,
    dev: str = lc.DEV,
) -> torch.Tensor:
    """Deterministic Attention-Sink + Semantic-Cluster + Recurring-Motif Sequences (ZERO Decoding, ZERO Text!).

    Directly activates Transformer induction/copying heads & DeltaNet associative memory:
      - `t=0`: exact built-in model sink token
      - Builds a deterministic semantic local cluster (top-24 nearest `embed_tokens` neighbors of a prime-strided
        anchor token) + deterministic recurring 3-to-8 token motifs interspersed with fresh cluster/cross-topic spans!
    """
    M_d = len(dict_ids)
    # Precompute top-24 semantic neighbors for anchor tokens on the fly (blazingly fast!)
    stride = 7919
    ids_out = torch.empty((n_seqs, seq_len), dtype=torch.long)
    d_cpu = dict_ids.cpu().numpy()

    bs = 64
    for i in range(0, n_seqs, bs):
        cur = min(bs, n_seqs - i)
        s_idx = torch.arange(start_seq + i, start_seq + i + cur, device=dev)
        anc1 = (s_idx * stride + 17) % M_d
        anc2 = (s_idx * (stride + 104) + 523) % M_d
        # Top-32 semantic neighbors around two anchors per sequence (pure embed_tokens cosine geometry!)
        nb1 = torch.matmul(E_dict_norm[anc1], E_dict_norm.T).topk(k=32, dim=-1).indices.cpu().numpy()
        nb2 = torch.matmul(E_dict_norm[anc2], E_dict_norm.T).topk(k=32, dim=-1).indices.cpu().numpy()

        for b in range(cur):
            seq_idx = start_seq + i + b
            pool1 = d_cpu[nb1[b]]
            pool2 = d_cpu[nb2[b]]
            seq = np.empty(seq_len, dtype=np.int64)
            seq[0] = sink_tok_id
            # Deterministic recurring motif length (4..10) + mix of pool1, pool2, and motif copies (wakes up induction!)
            m_len = 4 + (seq_idx % 7)
            motif_a = [pool1[(seq_idx * 3 + k * 5) % 32] for k in range(m_len)]
            motif_b = [pool2[(seq_idx * 7 + k * 3) % 32] for k in range(m_len)]
            t = 1
            blk_k = 0
            while t < seq_len:
                mode = (seq_idx + blk_k) % 4
                if mode == 0:
                    # Insert recurring motif A (with 1-token variation)
                    for k in range(m_len):
                        if t >= seq_len:
                            break
                        seq[t] = motif_a[k] if (k != (blk_k % m_len)) else pool1[(blk_k * 7 + k) % 32]
                        t += 1
                elif mode == 1:
                    # Semantic cluster A walk
                    for k in range(m_len):
                        if t >= seq_len:
                            break
                        seq[t] = pool1[(blk_k * 11 + k * 3 + seq_idx) % 32]
                        t += 1
                elif mode == 2:
                    # Recurring motif B
                    for k in range(m_len):
                        if t >= seq_len:
                            break
                        seq[t] = motif_b[k]
                        t += 1
                else:
                    # Cross-topic bridge between cluster A and B
                    for k in range(m_len):
                        if t >= seq_len:
                            break
                        seq[t] = pool2[(blk_k * 5 + k * 7 + seq_idx) % 32] if (k % 2 == 0) else pool1[(blk_k * 3 + k * 13) % 32]
                        t += 1
                blk_k += 1
            ids_out[i + b] = torch.from_numpy(seq)
    return ids_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--rollout_probes", default="/tmp/gpu_scratch/m1_llm/det_local_cone_probes.pt")
    ap.add_argument("--diag_probes", default="/tmp/gpu_scratch/m1_llm/diag_mixed_probes.pt")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--n_seqs", type=int, default=256)
    args = ap.parse_args()

    t0 = time.time()
    lc.set_exact_determinism(True)
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    p_rol = torch.load(args.rollout_probes, map_location="cpu", weights_only=False)
    p_dg = torch.load(args.diag_probes, map_location="cpu", weights_only=False)
    layer_idx = int(bundle["layer_idx"])
    seq_len = int(bundle["seq_len"])

    print(f"=== ResNet-Adapted Front-Door Zero-Decoding Probing Lab | layer={layer_idx} | N={args.n_seqs} ===", flush=True)
    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(bundle["model_dir"], dtype=lc.DEFAULT_DTYPE, dev=lc.DEV)
    mdtype = next(text_model.parameters()).dtype
    M = int(cfg.intermediate_size)
    blk_cut = text_model.layers[layer_idx]
    blk_cut._parent_tm = text_model
    blk_next = text_model.layers[layer_idx + 1]
    mlp22 = blk_cut.mlp

    # Load permanent fast test caches (0s early-layer pass!)
    cached_test = torch.load(os.path.join(args.out_dir, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    fk = torch.load(os.path.join(args.out_dir, "fast_l22_test_kl_cache.pt"), map_location="cpu", weights_only=False)
    teacher_test = fk["teacher_test"]
    z_kls = fk["z_kls"]

    # Built-in model sink token (eos / im_start from tokenizer config — zero external text!)
    sink_id = int(tok.bos_token_id if tok.bos_token_id is not None else (tok.eos_token_id if tok.eos_token_id is not None else 0))
    v_ids = usable_vocab_ids(cfg, tok)
    print(f"Built-in sink_id={sink_id} | usable_vocab={len(v_ids)}", flush=True)

    # Extract pure-weight `embed_tokens` geometry ONCE
    mu_E, S_E, mean_rms, E_dict_norm, dict_ids = build_embed_geometry(text_model, v_ids, dev=lc.DEV)

    # 1) Generate ALL 4 Zero-Decoding Front-Door Probes & run ONE parallel pass through frozen Layers 0..21!
    timings = {}

    ts = time.time()
    emb_ms = make_multiscale_embed_qmc(text_model, mu_E, S_E, mean_rms, sink_id, args.n_seqs, seq_len, start_seq=0, dev=lc.DEV)
    # Bit-for-bit determinism check on exact same batch size (bs=32)
    emb_ms_chk = make_multiscale_embed_qmc(text_model, mu_E, S_E, mean_rms, sink_id, min(32, args.n_seqs), seq_len, start_seq=0, dev=lc.DEV)
    det_diff_ms = float((emb_ms[: min(32, args.n_seqs)] - emb_ms_chk).abs().max().item())
    assert det_diff_ms == 0.0, f"Non-deterministic MultiScale Embed QMC: {det_diff_ms}"
    h_pa_cont = forward_embeds_to_layer22(text_model, emb_ms, layer_idx=layer_idx, bs=8)
    timings["Det_Front_MultiScale_ContQMC"] = round(time.time() - ts, 1)
    print(f"  [1/4] Det_Front_MultiScale_ContQMC ({args.n_seqs} seqs) done in {timings['Det_Front_MultiScale_ContQMC']}s (det_diff={det_diff_ms:.1e})", flush=True)
    del emb_ms, emb_ms_chk

    ts = time.time()
    ids_walk = make_discrete_ms_walk_ids(mu_E, S_E, E_dict_norm, dict_ids, sink_id, args.n_seqs, seq_len, start_seq=0, dev=lc.DEV)
    h_pa_walk, _ = lc.forward_to_layer_post_attn(text_model, ids_walk, layer_idx=layer_idx, bs=8)
    timings["Det_Front_Discrete_MS_Walk"] = round(time.time() - ts, 1)
    print(f"  [2/4] Det_Front_Discrete_MS_Walk   ({args.n_seqs} seqs) done in {timings['Det_Front_Discrete_MS_Walk']}s", flush=True)

    ts = time.time()
    ids_motif = make_motif_induction_ids(E_dict_norm, dict_ids, sink_id, args.n_seqs, seq_len, start_seq=0, dev=lc.DEV)
    h_pa_motif, _ = lc.forward_to_layer_post_attn(text_model, ids_motif, layer_idx=layer_idx, bs=8)
    timings["Det_Front_Motif_Induction"] = round(time.time() - ts, 1)
    print(f"  [3/4] Det_Front_Motif_Induction    ({args.n_seqs} seqs) done in {timings['Det_Front_Motif_Induction']}s", flush=True)

    ts = time.time()
    ids_str = make_det_vocab_strided(v_ids, args.n_seqs, seq_len, start_seq=0)
    ids_str[:, 0] = sink_id
    h_pa_str, _ = lc.forward_to_layer_post_attn(text_model, ids_str, layer_idx=layer_idx, bs=8)
    timings["Det_Front_BOS_Strided"] = round(time.time() - ts, 1)
    print(f"  [4/4] Det_Front_BOS_Strided        ({args.n_seqs} seqs) done in {timings['Det_Front_BOS_Strided']}s", flush=True)

    # Free layers 0..21 IMMEDIATELY -> zero linear_attention from here on!
    lc.offload_early_layers_after_cache_(text_model, layer_idx=layer_idx)

    # Precompute Z MSEs for 0.15s proxy audit
    z_mses = {}
    for cn in CUTS:
        mZ = lc.make_Z_mlp(mlp22, bundle["cuts"][cn]["D"])
        z_mses[cn] = {sn: fast_eval_h23_proxy(blk_cut, blk_next, text_model.norm, cached_test[sn][0], cached_test[sn][1], mZ, dev=lc.DEV, mdtype=mdtype) for sn in SUITES}

    def raw_gram_from_hpa(h_pa_c):
        acc = lc.StreamingSwiGLUGram(M=M, dev=lc.DEV)
        for i in range(0, len(h_pa_c), 16):
            hb = h_pa_c[i:i + 16].to(device=lc.DEV, dtype=mdtype)
            u = blk_cut.post_attention_layernorm(hb)
            acc.update(mlp22.act_fn(mlp22.gate_proj(u)) * mlp22.up_proj(u))
        return acc.finalize()

    def grade_fast_exact_and_proxy(cn, m_cand):
        assert lc.verify_deleted_zero_mlp(m_cand, bundle["cuts"][cn]["D"]) == 0.0
        row_kl, row_px = {}, {}
        for sn in SUITES:
            r, _ = lc.eval_candidate_fast_exact_kl(
                text_model, lm_head, cached_test[sn][0], teacher_test[sn], cached_test[sn][2],
                m_cand, layer_idx=layer_idx, kl_Z_seq=z_kls[cn][sn],
            )
            row_kl[sn] = r["rec"]
            row_px[sn] = fast_eval_h23_proxy(blk_cut, blk_next, text_model.norm, cached_test[sn][0], cached_test[sn][1], m_cand, mse_Z_val=z_mses[cn][sn], dev=lc.DEV, mdtype=mdtype)
        return summarize_suite_scores(row_kl), summarize_suite_scores(row_px)

    def cov_cos(A, B):
        return round(float((A * B).sum() / (A.norm() * B.norm()).clamp_min(1e-12)), 5)

    # 2) Highway Corridor Geometry Comparison vs MixedText256 & Rollout512!
    h_dg = p_dg["h_post_attn"]
    h_rol = p_rol["h_post_attn"]
    _, Cov_dg, _, st_dg = extract_u_corridor(blk_cut, h_dg, dev=lc.DEV, mdtype=mdtype)
    _, Cov_r512, _, st_r512 = extract_u_corridor(blk_cut, h_rol, dev=lc.DEV, mdtype=mdtype)

    h_dict = {
        "Ref_Raw_MixedText_256": h_dg,
        "Ref_Raw_Rollout_512": h_rol,
        "Ref_Raw_Rollout_64": h_rol[:64],
        "Det_Front_MultiScale_ContQMC": h_pa_cont,
        "Det_Front_Discrete_MS_Walk": h_pa_walk,
        "Det_Front_Motif_Induction": h_pa_motif,
        "Det_Front_BOS_Strided": h_pa_str,
        "Det_Front_Cont_Plus_Motif": torch.cat([h_pa_cont, h_pa_motif], dim=0),
        "Det_Front_All3_Parallel": torch.cat([h_pa_cont, h_pa_walk, h_pa_motif], dim=0),
        "Det_Rollout64_Plus_Motif256": torch.cat([h_rol[:64], h_pa_motif], dim=0),
    }

    print("\n--- Highway Corridor Alignment & Exact 248,320-Vocab KL Scoreboard (W0, ridge=1e-2) ---", flush=True)
    results = {}
    proxy_kl, proxy_px = [], []
    best_zero_decoding_name = None
    best_zero_decoding_a5 = -1e9

    for name, h_c in h_dict.items():
        _, Cov_c, _, st_c = extract_u_corridor(blk_cut, h_c, dev=lc.DEV, mdtype=mdtype)
        c_dg = cov_cos(Cov_c, Cov_dg)
        c_r5 = cov_cos(Cov_c, Cov_r512)
        G_c, R_c, inf_c = raw_gram_from_hpa(h_c)

        # Also check N/2 -> N doubling convergence for our parallel zero-decoding engines!
        conv_half = None
        if len(h_c) >= 128 and name.startswith("Det_Front_"):
            _, R_half, _ = raw_gram_from_hpa(h_c[: len(h_c) // 2])
            conv_half = lc.compare_pair_matrices(R_half, R_c)

        row_kl, row_px = {}, {}
        for cn in CUTS:
            m_w0 = lc.apply_write_only_swiglu(mlp22, G_c, bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"], ridge=1e-2, dev=lc.DEV)
            sc_kl, sc_px = grade_fast_exact_and_proxy(cn, m_w0)
            row_kl[cn] = sc_kl
            row_px[cn] = sc_px
            proxy_kl.append(sc_kl["avg_all5"])
            proxy_px.append(sc_px["avg_all5"])

        mean_a5 = float(np.mean([row_kl[cn]["avg_all5"] for cn in CUTS]))
        if name.startswith("Det_Front_") and mean_a5 > best_zero_decoding_a5:
            best_zero_decoding_a5 = mean_a5
            best_zero_decoding_name = name

        results[name] = dict(
            corridor=st_c, cos_vs_dg=c_dg, cos_vs_r512=c_r5,
            conv_half_vs_full=conv_half, gen_sec=timings.get(name, 0.0),
            w0_kl=row_kl, w0_proxy=row_px, mean_all5_5cuts=round(mean_a5, 5),
        )
        conv_str = f" | N/2->N r={conv_half['corr']:.4f} fl15={conv_half['sign_flips_gt15']}" if conv_half else ""
        print(
            f"  {name:<29} (cosDg={c_dg:.3f} rms={st_c['u_rms']:.3f}) | "
            f"c2p={row_kl['c2p']['avg_all4']*100:5.2f}% c12p={row_kl['c12p']['avg_all4']*100:5.2f}% "
            f"c37p={row_kl['c37p']['avg_all4']*100:5.2f}% c50p={row_kl['c50p']['avg_all4']*100:5.2f}% "
            f"c75p={row_kl['c75p']['avg_all4']*100:5.2f}%(Wr={row_kl['c75p']['weird_stress']*100:4.1f}) | M5={mean_a5*100:5.2f}%{conv_str}",
            flush=True,
        )

    proxy_r = round(float(np.corrcoef(proxy_kl, proxy_px)[0, 1]), 5)
    print(f"\n[Proxy Audit] 0.15s h23-MSE proxy vs EXACT 248k-vocab KL correlation ({len(proxy_kl)} pts): r = {proxy_r:.5f}", flush=True)
    print(f"[Best Zero-Decoding Parallel Engine] {best_zero_decoding_name} (mean_all5_5cuts = {best_zero_decoding_a5*100:.2f}%)", flush=True)

    # Save best zero-decoding probes if they beat or closely approach Rollout_512!
    out = dict(
        layer_idx=layer_idx,
        n_seqs=args.n_seqs,
        determinism_cont_qmc_diff=det_diff_ms,
        proxy_vs_exact_kl_corr=proxy_r,
        timings_sec=timings,
        best_zero_decoding_name=best_zero_decoding_name,
        results=results,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_p = os.path.join(args.out_dir, "fast_frontdoor_qmc_lab.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"Saved {out_p} in {out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
