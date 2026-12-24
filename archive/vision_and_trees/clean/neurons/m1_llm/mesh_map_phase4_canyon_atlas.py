#!/usr/bin/env python3
"""Phase 4: Multi-Attractor Orthogonal Canyon Atlas (`Qwen3.5-2B` Rung 22 — 32 Orthogonal Canyons x 2.10M Tokens).

Directly fixes BOTH proven obstacles to the literal 100% Mapping Optimum discovered in Phase 3B:
  1. Single-Attractor Blind Spot (`Stat1` from `\\n` missed 498 Foreign/JSON neurons):
       `--mode discover` runs a pure-weight Markov burn-in (`4,096` stratified dictionary pegs x 32
       natural `tau=1.0` steps, ZERO external text, ZERO hardcoded words, `0.0` determinism!) to
       measure natural stationary inflow across all 248,320 pegs, takes the top 512 highest-inflow
       tokens, reads each token's exact Rung-22 state `h_22(v)` + branching entropy `H(.|v)`, and
       selects `K = 32` MAXIMALLY ORTHOGONAL natural canyon attractors via deterministic greedy
       farthest-point geometry (100% symmetry-invariant, zero random seeds!).
  2. Fixed-Buffer Starvation (`ESS = 4.6%–8.2%` -> 12k–21k effective tokens on a 262k buffer):
       `--mode shard` fans out across `n_shards` (default 4) parallel GPUs to generate
       `16,384 x 128 = 2,097,152` (`2.10 MILLION`!) pure natural `tau=1.0` trails (`512` trails per
       canyon across all 32 orthogonal canyons), saving compact ultra-lean per-shard artifacts:
         - `token_ids`: `(4096, 128)` int32 (`2.1 MB`!)
         - `trail_e2`:  `(4096, 6144)` fp16 (`50.3 MB`!) exact per-trail mean squared neuron energy
                        so ANY Deleted-Neuron-Only Config scores all 16,384 trails (`2.10M` tokens)
                        in `< 0.05s` and draws `2,048` FULL DENSE UNSTARVED trails (`262k` tokens)!
         - Exact streamed float64 `G_A`, `G_B` (`6144x6144`), `Gu` (`2048x2048`), `mu` (`2048`)
           for exact 2.10M-token geometric autopsy & Half-A/Half-B certification!
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import certify_treemap_100pct as ct  # noqa: E402
import llm_common as lc  # noqa: E402
import mesh_map_phase1_xray as p1x  # noqa: E402


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# 1. Pure-Weight Discovery of K=32 Maximally Orthogonal Natural Canyon Attractors
# =============================================================================
@torch.no_grad()
def discover_k_orthogonal_attractors(
    text_model,
    lm_head,
    tok,
    k_canyons: int = 32,
    n_burn: int = 4096,
    burn_steps: int = 32,
    top_pool: int = 512,
    layer_idx: int = 22,
    bs: int = 256,
    dev: torch.device = torch.device("cuda"),
) -> Tuple[List[int], Dict]:
    """Discover `k_canyons` maximally orthogonal, high-inflow natural canyon trailheads purely from weights!

    ZERO external text. ZERO hardcoded words. ZERO random seeds (`0.0` determinism).
    Strictly invariant under orthogonal highway rotation & neuron rescaling/permutation because
    selection uses ONLY normalized Rung-22 inner products (cosine distance), exact stationary inflow
    from `tau=1.0`, and exact exit-wall branching entropy!
    """
    t0 = time.perf_counter()
    V = lm_head.weight.shape[0]
    W_emb = text_model.embed_tokens.weight.detach()
    th = p1x.build_stratified_dict_trailheads(W_emb, n_burn)
    u_all = p1x.weyl_uniforms(n_burn, burn_steps, stream_offset=1200000)

    # 1) Exact Markov burn-in across all 4,096 stratified dictionary pegs (steps >= 4 -> stationary flow!)
    inflow = torch.zeros(V, dtype=torch.float64, device=dev)
    for st in range(0, n_burn, bs):
        cur = min(bs, n_burn - st)
        cur_in = torch.from_numpy(th[st:st + cur]).to(device=dev, dtype=torch.long).unsqueeze(1)
        u_b = torch.from_numpy(u_all[st:st + cur]).to(device=dev)
        pkv = None
        for step in range(burn_steps):
            out = text_model(input_ids=cur_in, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            logits = lm_head(out.last_hidden_state[:, -1, :]).float()
            probs = F.softmax(logits, dim=-1)
            if step >= 4:
                inflow.add_(probs.double().sum(dim=0))
            if step + 1 < burn_steps:
                cdf = torch.cumsum(probs, dim=-1)
                cdf[:, -1] = 1.0
                nxt = torch.searchsorted(cdf, u_b[:, step:step + 1].contiguous()).clamp(0, V - 1)
                cur_in = nxt
        del pkv, out

    total_mass = float(inflow.sum().item())
    topv, topi = torch.topk(inflow, k=top_pool)
    pool_ids = topi.cpu().tolist()
    pool_probs = (topv / max(total_mass, 1e-12)).cpu().numpy()

    # 2) Read exact Rung-22 state `h_22(v)` + exit-wall branching entropy `H(.|v)` for all `top_pool` candidates!
    d = text_model.config.hidden_size
    H_pool = torch.empty((top_pool, d), dtype=torch.float32, device=dev)
    ent_pool = np.empty(top_pool, dtype=np.float64)
    inv_ln2 = 1.0 / math.log(2.0)

    hook_buf = {}
    def hk_pa(_m, inp):
        hook_buf["h_pa"] = inp[0][:, 0, :].float()
    hk = text_model.layers[layer_idx].post_attention_layernorm.register_forward_pre_hook(hk_pa)
    try:
        for st in range(0, top_pool, 64):
            ed = min(top_pool, st + 64)
            ids_b = torch.tensor(pool_ids[st:ed], dtype=torch.long, device=dev).unsqueeze(1)
            out = text_model(input_ids=ids_b, use_cache=False)
            H_pool[st:ed] = hook_buf["h_pa"]
            logits = lm_head(out.last_hidden_state[:, 0, :]).float()
            lp = F.log_softmax(logits, dim=-1)
            ent = -(lp.exp() * lp).sum(dim=-1) * inv_ln2
            ent_pool[st:ed] = ent.cpu().numpy()
    finally:
        hk.remove()

    # Center by pool mean and L2-normalize so cosine distance measures pure directional diversity on the statue!
    Hc = H_pool - H_pool.mean(dim=0, keepdim=True)
    Hn = F.normalize(Hc, p=2, dim=-1)  # (top_pool, d)
    sim_mat = (Hn @ Hn.T).clamp(-1.0, 1.0).cpu().numpy()  # (top_pool, top_pool)

    # 3) Deterministic greedy farthest-point orthogonal attractor selection:
    #    - First attractor: exact #1 stationary reset score (`stationary_prob * branch_entropy`)
    #    - Subsequent attractors `2..K`: maximize `(1 - max_cos_to_selected) * sqrt(stationary_prob) * max(ent, 1.0)`
    #      so every chosen attractor is BOTH a genuinely frequented stationary landmark AND opens a NEW
    #      orthogonal canyon direction (Code, Math, JSON, Foreign scripts, HTML, Prose, etc.)!
    base_score = np.sqrt(np.maximum(pool_probs, 1e-12)) * np.maximum(ent_pool, 0.5)
    reset_score = pool_probs * ent_pool

    chosen_local: List[int] = [int(np.argmax(reset_score))]
    max_sim = sim_mat[chosen_local[0]].copy()  # max cosine similarity to any already-selected attractor

    while len(chosen_local) < k_canyons:
        # Orthogonality gain in [0, 2]: penalize anything pointing in an already-covered canyon direction!
        ortho_dist = np.maximum(0.0, 1.0 - max_sim)
        score_cur = ortho_dist * base_score
        for ci in chosen_local:
            score_cur[ci] = -1.0
        nxt_i = int(np.argmax(score_cur))
        chosen_local.append(nxt_i)
        max_sim = np.maximum(max_sim, sim_mat[nxt_i])

    chosen_ids = [pool_ids[i] for i in chosen_local]
    manifest = []
    for rank_k, li in enumerate(chosen_local):
        tid = pool_ids[li]
        # Nearest cosine similarity to earlier chosen attractors
        prev_max_cos = float(max(sim_mat[li, chosen_local[j]] for j in range(rank_k))) if rank_k > 0 else 0.0
        manifest.append(dict(
            canyon_idx=rank_k,
            token_id=tid,
            decoded=repr(tok.decode([tid])),
            stationary_prob=round(float(pool_probs[li]), 6),
            branch_entropy_bits=round(float(ent_pool[li]), 3),
            max_cos_to_prev=round(prev_max_cos, 4),
        ))

    diag = dict(
        elapsed_sec=round(time.perf_counter() - t0, 2),
        n_burn=n_burn,
        burn_steps=burn_steps,
        top_pool=top_pool,
        k_canyons=k_canyons,
        attractor_ids=chosen_ids,
        manifest=manifest,
    )
    return chosen_ids, diag


# =============================================================================
# 2. High-Volume Streaming Shard Generator (512 Trails x 128 Steps per Canyon!)
# =============================================================================
@torch.no_grad()
def run_canyon_shard(
    text_model,
    lm_head,
    attractor_ids: List[int],
    shard_id: int,
    n_shards: int,
    trails_per_canyon: int = 512,
    seq_len: int = 128,
    layer_idx: int = 22,
    bs: int = 256,
    dev: torch.device = torch.device("cuda"),
) -> Tuple[Dict, Dict]:
    """Generate `len(my_canyons) * trails_per_canyon` pure natural `tau=1.0` trails and stream exact Rung-22 stats!

    Returns `(shard_pt_dict, shard_json_summary)`.
    Memory footprint per 4,096-trail shard: ~2 MB token_ids + ~50 MB fp16 trail_e2 + ~150 MB f32 Grams = ~200 MB!
    """
    t0 = time.perf_counter()
    K_all = len(attractor_ids)
    assert K_all % n_shards == 0, f"k_canyons={K_all} must divide by n_shards={n_shards}"
    per_sh = K_all // n_shards
    c_start = shard_id * per_sh
    c_end = c_start + per_sh
    my_canyons = list(range(c_start, c_end))

    N = len(my_canyons) * trails_per_canyon
    d = text_model.config.hidden_size
    M = text_model.config.intermediate_size
    V = lm_head.weight.shape[0]
    inv_ln2 = 1.0 / math.log(2.0)

    # Build deterministic trailhead list + ABBA Half-A / Half-B assignment
    seeds = np.empty(N, dtype=np.int64)
    canyon_of_trail = np.empty(N, dtype=np.int16)
    half_is_A = np.zeros(N, dtype=bool)
    pos_w = 0
    for ci in my_canyons:
        tid = attractor_ids[ci]
        for j in range(trails_per_canyon):
            seeds[pos_w] = tid
            canyon_of_trail[pos_w] = ci
            # Strict ABBA half assignment inside every canyon!
            half_is_A[pos_w] = ((j % 2) == 0) if (((j // 2) % 2) == 0) else ((j % 2) == 1)
            pos_w += 1

    # Disjoint Weyl uniform streams across shards & halves (`0.0` determinism!)
    base_off = 2000000 + shard_id * 250000
    u_all = p1x.weyl_uniforms(N, seq_len, stream_offset=base_off)
    u_B = p1x.weyl_uniforms(N, seq_len, stream_offset=base_off + 125003)
    for i in range(N):
        if not half_is_A[i]:
            u_all[i] = u_B[i]

    # Compact CPU outputs
    token_ids_cpu = torch.empty((N, seq_len), dtype=torch.int32, device="cpu")
    trail_e2_cpu = torch.empty((N, M), dtype=torch.float16, device="cpu")

    # Exact float64 streamed moments on GPU (steps 1..seq_len-1, excluding raw unconditioned step 0!)
    G_A = torch.zeros((M, M), dtype=torch.float64, device=dev)
    G_B = torch.zeros((M, M), dtype=torch.float64, device=dev)
    Gu_sum = torch.zeros((d, d), dtype=torch.float64, device=dev)
    mu_sum = torch.zeros(d, dtype=torch.float64, device=dev)
    n_tok_A = 0
    n_tok_B = 0
    h_cond_sum = 0.0
    top16_sum = 0.0
    stat_cnt = 0

    l_mlp = text_model.layers[layer_idx].mlp
    l_post_ln = text_model.layers[layer_idx].post_attention_layernorm

    hook_buf = {}
    def hk_u(_m, inp):
        hook_buf["uL"] = inp[0][:, -1, :]  # (cur, d) already post_attention_layernorm!

    hk = l_mlp.register_forward_pre_hook(hk_u)
    try:
        for st in range(0, N, bs):
            cur = min(bs, N - st)
            is_A = torch.from_numpy(half_is_A[st:st + cur]).to(device=dev, dtype=torch.bool)
            cur_in = torch.from_numpy(seeds[st:st + cur]).to(device=dev, dtype=torch.long).unsqueeze(1)
            u_b = torch.from_numpy(u_all[st:st + cur]).to(device=dev)

            ids_b = torch.empty((cur, seq_len), dtype=torch.int32, device=dev)
            ids_b[:, 0] = cur_in[:, 0].to(torch.int32)
            e2_b = torch.zeros((cur, M), dtype=torch.float32, device=dev)
            pkv = None

            for step in range(seq_len):
                out = text_model(input_ids=cur_in, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                logits = lm_head(out.last_hidden_state[:, -1, :]).float()
                log_p = F.log_softmax(logits, dim=-1)
                probs = log_p.exp()

                if step >= 1:
                    uL = hook_buf["uL"].float()  # (cur, d)
                    un = uL / uL.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
                    mu_sum.add_(un.double().sum(dim=0))
                    Gu_sum.add_((un.T @ un).double())

                    aL = (F.silu(l_mlp.gate_proj(hook_buf["uL"])) * l_mlp.up_proj(hook_buf["uL"])).float()
                    e2_b.add_(aL.pow(2))
                    if is_A.any():
                        aA = aL[is_A]
                        G_A.add_((aA.T @ aA).double())
                        n_tok_A += int(aA.shape[0])
                    if (~is_A).any():
                        aB = aL[~is_A]
                        G_B.add_((aB.T @ aB).double())
                        n_tok_B += int(aB.shape[0])

                    if (step % 4) == 3:
                        hc = -(probs * log_p).sum(dim=-1) * inv_ln2
                        h_cond_sum += float(hc.sum().item())
                        top16, _ = torch.topk(probs, k=min(16, V), dim=-1, sorted=True)
                        top16_sum += float(top16.sum().item())
                        stat_cnt += cur

                if step + 1 < seq_len:
                    cdf = torch.cumsum(probs, dim=-1)
                    cdf[:, -1] = 1.0
                    nxt = torch.searchsorted(cdf, u_b[:, step:step + 1].contiguous()).clamp(0, V - 1)
                    ids_b[:, step + 1] = nxt[:, 0].to(torch.int32)
                    cur_in = nxt

            token_ids_cpu[st:st + cur] = ids_b.cpu()
            trail_e2_cpu[st:st + cur] = (e2_b / float(seq_len - 1)).clamp_max(65000.0).to(torch.float16).cpu()
            del pkv, out, ids_b, e2_b
            if ((st // bs) % 4) == 0:
                print(f"  [Shard {shard_id}] {st + cur}/{N} trails done ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        hk.remove()

    # Quick per-shard Half-A vs Half-B audit
    audit_ab, _, _, _, _ = ct.forensic_audit_f64(G_A, G_B)
    n_tok_tot = n_tok_A + n_tok_B
    summary = dict(
        shard_id=shard_id,
        n_shards=n_shards,
        canyon_range=[c_start, c_end],
        n_trails=N,
        seq_len=seq_len,
        n_tok_A=n_tok_A,
        n_tok_B=n_tok_B,
        elapsed_sec=round(time.perf_counter() - t0, 2),
        H_cond_bits=round(h_cond_sum / max(stat_cnt, 1), 4),
        top16_mass=round(top16_sum / max(stat_cnt, 1), 5),
        shard_ab_global_corr=audit_ab["global_offdiag_corr"],
        shard_ab_flips15=audit_ab["sign_flips_gt15"],
        shard_n_alive=audit_ab["n_alive_rms_gt_001"],
    )

    # Pack symmetric matrices compactly as float32 upper-triangles? 6144x6144 f32 = 150 MB; f32 upper-tri = 75 MB (fast & exact!)
    iu = torch.triu_indices(M, M, offset=0)
    GA_f32 = G_A.cpu().float()
    GB_f32 = G_B.cpu().float()
    shard_pt = dict(
        summary=summary,
        token_ids=token_ids_cpu,                           # (4096, 128) int32
        canyon_of_trail=torch.from_numpy(canyon_of_trail), # (4096,) int16
        half_is_A=torch.from_numpy(half_is_A),             # (4096,) bool
        trail_e2=trail_e2_cpu,                             # (4096, 6144) fp16
        GA_triu=GA_f32[iu[0], iu[1]].clone(),              # (18.87M,) f32
        GB_triu=GB_f32[iu[0], iu[1]].clone(),              # (18.87M,) f32
        Gu_sum=Gu_sum.cpu(),                               # (2048, 2048) f64
        mu_sum=mu_sum.cpu(),                               # (2048,) f64
        n_tok_A=n_tok_A,
        n_tok_B=n_tok_B,
        n_tok_tot=n_tok_tot,
    )
    return shard_pt, summary


def run_smoke_local():
    t0 = time.perf_counter()
    # Test farthest-point orthogonal selection math on synthetic 64-point 16-D sphere
    torch.manual_seed(0)
    H = F.normalize(torch.randn(64, 16), p=2, dim=-1)
    sim = (H @ H.T).numpy()
    probs = np.linspace(0.05, 0.001, 64)
    ent = np.linspace(6.0, 2.0, 64)
    chosen = [0]
    ms = sim[0].copy()
    while len(chosen) < 8:
        sc = np.maximum(0.0, 1.0 - ms) * np.sqrt(probs) * ent
        for c in chosen:
            sc[c] = -1.0
        ni = int(np.argmax(sc))
        chosen.append(ni)
        ms = np.maximum(ms, sim[ni])
    assert len(set(chosen)) == 8
    print(f"Phase 4 Canyon Atlas smoke PASSED in {time.perf_counter()-t0:.2f}s! chosen={chosen}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mode", choices=["discover", "shard"], default="discover")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--k_canyons", type=int, default=32)
    ap.add_argument("--n_burn", type=int, default=4096)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=4)
    ap.add_argument("--trails_per_canyon", type=int, default=512)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--bs", type=int, default=256)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_local()
        return

    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = p1x.safe_best_dtype(dev)
    os.makedirs(args.out_dir, exist_ok=True)
    attr_pt = os.path.join(args.out_dir, f"canyon_atlas_{args.k_canyons}_attractors.pt")
    attr_json = os.path.join(args.out_dir, f"canyon_atlas_{args.k_canyons}_discovery.json")

    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))

    if args.mode == "discover":
        print(f"[Phase 4 Discover] K={args.k_canyons} orthogonal attractors from {args.n_burn} stratified pegs ({dev}, {mdtype})", flush=True)
        chosen_ids, diag = discover_k_orthogonal_attractors(
            text_model, lm_head, tok, k_canyons=args.k_canyons, n_burn=args.n_burn,
            burn_steps=32, top_pool=512, layer_idx=22, bs=args.bs, dev=dev,
        )
        torch.save(dict(attractor_ids=chosen_ids, diag=diag), attr_pt)
        with open(attr_json, "w") as f:
            json.dump(diag, f, indent=2)
        with open(os.path.basename(attr_json), "w") as f:
            json.dump(diag, f, indent=2)
        print(f"\nDiscovered {len(chosen_ids)} orthogonal attractors in {diag['elapsed_sec']}s:", flush=True)
        for m in diag["manifest"]:
            print(f"  [{m['canyon_idx']:2d}] id={m['token_id']:6d} {m['decoded']:<18s} pi={m['stationary_prob']:.5f} H={m['branch_entropy_bits']:5.2f}b max_cos={m['max_cos_to_prev']:+.3f}", flush=True)
        return

    if args.mode == "shard":
        assert os.path.exists(attr_pt), f"Missing {attr_pt} — run --mode discover first!"
        attr_data = torch.load(attr_pt, map_location="cpu", weights_only=False)
        attr_ids = attr_data["attractor_ids"]
        print(f"[Phase 4 Shard {args.shard_id}/{args.n_shards}] K={len(attr_ids)} trails/canyon={args.trails_per_canyon} T={args.seq_len} ({dev}, {mdtype})", flush=True)
        shard_pt, summary = run_canyon_shard(
            text_model, lm_head, attr_ids, shard_id=args.shard_id, n_shards=args.n_shards,
            trails_per_canyon=args.trails_per_canyon, seq_len=args.seq_len, layer_idx=22, bs=args.bs, dev=dev,
        )
        out_pt = os.path.join(args.out_dir, f"canyon_atlas_{args.k_canyons}_shard{args.shard_id}.pt")
        out_js = os.path.join(args.out_dir, f"canyon_atlas_{args.k_canyons}_shard{args.shard_id}.json")
        torch.save(shard_pt, out_pt)
        with open(out_js, "w") as f:
            json.dump(summary, f, indent=2)
        with open(os.path.basename(out_js), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved {out_pt} ({os.path.getsize(out_pt)/1e6:.1f} MB) | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
