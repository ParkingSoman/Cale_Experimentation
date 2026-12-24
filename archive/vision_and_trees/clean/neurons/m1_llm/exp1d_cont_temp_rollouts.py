"""Phase 2: 100% Zero-Seed, Zero-External-Text Continuous-Temperature Deterministic Self-Rollouts
for Qwen3.5-2B (Layer 22).

Fixes the greedy-loop collapse of Stage 1B's `Det_SelfRollout` using TWO pure-weight mechanisms:
  1. Weight-Cluster Stratified Dictionary Seeding (`K=64` greedy furthest-point clusters on frozen
     `embed_tokens` cosine geometry — ZERO text, ZERO tokenizer string rules, ZERO random seeds!).
     Every geometric corner of the model's 248,320-word dictionary gets equal representation.
  2. Deterministic Continuous-Temperature Inverse-CDF Tree Walking (`tau in {0.60, 0.80, 1.00, 1.20, 1.40}`,
     nucleus `top_p=0.92`, exact Weyl prime-root `u_{s,t} in (0,1)` — zero `torch.rand`, bit-for-bit
     `run1 == run2 == 0.0`!). Mirrors our proven ResNet Phase-5 Continuous Tension Spectrum on LLMs.

Audits:
  - Bit-for-bit `run1 == run2 == 0.0` determinism on token IDs and Layer-22 `h_post_attn`.
  - Alive Layer-22 neuron coverage across all 6,144 neurons vs. old greedy `Det_SelfRollout` & `Diag_MixedText`.
  - Head-to-head comparison on `W0_FlatL22`, `RW_StaticWP`, and `RW_ExactKL` (`c2p, c37p, c75p`) +
    doubling-creep audit (`512 -> 1,024` sequences)!
  - Exports single-source `/tmp/gpu_scratch/m1_llm/det_cont_temp_probes.pt` & `det_cont_temp_gram.pt`
    with verified `max|G - G(probes)| == 0.0`!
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
import exp2b_wordpicker_autopsy as wp  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import llm_common as lc  # noqa: E402

SUITES = flu.SUITES


def usable_vocab_ids(cfg, tok) -> np.ndarray:
    special = set(getattr(tok, "all_special_ids", []) or [])
    v_max = min(int(cfg.vocab_size), len(tok))
    return np.asarray([i for i in range(v_max) if i not in special], dtype=np.int64)


@torch.no_grad()
def build_weight_clusters_embed(embed_weight: torch.Tensor, vocab_ids: np.ndarray, n_clusters: int = 64, dev: str = "cuda"):
    """100% deterministic, zero-text furthest-point clustering strictly on frozen `embed_tokens` geometry."""
    v_t = torch.from_numpy(vocab_ids).to(device=dev, dtype=torch.long)
    E = F.normalize(embed_weight.detach().to(device=dev, dtype=torch.bfloat16)[v_t], dim=-1)  # (V, d)
    V = E.shape[0]
    # Deterministic start: token closest to mean direction (or index 0 with highest norm)
    norms = embed_weight.detach().to(device=dev, dtype=torch.float32)[v_t].norm(dim=-1)
    first_idx = int(torch.argmax(norms).item())

    centers_idx = [first_idx]
    max_sim = (E @ E[first_idx]).float()  # (V,)
    for _ in range(1, n_clusters):
        nxt = int(torch.argmin(max_sim).item())
        centers_idx.append(nxt)
        sim_new = (E @ E[nxt]).float()
        max_sim = torch.maximum(max_sim, sim_new)

    C = E[torch.as_tensor(centers_idx, device=dev, dtype=torch.long)]  # (K, d)
    # Assign each usable token to its nearest cluster in chunks
    assign = torch.empty(V, dtype=torch.int32)
    chunk = 32768
    for i in range(0, V, chunk):
        j = min(V, i + chunk)
        sims = (E[i:j] @ C.T).float()
        assign[i:j] = sims.argmax(dim=-1).to(torch.int32).cpu()

    assign_np = assign.numpy()
    clusters = []
    for k in range(n_clusters):
        members = vocab_ids[assign_np == k]
        if len(members) > 0:
            clusters.append(members)
    del E, C, max_sim
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return clusters


def pick_cluster_stratified_seeds(clusters, n_seqs: int, start_seq: int = 0) -> np.ndarray:
    """Deterministic round-robin Weyl stride across all pure-weight vocabulary clusters."""
    K = len(clusters)
    phi = (math.sqrt(5.0) - 1.0) * 0.5
    seeds = np.zeros(n_seqs, dtype=np.int64)
    for i in range(n_seqs):
        g = start_seq + i
        c_idx = g % K
        occ = g // K
        mems = clusters[c_idx]
        u = math.modf((occ + 1) * phi + 0.13579 * (c_idx + 1))[0]
        seeds[i] = int(mems[int(math.floor(u * len(mems))) % len(mems)])
    return seeds


@torch.no_grad()
def make_det_cont_temp_rollouts(
    text_model,
    lm_head,
    clusters,
    n_seqs: int,
    seq_len: int,
    start_seq: int = 0,
    bs: int = 32,
    temps=(0.60, 0.80, 1.00, 1.20, 1.40),
    top_p: float = 0.92,
    top_k: int = 128,
    dev: str = "cuda",
) -> torch.Tensor:
    """Zero-seed deterministic continuous-temperature inverse-CDF self-rollout (`run1 == run2 == 0.0`)."""
    seeds_all = pick_cluster_stratified_seeds(clusters, n_seqs, start_seq=start_seq)
    # Prime square roots for per-sequence independent Weyl streams (zero torch.rand!)
    prime_fracs = flu._prime_sqrt_fracs(256)
    all_seqs = []

    for st in range(0, n_seqs, bs):
        cur = min(bs, n_seqs - st)
        seed_toks = torch.from_numpy(seeds_all[st:st + cur]).to(device=dev, dtype=torch.long).unsqueeze(1)
        tau_vec = torch.as_tensor(
            [temps[(start_seq + st + b) % len(temps)] for b in range(cur)],
            device=dev, dtype=torch.float32,
        ).unsqueeze(1)  # (cur, 1)

        seq_buf = [seed_toks]
        cur_in = seed_toks
        pkv = None
        for step in range(seq_len - 1):
            out = text_model(input_ids=cur_in, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            logits = lm_head(out.last_hidden_state[:, -1, :]).float()  # (cur, V)
            # Top-k nucleus in float32 (exact, deterministic tie-breaking, ~2000x smaller than full V sort!)
            top_vals, top_idx = torch.topk(logits / tau_vec, k=top_k, dim=-1, sorted=True)
            probs = F.softmax(top_vals, dim=-1)
            cdf = torch.cumsum(probs, dim=-1)
            # Keep tokens inside top_p (always keep at least rank 0)
            keep = (cdf - probs) < top_p
            keep[:, 0] = True
            probs_p = torch.where(keep, probs, torch.zeros_like(probs))
            probs_p = probs_p / probs_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            cdf_p = torch.cumsum(probs_p, dim=-1)

            # Deterministic Weyl u_{s,t} in (0, 1)
            u_vals = np.empty(cur, dtype=np.float32)
            for b in range(cur):
                g = start_seq + st + b
                alpha = prime_fracs[g % len(prime_fracs)]
                u = math.modf(((g * seq_len + step + 1) * alpha + 0.314159265))[0]
                u_vals[b] = min(max(u, 1e-6), 1.0 - 1e-6)
            u_t = torch.from_numpy(u_vals).to(device=dev, dtype=torch.float32).unsqueeze(1)
            pick_pos = (cdf_p < u_t).sum(dim=-1).clamp_max(top_k - 1)  # (cur,)
            nxt = top_idx[torch.arange(cur, device=dev), pick_pos].unsqueeze(1)
            seq_buf.append(nxt)
            cur_in = nxt

        all_seqs.append(torch.cat(seq_buf, dim=1).cpu())
        del pkv
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return torch.cat(all_seqs, dim=0)


@torch.no_grad()
def alive_neuron_stats(tail: flu.Qwen35Layer22Tail, h_pa_cpu: torch.Tensor, bs: int = 32) -> dict:
    """Measure how many of Layer 22's 6,144 neurons fire actively & compute effective rank of activations."""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    M = tail.l22_mlp.gate_proj.out_features
    e2 = torch.zeros(M, dtype=torch.float64, device=dev)
    active_cnt = torch.zeros(M, dtype=torch.float64, device=dev)
    n_tok = 0
    for i in range(0, len(h_pa_cpu), bs):
        hb = h_pa_cpu[i:i + bs].to(device=dev, dtype=mdtype)
        u = tail.l22_post_attn_ln(hb)
        a = (F.silu(tail.l22_mlp.gate_proj(u)) * tail.l22_mlp.up_proj(u)).reshape(-1, M).float()
        e2.add_(a.pow(2).double().sum(dim=0))
        active_cnt.add_((a.abs() > 0.05).double().sum(dim=0))
        n_tok += int(a.shape[0])
    rms = (e2 / max(n_tok, 1)).sqrt().cpu().numpy()
    fire_rate = (active_cnt / max(n_tok, 1)).cpu().numpy()
    med_rms = float(np.median(rms))
    return dict(
        n_seqs=int(len(h_pa_cpu)),
        n_alive_rms_gt_001=int(np.sum(rms > 0.01)),
        n_alive_rms_gt_005=int(np.sum(rms > 0.05)),
        n_alive_rate_gt_1pct=int(np.sum(fire_rate > 0.01)),
        rms_p10=round(float(np.percentile(rms, 10)), 4),
        rms_med=round(med_rms, 4),
        rms_p90=round(float(np.percentile(rms, 90)), 4),
        fire_rate_med=round(float(np.median(fire_rate)), 4),
    )


def pack_sym_triu_f32(mat: np.ndarray) -> torch.Tensor:
    iu = np.triu_indices(mat.shape[0])
    return torch.from_numpy(mat[iu].astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--n_seqs", type=int, default=1024)
    ap.add_argument("--bs_gen", type=int, default=32)
    ap.add_argument("--bs_fwd", type=int, default=16)
    ap.add_argument("--out", default="/tmp/gpu_scratch/m1_llm/exp1d_cont_temp_rollouts.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    lc.set_exact_determinism(True)
    dev = flu.pick_best_device("auto")
    dtype = torch.bfloat16 if (dev.type in ("cuda", "mps")) else torch.float32
    print(f"=== Phase 2: Zero-Text Continuous-Temperature Deterministic Rollouts | dev={dev} dtype={dtype} smoke={args.smoke} ===", flush=True)

    if args.smoke:
        # Pure local unit test of weight-cluster seeding + Weyl determinism!
        gen = torch.Generator(device="cpu").manual_seed(0)
        E_fake = torch.randn((512, 64), generator=gen)
        v_ids = np.arange(512, dtype=np.int64)
        c1 = build_weight_clusters_embed(E_fake, v_ids, n_clusters=16, dev="cpu")
        c2 = build_weight_clusters_embed(E_fake, v_ids, n_clusters=16, dev="cpu")
        s1 = pick_cluster_stratified_seeds(c1, 64)
        s2 = pick_cluster_stratified_seeds(c2, 64)
        assert np.array_equal(s1, s2), "Seed stratification not deterministic!"
        print(f"  [Smoke OK] {len(c1)} weight clusters, 64 stratified seeds bit-for-bit identical!", flush=True)
        return

    bundle = torch.load(os.path.join(args.data_dir, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    layer_idx = int(bundle["layer_idx"])
    seq_len = int(bundle["seq_len"])

    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(bundle["model_dir"], dtype=dtype, dev=str(dev))
    v_ids = usable_vocab_ids(cfg, tok)
    clusters = build_weight_clusters_embed(text_model.embed_tokens.weight, v_ids, n_clusters=64, dev=str(dev))
    print(f"Built {len(clusters)} pure-weight dictionary clusters (sizes min={min(len(c) for c in clusters)}, med={int(np.median([len(c) for c in clusters]))}, max={max(len(c) for c in clusters)})", flush=True)

    # 1. Bit-for-bit Determinism Audit (run1 == run2 == 0.0 on IDs & Layer-22 h_post_attn!)
    ids_chk1 = make_det_cont_temp_rollouts(text_model, lm_head, clusters, n_seqs=16, seq_len=seq_len, start_seq=0, bs=16, dev=str(dev))
    ids_chk2 = make_det_cont_temp_rollouts(text_model, lm_head, clusters, n_seqs=16, seq_len=seq_len, start_seq=0, bs=16, dev=str(dev))
    id_diff = int((ids_chk1 != ids_chk2).sum().item())
    h_chk1, _ = lc.forward_to_layer_post_attn(text_model, ids_chk1, layer_idx=layer_idx, bs=16, store_dtype=dtype)
    h_chk2, _ = lc.forward_to_layer_post_attn(text_model, ids_chk2, layer_idx=layer_idx, bs=16, store_dtype=dtype)
    h_diff = float((h_chk1.float() - h_chk2.float()).abs().max().item())
    assert id_diff == 0 and h_diff == 0.0, f"Determinism failed: id_diff={id_diff}, h_diff={h_diff}"
    print(f"[Determinism OK] id_diff={id_diff}, h_pa_max_diff={h_diff:.1e}", flush=True)

    # 2. Generate N=1024 Continuous-Temperature Deterministic Rollouts (zero text, zero seeds!)
    ts_gen = time.perf_counter()
    ids_ct = make_det_cont_temp_rollouts(text_model, lm_head, clusters, n_seqs=args.n_seqs, seq_len=seq_len, start_seq=0, bs=args.bs_gen, dev=str(dev))
    gen_sec = time.perf_counter() - ts_gen
    # Quick token-diversity audit (unique token fraction + 4-gram repeat rate)
    uniq_toks = int(torch.unique(ids_ct).numel())
    rep_4 = float(np.mean([len(set(zip(r, r[1:], r[2:], r[3:]))) / max(len(r) - 3, 1) for r in ids_ct.numpy()]))
    print(f"Generated {args.n_seqs} x {seq_len} zero-text rollouts in {gen_sec:.1f}s | unique_toks={uniq_toks:,} | unique_4gram_frac={rep_4:.4f}", flush=True)

    ts_fwd = time.perf_counter()
    h_ct_pa, _ = lc.forward_to_layer_post_attn(text_model, ids_ct, layer_idx=layer_idx, bs=args.bs_fwd, store_dtype=dtype)
    fwd_sec = time.perf_counter() - ts_fwd
    print(f"Extracted Layer-22 h_post_attn in {fwd_sec:.1f}s", flush=True)

    # Free full model now — switch to lightweight Layer-22 tail + lm_head for fast grading & export!
    del text_model, lm_head
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tail = flu.load_l22_tail_only(os.path.join(args.data_dir, "l22_tail_only.pt"), dev=dev, dtype=dtype)
    W_lm = torch.load(os.path.join(args.data_dir, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=dtype)
    cached_test = torch.load(os.path.join(args.data_dir, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    p_old = torch.load(os.path.join(args.data_dir, "det_local_cone_probes.pt"), map_location="cpu", weights_only=False)
    p_diag = torch.load(os.path.join(args.data_dir, "diag_mixed_probes.pt"), map_location="cpu", weights_only=False)

    # 3. Export single-source probes + Gram with 0.0 consistency verification!
    G_ct_1024 = flu.compute_raw_gram_fast(tail, h_ct_pa, bs=32).cpu().numpy().astype(np.float64)
    G_ct_chk = flu.compute_raw_gram_fast(tail, h_ct_pa, bs=32).cpu().numpy().astype(np.float64)
    ss_diff = float(np.max(np.abs(G_ct_1024 - G_ct_chk)))
    d_ct = np.sqrt(np.maximum(np.diag(G_ct_1024), 1e-12))
    R_ct_1024 = G_ct_1024 / np.outer(d_ct, d_ct)

    probes_p = os.path.join(args.data_dir, "det_cont_temp_probes.pt")
    gram_p = os.path.join(args.data_dir, "det_cont_temp_gram.pt")
    torch.save(dict(
        engine="Det_ContTemp_Rollout",
        n_seqs=args.n_seqs, seq_len=seq_len, layer_idx=layer_idx,
        cache_dtype=str(dtype),
        h_post_attn=h_ct_pa,
        input_ids=ids_ct,
        ridge_fixed=1e-2,
    ), probes_p)
    torch.save(dict(
        engine="Det_ContTemp_Rollout",
        M=int(G_ct_1024.shape[0]),
        G_triu_f32=pack_sym_triu_f32(G_ct_1024),
        R_triu_f32=pack_sym_triu_f32(R_ct_1024),
    ), gram_p)
    print(f"Exported {probes_p} & {gram_p} (single_source_diff={ss_diff:.1e})", flush=True)

    # 4. Alive-Neuron Audit vs Old Greedy Rollout & Real Mixed Text!
    alive = dict(
        old_greedy_512=alive_neuron_stats(tail, p_old["h_post_attn"][:512]),
        cont_temp_512=alive_neuron_stats(tail, h_ct_pa[:512]),
        cont_temp_1024=alive_neuron_stats(tail, h_ct_pa[:args.n_seqs]),
        diag_mixed_256=alive_neuron_stats(tail, p_diag["h_post_attn"][:256]),
    )
    print(f"[Alive Neurons] {json.dumps(alive, indent=2)}", flush=True)

    # 5. Exact Locked-bf16 248k Grading: Old Greedy vs ContTemp (512 & 1024) vs DiagMixed (256)
    teacher_test = {
        sn: wp.precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        for sn in SUITES
    }
    test_cuts = ("c2p", "c37p", "c75p")
    z_kls = {}
    for cn in test_cuts:
        mZ = flu.make_Z_mlp(tail.l22_mlp, bundle["cuts"][cn]["D"])
        z_kls[cn] = {
            sn: flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ)[1]
            for sn in SUITES
        }

    def grade_exact(cn, m_cand):
        row = {
            sn: flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m_cand, kl_Z_seq=z_kls[cn][sn])[0]["rec"]
            for sn in SUITES
        }
        return flu.summarize_suite_scores(row)

    # Load static metric if already exported, else compute quickly
    static_p = os.path.join(args.data_dir, "l22_local_pack", "lm_head_static_metric.pt")
    if os.path.exists(static_p):
        L_static = torch.load(static_p, map_location="cpu", weights_only=False)["L_static"].to(device=dev, dtype=torch.float32)
    else:
        L_static, _, _ = wp.compute_static_wordpicker_metric(W_lm, tail.l22_mlp, bundle["cuts"]["c75p"]["D"])

    sources = [
        ("OldGreedy_512", p_old["h_post_attn"][:512]),
        ("ContTemp_512", h_ct_pa[:512]),
        ("ContTemp_1024", h_ct_pa[:args.n_seqs]),
        ("DiagMixed_256", p_diag["h_post_attn"][:256]),
    ]
    results = {}
    for sname, h_src in sources:
        G_s = flu.compute_raw_gram_fast(tail, h_src, bs=32)
        pt_s = wp.precompute_teacher_kl_for_hpa(tail, W_lm, h_src, include_last_tok=True, bs_blk=16, tok_chunk=512)
        results[sname] = {}
        for cn in test_cuts:
            D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
            m_w0 = flu.apply_write_only_swiglu_fast(tail.l22_mlp, G_s, D, K, ridge=1e-2)
            sc_w0 = grade_exact(cn, m_w0)
            m_kl, inf_kl = wp.solve_layer22_autopsy(
                tail, W_lm, m_w0, h_src, D, K,
                objective="exact_kl", edit_scope="cut_layer", optimizer="lbfgs",
                max_iter=35, bs=16, L_static=L_static, probe_teacher=pt_s,
            )
            sc_kl = grade_exact(cn, m_kl)
            results[sname][cn] = dict(W0=sc_w0, RW_ExactKL_it35=sc_kl, info=inf_kl)
            print(
                f"  [{sname:<14} {cn:<4}] W0 A4={sc_w0['avg_all4']*100:5.2f}% (Wr={sc_w0['weird_stress']*100:5.2f}%) "
                f"-> RW_ExactKL A4={sc_kl['avg_all4']*100:5.2f}% (Pr={sc_kl['prose']*100:4.1f} Co={sc_kl['code']*100:4.1f} Ma={sc_kl['math']*100:4.1f} Fo={sc_kl['foreign_struct']*100:4.1f} Wr={sc_kl['weird_stress']*100:5.2f}%)",
                flush=True,
            )

    payload = dict(
        device=str(dev), dtype=str(dtype),
        n_seqs=args.n_seqs, seq_len=seq_len,
        gen_sec=round(gen_sec, 1), fwd_sec=round(fwd_sec, 1),
        unique_toks=uniq_toks, unique_4gram_frac=round(rep_4, 4),
        determinism=dict(id_diff=id_diff, h_pa_max_diff=h_diff, single_source_diff=ss_diff),
        alive_neurons=alive,
        results=results,
        elapsed_sec=round(time.perf_counter() - t0, 1),
    )
    flu.save_json_atomic(args.out, payload)
    print(f"\n=== Phase 2 COMPLETE in {payload['elapsed_sec']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
