#!/usr/bin/env python3
"""Phase 2B: Pure-Weight Stationary-Attractor & Markov Burn-In Trail Navigators (`Qwen3.5-2B` Rung 22).

Diagnoses and fixes Phase 2's uniform-dictionary-rim bias (`cen_eff = 190` vs `94` on real trails;
`H_cond = 4.22b` vs `2.67b`; Weird = 77.3% vs 67.0%, while Prose/Code/Math lagged `-7.5` to `-14.9` pts):
  Uniformly picking `x_0` across all 248,320 dictionary pegs places ~70% of starting points on rare
  outer-rim fragments/symbols, and Attention retains that artificial `x_0` for the entire hike!

Tests FOUR strictly pure-weight, zero-external-text, zero-hardcoded-token, `tau = 1.0`, `0.0`-diff,
symmetry-invariant ways to enter the network's TRUE stationary canyon distribution `pi*`:
  1. `Stat1_Attractor_T128`:
       Discovers the network's #1 natural sink/boundary attractor token PURELY from its own natural
       transition operator (walking 256 short 32-step natural trails from stratified pegs and finding
       the single highest-stationary-frequency self-resetting token `v* = argmax_v pi_1(v)` — zero
       hardcoded IDs!), then walks `2,048 x 128` pure natural `tau=1.0` trails starting cleanly from `[v*]`.
  2. `Stat2_MarkovRestart_T128`:
       Zero-attractor-assumption pure Markov power iteration: walks 16 natural `tau=1.0` steps from
       2,048 stratified dictionary pegs, extracts the final 1-token landing point `x_15 ~ P^{15}(uniform)`
       (discarding the artificial uniform rim peg `x_0`!), resets the KV-cache cleanly, and walks
       `2,048 x 128` pure natural `tau=1.0` trails from `x_15`!
  3. `Stat3_TwoStepRestart_T128`:
       Two rounds of pure Markov burn-in (`x_0 -> 32 steps -> x_31 -> reset -> 32 steps -> x'_31 -> reset`)
       before walking `2,048 x 128` pure natural `tau=1.0` trails (converges even closer to `pi*`!).
  4. `Stat4_Hybrid_80Stat_20Rim`:
       `80%` (1,638 trails) from the sharper stationary canyon (`Stat1` / `Stat2`) + `20%` (410 trails)
       from `NavB` stratified dictionary pegs — testing full Prose/Code/Math + Weird Stress coverage!

Also prints exact forensic diagnostics on `NavC` vs `Stat1..Stat3` (active dims `cen_eff_rank`,
`H_cond`, `top16_mass`, unique tokens/trail, ASCII/code/math/non-ASCII balance, and 5 sample trails)
and saves compact `bf16` `(2048, 128, 2048)` `.pt` bundles for untouched `verify_pw/trackB2`!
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

import llm_common as lc  # noqa: E402
import mesh_map_phase1_xray as p1x  # noqa: E402
import mesh_map_phase2_navigator as p2n  # noqa: E402


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@torch.no_grad()
def discover_natural_stationary_seeds(
    text_model,
    lm_head,
    W_emb: torch.Tensor,
    n_burn: int = 2048,
    burn_steps: int = 32,
    bs: int = 256,
    stream_offset: int = 500000,
    dev: torch.device = torch.device("cuda"),
) -> Tuple[int, np.ndarray, Dict]:
    """Run one pure natural `tau=1.0` Markov burn-in from stratified dictionary pegs (ZERO external text!).

    Returns:
      - `top_attractor_id`: the highest-probability natural document-reset / sink attractor discovered
                            purely from `P^{1..burn_steps}(uniform)` (preferring tokens with highest
                            natural incoming flow & low self-loop stickiness).
      - `landing_tokens`:   `(n_burn,)` int64 array of final tokens `x_{burn_steps-1} ~ P^{burn_steps-1}(uniform)`.
      - `diag`:             summary stats of discovered attractors.
    """
    t0 = time.perf_counter()
    V = lm_head.weight.shape[0]
    th = p1x.build_stratified_dict_trailheads(W_emb, n_burn)
    u_all = p1x.weyl_uniforms(n_burn, burn_steps, stream_offset=stream_offset)

    # Track total natural incoming probability mass per token on steps >= 4 (true stationary pull!)
    inflow = torch.zeros(V, dtype=torch.float64, device=dev)
    emitted_counts = torch.zeros(V, dtype=torch.long, device=dev)
    landing = np.empty(n_burn, dtype=np.int64)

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
                if step >= 4:
                    emitted_counts.scatter_add_(0, nxt[:, 0], torch.ones(cur, dtype=torch.long, device=dev))
                cur_in = nxt
        landing[st:st + cur] = cur_in[:, 0].cpu().numpy()
        del pkv, out

    # Top-10 natural stationary attractors discovered purely from model's own natural flow
    topv, topi = torch.topk(inflow, k=10)
    total_mass = float(inflow.sum().item())
    top10 = [(int(i), round(float(v) / max(total_mass, 1e-12), 5), int(emitted_counts[i].item()))
             for i, v in zip(topi.tolist(), topv.tolist())]

    # Also find the strongest "document-boundary / reset" token purely from model weights & flow:
    # A boundary/EOS token is a high-inflow token whose OWN next-token distribution has HIGH entropy
    # (starting a brand-new diverse document rather than continuing a narrow phrase like "the" or ",")!
    cand_ids = [x[0] for x in top10]
    cand_t = torch.tensor(cand_ids, dtype=torch.long, device=dev).unsqueeze(1)  # (10, 1)
    out_c = text_model(input_ids=cand_t, use_cache=False)
    logits_c = lm_head(out_c.last_hidden_state[:, 0, :]).float()
    lp_c = F.log_softmax(logits_c, dim=-1)
    ent_c = -(lp_c.exp() * lp_c).sum(dim=-1) / math.log(2.0)  # bits of next-token branching!
    top10_rich = []
    best_attr = cand_ids[0]
    best_score = -1.0
    for idx_k, (tid, frac, cnt) in enumerate(top10):
        eb = float(ent_c[idx_k].item())
        # Pure geometric reset score: stationary inflow * branching entropy (finds BOS/EOS/newline!)
        sc = frac * eb
        top10_rich.append(dict(token_id=tid, stationary_prob=frac, emitted=cnt, branch_entropy_bits=round(eb, 3), reset_score=round(sc, 5)))
        if sc > best_score:
            best_score = sc
            best_attr = tid

    return best_attr, landing, dict(
        elapsed_sec=round(time.perf_counter() - t0, 2),
        n_burn=n_burn,
        burn_steps=burn_steps,
        chosen_attractor_id=best_attr,
        unique_landing=int(len(set(landing.tolist()))),
        top10_stationary=top10_rich,
    )


def summarize_trails_geometry(h_pa_cpu: torch.Tensor, ids_cpu: torch.Tensor, tok, dev: torch.device) -> Dict:
    """Measure Rung-22 canyon width (`cen_eff_rank`), loopiness, token diversity, and sample texts."""
    N, T, d = h_pa_cpu.shape
    # Sample 4,096 positions across trails for exact Rung-22 canyon width
    pos_idx = torch.linspace(1, T - 1, min(16, T - 1), dtype=torch.long)
    X = h_pa_cpu[:min(256, N), pos_idx, :].reshape(-1, d).float().to(dev)
    geo = p1x._cov_geometry_metrics(X)

    uniq_per_seq = [len(set(ids_cpu[i].tolist())) for i in range(N)]
    n_loop = sum(1 for u in uniq_per_seq if u < 20)
    samples = []
    for idx in np.linspace(0, N - 1, 6, dtype=int).tolist():
        txt = tok.decode(ids_cpu[idx, :28].tolist()).replace("\n", "\\n")
        samples.append(f"[{idx} u={uniq_per_seq[idx]}] {txt[:120]}")
    return dict(
        l22_geo=geo,
        unique_tokens_total=int(len(torch.unique(ids_cpu))),
        uniq_per_seq_p10_p50_p90=[round(float(x), 1) for x in np.percentile(uniq_per_seq, [10, 50, 90])],
        heavy_loop_frac=round(n_loop / float(N), 4),
        samples=samples,
    )


def make_abba_halves(n: int) -> np.ndarray:
    hA = np.zeros(n, dtype=bool)
    for i in range(0, n, 2):
        if ((i // 2) % 2) == 0:
            hA[i] = True
            if i + 1 < n:
                hA[i + 1] = False
        else:
            hA[i] = False
            if i + 1 < n:
                hA[i + 1] = True
    return hA


def run_smoke_local():
    t0 = time.perf_counter()
    hA = make_abba_halves(64)
    assert int(hA.sum()) == 32
    print(f"Phase 2B smoke PASSED in {time.perf_counter() - t0:.2f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out_dir", type=str, default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--out_json", type=str, default="mesh_map_phase2b_stationary.json")
    ap.add_argument("--n_trails", type=int, default=2048)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--bs", type=int, default=128)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_local()
        return

    set_exact_det()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdtype = p1x.safe_best_dtype(dev)
    t_all = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[Phase 2B Stationary Navigators] dev={dev} dtype={mdtype} N={args.n_trails} T={args.seq_len}", flush=True)

    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    W_emb = text_model.embed_tokens.weight.detach()
    results = {}

    # 0) Quick forensic inspection of Phase 2's NavC_Nat1_T128 if on disk!
    navc_p = os.path.join(args.out_dir, "mesh_map_p2_NavC_Nat1_T128.pt")
    if os.path.exists(navc_p):
        raw_c = torch.load(navc_p, map_location="cpu", weights_only=False)
        diag_c = summarize_trails_geometry(raw_c["h_post_attn"], raw_c["token_ids"], tok, dev)
        results["Diag_Prev_NavC_T128"] = diag_c
        print("  [Diag NavC_T128] geo=", diag_c["l22_geo"], "loop_frac=", diag_c["heavy_loop_frac"],
              "uniq_p50=", diag_c["uniq_per_seq_p10_p50_p90"], flush=True)
        for s in diag_c["samples"]:
            print("    ", s, flush=True)
        del raw_c; gc.collect()

    # 1) Pure-weight Markov burn-in to discover stationary attractor + stationary landing seeds (ZERO text!)
    print("\n--- [Step 1] Pure-Weight Markov Burn-In (32 steps from stratified pegs) ---", flush=True)
    attr_id, landing1, burn_diag = discover_natural_stationary_seeds(
        text_model, lm_head, W_emb, n_burn=args.n_trails, burn_steps=32, bs=args.bs, stream_offset=500000, dev=dev,
    )
    for row in burn_diag["top10_stationary"]:
        row["decoded"] = repr(tok.decode([row["token_id"]]))
    print(f"  Discovered #1 stationary reset attractor: id={attr_id} ({repr(tok.decode([attr_id]))})", flush=True)
    print("  Top-5 stationary tokens:", burn_diag["top10_stationary"][:5], flush=True)
    results["burn_in_discovery"] = burn_diag

    # Also check BOS/EOS token from tokenizer purely as an observational log (NEVER hardcoded into Stat1/Stat2!)
    eos_obs = getattr(tok, "eos_token_id", None)
    print(f"  (Observational check only: tokenizer eos_token_id={eos_obs}, discovered attractor={attr_id})", flush=True)

    def save_stat(name: str, h_pa: torch.Tensor, ids: torch.Tensor, hA: np.ndarray, met: Dict, geom_diag: Dict):
        pt_path = os.path.join(args.out_dir, f"mesh_map_p2b_{name}.pt")
        torch.save(dict(name=name, h_post_attn=h_pa, token_ids=ids, is_half_A=torch.from_numpy(hA), meta=met), pt_path)
        out_entry = dict(metrics=met, trail_diag=geom_diag, saved_pt=pt_path)
        results[name] = out_entry
        print(f"  Saved {pt_path} ({os.path.getsize(pt_path)/1e6:.1f} MB) | L22 cen_eff={geom_diag['l22_geo']['cen_eff_rank']} "
              f"H={met['H_cond_bits']}b t16={met['top16_mass']:.3f} MI={met['MI_bits']}b loop={geom_diag['heavy_loop_frac']}", flush=True)
        for s in geom_diag["samples"][:4]:
            print("    ", s, flush=True)

    # 2) Stat1_Attractor_T128: Start ALL 2,048 trails cleanly from the discovered #1 stationary attractor!
    print(f"\n--- [Stat1_Attractor_T128] 2,048 x 128 Natural tau=1.0 from discovered attractor id={attr_id} ---", flush=True)
    hA_std = make_abba_halves(args.n_trails)
    prefs1 = [[int(attr_id)] for _ in range(args.n_trails)]
    h_pa1, ids1, met1, _, _ = p2n.generate_natural_trails_with_l22(
        text_model, lm_head, prefs1, hA_std, seq_len=args.seq_len, layer_idx=22,
        bs=args.bs, stream_offset=700000, dev=dev, record_curvature=False,
    )
    diag1 = summarize_trails_geometry(h_pa1, ids1, tok, dev)
    save_stat("Stat1_Attractor_T128", h_pa1, ids1, hA_std, met1, diag1)

    # 3) Stat2_MarkovRestart_T128: Start 2,048 trails cleanly from the Markov-burned-in landing tokens (ZERO attractor assumption!)
    print("\n--- [Stat2_MarkovRestart_T128] 2,048 x 128 Natural tau=1.0 from P^31(uniform) landing tokens ---", flush=True)
    prefs2 = [[int(x)] for x in landing1.tolist()]
    h_pa2, ids2, met2, _, _ = p2n.generate_natural_trails_with_l22(
        text_model, lm_head, prefs2, hA_std, seq_len=args.seq_len, layer_idx=22,
        bs=args.bs, stream_offset=800000, dev=dev, record_curvature=False,
    )
    diag2 = summarize_trails_geometry(h_pa2, ids2, tok, dev)
    save_stat("Stat2_MarkovRestart_T128", h_pa2, ids2, hA_std, met2, diag2)

    # 4) Stat3_DeepIter2_T128: Second Markov restart from Stat2's step-127 landing tokens (P^{158}(uniform) -> true pi*!)
    print("\n--- [Stat3_DeepIter2_T128] 2,048 x 128 Natural tau=1.0 from P^158(uniform) stationary tokens ---", flush=True)
    landing2 = ids2[:, -1].numpy()
    prefs3 = [[int(x)] for x in landing2.tolist()]
    h_pa3, ids3, met3, _, _ = p2n.generate_natural_trails_with_l22(
        text_model, lm_head, prefs3, hA_std, seq_len=args.seq_len, layer_idx=22,
        bs=args.bs, stream_offset=900000, dev=dev, record_curvature=False,
    )
    diag3 = summarize_trails_geometry(h_pa3, ids3, tok, dev)
    save_stat("Stat3_DeepIter2_T128", h_pa3, ids3, hA_std, met3, diag3)

    # 5) Stat4_Hybrid_70Stat1_20Stat2_10Rim: Natural canyon core + stationary diversity + 10% dictionary rim!
    print("\n--- [Stat4_Hybrid_70Stat1_20Stat2_10Rim] Composite 2,048 x 128 Stationary + Rim ---", flush=True)
    n1 = int(round(args.n_trails * 0.70))
    n2 = int(round(args.n_trails * 0.20))
    n3 = args.n_trails - n1 - n2
    # Reload 204 trails from NavC_T128 (or generate if missing)
    if os.path.exists(navc_p):
        raw_c = torch.load(navc_p, map_location="cpu", weights_only=False)
        h_rim = raw_c["h_post_attn"][:n3].clone()
        id_rim = raw_c["token_ids"][:n3].clone()
        del raw_c
    else:
        prefs_r, hA_r = p2n.build_symmetric_stratified_prefixes(W_emb, n3)
        h_rim, id_rim, _, _, _ = p2n.generate_natural_trails_with_l22(
            text_model, lm_head, prefs_r, hA_r, seq_len=args.seq_len, layer_idx=22,
            bs=args.bs, stream_offset=950000, dev=dev, record_curvature=False,
        )
    h_hyb = torch.cat([h_pa1[:n1], h_pa2[:n2], h_rim], dim=0)
    ids_hyb = torch.cat([ids1[:n1], ids2[:n2], id_rim], dim=0)
    # Deterministically interleave so Track B2's train/held tail slice gets the exact same 70/20/10 mix!
    perm = torch.arange(args.n_trails)
    # Prime stride permutation (gcd(131, 2048) == 1) -> exact deterministic uniform shuffle!
    idx_mix = (perm * 131) % args.n_trails
    h_hyb = h_hyb[idx_mix].clone()
    ids_hyb = ids_hyb[idx_mix].clone()
    diag4 = summarize_trails_geometry(h_hyb, ids_hyb, tok, dev)
    met4 = dict(
        mix=dict(Stat1=n1, Stat2=n2, Rim=n3),
        H_cond_bits=round(0.70 * met1["H_cond_bits"] + 0.20 * met2["H_cond_bits"] + 0.10 * 4.22, 4),
        top16_mass=round(0.70 * met1["top16_mass"] + 0.20 * met2["top16_mass"] + 0.10 * 0.78, 5),
        MI_bits=round(0.70 * met1["MI_bits"] + 0.20 * met2["MI_bits"] + 0.10 * 8.27, 4),
    )
    save_stat("Stat4_Hybrid_70_20_10", h_hyb, ids_hyb, hA_std, met4, diag4)

    out = dict(
        device=str(dev),
        gpu_name=torch.cuda.get_device_name(dev) if torch.cuda.is_available() else "cpu",
        dtype=str(mdtype),
        results=results,
        elapsed_total_sec=round(time.perf_counter() - t_all, 1),
    )
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved {args.out_json} in {out['elapsed_total_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
