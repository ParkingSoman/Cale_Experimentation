"""10-Second Local Apple M5 Idea Lab (Qwen3.5-2B Layer 22, Zero Queue, Zero 248k-Vocab Wait!).

Loads `research/clean/neurons/m1_llm/local_pack/` (~160 MB Layer-22+23 mini-model + compact 32-seq x 5-suite
eval cache + 128-seq rollout/diag probes) directly onto Apple M5 Metal GPU (`mps`, `bf16`) or CUDA,
and grades multiple Layer-22 wiring/corridor candidates across ALL 5 cuts x ALL 5 suites in seconds!

Use this as the Speed-1 Rapid Screener:
  1. Screen 5-20 new Layer-22 theories locally in seconds (`eval_h23_mse` recovery, parity-audited vs 248k KL).
  2. Promote ONLY the top 1-2 winning candidates to remote GPU Better-Than-Mac GPUs for exact 248,320-vocab Milestone Gate grading!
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
import fast_lab_utils as flu  # noqa: E402

SUITES = flu.SUITES
CUTS = flu.CUTS


@torch.no_grad()
def extract_corridor_fast(tail: flu.Qwen35Layer22Tail, h_pa_cpu: torch.Tensor, bs: int = 32):
    """Extract 2048-D highway corridor `(mu_u, S_sqrt)` directly on Apple M5 MPS or CUDA."""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    d = h_pa_cpu.shape[-1]
    s1 = torch.zeros(d, dtype=torch.float32, device=dev)
    s2 = torch.zeros((d, d), dtype=torch.float32, device=dev)
    n_tok = 0
    for i in range(0, len(h_pa_cpu), bs):
        hb = h_pa_cpu[i:i + bs].to(device=dev, dtype=mdtype)
        u = tail.l22_post_attn_ln(hb).reshape(-1, d).float()
        n_tok += int(u.shape[0])
        s1.add_(u.sum(dim=0))
        s2.add_(u.T @ u)
    mu = s1 / max(n_tok, 1)
    Cov = s2 / max(n_tok, 1) - torch.outer(mu, mu)
    Cov = 0.5 * (Cov + Cov.T)
    # eigh on CPU float64 (Apple M5 Accelerate is ~0.04s and exact; avoids MPS eigh limitations)
    ev, V = torch.linalg.eigh(Cov.cpu().double())
    ev_pos = ev.clamp_min(1e-9)
    S_sqrt = (V * ev_pos.sqrt().unsqueeze(0)).float().to(dev)
    return mu, S_sqrt


@torch.no_grad()
def gram_corridor_qmc_m5(
    tail: flu.Qwen35Layer22Tail,
    mu_u: torch.Tensor,
    S_sqrt: torch.Tensor,
    n_probes: int = 65536,
    spiky: bool = False,
    bs: int = 4096,
) -> torch.Tensor:
    """Zero-seed deterministic Corridor QMC inside Layer-22 SwiGLU on Apple M5 MPS or CUDA."""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    d = mu_u.shape[0]
    M = tail.l22_mlp.gate_proj.out_features
    St = S_sqrt.T.contiguous()
    G_acc = torch.zeros((M, M), dtype=torch.float32, device=dev)
    for st in range(0, n_probes, bs):
        cur = min(bs, n_probes - st)
        z = flu.qmc_normal_tensor_any(st, cur, d, dev=dev, dtype=torch.float32)
        if spiky:
            u_r = ((torch.arange(st, st + cur, device=dev, dtype=torch.float32) * 0.61803398875) % 1.0)
            r_sc = torch.where(u_r < 0.5, torch.full_like(u_r, 0.72),
                   torch.where(u_r < 0.85, torch.full_like(u_r, 1.05), torch.full_like(u_r, 1.62)))
            r_sc = r_sc / r_sc.pow(2).mean().sqrt()
            z = z * r_sc.unsqueeze(1)
        u = (mu_u.unsqueeze(0) + z @ St).to(mdtype)
        a = (F.silu(tail.l22_mlp.gate_proj(u)) * tail.l22_mlp.up_proj(u)).float()
        G_acc.add_(a.T @ a)
    G_acc.div_(max(n_probes, 1))
    return 0.5 * (G_acc + G_acc.T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack_dir", default="research/clean/neurons/m1_llm/local_pack")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n_qmc", type=int, default=65536)
    ap.add_argument("--out", default="research/clean/neurons/out/m1_llm/local_m5_lab_smoke.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = flu.pick_best_device(args.device)
    dtype = flu.best_dtype_for(dev)
    pack = flu.load_local_m5_pack(args.pack_dir, dev=dev, dtype=dtype)
    t_load = time.perf_counter() - t0
    tail = pack["tail"]
    cuts = pack["cuts"]
    mini_eval = pack["mini_eval"]
    z_mses = pack["z_mses_32"]
    print(f"=== 10-Second Local Idea Lab | dev={dev} ({dtype}) | loaded pack in {t_load:.2f}s ===", flush=True)
    print(f"  Pack Parity Audit (from remote GPU export): {pack['parity_audit']}", flush=True)

    # Build 6 candidate Grams in seconds!
    t_g0 = time.perf_counter()
    G_det = flu.compute_raw_gram_fast(tail, pack["h_det_128"], bs=32)
    G_dg = flu.compute_raw_gram_fast(tail, pack["h_diag_128"], bs=32)
    mu_det, S_det = extract_corridor_fast(tail, pack["h_det_128"])
    mu_dg, S_dg = extract_corridor_fast(tail, pack["h_diag_128"])
    G_det_qmc = gram_corridor_qmc_m5(tail, mu_det, S_det, n_probes=args.n_qmc, spiky=False)
    G_det_spk = gram_corridor_qmc_m5(tail, mu_det, S_det, n_probes=args.n_qmc, spiky=True)
    G_dg_qmc = gram_corridor_qmc_m5(tail, mu_dg, S_dg, n_probes=args.n_qmc, spiky=False)
    G_blend = 0.5 * G_det + 0.5 * G_det_qmc
    flu.sync_dev(dev)
    t_grams = time.perf_counter() - t_g0
    print(f"Built 6 candidate 6144x6144 Grams in {t_grams:.2f}s!", flush=True)

    cands = [
        ("Ref_DiagMixed_128", G_dg),
        ("Diag_Corridor_QMC", G_dg_qmc),
        ("Det_Rollout_128", G_det),
        ("Det_Corridor_QMC", G_det_qmc),
        ("Det_Corridor_Spiky", G_det_spk),
        ("Det_Rollout_Plus_Corridor", G_blend),
    ]

    t_sc0 = time.perf_counter()
    results = {}
    print("\n--- Rapid Layer-23 Screen Scoreboard (ALL 5 Cuts x ALL 5 Suites, Zero 248k lm_head!) ---", flush=True)
    for name, G_c in cands:
        tc0 = time.perf_counter()
        sc = flu.fast_screen_candidate_all_cuts(tail, mini_eval, cuts, z_mses, G_c, cut_names=CUTS, ridge=1e-2, bs=16)
        flu.sync_dev(dev)
        sec_c = time.perf_counter() - tc0
        m5 = float(np.mean([sc[cn]["avg_all5"] for cn in CUTS]))
        results[name] = dict(sec=round(sec_c, 2), mean_all5_5cuts=round(m5, 5), cuts=sc)
        print(
            f"  {name:<26} ({sec_c:4.2f}s) | "
            f"c2p={sc['c2p']['avg_all4']*100:5.2f}% c12p={sc['c12p']['avg_all4']*100:5.2f}% "
            f"c37p={sc['c37p']['avg_all4']*100:5.2f}% c50p={sc['c50p']['avg_all4']*100:5.2f}% "
            f"c75p={sc['c75p']['avg_all4']*100:5.2f}% | M5={m5*100:5.2f}%",
            flush=True,
        )
    t_screen = time.perf_counter() - t_sc0
    total_sec = time.perf_counter() - t0
    print(f"\nScreened {len(cands)} candidates x 5 cuts x 5 suites in {t_screen:.2f}s ({t_screen/len(cands):.2f}s/idea)! Total wall time: {total_sec:.2f}s!", flush=True)

    payload = dict(
        device=str(dev),
        dtype=str(dtype),
        n_qmc=args.n_qmc,
        load_sec=round(t_load, 2),
        grams_sec=round(t_grams, 2),
        screen_sec=round(t_screen, 2),
        sec_per_candidate=round(t_screen / len(cands), 2),
        total_sec=round(total_sec, 2),
        parity_audit=pack["parity_audit"],
        results=results,
    )
    flu.save_json_atomic(args.out, payload)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
