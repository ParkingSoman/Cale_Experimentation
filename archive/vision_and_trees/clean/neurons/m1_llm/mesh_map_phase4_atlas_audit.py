#!/usr/bin/env python3
"""Phase 4 Audit: 2.10M-Token 32-Canyon Atlas Autopsy + Unstarved 100% Canyon-Completeness Proof!

Merges the 4 parallel shards (`16,384 x 128 = 2,097,152` pure zero-text natural tokens across 32
orthogonal discovered canyon attractors) and runs THREE decisive tests on Qwen3.5-2B Rung 22:

  1. Part 1 — Exact 2.10M-Token Multi-Attractor Geometric Autopsy + Half-A/Half-B Certification:
       - Reconstructs exact float64 `G_A`, `G_B` (`6144x6144`), `Gu` (`2048x2048`), `mu` (`2048`)
         across all 2.10M tokens -> runs exact `forensic_audit_f64` (0 flips? min row corr?).
       - Compares directly against `Real Diverse / Prose / Code / Math / Foreign` on all 6,144 neurons,
         18.87M pairs, and 2,048-D subspaces — specifically checking whether Stat1's 498-neuron
         Foreign/JSON blind spot collapsed!
  2. Part 2 — Neutral Zero-Text Multi-Attractor Map (`pi_D == 1.0`, uniform 64 trails x 32 canyons):
       - Runs clean `Track A1` Balanced Read/Write (`NatWhit_RW`, `max_iter=20`) on `c37p` & `c75p`
         vs. `Real_Diverse262k` & `Stat1` across all 4 spaces (5 suites, top-1 match, wire alignment, takeovers).
  3. Part 3 — THE UNSTARVED 100% CANYON-COMPLETENESS TEST (ONE Frozen Pure-Weight Atlas + Deleted-Neuron Config!):
       - Reads STRICTLY DELETED NEURONS `D` ONLY (`trail_e2[:, D]` across all 16,384 pure-weight trails —
         ZERO surviving neurons `K`, ZERO free wire edits, ZERO external text inside the Atlas!).
       - Fits 1 scalar per deleted neuron `beta_D` via L2-regularized logistic density ratio on `trail_e2[:, D]`
         and selects the top `2,048` pure-weight trails (`262,144` FULL DENSE UNSTARVED TOKENS, `ESS = 100%`!)
         from the 16,384-trail Atlas for EACH target (`diverse`, `prose`, `code`, `math`).
       - Grades head-to-head against the exact Real Target Ceilings (`Real Diverse / Prose / Code / Math`)
         across ALL 4 SPACES on `c75p` (and `diverse` + `math` on `c37p`), saving atomically after EVERY target!
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VERIFY_DIR = os.path.join(SCRIPT_DIR, "verify_pw")
for p in (SCRIPT_DIR, VERIFY_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import certify_treemap_100pct as ct  # noqa: E402
import exp2b_wordpicker_autopsy as wp  # noqa: E402
import exp2f_zero_constant_wiener as e2f  # noqa: E402
import fast_lab_utils as flu  # noqa: E402
import llm_common as lc  # noqa: E402
import mesh_map_phase1_xray as p1x  # noqa: E402
import rw_fp1_apples_to_apples as fp1  # noqa: E402
import rw_fp_direct_weight_microscope as mic  # noqa: E402
import trackA1_lock_read_write_real as ta1  # noqa: E402
import trackA2_lock_config_real as ta2  # noqa: E402

SUITES = flu.SUITES
torch.set_grad_enabled(True)


def set_exact_det():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def unpack_sym_triu(triu_vec: torch.Tensor, M: int) -> torch.Tensor:
    mat = torch.zeros((M, M), dtype=torch.float64)
    iu = torch.triu_indices(M, M, offset=0)
    vals = triu_vec.double()
    mat[iu[0], iu[1]] = vals
    mat[iu[1], iu[0]] = vals
    return mat


@torch.no_grad()
def compute_per_trail_e2_for_hpa(tail: flu.Qwen35Layer22Tail, h_pa_cpu: torch.Tensor, bs: int = 32) -> torch.Tensor:
    """Exact per-trail mean squared neuron energy `(N, M)` float32 for real-domain `h_post_attn`."""
    dev = tail.norm.weight.device
    mdtype = tail.norm.weight.dtype
    N, T, _ = h_pa_cpu.shape
    M = tail.l22_mlp.gate_proj.out_features
    out = torch.empty((N, M), dtype=torch.float32, device="cpu")
    for st in range(0, N, bs):
        ed = min(N, st + bs)
        hb = h_pa_cpu[st:ed].to(device=dev, dtype=mdtype)
        ub = tail.l22_post_attn_ln(hb)[:, 1:, :]  # match shard convention: steps 1..T-1
        a = (F.silu(tail.l22_mlp.gate_proj(ub)) * tail.l22_mlp.up_proj(ub)).float()
        out[st:ed] = a.pow(2).mean(dim=1).cpu()
    return out


def select_trails_deleted_only(
    atlas_e2_cpu: torch.Tensor,   # (N_atlas, M) fp16/f32 — strictly Pure-Weight Atlas!
    tgt_e2_cpu: torch.Tensor,     # (N_tgt, M) f32 — target domain per-trail neuron energies
    D: Sequence[int],             # STRICTLY deleted neurons ONLY! Zero access to surviving K!
    n_select: int = 2048,
    steps: int = 160,
    lr: float = 0.08,
    dev: torch.device = torch.device("cuda"),
) -> Tuple[torch.Tensor, Dict]:
    """Select `n_select` trails out of `N_atlas` reading STRICTLY deleted neurons `D` ONLY!

    Fits ONE scalar `beta_d` per deleted neuron `d in D` (L2-regularized logistic density ratio on
    per-trail log-energy features `log(1 + e2_d / mean_atlas_e2_d)`), scores every Atlas trail
    strictly via `s_n = sum_{d in D} beta_d * phi_{n,d}`, and returns the top `n_select` trail indices!
    """
    D_t = torch.as_tensor(D, dtype=torch.long)
    Xa = atlas_e2_cpu[:, D_t].float()  # (N_atlas, |D|)
    Xt = tgt_e2_cpu[:, D_t].float()    # (N_tgt, |D|)
    e2_ref = Xa.mean(dim=0).clamp_min(1e-6)
    Phi_a = torch.log1p(Xa / e2_ref.unsqueeze(0)).to(dev)
    Phi_t = torch.log1p(Xt / e2_ref.unsqueeze(0)).to(dev)
    mu_p = Phi_a.mean(dim=0, keepdim=True)
    Phi_a = Phi_a - mu_p
    Phi_t = Phi_t - mu_p

    nD = len(D)
    with torch.enable_grad():
        beta = nn.Parameter(torch.zeros(nD, device=dev, dtype=torch.float32))
        bias = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32))
        opt = torch.optim.Adam([beta, bias], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            la = Phi_a @ beta + bias
            lt = Phi_t @ beta + bias
            loss = F.softplus(la).mean() + F.softplus(-lt).mean() + 2e-2 * beta.pow(2).mean()
            loss.backward()
            opt.step()

    with torch.no_grad():
        bf = beta.detach().float()
        b0 = float(bias.detach().item())
        scores_a = (Phi_a @ bf).cpu()
        scores_t = (Phi_t @ bf).cpu()
        sep_acc = float(0.5 * ((scores_t + b0 > 0).float().mean().item() + (scores_a + b0 <= 0).float().mean().item()))
        top_vals, top_idx = torch.topk(scores_a, k=min(n_select, len(scores_a)), sorted=True)
        # Also compute exact full-atlas soft-weight ESS for comparison (showing how much larger 16,384 pool is!)
        lw = (scores_a - scores_a.max()).clamp(-10.0, 0.0).double()
        w_soft = lw.exp()
        ess_trails = float((w_soft.sum().pow(2) / w_soft.pow(2).sum()).item())

    return top_idx.long(), dict(
        n_atlas=int(len(scores_a)),
        n_selected=int(len(top_idx)),
        sep_acc=round(sep_acc, 4),
        soft_ess_trails=round(ess_trails, 1),
        score_sel_min_med_max=[round(float(top_vals[-1]), 3), round(float(top_vals.median()), 3), round(float(top_vals[0]), 3)],
        score_atlas_med=round(float(scores_a.median()), 3),
    )


def run_smoke_local():
    t0 = time.perf_counter()
    torch.manual_seed(0)
    Xa = torch.rand(512, 64)
    Xt = torch.rand(64, 64)
    Xt[:, :8] *= 5.0
    Xa[:64, :8] *= 5.0
    idx, info = select_trails_deleted_only(Xa, Xt, list(range(32)), n_select=64, steps=60, dev=torch.device("cpu"))
    hit = float((idx < 64).float().mean().item())
    assert hit > 0.85, f"Expected high precision selecting matching trails: hit={hit}"
    print(f"Phase 4 Atlas Audit smoke PASSED in {time.perf_counter()-t0:.2f}s! hit={hit:.3f} info={info}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data_dir", default="/tmp/gpu_scratch/m1_llm")
    ap.add_argument("--k_canyons", type=int, default=32)
    ap.add_argument("--n_shards", type=int, default=4)
    ap.add_argument("--n_select", type=int, default=2048)
    ap.add_argument("--max_iter", type=int, default=20)
    ap.add_argument("--out_json", default="./mesh_map_phase4_atlas_audit.json")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_local()
        return

    set_exact_det()
    t0 = time.perf_counter()
    dev = flu.pick_best_device("auto")
    mdtype = p1x.safe_best_dtype(dev)
    base = args.data_dir
    print(f"[Phase 4 Atlas 100%-Optimum Audit] dev={dev} dtype={mdtype} K={args.k_canyons} shards={args.n_shards}", flush=True)

    # =========================================================================
    # STEP 1: Merge All 4 Shards (`16,384 x 128 = 2.10M` Pure-Weight Natural Tokens!)
    # =========================================================================
    M = 6144
    d = 2048
    ids_list, can_list, e2_list = [], [], []
    G_A = torch.zeros((M, M), dtype=torch.float64)
    G_B = torch.zeros((M, M), dtype=torch.float64)
    Gu_sum = torch.zeros((d, d), dtype=torch.float64)
    mu_sum = torch.zeros(d, dtype=torch.float64)
    n_tok_A, n_tok_B, n_tok_tot = 0, 0, 0
    shard_summaries = []

    for sid in range(args.n_shards):
        sp = os.path.join(base, f"canyon_atlas_{args.k_canyons}_shard{sid}.pt")
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        ids_list.append(sh["token_ids"])
        can_list.append(sh["canyon_of_trail"])
        e2_list.append(sh["trail_e2"])
        G_A.add_(unpack_sym_triu(sh["GA_triu"], M))
        G_B.add_(unpack_sym_triu(sh["GB_triu"], M))
        Gu_sum.add_(sh["Gu_sum"].double())
        mu_sum.add_(sh["mu_sum"].double())
        n_tok_A += int(sh["n_tok_A"])
        n_tok_B += int(sh["n_tok_B"])
        n_tok_tot += int(sh["n_tok_tot"])
        shard_summaries.append(sh["summary"])
        del sh
    gc.collect()

    all_ids = torch.cat(ids_list, dim=0)      # (16384, 128) int32
    all_can = torch.cat(can_list, dim=0)      # (16384,) int16
    all_e2 = torch.cat(e2_list, dim=0)        # (16384, 6144) fp16
    del ids_list, can_list, e2_list; gc.collect()
    N_atlas = int(all_ids.shape[0])
    print(f"  Merged {N_atlas} trails x {all_ids.shape[1]} = {n_tok_tot:,} non-step0 tokens across {args.k_canyons} canyons!", flush=True)

    # Full 2.10M-token Half-A vs Half-B forensic audit
    ab_audit, _, _, _, _ = ct.forensic_audit_f64(G_A.to(dev), G_B.to(dev))
    G_atlas = (G_A + G_B).div_(float(n_tok_tot))
    mu_atlas = mu_sum.div(float(n_tok_tot))
    C_atlas = 0.5 * ((Gu_sum / float(n_tok_tot) - torch.outer(mu_atlas, mu_atlas)) + (Gu_sum / float(n_tok_tot) - torch.outer(mu_atlas, mu_atlas)).T)
    e2_atlas_vec = G_atlas.diagonal().clamp_min(1e-12)
    del G_A, G_B, Gu_sum, mu_sum; gc.collect()

    out = dict(
        device=str(dev), dtype=str(mdtype), k_canyons=args.k_canyons, n_atlas_trails=N_atlas,
        n_tokens_total=n_tok_tot, shard_summaries=shard_summaries,
        atlas_2M_half_ab={k: ab_audit[k] for k in (
            "global_offdiag_corr", "global_mae", "global_max_err",
            "sign_flips_gt05", "sign_flips_gt15", "top32_sibling_overlap",
            "row_corr_min", "row_corr_p01", "row_corr_med", "n_alive_rms_gt_001", "n_ge_099", "rms_rel_err_med",
        )},
        part1_autopsy={}, part2_neutral={}, part3_unstarved_canyon_completeness={},
    )
    print("  [2.10M-Token Atlas Half-A/B Audit]", json.dumps(out["atlas_2M_half_ab"]), flush=True)

    def save_atomic():
        tmp = args.out_json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=2)
        os.replace(tmp, args.out_json)
        cp_dst = os.path.join(base, os.path.basename(args.out_json))
        with open(cp_dst + ".tmp", "w") as f:
            json.dump(out, f, indent=2)
        os.replace(cp_dst + ".tmp", cp_dst)

    # Load tail + real domain h_post_attn to run Part 1 Autopsy + compute target deleted-neuron signatures!
    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    eb = torch.load(os.path.join(base, "eval_bundle.pt"), map_location="cpu", weights_only=False)
    cuts = eb["cuts"]
    div_raw = torch.load(os.path.join(base, "fast_l22_diverse_train.pt"), map_location="cpu", weights_only=False)
    h_real_div = div_raw["tr_hpa"].clone().to(mdtype)
    del div_raw
    h_real_domains = {
        "diverse": h_real_div,
        "prose": h_real_div[0:512].clone(),
        "code": h_real_div[512:1024].clone(),
        "math": h_real_div[1024:1536].clone(),
        "foreign": h_real_div[1536:2048].clone(),
    }

    # =========================================================================
    # PART 1: Exact 2.10M-Token Multi-Attractor Geometric Autopsy vs Real Domains!
    # =========================================================================
    print("\n=== PART 1: 2.10M-Token 32-Canyon Atlas Geometric Autopsy vs Real Domains ===", flush=True)
    _, Q_a = torch.linalg.eigh(C_atlas)
    Q_a_64 = Q_a[:, -64:].double()
    Q_a_256 = Q_a[:, -256:].double()
    G_atlas_dev = G_atlas.to(dev)

    def gram_cmp(Ga: torch.Tensor, Gb: torch.Tensor) -> Dict[str, float]:
        da = Ga.diagonal().clamp_min(1e-12).sqrt()
        db = Gb.diagonal().clamp_min(1e-12).sqrt()
        Ca = (Ga / (da.unsqueeze(1) * da.unsqueeze(0))).clamp(-1.0, 1.0)
        Cb = (Gb / (db.unsqueeze(1) * db.unsqueeze(0))).clamp(-1.0, 1.0)
        iu = torch.triu_indices(M, M, offset=1, device=dev)
        va, vb = Ca[iu[0], iu[1]], Cb[iu[0], iu[1]]
        vac, vbc = va - va.mean(), vb - vb.mean()
        pear = float((vac @ vbc / (vac.norm() * vbc.norm()).clamp_min(1e-12)).item())
        mae = float((va - vb).abs().mean().item())
        m15 = vb.abs() > 0.15
        s15 = float(((va[m15] * vb[m15]) > 0).float().mean().item()) if m15.any() else 1.0
        return dict(offdiag_corr=round(pear, 5), offdiag_mae=round(mae, 5), sign_acc_gt15=round(s15, 5))

    real_trail_e2 = {}
    with torch.no_grad():
        for name, h_r in h_real_domains.items():
            real_trail_e2[name] = compute_per_trail_e2_for_hpa(tail, h_r, bs=64)
            # Compute real domain mu, C_cen, G_n
            Gu_r = torch.zeros((d, d), dtype=torch.float64, device=dev)
            mu_r = torch.zeros(d, dtype=torch.float64, device=dev)
            Gn_r = torch.zeros((M, M), dtype=torch.float64, device=dev)
            nt = 0
            for st in range(0, len(h_r), 64):
                hb = h_r[st:st + 64].to(device=dev, dtype=mdtype)
                ub = tail.l22_post_attn_ln(hb)[:, 1:, :]
                uf = ub.reshape(-1, d).float()
                un = uf / uf.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
                mu_r.add_(un.double().sum(dim=0))
                Gu_r.add_((un.T @ un).double())
                a = (F.silu(tail.l22_mlp.gate_proj(ub)) * tail.l22_mlp.up_proj(ub)).reshape(-1, M).float()
                Gn_r.add_((a.T @ a).double())
                nt += int(a.shape[0])
            mu_r.div_(nt); Gu_r.div_(nt); Gn_r.div_(nt)
            mu_rc = mu_r.cpu()
            C_r = 0.5 * ((Gu_r.cpu() - torch.outer(mu_rc, mu_rc)) + (Gu_r.cpu() - torch.outer(mu_rc, mu_rc)).T)
            e2_r = Gn_r.diagonal().clamp_min(1e-12).cpu()
            ratio = (e2_r / e2_atlas_vec).numpy()
            mu_cos = float((mu_atlas @ mu_rc / (mu_atlas.norm() * mu_rc.norm()).clamp_min(1e-12)).item())
            tr_r = float(C_r.diagonal().sum().item())
            cap64 = float((Q_a_64.T @ C_r @ Q_a_64).diagonal().sum().item() / max(tr_r, 1e-12))
            cap256 = float((Q_a_256.T @ C_r @ Q_a_256).diagonal().sum().item() / max(tr_r, 1e-12))
            ev_r = torch.linalg.eigvalsh(C_r).clamp_min(0.0)
            own64 = float(ev_r[-64:].sum().item() / max(tr_r, 1e-12))
            own256 = float(ev_r[-256:].sum().item() / max(tr_r, 1e-12))
            gc_res = gram_cmp(G_atlas_dev, Gn_r)
            out["part1_autopsy"][f"atlas32_vs_{name}"] = dict(
                mu_cos=round(mu_cos, 5),
                var_in_atlas_top64=round(cap64, 4), real_own_top64=round(own64, 4),
                var_in_atlas_top256=round(cap256, 4), real_own_top256=round(own256, 4),
                neuron_energy_ratio_p05_p50_p95=[round(float(x), 3) for x in np.percentile(ratio, [5, 50, 95])],
                n_neurons_under_025x=int((ratio > 4.0).sum()),
                n_neurons_under_050x=int((ratio > 2.0).sum()),
                n_neurons_over_4x=int((ratio < 0.25).sum()),
                gram_18M_pairs=gc_res,
            )
            print(f"  [atlas32_vs_{name:7s}] mu_cos={mu_cos:.4f} under_025x={int((ratio>4.0).sum()):3d} (was Stat1: 124/208/44/98/498) "
                  f"gram_r={gc_res['offdiag_corr']:.4f} sign15={gc_res['sign_acc_gt15']:.4f} top256={cap256:.3f}/{own256:.3f}", flush=True)
            del Gn_r
    del G_atlas_dev, G_atlas, tail
    torch.cuda.empty_cache()
    save_atomic()

    # =========================================================================
    # STEP 2: Select Neutral + 4 Deleted-Neuron-Only Unstarved 2,048-Trail Sets & Extract h_post_attn!
    # =========================================================================
    print("\n=== STEP 2: Deleted-Neuron-Only Selection From 16,384-Trail Atlas & Fast Parallel Forward ===", flush=True)
    # Uniform Neutral (`pi_D == 1.0`): exact 64 trails per canyon across all 32 canyons!
    per_c = args.n_select // args.k_canyons
    neu_idx_list = []
    for ci in range(args.k_canyons):
        members = torch.nonzero(all_can == ci, as_tuple=False).squeeze(1)
        neu_idx_list.append(members[:per_c])
    sel_indices: Dict[str, torch.Tensor] = {"neutral": torch.cat(neu_idx_list, dim=0)}
    sel_info: Dict[str, Dict] = {"neutral": dict(mode="uniform_32_canyons", n_selected=int(len(sel_indices["neutral"])))}

    # Deleted-Neuron-Only selection on c75p (`D_c75p`, ZERO surviving neurons K!) for diverse, prose, code, math
    D_c75 = cuts["c75p"]["D"]
    for tgt_name in ("diverse", "prose", "code", "math"):
        idx_sel, info_sel = select_trails_deleted_only(
            all_e2, real_trail_e2[tgt_name], D_c75, n_select=args.n_select, steps=160, lr=0.08, dev=dev,
        )
        # Also record which canyons were naturally selected!
        c_hist = torch.bincount(all_can[idx_sel].long(), minlength=args.k_canyons).tolist()
        top5_c = sorted([(c_hist[i], i) for i in range(args.k_canyons)], reverse=True)[:5]
        info_sel["top5_selected_canyons"] = [{"canyon": ci, "count": cnt} for cnt, ci in top5_c]
        sel_indices[f"c75p_{tgt_name}"] = idx_sel
        sel_info[f"c75p_{tgt_name}"] = info_sel
        print(f"  [Del-Only Select c75p | {tgt_name:7s}] n={len(idx_sel)} sep={info_sel['sep_acc']:.3f} "
              f"soft_ess={info_sel['soft_ess_trails']:.0f} top_canyons={top5_c[:3]}", flush=True)

    # Also test c37p deleted-only selection on `diverse` and `math`!
    D_c37 = cuts["c37p"]["D"]
    for tgt_name in ("diverse", "math"):
        idx_sel, info_sel = select_trails_deleted_only(
            all_e2, real_trail_e2[tgt_name], D_c37, n_select=args.n_select, steps=160, lr=0.08, dev=dev,
        )
        sel_indices[f"c37p_{tgt_name}"] = idx_sel
        sel_info[f"c37p_{tgt_name}"] = info_sel
        print(f"  [Del-Only Select c37p | {tgt_name:7s}] n={len(idx_sel)} sep={info_sel['sep_acc']:.3f} soft_ess={info_sel['soft_ess_trails']:.0f}", flush=True)

    out["selection_diagnostics"] = sel_info
    save_atomic()

    # Load full Qwen3.5-2B ONCE (~4 GB VRAM), run 10s parallel forward for each selected 2,048-trail set, save to /tmp/gpu_scratch, then FREE full model!
    text_model, lm_head_full, tok, _ = lc.load_qwen35_text_backbone(args.model_path, dtype=mdtype, dev=str(dev))
    del lm_head_full
    torch.cuda.empty_cache()

    sel_paths: Dict[str, str] = {}
    sample_logs: Dict[str, List[str]] = {}
    for key, idx_t in sel_indices.items():
        t_f = time.perf_counter()
        ids_sel = all_ids[idx_t].long()  # (2048, 128)
        h_pa_sel, _ = lc.forward_to_layer_post_attn(text_model, ids_sel, layer_idx=22, bs=32)
        pt_p = os.path.join(base, f"atlas32_sel_{key}.pt")
        torch.save(h_pa_sel.to(mdtype).cpu(), pt_p)
        sel_paths[key] = pt_p
        sample_logs[key] = [tok.decode(ids_sel[i, :24].tolist()).replace("\n", "\\n")[:110] for i in (0, 1, 2, 100)]
        print(f"  [Forward {key:14s}] shape={tuple(h_pa_sel.shape)} ({time.perf_counter()-t_f:.1f}s) | top0: {sample_logs[key][0][:80]}", flush=True)
        del h_pa_sel
    out["selected_samples"] = sample_logs

    # FREE full 24-layer backbone completely before NatWhit_RW solving!
    del text_model, all_ids, all_can, all_e2, real_trail_e2
    gc.collect()
    torch.cuda.empty_cache()
    save_atomic()

    # =========================================================================
    # STEP 3: Grade Neutral (c37p & c75p) + Unstarved Deleted-Only Config (c75p 4 domains + c37p 2 domains)!
    # =========================================================================
    tail = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=mdtype)
    W_lm = torch.load(os.path.join(base, "l22_lm_head.pt"), map_location="cpu", weights_only=False)["weight"].to(device=dev, dtype=mdtype)
    W_lm_f32 = W_lm.float()
    tail_f = flu.load_l22_tail_only(os.path.join(base, "l22_tail_only.pt"), dev=dev, dtype=torch.float32)
    cached_test = torch.load(os.path.join(base, "fast_l22_cache.pt"), map_location="cpu", weights_only=False)
    teacher_test = {
        sn: wp.precompute_teacher_kl_for_hpa(tail, W_lm, cached_test[sn][0], input_ids_cpu=cached_test[sn][2], bs_blk=16, tok_chunk=512, include_last_tok=False)
        for sn in SUITES
    }
    eval_hpa_sub = {sn: cached_test[sn][0][:16].clone() for sn in SUITES}

    z_kls = {}
    for cn in ("c37p", "c75p"):
        mZ = flu.make_Z_mlp(tail.l22_mlp, cuts[cn]["D"])
        z_kls[cn] = {}
        for sn in SUITES:
            _, z_kls[cn][sn] = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], mZ)

    def eval_full(cn: str, m: nn.Module):
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        assert flu.verify_deleted_zero(m, D) == 0.0
        row = {}
        for sn in SUITES:
            r, _ = flu.eval_exact_248k_kl_from_tail(tail, W_lm, cached_test[sn][0], teacher_test[sn], cached_test[sn][2], m, kl_Z_seq=z_kls[cn][sn])
            row[sn] = r["rec"]
        return flu.summarize_suite_scores(row), fp1.eval_job_faithfulness(tail, cached_test, m, K)

    def solve_natwhit(h_cpu: torch.Tensor, cn: str):
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        ot = fp1.precompute_open_plus_tail_cache(tail_f, W_lm_f32, h_cpu, k_open=32, include_last_tok=False, bs_blk=64, tok_chunk=512)
        wh = ta1.compute_intrinsic_whiteners(tail, h_cpu, K, rule="trace_mean", include_last_tok=False, bs=64)
        GA = flu.compute_raw_gram_fast(tail, h_cpu[0::2], bs=64)
        GB = flu.compute_raw_gram_fast(tail, h_cpu[1::2], bs=64)
        m_w0, _ = e2f.apply_w0_split_exact_ridge(tail.l22_mlp, GA, GB, 0.5 * (GA + GB), D, K)
        m_out, inf = ta2.solve_weighted_nat_lbfgs_fp32(
            tail_f, W_lm_f32, m_w0, h_cpu, ot, wh["Pu"], wh["Pk"], D, K,
            w_tok_cpu=None, scope="cut_layer", max_iter=args.max_iter, bs=64, tok_chunk=512,
        )
        del ot
        return m_out, inf

    # Reference Real_Diverse262k models for exact 4-space comparison
    print("\n=== PART 2: Neutral 32-Canyon Atlas vs Real Diverse (`c37p` & `c75p`) ===", flush=True)
    ref_div = {}
    for cn in ("c37p", "c75p"):
        m_r, inf_r = solve_natwhit(h_real_div, cn)
        sc_r, jf_r = eval_full(cn, m_r)
        ref_div[cn] = (m_r, sc_r)
        out["part2_neutral"][f"Real_Diverse262k_{cn}"] = dict(scores=sc_r, takeovers=jf_r["worst_takeovers"])
        print(f"  [Real_Diverse | {cn}] Pr={sc_r['prose']*100:5.2f} Co={sc_r['code']*100:5.2f} Ma={sc_r['math']*100:5.2f} "
              f"Fo={sc_r['foreign_struct']*100:5.2f} | A4={sc_r['avg_all4']*100:5.2f}% Wr={sc_r['weird_stress']*100:5.2f}% to={jf_r['worst_takeovers']}", flush=True)

    h_neu = torch.load(sel_paths["neutral"], map_location="cpu", weights_only=False)
    for cn in ("c37p", "c75p"):
        m_n, inf_n = solve_natwhit(h_neu, cn)
        sc_n, jf_n = eval_full(cn, m_n)
        mZ = flu.make_Z_mlp(tail.l22_mlp, cuts[cn]["D"])
        K = cuts[cn]["K"]
        w_cmp = mic.compare_weights_detailed(mZ, m_n, ref_div[cn][0], K)
        f_cmp = mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, mZ, m_n, ref_div[cn][0], K, k_open=32)
        t1 = sum(f_cmp["per_suite"][s]["direct_top1_agree"] for s in ("prose", "code", "math", "foreign_struct")) / 4.0
        out["part2_neutral"][f"Atlas32_Neutral_{cn}"] = dict(
            scores=sc_n, takeovers=jf_n["worst_takeovers"], info=inf_n,
            dWd_cos=w_cmp["dWd"]["matrix_cos"], top1_vs_real=round(t1, 5),
        )
        print(f"  [Atlas32_Neu  | {cn}] Pr={sc_n['prose']*100:5.2f} Co={sc_n['code']*100:5.2f} Ma={sc_n['math']*100:5.2f} "
              f"Fo={sc_n['foreign_struct']*100:5.2f} | A4={sc_n['avg_all4']*100:5.2f}% Wr={sc_n['weird_stress']*100:5.2f}% to={jf_n['worst_takeovers']} "
              f"dWd={w_cmp['dWd']['matrix_cos']:.3f} top1={t1:.4f}", flush=True)
    del h_neu; gc.collect()
    save_atomic()

    # PART 3: UNSTARVED 100% CANYON-COMPLETENESS (`Atlas32` + Deleted-Neuron-Only Selection -> 262k FULL DENSE TOKENS!)
    print("\n=== PART 3: Unstarved 100% Canyon-Completeness (`Atlas32` + Deleted-Neuron-Only Selection!) ===", flush=True)
    jobs_p3 = [
        ("c75p", "diverse"), ("c75p", "prose"), ("c75p", "code"), ("c75p", "math"),
        ("c37p", "diverse"), ("c37p", "math"),
    ]
    for cn, tgt_name in jobs_p3:
        key = f"{cn}_{tgt_name}"
        h_sel = torch.load(sel_paths[key], map_location="cpu", weights_only=False)
        m_cfg, inf_cfg = solve_natwhit(h_sel, cn)
        sc_cfg, jf_cfg = eval_full(cn, m_cfg)
        del h_sel; gc.collect()

        # Exact Real Target Ceiling on same cut & calculator!
        if tgt_name == "diverse":
            m_ceil, sc_ceil = ref_div[cn]
        else:
            m_ceil, _ = solve_natwhit(h_real_domains[tgt_name], cn)
            sc_ceil, _ = eval_full(cn, m_ceil)

        mZ = flu.make_Z_mlp(tail.l22_mlp, cuts[cn]["D"])
        K = cuts[cn]["K"]
        w_cmp = mic.compare_weights_detailed(mZ, m_cfg, m_ceil, K)
        f_cmp = mic.compare_functional_signals(tail, W_lm, eval_hpa_sub, mZ, m_cfg, m_ceil, K, k_open=32)
        mk = "avg_all4" if tgt_name == "diverse" else tgt_name
        t1_tgt = (sum(f_cmp["per_suite"][s]["direct_top1_agree"] for s in ("prose", "code", "math", "foreign_struct")) / 4.0
                  if tgt_name == "diverse" else f_cmp["per_suite"][tgt_name]["direct_top1_agree"])

        v_neu = out["part2_neutral"][f"Atlas32_Neutral_{cn}"]["scores"][mk]
        v_cfg = sc_cfg[mk]
        v_ceil = sc_ceil[mk]
        pct = round(100.0 * v_cfg / max(v_ceil, 1e-6), 2)
        entry = dict(
            cut=cn, target=tgt_name, metric=mk,
            atlas_neutral=round(v_neu, 5),
            atlas_del_only_cfg=round(v_cfg, 5),
            real_target_ceiling=round(v_ceil, 5),
            gain_from_del_cfg_pts=round((v_cfg - v_neu) * 100, 2),
            remaining_gap_pts=round((v_ceil - v_cfg) * 100, 2),
            pct_of_real_ceiling=pct,
            dWd_cos_vs_ceil=w_cmp["dWd"]["matrix_cos"],
            top1_agree_vs_ceil=round(t1_tgt, 5),
            takeovers=jf_cfg["worst_takeovers"],
            scores_cfg=sc_cfg,
            scores_ceil=sc_ceil,
        )
        out["part3_unstarved_canyon_completeness"][key] = entry
        print(f"  [{cn} | {tgt_name:7s}] Neu={v_neu*100:5.2f}% -> Atlas+DelCfg={v_cfg*100:5.2f}% | RealCeil={v_ceil*100:5.2f}% | "
              f"Gain={(v_cfg-v_neu)*100:+5.2f} | Gap={(v_ceil-v_cfg)*100:+5.2f} pts ({pct:5.1f}% of ceil!) | "
              f"dWd={w_cmp['dWd']['matrix_cos']:.3f} top1={t1_tgt:.4f} to={jf_cfg['worst_takeovers']}", flush=True)
        save_atomic()

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    save_atomic()
    print(f"\n[Phase 4 Atlas 100%-Optimum Audit DONE in {out['elapsed_sec']}s]!", flush=True)


if __name__ == "__main__":
    main()
