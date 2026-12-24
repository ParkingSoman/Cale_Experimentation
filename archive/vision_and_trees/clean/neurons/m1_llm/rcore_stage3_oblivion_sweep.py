#!/usr/bin/env python3
"""Stage 3 — Full-Send Oblivion Sweep (`1,882M -> 1,200M -> 500M -> 180M -> 50M -> 20M -> 2.0M`) + Multi-Hop Lookup.

ZERO external text during carving or pure-weight scoring (Yardstick 1).
Bit-for-bit `0.0` determinism (`TF32=False`, zero random seeds).

Runs on remote GPU Better-Than-Mac GPUs (`A100 / H100 / A40 / RTX 4000 Ada / A4500`):
  1. Verifies exact `0%-cut` `CarvedReasoningCore` identity parity vs. HF `Qwen/Qwen3.5-2B` BEFORE sweeping!
  2. Computes Shonu's 24-rung Condensed-Spine vs. Split-Off-Leaf Mesh Geometry (`spine_align`, `k_eff`,
     global `U_spine`) + Pure-Weight Bridge-Head & Whole-Rung Curvature scores (~15s total).
  3. Sweeps 6 logarithmic size tiers (down to `<= 2.0M` REAL stored weights!) comparing:
       - `MeshRCore_CascadeRW`      (4-axis Mesh Spine + Bridge + Fanout + NonSpiky + Cascade Read+Write)
       - `MeshRCore_IsoWrite`       (isolated 1-rung write-only ablation on key tiers)
       - `Control_LowestEnergy`     (matched physical param count, lowest write energy)
       - `Control_InvertedHingeKO`  (matched physical param count, deletes predicted Hinges)
  4. Grades EVERY arm on our 872-item strictly read-only benchmark + 1,024-doc Top-3 BM25 auto-search
     + real 2-hop iterative entity-bridge search + 0-byte arithmetic scratchpad + exact 5-suite BPB!
  5. Strictly SEPARATE Yardstick 2 on the extreme `20M` & `2.0M` tiers: runs a fast 200-step generic
     `diverse_train` wake-up distillation pass (ZERO test-suite facts!) on BOTH the Carved Skeleton AND
     a matched-size Random-Init Control to test whether real reasoning circuitry survives at 20M / 2M!
"""
import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import rcore_stage1_24rung_explorer as s1   # noqa: E402
import rcore_benchmark_and_search as rbs    # noqa: E402
import rcore_whole_model_carver as carver   # noqa: E402


# =============================================================================
# 1. Exact 0%-Cut Identity Gate on Real Qwen3.5-2B (Catches Any Architecture Bug!)
# =============================================================================
@torch.no_grad()
def verify_zero_cut_identity(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    mesh_info: Dict,
    v3_scores: List[Dict[str, torch.Tensor]],
    bridge_info: Dict,
    dev: torch.device,
    dtype: torch.dtype,
) -> Dict:
    """Carve a 0%-cut full copy and verify exact logit & top-1 agreement vs. HF Qwen3.5-2B."""
    cfg = text_model.config
    id_cfg = dict(
        name="Identity_0pct",
        r_spine=int(cfg.hidden_size),
        n_rungs_keep=len(text_model.layers),
        avg_mlp_keep=int(cfg.intermediate_size),
        bridge_keep_frac=1.0,
        v_keep=int(text_model.embed_tokens.weight.shape[0]),
        adaptive_rung_mlp=False,
    )
    core_id, _, meta_id = carver.carve_qwen35_reasoning_core(
        text_model, lm_head, tok, mesh_info, v3_scores, bridge_info,
        tier_cfg=id_cfg, selector_key="mesh_energy_struct", pick_high=True,
        do_cascade_read=False, dev=dev, dtype=dtype,
    )
    prompts = [
        "Question: What is the capital city of France?\nAnswer:",
        "Problem: Compute (7 + 5) * 3.\nAnswer:",
    ]
    ids_list = [tok.encode(p, add_special_tokens=False) for p in prompts]
    ml = max(len(x) for x in ids_list)
    pad_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
    inp = torch.full((len(ids_list), ml), pad_id, dtype=torch.long, device=dev)
    for i, x in enumerate(ids_list):
        inp[i, :len(x)] = torch.tensor(x, dtype=torch.long, device=dev)

    h_hf = text_model(input_ids=inp, use_cache=False).last_hidden_state
    logits_hf = lm_head(h_hf).float()
    logits_c = core_id(inp).float()

    max_diff = float((logits_hf - logits_c).abs().max().item())
    mean_diff = float((logits_hf - logits_c).abs().mean().item())
    # Check exact top-1 match across all real token positions
    matches = 0
    total = 0
    for i, x in enumerate(ids_list):
        p_hf = logits_hf[i, :len(x)].argmax(dim=-1)
        p_c = logits_c[i, :len(x)].argmax(dim=-1)
        matches += int((p_hf == p_c).sum().item())
        total += len(x)
    top1_agree = matches / float(max(1, total))

    del core_id
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    res = dict(
        max_logit_diff=round(max_diff, 5),
        mean_logit_diff=round(mean_diff, 6),
        top1_agreement=round(top1_agree, 4),
        total_params_m=meta_id["total_params_m"],
        passed=(top1_agree >= 0.99 and mean_diff < 0.05),
    )
    print(f"  [Identity 0%-Cut Gate] {res}", flush=True)
    assert res["passed"], f"0%-cut CarvedReasoningCore identity check FAILED: {res}"
    return res


# =============================================================================
# 2. Optional Strictly-Separate Yardstick 2: Fast Generic Wake-Up Pass (20M & 2M!)
# =============================================================================
def run_fast_wakeup_distill(
    core: carver.CarvedReasoningCore,
    vocab_wrapper: rbs.SubwordFallbackVocab,
    orig_tok,
    eval_bundle_path: str,
    dev: torch.device,
    dtype: torch.dtype,
    n_steps: int = 200,
    lr: float = 1e-3,
    batch_size: int = 8,
    random_reinit: bool = False,
) -> Dict:
    """Fast generic next-token wake-up pass on `diverse_train` (ZERO test-suite facts!).

    Strictly labeled as Yardstick 2 (separate from 100% Zero-Training Yardstick 1!).
    Compares Carved Skeleton vs. Matched-Size Random-Init Control on identical batches.
    """
    t0 = time.perf_counter()
    eb = torch.load(eval_bundle_path, map_location="cpu", weights_only=False)
    tr_raw = eb["diverse_train"]  # (2048, 128) generic prose/code/math/foreign tokens (ZERO benchmark facts!)

    # Re-tokenize first 512 generic sequences into the carved core's compact vocabulary cleanly
    seqs: List[torch.Tensor] = []
    for i in range(min(512, tr_raw.shape[0])):
        txt = orig_tok.decode(tr_raw[i].tolist())
        cids = vocab_wrapper.encode(txt)
        if len(cids) >= 32:
            seqs.append(torch.tensor(cids[:128], dtype=torch.long))
    pad_id = vocab_wrapper.pad_id

    if random_reinit:
        torch.manual_seed(42)
        for name, p in core.named_parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)
            else:
                nn.init.zeros_(p)

    # Train in float32 cleanly on tiny 2M/20M models (< 150 MB VRAM!)
    core.to(device=dev, dtype=torch.float32).train()
    for p in core.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=0.01)
    losses = []
    n_pool = len(seqs)
    for step in range(n_steps):
        # Deterministic cyclic batching (`0.0` randomness!)
        st = (step * batch_size) % max(1, n_pool - batch_size)
        batch = seqs[st:st + batch_size]
        ml = max(x.numel() for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        tgt = torch.full((len(batch), ml), -100, dtype=torch.long, device=dev)
        for bi, x in enumerate(batch):
            L = x.numel()
            inp[bi, :L] = x.to(dev)
            tgt[bi, :L - 1] = x[1:].to(dev)

        opt.zero_grad(set_to_none=True)
        logits = core(inp)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    core.eval().to(dtype=dtype)
    for p in core.parameters():
        p.requires_grad_(False)

    return dict(
        random_reinit=random_reinit,
        n_steps=n_steps,
        lr=lr,
        loss_start=round(losses[0], 4),
        loss_end=round(float(np.mean(losses[-10:])), 4),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )


# =============================================================================
# 3. Full-Send Cluster Sweep Runner
# =============================================================================
def run_cluster_sweep(
    model_path: str,
    map_dir: str,
    scores_path: str,
    eval_bundle_path: str,
    out_dir: str,
    tier_filter: Optional[List[str]] = None,
    wakeup_steps: int = 200,
    out_name: str = "rcore_stage3_oblivion_sweep.json",
):
    import llm_common as lc

    s1.set_exact_determinism()
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = s1.safe_best_dtype(dev)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[Stage 3 Oblivion Sweep] dev={dev} ({gpu_name}) dtype={dtype} tiers={tier_filter}", flush=True)

    # 1) Load frozen Qwen3.5-2B text backbone
    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(model_path, dtype=dtype, dev=str(dev))
    n_rungs = len(text_model.layers)
    d = int(cfg.hidden_size)
    n_total_params = sum(p.numel() for p in text_model.parameters())

    # 2) Load pre-computed Stage-1 pure-weight scores + compute Shonu's 24-rung Mesh Spine Geometry
    t_m = time.perf_counter()
    saved_s1 = torch.load(scores_path, map_location="cpu", weights_only=False)
    Wd_list = [text_model.layers[r].mlp.down_proj.weight.detach() for r in range(n_rungs)]
    mesh_info = carver.compute_mesh_spine_geometry(map_dir, n_rungs=n_rungs, d=d, Wd_per_rung=Wd_list, dev=dev)
    v3_scores = [carver.compute_mesh_rcore_v3_scores(saved_s1[r], mesh_info["per_rung_spine_align"][r]) for r in range(n_rungs)]

    # Downstream Gram operators + Bridge-Head & Whole-Rung Curvature scores (100% pure weights!)
    G_mixer, G_gate = s1.build_downstream_gram_operators(text_model, dev=dev)
    G_mix_suf: List[Optional[torch.Tensor]] = [None] * n_rungs
    G_gat_suf: List[Optional[torch.Tensor]] = [None] * n_rungs
    acc_m = torch.zeros((d, d), dtype=torch.float64)
    acc_g = torch.zeros((d, d), dtype=torch.float64)
    cnt = 0
    for r in range(n_rungs - 1, -1, -1):
        if cnt > 0:
            G_mix_suf[r] = (acc_m / float(cnt)).float()
            G_gat_suf[r] = (acc_g / float(cnt)).float()
        acc_m.add_(G_mixer[r].double())
        acc_g.add_(G_gate[r].double())
        cnt += 1
    bridge_info = carver.score_bridge_heads_and_rungs_pure_weight(
        text_model, G_mix_suf, G_gat_suf, lm_head.weight.detach(), text_model.norm.weight.detach(), mesh_info, dev=dev
    )
    print(
        f"  Mesh Spine Geometry & Bridge/Rung scores built in {time.perf_counter()-t_m:.1f}s | "
        f"Global Spine Energy Retained: {mesh_info['global_energy_at']} | "
        f"Rung k_eff[0/8/18/22]: {[mesh_info['per_rung_k_eff'][i] for i in (0, 8, 18, 22)]}",
        flush=True,
    )

    # 3) Hard 0%-cut Identity Verification BEFORE any carving!
    id_gate = verify_zero_cut_identity(text_model, lm_head, tok, mesh_info, v3_scores, bridge_info, dev=dev, dtype=dtype)

    # 4) Build 872-item strictly read-only benchmark & 1,024-doc local search engine
    bench = rbs.build_oblivion_benchmark_suites()
    search_index = rbs.LocalHybridSearchIndex(bench["corpus_docs"])
    full_vocab = rbs.SubwordFallbackVocab(tok, kept_orig_ids=None)

    # 5) Grade Teacher (Unpruned 1,882M Qwen3.5-2B)
    t_te = time.perf_counter()
    def _teacher_fwd(inp: torch.Tensor) -> torch.Tensor:
        return lm_head(text_model(input_ids=inp, use_cache=False).last_hidden_state)

    t_sum, t_per = rbs.evaluate_model_on_suites(_teacher_fwd, full_vocab, bench["suites"], dev=dev, bs=16)
    teacher_known_mask = [a >= 0.5 for a in t_per["closed_book_facts"]["acc"]]
    t_sum, t_per = rbs.evaluate_model_on_suites(
        _teacher_fwd, full_vocab, bench["suites"], dev=dev, teacher_known_mask=teacher_known_mask, bs=16
    )
    # Calibrate 3 entropy thresholds strictly from Teacher's own entropy on known facts!
    t_known_ents = [t_per["closed_book_facts"]["ent"][i] for i, ok in enumerate(teacher_known_mask) if ok]
    ent_thresholds = sorted(set([
        round(float(np.quantile(t_known_ents, 0.75)), 2),
        round(float(np.quantile(t_known_ents, 0.90)), 2),
        1.00,
    ]))
    t_lookup = rbs.evaluate_auto_lookup_and_multihop(
        _teacher_fwd, full_vocab, bench, search_index, t_per["closed_book_facts"], teacher_known_mask, ent_thresholds, dev=dev
    )
    t_bpb = rbs.evaluate_five_suite_bpb(_teacher_fwd, full_vocab, tok, eval_bundle_path, dev=dev, n_seq_per_suite=8)
    print(
        f"  [Teacher 1,882M ({time.perf_counter()-t_te:.1f}s)] "
        f"CB_all={t_sum['closed_book_facts']['acc']:.3f} (known={sum(teacher_known_mask)}/160) | "
        f"OB={t_sum['open_book_facts']['teacher_known_acc']:.3f} Dist3={t_sum['open_book_distractor']['teacher_known_acc']:.3f} | "
        f"Nov={t_sum['open_book_novel']['acc']:.3f} {t_sum['open_book_novel']['ci95']} | "
        f"MH_OB={t_sum['multi_hop_open_book']['acc']:.3f} MH_Auto={t_lookup['multihop_auto']['end_to_end_acc']:.3f} | "
        f"Reas={t_sum['pure_reasoning']['acc']:.3f} {t_sum['pure_reasoning']['by_sub']} | "
        f"Scratch={t_lookup['scratchpad_math']['acc']:.3f} | BPB4={t_bpb['all4_mean_bpb']:.3f}",
        flush=True,
    )

    def _grade_core(label: str, core: carver.CarvedReasoningCore, vw: rbs.SubwordFallbackVocab, meta: Dict) -> Dict:
        tg = time.perf_counter()
        def _fwd(inp: torch.Tensor) -> torch.Tensor:
            return core(inp)

        sc_sum, sc_per = rbs.evaluate_model_on_suites(
            _fwd, vw, bench["suites"], dev=dev, teacher_known_mask=teacher_known_mask, bs=16
        )
        sc_lookup = rbs.evaluate_auto_lookup_and_multihop(
            _fwd, vw, bench, search_index, sc_per["closed_book_facts"], teacher_known_mask, ent_thresholds, dev=dev
        )
        sc_bpb = rbs.evaluate_five_suite_bpb(_fwd, vw, tok, eval_bundle_path, dev=dev, n_seq_per_suite=8)
        op1 = sc_lookup["operating_points"].get("H_gt_1.00b", next(iter(sc_lookup["operating_points"].values())))
        rsub = sc_sum["pure_reasoning"]["by_sub"]
        print(
            f"    [{label:26s} | {meta['total_params_m']:6.2f}M ({meta['compression_ratio_vs_1882m']:5.1f}x) | {time.perf_counter()-tg:4.1f}s] "
            f"CBk={sc_sum['closed_book_facts']['teacher_known_acc']:.3f} -> AutoR={op1['teacher_known_acc']:.3f}(trig={op1['search_trigger_rate']:.2f}) | "
            f"OBk={sc_sum['open_book_facts']['teacher_known_acc']:.3f} Dist3={sc_sum['open_book_distractor']['teacher_known_acc']:.3f} | "
            f"Nov={sc_sum['open_book_novel']['acc']:.3f} {sc_sum['open_book_novel']['ci95']} | "
            f"MH_OB={sc_sum['multi_hop_open_book']['acc']:.3f} MH_Auto={sc_lookup['multihop_auto']['end_to_end_acc']:.3f} | "
            f"Reas={sc_sum['pure_reasoning']['acc']:.3f}(M={rsub['math']:.2f},L={rsub['logic']:.2f},C={rsub['code']:.2f}) | "
            f"Scratch={sc_lookup['scratchpad_math']['acc']:.3f} | BPB4={sc_bpb['all4_mean_bpb']:.3f}",
            flush=True,
        )
        return dict(meta=meta, suites=sc_sum, auto_lookup=sc_lookup, five_suite_bpb=sc_bpb)

    # 6) Sweep Selected Tiers Atomically!
    all_tiers = carver.get_oblivion_tier_configs()
    if tier_filter:
        tiers = [t for t in all_tiers if t["name"] in tier_filter]
    else:
        tiers = all_tiers

    out_json = os.path.join(out_dir, out_name)
    results_by_tier: Dict[str, Dict] = {}

    for tcfg in tiers:
        tname = tcfg["name"]
        print(f"\n================ TIER: {tname} ================", flush=True)
        tier_arms: Dict[str, Dict] = {}

        # Arms to run at this tier
        arm_specs = [
            ("MeshRCore_CascadeRW", "mesh_energy_struct", True, True),
            ("Control_LowestEnergy", "lowest_energy", True, True),
            ("Control_InvertedHingeKO", "mesh_struct", False, False),
        ]
        # Add isolated 1-rung ablation on T05, T2, and T4 to measure Cascade Read+Write impact cleanly!
        if tname in ("T05_All24_MLP75", "T2_Core_180M", "T4_Core_20M"):
            arm_specs.insert(1, ("MeshRCore_IsoWrite", "mesh_energy_struct", True, False))

        saved_carved_for_wakeup = None
        for aname, skey, pick_hi, do_cas in arm_specs:
            core, vw, meta = carver.carve_qwen35_reasoning_core(
                text_model, lm_head, tok, mesh_info, v3_scores, bridge_info,
                tier_cfg=tcfg, selector_key=skey, pick_high=pick_hi,
                do_cascade_read=do_cas, dev=dev, dtype=dtype,
            )
            tier_arms[aname] = _grade_core(aname, core, vw, meta)
            if aname == "MeshRCore_CascadeRW" and wakeup_steps > 0 and tname in ("T3_Core_50M", "T4_Core_20M", "T5_Abyss_2M"):
                saved_carved_for_wakeup = (core, vw, meta)
            else:
                del core
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        # Strictly Separate Yardstick 2 on Extreme Tiers (`50M / 20M / 2M`): Carved Wake-Up vs. Random-Init Wake-Up!
        if saved_carved_for_wakeup is not None:
            core_w, vw_w, meta_w = saved_carved_for_wakeup
            # Clone architecture for matched-size Random-Init Control BEFORE modifying `core_w`
            core_rand = copy.deepcopy(core_w)

            w_info = run_fast_wakeup_distill(
                core_w, vw_w, tok, eval_bundle_path, dev=dev, dtype=dtype,
                n_steps=wakeup_steps, lr=5e-4, batch_size=8, random_reinit=False,
            )
            m_w = dict(meta_w, yardstick="Yardstick2_Carved_WakeUp", wakeup=w_info)
            tier_arms["Y2_Carved_WakeUp"] = _grade_core("Y2_Carved_WakeUp", core_w, vw_w, m_w)
            del core_w

            r_info = run_fast_wakeup_distill(
                core_rand, vw_w, tok, eval_bundle_path, dev=dev, dtype=dtype,
                n_steps=wakeup_steps, lr=5e-4, batch_size=8, random_reinit=True,
            )
            m_r = dict(meta_w, yardstick="Yardstick2_RandomInit_Control", wakeup=r_info)
            tier_arms["Y2_RandomInit_Control"] = _grade_core("Y2_RandomInit_Control", core_rand, vw_w, m_r)
            del core_rand
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        results_by_tier[tname] = tier_arms

        # Save atomically after EVERY tier!
        payload = dict(
            model_path=model_path,
            map_dir=map_dir,
            device=str(dev),
            gpu_name=gpu_name,
            dtype=str(dtype),
            total_teacher_params_m=round(n_total_params / 1e6, 2),
            zero_cut_identity_gate=id_gate,
            mesh_geometry=dict(
                global_energy_at=mesh_info["global_energy_at"],
                per_rung_k_eff=mesh_info["per_rung_k_eff"],
                rung_importance=bridge_info["rung_importance"],
            ),
            ent_thresholds=ent_thresholds,
            teacher=dict(suites=t_sum, auto_lookup=t_lookup, five_suite_bpb=t_bpb),
            tiers=results_by_tier,
            elapsed_sec=round(time.perf_counter() - t0, 2),
        )
        with open(out_json + ".tmp", "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(out_json + ".tmp", out_json)

    print(f"\n[DONE] Stage 3 Oblivion Sweep saved -> {out_json} ({round(time.perf_counter()-t0, 2)}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["self_test", "cluster_sweep"], default="self_test")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--map_dir", default="/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b")
    ap.add_argument("--scores_path", default="/tmp/gpu_scratch/m1_llm/rcore_openbook_out/rcore_24rung_pw_scores.pt")
    ap.add_argument("--eval_bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm/rcore_oblivion_out")
    ap.add_argument("--tiers", default="", help="Comma-separated tier names (empty = all 6 tiers)")
    ap.add_argument("--wakeup_steps", type=int, default=200)
    ap.add_argument("--out_name", default="rcore_stage3_oblivion_sweep.json")
    args = ap.parse_args()

    if args.mode == "self_test":
        rbs.run_local_self_test()
        carver.run_local_self_test()
        print("[Stage 3 Self-Test] ALL PASSED!", flush=True)
    else:
        tfilt = [x.strip() for x in args.tiers.split(",") if x.strip()] if args.tiers else None
        run_cluster_sweep(
            model_path=args.model_path,
            map_dir=args.map_dir,
            scores_path=args.scores_path,
            eval_bundle_path=args.eval_bundle,
            out_dir=args.out_dir,
            tier_filter=tfilt,
            wakeup_steps=args.wakeup_steps,
            out_name=args.out_name,
        )


if __name__ == "__main__":
    main()
