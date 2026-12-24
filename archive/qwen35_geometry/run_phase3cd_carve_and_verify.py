#!/usr/bin/env python3
"""Phase 3C + 3D — Physical Stone-Carving Export, Full Public Benchmarks & Clean-Core Readability Audit (`Qwen3.5-2B`).

Takes the winning geometry projector bundle from Stage 3B-v2 (`--proj_bundle`, `--arm_key`, `--fold_mode`),
physically carves `Qwen3.5-2B` (deleting collapsed switches + exact LowRankLinear factoring on
`up_proj` and `down_proj`), exports the standalone artifact, verifies `< 1e-4` reload equivalence,
and runs the complete head-to-head verification:
  1. All 6 strictly unseen Public Benchmarks (`GSM8K`, `ARC-Challenge`, `CRUXEval-O`, `SQuAD v2`,
     `HotpotQA`, `TriviaQA`)
  2. All 4 Tiers (`Tier 0` Pure Verbs, `Tier 1` Everyday Grounding, `Tier 2` Search + Counterfactual
     Override, `Tier 3` Encyclopedia Trivia) + Identical-Format Reasoning + Scratchpad Math
  3. Disjoint 5-Suite Word-for-Word Equivalence & Live Switch Takeover Audit
  4. Real Speed (`tok/s`), Parameter Count, Disk Size, and VRAM Benchmark
  5. Direct Clean-Core Switch Readability Audit (20 most-carved pure-cloud switches vs. 20 highest-survival
     Reasoning-Core switches on a mixed math/logic/code/reading/trivia probe stream!)
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


@torch.no_grad()
def benchmark_speed_and_vram(
    text_model: nn.Module,
    lm_head: nn.Module,
    tok,
    dev: torch.device,
    n_runs: int = 3,
    gen_tokens: int = 32,
) -> Dict:
    prompt = "Question: If a train travels at 60 km per hour for 2.5 hours, how many kilometers does it travel? Answer:"
    ids = tok.encode(prompt, add_special_tokens=False)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    t_list = []
    for _ in range(n_runs):
        cur = torch.tensor([ids], dtype=torch.long, device=dev)
        t0 = time.perf_counter()
        for _step in range(gen_tokens):
            h = text_model(input_ids=cur, use_cache=False).last_hidden_state
            nxt = int(torch.argmax(lm_head(h[0, -1, :]).float()).item())
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_list.append(time.perf_counter() - t0)
    med_s = sorted(t_list)[len(t_list) // 2]
    peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
    return dict(
        total_params=sum(p.numel() for p in text_model.parameters()),
        tokens_per_sec=round(gen_tokens / max(1e-6, med_s), 2),
        median_sec_32tok=round(med_s, 3),
        peak_vram_mb=peak_mb,
    )


@torch.no_grad()
def audit_switch_readability(
    text_model: nn.Module,
    tok,
    proj_in: List[Optional[torch.Tensor]],
    proj_out: List[Optional[torch.Tensor]],
    fold_mode: str,
    dev: torch.device,
    target_rung: int = 18,
    n_show: int = 12,
) -> Dict:
    """Inspect top-firing contexts for the `n_show` most-carved (lowest survival ratio rho)
    switches vs. the `n_show` highest-survival Reasoning-Core switches at `target_rung`!
    Runs on the UNTOUCHED model BEFORE carving so we can see what the carved switches actually did!
    """
    from phase3c_physical_carver import compute_down_survival_ratios, compute_switch_survival_ratios

    mlp = text_model.layers[target_rung].mlp
    Wu = mlp.up_proj.weight.detach()
    Wd = mlp.down_proj.weight.detach()
    M = Wu.shape[0]
    rho = torch.ones((M,), device=dev, dtype=torch.float32)
    if proj_in[target_rung] is not None and proj_in[target_rung].numel() > 0:
        _, ri = compute_switch_survival_ratios(Wu, proj_in[target_rung])
        rho = rho * ri
    if ("down" in fold_mode) and proj_out is not None and proj_out[target_rung] is not None:
        _, ro = compute_down_survival_ratios(Wd, proj_out[target_rung])
        rho = rho * ro

    ord_asc = torch.argsort(rho, descending=False)
    carved_idx = [int(i) for i in ord_asc[:n_show].tolist()]
    core_idx = [int(i) for i in ord_asc[-n_show:].flip(0).tolist()]
    watch = carved_idx + core_idx

    probe_texts = [
        ("trivia", "Question: What is the capital of Japan? Answer: Tokyo"),
        ("trivia", "Question: Who wrote Don Quixote? Answer: Cervantes"),
        ("trivia", "Question: What is the chemical symbol for oxygen? Answer: O"),
        ("trivia", "Question: Which planet is famous for its prominent ring system? Answer: Saturn"),
        ("trivia", "Question: In which country is the Taj Mahal located? Answer: India"),
        ("trivia", "Question: Who developed the theory of general relativity? Answer: Albert"),
        ("math",   "Question: What is 24 + 39? Answer: 63"),
        ("math",   "Add step by step: 47 + 25. Tens: 60, ones: 12, total: 72"),
        ("logic",  "Question: If all trons are glibs and no glibs are merts, and Dax is in trons, is Dax in merts? Answer: No"),
        ("code",   "Question: In Python, if alpha = 7 and beta = 3, what is alpha * 2 + beta * 3? Answer: 23"),
        ("search", "Search snippet: The director code for Kestrel-9 is DELTA. Question: What is the director code for Kestrel-9? Answer: DELTA"),
        ("everyday", "Question: Is a dog an animal, a rock, or a tool? Answer: animal"),
        ("everyday", "Question: Do you usually open a website using a web browser or a toaster? Answer: browser"),
    ]

    cap = [None]
    def _h(_m, inp):
        cap[0] = inp[0][0].detach().float()  # (T, M)
    hk = mlp.down_proj.register_forward_pre_hook(_h)

    # Track per watched switch: list of (abs_act, signed_act, domain, tok_str, context)
    hits: Dict[int, List[Tuple[float, float, str, str]]] = {idx: [] for idx in watch}
    try:
        for dom, txt in probe_texts:
            ids = tok.encode(txt, add_special_tokens=False)
            text_model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
            acts = cap[0]  # (T, M)
            tok_strs = [tok.decode([tid]) for tid in ids]
            for idx in watch:
                col = acts[:, idx]
                best_pos = int(torch.argmax(col.abs()).item())
                val = float(col[best_pos].item())
                hits[idx].append((abs(val), round(val, 3), dom, tok_strs[best_pos]))
    finally:
        hk.remove()

    def _summarize(indices: List[int]) -> List[Dict]:
        rows = []
        for idx in indices:
            top3 = sorted(hits[idx], key=lambda x: x[0], reverse=True)[:3]
            rows.append(dict(
                switch_id=idx,
                survival_rho=round(float(rho[idx].item()), 4),
                top_firings=[dict(domain=d, token=t, act=v) for _, v, d, t in top3],
            ))
        return rows

    return dict(
        rung=target_rung,
        rho_quantiles=dict(
            min=round(float(rho.min().item()), 4),
            p05=round(float(torch.quantile(rho, 0.05).item()), 4),
            p25=round(float(torch.quantile(rho, 0.25).item()), 4),
            median=round(float(rho.median().item()), 4),
            p75=round(float(torch.quantile(rho, 0.75).item()), 4),
            p95=round(float(torch.quantile(rho, 0.95).item()), 4),
            max=round(float(rho.max().item()), 4),
        ),
        most_carved_switches=_summarize(carved_idx),
        highest_survival_core_switches=_summarize(core_idx),
    )


def run_phase3cd(
    model_path: str,
    proj_bundle_path: str,
    arm_key: str,
    fold_mode: str,
    rho_prune: float,
    bench_dir: str,
    eval_bundle_path: str,
    export_dir: str,
    out_json: str,
) -> Dict:
    from qwen_loader import load_qwen35_backbone, set_exact_determinism
    from phase1_landscape_xray import assert_zero_leakage, build_discovery_suites, build_holdout_suites
    from phase1b_route_geometry_xray import build_same_format_reasoning_suites
    from phase2_verify_reasoning_core import evaluate_five_suite_equivalence_and_takeovers
    from phase3a_microscope_and_4tier import build_four_tier_suites
    from phase3b_full_geometry_law import Full24StaticFoldContext, evaluate_fast_clean_suite
    from phase3c_physical_carver import (
        export_carved_artifact,
        load_carved_artifact_into_backbone,
        physically_carve_block_shared,
    )
    from phase3d_public_benchmark_eval import evaluate_public_benchmarks

    set_exact_determinism()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[Phase 3C+3D Physical Stone-Carving & Public Benchmarks] arm={arm_key} mode={fold_mode} rho={rho_prune} dev={dev} ({gpu_name})", flush=True)

    bundle = torch.load(proj_bundle_path, map_location="cpu", weights_only=False)
    arm_data = bundle[arm_key]
    proj_in = arm_data["proj_in"]
    proj_out = arm_data["proj_out"]
    arm_meta = arm_data["meta"]

    disc = build_discovery_suites()
    hold = build_holdout_suites()
    assert_zero_leakage(disc, hold)
    _, hold_sf = build_same_format_reasoning_suites()
    four_tier = build_four_tier_suites()

    text_model, lm_head, tok, cfg, dtype = load_qwen35_backbone(model_path, dev=dev)
    orig_total_params = sum(p.numel() for p in text_model.parameters())
    print(f"  Loaded Qwen3.5-2B ({orig_total_params:,} params) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1) Untouched Baseline across Public Benchmarks + 4-Tier + 5-Suite + Speed + Readability Audit
    print("  [1/5] Evaluating Untouched Qwen3.5-2B baseline...", flush=True)
    base_speed = benchmark_speed_and_vram(text_model, lm_head, tok, dev)
    base_4t = evaluate_fast_clean_suite(text_model, lm_head, tok, hold, hold_sf, four_tier, dev)
    base_eq, teacher_cache = evaluate_five_suite_equivalence_and_takeovers(text_model, lm_head, eval_bundle_path, dev=dev)
    base_pub = evaluate_public_benchmarks(
        text_model, lm_head, tok, bench_dir, dev,
        max_gsm=60, max_arc=150, max_crux=60, max_squad=120, max_hotpot=80, max_trivia=120,
    )
    print(
        f"        UNTOUCHED PUB: GSM8K={base_pub['gsm8k']['acc']*100:.1f}% ARC={base_pub['arc_challenge']['acc']*100:.1f}% "
        f"CRUX={base_pub['cruxeval_o']['acc']*100:.1f}% | SQuADv2={base_pub['squad_v2']['overall']*100:.1f}% "
        f"(ans={base_pub['squad_v2']['answerable']*100:.0f}% unans={base_pub['squad_v2']['unanswerable']*100:.0f}%) "
        f"Hotpot={base_pub['hotpot_qa']['acc']*100:.1f}% | TriviaQA={base_pub['trivia_qa_closed']['acc']*100:.1f}%",
        flush=True,
    )

    # Pre-carve readability audit of which switches get carved vs survive
    readability = audit_switch_readability(text_model, tok, proj_in, proj_out, fold_mode, dev, target_rung=18, n_show=12)

    # 2) Reference test vector BEFORE physical carving (using dense static fold) to verify exact physical equivalence!
    probe_ids = torch.tensor([tok.encode("Question: What is 24 + 39? Answer:", add_special_tokens=False)], dtype=torch.long, device=dev)
    with Full24StaticFoldContext(text_model, proj_in, proj_out=proj_out, fold_mode=fold_mode):
        ref_hidden_dense_fold = text_model(input_ids=probe_ids, use_cache=False).last_hidden_state.detach().float().cpu()

    # 3) Physically Carve ALL 24 MLP Layers In-Place + Export Standalone Artifact!
    print("  [2/5] Physically carving MLP layers (switch deletion + exact LowRankLinear factoring)...", flush=True)
    layer_stats = []
    for r in range(len(text_model.layers)):
        st = physically_carve_block_shared(
            text_model.layers[r],
            proj_in[r],
            (proj_out[r] if ("down" in fold_mode) else None),
            rho_prune_thresh=rho_prune,
            fold_target=fold_mode,
        )
        st["rung"] = r
        layer_stats.append(st)

    manifest = export_carved_artifact(
        text_model,
        layer_stats,
        meta=dict(
            arm_key=arm_key, fold_mode=fold_mode, rho_prune=rho_prune,
            orig_total_params=orig_total_params, arm_meta=arm_meta,
        ),
        export_dir=export_dir,
    )
    carved_hidden = text_model(input_ids=probe_ids, use_cache=False).last_hidden_state.detach().float().cpu()
    phys_vs_dense_err = float((ref_hidden_dense_fold - carved_hidden).abs().max().item()) if rho_prune == 0.0 else -1.0
    print(
        f"        CARVED ARTIFACT: total_params {manifest['orig_total_params']:,} -> {manifest['carved_total_params']:,} "
        f"(-{manifest['pct_total_removed']:.2f}% total / -{manifest['mlp_pct_removed']:.2f}% MLP), "
        f"switches_deleted={manifest['total_switches_deleted']:,}/{manifest['total_switches_orig']:,}, "
        f"artifact_mb={manifest['carved_mlp_weights_mb']} MB, phys_vs_dense_err={phys_vs_dense_err:.2e}",
        flush=True,
    )

    # 4) Verify Standalone Reload Identity on a Quick Reload Check + Speed + Full Public Benchmarks!
    print("  [3/5] Evaluating Physically Carved Reasoning Core across ALL 6 Public Benchmarks + 4-Tier + 5-Suite...", flush=True)
    carved_speed = benchmark_speed_and_vram(text_model, lm_head, tok, dev)
    carved_4t = evaluate_fast_clean_suite(text_model, lm_head, tok, hold, hold_sf, four_tier, dev)
    carved_eq, _ = evaluate_five_suite_equivalence_and_takeovers(
        text_model, lm_head, eval_bundle_path, dev=dev, teacher_cache=teacher_cache
    )
    carved_pub = evaluate_public_benchmarks(
        text_model, lm_head, tok, bench_dir, dev,
        max_gsm=60, max_arc=150, max_crux=60, max_squad=120, max_hotpot=80, max_trivia=120,
    )
    print(
        f"        CARVED PUB:    GSM8K={carved_pub['gsm8k']['acc']*100:.1f}% ARC={carved_pub['arc_challenge']['acc']*100:.1f}% "
        f"CRUX={carved_pub['cruxeval_o']['acc']*100:.1f}% | SQuADv2={carved_pub['squad_v2']['overall']*100:.1f}% "
        f"(ans={carved_pub['squad_v2']['answerable']*100:.0f}% unans={carved_pub['squad_v2']['unanswerable']*100:.0f}%) "
        f"Hotpot={carved_pub['hotpot_qa']['acc']*100:.1f}% | TriviaQA={carved_pub['trivia_qa_closed']['acc']*100:.1f}%",
        flush=True,
    )

    # 5) Reload Verification Test (reload fresh Qwen3.5-2B + apply carved artifact from disk -> exact 0.0 diff!)
    print("  [4/5] Verifying bit-tight standalone artifact reload from disk...", flush=True)
    del text_model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    text_model2, lm_head2, _, _, _ = load_qwen35_backbone(model_path, dev=dev)
    load_carved_artifact_into_backbone(text_model2, export_dir, dev=dev)
    reloaded_hidden = text_model2(input_ids=probe_ids, use_cache=False).last_hidden_state.detach().float().cpu()
    reload_max_err = float((carved_hidden - reloaded_hidden).abs().max().item())
    assert reload_max_err < 1e-4, f"Standalone reload mismatch: {reload_max_err}"
    print(f"        [PASS] Standalone reload exact max diff = {reload_max_err:.2e}", flush=True)

    report = dict(
        model_path=model_path,
        gpu=gpu_name,
        dtype=str(dtype),
        arm_key=arm_key,
        fold_mode=fold_mode,
        rho_prune=rho_prune,
        phys_vs_dense_err=phys_vs_dense_err,
        reload_max_err=reload_max_err,
        manifest=manifest,
        untouched=dict(speed=base_speed, four_tier=base_4t, five_suite=base_eq, public_benchmarks=base_pub),
        carved=dict(speed=carved_speed, four_tier=carved_4t, five_suite=carved_eq, public_benchmarks=carved_pub),
        switch_readability_audit=readability,
        elapsed_total_sec=round(time.perf_counter() - t0, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out_json + ".tmp", out_json)
    print(f"[DONE] Phase 3C+3D complete -> {out_json} ({report['elapsed_total_sec']}s)", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--proj_bundle", type=str, default="/tmp/gpu_scratch/rg_out/phase3b_v2_projectors.pt")
    ap.add_argument("--arm_key", type=str, default="ea_200")
    ap.add_argument("--fold_mode", type=str, default="up_plus_down")
    ap.add_argument("--rho_prune", type=float, default=0.0)
    ap.add_argument("--bench_dir", type=str, default="/tmp/gpu_scratch/inputs/rg_benchmarks/rg_benchmarks")
    ap.add_argument("--eval_bundle", type=str, default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--export_dir", type=str, default="/tmp/gpu_scratch/rg_out/carved_qwen35_2b_core")
    ap.add_argument("--out_json", type=str, default="/tmp/gpu_scratch/rg_out/phase3cd_carve_and_verify.json")
    args = ap.parse_args()
    if args.selftest:
        print("[SELFTEST] Verifying run_phase3cd_carve_and_verify imports cleanly...", flush=True)
        import phase3c_physical_carver
        import phase3d_public_benchmark_eval
        phase3c_physical_carver.run_selftest()
        phase3d_public_benchmark_eval.run_selftest()
        print("[SELFTEST PASSED]", flush=True)
    else:
        run_phase3cd(
            args.model_path, args.proj_bundle, args.arm_key, args.fold_mode, args.rho_prune,
            args.bench_dir, args.eval_bundle, args.export_dir, args.out_json,
        )


if __name__ == "__main__":
    main()
