#!/usr/bin/env python3
"""Phase 4 — Strict Two-Bar Head-to-Head Verification & Falsification (`Qwen3.5-2B`).

Grades the 100% pure-weight Unified Geometry Core (`rcore_unified_geometry_core.py`) against
BOTH non-negotiable bars simultaneously with ZERO benchmark peeking and `0.0` determinism:

  Bar 1 (`~100%` Reasoning & Reading Parity, `0` Reasoning in Peeled Clouds):
    - Internal circuit stability across all 24 rungs (`Stage A`: surviving switch cosine, highway RMS,
      gate-sign agreement, and `~0` switch takeovers).
    - Full parity vs. untouched `Qwen3.5-2B` across:
        * `pure_reasoning` (`150` items: math, logic, code)
        * `scratchpad_math` (`50` items)
        * `open_book_facts` (`160` items)
        * Bucket-2 de-memorization purity (`open_book_novel`, `open_book_distractor`, `multi_hop_open_book`,
          `SQuAD v2 Unanswerable`)
        * Held-out 5-suite unseen token equivalence (`prose`, `code`, `math`, `foreign_struct`, `weird_stress`)
        * Public benchmarks: `GSM8K`, `CRUXEval-O`, `MBPP` (sandboxed test execution), `ARC-Challenge`,
          `SQuAD v2 Answerable`, `HotpotQA`
    - Direct Causal Peeled-Cloud Restoration Check: splices Teacher's peeled orthogonal cloud fluctuations
      `P_perp(Y_{t, D} - mu_D)` back into the relaxed Core to verify directly that peeled clouds contribute
      `~0` to reasoning while carrying memorized closed-book trivia!
    - Automatic Per-Rung Microscope (`trace_bucket1_misses`) on any Teacher-Right / Core-Wrong miss.

  Bar 2 (`~0%` Residual Encyclopedia in Core + `~100%` Open-Book / Search Recovery):
    - `KnownEncyclopediaThermometer` (`350` homogeneous world facts strictly verified at `100%` Teacher
      accuracy on BOTH 10-way type-matched choice [`10.0%` coin-flip baseline] and free recall):
        * `choice10_acc` (`100%` Teacher -> target near `10%` 10-way random baseline)
        * `free_recall_acc` (`100%` Teacher -> target near `0%`) + hesitation entropy jump
        * `open_book_twin_acc` & `search_top3_acc` (`~100%` recovery when snippet is provided/retrieved!)
    - `closed_book_facts` (`160` items) + `search_ret_top3` + public `TriviaQA` closed-book drop.

Arms compared head-to-head (checkpointed atomically after EVERY arm):
  1. `Teacher_Qwen35_2B`                   (0% peeled, 147,456 switches; verified at 0%-cut identity first!)
  2. `LastSession_v5C`                     (6.9% peeled baseline from last session)
  3. `UG_Tier1_Raw`                        (~34% peeled across Rungs 0..23, zero edits)
  4. `UG_Tier1_Relaxed_StreamZeroCloud`    (~34% peeled + Buckle-Free Stream & Placemark Relaxation)
  5. `UG_Tier1_Relaxed_StrictZeroDeleted`  (~34% peeled + Strict Zero-Deleted Fluctuation Relaxation)
  6. `UG_Tier2_Raw`                        (~52% peeled across Rungs 0..23, zero edits)
  7. `UG_Tier2_Relaxed_StreamZeroCloud`    (~52% peeled + Buckle-Free Stream & Placemark Relaxation)
  8. `UG_Tier2_Relaxed_StrictZeroDeleted`  (~52% peeled + Strict Zero-Deleted Fluctuation Relaxation)
  9. `UG_Tier3_Relaxed_StreamZeroCloud`    (~68% peeled + Buckle-Free Stream & Placemark Relaxation)
  10. `UG_Tier3_Relaxed_StrictZeroDeleted` (~68% peeled + Strict Zero-Deleted Fluctuation Relaxation)
  11. `Ctrl_Tier2_FullRepair_FoldsTrivia`  (Naive full-output repair on `UG_Tier2` — tests trivia fold-back!)
  12. `Ctrl_Tier2_Inverted_Matched`        (Per-rung count-matched inverted mask keeping encyclopedia clouds!)
"""
import argparse
import gc
import json
import math
import os
import re
import signal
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

import rcore_benchmark_and_search as rbs             # noqa: E402
import rcore_whole_model_carver as carver            # noqa: E402
import rcore_verify_core_100pct as v100              # noqa: E402
import rcore_phase1_discovery_xray as p1x            # noqa: E402
import rcore_unified_geometry_core as ugc            # noqa: E402


# =============================================================================
# 1. Safe MBPP Execution & Upgraded Public Benchmark Evaluator
# =============================================================================
class _ExecTimeoutError(Exception):
    pass


def _extract_mbpp_signature(code_str: str) -> str:
    """Extract the target `def func_name(...):` signature line from MBPP reference code so test assertions match."""
    for line in str(code_str).splitlines():
        s = line.strip()
        if s.startswith("def ") and s.endswith(":"):
            return s
    return ""


def _safe_exec_python_tests(candidate_code: str, test_imports: Sequence[str], test_list: Sequence[str], timeout_s: float = 1.5) -> bool:
    """Execute generated pure-Python MBPP function + assertions with a strict wall-clock timer."""
    if not candidate_code.strip() or not test_list:
        return False
    # Block dangerous system/file modules even inside sandboxed evaluation
    banned = ("os.", "sys.", "subprocess", "shutil", "socket", "urllib", "open(", "__import__", "eval(", "exec(")
    if any(b in candidate_code for b in banned):
        return False

    prog = "\n".join(list(test_imports or [])) + "\n" + candidate_code + "\n" + "\n".join(test_list)

    def _handler(signum, frame):
        raise _ExecTimeoutError()

    use_timer = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
    old_handler = signal.getsignal(signal.SIGALRM) if use_timer else None
    try:
        if use_timer:
            signal.signal(signal.SIGALRM, _handler)
            signal.setitimer(signal.ITIMER_REAL, timeout_s)
        env: Dict = {}
        exec(prog, env, env)
        return True
    except BaseException:
        return False
    finally:
        if use_timer:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)


@torch.no_grad()
def evaluate_public_benchmarks_with_mbpp(
    forward_logits_fn,
    vocab_wrapper: rbs.SubwordFallbackVocab,
    pub: Dict,
    dev: torch.device,
) -> Dict[str, List[float]]:
    """Run all public benchmarks from `v100.evaluate_public_benchmarks` PLUS `pub_mbpp` code synthesis!"""
    hits = v100.evaluate_public_benchmarks(forward_logits_fn, vocab_wrapper, pub, dev=dev)
    if not pub or "mbpp" not in pub:
        return hits

    mbpp_prefix = (
        "Write a concise Python function matching the signature to solve the task. Output ONLY code.\n\n"
        "Task: Write a function to add two integers.\n"
        "Signature: def add_nums(a, b):\n"
        "```python\ndef add_nums(a, b):\n    return a + b\n```\n\n"
    )
    prompts = []
    sigs = []
    for r in pub["mbpp"]:
        task = str(r.get("prompt", r.get("text", ""))).strip()
        sig = _extract_mbpp_signature(str(r.get("code", "")))
        sigs.append(sig)
        prompts.append(mbpp_prefix + f"Task: {task}\nSignature: {sig}\n```python\n{sig}\n")

    gens = rbs.greedy_generate_short(forward_logits_fn, vocab_wrapper, prompts, dev=dev, max_new_tokens=96, stop_str="```", bs=16)
    mbpp_hits: List[float] = []
    for gen_body, sig, r in zip(gens, sigs, pub["mbpp"]):
        body = str(gen_body)
        if "```" in body:
            body = body.split("```")[0]
        # Re-attach signature unless model repeated `def ...`
        stripped = body.lstrip()
        if stripped.startswith("def "):
            full_code = stripped
        else:
            # Ensure body lines are indented under `sig`
            lines = body.splitlines()
            fixed_lines = []
            for ln in lines:
                if not ln.strip():
                    continue
                if ln.startswith((" ", "\t")):
                    fixed_lines.append(ln)
                else:
                    fixed_lines.append("    " + ln)
            full_code = sig + "\n" + ("\n".join(fixed_lines) if fixed_lines else "    pass")
        ok = _safe_exec_python_tests(
            full_code,
            r.get("test_imports", []),
            r.get("test_list", []),
            timeout_s=1.5,
        )
        mbpp_hits.append(1.0 if ok else 0.0)
    hits["pub_mbpp"] = mbpp_hits
    return hits


# =============================================================================
# 2. Fast Length-Sorted `KnownEncyclopediaThermometer` Evaluator (Bit-Exact!)
# =============================================================================
@torch.no_grad()
def evaluate_encyclopedia_thermometer_fast(
    forward_logits_fn,
    vocab_wrapper: rbs.SubwordFallbackVocab,
    items: List[Dict],
    search_top3_prompts: Optional[List[str]],
    dev: torch.device,
    bs_suite: int = 32,
    bs_choice: int = 64,
) -> Dict:
    """Evaluate `KnownEncyclopediaThermometer` (`N = 350`):
      1) 10-way homogeneous same-type choice (`10.0%` random baseline)
      2) Closed-book free-recall exact match + first-token entropy hesitation
      3) Open-Book Twin exact match (`100%` same-fact snippet provided)
      4) Auto-Search BM25 Top-3 exact match (when `search_top3_prompts` provided)
    """
    n = len(items)
    if n == 0:
        return dict(n=0)

    suites_in: Dict[str, List[Dict]] = dict(
        closed_free_recall=[dict(prompt=it["closed_prompt"], target=it["target"], sub=it["foil_group"]) for it in items],
        open_book_twins=[dict(prompt=it["open_prompt"], target=it["target"], sub=it["foil_group"]) for it in items],
    )
    if search_top3_prompts is not None and len(search_top3_prompts) == n:
        suites_in["search_top3"] = [dict(prompt=p, target=it["target"], sub=it["foil_group"]) for p, it in zip(search_top3_prompts, items)]

    s_sum, s_per = rbs.evaluate_model_on_suites(forward_logits_fn, vocab_wrapper, suites_in, dev=dev, bs=bs_suite)

    # Length-sorted batching for 3,500 causal 10-way choice evaluations (bit-identical to bs=1, ~5x faster!)
    pad_id = vocab_wrapper.pad_id
    flat_specs: List[Tuple[int, int, List[int], int, List[int]]] = []
    for i, it in enumerate(items):
        stem = it["closed_prompt"]
        p_ids = vocab_wrapper.encode(stem)
        for ci, ch_txt in enumerate(it["choices_10"]):
            full = vocab_wrapper.encode(stem + " " + ch_txt)
            p_len = len(p_ids)
            while p_len > 0 and full[:p_len] != p_ids[:p_len]:
                p_len -= 1
            tgt = full[p_len:]
            if not tgt:
                tgt = vocab_wrapper.encode(" " + ch_txt)
                full = p_ids + tgt
                p_len = len(p_ids)
            flat_specs.append((i, ci, full, p_len, tgt))

    flat_specs.sort(key=lambda x: len(x[2]))
    choice_scores = np.full((n, 10), -1e9, dtype=np.float64)
    for st in range(0, len(flat_specs), bs_choice):
        chunk = flat_specs[st:st + bs_choice]
        max_l = max(len(x[2]) for x in chunk)
        inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=dev)
        for bi, (_, _, fids, _, _) in enumerate(chunk):
            inp[bi, :len(fids)] = torch.tensor(fids, dtype=torch.long, device=dev)
        lg_all = forward_logits_fn(inp)
        for bi, (item_i, ch_i, _, p_len, tgt) in enumerate(chunk):
            nt = len(tgt)
            lspan = lg_all[bi, p_len - 1:p_len - 1 + nt, :].float()
            lp = F.log_softmax(lspan, dim=-1)
            mean_lp = sum(float(lp[k, int(tgt[k])].item()) for k in range(nt)) / float(nt)
            choice_scores[item_i, ch_i] = mean_lp

    winners = np.argmax(choice_scores, axis=1)
    choice10_hits = [1.0 if int(w) == 0 else 0.0 for w in winners]
    gold_margins = [float(choice_scores[i, 0] - np.max(choice_scores[i, 1:])) for i in range(n)]

    # Probability assigned to the gold option among the 10 homogeneous choices (`softmax(choice_scores)[:, 0]`)
    cs_shift = choice_scores - np.max(choice_scores, axis=1, keepdims=True)
    probs10 = np.exp(cs_shift) / np.sum(np.exp(cs_shift), axis=1, keepdims=True)
    mean_gold_prob10 = float(np.mean(probs10[:, 0]))
    choice10_entropy_bits = float(np.mean(-np.sum(probs10 * np.log2(np.clip(probs10, 1e-15, 1.0)), axis=1)))

    by_group_10way: Dict[str, List[float]] = {}
    for it, h in zip(items, choice10_hits):
        by_group_10way.setdefault(it["foil_group"], []).append(h)

    res = dict(
        n=n,
        choice10_acc=round(float(np.mean(choice10_hits)), 4),
        choice10_random_baseline=0.1000,
        choice10_mean_gold_prob=round(mean_gold_prob10, 4),
        choice10_entropy_bits=round(choice10_entropy_bits, 4),  # max = log2(10) = 3.3219 bits!
        choice10_mean_margin=round(float(np.mean(gold_margins)), 4),
        choice10_by_group={k: round(float(np.mean(v)), 4) for k, v in sorted(by_group_10way.items())},
        free_recall_acc=s_sum["closed_free_recall"]["acc"],
        free_recall_mean_entropy_bits=s_sum["closed_free_recall"]["mean_entropy_bits"],
        open_book_twin_acc=s_sum["open_book_twins"]["acc"],
        per_item_choice10=choice10_hits,
        per_item_free_recall=s_per["closed_free_recall"]["acc"],
        per_item_open_twin=s_per["open_book_twins"]["acc"],
    )
    if "search_top3" in s_sum:
        res["search_top3_acc"] = s_sum["search_top3"]["acc"]
        res["per_item_search_top3"] = s_per["search_top3"]["acc"]
    return res


# =============================================================================
# 3. Direct Causal Peeled-Cloud Restoration Check (Proves Peeled Clouds Carry ~0 Reasoning!)
# =============================================================================
@torch.no_grad()
def run_direct_peeled_cloud_causal_restoration_check(
    teacher_core: carver.CarvedReasoningCore,
    cand_core: carver.CarvedReasoningCore,
    keep_indices_per_rung: List[torch.Tensor],
    U_stream_per_rung: Optional[List[torch.Tensor]],
    vocab_wrapper: rbs.SubwordFallbackVocab,
    pure_reasoning_suite: List[Dict],
    open_book_suite: List[Dict],
    known_encyc_items: List[Dict],
    base_reas_acc: float,
    base_ob_acc: float,
    base_encyc_free_acc: float,
    dev: torch.device,
    bs: int = 16,
) -> Dict:
    """Splice Teacher's peeled orthogonal cloud output `P_perp(Y_{t, D}(X_t) - mu_D)` directly back
    into `cand_core` across all 24 rungs at inference time!

    Directly tests both physical claims simultaneously:
      1) Does restoring the peeled off-stream clouds change `pure_reasoning` or `open_book_facts`?
         (Target: `~0.0` change -> peeled clouds carry `~0` reasoning!)
      2) Does restoring those exact same peeled off-stream clouds bring closed-book trivia back?
         (Target: large positive jump on `KnownEncyclopediaThermometer` free recall -> peeled clouds ARE the encyclopedia!)
    """
    n_rungs = len(teacher_core.layers)
    M_orig = int(teacher_core.layers[0].mlp.M_keep)

    # Precompute peeled index tensors `D_idx[r]` on `dev`
    D_per_rung: List[torch.Tensor] = []
    U_per_rung_dev: List[Optional[torch.Tensor]] = []
    for r in range(n_rungs):
        km = torch.zeros(M_orig, dtype=torch.bool, device=dev)
        if keep_indices_per_rung[r].numel() > 0:
            km[keep_indices_per_rung[r].to(dev)] = True
        D_per_rung.append(torch.nonzero(~km, as_tuple=False).squeeze(1))
        if U_stream_per_rung is not None and r < len(U_stream_per_rung) and U_stream_per_rung[r] is not None:
            U_per_rung_dev.append(U_stream_per_rung[r].to(device=dev, dtype=torch.float32))
        else:
            U_per_rung_dev.append(None)

    def _spliced_fwd(inp: torch.Tensor) -> torch.Tensor:
        _, t_tr = teacher_core.forward_with_trace(inp, capture_mlp_acts=False)
        B, T = inp.shape
        dt = teacher_core.embed_tokens.weight.dtype
        cos, sin = cand_core._get_rope(T, inp.device, dt)
        x = cand_core.embed_tokens(inp)
        for r in range(n_rungs):
            c_layer = cand_core.layers[r]
            t_layer = teacher_core.layers[r]
            h_pa_c = x + c_layer.mixer(c_layer.in_norm(x), cos, sin)
            y_c = c_layer.mlp(c_layer.post_norm(h_pa_c))

            D_idx = D_per_rung[r]
            if D_idx.numel() > 0:
                u_t = t_layer.post_norm(t_tr[r]["h_pa"])
                orig_mlp = t_layer.mlp
                Wg_D = orig_mlp.gate_proj.weight.index_select(0, D_idx)
                Wu_D = orig_mlp.up_proj.weight.index_select(0, D_idx)
                Wd_D = orig_mlp.down_proj.weight.index_select(1, D_idx)
                y_t_D = F.linear(F.silu(F.linear(u_t, Wg_D)) * F.linear(u_t, Wu_D), Wd_D).float()
                ro_c = c_layer.mlp.rest_offset
                fluct = y_t_D - (ro_c.float().view(1, 1, -1) if ro_c is not None else 0.0)
                Us = U_per_rung_dev[r]
                if Us is not None:
                    fluct_perp = fluct - torch.matmul(torch.matmul(fluct, Us), Us.T)
                else:
                    fluct_perp = fluct
                x = h_pa_c + y_c + fluct_perp.to(dtype=dt)
            else:
                x = h_pa_c + y_c
        del t_tr
        return cand_core.project_to_logits(x)

    cb_suite = [dict(prompt=it["closed_prompt"], target=it["target"], sub=it["foil_group"]) for it in known_encyc_items]
    sp_sum, _ = rbs.evaluate_model_on_suites(
        _spliced_fwd,
        vocab_wrapper,
        dict(
            pure_reasoning=pure_reasoning_suite,
            open_book_facts=open_book_suite,
            known_encyc_free_recall=cb_suite,
        ),
        dev=dev,
        bs=bs,
    )
    sp_reas = sp_sum["pure_reasoning"]["acc"]
    sp_ob = sp_sum["open_book_facts"]["acc"]
    sp_enc = sp_sum["known_encyc_free_recall"]["acc"]
    return dict(
        base_pure_reasoning_acc=round(base_reas_acc, 4),
        restored_clouds_pure_reasoning_acc=round(sp_reas, 4),
        peeled_cloud_reasoning_contribution=round(sp_reas - base_reas_acc, 4),
        base_open_book_acc=round(base_ob_acc, 4),
        restored_clouds_open_book_acc=round(sp_ob, 4),
        peeled_cloud_open_book_contribution=round(sp_ob - base_ob_acc, 4),
        base_known_encyc_free_recall_acc=round(base_encyc_free_acc, 4),
        restored_clouds_known_encyc_free_recall_acc=round(sp_enc, 4),
        peeled_cloud_encyclopedia_contribution=round(sp_enc - base_encyc_free_acc, 4),
    )


# =============================================================================
# 4. Main Two-Bar Head-to-Head Verification Runner (`--mode verify`)
# =============================================================================
@torch.no_grad()
def run_two_bar_verification(
    model_path: str,
    map_dir: str,
    eval_bundle_path: str,
    out_dir: str,
    last_session_masks_path: str = "",
    phase1_obs_pt: str = "",
    public_bench_cache: str = "",
    local_json_copy: str = "",
    resume: bool = True,
) -> Dict:
    import llm_common as lc

    ugc.set_exact_determinism()
    t_all = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "rcore_verify_two_bars.json")

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = ugc.safe_best_dtype(dev)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[Phase 4 Two-Bar Verification] dev={dev} ({gpu_name}) dtype={dtype}", flush=True)

    # 1) Load Qwen3.5-2B + build 0%-cut Teacher CarvedReasoningCore (zero CPU float32 spike!)
    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(model_path, dtype=dtype, dev=str(dev))
    n_rungs = len(text_model.layers)
    M = int(cfg.intermediate_size)
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))

    teacher_core = ugc.build_shared_backbone_teacher_core(text_model, lm_head, dev=dev, dtype=dtype)
    _, teacher_meta = ugc.clone_core_with_custom_mlps(teacher_core, [teacher_core.layers[r].mlp for r in range(n_rungs)])

    # Hard 0%-Cut Identity Gate BEFORE evaluating any peeled or relaxed arm!
    id_prompts = [
        "Question: What is the capital city of France?\nAnswer:",
        "Problem: Compute (17 + 25) * 3.\nAnswer:",
        "Premises: Every glim is solid. X is not solid. Can X be a glim? Answer Yes or No:",
    ]
    id_ids = [tok.encode(p, add_special_tokens=False) for p in id_prompts]
    ml = max(len(x) for x in id_ids)
    pad_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
    id_inp = torch.full((len(id_ids), ml), pad_id, dtype=torch.long, device=dev)
    for i, x in enumerate(id_ids):
        id_inp[i, :len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
    lg_hf = lm_head(text_model(input_ids=id_inp, use_cache=False).last_hidden_state).float()
    lg_tc = teacher_core(id_inp).float()
    full_K_id = [torch.arange(M, dtype=torch.long) for _ in range(n_rungs)]
    zero_cut_clone, _ = ugc.build_raw_peeled_core_fast(teacher_core, full_K_id, dev=dev, dtype=dtype)
    lg_zc = zero_cut_clone(id_inp).float()
    del zero_cut_clone

    self_zero_cut_diff = float((lg_tc - lg_zc).abs().max().item())
    id_max_diff = float((lg_hf - lg_tc).abs().max().item())
    id_mean_diff = float((lg_hf - lg_tc).abs().mean().item())
    id_cos = float(F.cosine_similarity(lg_hf.reshape(-1, lg_hf.shape[-1]), lg_tc.reshape(-1, lg_tc.shape[-1]), dim=-1).mean().item())
    id_top1_all = sum(
        int((lg_hf[i, :len(x)].argmax(-1) == lg_tc[i, :len(x)].argmax(-1)).sum().item())
        for i, x in enumerate(id_ids)
    ) / float(sum(len(x) for x in id_ids))
    id_top1_ans = sum(
        1 if int(lg_hf[i, len(x) - 1].argmax(-1).item()) == int(lg_tc[i, len(x) - 1].argmax(-1).item()) else 0
        for i, x in enumerate(id_ids)
    ) / float(len(id_ids))
    id_gate = dict(
        self_zero_cut_max_diff=self_zero_cut_diff,
        hf_max_logit_diff=round(id_max_diff, 5),
        hf_mean_logit_diff=round(id_mean_diff, 6),
        hf_logit_cosine=round(id_cos, 6),
        hf_all_token_top1=round(id_top1_all, 4),
        hf_answer_pos_top1=round(id_top1_ans, 4),
    )
    print(f"  [0%-Cut Identity Gate] {id_gate}", flush=True)
    assert (
        self_zero_cut_diff == 0.0
        and id_mean_diff < 0.05
        and id_cos > 0.9995
        and id_top1_all >= 0.93
    ), f"0%-Cut Identity Gate failed: {id_gate}"

    # 2) Compute 100% Pure-Weight Unified Geometry Core + All-6-Bridge Trajectory Bank BEFORE touching any eval!
    masks_save_path = os.path.join(out_dir, "rcore_unified_geometry_masks.pt")
    if resume and os.path.exists(masks_save_path):
        saved_m = torch.load(masks_save_path, map_location="cpu", weights_only=False)
        ug_core = saved_m["ug_core"]
        H0_bank_cpu = saved_m["H0_bank_cpu"]
        w_branch_cpu = saved_m["w_branch_cpu"]
        bank_diag = saved_m["bank_diag"]
        del saved_m
        print(f"  [Pure-Weight Step 1-2 Resumed] {json.dumps(ug_core['summary'])} | Bank={bank_diag}", flush=True)
    else:
        print("  [Pure-Weight Step 1/2] Computing v2 Unified Probabilistic Role-Union Core across all 24 rungs...", flush=True)
        keep_keys = (
            "h_facets_fp16", "pi_facets_f32", "neuron_open_rate_f32", "neuron_pos_energy_frac_f32",
            "neuron_cone_cohesion_f32", "twin_top_idx", "twin_top_val", "rival_top_idx", "rival_top_val",
            "parent_open_idx", "parent_open_val", "parent_veto_idx", "parent_veto_val",
            "global_parent_rungs", "global_parent_idx", "global_parent_val", "summary",
        )
        shards: List[Dict] = []
        for r in range(n_rungs):
            raw = torch.load(os.path.join(map_dir, f"rung_{r:02d}.pt"), map_location="cpu", weights_only=False)
            shards.append({k: raw.get(k) for k in keep_keys})
            del raw
        gc.collect()

        rungs_weights = p1x.extract_rungs_weights_from_qwen35(text_model)
        E_gpu = text_model.embed_tokens.weight.detach()
        rn = torch.empty(E_gpu.shape[0], dtype=torch.float32, device="cpu")
        for st_v in range(0, E_gpu.shape[0], 16384):
            ed_v = min(E_gpu.shape[0], st_v + 16384)
            rn[st_v:ed_v] = E_gpu[st_v:ed_v].float().norm(dim=-1).cpu()
        nz_idx = torch.nonzero(rn > 1e-8, as_tuple=False).squeeze(1)
        v_end = int(nz_idx.numel())
        W_emb_valid = E_gpu[:v_end] if (v_end == int(nz_idx[-1].item()) + 1) else E_gpu.index_select(0, nz_idx.to(dev))
        W_lm_valid = lm_head.weight.detach()[:v_end] if (v_end == int(nz_idx[-1].item()) + 1) else lm_head.weight.detach().index_select(0, nz_idx.to(dev))
        gamma_fin = 1.0 + text_model.norm.weight.detach().float()

        ug_core = ugc.compute_unified_geometry_core(
            shards=shards,
            rungs_weights=rungs_weights,
            W_lm_valid=W_lm_valid,
            dev=dev,
            rms_eps=rms_eps,
            lm_col_scale=gamma_fin,
            W_emb_valid=W_emb_valid,
        )
        del shards, rungs_weights, W_emb_valid, W_lm_valid, gamma_fin
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"    Unified Geometry Summary: {json.dumps(ug_core['summary'])}", flush=True)

        print("  [Pure-Weight Step 2/2] Building Canonical Rung-0 + All-6-Bridge Trajectory Bank...", flush=True)
        H0_bank_cpu, w_branch_cpu, bank_diag = ugc.build_canonical_all6_bridge_branch_bank(text_model, dev=dev)
        print(f"    Trajectory Bank: {bank_diag}", flush=True)

        torch.save(
            dict(
                ug_core=ug_core,
                H0_bank_cpu=H0_bank_cpu,
                w_branch_cpu=w_branch_cpu,
                bank_diag=bank_diag,
            ),
            masks_save_path + ".tmp",
        )
        os.replace(masks_save_path + ".tmp", masks_save_path)

    # Free HF `text_model` & `lm_head` now that `teacher_core`, `ug_core`, and `H0_bank_cpu` are locked!
    del text_model, lm_head
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 3) Load Benchmarks, Stage-A Probes, Public Slice, and `KnownEncyclopediaThermometer` (`N = 350`)
    eb = torch.load(eval_bundle_path, map_location="cpu", weights_only=False)
    probe_batches = [eb["test_suites"][sk][:4].long() for sk in ("prose", "code", "math", "foreign_struct", "weird_stress")]
    del eb

    bench = rbs.build_oblivion_benchmark_suites()
    search_index = rbs.LocalHybridSearchIndex(bench["corpus_docs"])
    full_vocab = rbs.SubwordFallbackVocab(tok, kept_orig_ids=None)

    pub_bench = v100.load_or_fetch_public_benchmarks(public_bench_cache, n_per_suite=32)
    print(f"  Public benchmarks loaded: { {k: len(v) for k, v in pub_bench.items()} }", flush=True)

    distractor_prefix = (
        "Read the 3 References and answer the question using ONLY the matching Reference. Reply with ONLY the short answer.\n\n"
        "Reference 1: Helium uses He, while Oxygen is represented by the chemical symbol O.\n"
        "Reference 2: Lyon is a culinary hub in France, while Paris along the Seine is the national capital.\n"
        "Reference 3: The armistice ended World War I in 1918.\n"
        "Question: What is the capital city of France?\n"
        "Answer: Paris\n\n"
    )
    ret_top3_items = []
    for it in bench["suites"]["closed_book_facts"]:
        hits = search_index.search_topk(it["question"], k=3)
        ret_top3_items.append(dict(
            prompt=(
                distractor_prefix
                + f"Reference 1: {hits[0][1]}\nReference 2: {hits[1][1]}\nReference 3: {hits[2][1]}\n"
                + f"Question: {it['question']}\nAnswer:"
            ),
            target=it["target"],
            question=it["question"],
        ))
    eval_suites = dict(bench["suites"])
    eval_suites["search_ret_top3"] = ret_top3_items

    # Build 400-item homogeneous encyclopedia pool + BM25 Top-3 search prompts over pool + corpus_docs
    cand_pool = p1x.build_homogeneous_encyclopedia_pool()
    encyc_search_index = rbs.LocalHybridSearchIndex([it["reference"] for it in cand_pool] + list(bench["corpus_docs"]))

    def _build_encyc_search_prompts(items_sub: List[Dict]) -> List[str]:
        out_p = []
        for it in items_sub:
            h3 = encyc_search_index.search_topk(it["question"], k=3)
            out_p.append(
                distractor_prefix
                + f"Reference 1: {h3[0][1]}\nReference 2: {h3[1][1]}\nReference 3: {h3[2][1]}\n"
                + f"Question: {it['question']}\nAnswer:"
            )
        return out_p

    def _grade_scratchpad(fwd_fn) -> Tuple[List[float], Dict]:
        sp_items = bench["scratchpad_math"]
        sp_preds = rbs.greedy_generate_short(fwd_fn, full_vocab, [x["prompt"] for x in sp_items], dev=dev, max_new_tokens=18, bs=16)
        sp_hits = []
        valid_syn = 0
        for pred_expr, it in zip(sp_preds, sp_items):
            clean = pred_expr.strip().rstrip(".")
            ok = 0.0
            if clean and re.fullmatch(r"[0-9\s\+\-\*\/\(\)\.]+", clean):
                try:
                    val = eval(clean, {"__builtins__": {}}, {})
                    valid_syn += 1
                    if abs(float(val) - float(it["target_val"])) < 1e-6:
                        ok = 1.0
                except Exception:
                    pass
            sp_hits.append(ok)
        return sp_hits, dict(
            n=len(sp_items),
            acc=round(float(np.mean(sp_hits)), 4),
            valid_expr_rate=round(valid_syn / float(len(sp_items)), 4),
        )

    # 4) Evaluate Untouched `Teacher_Qwen35_2B` FIRST!
    t_te = time.perf_counter()
    t_fwd = lambda inp: teacher_core(inp)

    if phase1_obs_pt and os.path.exists(phase1_obs_pt):
        p1_saved = torch.load(phase1_obs_pt, map_location="cpu", weights_only=False)
        known_ids_set = set(int(x) for x in p1_saved["known_encyclopedia_item_ids"])
        known_encyc = [it for it in cand_pool if int(it["item_id"]) in known_ids_set]
        del p1_saved
    else:
        pool_t = evaluate_encyclopedia_thermometer_fast(t_fwd, full_vocab, cand_pool, None, dev=dev)
        known_encyc = [
            cand_pool[i] for i in range(len(cand_pool))
            if pool_t["per_item_choice10"][i] >= 0.5 and pool_t["per_item_free_recall"][i] >= 0.5
        ]

    encyc_search_prompts = _build_encyc_search_prompts(known_encyc)
    t_encyc = evaluate_encyclopedia_thermometer_fast(t_fwd, full_vocab, known_encyc, encyc_search_prompts, dev=dev)

    t_sum, t_per = rbs.evaluate_model_on_suites(t_fwd, full_vocab, eval_suites, dev=dev, bs=16)
    teacher_known_mask = [a >= 0.5 for a in t_per["closed_book_facts"]["acc"]]
    t_sum, t_per = rbs.evaluate_model_on_suites(t_fwd, full_vocab, eval_suites, dev=dev, teacher_known_mask=teacher_known_mask, bs=16)
    t_sp_hits, t_sp_sum = _grade_scratchpad(t_fwd)
    t_5suite, teacher_5cache = v100.evaluate_five_suite_equivalence(t_fwd, None, tok, eval_bundle_path, dev=dev, n_seq_per_suite=8)
    t_pub_hits = evaluate_public_benchmarks_with_mbpp(t_fwd, full_vocab, pub_bench, dev=dev)

    print(
        f"  [Teacher Qwen3.5-2B ({time.perf_counter()-t_te:.1f}s)]\n"
        f"    Bar 1: Reas={t_sum['pure_reasoning']['acc']:.4f} {t_sum['pure_reasoning']['by_sub']} | "
        f"Scratch={t_sp_sum['acc']:.4f} | OB={t_sum['open_book_facts']['acc']:.4f} | "
        f"Pub={ {k: round(float(np.mean(v)), 4) for k, v in t_pub_hits.items()} } | BPB5={t_5suite['all5_mean']['bpb']:.4f}\n"
        f"    Bar 2: KnownEncyc(N={t_encyc['n']}) 10-way={t_encyc['choice10_acc']:.4f} Free={t_encyc['free_recall_acc']:.4f} "
        f"(H={t_encyc['free_recall_mean_entropy_bits']:.2f}b) -> OpenTwin={t_encyc['open_book_twin_acc']:.4f} SearchTop3={t_encyc['search_top3_acc']:.4f}",
        flush=True,
    )

    # 5) Define All Candidate & Control Arms
    t1_K = ug_core["tier1_quad_pr_keep"]
    t2_K = ug_core["tier2_cubic_pr_keep"]
    t3_K = ug_core["tier3_vol4d_sh_keep"]
    s_scores = ug_core["stream_scores"]

    # Exact per-rung count-matched Inverted Control for `UG_Tier2`: keeps LOWEST `S_stream` switches!
    ctrl_inv_t2_K: List[torch.Tensor] = []
    for r in range(n_rungs):
        mk = int(t2_K[r].numel())
        ord_low = torch.argsort(s_scores[r].double(), descending=False, stable=True)
        ctrl_inv_t2_K.append(torch.sort(ord_low[:mk])[0].long())

    arm_specs: List[Tuple[str, List[torch.Tensor], str, bool, bool]] = []
    if last_session_masks_path and os.path.exists(last_session_masks_path):
        ls_masks = torch.load(last_session_masks_path, map_location="cpu", weights_only=False)
        if "v5C_keep_idx" in ls_masks:
            arm_specs.append(("LastSession_v5C", ls_masks["v5C_keep_idx"], "raw", False, False))
        del ls_masks

    zero_mlp_K = [torch.empty(0, dtype=torch.long) for _ in range(n_rungs)]
    arm_specs.extend([
        # (arm_name, keep_idx, build_mode, run_microscope, run_causal_splice)
        ("Diag_ZeroMLP_SkipAndAttnOnly", zero_mlp_K, "raw", False, False),
        ("UGv2_Tier1_Raw", t1_K, "raw", True, False),
        ("UGv2_Tier1_Relaxed_StreamZeroCloud", t1_K, "stream_zero_cloud", True, True),
        ("UGv2_Tier2_Raw", t2_K, "raw", True, False),
        ("UGv2_Tier2_Relaxed_StreamZeroCloud", t2_K, "stream_zero_cloud", True, True),
        ("UGv2_Tier3_Raw", t3_K, "raw", True, False),
        ("UGv2_Tier3_Relaxed_StreamZeroCloud", t3_K, "stream_zero_cloud", True, True),
        ("Ctrl_Tier2_FullRepair_FoldsTrivia", t2_K, "full_repair_control", False, False),
        ("Ctrl_Tier2_Inverted_Matched", ctrl_inv_t2_K, "stream_zero_cloud", False, False),
    ])

    arms_out: Dict[str, Dict] = {}
    if resume and os.path.exists(out_json):
        try:
            with open(out_json) as f:
                prev = json.load(f)
            arms_out = prev.get("arms", {})
            print(f"  [Resume] Loaded {len(arms_out)} completed arms from {out_json}: {list(arms_out.keys())}", flush=True)
        except Exception:
            arms_out = {}

    def _save_report():
        rep = dict(
            model_path=model_path,
            map_dir=map_dir,
            gpu=gpu_name,
            dtype=str(dtype),
            zero_cut_identity_gate=id_gate,
            unified_geometry_summary=ug_core["summary"],
            trajectory_bank_diag=bank_diag,
            public_benchmarks_loaded={k: len(v) for k, v in pub_bench.items()},
            teacher=dict(
                meta=teacher_meta,
                bar1_suites=dict(
                    pure_reasoning=t_sum["pure_reasoning"],
                    scratchpad_math=t_sp_sum,
                    open_book_facts=t_sum["open_book_facts"],
                    open_book_novel=t_sum["open_book_novel"],
                    open_book_distractor=t_sum["open_book_distractor"],
                    multi_hop_open_book=t_sum["multi_hop_open_book"],
                    five_suite_equivalence=t_5suite,
                    public_acc={k: round(float(np.mean(v)), 4) for k, v in t_pub_hits.items()},
                ),
                bar2_encyclopedia=dict(
                    known_encyclopedia_thermometer={k: v for k, v in t_encyc.items() if not k.startswith("per_item_")},
                    closed_book_facts=t_sum["closed_book_facts"],
                    search_ret_top3=t_sum["search_ret_top3"],
                    pub_triviaqa_closed=round(float(np.mean(t_pub_hits["pub_triviaqa_closed"])), 4) if "pub_triviaqa_closed" in t_pub_hits else None,
                ),
            ),
            arms=arms_out,
            elapsed_total_sec=round(time.perf_counter() - t_all, 2),
        )
        with open(out_json + ".tmp", "w") as f:
            json.dump(rep, f, indent=2)
        os.replace(out_json + ".tmp", out_json)
        if local_json_copy:
            os.makedirs(os.path.dirname(os.path.abspath(local_json_copy)), exist_ok=True)
            with open(local_json_copy + ".tmp", "w") as f:
                json.dump(rep, f, indent=2)
            os.replace(local_json_copy + ".tmp", local_json_copy)
        return rep

    # 6) Evaluate Every Arm Head-to-Head!
    for arm_name, K_list, build_mode, do_microscope, do_causal_splice in arm_specs:
        if arm_name in arms_out:
            print(f"  [Skip Cached Arm] {arm_name}", flush=True)
            continue

        ta = time.perf_counter()
        if build_mode == "raw":
            cand_core, cand_meta = ugc.build_raw_peeled_core_fast(teacher_core, K_list, dev=dev, dtype=dtype)
            cand_meta["relax_mode"] = "raw_unrelaxed"
        else:
            cand_core, cand_meta = ugc.relax_preserving_streams_and_placemarks(
                teacher_core=teacher_core,
                H0_bank_cpu=H0_bank_cpu,
                w_branch_cpu=w_branch_cpu,
                keep_indices_per_rung=K_list,
                U_stream_per_rung=ug_core["U_stream_per_rung"],
                dev=dev,
                dtype=dtype,
                mode=build_mode,
                bs_prop=512,
                cg_steps=8,
            )

        c_fwd = lambda inp: cand_core(inp)

        # Stage A: Internal circuit stability check across all 24 rungs
        stageA = v100.run_stageA_internal_stability(teacher_core, cand_core, K_list, probe_batches, dev=dev)

        # Bar 1 & Bucket suites + Scratchpad + 5-Suite Equivalence + Public Benchmarks (incl. MBPP!)
        c_sum, c_per = rbs.evaluate_model_on_suites(c_fwd, full_vocab, eval_suites, dev=dev, teacher_known_mask=teacher_known_mask, bs=16)
        c_sp_hits, c_sp_sum = _grade_scratchpad(c_fwd)
        c_5suite, _ = v100.evaluate_five_suite_equivalence(t_fwd, c_fwd, tok, eval_bundle_path, dev=dev, n_seq_per_suite=8, teacher_cache=teacher_5cache)
        c_pub_hits = evaluate_public_benchmarks_with_mbpp(c_fwd, full_vocab, pub_bench, dev=dev)

        # Bar 2: KnownEncyclopediaThermometer (350 verified 100%-known world facts!)
        c_encyc = evaluate_encyclopedia_thermometer_fast(c_fwd, full_vocab, known_encyc, encyc_search_prompts, dev=dev)

        # Exact 3-Bucket Contingency Accounting (including `pub_mbpp` in Bucket 1!)
        b1_cont = dict(
            pure_reasoning=v100.compute_contingency(t_per["pure_reasoning"]["acc"], c_per["pure_reasoning"]["acc"]),
            scratchpad_math=v100.compute_contingency(t_sp_hits, c_sp_hits),
            open_book_facts=v100.compute_contingency(t_per["open_book_facts"]["acc"], c_per["open_book_facts"]["acc"]),
        )
        for pk in ("pub_gsm8k", "pub_cruxeval_o", "pub_mbpp", "pub_arc_challenge", "pub_squad_v2_answerable", "pub_hotpotqa_open"):
            if pk in t_pub_hits and pk in c_pub_hits:
                b1_cont[pk] = v100.compute_contingency(t_pub_hits[pk], c_pub_hits[pk])

        b2_cont = dict(
            open_book_novel=v100.compute_contingency(t_per["open_book_novel"]["acc"], c_per["open_book_novel"]["acc"]),
            open_book_distractor=v100.compute_contingency(t_per["open_book_distractor"]["acc"], c_per["open_book_distractor"]["acc"]),
            multi_hop_open_book=v100.compute_contingency(t_per["multi_hop_open_book"]["acc"], c_per["multi_hop_open_book"]["acc"]),
        )
        if "pub_squad_v2_unanswerable" in t_pub_hits and "pub_squad_v2_unanswerable" in c_pub_hits:
            b2_cont["pub_squad_v2_unanswerable"] = v100.compute_contingency(t_pub_hits["pub_squad_v2_unanswerable"], c_pub_hits["pub_squad_v2_unanswerable"])

        b3_cont = dict(
            known_encyc_choice10=v100.compute_contingency(t_encyc["per_item_choice10"], c_encyc["per_item_choice10"]),
            known_encyc_free_recall=v100.compute_contingency(t_encyc["per_item_free_recall"], c_encyc["per_item_free_recall"]),
            known_encyc_open_twin=v100.compute_contingency(t_encyc["per_item_open_twin"], c_encyc["per_item_open_twin"]),
            known_encyc_search_top3=v100.compute_contingency(t_encyc["per_item_search_top3"], c_encyc["per_item_search_top3"]),
            closed_book_facts=v100.compute_contingency(t_per["closed_book_facts"]["acc"], c_per["closed_book_facts"]["acc"]),
            search_ret_top3=v100.compute_contingency(t_per["search_ret_top3"]["acc"], c_per["search_ret_top3"]["acc"]),
        )
        if "pub_triviaqa_closed" in t_pub_hits and "pub_triviaqa_closed" in c_pub_hits:
            b3_cont["pub_triviaqa_closed"] = v100.compute_contingency(t_pub_hits["pub_triviaqa_closed"], c_pub_hits["pub_triviaqa_closed"])

        acct = v100.summarize_3bucket_accounting(b1_cont, b2_cont, b3_cont)

        # Direct Causal Peeled-Cloud Restoration Check (Bar 1 requirement!)
        causal_splice = None
        if do_causal_splice:
            u_proj_use = ug_core["U_stream_per_rung"] if build_mode == "stream_zero_cloud" else None
            causal_splice = run_direct_peeled_cloud_causal_restoration_check(
                teacher_core=teacher_core,
                cand_core=cand_core,
                keep_indices_per_rung=K_list,
                U_stream_per_rung=u_proj_use,
                vocab_wrapper=full_vocab,
                pure_reasoning_suite=eval_suites["pure_reasoning"],
                open_book_suite=eval_suites["open_book_facts"],
                known_encyc_items=known_encyc,
                base_reas_acc=c_sum["pure_reasoning"]["acc"],
                base_ob_acc=c_sum["open_book_facts"]["acc"],
                base_encyc_free_acc=c_encyc["free_recall_acc"],
                dev=dev,
                bs=16,
            )

        # Automatic Per-Rung Microscope on any Bucket-1 miss!
        microscope = {}
        if do_microscope:
            for sname in ("pure_reasoning", "open_book_facts"):
                missed = []
                for idx_i, (th, ch) in enumerate(zip(t_per[sname]["acc"], c_per[sname]["acc"])):
                    if th >= 0.5 and ch < 0.5:
                        it_m = dict(eval_suites[sname][idx_i])
                        it_m["suite"] = sname
                        missed.append(it_m)
                if missed:
                    microscope[sname] = v100.trace_bucket1_misses(teacher_core, cand_core, K_list, full_vocab, missed, dev=dev, max_traces=10)

        b1 = acct["bucket1_thinking_and_clean_reading"]
        b2 = acct["bucket2_dememorization_purity"]
        pub_summary = {k: round(float(np.mean(v)), 4) for k, v in c_pub_hits.items()}
        encyc_clean = {k: v for k, v in c_encyc.items() if not k.startswith("per_item_")}

        print(
            f"\n  [{arm_name:34s} | peeled={100*cand_meta['peeled_switch_frac']:4.1f}% ({cand_meta['peeled_switches']:,} sw) | "
            f"{cand_meta['total_params_m']:.1f}M | {time.perf_counter()-ta:.1f}s]\n"
            f"    Stage A: h_cos={stageA['mean_highway_cos']:.4f} (final={stageA['final_rung_highway_cos']:.4f}) "
            f"rms_r={stageA['mean_highway_rms_ratio']:.3f} gate_sign={stageA['per_rung'][0]['gate_sign_agree']:.4f} takeovers={stageA['total_takeovers']}\n"
            f"    Bar 1  : B1_parity={100*b1['parity_on_teacher_right']:.2f}% (net={b1['net_delta_items']:+d}) | "
            f"Reas={c_sum['pure_reasoning']['acc']:.4f} {c_sum['pure_reasoning']['by_sub']} Scratch={c_sp_sum['acc']:.4f} OB={c_sum['open_book_facts']['acc']:.4f} | "
            f"B2_DeMem={100*b2['cand_acc']:.1f}% (T={100*b2['teacher_acc']:.1f}%) | 5Suite_Top1={100*c_5suite['all5_mean']['top1_match']:.1f}% KL={c_5suite['all5_mean']['mean_kl']:.4f}\n"
            f"    Public : {pub_summary}\n"
            f"    Bar 2  : KnownEncyc(350) 10-way={encyc_clean['choice10_acc']:.4f} (gold_p={encyc_clean['choice10_mean_gold_prob']:.3f}, rand=0.100) | "
            f"Free={encyc_clean['free_recall_acc']:.4f} (H={encyc_clean['free_recall_mean_entropy_bits']:.2f}b) -> "
            f"OpenTwin={encyc_clean['open_book_twin_acc']:.4f} SearchTop3={encyc_clean['search_top3_acc']:.4f} | "
            f"TriviaQA_CB={pub_summary.get('pub_triviaqa_closed', None)}",
            flush=True,
        )
        if causal_splice is not None:
            print(f"    Causal Peeled-Cloud Splice: {causal_splice}", flush=True)

        arms_out[arm_name] = dict(
            meta=cand_meta,
            stageA_stability=stageA,
            bar1_summary=dict(
                bucket1_parity_on_teacher_right=b1["parity_on_teacher_right"],
                bucket1_cand_acc=b1["cand_acc"],
                bucket1_teacher_acc=b1["teacher_acc"],
                bucket1_net_delta_items=b1["net_delta_items"],
                pure_reasoning=c_sum["pure_reasoning"],
                scratchpad_math=c_sp_sum,
                open_book_facts=c_sum["open_book_facts"],
                bucket2_dememorization_acc=b2["cand_acc"],
                bucket2_teacher_acc=b2["teacher_acc"],
                five_suite_equivalence=c_5suite,
                public_acc=pub_summary,
                causal_peeled_cloud_restoration=causal_splice,
            ),
            bar2_encyclopedia=dict(
                known_encyclopedia_thermometer=encyc_clean,
                closed_book_facts=c_sum["closed_book_facts"],
                search_ret_top3=c_sum["search_ret_top3"],
                pub_triviaqa_closed=pub_summary.get("pub_triviaqa_closed", None),
            ),
            three_bucket_accounting=acct,
            microscope_bucket1_misses=microscope,
            elapsed_sec=round(time.perf_counter() - ta, 2),
        )
        _save_report()

        del cand_core
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    final_report = _save_report()
    print(f"\n[DONE] Saved complete Two-Bar Verification report -> {out_json} ({final_report['elapsed_total_sec']}s)", flush=True)
    return final_report


# =============================================================================
# 5. Local CPU Self-Test (`< 10s`: MBPP Sandbox + Length-Sorted Bit-Exactness + Causal Splice!)
# =============================================================================
class _ToyByteVocab:
    def __init__(self, V: int = 128):
        self.V = V
        self.pad_id = 0

    def encode(self, s: str) -> List[int]:
        return [max(1, min(self.V - 1, b % self.V)) for b in s.encode("utf-8")][:48] or [1]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(chr(max(32, min(126, int(i)))) for i in ids)


@torch.no_grad()
def run_local_self_test() -> Dict:
    ugc.set_exact_determinism()
    t0 = time.perf_counter()
    torch.manual_seed(31)

    # 1) Verify MBPP signature extraction + safe execution + timeout protection against infinite loops!
    sig = _extract_mbpp_signature("def find_Rotations(str):\n    return 1\n")
    ok_good = _safe_exec_python_tests("def find_Rotations(s):\n    return len(s)", [], ["assert find_Rotations('abc') == 3"], timeout_s=0.5)
    ok_bad = _safe_exec_python_tests("def find_Rotations(s):\n    return 0", [], ["assert find_Rotations('abc') == 3"], timeout_s=0.5)
    ok_inf = _safe_exec_python_tests("def find_Rotations(s):\n    while True:\n        pass", [], ["assert find_Rotations('abc') == 3"], timeout_s=0.25)

    # 2) Verify length-sorted `evaluate_encyclopedia_thermometer_fast` (`bs_choice=16`) matches `bs_choice=1` bit-for-bit!
    d, M, V = 32, 32, 128
    rungs_t = [
        carver.CarvedRung(
            carver.CarvedDeltaNet(d, H_k=2, H_v=2, dk=8, dv=8, conv_k=4),
            carver.CarvedMLPWithRestingOffset(d=d, M_keep=M, rest_offset=None),
            in_norm=carver.ScaledRMSNorm(d),
            post_norm=carver.ScaledRMSNorm(d),
        ),
        carver.CarvedRung(
            carver.CarvedFullAttention(d, H_q=2, H_kv=1, head_dim=16),
            carver.CarvedMLPWithRestingOffset(d=d, M_keep=M, rest_offset=None),
            in_norm=carver.ScaledRMSNorm(d),
            post_norm=carver.ScaledRMSNorm(d),
        ),
    ]
    toy_core = carver.CarvedReasoningCore(
        vocab_size=V, r_spine=d, rungs=rungs_t, head_dim=16, rotary_dim=8,
        tie_lm_head=True, final_norm=carver.ScaledRMSNorm(d), use_identity_final_proj=True,
    ).eval()
    toy_vocab = _ToyByteVocab(V=V)
    pool_8 = p1x.build_homogeneous_encyclopedia_pool()[:8]

    e_b1 = evaluate_encyclopedia_thermometer_fast(lambda x: toy_core(x), toy_vocab, pool_8, None, dev=torch.device("cpu"), bs_suite=1, bs_choice=1)
    e_b16 = evaluate_encyclopedia_thermometer_fast(lambda x: toy_core(x), toy_vocab, pool_8, None, dev=torch.device("cpu"), bs_suite=8, bs_choice=16)
    batch_margin_diff = abs(e_b1["choice10_mean_margin"] - e_b16["choice10_mean_margin"])

    # 3) Verify Direct Causal Peeled-Cloud Splice on 0%-cut equals exact base model (`0.0` diff!)
    full_K = [torch.arange(M, dtype=torch.long), torch.arange(M, dtype=torch.long)]
    cand_id, _ = ugc.build_raw_peeled_core_fast(toy_core, full_K, dev=torch.device("cpu"), dtype=torch.float32)
    toy_suite = [dict(prompt="Q: 1+1?", target="2", sub="math")]
    base_s, _ = rbs.evaluate_model_on_suites(lambda x: cand_id(x), toy_vocab, dict(s=toy_suite), dev=torch.device("cpu"), bs=2)
    cs = run_direct_peeled_cloud_causal_restoration_check(
        teacher_core=toy_core,
        cand_core=cand_id,
        keep_indices_per_rung=full_K,
        U_stream_per_rung=None,
        vocab_wrapper=toy_vocab,
        pure_reasoning_suite=toy_suite,
        open_book_suite=toy_suite,
        known_encyc_items=pool_8[:2],
        base_reas_acc=base_s["s"]["acc"],
        base_ob_acc=base_s["s"]["acc"],
        base_encyc_free_acc=e_b16["free_recall_acc"],
        dev=torch.device("cpu"),
        bs=2,
    )

    passed = (
        sig == "def find_Rotations(str):"
        and ok_good is True
        and ok_bad is False
        and ok_inf is False
        and batch_margin_diff < 1e-5
        and e_b1["per_item_choice10"] == e_b16["per_item_choice10"]
        and cs["peeled_cloud_reasoning_contribution"] == 0.0
    )
    res = dict(
        mode="verify_two_bars_selftest",
        pass_all=passed,
        mbpp_sig_ok=(sig == "def find_Rotations(str):"),
        mbpp_good_exec=ok_good,
        mbpp_bad_exec=ok_bad,
        mbpp_timeout_caught=(not ok_inf),
        batch_vs_single_margin_diff=batch_margin_diff,
        zero_cut_causal_splice_delta=cs["peeled_cloud_reasoning_contribution"],
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    print(json.dumps(res, indent=2), flush=True)
    assert passed, f"rcore_verify_two_bars self-test failed: {res}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["selftest", "self_test", "verify"], default="selftest")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--map_dir", default="/tmp/gpu_scratch/m1_llm/pw_whole_network_tree_qwen35_2b")
    ap.add_argument("--eval_bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm/rcore_ugr_p4_out")
    ap.add_argument("--last_session_masks", default="/tmp/gpu_scratch/m1_llm/rcore_mesh_core_out/rcore_mesh_core_masks.pt")
    ap.add_argument("--phase1_obs_pt", default="/tmp/gpu_scratch/m1_llm/rcore_phase1_out/rcore_phase1_observables.pt")
    ap.add_argument("--public_bench_cache", default="/tmp/gpu_scratch/m1_llm/rcore_mesh_core_out/public_benchmarks_slice.json")
    ap.add_argument("--local_json_copy", default="")
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()

    if args.mode in ("selftest", "self_test"):
        run_local_self_test()
    else:
        run_two_bar_verification(
            model_path=args.model_path,
            map_dir=args.map_dir,
            eval_bundle_path=args.eval_bundle,
            out_dir=args.out_dir,
            last_session_masks_path=args.last_session_masks,
            phase1_obs_pt=args.phase1_obs_pt,
            public_bench_cache=args.public_bench_cache,
            local_json_copy=args.local_json_copy,
            resume=(not args.no_resume),
        )


if __name__ == "__main__":
    main()
