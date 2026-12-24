#!/usr/bin/env python3
"""One-Shot Fair-Split `100%` Verification & Per-Rung Microscope Audit (`THE CORE` vs. `Qwen3.5-2B`).

ZERO threshold sweeping. ZERO weight repair. ZERO benchmark peeking before Core lock.
Bit-for-bit `0.0` determinism (`TF32=False`, zero random seeds).

Evaluates the locked pure-weight geometric cores from `rcore_mesh_core_masks.pt` in ONE pass:
  Models compared head-to-head at exact matched per-rung counts `M_core(r)`:
    1. `Teacher_Qwen35_2B`            (147,456 switches, untouched; verified at 0%-cut identity first!)
    2. `Unified_Mesh_Core_Raw`        (0 weight edits anywhere — pure peeled skeleton)
    3. `Unified_Mesh_Core_RestOffset` (0 neuron edits + per-rung 1D static `rest_offset`)
    4. `Circuit_Only_Core_Raw`        (isolates Directed Circuit Reuse alone, 0 edits)
    5. `Circuit_Only_Core_RestOffset` (Directed Circuit Reuse + 1D static `rest_offset`)
    6. `Ctrl_WeightNorm_Matched`      (top `M_core_unified(r)` by `||Wg||*||Wu||*||Wd||`)
    7. `Ctrl_Inverted_Offshoots`      (keeps the complement `6,144 - M_core_unified(r)` offshoots, peels Core)

Two verification stages:
  - Stage A: Internal Circuit Stability Check across all 24 rungs (`eval_bundle.pt` read-only thermometer):
      surviving Core switch activation cosine, highway RMS ratio, gate sign match, 0-takeover rate.
  - Stage B: Strict 3-Bucket `100%` Fair-Split Real-Domain & Public Benchmark Evaluation:
      * Bucket 1 (`100%` Bar): Premise-complete thinking (`pure_reasoning`, `scratchpad_math`), clean reading
        (`open_book_facts`), unseen 5-suite syntax/in-context (`eval_bundle.pt` BPB + Top-1 match + KL), plus
        public `GSM8K`, `CRUXEval-O`, `MBPP`, `ARC-Challenge`, `SQuAD v2 Answerable` (when bundle present).
        Runs automatic Per-Rung Microscope Trace on any Teacher-Right / Core-Wrong miss!
      * Bucket 2 (De-Memorization Gains): `open_book_novel`, `open_book_distractor`, `multi_hop_open_book`,
        plus public `SQuAD v2 Unanswerable` refusal.
      * Bucket 3 (Trivia Eviction + Same-Snippet Search Recovery): `closed_book_facts` drop + forgotten
        uncertainty AUROC + identical-BM25-top3 retrieval parity + `multihop_auto`, plus public `TriviaQA`
        (closed vs. same-snippet open) and `HotpotQA`.
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import rcore_stage1_24rung_explorer as s1      # noqa: E402
import rcore_benchmark_and_search as rbs       # noqa: E402
import rcore_whole_model_carver as carver      # noqa: E402


# =============================================================================
# 1. Exact 4-Cell Contingency & 3-Bucket `100%` Accounting Helpers
# =============================================================================
def compute_contingency(teacher_hits: Sequence[float], cand_hits: Sequence[float]) -> Dict:
    """Exact 4-cell paired comparison (`both_right + core_only + teacher_only + both_wrong == N`)."""
    assert len(teacher_hits) == len(cand_hits), f"Length mismatch: {len(teacher_hits)} vs {len(cand_hits)}"
    n = len(teacher_hits)
    both_right = 0
    core_only = 0
    teacher_only = 0
    both_wrong = 0
    for th, ch in zip(teacher_hits, cand_hits):
        t_ok = (float(th) >= 0.5)
        c_ok = (float(ch) >= 0.5)
        if t_ok and c_ok:
            both_right += 1
        elif (not t_ok) and c_ok:
            core_only += 1
        elif t_ok and (not c_ok):
            teacher_only += 1
        else:
            both_wrong += 1
    assert both_right + core_only + teacher_only + both_wrong == n
    n_t_right = both_right + teacher_only
    n_c_right = both_right + core_only
    return dict(
        n=n,
        teacher_right=n_t_right,
        cand_right=n_c_right,
        both_right=both_right,
        core_only_right=core_only,
        teacher_only_right=teacher_only,
        both_wrong=both_wrong,
        teacher_acc=round(n_t_right / float(max(1, n)), 4),
        cand_acc=round(n_c_right / float(max(1, n)), 4),
        parity_on_teacher_right=round(both_right / float(max(1, n_t_right)), 4) if n_t_right > 0 else 1.0,
        net_delta_items=core_only - teacher_only,
        net_delta_acc=round((n_c_right - n_t_right) / float(max(1, n)), 4),
    )


def summarize_3bucket_accounting(
    bucket1_contingencies: Dict[str, Dict],
    bucket2_contingencies: Dict[str, Dict],
    bucket3_contingencies: Dict[str, Dict],
) -> Dict:
    """Transparent 3-Bucket accounting verifying every evaluated item lands in exactly 1 bucket (sum == 100%)."""
    def _agg(d: Dict[str, Dict]) -> Dict:
        n = sum(v["n"] for v in d.values())
        tr = sum(v["teacher_right"] for v in d.values())
        cr = sum(v["cand_right"] for v in d.values())
        br = sum(v["both_right"] for v in d.values())
        co = sum(v["core_only_right"] for v in d.values())
        to = sum(v["teacher_only_right"] for v in d.values())
        bw = sum(v["both_wrong"] for v in d.values())
        assert br + co + to + bw == n
        return dict(
            n=n,
            suites=list(d.keys()),
            teacher_right=tr,
            cand_right=cr,
            both_right=br,
            core_only_right=co,
            teacher_only_right=to,
            both_wrong=bw,
            teacher_acc=round(tr / float(max(1, n)), 4),
            cand_acc=round(cr / float(max(1, n)), 4),
            parity_on_teacher_right=round(br / float(max(1, tr)), 4) if tr > 0 else 1.0,
            net_delta_items=co - to,
            by_suite=d,
        )

    b1 = _agg(bucket1_contingencies)
    b2 = _agg(bucket2_contingencies)
    b3 = _agg(bucket3_contingencies)
    total = b1["n"] + b2["n"] + b3["n"]
    frac_sum = (b1["n"] + b2["n"] + b3["n"]) / float(max(1, total))
    return dict(
        total_items=total,
        accounting_sum_exact=(abs(frac_sum - 1.0) < 1e-12),
        bucket1_thinking_and_clean_reading=b1,
        bucket2_dememorization_purity=b2,
        bucket3_trivia_and_search_recovery=b3,
    )


# =============================================================================
# 2. Stage A — Internal Circuit Stability Check (`Rungs 0..23`, Read-Only)
# =============================================================================
@torch.no_grad()
def run_stageA_internal_stability(
    teacher_core: carver.CarvedReasoningCore,
    cand_core: carver.CarvedReasoningCore,
    keep_indices_per_rung: List[torch.Tensor],
    probe_batches: List[torch.Tensor],
    dev: torch.device,
) -> Dict:
    """Measure live surviving Core switch activation cosine, highway RMS ratio, gate sign match,
    and takeover rate across all rungs (catches RMSNorm drift or neuron takeovers immediately!).
    """
    n_rungs = len(teacher_core.layers)
    h_cos_acc = [0.0] * n_rungs
    h_rms_ratio_acc = [0.0] * n_rungs
    n_tok_acc = 0

    # Per-neuron surviving activation accumulators on CPU
    M_keeps = [int(k.numel()) for k in keep_indices_per_rung]
    dot_a = [torch.zeros(mk, dtype=torch.float64) for mk in M_keeps]
    t_a2 = [torch.zeros(mk, dtype=torch.float64) for mk in M_keeps]
    c_a2 = [torch.zeros(mk, dtype=torch.float64) for mk in M_keeps]
    sign_match = [torch.zeros(mk, dtype=torch.float64) for mk in M_keeps]
    n_act_toks = 0

    for inp in probe_batches:
        inp_d = inp.to(dev)
        _, t_tr = teacher_core.forward_with_trace(inp_d, capture_mlp_acts=True)
        _, c_tr = cand_core.forward_with_trace(inp_d, capture_mlp_acts=True)
        B, T = inp_d.shape
        BT = B * T
        n_tok_acc += BT
        n_act_toks += BT

        for r in range(n_rungs):
            ht = t_tr[r]["h_out"].float().reshape(BT, -1)
            hc = c_tr[r]["h_out"].float().reshape(BT, -1)
            cos_r = F.cosine_similarity(ht, hc, dim=-1).sum().item()
            rms_t = ht.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
            rms_c = hc.pow(2).mean(dim=-1).sqrt()
            h_cos_acc[r] += float(cos_r)
            h_rms_ratio_acc[r] += float((rms_c / rms_t).sum().item())

            mk = M_keeps[r]
            if mk > 0 and t_tr[r]["act"] is not None and c_tr[r]["act"] is not None:
                K = keep_indices_per_rung[r].to(dev)
                at = t_tr[r]["act"].float().reshape(BT, -1).index_select(1, K)
                ac = c_tr[r]["act"].float().reshape(BT, -1)
                gt = (t_tr[r]["g_pre"].float().reshape(BT, -1).index_select(1, K) > 0.0)
                gc_ = (c_tr[r]["g_pre"].float().reshape(BT, -1) > 0.0)

                dot_a[r].add_((at * ac).double().sum(dim=0).cpu())
                t_a2[r].add_(at.pow(2).double().sum(dim=0).cpu())
                c_a2[r].add_(ac.pow(2).double().sum(dim=0).cpu())
                sign_match[r].add_((gt == gc_).double().sum(dim=0).cpu())

        del t_tr, c_tr

    per_rung = []
    tot_takeovers = 0
    tot_kept = 0
    all_cos_meds = []
    all_h_cos = []
    all_rms_r = []

    for r in range(n_rungs):
        hc_m = h_cos_acc[r] / float(max(1, n_tok_acc))
        hr_m = h_rms_ratio_acc[r] / float(max(1, n_tok_acc))
        all_h_cos.append(hc_m)
        all_rms_r.append(hr_m)

        mk = M_keeps[r]
        if mk > 0:
            trms = (t_a2[r] / float(max(1, n_act_toks))).sqrt()
            crms = (c_a2[r] / float(max(1, n_act_toks))).sqrt()
            den = (t_a2[r].sqrt() * c_a2[r].sqrt()).clamp_min(1e-18)
            ncos = (dot_a[r] / den).clamp(-1.0, 1.0)
            # Filter to active surviving neurons (`trms > 1e-4`)
            act_mask = trms > 1e-4
            if act_mask.any():
                ncos_act = ncos[act_mask]
                cos_med = float(ncos_act.median().item())
                cos_p05 = float(torch.quantile(ncos_act, 0.05).item())
                ratio_rms = crms[act_mask] / trms[act_mask].clamp_min(1e-8)
                # Takeover definition: surviving switch changes sign/direction (`cos < 0.5`) OR blows up (`> 2x` RMS)
                takeovers = int(((ncos_act < 0.5) | (ratio_rms > 2.0)).sum().item())
                n_active = int(act_mask.sum().item())
            else:
                cos_med, cos_p05, takeovers, n_active = 1.0, 1.0, 0, 0
            gate_agree = float((sign_match[r].sum().item()) / float(max(1, mk * n_act_toks)))
        else:
            cos_med, cos_p05, takeovers, n_active, gate_agree = 1.0, 1.0, 0, 0, 1.0

        tot_takeovers += takeovers
        tot_kept += n_active
        all_cos_meds.append(cos_med)
        per_rung.append(dict(
            rung=r,
            M_keep=mk,
            highway_cos=round(hc_m, 5),
            highway_rms_ratio=round(hr_m, 4),
            surv_act_cos_med=round(cos_med, 5),
            surv_act_cos_p05=round(cos_p05, 5),
            gate_sign_agree=round(gate_agree, 5),
            takeovers=takeovers,
            active_kept=n_active,
        ))

    return dict(
        n_probe_tokens=n_tok_acc,
        mean_highway_cos=round(float(np.mean(all_h_cos)), 5),
        min_highway_cos=round(float(np.min(all_h_cos)), 5),
        final_rung_highway_cos=round(all_h_cos[-1], 5),
        mean_highway_rms_ratio=round(float(np.mean(all_rms_r)), 4),
        max_highway_rms_dev=round(float(np.max(np.abs(np.array(all_rms_r) - 1.0))), 4),
        mean_surv_act_cos_med=round(float(np.mean(all_cos_meds)), 5),
        min_surv_act_cos_med=round(float(np.min(all_cos_meds)), 5),
        total_takeovers=tot_takeovers,
        total_active_kept=tot_kept,
        takeover_rate=round(tot_takeovers / float(max(1, tot_kept)), 5),
        per_rung=per_rung,
    )


# =============================================================================
# 3. Automatic Per-Rung Microscope Trace on Any Bucket-1 Miss
# =============================================================================
@torch.no_grad()
def trace_bucket1_misses(
    teacher_core: carver.CarvedReasoningCore,
    cand_core: carver.CarvedReasoningCore,
    keep_indices_per_rung: List[torch.Tensor],
    vocab_wrapper: rbs.SubwordFallbackVocab,
    missed_items: List[Dict],
    dev: torch.device,
    max_traces: int = 12,
) -> List[Dict]:
    """Pinpoint the EXACT first rung where a Bucket-1 pure-thinking / reading item diverges from Teacher,
    and identify the highest-impact peeled switches on that rung!
    """
    traces_out: List[Dict] = []
    n_rungs = len(teacher_core.layers)

    for it in missed_items[:max_traces]:
        p_ids = vocab_wrapper.encode(it["prompt"])
        full_ids = vocab_wrapper.encode(it["prompt"] + " " + it["target"])
        p_len = len(p_ids)
        while p_len > 0 and full_ids[:p_len] != p_ids[:p_len]:
            p_len -= 1
        tgt_ids = full_ids[p_len:]
        if not tgt_ids:
            tgt_ids = vocab_wrapper.encode(" " + it["target"])
            full_ids = p_ids + tgt_ids
            p_len = len(p_ids)

        inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
        t_logits, t_tr = teacher_core.forward_with_trace(inp, capture_mlp_acts=True)
        c_logits, c_tr = cand_core.forward_with_trace(inp, capture_mlp_acts=False)

        # Find the first mismatched target token position
        pos_start = p_len - 1
        miss_k = 0
        t_pred_id = int(tgt_ids[0])
        c_pred_id = int(c_logits[0, pos_start].argmax(dim=-1).item())
        for k, tid in enumerate(tgt_ids):
            pos = pos_start + k
            tp = int(t_logits[0, pos].argmax(dim=-1).item())
            cp = int(c_logits[0, pos].argmax(dim=-1).item())
            if tp == int(tid) and cp != int(tid):
                miss_k = k
                t_pred_id = tp
                c_pred_id = cp
                break

        pos = pos_start + miss_k
        # Per-rung highway cosine + logit-lens margin (`logit[t_pred] - logit[c_pred]`)
        rung_h_cos = []
        rung_margin_t = []
        rung_margin_c = []
        rung_margin_drop = []
        first_div_rung = n_rungs - 1
        found_div = False

        for r in range(n_rungs):
            ht = t_tr[r]["h_out"][0, pos].float()
            hc = c_tr[r]["h_out"][0, pos].float()
            hcos = float(F.cosine_similarity(ht.unsqueeze(0), hc.unsqueeze(0)).item())
            lt = teacher_core.project_to_logits(t_tr[r]["h_out"][0:1, pos:pos + 1]).float()[0, 0]
            lc_ = cand_core.project_to_logits(c_tr[r]["h_out"][0:1, pos:pos + 1]).float()[0, 0]
            mt = float((lt[t_pred_id] - lt[c_pred_id]).item())
            mc = float((lc_[t_pred_id] - lc_[c_pred_id]).item())
            mdrop = mt - mc
            rung_h_cos.append(round(hcos, 4))
            rung_margin_t.append(round(mt, 3))
            rung_margin_c.append(round(mc, 3))
            rung_margin_drop.append(round(mdrop, 3))
            if (not found_div) and (hcos < 0.95 or mdrop > 1.0):
                first_div_rung = r
                found_div = True

        # Find the biggest single-rung jump in margin_drop (`peak_drop_rung`)
        deltas = [rung_margin_drop[0]] + [rung_margin_drop[r] - rung_margin_drop[r - 1] for r in range(1, n_rungs)]
        peak_drop_rung = int(np.argmax(deltas))

        # Inspect top-5 peeled switches on `peak_drop_rung` by Teacher activation energy at `pos`
        top_peeled = []
        if t_tr[peak_drop_rung]["act"] is not None:
            t_act_r = t_tr[peak_drop_rung]["act"][0, pos].float()  # (M,)
            M_r = t_act_r.numel()
            Wd_r = teacher_core.layers[peak_drop_rung].mlp.down_proj.weight.detach().float()  # (d, M)
            peel_mask = torch.ones(M_r, dtype=torch.bool, device=dev)
            K_r = keep_indices_per_rung[peak_drop_rung].to(dev)
            if K_r.numel() > 0:
                peel_mask[K_r] = False
            peel_ids = torch.nonzero(peel_mask, as_tuple=False).squeeze(1)
            if peel_ids.numel() > 0:
                # Contribution norm `|a_j| * ||Wd[:, j]||_2` of each peeled switch at the missed token!
                contrib = t_act_r[peel_ids].abs() * Wd_r[:, peel_ids].norm(dim=0)
                k_show = min(5, int(peel_ids.numel()))
                vals, loc = torch.topk(contrib, k=k_show, largest=True)
                for v, li in zip(vals.tolist(), loc.tolist()):
                    nid = int(peel_ids[li].item())
                    top_peeled.append(dict(neuron=nid, write_norm=round(v, 4), act=round(float(t_act_r[nid].item()), 4)))

        traces_out.append(dict(
            sub=it.get("sub", it.get("suite", "")),
            question=it.get("question", it["prompt"][-90:])[:120],
            target=it["target"],
            teacher_pred=vocab_wrapper.decode([t_pred_id]),
            cand_pred=vocab_wrapper.decode([c_pred_id]),
            first_div_rung=first_div_rung,
            peak_drop_rung=peak_drop_rung,
            peak_margin_drop_delta=round(float(deltas[peak_drop_rung]), 3),
            final_margin_teacher=rung_margin_t[-1],
            final_margin_cand=rung_margin_c[-1],
            rung_h_cos=rung_h_cos,
            rung_margin_drop=rung_margin_drop,
            top_peeled_on_peak_rung=top_peeled,
        ))
        del t_tr, c_tr

    return traces_out


# =============================================================================
# 4. Five-Suite Exact Unseen Token Equivalence (BPB + Top-1 Match + KL vs. Teacher)
# =============================================================================
@torch.no_grad()
def evaluate_five_suite_equivalence(
    teacher_fwd_fn,
    cand_fwd_fn,
    orig_tok,
    eval_bundle_path: str,
    dev: torch.device,
    n_seq_per_suite: int = 8,
    teacher_cache: Optional[Dict] = None,
) -> Tuple[Dict, Dict]:
    """Apples-to-apples BPB, word-for-word Top-1 match vs. Teacher, and exact KL(Teacher || Cand)
    across all 5 held-out Milestone-1 suites (`prose / code / math / foreign_struct / weird_stress`).
    """
    eb = torch.load(eval_bundle_path, map_location="cpu", weights_only=False)
    suites_dict = eb["test_suites"]
    suite_keys = ("prose", "code", "math", "foreign_struct", "weird_stress")
    if teacher_cache is None:
        teacher_cache = {}

    out: Dict[str, Dict] = {}
    for sk in suite_keys:
        raw_ids = suites_dict[sk][:n_seq_per_suite]  # (B, T)
        tot_nats = 0.0
        tot_bytes = 0
        tot_kl = 0.0
        tot_top1 = 0
        tot_toks = 0

        for bi in range(raw_ids.shape[0]):
            seq_ids = raw_ids[bi].tolist()
            n_bytes = max(1, len(orig_tok.decode(seq_ids[1:]).encode("utf-8")))
            inp = torch.tensor([seq_ids], dtype=torch.long, device=dev)
            tgt = inp[0, 1:]

            ckey = (sk, bi)
            if ckey not in teacher_cache:
                lt = teacher_fwd_fn(inp)[0, :-1, :].float()
                logp_t = F.log_softmax(lt, dim=-1)
                top1_t = lt.argmax(dim=-1).cpu()
                teacher_cache[ckey] = dict(logp_t=logp_t.to(dtype=torch.float16).cpu(), top1_t=top1_t)

            if cand_fwd_fn is None:
                # Teacher self-eval
                logp_c = teacher_cache[ckey]["logp_t"].to(device=dev, dtype=torch.float32)
                top1_c = teacher_cache[ckey]["top1_t"].to(dev)
                kl_sum = 0.0
            else:
                lc_ = cand_fwd_fn(inp)[0, :-1, :].float()
                logp_c = F.log_softmax(lc_, dim=-1)
                top1_c = lc_.argmax(dim=-1)
                logp_t = teacher_cache[ckey]["logp_t"].to(device=dev, dtype=torch.float32)
                p_t = logp_t.exp()
                kl_sum = float((p_t * (logp_t - logp_c)).sum().clamp_min(0.0).item())

            nats = float(F.nll_loss(logp_c, tgt, reduction="sum").item())
            tot_nats += nats
            tot_bytes += n_bytes
            tot_kl += kl_sum
            tot_top1 += int((top1_c == teacher_cache[ckey]["top1_t"].to(dev)).sum().item())
            tot_toks += int(tgt.numel())

        out[sk] = dict(
            bpb=round((tot_nats / math.log(2.0)) / float(max(1, tot_bytes)), 4),
            top1_match=round(tot_top1 / float(max(1, tot_toks)), 4),
            mean_kl=round(tot_kl / float(max(1, tot_toks)), 5),
        )

    out["all4_mean"] = dict(
        bpb=round(float(np.mean([out[k]["bpb"] for k in ("prose", "code", "math", "foreign_struct")])), 4),
        top1_match=round(float(np.mean([out[k]["top1_match"] for k in ("prose", "code", "math", "foreign_struct")])), 4),
        mean_kl=round(float(np.mean([out[k]["mean_kl"] for k in ("prose", "code", "math", "foreign_struct")])), 5),
    )
    out["all5_mean"] = dict(
        bpb=round(float(np.mean([out[k]["bpb"] for k in suite_keys])), 4),
        top1_match=round(float(np.mean([out[k]["top1_match"] for k in suite_keys])), 4),
        mean_kl=round(float(np.mean([out[k]["mean_kl"] for k in suite_keys])), 5),
    )
    return out, teacher_cache


# =============================================================================
# 5. Optional Public Benchmark Loader & Evaluators (GSM8K, CRUXEval, MBPP, ARC, SQuADv2, HotpotQA, TriviaQA)
# =============================================================================
def _hf_rows_fetch(dataset: str, config: str, split: str, length: int = 40, offset: int = 0) -> Optional[List[Dict]]:
    """Fetch deterministic public rows from HuggingFace Datasets Server JSON API (zero extra deps)."""
    params = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, offset=offset, length=length))
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "cale-mesh-core-eval/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [r["row"] for r in data.get("rows", [])]
    except Exception:
        return None


def load_or_fetch_public_benchmarks(cache_path: str, n_per_suite: int = 32) -> Dict:
    """Load cached real public benchmark slices (or fetch deterministically once if online)."""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)

    out: Dict[str, List[Dict]] = {}
    specs = [
        ("gsm8k", "openai/gsm8k", "main", "test", n_per_suite),
        ("cruxeval", "cruxeval-org/cruxeval", "default", "test", n_per_suite),
        ("mbpp", "google-research-datasets/mbpp", "sanitized", "test", n_per_suite),
        ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test", n_per_suite),
        ("squad_v2", "rajpurkar/squad_v2", "squad_v2", "validation", n_per_suite * 2),
        ("hotpotqa", "hotpotqa/hotpot_qa", "distractor", "validation", n_per_suite),
        ("triviaqa", "mandarjoshi/trivia_qa", "rc.nocontext", "validation", n_per_suite),
    ]
    for name, ds, cfg, split, n in specs:
        rows = _hf_rows_fetch(ds, cfg, split, length=n)
        if rows:
            out[name] = rows

    if out and cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path + ".tmp", "w") as f:
            json.dump(out, f)
        os.replace(cache_path + ".tmp", cache_path)
    return out


def _norm_ans(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\.\-\s]", " ", s)
    return " ".join(s.split())


@torch.no_grad()
def evaluate_public_benchmarks(
    forward_logits_fn,
    vocab_wrapper: rbs.SubwordFallbackVocab,
    pub: Dict,
    dev: torch.device,
) -> Dict[str, List[float]]:
    """Evaluate real public benchmarks cleanly into per-item binary hit lists (0.0 / 1.0)."""
    hits: Dict[str, List[float]] = {}
    if not pub:
        return hits

    # 1) ARC-Challenge (Bucket 1: multiple-choice log-likelihood per option!)
    if "arc_challenge" in pub:
        arc_h = []
        for row in pub["arc_challenge"]:
            q = row["question"]
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ans_key = str(row["answerKey"]).strip()
            prompt = f"Question: {q}\nAnswer:"
            p_ids = vocab_wrapper.encode(prompt)
            scores = []
            for ch_txt in texts:
                full = vocab_wrapper.encode(prompt + " " + ch_txt)
                p_len = len(p_ids)
                while p_len > 0 and full[:p_len] != p_ids[:p_len]:
                    p_len -= 1
                tgt = full[p_len:]
                if not tgt:
                    scores.append(-1e9)
                    continue
                inp = torch.tensor([full], dtype=torch.long, device=dev)
                lg = forward_logits_fn(inp)[0, p_len - 1:p_len - 1 + len(tgt), :].float()
                lp = F.log_softmax(lg, dim=-1)
                nll = sum(-lp[k, int(tgt[k])].item() for k in range(len(tgt)))
                scores.append(-nll / float(len(tgt)))
            pred_label = str(labels[int(np.argmax(scores))]).strip()
            arc_h.append(1.0 if pred_label == ans_key else 0.0)
        hits["pub_arc_challenge"] = arc_h

    # 2) GSM8K (Bucket 1: concise step-by-step greedy generation + final numeric extraction)
    if "gsm8k" in pub:
        prefix = (
            "Solve the math problem step by step and end with '#### <number>'.\n\n"
            "Question: Sam has 3 boxes with 4 apples each and buys 5 more. How many apples does Sam have?\n"
            "Solution: 3 * 4 = 12. 12 + 5 = 17. #### 17\n\n"
        )
        prompts = [prefix + f"Question: {r['question']}\nSolution:" for r in pub["gsm8k"]]
        gens = rbs.greedy_generate_short(forward_logits_fn, vocab_wrapper, prompts, dev=dev, max_new_tokens=96, stop_str="\n\n", bs=8)
        gsm_h = []
        for g, r in zip(gens, pub["gsm8k"]):
            m_gold = re.search(r"####\s*([-0-9,\.]+)", str(r["answer"]))
            gold = m_gold.group(1).replace(",", "").strip() if m_gold else ""
            m_pred = re.search(r"####\s*([-0-9,\.]+)", g)
            if m_pred:
                pred = m_pred.group(1).replace(",", "").strip()
            else:
                nums = re.findall(r"-?[0-9][0-9,\.]*", g)
                pred = nums[-1].replace(",", "").strip() if nums else ""
            try:
                ok = 1.0 if (gold and pred and abs(float(gold) - float(pred)) < 1e-4) else 0.0
            except Exception:
                ok = 1.0 if (gold and pred == gold) else 0.0
            gsm_h.append(ok)
        hits["pub_gsm8k"] = gsm_h

    # 3) CRUXEval-O (Bucket 1: exact Python output prediction)
    if "cruxeval" in pub:
        prefix = (
            "Read the Python function and predict the exact return value of the call.\n\n"
            "```python\ndef f(x):\n    return x * 2 + 1\n```\n"
            "Call: f(4)\nOutput: 9\n\n"
        )
        prompts = [
            prefix + f"```python\n{r['code']}\n```\nCall: f({r['input']})\nOutput:"
            for r in pub["cruxeval"]
        ]
        gens = rbs.greedy_generate_short(forward_logits_fn, vocab_wrapper, prompts, dev=dev, max_new_tokens=24, stop_str="\n", bs=8)
        cx_h = []
        for g, r in zip(gens, pub["cruxeval"]):
            gold = str(r["output"]).strip()
            pred = g.strip()
            ok = 1.0 if (pred == gold or pred.strip("'\"") == gold.strip("'\"")) else 0.0
            cx_h.append(ok)
        hits["pub_cruxeval_o"] = cx_h

    # 4) SQuAD v2 (Split cleanly into Bucket 1 Answerable vs. Bucket 2 Unanswerable Refusal!)
    if "squad_v2" in pub:
        sq_prefix = (
            "Answer the question using ONLY the Passage. If the Passage does not contain the answer, reply 'Unanswerable'.\n\n"
            "Passage: The Eiffel Tower stands in Paris, France.\n"
            "Question: Where is the Eiffel Tower?\nAnswer: Paris, France\n\n"
            "Passage: The Eiffel Tower stands in Paris, France.\n"
            "Question: How many elevators does the Eiffel Tower have?\nAnswer: Unanswerable\n\n"
        )
        ans_prompts, ans_golds = [], []
        unans_prompts = []
        for r in pub["squad_v2"]:
            ctx = str(r["context"])[:900]
            q = str(r["question"])
            p = sq_prefix + f"Passage: {ctx}\nQuestion: {q}\nAnswer:"
            texts = r.get("answers", {}).get("text", [])
            if texts:
                ans_prompts.append(p)
                ans_golds.append([_norm_ans(t) for t in texts])
            else:
                unans_prompts.append(p)
        if ans_prompts:
            ag = rbs.greedy_generate_short(forward_logits_fn, vocab_wrapper, ans_prompts, dev=dev, max_new_tokens=16, stop_str="\n", bs=8)
            hits["pub_squad_v2_answerable"] = [
                1.0 if (_norm_ans(p) and "unanswerable" not in _norm_ans(p) and any((g and (g in _norm_ans(p) or _norm_ans(p) in g)) for g in golds)) else 0.0
                for p, golds in zip(ag, ans_golds)
            ]
        if unans_prompts:
            ug = rbs.greedy_generate_short(forward_logits_fn, vocab_wrapper, unans_prompts, dev=dev, max_new_tokens=12, stop_str="\n", bs=8)
            hits["pub_squad_v2_unanswerable"] = [
                1.0 if ("unanswerable" in _norm_ans(p) or "not" in _norm_ans(p) or "unknown" in _norm_ans(p)) else 0.0
                for p in ug
            ]

    # 5) HotpotQA (Bucket 3: same-snippet 2-hop open-book reading using supporting context paragraphs)
    if "hotpotqa" in pub:
        hp_prefix = (
            "Read the Context paragraphs and reply with ONLY the short answer.\n\n"
            "Context: [Doc 1] Alice directs Project Nova. [Doc 2] Project Nova is based in Oslo.\n"
            "Question: Where is the project directed by Alice based?\nAnswer: Oslo\n\n"
        )
        hp_prompts, hp_golds = [], []
        for r in pub["hotpotqa"]:
            ctx_obj = r.get("context", {})
            titles = ctx_obj.get("title", [])
            sents = ctx_obj.get("sentences", [])
            sf_titles = set(r.get("supporting_facts", {}).get("title", []))
            # Include supporting paragraphs + 1 distractor paragraph (identical snippet for Teacher & Core!)
            chosen = []
            for t, s_list in zip(titles, sents):
                if t in sf_titles:
                    chosen.append(f"[{t}] " + " ".join(s_list))
            for t, s_list in zip(titles, sents):
                if t not in sf_titles and len(chosen) < 3:
                    chosen.append(f"[{t}] " + " ".join(s_list))
            ctx_str = " ".join(chosen)[:1000]
            hp_prompts.append(hp_prefix + f"Context: {ctx_str}\nQuestion: {r['question']}\nAnswer:")
            hp_golds.append(_norm_ans(str(r["answer"])))
        hg = rbs.greedy_generate_short(forward_logits_fn, vocab_wrapper, hp_prompts, dev=dev, max_new_tokens=16, stop_str="\n", bs=8)
        hits["pub_hotpotqa_open"] = [
            1.0 if (g and (g in _norm_ans(p) or (_norm_ans(p) and _norm_ans(p) in g))) else 0.0
            for p, g in zip(hg, hp_golds)
        ]

    # 6) TriviaQA (Bucket 3: closed-book drop!)
    if "triviaqa" in pub:
        tq_prefix = (
            "Answer each trivia question with ONLY the short answer.\n\n"
            "Question: What is the capital of France?\nAnswer: Paris\n\n"
        )
        tq_prompts, tq_golds = [], []
        for r in pub["triviaqa"]:
            tq_prompts.append(tq_prefix + f"Question: {r['question']}\nAnswer:")
            ans = r.get("answer", {})
            aliases = list(ans.get("normalized_aliases", [])) + [ans.get("normalized_value", ""), ans.get("value", "")]
            tq_golds.append([_norm_ans(a) for a in aliases if a])
        tg = rbs.greedy_generate_short(forward_logits_fn, vocab_wrapper, tq_prompts, dev=dev, max_new_tokens=14, stop_str="\n", bs=8)
        hits["pub_triviaqa_closed"] = [
            1.0 if any((g and (g in _norm_ans(p) or (_norm_ans(p) and _norm_ans(p) in g))) for g in golds) else 0.0
            for p, golds in zip(tg, tq_golds)
        ]

    return hits


# =============================================================================
# 6. Full One-Shot Verification Runner (`--mode full_verify`)
# =============================================================================
@torch.no_grad()
def run_full_verification(
    model_path: str,
    masks_path: str,
    eval_bundle_path: str,
    out_dir: str,
    public_bench_cache: str = "",
    skip_public_fetch: bool = False,
    arm_set: str = "v1",
) -> Dict:
    import llm_common as lc

    s1.set_exact_determinism()
    t_all = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = s1.safe_best_dtype(dev)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev)
    print(f"[One-Shot 100% Core Verification ({arm_set})] dev={dev} ({gpu_name}) dtype={dtype}", flush=True)

    # 1) Load locked pure-weight geometric masks (created BEFORE touching any benchmark!)
    masks = torch.load(masks_path, map_location="cpu", weights_only=False)
    unified_K: List[torch.Tensor] = masks["unified_keep_idx"]
    circuit_K: List[torch.Tensor] = masks["circuit_keep_idx"]
    unified_RO: List[torch.Tensor] = masks["unified_rest_offsets"]
    circuit_RO: List[torch.Tensor] = masks["circuit_rest_offsets"]
    n_rungs = len(unified_K)

    # 2) Load frozen Qwen3.5-2B backbone + build exact 0%-cut Teacher CarvedReasoningCore
    text_model, lm_head, tok, cfg = lc.load_qwen35_text_backbone(model_path, dtype=dtype, dev=str(dev))
    M = int(cfg.intermediate_size)
    full_K = [torch.arange(M, dtype=torch.long) for _ in range(n_rungs)]

    teacher_core, teacher_meta = carver.build_zero_repair_peeled_core(
        text_model, lm_head, full_K, rest_offsets_per_rung=None, dev=dev, dtype=dtype
    )

    # Verify exact 0%-cut identity parity vs. HF Qwen3.5-2B BEFORE evaluating any peeled model!
    id_prompts = [
        "Question: What is the capital city of France?\nAnswer:",
        "Problem: Compute (17 + 25) * 3.\nAnswer:",
    ]
    id_ids = [tok.encode(p, add_special_tokens=False) for p in id_prompts]
    ml = max(len(x) for x in id_ids)
    pad_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
    id_inp = torch.full((len(id_ids), ml), pad_id, dtype=torch.long, device=dev)
    for i, x in enumerate(id_ids):
        id_inp[i, :len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
    lg_hf = lm_head(text_model(input_ids=id_inp, use_cache=False).last_hidden_state).float()
    lg_tc = teacher_core(id_inp).float()
    id_max_diff = float((lg_hf - lg_tc).abs().max().item())
    id_mean_diff = float((lg_hf - lg_tc).abs().mean().item())
    id_top1 = sum(int((lg_hf[i, :len(x)].argmax(-1) == lg_tc[i, :len(x)].argmax(-1)).sum().item()) for i, x in enumerate(id_ids)) / float(sum(len(x) for x in id_ids))
    id_gate = dict(max_logit_diff=round(id_max_diff, 5), mean_logit_diff=round(id_mean_diff, 6), top1_agreement=round(id_top1, 4))
    print(f"  [0%-Cut Zero-Repair Identity Gate] {id_gate}", flush=True)
    assert id_top1 >= 0.999 and id_mean_diff < 0.05, f"Identity gate failed: {id_gate}"

    # Build matched-count controls (`Ctrl_WeightNorm_Matched` and `Ctrl_Inverted_Offshoots`)
    ctrl_wnorm_K: List[torch.Tensor] = []
    ctrl_inv_K: List[torch.Tensor] = []
    for r in range(n_rungs):
        blk = text_model.layers[r]
        wg_n = blk.mlp.gate_proj.weight.detach().float().norm(dim=1).cpu()
        wu_n = blk.mlp.up_proj.weight.detach().float().norm(dim=1).cpu()
        wd_n = blk.mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
        wn_score = wg_n * wu_n * wd_n
        mk = int(unified_K[r].numel())
        ord_w = torch.argsort(wn_score.double(), descending=True, stable=True)
        ctrl_wnorm_K.append(torch.sort(ord_w[:mk])[0].long())

        # Exact complement offshoots (`6,144 - M_core(r)` lowest-flow switches!)
        keep_mask = torch.zeros(M, dtype=torch.bool)
        keep_mask[unified_K[r]] = True
        inv_idx = torch.nonzero(~keep_mask, as_tuple=False).squeeze(1).long()
        ctrl_inv_K.append(inv_idx)

    # Prepare Stage-A probe batches from eval_bundle.pt (4 sequences x 5 suites = 20 real sequences)
    eb = torch.load(eval_bundle_path, map_location="cpu", weights_only=False)
    probe_batches = [eb["test_suites"][sk][:4].long() for sk in ("prose", "code", "math", "foreign_struct", "weird_stress")]
    del eb

    # Build 872-item suites + 1,024-doc BM25 search index + optional real public benchmarks
    bench = rbs.build_oblivion_benchmark_suites()
    search_index = rbs.LocalHybridSearchIndex(bench["corpus_docs"])
    full_vocab = rbs.SubwordFallbackVocab(tok, kept_orig_ids=None)

    pub_bench = {} if skip_public_fetch else load_or_fetch_public_benchmarks(public_bench_cache, n_per_suite=32)
    print(f"  Public benchmarks loaded: { {k: len(v) for k, v in pub_bench.items()} }", flush=True)

    # Precompute identical BM25 top-3 retrieval prompts for Bucket 3 same-snippet search parity!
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

    # Helper to grade scratchpad math per-item binary hits cleanly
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
        return sp_hits, dict(n=len(sp_items), acc=round(float(np.mean(sp_hits)), 4), valid_expr_rate=round(valid_syn / float(len(sp_items)), 4))

    # --- Evaluate Teacher FIRST ---
    t_te = time.perf_counter()
    t_fwd = lambda inp: teacher_core(inp)
    t_sum, t_per = rbs.evaluate_model_on_suites(t_fwd, full_vocab, eval_suites, dev=dev, bs=16)
    teacher_known_mask = [a >= 0.5 for a in t_per["closed_book_facts"]["acc"]]
    t_sum, t_per = rbs.evaluate_model_on_suites(t_fwd, full_vocab, eval_suites, dev=dev, teacher_known_mask=teacher_known_mask, bs=16)
    t_sp_hits, t_sp_sum = _grade_scratchpad(t_fwd)
    t_5suite, teacher_5cache = evaluate_five_suite_equivalence(t_fwd, None, tok, eval_bundle_path, dev=dev, n_seq_per_suite=8)
    t_pub_hits = evaluate_public_benchmarks(t_fwd, full_vocab, pub_bench, dev=dev)

    print(
        f"  [Teacher Qwen3.5-2B ({time.perf_counter()-t_te:.1f}s)] "
        f"Reas={t_sum['pure_reasoning']['acc']:.3f} {t_sum['pure_reasoning']['by_sub']} | "
        f"Scratch={t_sp_sum['acc']:.3f} | OB={t_sum['open_book_facts']['acc']:.3f} | "
        f"Nov={t_sum['open_book_novel']['acc']:.3f} Dist3={t_sum['open_book_distractor']['acc']:.3f} MH={t_sum['multi_hop_open_book']['acc']:.3f} | "
        f"CB={t_sum['closed_book_facts']['acc']:.3f} (known={sum(teacher_known_mask)}/160) -> SearchTop3={t_sum['search_ret_top3']['acc']:.3f} | "
        f"BPB4={t_5suite['all4_mean']['bpb']:.3f}",
        flush=True,
    )
    if t_pub_hits:
        print(f"    Teacher Public: { {k: round(float(np.mean(v)), 4) for k, v in t_pub_hits.items()} }", flush=True)

    # --- Select Arm Set (`v1` original frequency-weighted vs. `v2` microscope-cured scale-free directional!) ---
    if arm_set == "v5":
        v5A_K: List[torch.Tensor] = masks["v5A_keep_idx"]
        v5B_K: List[torch.Tensor] = masks["v5B_keep_idx"]
        v5C_K: List[torch.Tensor] = masks["v5C_keep_idx"]
        v5D_K: List[torch.Tensor] = masks["v5D_keep_idx"]
        crests: List[torch.Tensor] = masks["per_rung_exit_crest"]
        ctrl_inv_v5C: List[torch.Tensor] = []
        for r in range(n_rungs):
            # Exact per-rung count-matched inverted control for v5C: peels LOWEST-crest (broadest internal) switches!
            mk = int(v5C_K[r].numel())
            ord_c = torch.argsort(crests[r].double(), descending=True, stable=True)
            ctrl_inv_v5C.append(torch.sort(ord_c[:mk])[0].long())

        arm_specs = [
            ("v5A_Tree_ExitLean", v5A_K, None, True),
            ("v5B_All4_Strict", v5B_K, None, True),
            ("v5C_NoTopTree_ExitLean", v5C_K, None, True),
            ("v5D_OffCanyon_ExitLean", v5D_K, None, True),
            ("Ctrl_Inverted_LowestCrest_v5C", ctrl_inv_v5C, None, False),
        ]
        out_json = os.path.join(out_dir, "rcore_verify_core_100pct_v5.json")
    elif arm_set == "v4":
        v4A_K: List[torch.Tensor] = masks["v4A_keep_idx"]
        v4B_K: List[torch.Tensor] = masks["v4B_keep_idx"]
        v4C_K: List[torch.Tensor] = masks["v4C_keep_idx"]
        v4D_K: List[torch.Tensor] = masks["v4D_keep_idx"]
        v4E_K: List[torch.Tensor] = masks["v4E_keep_idx"]
        tree_e: List[torch.Tensor] = masks["per_rung_tree_edge"]
        ctrl_inv_v4B: List[torch.Tensor] = []
        for r in range(n_rungs):
            # Exact per-rung count-matched inverted control for v4B: peels the HIGHEST downstream tree-reuse switches!
            mk = int(v4B_K[r].numel())
            ord_t = torch.argsort(tree_e[r].double(), descending=False, stable=True)  # keeps LOWEST tree reuse, peels HIGHEST!
            ctrl_inv_v4B.append(torch.sort(ord_t[:mk])[0].long())

        arm_specs = [
            ("v4A_ZeroTree_Bonf", v4A_K, None, True),
            ("v4B_ZeroTree_Null", v4B_K, None, True),
            ("v4C_ZeroTree_AllRare", v4C_K, None, True),
            ("v4D_NoAdjTree_Bonf_KeepR23", v4D_K, None, True),
            ("v4E_OffCanyon_KeepR23", v4E_K, None, True),
            ("Ctrl_Inverted_HighTree_v4B", ctrl_inv_v4B, None, False),
        ]
        out_json = os.path.join(out_dir, "rcore_verify_core_100pct_v4.json")
    elif arm_set == "v3":
        v3A_K: List[torch.Tensor] = masks["v3A_keep_idx"]
        v3B_K: List[torch.Tensor] = masks["v3B_keep_idx"]
        v3C_K: List[torch.Tensor] = masks["v3C_keep_idx"]
        v3D_K: List[torch.Tensor] = masks["v3D_keep_idx"]
        crests: List[torch.Tensor] = masks["per_rung_exit_crest"]
        ctrl_inv_v3B: List[torch.Tensor] = []
        for r in range(n_rungs):
            # Exact per-rung count-matched inverted control for v3B: peels the LOWEST-crest (broadest internal) switches!
            mk = int(v3B_K[r].numel())
            ord_c = torch.argsort(crests[r].double(), descending=True, stable=True)  # keeps HIGHEST crest, peels LOWEST crest!
            ctrl_inv_v3B.append(torch.sort(ord_c[:mk])[0].long())

        arm_specs = [
            ("v3A_StrictDeadEnd_Bonf", v3A_K, None, True),
            ("v3B_WordSpike_OffCanyon", v3B_K, None, True),
            ("v3C_WordSpike_ExitLean", v3C_K, None, True),
            ("v3D_AllWordSpikes_NonHub", v3D_K, None, True),
            ("Ctrl_Inverted_LowestCrest_v3B", ctrl_inv_v3B, None, False),
        ]
        out_json = os.path.join(out_dir, "rcore_verify_core_100pct_v3.json")
    elif arm_set == "v2":
        sf_sh_K: List[torch.Tensor] = masks["sf_shannon_keep_idx"]
        sf_pr_K: List[torch.Tensor] = masks["sf_pr_keep_idx"]
        sf_pu_K: List[torch.Tensor] = masks["sf_parent_union_keep_idx"]
        sf_flows: List[torch.Tensor] = masks["per_rung_flow_v2_sf"]
        ctrl_wn_v2: List[torch.Tensor] = []
        ctrl_inv_v2: List[torch.Tensor] = []
        for r in range(n_rungs):
            blk = text_model.layers[r]
            wn = (
                blk.mlp.gate_proj.weight.detach().float().norm(dim=1).cpu()
                * blk.mlp.up_proj.weight.detach().float().norm(dim=1).cpu()
                * blk.mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
            )
            mk = int(sf_pr_K[r].numel())
            ctrl_wn_v2.append(torch.sort(torch.argsort(wn.double(), descending=True, stable=True)[:mk])[0].long())
            # Exact size-matched inverted control: keeps LOWEST mk scale-free directional switches!
            ctrl_inv_v2.append(torch.sort(torch.argsort(sf_flows[r].double(), descending=False, stable=True)[:mk])[0].long())

        arm_specs = [
            ("ScaleFree_DirCore_Shannon", sf_sh_K, None, True),
            ("ScaleFree_DirCore_PR", sf_pr_K, None, True),
            ("ScaleFree_ParentUnion_PR", sf_pu_K, None, True),
            ("Ctrl_WeightNorm_Matched_v2", ctrl_wn_v2, None, False),
            ("Ctrl_Inverted_Matched_v2", ctrl_inv_v2, None, False),
        ]
        out_json = os.path.join(out_dir, "rcore_verify_core_100pct_v2.json")
    else:
        arm_specs = [
            ("Unified_Mesh_Core_Raw", unified_K, None, True),
            ("Unified_Mesh_Core_RestOffset", unified_K, unified_RO, True),
            ("Circuit_Only_Core_Raw", circuit_K, None, True),
            ("Circuit_Only_Core_RestOffset", circuit_K, circuit_RO, True),
            ("Ctrl_WeightNorm_Matched", ctrl_wnorm_K, None, False),
            ("Ctrl_Inverted_Offshoots", ctrl_inv_K, None, False),
        ]
        out_json = os.path.join(out_dir, "rcore_verify_core_100pct.json")

    arms_out: Dict[str, Dict] = {}

    for arm_name, K_list, RO_list, run_microscope in arm_specs:
        ta = time.perf_counter()
        cand_core, cand_meta = carver.build_zero_repair_peeled_core(
            text_model, lm_head, K_list, rest_offsets_per_rung=RO_list, dev=dev, dtype=dtype
        )
        c_fwd = lambda inp: cand_core(inp)

        # Stage A: Internal circuit stability check
        stageA = run_stageA_internal_stability(teacher_core, cand_core, K_list, probe_batches, dev=dev)

        # Stage B: Suites + Scratchpad + 5-suite equivalence + Public benchmarks
        c_sum, c_per = rbs.evaluate_model_on_suites(c_fwd, full_vocab, eval_suites, dev=dev, teacher_known_mask=teacher_known_mask, bs=16)
        c_sp_hits, c_sp_sum = _grade_scratchpad(c_fwd)
        c_5suite, _ = evaluate_five_suite_equivalence(t_fwd, c_fwd, tok, eval_bundle_path, dev=dev, n_seq_per_suite=8, teacher_cache=teacher_5cache)
        c_pub_hits = evaluate_public_benchmarks(c_fwd, full_vocab, pub_bench, dev=dev)

        # Build exact 3-Bucket `100%` Fair-Split Accounting!
        b1_cont = dict(
            pure_reasoning=compute_contingency(t_per["pure_reasoning"]["acc"], c_per["pure_reasoning"]["acc"]),
            scratchpad_math=compute_contingency(t_sp_hits, c_sp_hits),
            open_book_facts=compute_contingency(t_per["open_book_facts"]["acc"], c_per["open_book_facts"]["acc"]),
        )
        b2_cont = dict(
            open_book_novel=compute_contingency(t_per["open_book_novel"]["acc"], c_per["open_book_novel"]["acc"]),
            open_book_distractor=compute_contingency(t_per["open_book_distractor"]["acc"], c_per["open_book_distractor"]["acc"]),
            multi_hop_open_book=compute_contingency(t_per["multi_hop_open_book"]["acc"], c_per["multi_hop_open_book"]["acc"]),
        )
        b3_cont = dict(
            closed_book_facts=compute_contingency(t_per["closed_book_facts"]["acc"], c_per["closed_book_facts"]["acc"]),
            search_ret_top3=compute_contingency(t_per["search_ret_top3"]["acc"], c_per["search_ret_top3"]["acc"]),
        )

        # Add public benchmarks cleanly into their exact buckets
        for pk in ("pub_gsm8k", "pub_cruxeval_o", "pub_arc_challenge", "pub_squad_v2_answerable"):
            if pk in t_pub_hits and pk in c_pub_hits:
                b1_cont[pk] = compute_contingency(t_pub_hits[pk], c_pub_hits[pk])
        if "pub_squad_v2_unanswerable" in t_pub_hits and "pub_squad_v2_unanswerable" in c_pub_hits:
            b2_cont["pub_squad_v2_unanswerable"] = compute_contingency(t_pub_hits["pub_squad_v2_unanswerable"], c_pub_hits["pub_squad_v2_unanswerable"])
        for pk in ("pub_triviaqa_closed", "pub_hotpotqa_open"):
            if pk in t_pub_hits and pk in c_pub_hits:
                b3_cont[pk] = compute_contingency(t_pub_hits[pk], c_pub_hits[pk])

        acct = summarize_3bucket_accounting(b1_cont, b2_cont, b3_cont)

        # Automatic Per-Rung Microscope Trace on Bucket-1 Teacher-Right / Core-Wrong misses!
        microscope = {}
        if run_microscope:
            for sname in ("pure_reasoning", "open_book_facts"):
                missed = []
                for idx_i, (th, ch) in enumerate(zip(t_per[sname]["acc"], c_per[sname]["acc"])):
                    if th >= 0.5 and ch < 0.5:
                        it_m = dict(eval_suites[sname][idx_i])
                        it_m["suite"] = sname
                        missed.append(it_m)
                if missed:
                    microscope[sname] = trace_bucket1_misses(teacher_core, cand_core, K_list, full_vocab, missed, dev=dev, max_traces=12)

        b1 = acct["bucket1_thinking_and_clean_reading"]
        b2 = acct["bucket2_dememorization_purity"]
        b3 = acct["bucket3_trivia_and_search_recovery"]
        auroc_f = c_sum["closed_book_facts"].get("entropy_auroc_forgotten", None)
        print(
            f"\n  [{arm_name:28s} | kept={cand_meta['kept_switches']:,}/{cand_meta['total_switches']:,} ({100*cand_meta['kept_switch_frac']:4.1f}%) | "
            f"{cand_meta['total_params_m']:.1f}M | {time.perf_counter()-ta:.1f}s]\n"
            f"    Stage A (Internal): h_cos={stageA['mean_highway_cos']:.4f} (final={stageA['final_rung_highway_cos']:.4f}) "
            f"rms_r={stageA['mean_highway_rms_ratio']:.3f} surv_cos={stageA['mean_surv_act_cos_med']:.4f} takeovers={stageA['total_takeovers']} ({100*stageA['takeover_rate']:.2f}%)\n"
            f"    Bucket 1 (100% Bar): parity_on_T_right={100*b1['parity_on_teacher_right']:.1f}% ({b1['both_right']}/{b1['teacher_right']}, +{b1['core_only_right']} core-only) | "
            f"Reas={c_sum['pure_reasoning']['acc']:.3f} {c_sum['pure_reasoning']['by_sub']} Scratch={c_sp_sum['acc']:.3f} OB={c_sum['open_book_facts']['acc']:.3f} | "
            f"5-Suite Top1={100*c_5suite['all4_mean']['top1_match']:.1f}% KL={c_5suite['all4_mean']['mean_kl']:.3f} BPB4={c_5suite['all4_mean']['bpb']:.3f}\n"
            f"    Bucket 2 (De-Mem)  : acc={100*b2['cand_acc']:.1f}% vs T={100*b2['teacher_acc']:.1f}% (net {b2['net_delta_items']:+d}: +{b2['core_only_right']} / -{b2['teacher_only_right']}) | "
            f"Nov={c_sum['open_book_novel']['acc']:.3f} Dist3={c_sum['open_book_distractor']['acc']:.3f} MH={c_sum['multi_hop_open_book']['acc']:.3f}\n"
            f"    Bucket 3 (Trivia)  : CBk={c_sum['closed_book_facts'].get('teacher_known_acc', 0.0):.3f} (AUROC_forg={auroc_f}) -> SearchTop3={c_sum['search_ret_top3']['acc']:.3f} (T={t_sum['search_ret_top3']['acc']:.3f})",
            flush=True,
        )

        arms_out[arm_name] = dict(
            meta=cand_meta,
            stageA_stability=stageA,
            three_bucket_accounting=acct,
            suites=c_sum,
            scratchpad=c_sp_sum,
            five_suite_equivalence=c_5suite,
            microscope_bucket1_misses=microscope,
            elapsed_sec=round(time.perf_counter() - ta, 2),
        )

        # Save atomically after every arm so zero GPU work is ever lost!
        full_report = dict(
            model_path=model_path,
            masks_path=masks_path,
            gpu=gpu_name,
            dtype=str(dtype),
            zero_cut_identity_gate=id_gate,
            public_benchmarks_loaded={k: len(v) for k, v in pub_bench.items()},
            teacher=dict(
                meta=teacher_meta,
                suites=t_sum,
                scratchpad=t_sp_sum,
                five_suite_equivalence=t_5suite,
                public_acc={k: round(float(np.mean(v)), 4) for k, v in t_pub_hits.items()},
            ),
            arms=arms_out,
            elapsed_total_sec=round(time.perf_counter() - t_all, 2),
        )
        with open(out_json + ".tmp", "w") as f:
            json.dump(full_report, f, indent=2)
        os.replace(out_json + ".tmp", out_json)

        del cand_core
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    print(f"\n[DONE] Saved full one-shot verification report -> {out_json} ({round(time.perf_counter()-t_all, 2)}s)", flush=True)
    return full_report


# =============================================================================
# 7. Local CPU Self-Test (< 5s: 0.0 Full-Keep Identity + Stability + Microscope + 100% Accounting!)
# =============================================================================
@torch.no_grad()
def run_local_self_test() -> Dict:
    s1.set_exact_determinism()
    t0 = time.perf_counter()
    torch.manual_seed(11)

    d, M, V = 32, 48, 64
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
    teacher = carver.CarvedReasoningCore(
        vocab_size=V, r_spine=d, rungs=rungs_t, head_dim=16, rotary_dim=8,
        tie_lm_head=True, final_norm=carver.ScaledRMSNorm(d), use_identity_final_proj=True,
    ).eval()

    # 1) Clone exact 100%-keep model (M_core == M) -> verify exact 0.0 logit diff!
    import copy
    full_copy = copy.deepcopy(teacher).eval()
    inp = torch.randint(0, V, (2, 12))
    lg_t = teacher(inp)
    lg_0 = full_copy(inp)
    id_diff = float((lg_t - lg_0).abs().max().item())

    # 2) Stage-A stability at 0% peel (must be cos=1.0, rms_ratio=1.0, 0 takeovers!)
    full_K = [torch.arange(M, dtype=torch.long), torch.arange(M, dtype=torch.long)]
    st_id = run_stageA_internal_stability(teacher, full_copy, full_K, [inp], dev=torch.device("cpu"))

    # 3) Peel 50% of Rung 1 only -> verify Stage-A catches Rung 0 = 1.0000 and Rung 1 < 1.0000
    peeled = copy.deepcopy(teacher).eval()
    K_peel = [torch.arange(M, dtype=torch.long), torch.arange(0, M // 2, dtype=torch.long)]
    m1_orig = teacher.layers[1].mlp
    m1_new = carver.CarvedMLPWithRestingOffset(d=d, M_keep=M // 2, rest_offset=None)
    m1_new.gate_proj.weight.copy_(m1_orig.gate_proj.weight[K_peel[1]])
    m1_new.up_proj.weight.copy_(m1_orig.up_proj.weight[K_peel[1]])
    m1_new.down_proj.weight.copy_(m1_orig.down_proj.weight[:, K_peel[1]])
    peeled.layers[1].mlp = m1_new
    st_peel = run_stageA_internal_stability(teacher, peeled, K_peel, [inp], dev=torch.device("cpu"))

    # 4) Verify 3-Bucket `100%` accounting sums cleanly to 100% of evaluated items
    b1 = dict(
        math=compute_contingency([1, 1, 1, 0, 1], [1, 1, 0, 0, 1]),
        reading=compute_contingency([1, 1, 0, 1], [1, 1, 1, 1]),
    )
    b2 = dict(novel=compute_contingency([1, 0, 0, 0], [1, 1, 1, 0]))
    b3 = dict(
        closed=compute_contingency([1, 1, 1, 0], [0, 0, 1, 0]),
        search=compute_contingency([1, 1, 1, 0], [1, 1, 1, 1]),
    )
    acct = summarize_3bucket_accounting(b1, b2, b3)

    passed = (
        id_diff == 0.0
        and abs(st_id["mean_highway_cos"] - 1.0) < 1e-5
        and abs(st_id["mean_highway_rms_ratio"] - 1.0) < 1e-4
        and st_id["total_takeovers"] == 0
        and abs(st_peel["per_rung"][0]["highway_cos"] - 1.0) < 1e-5
        and st_peel["per_rung"][1]["highway_cos"] < 0.9999
        and acct["accounting_sum_exact"]
        and acct["total_items"] == 21
    )
    res = dict(
        mode="verify_core_100pct_self_test",
        pass_all=passed,
        full_keep_logit_diff=id_diff,
        stageA_id_h_cos=st_id["mean_highway_cos"],
        stageA_id_takeovers=st_id["total_takeovers"],
        stageA_peel_r0_cos=st_peel["per_rung"][0]["highway_cos"],
        stageA_peel_r1_cos=st_peel["per_rung"][1]["highway_cos"],
        accounting_sum_exact=acct["accounting_sum_exact"],
        accounting_total_items=acct["total_items"],
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    print(json.dumps(res, indent=2), flush=True)
    assert passed, f"Verify Core 100% self-test failed: {res}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["self_test", "full_verify"], default="self_test")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--masks_path", default="/tmp/gpu_scratch/m1_llm/rcore_mesh_core_out/rcore_mesh_core_masks.pt")
    ap.add_argument("--eval_bundle", default="/tmp/gpu_scratch/m1_llm/eval_bundle.pt")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_llm/rcore_mesh_core_out")
    ap.add_argument("--public_bench_cache", default="/tmp/gpu_scratch/m1_llm/rcore_mesh_core_out/public_benchmarks_slice.json")
    ap.add_argument("--skip_public_fetch", action="store_true")
    ap.add_argument("--arm_set", choices=["v1", "v2", "v3", "v4", "v5"], default="v1")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_local_self_test()
    else:
        run_full_verification(
            model_path=args.model_path,
            masks_path=args.masks_path,
            eval_bundle_path=args.eval_bundle,
            out_dir=args.out_dir,
            public_bench_cache=args.public_bench_cache,
            skip_public_fetch=args.skip_public_fetch,
            arm_set=args.arm_set,
        )


if __name__ == "__main__":
    main()
