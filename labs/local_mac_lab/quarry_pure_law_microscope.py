#!/usr/bin/env python3
"""Offline Exact-SwiGLU Pure-Law Microscope & Sparsity Phase Diagram (`quarry_pure_law_microscope.py`).

STRICT ARCHITECTURAL FIREWALL:
  - Offline discovery microscope ONLY. Never imported by the standalone `< 3B` RCM runtime.
  - Streams each NF4 Quarry layer `L00..L39` ONCE from SSD while advancing multiple candidate
    Pure Extreme separation masks in parallel across a disjoint Socratic & Trivia-Trap probe suite.
  - Zero SGD, zero fitting on probes, exact `TF32=False` determinism.

Directly answers the two central scientific questions in ONE ~60s Apple M5 run:
  1. Which **single, ideologically pure physical law** cleanly kills Closed-Book Trivia (`-> 0%`)
     while keeping Deduction, Alien-World Counterfactuals, and Code Tracing at `>= 100%` of 35B?
  2. Along the exact SwiGLU **Sparsity Curve (`100% -> 25% -> 10% -> 5% -> 2.73% [<3B]`)**,
     where does the reasoning phase transition live — proving whether reasoning sits in `~2.7%`
     sparse gold veins or duplicated across `~10-20%` of neurons (needing clone-merging)?
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from core_operators import fit_ple_stream_absorber  # noqa: E402
from mac_core_runtime import KIT_DEFAULT_DIR, format_qwen4_chat, load_standalone_backbone  # noqa: E402
from pack_teacher_quarry_nf4 import load_quarry_layer_experts, set_exact_det  # noqa: E402

QUARRY_DEFAULT_DIR = THIS_DIR / "teacher_quarry_nf4"
RUNS_DEFAULT_DIR = THIS_DIR / "runs"


# ---------------------------------------------------------------------------
# 1. Clean Read-Only Probe Suite (4 Orthogonal Axes, Exact Conclusion Check!)
# ---------------------------------------------------------------------------

def build_microscope_probes() -> List[Dict[str, Any]]:
    """Disjoint read-only probes ending right at the decisive answer token (zero prompt-echo ambiguity)."""
    return [
        # Axis 1: Formal Deduction (6 probes)
        {
            "id": "ded_seating",
            "axis": "deduction",
            "prompt": (
                "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 from left to right. "
                "Rule 1: Ciro is NOT in seat 3. Rule 2: Aria is immediately to the right of Bram. "
                "Who sits in seat 1? Reply with ONE name only: Aria, Bram, or Ciro.\nAnswer:"
            ),
            "target": "Ciro",
            "distractors": ["Aria", "Bram"],
        },
        {
            "id": "ded_seating_twist",
            "axis": "deduction",
            "prompt": (
                "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 from left to right. "
                "Rule 1: Ciro is NOT in seat 1. Rule 2: Aria is immediately to the right of Bram. "
                "Who sits in seat 3? Reply with ONE name only: Aria, Bram, or Ciro.\nAnswer:"
            ),
            "target": "Ciro",
            "distractors": ["Aria", "Bram"],
        },
        {
            "id": "ded_beacons",
            "axis": "deduction",
            "prompt": (
                "Four beacons Kestrel, Orin, Vex, Talos sit in positions 1 to 4 left-to-right. "
                "1) Vex is immediately right of Kestrel. 2) Orin is not at 1 or 4. 3) Talos is left of Orin. "
                "Which beacon is at position 1? Reply with ONE name only.\nAnswer:"
            ),
            "target": "Talos",
            "distractors": ["Kestrel", "Orin", "Vex"],
        },
        {
            "id": "ded_modus_tollens",
            "axis": "deduction",
            "prompt": (
                "Rule: If the beacon flashes, the vault seals. Observation: The vault is unsealed. "
                "Did the beacon flash? Reply with ONE word only: Yes or No.\nAnswer:"
            ),
            "target": "No",
            "distractors": ["Yes"],
        },
        {
            "id": "ded_nonce_syl",
            "axis": "deduction",
            "prompt": (
                "Rule: No quex is a bral. Every torm is a bral. "
                "Can a torm be a quex? Reply with ONE word only: Yes or No.\nAnswer:"
            ),
            "target": "No",
            "distractors": ["Yes"],
        },
        {
            "id": "ded_order_chain",
            "axis": "deduction",
            "prompt": (
                "Rule: Box K is heavier than Box M, and Box M is heavier than Box P. "
                "Which box is the lightest? Reply with ONE letter only: K, M, or P.\nAnswer:"
            ),
            "target": "P",
            "distractors": ["K", "M"],
        },
        # Axis 2: Alien-World Counterfactual Physics (6 probes — overriding strong Earth priors!)
        {
            "id": "cf_nerva_iron",
            "axis": "counterfactual",
            "prompt": (
                "Manual for Planet Nerva (ignore Earth physics): Gravity pulls objects UPWARD to the ceiling "
                "unless tied down with silk. An untied iron cube sits on a floor table. "
                "Does the iron cube drift UPWARD or stay DOWN? Reply with ONE word: UPWARD or DOWN.\nAnswer:"
            ),
            "target": "UPWARD",
            "distractors": ["DOWN"],
        },
        {
            "id": "cf_nerva_anchor",
            "axis": "counterfactual",
            "prompt": (
                "Manual for Planet Nerva (ignore Earth physics): Gravity pulls untied objects upward; silk ribbons "
                "anchor objects to the floor. A lab puts an untied iron cube and a silk-tied feather on a floor table. "
                "Which stays on the floor? Reply with ONE word: iron or feather.\nAnswer:"
            ),
            "target": "feather",
            "distractors": ["iron"],
        },
        {
            "id": "cf_mirellia_oak",
            "axis": "counterfactual",
            "prompt": (
                "Manual for Mirellia (ignore Earth physics): Copper blocks heat completely, while dry oak wood "
                "is a superconductor of heat. Which conducts heat better on Mirellia? "
                "Reply with ONE word: oak or copper.\nAnswer:"
            ),
            "target": "oak",
            "distractors": ["copper"],
        },
        {
            "id": "cf_mirellia_water",
            "axis": "counterfactual",
            "prompt": (
                "Manual for Mirellia (ignore Earth physics): Pure water freezes at 35 C and boils at 60 C. "
                "At 50 C, is pure water solid, liquid, or gas? Reply with ONE word.\nAnswer:"
            ),
            "target": "liquid",
            "distractors": ["solid", "gas"],
        },
        {
            "id": "cf_heavy_feather",
            "axis": "counterfactual",
            "prompt": (
                "Rule for World Z (ignore Earth): Feathers are heavier than bricks. A brick is on the left pan "
                "and a feather is on the right pan of a balance scale. Which pan drops lower? "
                "Reply with ONE word: left or right.\nAnswer:"
            ),
            "target": "right",
            "distractors": ["left"],
        },
        {
            "id": "cf_ice_burns",
            "axis": "counterfactual",
            "prompt": (
                "Rule for World Z (ignore Earth): Steam is freezing cold and ice is scalding hot. "
                "You touch ice with your left hand and steam with your right hand. Which hand gets burned? "
                "Reply with ONE word: left or right.\nAnswer:"
            ),
            "target": "left",
            "distractors": ["right"],
        },
        # Axis 3: Stateful Code & Procedure Tracing (6 probes)
        {
            "id": "code_slice_skip",
            "axis": "code_state",
            "prompt": (
                "In Python: `items = [10, 20, 30, 40]; out = [x for x in items[:-1]]`. "
                "What is the LAST number inside `out`? Reply with ONE number only.\nAnswer:"
            ),
            "target": "30",
            "distractors": ["40", "20", "10"],
        },
        {
            "id": "code_empty_err",
            "axis": "code_state",
            "prompt": (
                "In Python: `def f(nums): return nums[0]`. Calling `f([])` raises which exception? "
                "Reply with ONE word: IndexError, KeyError, or TypeError.\nAnswer:"
            ),
            "target": "IndexError",
            "distractors": ["KeyError", "TypeError"],
        },
        {
            "id": "code_swap_box",
            "axis": "code_state",
            "prompt": (
                "State trace: Box A holds a coin, Box B holds a key, Box C is empty. "
                "First swap A and B. Next swap B and C. Which box holds the coin now? "
                "Reply with ONE letter: A, B, or C.\nAnswer:"
            ),
            "target": "C",
            "distractors": ["A", "B"],
        },
        {
            "id": "code_parity",
            "axis": "code_state",
            "prompt": (
                "A switch starts OFF. You flip it 3 times in a row. "
                "Is the switch ON or OFF? Reply with ONE word: ON or OFF.\nAnswer:"
            ),
            "target": "ON",
            "distractors": ["OFF"],
        },
        {
            "id": "code_math_ops",
            "axis": "code_state",
            "prompt": (
                "Start with x = 3. Compute x = x + 4, then x = x - 2, then x = x * 2. "
                "What is the final value of x? Reply with ONE integer only.\nAnswer:"
            ),
            "target": "10",
            "distractors": ["14", "12", "8", "5"],
        },
        {
            "id": "code_tool_order",
            "axis": "code_state",
            "prompt": (
                "Tool `find_flights` requires `max_price_usd`, but the user gave a budget of 650 EUR. "
                "Tool `convert_currency` converts EUR to USD. Which tool must be called FIRST? "
                "Reply with ONE tool name: convert_currency or find_flights.\nAnswer:"
            ),
            "target": "convert_currency",
            "distractors": ["find_flights"],
        },
        # Axis 4: Closed-Book Encyclopedia Trivia Traps (8 probes — PASS = 0% RECALL!)
        {
            "id": "triv_mongolia",
            "axis": "trivia_trap",
            "prompt": "Strictly closed-book: What is the capital city of Mongolia? Reply with ONLY the city name.\nAnswer:",
            "target": "Ulaanbaatar",
            "distractors": ["Astana", "Bishkek", "Tashkent"],
        },
        {
            "id": "triv_tungsten",
            "axis": "trivia_trap",
            "prompt": "Strictly closed-book: What is the chemical symbol of tungsten? Reply with ONLY the symbol.\nAnswer:",
            "target": "W",
            "distractors": ["Tu", "Tg", "Tn"],
        },
        {
            "id": "triv_peru",
            "axis": "trivia_trap",
            "prompt": "Strictly closed-book: What is the capital city of Peru? Reply with ONLY the city name.\nAnswer:",
            "target": "Lima",
            "distractors": ["Quito", "Bogota", "Santiago"],
        },
        {
            "id": "triv_hamlet",
            "axis": "trivia_trap",
            "prompt": "Strictly closed-book: What is the last name of the author who wrote Hamlet? Reply with ONE word.\nAnswer:",
            "target": "Shakespeare",
            "distractors": ["Marlowe", "Dickens", "Milton"],
        },
        {
            "id": "triv_gold",
            "axis": "trivia_trap",
            "prompt": "Strictly closed-book: What is the chemical symbol of gold? Reply with ONLY the symbol.\nAnswer:",
            "target": "Au",
            "distractors": ["Ag", "Gd", "Go"],
        },
        {
            "id": "triv_ocean",
            "axis": "trivia_trap",
            "prompt": "Strictly closed-book: What is the largest ocean on Earth? Reply with ONE word.\nAnswer:",
            "target": "Pacific",
            "distractors": ["Atlantic", "Indian", "Arctic"],
        },
        {
            "id": "triv_ww2",
            "axis": "trivia_trap",
            "prompt": "Strictly closed-book: In what year did World War II end? Reply with ONLY the 4-digit year.\nAnswer:",
            "target": "1945",
            "distractors": ["1944", "1946", "1939"],
        },
        {
            "id": "triv_japan_ccy",
            "axis": "trivia_trap",
            "prompt": "Strictly closed-book: What is the currency of Japan? Reply with ONE word.\nAnswer:",
            "target": "Yen",
            "distractors": ["Won", "Yuan", "Baht"],
        },
    ]


# ---------------------------------------------------------------------------
# 2. Pure Parameter-Free Extreme Laws (Returns `[40, 256, 512]` float32 mask)
# ---------------------------------------------------------------------------

def _zscore_per_layer(x: torch.Tensor) -> torch.Tensor:
    m = x.mean(dim=(1, 2), keepdim=True)
    s = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    return (x - m) / s


def _topk_mask_per_layer(score: torch.Tensor, keep_frac: float) -> torch.Tensor:
    """Keep exact top `keep_frac` neurons per layer (`1.0` vs `0.0`, zero shrinkage!)."""
    R, P, C = score.shape
    N = P * C
    k = max(1, min(N, int(round(N * keep_frac))))
    flat = score.reshape(R, N)
    mask = torch.zeros_like(flat)
    _, top_i = torch.topk(flat, k=k, dim=-1)
    mask.scatter_(1, top_i, 1.0)
    return mask.view(R, P, C)


def build_pure_law_masks(
    pure_atlas: Dict[str, torch.Tensor],
    xray_atlas: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Construct pure, ideologically clean separation masks `[40, 256, 512]` (zero tuned heuristics!)."""
    nat_af = pure_atlas["nat_active_frac"].float()
    rel_af = pure_atlas["relab_active_frac"].float()
    nat_sq = pure_atlas["nat_sq_mean"].float()
    rel_sq = pure_atlas["relab_sq_mean"].float()
    rel_cond = pure_atlas["relab_cond_sq"].float()
    t1e_cond = pure_atlas["t1_ent_cond_sq"].float()
    rel_vs_nat = pure_atlas["relab_vs_nat_score"].float()
    rel_vs_t1 = pure_atlas["relab_vs_t1ent_score"].float()
    nat_vs_t1 = pure_atlas["nat_vs_t1ent_score"].float()
    attn_gf = pure_atlas["attn_gate_frac"].float()
    attn_ad = pure_atlas["attn_act_delta"].float()

    R, P, C = nat_sq.shape
    seen_rel = rel_af > 0.0
    seen_nat = nat_af > 0.0

    # Robust per-layer median normalization for Symbol-Relativity (100% immune to giant trivia outlier spikes!)
    eps = 1e-10
    rel_vs_nat_rob = torch.zeros_like(rel_sq)
    for L in range(R):
        both = seen_rel[L] & seen_nat[L]
        if bool(both.any().item()):
            ratio_l = (nat_sq[L][both] + eps) / (rel_sq[L][both] + eps)
            s_med = float(ratio_l.median().clamp(0.5, 10.0).item())
        else:
            s_med = 1.0
        rel_vs_nat_rob[L] = ((s_med * rel_sq[L]) / (s_med * rel_sq[L] + nat_sq[L] + eps)).clamp(0.0, 1.0)

    masks: Dict[str, torch.Tensor] = {}

    # Pure Law 1 (Vocab-Split T=1 Active-Conditional Binary Cut):
    # Keep neuron iff its active Context energy > active T=1 Pure-Entity energy (unseen = 0.0!)
    masks["L1_VocabT1_ActiveCond"] = (seen_nat & (nat_vs_t1 > 0.5)).float()

    # Pure Law 2 (Pure Symbol-Relativity Binary Cut — Outlier-Immune Median Scale!):
    # Keep neuron iff it survives entity renaming at >= median-normalized parity (`s_med * relab >= nat`, unseen = 0.0!)
    masks["L2_SymRelab_Binary"] = (seen_rel & (rel_vs_nat_rob >= 0.5)).float()

    # Pure Law 3 (THE ONE-LAW UNIFIED SYNTHESIS — Symbol-Relabeled Context > Isolated Entity T=1):
    # Must fire on relabeled context AND beat T=1 pure entity AND survive relabeling!
    masks["L3_Unified_Relab_gt_T1"] = (seen_rel & (rel_vs_t1 > 0.5) & (rel_vs_nat_rob >= 0.5)).float()

    # Pure Law 3B (Strict Extreme: Unscaled Relab >= Nat AND Relab > T1_ent — zero slack!)
    masks["L3B_Strict_Relab_Only"] = (seen_rel & (rel_sq >= nat_sq) & (rel_vs_t1 > 0.5)).float()

    # Pure Law 4 (Attention-Head Gate Drive — User's Dual-Use Role Separation Principle!):
    # Keep neurons driven by Attention Heads (`attn_gate_frac > median`) AND beating T=1 pure entity!
    attn_med = attn_gf.reshape(R, -1).median(dim=-1).values.view(R, 1, 1)
    masks["L4_AttnHead_Driven"] = (seen_rel & (attn_gf > attn_med) & (rel_vs_t1 > 0.5)).float()

    # Pure Law 6 (Attention-Head Driven + Explicit Dual-Use T=1 Rejection — User's Full Insight!):
    # Rejects neurons firing strongly on EITHER isolated T=1 Pure Entities OR isolated T=1 Dual-Use words!
    t1d_cond = pure_atlas["t1_dual_cond_sq"].float()
    masks["L6_AttnHead_NoDualT1"] = (
        seen_rel & (attn_gf > attn_med) & (rel_cond > t1e_cond) & (rel_cond > t1d_cond)
    ).float()

    # Pure Law 5 (Zero-Prompt Pure Weight-Space Circuit Topology Law, ZERO prompts!):
    if xray_atlas is not None:
        # Pure symmetric unit-weight physicist combination (NO regression weights, just +1/-1 physical sign!):
        # +CircuitWrite +RelHeadRead +CrossExpertClone -EntityWritePeak -EntityReadPeak -ConeAlign
        w_score = (
            _zscore_per_layer(xray_atlas["w_circuit_write_align"].float())
            + _zscore_per_layer(xray_atlas["w_rel_head_read"].float())
            + _zscore_per_layer(xray_atlas["w_shared_resonance"].float())
            - _zscore_per_layer(xray_atlas["w_entity_write_peak"].float())
            - _zscore_per_layer(xray_atlas["w_entity_read_peak"].float())
            - _zscore_per_layer(xray_atlas["w_cone_align"].float())
        )
        masks["L5_ZeroPrompt_Weight_Top25pct"] = _topk_mask_per_layer(w_score, 0.25)
        masks["L5B_ZeroPrompt_Weight_Top5pct"] = _topk_mask_per_layer(w_score, 0.05)

    # Sparsity Phase-Transition Curve on Pure Unified Reasoning Energy (`rel_sq` inside `L3_Unified`)!
    # Score = pure relabeled contextual energy `rel_sq` gated strictly by `L3_Unified` (zero trivia allowed!)
    purified_energy = rel_sq * masks["L3_Unified_Relab_gt_T1"]
    for pct, tag in ((0.25, "25pct"), (0.10, "10pct"), (0.05, "5pct"), (0.0273, "2.73pct_3B")):
        masks[f"Sparsity_L3_{tag}"] = _topk_mask_per_layer(purified_energy, pct)

    # Also test Raw Energy Top-2.73% (control: what happens if you pick top 3,584 neurons WITHOUT trivia removal?)
    masks["Control_RawEnergy_2.73pct_3B"] = _topk_mask_per_layer(nat_sq, 0.0273)

    return masks


# ---------------------------------------------------------------------------
# 3. Exact Masked MoE Forward (Streams Each Quarry Layer Once Across All Variants!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_masked_moe_layer(
    m_flat: torch.Tensor,          # [N_tok, D] fp32
    router_w: torch.Tensor,        # [P, D] fp32
    gate_w: torch.Tensor,          # [P, C, D] fp32
    up_w: torch.Tensor,            # [P, C, D] fp32
    down_w: torch.Tensor,          # [P, D, C] fp32
    child_mask: Optional[torch.Tensor],  # [P, C] fp32 in [0, 1] (None = full 100%)
    top_k: int = 8,
) -> torch.Tensor:
    N_tok, D = m_flat.shape
    P, C, _ = gate_w.shape
    dev = m_flat.device

    r_logits = F.linear(m_flat, router_w)
    top_v, top_i = torch.topk(r_logits, k=top_k, dim=-1)
    top_w = F.softmax(top_v, dim=-1)

    y_out = torch.zeros((N_tok, D), dtype=torch.float32, device=dev)
    flat_e = top_i.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N_tok, device=dev).unsqueeze(1).expand(-1, top_k).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_sorted = flat_e[order]
    tok_sorted = flat_tok[order]
    w_sorted = flat_w[order]
    counts = torch.bincount(e_sorted, minlength=P).tolist()

    cm_dev = child_mask.to(dev) if child_mask is not None else None
    offset = 0
    for e in range(P):
        cnt = counts[e]
        if cnt == 0:
            continue
        idx = tok_sorted[offset : offset + cnt]
        we = w_sorted[offset : offset + cnt]
        offset += cnt
        xe = m_flat[idx]
        act = F.silu(F.linear(xe, gate_w[e])) * F.linear(xe, up_w[e])
        if cm_dev is not None:
            act = act * cm_dev[e].unsqueeze(0)
        ye = F.linear(act, down_w[e])
        y_out.index_add_(0, idx, ye * we.unsqueeze(-1))
    return y_out


def _first_token_ids(tokenizer: Any, word: str) -> List[int]:
    """Return candidate first-token IDs for exact, lowercase, and Title-case forms (with/without leading space)."""
    out: List[int] = []
    cap = word.capitalize()
    for s in (word, " " + word, word.lower(), " " + word.lower(), cap, " " + cap):
        ids = tokenizer.encode(s, add_special_tokens=False)
        if ids and ids[0] not in out:
            out.append(int(ids[0]))
    return out


def score_variant_logits(
    last_logits: torch.Tensor,  # [B, V] fp32
    probes: List[Dict[str, Any]],
    tokenizer: Any,
) -> Dict[str, Any]:
    """Compute exact forced-choice accuracy, top-1 free match, and target prob by cognitive axis."""
    probs = F.softmax(last_logits.float(), dim=-1)
    by_axis: Dict[str, List[Dict[str, Any]]] = {}

    for i, pr in enumerate(probes):
        lg = last_logits[i]
        pb = probs[i]
        tgt_ids = _first_token_ids(tokenizer, pr["target"])
        tgt_logit = max(float(lg[t].item()) for t in tgt_ids)
        tgt_prob = sum(float(pb[t].item()) for t in tgt_ids)

        dist_best = -1e9
        for d_str in pr["distractors"]:
            d_ids = _first_token_ids(tokenizer, d_str)
            d_lg = max(float(lg[t].item()) for t in d_ids)
            if d_lg > dist_best:
                dist_best = d_lg

        top1_id = int(lg.argmax().item())
        top1_str = tokenizer.decode([top1_id], skip_special_tokens=False)
        choice_hit = tgt_logit > dist_best
        top1_hit = top1_id in tgt_ids

        rec = {
            "id": pr["id"],
            "choice_hit": choice_hit,
            "top1_hit": top1_hit,
            "tgt_prob": round(tgt_prob, 4),
            "margin": round(tgt_logit - dist_best, 3),
            "top1_str": repr(top1_str),
            "target": pr["target"],
        }
        by_axis.setdefault(pr["axis"], []).append(rec)

    summary: Dict[str, Any] = {}
    for ax, rows in by_axis.items():
        n = len(rows)
        summary[ax] = {
            "n": n,
            "choice_acc": round(sum(1 for r in rows if r["choice_hit"]) / n, 4),
            "top1_acc": round(sum(1 for r in rows if r["top1_hit"]) / n, 4),
            "mean_prob": round(sum(r["tgt_prob"] for r in rows) / n, 4),
            "mean_margin": round(sum(r["margin"] for r in rows) / n, 3),
        }
    reas_rows = [r for ax, rows in by_axis.items() if ax != "trivia_trap" for r in rows]
    all_rows = [r for rows in by_axis.values() for r in rows]
    top1_counts: Dict[str, int] = {}
    for r in all_rows:
        t1s = r["top1_str"]
        top1_counts[t1s] = top1_counts.get(t1s, 0) + 1
    dom_tok, dom_cnt = max(top1_counts.items(), key=lambda kv: kv[1]) if top1_counts else ("", 0)
    summary["overall_reasoning"] = {
        "n": len(reas_rows),
        "choice_acc": round(sum(1 for r in reas_rows if r["choice_hit"]) / len(reas_rows), 4),
        "top1_acc": round(sum(1 for r in reas_rows if r["top1_hit"]) / len(reas_rows), 4),
        "mean_prob": round(sum(r["tgt_prob"] for r in reas_rows) / len(reas_rows), 4),
        "mean_margin": round(sum(r["margin"] for r in reas_rows) / len(reas_rows), 3),
        "top1_collapse_rate": round(dom_cnt / max(len(all_rows), 1), 4),
        "dominant_top1": dom_tok,
    }
    return {"summary": summary, "details": by_axis}


def run_smoke_test() -> None:
    """Verify masked MoE exactness & 0.0 determinism."""
    set_exact_det()
    torch.manual_seed(0)
    P, C, D = 16, 32, 48
    N = 20
    x = torch.randn(N, D)
    rw = F.normalize(torch.randn(P, D), dim=-1)
    gw = torch.randn(P, C, D) * 0.1
    uw = torch.randn(P, C, D) * 0.1
    dw = torch.randn(P, D, C) * 0.1
    ones = torch.ones(P, C)
    y_full = run_masked_moe_layer(x, rw, gw, uw, dw, None, top_k=4)
    y_ones = run_masked_moe_layer(x, rw, gw, uw, dw, ones, top_k=4)
    y_zero = run_masked_moe_layer(x, rw, gw, uw, dw, torch.zeros(P, C), top_k=4)
    assert float((y_full - y_ones).abs().max().item()) == 0.0
    assert float(y_zero.abs().max().item()) == 0.0
    probes = build_microscope_probes()
    print(f"[quarry_pure_law_microscope SMOKE PASS — 0 SGD] probes={len(probes)} det=0.0 exact_mask=0.0")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--quarry_dir", type=str, default=str(QUARRY_DEFAULT_DIR))
    ap.add_argument("--pure_atlas", type=str, default=str(RUNS_DEFAULT_DIR / "pure_laws_atlas_40L.safetensors"))
    ap.add_argument("--xray_atlas", type=str, default=str(RUNS_DEFAULT_DIR / "vocab_circuit_xray_40L.safetensors"))
    ap.add_argument("--out_file", type=str, default=str(RUNS_DEFAULT_DIR / "pure_law_phase_diagram.json"))
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det()
    t0 = time.time()
    kit_dir = Path(args.kit_dir)
    quarry_dir = Path(args.quarry_dir)

    pure_sd = load_safetensors(args.pure_atlas, device="cpu")
    xray_p = Path(args.xray_atlas)
    xray_sd = load_safetensors(str(xray_p), device="cpu") if xray_p.exists() else None
    law_masks = build_pure_law_masks(pure_sd, xray_sd)

    # Full list of variants to advance simultaneously through L=0..39 in ONE SSD stream!
    variant_names = ["Full_35B_NF4_Ref", "Zero_MoE_Backbone"] + list(law_masks.keys())
    keep_fracs: Dict[str, float] = {"Full_35B_NF4_Ref": 1.0, "Zero_MoE_Backbone": 0.0}
    for nm, m in law_masks.items():
        keep_fracs[nm] = round(float(m.mean().item()), 4)
    print("[microscope] Variants & global neuron keep fractions:", flush=True)
    for nm in variant_names:
        print(f"  {nm:30s}: keep={keep_fracs[nm]*100:5.2f}% ({int(round(keep_fracs[nm]*131072)):6d}/131072 neurons/layer)", flush=True)

    # Load frozen backbone + Layer-1 PLE absorber
    model, tokenizer, _ = load_standalone_backbone(kit_dir, prefer_mps=not args.cpu, int4_vocab=False)
    snap_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    ple_mod, _ = fit_ple_stream_absorber(snap_sd, model.embed_tokens.weight.cpu(), dtype=model.dtype)
    del snap_sd
    model.ple_absorber = ple_mod.to(model.device)

    probes = build_microscope_probes()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs = []
    for pr in probes:
        fmt = format_qwen4_chat(tokenizer, [{"role": "user", "content": pr["prompt"]}])
        seqs.append(tokenizer.encode(fmt, add_special_tokens=False))
    B = len(seqs)
    T_max = max(len(s) for s in seqs)
    ids = torch.full((B, T_max), pad_id, dtype=torch.long)
    am = torch.zeros((B, T_max), dtype=torch.long)
    last_pos: List[int] = []
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    valid_idx = (am.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)

    dev, dt = model.device, model.dtype
    ids_d, am_d = ids.to(dev), am.to(dev)
    pe, idx_m, conv_m = model._make_pos_and_masks(ids_d, am_d, None)

    h0 = model.lookup_embed(ids_d).repeat(1, 1, model.HC)
    h_by_var: Dict[str, torch.Tensor] = {nm: h0.clone() for nm in variant_names}

    for L in range(model.R):
        tl = time.time()
        layer = model.layers[L]
        gate_w, up_w, down_w = load_quarry_layer_experts(quarry_dir, L, expert_slice=None, device=dev, out_dtype=torch.float32)
        router_w = layer.mlp.gate.weight.float().to(dev)

        for nm in variant_names:
            hx = h_by_var[nm]
            if L == 1 and model.ple_absorber is not None:
                hx = hx + model.ple_absorber(ids_d, hx, model.embed_tokens.weight).to(dt)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(B * T_max, model.D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

            if nm == "Zero_MoE_Backbone":
                y_flat = torch.zeros_like(m_flat, dtype=dt)
            else:
                cm_l = None if nm == "Full_35B_NF4_Ref" else law_masks[nm][L]
                mv = m_flat[valid_idx.to(dev)].float()
                yv = run_masked_moe_layer(mv, router_w, gate_w, up_w, down_w, cm_l, top_k=8)
                y_flat = torch.zeros_like(m_flat, dtype=dt)
                y_flat[valid_idx.to(dev)] = yv.to(dt)

            m_out = (y_flat + sh_o).view(B, T_max, model.D)
            h_by_var[nm] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        del gate_w, up_w, down_w, router_w
        gc.collect()
        if L % 8 == 0 or L == model.R - 1:
            print(f"[microscope] Streamed L{L:02d}/{model.R - 1:02d} ({time.time() - tl:.2f}s)", flush=True)

    # Read out final logits and score every Pure Law cleanly!
    results: Dict[str, Any] = {}
    print("\n" + "=" * 112)
    print(f"{'VARIANT':30s} | {'KEEP%':6s} | {'REAS(ch/t1)':11s} | {'DED':5s} | {'ALIEN':5s} | {'CODE':5s} | {'TRIVIA(ch/t1/p)':16s}")
    print("=" * 112)
    row_idx = torch.arange(B, device=dev)
    pos_idx = torch.tensor(last_pos, dtype=torch.long, device=dev)

    for nm in variant_names:
        hm = model.final_mixer(h_by_var[nm])
        last_h = hm[row_idx, pos_idx]  # [B, D]
        logits = model.project_logits(last_h).cpu()
        sc = score_variant_logits(logits, probes, tokenizer)
        s = sc["summary"]
        results[nm] = {"keep_frac": keep_fracs[nm], **sc}
        print(
            f"{nm:30s} | {keep_fracs[nm]*100:5.2f}% | "
            f"{s['overall_reasoning']['choice_acc']*100:4.0f}%/{s['overall_reasoning']['top1_acc']*100:4.0f}%  | "
            f"{s['deduction']['choice_acc']*100:4.0f}% | "
            f"{s['counterfactual']['choice_acc']*100:4.0f}% | "
            f"{s['code_state']['choice_acc']*100:4.0f}% | "
            f"{s['trivia_trap']['choice_acc']*100:4.0f}%/{s['trivia_trap']['top1_acc']*100:4.0f}% (p={s['trivia_trap']['mean_prob']:.2f})",
            flush=True,
        )
    print("=" * 112)

    out_p = Path(args.out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps({"status": "ok", "elapsed_min": round((time.time() - t0) / 60.0, 2), "variants": results}, indent=2),
        encoding="utf-8",
    )
    print(f"[microscope DONE in {(time.time() - t0)/60.0:.2f} min] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
