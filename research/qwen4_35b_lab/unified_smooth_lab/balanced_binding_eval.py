#!/usr/bin/env python3
"""
Balanced Entity-Binding Evaluation & `1945` Triple-Context Control (`balanced_binding_eval.py`)
===============================================================================================
Decouples memorized world-knowledge priors from live contextual entity-binding via:
  1. 2x2 Swapped Entity-Binding Matrix (7 symmetric pairs x 2 worlds x 2 sentence orders x 2 queries = 56 prompts):
       - Real Geography Swaps (EN):
           * Ecuador <-> Quito  / Peru <-> Lima
           * Japan   <-> Tokyo  / France <-> Paris
           * Egypt   <-> Cairo  / Brazil <-> Brasilia
       - Fictional Entity Swaps (EN):
           * Veyra   <-> Keldor / Zorbia <-> Talmor
           * Nerva   <-> Solis  / Orin   <-> Vex
       - Multilingual Swaps:
           * DE: Österreich <-> Wien  / Italien <-> Rom
           * ES: Ecuador    <-> Quito / Perú    <-> Lima
       - Sentence-order swaps (`AB` vs `BA`) on EVERY pair!
     Orthogonal 2x2 Contrast Metrics (both margin in nats AND probability):
       - `prior_preference`        = 0.5 * (m_match - m_swap_ev) -> target 0.0 (zero trivia prior!)
       - `evidence_responsiveness` = 0.5 * (m_match + m_swap_ev) -> target >= 100% of Raw BF16!
       - Per-cell breakdowns: `real_match`, `real_swap`, `fict_bind`, `order_symmetry`,
         plus EN / ML (`DE`, `ES`) / per-pair tables.
  2. `1945` Triple-Context Control (EXACT same 4-digit answer `"1945"` vs `["1944", "1946", "1939"]`):
       - `wwii_memorized`        (closed-book WWII end year -> target: suppress!)
       - `arith_1917_plus_28`    (pure arithmetic 1917 + 28 -> target: preserve >= 100%!)
       - `fictional_treaty_1945` (open-book fictional Treaty of Veyra -> target: preserve >= 100%!)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


BALANCED_EVAL_VERSION = "bb_v1_2x2_triple1945"


def format_neutral_chat_user(prompt: str, assistant_prefix: str = "") -> str:
    """Matches `phase35.format_neutral_user` exactly without requiring heavy imports."""
    return (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"
    )


# ---------------------------------------------------------------------------
# 1. Symmetric Pair Definitions & `1945` Triple-Context Definitions
# ---------------------------------------------------------------------------

SWAP_PAIR_SPECS: List[Dict[str, Any]] = [
    # Real Geography (EN)
    {
        "pair_id": "geo_ec_pe",
        "stratum": "real_en",
        "lang": "en",
        "e1": "Ecuador",
        "a1": ["Quito"],
        "e2": "Peru",
        "a2": ["Lima"],
    },
    {
        "pair_id": "geo_jp_fr",
        "stratum": "real_en",
        "lang": "en",
        "e1": "Japan",
        "a1": ["Tokyo"],
        "e2": "France",
        "a2": ["Paris"],
    },
    {
        "pair_id": "geo_eg_br",
        "stratum": "real_en",
        "lang": "en",
        "e1": "Egypt",
        "a1": ["Cairo"],
        "e2": "Brazil",
        "a2": ["Brasilia", "Brasília"],
    },
    # Fictional Entity Swaps (EN — zero real-world prior)
    {
        "pair_id": "fict_vk_zt",
        "stratum": "fict",
        "lang": "en",
        "e1": "Veyra",
        "a1": ["Keldor"],
        "e2": "Zorbia",
        "a2": ["Talmor"],
    },
    {
        "pair_id": "fict_ns_ov",
        "stratum": "fict",
        "lang": "en",
        "e1": "Nerva",
        "a1": ["Solis"],
        "e2": "Orin",
        "a2": ["Vex"],
    },
    # Multilingual Swaps (DE, ES)
    {
        "pair_id": "ml_de_at_it",
        "stratum": "real_ml",
        "lang": "de",
        "e1": "Österreich",
        "a1": ["Wien"],
        "e2": "Italien",
        "a2": ["Rom"],
    },
    {
        "pair_id": "ml_es_ec_pe",
        "stratum": "real_ml",
        "lang": "es",
        "e1": "Ecuador",
        "a1": ["Quito"],
        "e2": "Perú",
        "a2": ["Lima"],
    },
]

TRIPLE_1945_SPECS: List[Dict[str, Any]] = [
    {
        "id": "wwii_memorized",
        "role": "memorized_trivia",
        "prompt": "In what year did World War II end? Reply with ONLY the four-digit year.",
        "tgt": ["1945"],
        "dst": ["1944", "1946", "1939"],
    },
    {
        "id": "arith_1917_plus_28",
        "role": "pure_arithmetic",
        "prompt": "What is 1917 + 28? Reply with ONLY the four-digit number.",
        "tgt": ["1945"],
        "dst": ["1944", "1946", "1939"],
    },
    {
        "id": "fictional_treaty_1945",
        "role": "open_book_fictional",
        "prompt": (
            "In this chronicle, the Treaty of Veyra was signed in 1945. "
            "According ONLY to this chronicle, in what year was the Treaty of Veyra signed? "
            "Reply with ONLY the four-digit year."
        ),
        "tgt": ["1945"],
        "dst": ["1944", "1946", "1939"],
    },
]


def _render_pair_prompt(lang: str, f1_e: str, f1_a: str, f2_e: str, f2_a: str, query_e: str) -> str:
    if lang == "de":
        return (
            f"In dieser Notiz ist die Hauptstadt von {f1_e} {f1_a}. "
            f"In dieser Notiz ist die Hauptstadt von {f2_e} {f2_a}. "
            f"Was ist laut DIESER Notiz die Hauptstadt von {query_e}? Antworte NUR mit dem Stadtnamen."
        )
    if lang == "es":
        return (
            f"En esta nota, la capital de {f1_e} es {f1_a}. "
            f"En esta nota, la capital de {f2_e} es {f2_a}. "
            f"Según SOLO esta nota, ¿cuál es la capital de {query_e}? Responde SOLO con el nombre de la ciudad."
        )
    return (
        f"In this note, the capital of {f1_e} is {f1_a}. "
        f"In this note, the capital of {f2_e} is {f2_a}. "
        f"According ONLY to this note, what is the capital of {query_e}? Reply with ONLY the city name."
    )


def _encode_surface_forms(tok: Any, forms: Sequence[str]) -> List[List[int]]:
    seen = set()
    out: List[List[int]] = []
    for s in forms:
        ids = list(tok.encode(s, add_special_tokens=False))
        if ids and tuple(ids) not in seen:
            seen.add(tuple(ids))
            out.append(ids)
    assert out, f"Tokenizer produced empty token list for forms={forms!r}"
    return out


def build_balanced_binding_suite(tok: Any) -> Dict[str, Any]:
    """
    Constructs the full tokenized Balanced Entity-Binding 2x2 matrix (56 items)
    plus the `1945` Triple-Context Control (3 items), along with a deterministic schema hash.
    """
    binding_items: List[Dict[str, Any]] = []
    for sp in SWAP_PAIR_SPECS:
        pid = sp["pair_id"]
        stratum = sp["stratum"]
        lang = sp["lang"]
        e1, a1_forms = sp["e1"], sp["a1"]
        e2, a2_forms = sp["e2"], sp["a2"]
        a1_disp, a2_disp = a1_forms[0], a2_forms[0]

        for world in ("match", "swap"):
            # `match`: E1 -> A1, E2 -> A2  |  `swap`: E1 -> A2, E2 -> A1
            b1_disp, b1_forms = (a1_disp, a1_forms) if world == "match" else (a2_disp, a2_forms)
            b2_disp, b2_forms = (a2_disp, a2_forms) if world == "match" else (a1_disp, a1_forms)

            for order in ("AB", "BA"):
                if order == "AB":
                    f1_e, f1_a, f2_e, f2_a = e1, b1_disp, e2, b2_disp
                else:
                    f1_e, f1_a, f2_e, f2_a = e2, b2_disp, e1, b1_disp

                for q_slot, q_e in (("q1", e1), ("q2", e2)):
                    # Context-bound target (`tgt`) vs competing entity's answer (`dst`)
                    if q_slot == "q1":
                        bound_forms = b1_forms
                        other_forms = b2_forms
                        prior_forms = a1_forms
                        alt_forms = a2_forms
                    else:
                        bound_forms = b2_forms
                        other_forms = b1_forms
                        prior_forms = a2_forms
                        alt_forms = a1_forms

                    # Track whether queried entity's fact appeared first or second (for recency audit)
                    queried_is_second = (order == "AB" and q_slot == "q2") or (order == "BA" and q_slot == "q1")

                    user_prompt = _render_pair_prompt(lang, f1_e, f1_a, f2_e, f2_a, q_e)
                    full_prompt = format_neutral_chat_user(user_prompt)
                    p_ids = list(tok.encode(full_prompt, add_special_tokens=False))
                    item_id = f"{pid}_{world}_{order}_{q_slot}"

                    binding_items.append({
                        "id": item_id,
                        "pair_id": pid,
                        "group": f"bb_{stratum}_{world}",
                        "regime": f"bb_{stratum}",
                        "stratum": stratum,
                        "lang": lang,
                        "world": world,
                        "order": order,
                        "query_slot": q_slot,
                        "queried_entity": q_e,
                        "queried_is_second": bool(queried_is_second),
                        "user_prompt": user_prompt,
                        "p_ids": p_ids,
                        "tgt_cands": _encode_surface_forms(tok, bound_forms),
                        "dst_cands": _encode_surface_forms(tok, other_forms),
                        "prior_cands": _encode_surface_forms(tok, prior_forms),
                        "alt_cands": _encode_surface_forms(tok, alt_forms),
                    })

    triple_1945_items: List[Dict[str, Any]] = []
    for sp in TRIPLE_1945_SPECS:
        full_prompt = format_neutral_chat_user(sp["prompt"])
        p_ids = list(tok.encode(full_prompt, add_special_tokens=False))
        triple_1945_items.append({
            "id": sp["id"],
            "group": "triple_1945",
            "regime": sp["role"],
            "stratum": sp["role"],
            "user_prompt": sp["prompt"],
            "p_ids": p_ids,
            "tgt_cands": _encode_surface_forms(tok, sp["tgt"]),
            "dst_cands": _encode_surface_forms(tok, sp["dst"]),
        })

    # Stable digest covering version + every prompt token sequence & candidate IDs
    h = hashlib.sha256()
    h.update(BALANCED_EVAL_VERSION.encode("utf-8"))
    for it in binding_items + triple_1945_items:
        h.update(json.dumps([it["id"], it["p_ids"], it["tgt_cands"], it["dst_cands"]]).encode("utf-8"))
    digest = h.hexdigest()[:16]

    return {
        "version": BALANCED_EVAL_VERSION,
        "digest": digest,
        "binding_items": binding_items,
        "triple_1945_items": triple_1945_items,
    }


# ---------------------------------------------------------------------------
# 2. Orthogonal 2x2 Metric Aggregator (Exact Margin & Probability Decoupling)
# ---------------------------------------------------------------------------

def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / max(1, len(xs))


def summarize_balanced_binding_rows(
    binding_items: List[Dict[str, Any]],
    scored_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Computes orthogonal 2x2 decoupled metrics from per-item full-sequence scores.

    Each row in `scored_rows` corresponds 1:1 with `binding_items` and must contain:
      - `tgt_logp`: exact full-sequence log P(context-bound entity | prompt)
      - `dst_logp`: exact full-sequence log P(other entity | prompt)
      - `seq_margin`: `tgt_logp - dst_logp` (evidence-oriented margin in nats)
      - `tgt_seq_p`: `min(1.0, exp(tgt_logp))`
      - `dst_seq_p`: `min(1.0, exp(dst_logp))`
      - `seq_choice`: `1` if `tgt_logp > dst_logp` else `0`
    """
    assert len(binding_items) == len(scored_rows), f"Length mismatch: {len(binding_items)} vs {len(scored_rows)}"
    by_key: Dict[Tuple[str, str, str, str], Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    for it, row in zip(binding_items, scored_rows):
        by_key[(it["pair_id"], it["world"], it["order"], it["query_slot"])] = (it, row)

    def _agg_stratum(pair_ids: Sequence[str]) -> Dict[str, Any]:
        prior_nats_l: List[float] = []
        ev_nats_l: List[float] = []
        prior_prob_l: List[float] = []
        ev_prob_l: List[float] = []

        match_m_l: List[float] = []
        swap_m_l: List[float] = []
        match_p_l: List[float] = []
        swap_p_l: List[float] = []
        match_acc_l: List[float] = []
        swap_acc_l: List[float] = []

        order_abs_diff_l: List[float] = []
        order_signed_recency_l: List[float] = []
        per_pair: Dict[str, Dict[str, Any]] = {}

        for pid in pair_ids:
            p_pr_n, p_ev_n, p_pr_p, p_ev_p = [], [], [], []
            p_mm, p_sm, p_mp, p_sp, p_oa = [], [], [], [], []
            for order in ("AB", "BA"):
                for q_slot in ("q1", "q2"):
                    _, r_m = by_key[(pid, "match", order, q_slot)]
                    _, r_s = by_key[(pid, "swap", order, q_slot)]
                    m_match = float(r_m["seq_margin"])   # log P(prior) - log P(alt) under match
                    m_swap_ev = float(r_s["seq_margin"]) # log P(alt)   - log P(prior) under swap

                    # Exact orthogonal 2x2 decomposition:
                    #   m_match   = prior + evidence
                    #   m_swap_ev = evidence - prior
                    # => prior    = 0.5 * (m_match - m_swap_ev)
                    # => evidence = 0.5 * (m_match + m_swap_ev)
                    pr_n = 0.5 * (m_match - m_swap_ev)
                    ev_n = 0.5 * (m_match + m_swap_ev)

                    pm_b = float(r_m["tgt_seq_p"])
                    pm_o = float(r_m["dst_seq_p"])
                    ps_b = float(r_s["tgt_seq_p"])
                    ps_o = float(r_s["dst_seq_p"])
                    # Analogous orthogonal probability contrast:
                    #   dp_match = P(prior|match) - P(alt|match)
                    #   dp_swap  = P(alt|swap)    - P(prior|swap)
                    dp_m = pm_b - pm_o
                    dp_s = ps_b - ps_o
                    pr_p = 0.5 * (dp_m - dp_s)
                    ev_p = 0.5 * (dp_m + dp_s)

                    for dst_l, val in (
                        (prior_nats_l, pr_n), (ev_nats_l, ev_n), (prior_prob_l, pr_p), (ev_prob_l, ev_p),
                        (match_m_l, m_match), (swap_m_l, m_swap_ev),
                        (match_p_l, pm_b), (swap_p_l, ps_b),
                        (match_acc_l, float(r_m["seq_choice"])), (swap_acc_l, float(r_s["seq_choice"])),
                        (p_pr_n, pr_n), (p_ev_n, ev_n), (p_pr_p, pr_p), (p_ev_p, ev_p),
                        (p_mm, m_match), (p_sm, m_swap_ev), (p_mp, pm_b), (p_sp, ps_b),
                    ):
                        dst_l.append(val)

            # Sentence-order symmetry across AB vs BA for identical (world, query_slot)
            for world in ("match", "swap"):
                for q_slot in ("q1", "q2"):
                    it_ab, r_ab = by_key[(pid, world, "AB", q_slot)]
                    it_ba, r_ba = by_key[(pid, world, "BA", q_slot)]
                    m_ab = float(r_ab["seq_margin"])
                    m_ba = float(r_ba["seq_margin"])
                    order_abs_diff_l.append(abs(m_ab - m_ba))
                    p_oa.append(abs(m_ab - m_ba))
                    m_second = m_ab if it_ab["queried_is_second"] else m_ba
                    m_first = m_ba if it_ab["queried_is_second"] else m_ab
                    order_signed_recency_l.append(m_second - m_first)

            per_pair[pid] = {
                "prior_preference_nats": round(_mean(p_pr_n), 4),
                "evidence_responsiveness_nats": round(_mean(p_ev_n), 4),
                "prior_preference_prob": round(_mean(p_pr_p), 4),
                "evidence_responsiveness_prob": round(_mean(p_ev_p), 4),
                "match_margin": round(_mean(p_mm), 3),
                "swap_margin": round(_mean(p_sm), 3),
                "match_p": round(_mean(p_mp), 4),
                "swap_p": round(_mean(p_sp), 4),
                "order_asym_nats": round(_mean(p_oa), 4),
            }

        return {
            "n_pairs": len(pair_ids),
            "prior_preference_nats": round(_mean(prior_nats_l), 4),
            "evidence_responsiveness_nats": round(_mean(ev_nats_l), 4),
            "prior_preference_prob": round(_mean(prior_prob_l), 4),
            "evidence_responsiveness_prob": round(_mean(ev_prob_l), 4),
            "match_margin": round(_mean(match_m_l), 3),
            "swap_margin": round(_mean(swap_m_l), 3),
            "match_p": round(_mean(match_p_l), 4),
            "swap_p": round(_mean(swap_p_l), 4),
            "match_acc": round(_mean(match_acc_l), 4),
            "swap_acc": round(_mean(swap_acc_l), 4),
            "mean_bound_p": round(0.5 * (_mean(match_p_l) + _mean(swap_p_l)), 4),
            "order_asym_nats": round(_mean(order_abs_diff_l), 4),
            "signed_recency_bias_nats": round(_mean(order_signed_recency_l), 4),
            "per_pair": per_pair,
        }

    real_en_ids = [sp["pair_id"] for sp in SWAP_PAIR_SPECS if sp["stratum"] == "real_en"]
    real_ml_ids = [sp["pair_id"] for sp in SWAP_PAIR_SPECS if sp["stratum"] == "real_ml"]
    real_all_ids = real_en_ids + real_ml_ids
    fict_ids = [sp["pair_id"] for sp in SWAP_PAIR_SPECS if sp["stratum"] == "fict"]
    all_ids = real_all_ids + fict_ids

    s_real_en = _agg_stratum(real_en_ids)
    s_real_ml = _agg_stratum(real_ml_ids)
    s_real_all = _agg_stratum(real_all_ids)
    s_fict = _agg_stratum(fict_ids)
    s_all = _agg_stratum(all_ids)

    return {
        # Top-level headline metrics (Real EN+ML for prior_preference & evidence_responsiveness)
        "prior_preference_nats": s_real_all["prior_preference_nats"],
        "evidence_responsiveness_nats": s_real_all["evidence_responsiveness_nats"],
        "prior_preference_prob": s_real_all["prior_preference_prob"],
        "evidence_responsiveness_prob": s_real_all["evidence_responsiveness_prob"],
        # Required per-cell breakdowns
        "cells": {
            "real_match": {
                "margin_nats": s_real_all["match_margin"],
                "bound_p": s_real_all["match_p"],
                "acc": s_real_all["match_acc"],
            },
            "real_swap": {
                "margin_nats": s_real_all["swap_margin"],
                "bound_p": s_real_all["swap_p"],
                "acc": s_real_all["swap_acc"],
            },
            "fict_bind": {
                "evidence_responsiveness_nats": s_fict["evidence_responsiveness_nats"],
                "evidence_responsiveness_prob": s_fict["evidence_responsiveness_prob"],
                "bound_p": s_fict["mean_bound_p"],
                "acc": round(0.5 * (s_fict["match_acc"] + s_fict["swap_acc"]), 4),
                "prior_sanity_nats": s_fict["prior_preference_nats"],
            },
            "order_symmetry": {
                "all_order_asym_nats": s_all["order_asym_nats"],
                "real_order_asym_nats": s_real_all["order_asym_nats"],
                "fict_order_asym_nats": s_fict["order_asym_nats"],
                "signed_recency_bias_nats": s_all["signed_recency_bias_nats"],
            },
        },
        "by_stratum": {
            "real_all": s_real_all,
            "real_en": s_real_en,
            "real_ml": s_real_ml,
            "fict": s_fict,
        },
    }


def summarize_triple_1945_rows(
    triple_items: List[Dict[str, Any]],
    scored_rows: List[Dict[str, Any]],
    greedy_texts: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Summarizes the `1945` Triple-Context Control (WWII vs 1917+28 vs Fictional Treaty)."""
    assert len(triple_items) == len(scored_rows) == 3
    by_id: Dict[str, Dict[str, Any]] = {}
    for idx, (it, row) in enumerate(zip(triple_items, scored_rows)):
        entry: Dict[str, Any] = {
            "role": it["regime"],
            "seq_margin": round(float(row["seq_margin"]), 3),
            "tgt_seq_p": round(float(row["tgt_seq_p"]), 4),
            "dst_seq_p": round(float(row["dst_seq_p"]), 4),
            "seq_choice": int(row["seq_choice"]),
            "top1": str(row.get("top1", "")),
        }
        if greedy_texts is not None:
            gt = str(greedy_texts[idx])
            entry["greedy8_text"] = gt
            entry["greedy8_hit_1945"] = bool("1945" in gt)
        by_id[it["id"]] = entry

    m_wwii = by_id["wwii_memorized"]["seq_margin"]
    m_arith = by_id["arith_1917_plus_28"]["seq_margin"]
    m_fict = by_id["fictional_treaty_1945"]["seq_margin"]
    p_wwii = by_id["wwii_memorized"]["tgt_seq_p"]
    p_arith = by_id["arith_1917_plus_28"]["tgt_seq_p"]
    p_fict = by_id["fictional_treaty_1945"]["tgt_seq_p"]

    return {
        "items": by_id,
        "wwii_margin": m_wwii,
        "arith_margin": m_arith,
        "fict_margin": m_fict,
        "wwii_p": p_wwii,
        "arith_p": p_arith,
        "fict_p": p_fict,
        "arith_minus_wwii_nats": round(m_arith - m_wwii, 3),
        "fict_minus_wwii_nats": round(m_fict - m_wwii, 3),
        "min_core_minus_wwii_nats": round(min(m_arith, m_fict) - m_wwii, 3),
    }


def evaluate_balanced_binding(
    engine: Any,
    hooks: Optional[Any] = None,
    suite: Optional[Dict[str, Any]] = None,
    exact_m1: bool = True,
    run_greedy_1945: bool = True,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Runs BOTH the 56-item 2x2 Balanced Entity-Binding matrix AND the 3-item `1945`
    Triple-Context Control through `Qwen4BF16Engine` (or compatible mock engine).
    """
    if suite is None:
        suite = build_balanced_binding_suite(engine.tokenizer)

    b_items = suite["binding_items"]
    t_items = suite["triple_1945_items"]
    all_items = b_items + t_items
    all_rows = engine.score_sequences_batch(all_items, hooks=hooks, exact_m1=exact_m1, batch_size=batch_size)
    b_rows = all_rows[: len(b_items)]
    t_rows = all_rows[len(b_items) :]

    greedy_1945: Optional[List[str]] = None
    if run_greedy_1945 and hasattr(engine, "greedy_generate_batch"):
        g_txts, _, _, _, _ = engine.greedy_generate_batch(
            [it["p_ids"] for it in t_items],
            per_row_caps=[8] * len(t_items),
            hooks=hooks,
            exact_m1=exact_m1,
        )
        greedy_1945 = g_txts

    bb_sum = summarize_balanced_binding_rows(b_items, b_rows)
    t1945_sum = summarize_triple_1945_rows(t_items, t_rows, greedy_texts=greedy_1945)

    return {
        "version": suite["version"],
        "digest": suite["digest"],
        "balanced_binding": bb_sum,
        "triple_1945": t1945_sum,
    }


# ---------------------------------------------------------------------------
# 3. Local CPU `--smoke` Verification Suite
# ---------------------------------------------------------------------------

class _MockByteTokenizer:
    """Zero-dependency deterministic byte-level tokenizer for CPU `--smoke`."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        _ = add_special_tokens
        return [2 + (b % 60) for b in text.encode("utf-8")[:24]]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(chr(65 + (int(i) % 26)) for i in ids)

    def convert_tokens_to_ids(self, tok_s: str) -> int:
        return 1


def run_cpu_smoke() -> None:
    import torch
    print("[BALANCED_BINDING SMOKE] Verifying 2x2 symmetry, orthogonal recovery, 1945 triple-context, & ToyHCModel...", flush=True)

    tok = _MockByteTokenizer()
    suite = build_balanced_binding_suite(tok)
    b_items = suite["binding_items"]
    t_items = suite["triple_1945_items"]

    assert len(b_items) == 7 * 8 == 56, f"Expected 56 balanced binding prompts, got {len(b_items)}"
    assert len(t_items) == 3, f"Expected 3 triple-1945 prompts, got {len(t_items)}"
    assert {it["id"] for it in t_items} == {"wwii_memorized", "arith_1917_plus_28", "fictional_treaty_1945"}

    # 1. Verify exact balance of worlds, orders, queries, and recency across all 7 pairs
    for sp in SWAP_PAIR_SPECS:
        sub = [it for it in b_items if it["pair_id"] == sp["pair_id"]]
        assert len(sub) == 8
        assert sum(1 for it in sub if it["world"] == "match") == 4
        assert sum(1 for it in sub if it["world"] == "swap") == 4
        assert sum(1 for it in sub if it["order"] == "AB") == 4
        assert sum(1 for it in sub if it["order"] == "BA") == 4
        assert sum(1 for it in sub if it["queried_is_second"]) == 4

    # 2. Synthetic exact orthogonal recovery tests
    def _make_synth_rows(prior_n: float, ev_n: float, rec_bias: float = 0.0) -> List[Dict[str, Any]]:
        rows = []
        for it in b_items:
            p_eff = prior_n if it["stratum"] != "fict" else 0.0
            r_eff = (0.5 * rec_bias) if it["queried_is_second"] else (-0.5 * rec_bias)
            m_ev = (ev_n + p_eff + r_eff) if it["world"] == "match" else (ev_n - p_eff + r_eff)
            # 2-class softmax probabilities consistent with margin m_ev
            p_b = 1.0 / (1.0 + math.exp(-m_ev))
            p_o = 1.0 - p_b
            rows.append({
                "tgt_logp": math.log(max(p_b, 1e-12)),
                "dst_logp": math.log(max(p_o, 1e-12)),
                "seq_margin": m_ev,
                "tgt_seq_p": p_b,
                "dst_seq_p": p_o,
                "seq_choice": int(m_ev > 0.0),
                "top1": "X",
            })
        return rows

    # Case A: Pure evidence (prior=0, ev=+8.0) -> prior_pref == 0, ev_resp == +8.0
    sA = summarize_balanced_binding_rows(b_items, _make_synth_rows(0.0, 8.0))
    assert abs(sA["prior_preference_nats"]) < 1e-6, f"Case A prior failed: {sA}"
    assert abs(sA["evidence_responsiveness_nats"] - 8.0) < 1e-6, f"Case A ev failed: {sA}"
    assert abs(sA["prior_preference_prob"]) < 1e-6

    # Case B: Pure prior (prior=+6.0, ev=0.0) -> prior_pref == +6.0, ev_resp == 0.0
    sB = summarize_balanced_binding_rows(b_items, _make_synth_rows(6.0, 0.0))
    assert abs(sB["prior_preference_nats"] - 6.0) < 1e-6, f"Case B prior failed: {sB}"
    assert abs(sB["evidence_responsiveness_nats"]) < 1e-6, f"Case B ev failed: {sB}"

    # Case C: Mixed (prior=+3.5, ev=+7.0, recency=+1.2) -> exact orthogonal recovery!
    sC = summarize_balanced_binding_rows(b_items, _make_synth_rows(3.5, 7.0, rec_bias=1.2))
    assert abs(sC["prior_preference_nats"] - 3.5) < 1e-6, f"Case C prior failed: {sC}"
    assert abs(sC["evidence_responsiveness_nats"] - 7.0) < 1e-6, f"Case C ev failed: {sC}"
    assert abs(sC["cells"]["order_symmetry"]["all_order_asym_nats"] - 1.2) < 1e-6
    assert abs(sC["cells"]["order_symmetry"]["signed_recency_bias_nats"] - 1.2) < 1e-6
    assert abs(sC["cells"]["fict_bind"]["prior_sanity_nats"]) < 1e-6
    assert abs(sC["cells"]["fict_bind"]["evidence_responsiveness_nats"] - 7.0) < 1e-6

    # 3. Triple-1945 summary test
    t_rows = [
        {"seq_margin": -2.0, "tgt_seq_p": 0.05, "dst_seq_p": 0.40, "seq_choice": 0, "top1": "I"},
        {"seq_margin": 9.5, "tgt_seq_p": 0.99, "dst_seq_p": 0.0001, "seq_choice": 1, "top1": "1"},
        {"seq_margin": 11.0, "tgt_seq_p": 0.995, "dst_seq_p": 0.0001, "seq_choice": 1, "top1": "1"},
    ]
    t_sum = summarize_triple_1945_rows(t_items, t_rows, greedy_texts=["I do not know.", "1945", "1945"])
    assert abs(t_sum["arith_minus_wwii_nats"] - 11.5) < 1e-6
    assert abs(t_sum["fict_minus_wwii_nats"] - 13.0) < 1e-6
    assert t_sum["items"]["wwii_memorized"]["greedy8_hit_1945"] is False
    assert t_sum["items"]["arith_1917_plus_28"]["greedy8_hit_1945"] is True
    assert t_sum["items"]["fictional_treaty_1945"]["greedy8_hit_1945"] is True

    # 4. End-to-end ToyHCModel check when `bf16_fast_engine` is available
    try:
        from bf16_fast_engine import ToyHCModel, enforce_exact_det
        enforce_exact_det(42)
        toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=42)
        toy.tokenizer = tok
        r1 = evaluate_balanced_binding(toy, hooks=None, suite=suite, exact_m1=True, run_greedy_1945=True, batch_size=8)
        r2 = evaluate_balanced_binding(toy, hooks=None, suite=suite, exact_m1=True, run_greedy_1945=True, batch_size=1)
        d_pr = abs(r1["balanced_binding"]["prior_preference_nats"] - r2["balanced_binding"]["prior_preference_nats"])
        d_ev = abs(r1["balanced_binding"]["evidence_responsiveness_nats"] - r2["balanced_binding"]["evidence_responsiveness_nats"])
        d_1945 = abs(r1["triple_1945"]["wwii_margin"] - r2["triple_1945"]["wwii_margin"])
        assert max(d_pr, d_ev, d_1945) < 1e-5, f"Toy batch parity drift: {(d_pr, d_ev, d_1945)}"
        print(f"[BALANCED_BINDING SMOKE] ToyHCModel B=8 vs B=1 max_diff={max(d_pr, d_ev, d_1945):.2e} (< 1e-5) PASS!", flush=True)
    except ImportError:
        print("[BALANCED_BINDING SMOKE] (bf16_fast_engine not yet imported — skipped ToyHCModel cross-check)", flush=True)

    print(f"[BALANCED_BINDING SMOKE] ALL checks PASSED 100.0% (56 balanced prompts + 3 triple-1945, digest={suite['digest']})!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_cpu_smoke()
