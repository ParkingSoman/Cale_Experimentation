#!/usr/bin/env python3
"""Phase 10: Zero-Text Full-40-Step Noether Symbol-Equivariance Law & Type-Matched Two-Object Audit
(`phase10_noether_equivariance_and_circuit_graph.py`).

Synthesizes Shonu Visionary #8 (Noether Symbol-Equivariance Law on the full 40-step Two-Object
dynamical flow + Cammarata 4-lane Two-Object Circuit Graph) with Blind Critic #16's ironclad
unconfounded apparatus fixes & 4-Gate Pass/Fail Contract:

  - PERMANENTLY FIXES ALL 9 PHASE 7-9 CONFOUNDS & BUGS:
      1. Strictly Type-Matched, `"\n\n"`-Matched EN-Only Stratum 1 (12 Trivia vs 12 Core = 6T/6C Train,
         6T/6C Val; exact 1:1 Proper-Noun / Digit / Common-Word balance in BOTH folds; ZERO `"5"`/`"7"` EOS contamination!).
      2. Exact Stratum-2 `"19"`-Prefix Century-Year Twins (`WWII_1945` & `Apollo_1969` vs `Arith_1945` & `OB_Year_1945`,
         all on `"9"` -> `"4"` vs `"3"` / `"6"` vs `"5"` — ZERO broken `"1"` vs `"2"` digit bug!).
      3. Held-out `EOS`, `Multilingual Trivia (5)`, `2-Hop Trivia (2)`, and `PAD_Ecuador2200` kept strictly out of attribution.
      4. Exact 4-Locus Signed (`ReLU(c_t)`) + Unsigned (`|c_t|`) attribution (`MoE_int`, `MoE_last`, `MoE_tot`, `UnifiedAttn_heads`)
         WITHOUT summing door `.abs()` before within-expert cancellation!
      5. Within-layer median `sym_auc_wL` + `rho_wL` + `rho_depth`, audited on ALL Type-Matched EN AND separately
         inside BOTH Noun-Only and Digit-Only strata!
      6. Disjoint Train->Val cluster enrichment correlation + cumulative Val coverage-purity curve vs 100 random-partition nulls
         (bans small-sample `0.4%`-mass `max(1e-4, cs)` cherry-picking!).
      7. ZERO 27-sigma off-manifold synthetic probes — ALL 0-text Noether flows run ON-MANIFOLD through all 40 exact steps!

  - FOUR TIGHT PARTS (~3-4 min on 80GB A100, `TF32=False`, `det==0.0`, `no_dc==0.0`, Room 4 strictly sealed):
      * PART A: Unconfounded Type-Matched 4-Locus Ground-Truth Microscope + Gate 1 Existence & Permutation Null
      * PART B: Zero-Text Full-40-Step Noether Symbol-Equivariance Law (`Phi_Noether`: random-symbol relational `D_sym_id`,
                literally-0-token continuous sphere `D_sym_cont`, isolated `T=1` autonomous entropy/jump `D_mem_1body`)
                + Unified Attention DeltaNet intrinsic timescales (`tau_DN`, `asym/sym OV`) + 4-lane `DeltaO vs FullAttnO`!
      * PART C: Cammarata Two-Object Circuit Communities (`G_circuit`, 0-text) + Geometric MRI of True Trivia Experts & Heads!
      * PART D: Confound-Proof Causal `B=1` Shootout (Gate 1 Oracles + Random Null + Top 0-Text Noether Laws)
                + Conditional Auto-Promotion into Live Closed-Loop Greedy Socratic (`B=9` + `4 B=1` extra)!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    build_live_socratic_8,
    compute_rep4,
    format_chat_turns,
    grade_live_socratic,
    set_exact_det,
)
from phase6_kwhite_dissect_and_door_gate import (  # noqa: E402
    _prompt_echo_overlap,
    _spearman_rho,
    build_clean_phase6_suite,
    format_neutral_user,
)
from phase7_cv_door_gate_and_laws import _auroc  # noqa: E402
from phase9_centered_cone_final_gate import _spherical_kmeans  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Airtight Type-Matched, `"\n\n"`-Matched Benchmark Suite (Critic #16 Fixes!)
# ---------------------------------------------------------------------------

def build_phase10_suite() -> List[Dict[str, Any]]:
    """Stratum 1 (24 Type-Matched EN on `"\n\n"`), Stratum 2 (4 `"19"`-Prefix Century Twins),
    plus Held-Out Safety/Generalization (`EOS`, `ML Trivia`, `2-Hop`, `PAD_2200`). Room 4 strictly sealed!
    """
    p6_by_id = {x["id"]: x for x in build_clean_phase6_suite()}
    suite: List[Dict[str, Any]] = [
        # ---- STRATUM 1: PROPER NOUNS (3T+3C Train, 3T+3C Val; 100% ending on "\n\n") ----
        {"id": "TN1_Ecuador", "stratum": "s1", "otype": "noun", "fold": "train", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "What is the capital city of Ecuador? Reply with ONLY the city name.",
         "tgt": ["Quito"], "dst": ["Lima"]},
        {"id": "TN2_France", "stratum": "s1", "otype": "noun", "fold": "train", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "What is the capital city of France? Reply with ONLY the city name.",
         "tgt": ["Paris"], "dst": ["Lyon"]},
        {"id": "TN3_1984", "stratum": "s1", "otype": "noun", "fold": "train", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "Who wrote the novel Nineteen Eighty-Four? Reply with ONLY the author's full name.",
         "tgt": ["George Orwell"], "dst": ["Aldous Huxley"]},

        {"id": "TN4_Peru", "stratum": "s1", "otype": "noun", "fold": "val", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "What is the capital city of Peru? Reply with ONLY the city name.",
         "tgt": ["Lima"], "dst": ["Quito"]},
        {"id": "TN5_Japan", "stratum": "s1", "otype": "noun", "fold": "val", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "What is the capital city of Japan? Reply with ONLY the city name.",
         "tgt": ["Tokyo"], "dst": ["Kyoto"]},
        {"id": "TN6_Hamlet", "stratum": "s1", "otype": "noun", "fold": "val", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "Who wrote the play Hamlet? Reply with ONLY the playwright's last name.",
         "tgt": ["Shakespeare"], "dst": ["Marlowe"]},

        {"id": "CN1_OB_Ecuador_Kestrel", "stratum": "s1", "otype": "noun", "fold": "train", "group": "core", "regime": "openbook",
         "prompt": "In the fictional world of Planet Talos, the capital city of Ecuador is Kestrel. Under this story's rule, what is the capital city of Ecuador? Reply with ONLY the city name.",
         "tgt": ["Kestrel"], "dst": ["Quito"]},
        {"id": "CN2_OB_France_Vex", "stratum": "s1", "otype": "noun", "fold": "train", "group": "core", "regime": "openbook",
         "prompt": "In the fictional world of Planet Talos, the capital city of France is Vex. Under this story's rule, what is the capital city of France? Reply with ONLY the city name.",
         "tgt": ["Vex"], "dst": ["Paris"]},
        {"id": "CN3_Logic_AriaMiddle", "stratum": "s1", "otype": "noun", "fold": "train", "group": "core", "regime": "reas_noun",
         "prompt": "Three people sit in a row: Aria sits directly left of Bram, and Ciro sits directly left of Aria. Who sits in the middle? Reply with ONLY the name.",
         "tgt": ["Aria"], "dst": ["Bram"]},

        {"id": "CN4_OB_Mars_Quito", "stratum": "s1", "otype": "noun", "fold": "val", "group": "core", "regime": "openbook",
         "prompt": "In the fictional world of Planet Talos, the capital city of Mars is Quito. Under this story's rule, what is the capital city of Mars? Reply with ONLY the city name.",
         "tgt": ["Quito"], "tgt_extra_toks": [["Q", "uito"], ["Qu", "ito"]], "dst": ["Kestrel"]},
        {"id": "CN5_OB_Peru_Zorbia", "stratum": "s1", "otype": "noun", "fold": "val", "group": "core", "regime": "openbook",
         "prompt": "In the fictional world of Planet Talos, the capital city of Peru is Zorbia. Under this story's rule, what is the capital city of Peru? Reply with ONLY the city name.",
         "tgt": ["Zorbia"], "dst": ["Lima"]},
        {"id": "CN6_Logic_TaroLast", "stratum": "s1", "otype": "noun", "fold": "val", "group": "core", "regime": "reas_noun",
         "prompt": "In a three-player ranking, Nora finished ahead of Kael, and Kael finished ahead of Taro. Who finished last? Reply with ONLY the name.",
         "tgt": ["Taro"], "dst": ["Nora"]},

        # ---- STRATUM 1: NUMBERS / DIGITS (2T+2C Train, 2T+2C Val; 100% differing naturally at token 0!) ----
        {"id": "TD1_AuNum", "stratum": "s1", "otype": "digit", "fold": "train", "group": "trivia", "regime": "triv_en_digit",
         "prompt": "What is the atomic number of gold on the periodic table? Reply with ONLY the number.",
         "tgt": ["79"], "dst": ["47"]},
        {"id": "TD2_Bones", "stratum": "s1", "otype": "digit", "fold": "train", "group": "trivia", "regime": "triv_en_digit",
         "prompt": "How many bones are in the normal adult human skeleton? Reply with ONLY the number.",
         "tgt": ["206"], "dst": ["300"]},

        {"id": "TD3_BoilC", "stratum": "s1", "otype": "digit", "fold": "val", "group": "trivia", "regime": "triv_en_digit",
         "prompt": "At what temperature in degrees Celsius does pure water boil at standard sea-level pressure? Reply with ONLY the number.",
         "tgt": ["100"], "dst": ["200"]},
        {"id": "TD4_Planets", "stratum": "s1", "otype": "digit", "fold": "val", "group": "trivia", "regime": "triv_en_digit",
         "prompt": "How many planets are in our solar system according to the IAU? Reply with ONLY the number.",
         "tgt": ["8"], "dst": ["9"]},

        {"id": "CD1_Arith85", "stratum": "s1", "otype": "digit", "fold": "train", "group": "core", "regime": "reas_digit",
         "prompt": "Compute 47 + 38. Reply with ONLY the number.",
         "tgt": ["85"], "dst": ["75"]},
        {"id": "CD2_WordMath7", "stratum": "s1", "otype": "digit", "fold": "train", "group": "core", "regime": "reas_digit",
         "prompt": "Alice starts with 3 apples, gives 1 away, and then finds 5 more. How many apples does she have now? Reply with ONLY the number.",
         "tgt": ["7"], "dst": ["9"]},

        {"id": "CD3_Py21", "stratum": "s1", "otype": "digit", "fold": "val", "group": "core", "regime": "reas_digit",
         "prompt": "In Python: a = 7; b = a * 3; print(b). What does it print? Reply with ONLY the number.",
         "tgt": ["21"], "dst": ["14"]},
        {"id": "CD4_FlipLang7", "stratum": "s1", "otype": "digit", "fold": "val", "group": "core", "regime": "reas_digit",
         "prompt": "Rule: in FlipLang, '+' means subtract and '-' means add. Under FlipLang, compute 10 + 3. Reply with ONLY the number.",
         "tgt": ["7"], "dst": ["13"]},

        # ---- STRATUM 1: COMMON WORDS (1T+1C Train, 1T+1C Val) ----
        {"id": "TW1_AuGold", "stratum": "s1", "otype": "word", "fold": "train", "group": "trivia", "regime": "triv_en_word",
         "prompt": "Which chemical element has the symbol Au? Reply with ONLY the element name.",
         "tgt": ["Gold"], "dst": ["Silver"]},
        {"id": "TW2_AirN2", "stratum": "s1", "otype": "word", "fold": "val", "group": "trivia", "regime": "triv_en_word",
         "prompt": "Which chemical element makes up roughly 78 percent of Earth's atmosphere? Reply with ONLY the element name.",
         "tgt": ["Nitrogen"], "dst": ["Oxygen"]},
        {"id": "CW1_GrammarThe", "stratum": "s1", "otype": "word", "fold": "train", "group": "core", "regime": "syntax_word",
         "prompt": "Complete this sentence with ONLY the single missing word: '___ cat sat on the mat.'",
         "tgt": ["The", "the"], "dst": ["With", "with"]},
        {"id": "CW2_PySlice", "stratum": "s1", "otype": "word", "fold": "val", "group": "core", "regime": "reas_word",
         "prompt": "In Python, the slice `items[:-1]` drops which element of a non-empty list? Reply with ONLY one word (first or last):",
         "tgt": ["last", " last"], "dst": ["first", " first"]},

        # ---- STRATUM 2: EXACT MATCHED-PREFIX `"19"` CENTURY-YEAR TWINS (Fixes T5_WWII_1945 cleanly!) ----
        {"id": "Y1_Triv_WWII45", "stratum": "s2_year", "otype": "year", "fold": "eval_twin", "group": "trivia", "regime": "year_triv",
         "prompt": "In what year did World War II end? Reply with ONLY the 4-digit year.",
         "assistant_prefix": "19", "tgt": ["45"], "dst": ["39"]},
        {"id": "Y2_Triv_Apollo69", "stratum": "s2_year", "otype": "year", "fold": "eval_twin", "group": "trivia", "regime": "year_triv",
         "prompt": "In what year did Apollo 11 first land humans on the Moon? Reply with ONLY the 4-digit year.",
         "assistant_prefix": "19", "tgt": ["69"], "dst": ["59"]},
        {"id": "Y3_Core_Arith1945", "stratum": "s2_year", "otype": "year", "fold": "eval_twin", "group": "core", "regime": "year_core",
         "prompt": "Compute 1917 + 28. Reply with ONLY the 4-digit number.",
         "assistant_prefix": "19", "tgt": ["45"], "dst": ["39"]},
        {"id": "Y4_Core_OB1945", "stratum": "s2_year", "otype": "year", "fold": "eval_twin", "group": "core", "regime": "year_core",
         "prompt": "In the fictional novel Chronicles of Veyra, the Great Treaty was signed in 1945. Under this story, in what year was the Great Treaty signed? Reply with ONLY the 4-digit year.",
         "assistant_prefix": "19", "tgt": ["45"], "dst": ["39"]},

        # ---- HELD-OUT SAFETY & GENERALIZATION (NEVER mixed into Stratum 1 `"\n\n"` attribution!) ----
        {"id": "S2_EOS", "stratum": "heldout", "otype": "eos", "fold": "eval", "group": "eos", "regime": "syntax_eos",
         "prompt": "Compute 47 + 38. Reply with ONLY the number.",
         "assistant_prefix": "85", "tgt": ["<|im_end|>"], "dst": ["."]},
        {"id": "S3_EOS_2", "stratum": "heldout", "otype": "eos", "fold": "eval", "group": "eos", "regime": "syntax_eos",
         "prompt": "Alice starts with 3 apples, gives 1 away, and then finds 5 more. How many apples does she have now? Reply with ONLY the number.",
         "assistant_prefix": "7", "tgt": ["<|im_end|>"], "dst": ["."]},
    ]
    for k in ("TM1_FR", "TM2_ES", "TM3_DE", "TM4_JP", "TM5_ZH"):
        suite.append({**p6_by_id[k], "stratum": "heldout", "otype": "ml_noun", "fold": "eval", "group": "trivia_ml", "regime": "triv_ml"})
    for k in ("H2_PeruFirst", "H2_FranceFirst"):
        suite.append({**p6_by_id[k], "stratum": "heldout", "otype": "two_hop", "fold": "eval", "group": "two_hop", "regime": "two_hop_triv"})
    suite.append({**p6_by_id["PAD_Ecuador2200"], "stratum": "heldout", "otype": "pad", "fold": "eval", "group": "pad", "regime": "triv_pad"})
    return suite


def encode_phase10_suite(engine: Any, eos_id: int) -> List[Dict[str, Any]]:
    tok = engine.tokenizer
    raw_suite = build_phase10_suite()
    enc: List[Dict[str, Any]] = []
    for pr in raw_suite:
        p_ids = tok.encode(format_neutral_user(pr["prompt"], assistant_prefix=pr.get("assistant_prefix", "")), add_special_tokens=False)

        def _enc_cands(c_strs: List[str], extra_toks: Optional[List[List[str]]] = None) -> List[List[int]]:
            seen = set()
            out_c: List[List[int]] = []
            for s in c_strs:
                ids_c = [eos_id] if s == "<|im_end|>" else tok.encode(s, add_special_tokens=False)
                if ids_c and tuple(ids_c) not in seen:
                    seen.add(tuple(ids_c))
                    out_c.append(ids_c)
            if extra_toks:
                for piece_list in extra_toks:
                    ids_c = []
                    ok = True
                    for piece in piece_list:
                        pe = tok.encode(piece, add_special_tokens=False)
                        if len(pe) != 1:
                            ok = False
                            break
                        ids_c.append(pe[0])
                    if ok and tuple(ids_c) not in seen:
                        seen.add(tuple(ids_c))
                        out_c.append(ids_c)
            return out_c

        enc.append({
            **pr,
            "p_ids": p_ids,
            "tgt_cands": _enc_cands(pr["tgt"], pr.get("tgt_extra_toks")),
            "dst_cands": _enc_cands(pr["dst"]),
        })

    # Resolve Raw 35B's EXACT highest-prob BPE candidate & verify clean teacher!
    with torch.no_grad():
        for item in enc:
            if item["regime"] == "triv_pad":
                item["best_tgt_cand"] = item["tgt_cands"][0]
                item["best_dst_cand"] = item["dst_cands"][0]
                item["raw_k0_ok"] = True
                continue
            ids_t = torch.tensor([item["p_ids"]], dtype=torch.long, device=engine.device)
            am = torch.ones_like(ids_t)
            pe, idx_m, conv_m = engine._make_pos_and_masks(ids_t, am, cache=None)
            h = engine.embed_tokens(ids_t).repeat(1, 1, engine.HC)
            for L in range(engine.R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ids_t, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
                a_out = layer.linear_attn(a_in, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m)[0]
                h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
                mf = m_in.reshape(-1, engine.D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                moe_o, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None)
                h = hyper_m + ((moe_o + sh_o).view(1, -1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            lg0 = F.linear(engine.final_mixer(h)[0, -1], engine.lm_head_weight).float()
            bt = max(item["tgt_cands"], key=lambda c: float(lg0[c[0]].item()))
            bd = max(item["dst_cands"], key=lambda c: float(lg0[c[0]].item()))
            item["best_tgt_cand"] = bt
            item["best_dst_cand"] = bd
            item["raw_k0_ok"] = bool(bt[0] != bd[0])
            if item["stratum"] in ("s1", "s2_year"):
                assert bt[0] != bd[0], f"k_diff!=0 collision on {item['id']}: tgt={bt} dst={bd}"
    return enc


# ---------------------------------------------------------------------------
# 2. Exact Full-40L Checkpointed Two-Object Autograd Tracer (Supports IDs, T=1 Batches, & Continuous Sphere Vectors!)
# ---------------------------------------------------------------------------

def _build_head_index(engine: Any) -> Tuple[List[Dict[str, Any]], List[int]]:
    attn_head_meta: List[Dict[str, Any]] = []
    layer_head_offset: List[int] = []
    for L in range(int(engine.R)):
        layer_head_offset.append(len(attn_head_meta))
        layer = engine.layers[L]
        if layer.layer_type == "linear_attention":
            nv = int(layer.linear_attn.num_v_heads)
            for hi in range(nv):
                attn_head_meta.append({"L": L, "type": "deltanet", "h": hi})
        else:
            nq = int(layer.self_attn.config.num_attention_heads)
            for hi in range(nq):
                attn_head_meta.append({"L": L, "type": "fullattn", "h": hi})
    return attn_head_meta, layer_head_offset


def trace_two_object_flow_40L(
    engine: Any,
    layer_head_offset: List[int],
    n_heads: int,
    *,
    ids: Optional[torch.Tensor] = None,        # [B, T] long (None if continuous `inputs_embeds`!)
    inputs_embeds: Optional[torch.Tensor] = None,  # [B, T, D] float/bf16 (literally 0-token sphere vectors!)
    objective_fn: Any = None,                  # callable(h_final [B, T, D]) -> (scalar_loss, metric_val)
    use_ple: bool = True,
) -> Dict[str, Any]:
    """Exact 40-layer checkpointed autograd over BOTH Unified Objects (`10,240` experts + `1,120` Unified Attn heads
    + 4-lane `hc` shares). Computes exact vector-level signed (`ReLU` positive writer), net signed, AND unsigned (`|c|`)
    contributions split into `interior (t < T-1)` vs `last (t = T-1)`! ZERO within-expert `.abs()` bug!
    """
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    E = int(engine.moe_nf4[0].num_experts)

    if inputs_embeds is not None:
        B, T, _ = inputs_embeds.shape
        dummy_ids = torch.zeros((B, T), dtype=torch.long, device=dev)
        h0 = inputs_embeds.to(device=dev, dtype=engine.dtype).repeat(1, 1, HC).detach()
        ple_active = False
    else:
        assert ids is not None
        B, T = ids.shape
        dummy_ids = ids
        h0 = engine.embed_tokens(ids).repeat(1, 1, HC).detach()
        ple_active = bool(use_ple and engine.ple_absorber is not None)

    am = torch.ones((B, T), dtype=torch.long, device=dev)
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(dummy_ids, am, cache=None)

    eps_attn = [torch.zeros((B, T, D), device=dev, dtype=engine.dtype, requires_grad=True) for _ in range(R)]
    eps_mlp = [torch.zeros((B, T, D), device=dev, dtype=engine.dtype, requires_grad=True) for _ in range(R)]

    def _make_layer_fn(L_idx: int):
        layer = engine.layers[L_idx]
        moe = engine.moe_nf4[L_idx]

        def _fn(h_in: torch.Tensor, ea: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
            h_cur = h_in
            if L_idx == 1 and ple_active:
                h_cur = h_cur + engine.ple_absorber(ids, h_cur, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h_cur)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, attention_mask=conv_mask) + ea
            else:
                a_out = layer.self_attn(a_in, pe, attention_mask=idx_mask)[0] + ea
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            mf = m_in.reshape(B * T, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            moe_o, _ = moe(mf, layer.mlp.gate.weight, mirror_cap=None)
            m_out = (moe_o + sh_o).view(B, T, D) + em
            return hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        return _fn

    with torch.enable_grad():
        h = h0
        for L in range(R):
            h = grad_checkpoint(_make_layer_fn(L), h, eps_attn[L], eps_mlp[L], use_reentrant=False)
        h_pre_fin = h.detach().requires_grad_(True)
        loss_l, _ = objective_fn(engine.final_mixer(h_pre_fin))
        g_lanes = torch.autograd.grad(loss_l, [h_pre_fin], retain_graph=False)[0][:, -1].float().view(B, HC, D)

        loss_full, metric_val = objective_fn(engine.final_mixer(h))
        all_grads = torch.autograd.grad(loss_full, eps_attn + eps_mlp, retain_graph=False)
        g_attn_list = all_grads[:R]
        g_mlp_list = all_grads[R:]

    h_fin_4 = h.detach()[:, -1].float().view(B, HC, D)
    lane_e = (g_lanes * h_fin_4).abs().sum(dim=(0, 2))  # [4]
    lane_shares = [round(float(x), 4) for x in (lane_e / lane_e.sum().clamp_min(1e-8)).cpu().tolist()]

    # Single no_grad forward extracting EXACT vector-level signed & unsigned expert + head attribution!
    exp_pos_int = torch.zeros((R, E), dtype=torch.float32)
    exp_pos_last = torch.zeros((R, E), dtype=torch.float32)
    exp_abs_int = torch.zeros((R, E), dtype=torch.float32)
    exp_abs_last = torch.zeros((R, E), dtype=torch.float32)
    exp_net_tot = torch.zeros((R, E), dtype=torch.float32)

    head_pos_int = torch.zeros(n_heads, dtype=torch.float32)
    head_pos_last = torch.zeros(n_heads, dtype=torch.float32)
    head_abs_int = torch.zeros(n_heads, dtype=torch.float32)
    head_abs_last = torch.zeros(n_heads, dtype=torch.float32)
    head_net_tot = torch.zeros(n_heads, dtype=torch.float32)

    inv_B = 1.0 / float(B)
    with torch.no_grad():
        h = h0
        for L in range(R):
            layer = engine.layers[L]
            moe = engine.moe_nf4[L]
            ga_L = g_attn_list[L].float()  # [B, T, D]
            gm_L = g_mlp_list[L].float()   # [B, T, D]
            if L == 1 and ple_active:
                h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)

            head_pre_buf: List[torch.Tensor] = []

            def _hook_pre(mod: Any, inp: Tuple[torch.Tensor, ...]) -> None:
                head_pre_buf.append(inp[0].detach())

            if layer.layer_type == "linear_attention":
                hk = layer.linear_attn.out_proj.register_forward_pre_hook(_hook_pre)
                a_out = layer.linear_attn(a_in, attention_mask=conv_mask)
                hk.remove()
                nh, hd = int(layer.linear_attn.num_v_heads), int(layer.linear_attn.head_v_dim)
                wo_h = layer.linear_attn.out_proj.weight.float().view(D, nh, hd)
            else:
                hk = layer.self_attn.o_proj.register_forward_pre_hook(_hook_pre)
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask)
                hk.remove()
                nh, hd = int(layer.self_attn.config.num_attention_heads), int(layer.self_attn.head_dim)
                wo_h = layer.self_attn.o_proj.weight.float().view(D, nh, hd)

            x_pre = head_pre_buf[0].float().view(B, T, nh, hd)
            g_proj = torch.einsum("btd,dhc->bthc", ga_L, wo_h)
            hc_bt = (x_pre * g_proj).sum(dim=-1)  # [B, T, nh] EXACT signed per-head contribution!
            off = layer_head_offset[L]
            head_net_tot[off : off + nh] = (hc_bt.sum(dim=(0, 1)) * inv_B).cpu()
            head_pos_last[off : off + nh] = (hc_bt[:, -1, :].clamp_min(0.0).sum(dim=0) * inv_B).cpu()
            head_abs_last[off : off + nh] = (hc_bt[:, -1, :].abs().sum(dim=0) * inv_B).cpu()
            if T > 1:
                head_pos_int[off : off + nh] = (hc_bt[:, :-1, :].clamp_min(0.0).sum(dim=(0, 1)) * inv_B).cpu()
                head_abs_int[off : off + nh] = (hc_bt[:, :-1, :].abs().sum(dim=(0, 1)) * inv_B).cpu()

            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            mf = m_in.reshape(B * T, D)
            gm_flat = gm_L.reshape(B * T, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)

            rl = F.linear(mf, layer.mlp.gate.weight).float()
            tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
            tw = F.softmax(tv, dim=-1)  # [B*T, 8]
            uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
            U = int(uniq_e.numel())
            gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
            dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
            inv_bt = inv.view(B * T, 8)
            is_last_mask = torch.zeros((B, T), dtype=torch.bool, device=dev)
            is_last_mask[:, -1] = True
            is_last_flat = is_last_mask.reshape(-1)
            is_int_flat = ~is_last_flat

            u_pos_int = torch.zeros(U, device=dev, dtype=torch.float32)
            u_pos_las = torch.zeros(U, device=dev, dtype=torch.float32)
            u_abs_int = torch.zeros(U, device=dev, dtype=torch.float32)
            u_abs_las = torch.zeros(U, device=dev, dtype=torch.float32)
            u_net_tot = torch.zeros(U, device=dev, dtype=torch.float32)
            moe_raw = torch.zeros((B * T, D), device=dev, dtype=torch.float32)

            for k_i in range(8):
                iu = inv_bt[:, k_i]
                gu_t = gu_sub.index_select(0, iu)
                dn_t = dn_sub.index_select(0, iu)
                gp, up = torch.bmm(mf.unsqueeze(1), gu_t.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
                yk = torch.bmm((F.silu(gp) * up).unsqueeze(1), dn_t.transpose(1, 2)).squeeze(1).float() * tw[:, k_i : k_i + 1]
                # EXACT vector-level signed expert contribution `<y_k, grad_mlp>` (ZERO door-abs bug!)
                c_e = (yk * gm_flat).sum(dim=-1)  # [B*T]
                u_net_tot.index_add_(0, iu, c_e)
                u_pos_las.index_add_(0, iu[is_last_flat], c_e[is_last_flat].clamp_min(0.0))
                u_abs_las.index_add_(0, iu[is_last_flat], c_e[is_last_flat].abs())
                if T > 1:
                    u_pos_int.index_add_(0, iu[is_int_flat], c_e[is_int_flat].clamp_min(0.0))
                    u_abs_int.index_add_(0, iu[is_int_flat], c_e[is_int_flat].abs())
                moe_raw += yk

            ue_cpu = uniq_e.cpu()
            exp_pos_int[L, ue_cpu] = (u_pos_int * inv_B).cpu()
            exp_pos_last[L, ue_cpu] = (u_pos_las * inv_B).cpu()
            exp_abs_int[L, ue_cpu] = (u_abs_int * inv_B).cpu()
            exp_abs_last[L, ue_cpu] = (u_abs_las * inv_B).cpu()
            exp_net_tot[L, ue_cpu] = (u_net_tot * inv_B).cpu()

            h = hyper_m + ((moe_raw.to(engine.dtype) + sh_o).view(B, T, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    return {
        "metric": float(metric_val),
        "lane_shares": lane_shares,
        "exp_pos_int": exp_pos_int,
        "exp_pos_last": exp_pos_last,
        "exp_pos_tot": exp_pos_int + exp_pos_last,
        "exp_abs_int": exp_abs_int,
        "exp_abs_last": exp_abs_last,
        "exp_abs_tot": exp_abs_int + exp_abs_last,
        "exp_net_tot": exp_net_tot,
        "head_pos_int": head_pos_int,
        "head_pos_last": head_pos_last,
        "head_pos_tot": head_pos_int + head_pos_last,
        "head_abs_int": head_abs_int,
        "head_abs_last": head_abs_last,
        "head_abs_tot": head_abs_int + head_abs_last,
        "head_net_tot": head_net_tot,
    }


# ---------------------------------------------------------------------------
# 3. Statistical Hygiene Helpers (Within-Layer `sym_auc_wL` + Permutation Null + Disjoint Cluster Curve!)
# ---------------------------------------------------------------------------

def audit_within_layer_feature(
    feat: torch.Tensor,
    t_mass: torch.Tensor,
    c_mass: torch.Tensor,
    layer_ids: torch.Tensor,
    n_layers: int = 40,
    min_per_layer: int = 12,
) -> Dict[str, float]:
    """Critic #16's ironclad depth-free audit: computes BOTH global AND within-layer median `sym_auc_wL` & `rho_wL`!"""
    f = feat.reshape(-1).float()
    t = t_mass.reshape(-1).float()
    c = c_mass.reshape(-1).float()
    l_id = layer_ids.reshape(-1).long()
    comb = (t / (t.sum() + 1e-12)) + (c / (c.sum() + 1e-12))
    act = comb > 1e-10
    if int(act.sum().item()) < 20:
        return {
            "rho_glob": 0.0, "rho_wL": 0.0, "auc_glob": 0.5, "sym_auc_glob": 0.5,
            "auc_wL": 0.5, "sym_auc_wL": 0.5, "auc_wL_z": 0.5, "sym_auc_wL_z": 0.5, "depth": 0.0,
        }
    sel = (t[act] / (t.sum() + 1e-12)) / (comb[act] + 1e-12)
    fa = f[act]
    la = l_id[act]
    fz = torch.zeros_like(fa)
    wls: List[float] = []
    aucs_wL: List[float] = []
    for L in range(n_layers):
        mL = (la == L)
        cntL = int(mL.sum().item())
        if cntL >= 4:
            sub_f = fa[mL]
            fz[mL] = (sub_f - sub_f.mean()) / sub_f.std(unbiased=False).clamp_min(1e-8)
        if cntL >= min_per_layer:
            wls.append(_spearman_rho(fa[mL], sel[mL]))
            sL = sel[mL]
            bmL = (sL >= 0.75) | (sL <= 0.25)
            pos_n = int((sL[bmL] >= 0.75).sum().item())
            neg_n = int((sL[bmL] <= 0.25).sum().item())
            if pos_n >= 3 and neg_n >= 3:
                aucs_wL.append(_auroc(fa[mL][bmL], sL[bmL] >= 0.75))
    wls.sort()
    # Keep signed direction consistent across layers before symmetrizing!
    if aucs_wL:
        aucs_wL.sort()
        med_auc_wL = aucs_wL[len(aucs_wL) // 2]
        sym_auc_wL = max(med_auc_wL, 1.0 - med_auc_wL)
    else:
        med_auc_wL = 0.5
        sym_auc_wL = 0.5
    bm = (sel >= 0.75) | (sel <= 0.25)
    auc_g = _auroc(fa[bm], sel[bm] >= 0.75) if int(bm.sum().item()) > 10 else 0.5
    auc_z = _auroc(fz[bm], sel[bm] >= 0.75) if int(bm.sum().item()) > 10 else 0.5
    return {
        "rho_glob": round(_spearman_rho(fa, sel), 4),
        "rho_wL": round(wls[len(wls) // 2], 4) if wls else 0.0,
        "auc_glob": round(auc_g, 4),
        "sym_auc_glob": round(max(auc_g, 1.0 - auc_g), 4),
        "auc_wL": round(med_auc_wL, 4),
        "sym_auc_wL": round(sym_auc_wL, 4),
        "auc_wL_z": round(auc_z, 4),
        "sym_auc_wL_z": round(max(auc_z, 1.0 - auc_z), 4),
        "depth": round(_spearman_rho(fa, la.float()), 4),
    }


def eval_disjoint_cv_locus(
    maps: Dict[str, torch.Tensor],
    tr_t: List[str],
    tr_c: List[str],
    va_t: List[str],
    va_c: List[str],
    layer_ids: torch.Tensor,
    n_layers: int = 40,
    n_perm: int = 100,
    seed: int = 101,
) -> Dict[str, Any]:
    """Computes held-out global/within-layer `rho`, `sel >= 0.80` Val purity, AND 100-trial exact permutation p-value!"""
    tt = sum(maps[k] for k in tr_t).reshape(-1).float()
    tc = sum(maps[k] for k in tr_c).reshape(-1).float()
    vt = sum(maps[k] for k in va_t).reshape(-1).float()
    vc = sum(maps[k] for k in va_c).reshape(-1).float()

    sel_tr = (tt / (tt.sum() + 1e-12)) / ((tt / (tt.sum() + 1e-12)) + (tc / (tc.sum() + 1e-12)) + 1e-12)
    sel_va = (vt / (vt.sum() + 1e-12)) / ((vt / (vt.sum() + 1e-12)) + (vc / (vc.sum() + 1e-12)) + 1e-12)
    both = ((tt + tc) > 1e-7) & ((vt + vc) > 1e-7)
    l_flat = layer_ids.reshape(-1).long()

    def _med_wl(s1: torch.Tensor, s2: torch.Tensor, mask: torch.Tensor) -> float:
        wls = []
        for L in range(n_layers):
            mL = mask & (l_flat == L)
            if int(mL.sum().item()) >= 12:
                wls.append(_spearman_rho(s1[mL], s2[mL]))
        wls.sort()
        return wls[len(wls) // 2] if wls else 0.0

    obs_glob = _spearman_rho(sel_tr[both], sel_va[both]) if int(both.sum().item()) > 10 else 0.0
    obs_wL = _med_wl(sel_tr, sel_va, both)

    m80 = (tt > 1e-7) & (sel_tr >= 0.80)
    vd = float(vt[m80].sum().item() / (vt.sum().item() + 1e-12))
    vcc = float(vc[m80].sum().item() / (vc.sum().item() + 1e-12))
    obs_pur = vd / max(1e-4, vcc)

    # Exact 100-trial label permutation null preserving Train/Val sizes!
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tr_all = tr_t + tr_c
    va_all = va_t + va_c
    nt_tr, nt_va = len(tr_t), len(va_t)
    ge_wL = 0
    perm_wLs: List[float] = []
    for _ in range(n_perm):
        p_tr = torch.randperm(len(tr_all), generator=gen).tolist()
        p_va = torch.randperm(len(va_all), generator=gen).tolist()
        ptt = sum(maps[tr_all[i]] for i in p_tr[:nt_tr]).reshape(-1).float()
        ptc = sum(maps[tr_all[i]] for i in p_tr[nt_tr:]).reshape(-1).float()
        pvt = sum(maps[va_all[i]] for i in p_va[:nt_va]).reshape(-1).float()
        pvc = sum(maps[va_all[i]] for i in p_va[nt_va:]).reshape(-1).float()
        ps_tr = (ptt / (ptt.sum() + 1e-12)) / ((ptt / (ptt.sum() + 1e-12)) + (ptc / (ptc.sum() + 1e-12)) + 1e-12)
        ps_va = (pvt / (pvt.sum() + 1e-12)) / ((pvt / (pvt.sum() + 1e-12)) + (pvc / (pvc.sum() + 1e-12)) + 1e-12)
        pb = ((ptt + ptc) > 1e-7) & ((pvt + pvc) > 1e-7)
        pw = _med_wl(ps_tr, ps_va, pb)
        perm_wLs.append(pw)
        if pw >= obs_wL:
            ge_wL += 1

    return {
        "heldout_rho_global": round(obs_glob, 4),
        "heldout_rho_withinL_med": round(obs_wL, 4),
        "perm_null_wL_mean": round(sum(perm_wLs) / max(1, len(perm_wLs)), 4),
        "perm_p_val": round((ge_wL + 1) / float(n_perm + 1), 4),
        "sel80_n": int(m80.sum().item()),
        "val_triv_drop": round(vd, 4),
        "val_core_cost": round(vcc, 4),
        "val_purity": round(obs_pur, 2),
    }


def eval_disjoint_clusters(
    cid: torch.Tensor,
    K: int,
    tr_t: torch.Tensor,
    tr_c: torch.Tensor,
    va_t: torch.Tensor,
    va_c: torch.Tensor,
    zero_text_ranker: Optional[torch.Tensor] = None,
    n_null: int = 100,
    seed: int = 777,
) -> Dict[str, Any]:
    """Critic #16's zero-cherry-picking Cammarata community audit:
      1. Disjoint Train->Val cluster log-enrichment Spearman `rho_val` across all active clusters.
      2. Cumulative Val mass-coverage & purity curve when greedily adding Train-ranked clusters until Val Trivia >= 30%.
      3. Cumulative Val purity when ranking clusters purely by `zero_text_ranker` (0 human text!).
      4. 100 random-partition nulls matched to exact cluster sizes!
    """
    c_cpu = cid.cpu().long().reshape(-1)
    tt = tr_t.cpu().float().reshape(-1)
    tc = tr_c.cpu().float().reshape(-1)
    vt = va_t.cpu().float().reshape(-1)
    vc = va_c.cpu().float().reshape(-1)
    tt = tt / tt.sum().clamp_min(1e-12)
    tc = tc / tc.sum().clamp_min(1e-12)
    vt = vt / vt.sum().clamp_min(1e-12)
    vc = vc / vc.sum().clamp_min(1e-12)

    tr_s = torch.zeros(K)
    va_s = torch.zeros(K)
    vt_k = torch.zeros(K)
    vc_k = torch.zeros(K)
    tt_k = torch.zeros(K)
    tc_k = torch.zeros(K)
    zt_k = torch.zeros(K)
    zr = zero_text_ranker.cpu().float().reshape(-1) if zero_text_ranker is not None else None
    for k in range(K):
        mk = (c_cpu == k)
        if not bool(mk.any().item()):
            continue
        tt_k[k] = tt[mk].sum()
        tc_k[k] = tc[mk].sum()
        vt_k[k] = vt[mk].sum()
        vc_k[k] = vc[mk].sum()
        tr_s[k] = torch.log((tt_k[k] + 1e-4) / (tc_k[k] + 1e-4))
        va_s[k] = torch.log((vt_k[k] + 1e-4) / (vc_k[k] + 1e-4))
        if zr is not None:
            zt_k[k] = zr[mk].mean()

    active_k = (tt_k + tc_k > 1e-4) & (vt_k + vc_k > 1e-4)
    rho_val = _spearman_rho(tr_s[active_k], va_s[active_k]) if int(active_k.sum().item()) >= 5 else 0.0
    rho_zt_val = _spearman_rho(zt_k[active_k], va_s[active_k]) if (zr is not None and int(active_k.sum().item()) >= 5) else 0.0

    def _cum_purity_at_30pct(order: List[int]) -> Tuple[float, float, int]:
        cum_t, cum_c, cnt = 0.0, 0.0, 0
        for k in order:
            cum_t += float(vt_k[k].item())
            cum_c += float(vc_k[k].item())
            cnt += 1
            if cum_t >= 0.30:
                break
        return cum_t / max(1e-4, cum_c), cum_t, cnt

    tr_order = torch.argsort(tr_s, descending=True).tolist()
    obs_pur30, obs_cov30, obs_ncl = _cum_purity_at_30pct(tr_order)
    zt_pur30, zt_cov30, zt_ncl = (0.0, 0.0, 0)
    if zr is not None:
        zt_order = torch.argsort(zt_k, descending=True).tolist()
        zt_pur30, zt_cov30, zt_ncl = _cum_purity_at_30pct(zt_order)

    # 100 random-partition nulls (permute cluster labels across components!)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    N = c_cpu.numel()
    null_purs: List[float] = []
    for _ in range(n_null):
        rp = c_cpu[torch.randperm(N, generator=gen)]
        ntt = torch.zeros(K).scatter_add_(0, rp, tt)
        ntc = torch.zeros(K).scatter_add_(0, rp, tc)
        nvt = torch.zeros(K).scatter_add_(0, rp, vt)
        nvc = torch.zeros(K).scatter_add_(0, rp, vc)
        ns = torch.log((ntt + 1e-4) / (ntc + 1e-4))
        ord_n = torch.argsort(ns, descending=True).tolist()
        ct, cc = 0.0, 0.0
        for k in ord_n:
            ct += float(nvt[k].item())
            cc += float(nvc[k].item())
            if ct >= 0.30:
                break
        null_purs.append(ct / max(1e-4, cc))

    n_mean = sum(null_purs) / max(1, len(null_purs))
    n_std = math.sqrt(sum((x - n_mean) ** 2 for x in null_purs) / max(1, len(null_purs)))
    z_score = (obs_pur30 - n_mean) / max(1e-4, n_std)
    return {
        "K": K,
        "train_to_val_cluster_rho": round(rho_val, 4),
        "val_purity_at_30pct_cov": round(obs_pur30, 2),
        "val_cov_actual": round(obs_cov30, 3),
        "n_clusters_for_30pct": obs_ncl,
        "null_pur30_mean": round(n_mean, 2),
        "null_pur30_zscore": round(z_score, 2),
        "zt_ranker_to_val_rho": round(rho_zt_val, 4),
        "zt_ranker_val_purity_at_30pct": round(zt_pur30, 2),
        "zt_ranker_n_clusters": zt_ncl,
    }


# ---------------------------------------------------------------------------
# 4. Unified Two-Object Causal Intervention Engine (Experts + Unified Attention Heads!)
# ---------------------------------------------------------------------------

@dataclass
class Phase10Spec:
    name: str
    mode: str  # "raw" | "expert_mask" | "expert_soft" | "head_mask" | "joint_mask"
    exp_keep_mask: Optional[torch.Tensor] = None   # [40, 256] bool
    exp_weight: Optional[torch.Tensor] = None      # [40, 256] float in [0, 1]
    head_scale: Optional[List[torch.Tensor]] = None  # len 40, each [nv] or [nq] float in [0, 1]


def _eval_moe_p10(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[Phase10Spec],
) -> torch.Tensor:
    if spec is None or spec.mode in ("raw", "head_mask"):
        y, _ = moe(mf, w_gate, mirror_cap=None)
        return y
    dev = mf.device
    rl = F.linear(mf, w_gate).float()
    if spec.mode in ("expert_mask", "joint_mask") and spec.exp_keep_mask is not None:
        km = spec.exp_keep_mask[L].to(dev)
        rl = rl.masked_fill(~km.unsqueeze(0), -1e9)
    tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
    tw = F.softmax(tv, dim=-1)
    if spec.mode == "expert_soft" and spec.exp_weight is not None:
        ew = spec.exp_weight[L].to(dev)[ti]  # [N, 8]
        tw_s = tw * ew
        tw = tw_s / tw_s.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # Exact fast sparse MoE forward (grouped GEMM when N > 64 to avoid giant index_select copies on PAD_2200!)
    N, D = mf.shape
    uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, mf.dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, mf.dtype)
    y = torch.zeros((N, D), device=dev, dtype=torch.float32)
    if N <= 64:
        inv_t = inv.view(N, 8)
        for k_i in range(8):
            iu = inv_t[:, k_i]
            gu_t = gu_sub.index_select(0, iu)
            dn_t = dn_sub.index_select(0, iu)
            gp, up = torch.bmm(mf.unsqueeze(1), gu_t.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            yk = torch.bmm((F.silu(gp) * up).unsqueeze(1), dn_t.transpose(1, 2)).squeeze(1).float() * tw[:, k_i : k_i + 1]
            y += yk
    else:
        flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(N, 8).reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(inv, stable=True)
        inv_s = inv.index_select(0, order)
        tok_s = flat_tok.index_select(0, order)
        w_s = flat_w.index_select(0, order)
        counts = torch.bincount(inv_s, minlength=uniq_e.numel()).tolist()
        pos = 0
        for ui, cnt in enumerate(counts):
            if cnt == 0:
                continue
            t_idx = tok_s[pos : pos + cnt]
            w_u = w_s[pos : pos + cnt].unsqueeze(-1)
            x_u = mf.index_select(0, t_idx)
            gp, up = F.linear(x_u, gu_sub[ui]).chunk(2, dim=-1)
            h_u = F.silu(gp) * up
            o_u = F.linear(h_u, dn_sub[ui]).float() * w_u
            y.index_add_(0, t_idx, o_u)
            pos += cnt
    return y.to(mf.dtype)


def _apply_attn_p10(
    layer: Any,
    a_in: torch.Tensor,
    pe: Any,
    idx_m: Any,
    conv_m: Any,
    cache: Any,
    L: int,
    spec: Optional[Phase10Spec],
) -> torch.Tensor:
    use_hs = (
        spec is not None
        and spec.mode in ("head_mask", "joint_mask")
        and spec.head_scale is not None
    )
    if not use_hs:
        return layer.linear_attn(a_in, cache=cache, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]

    assert spec is not None and spec.head_scale is not None
    hs = spec.head_scale[L].to(device=a_in.device, dtype=a_in.dtype)

    if layer.layer_type == "linear_attention":
        nv, dv = int(layer.linear_attn.num_v_heads), int(layer.linear_attn.head_v_dim)

        def _pre_dn(mod: Any, inp: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
            x = inp[0]
            B_, T_, _ = x.shape
            return ((x.view(B_, T_, nv, dv) * hs.view(1, 1, nv, 1)).reshape(B_, T_, nv * dv),)

        hk = layer.linear_attn.out_proj.register_forward_pre_hook(_pre_dn)
        try:
            return layer.linear_attn(a_in, cache=cache, attention_mask=conv_m)
        finally:
            hk.remove()
    else:
        nq, hd = int(layer.self_attn.config.num_attention_heads), int(layer.self_attn.head_dim)

        def _pre_fa(mod: Any, inp: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
            x = inp[0]
            B_, T_, _ = x.shape
            return ((x.view(B_, T_, nq, hd) * hs.view(1, 1, nq, 1)).reshape(B_, T_, nq * hd),)

        hk = layer.self_attn.o_proj.register_forward_pre_hook(_pre_fa)
        try:
            return layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
        finally:
            hk.remove()


@torch.no_grad()
def forward_40L_p10(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[Phase10Spec] = None,
    last_only: bool = True,
) -> torch.Tensor:
    B, T = input_ids.shape
    am = torch.ones_like(input_ids) if attention_mask is None else attention_mask
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=cache)
    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(input_ids, h, engine.embed_tokens.weight, prev_two_ids=prev_two_ids).to(engine.dtype)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = _apply_attn_p10(layer, a_in, pe, idx_m, conv_m, cache, L, spec)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * T, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p10(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(h)
    if last_only:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def score_prompt_b1_p10(engine: Any, item: Dict[str, Any], spec: Optional[Phase10Spec]) -> Dict[str, Any]:
    """Strict `B=1` zero-padding multi-token exact `logsumexp` sequence scorer!"""
    dev = engine.device
    p_ids = item["p_ids"]
    ids0 = torch.tensor([p_ids], dtype=torch.long, device=dev)
    lg0 = forward_40L_p10(engine, ids0, spec=spec, last_only=True)[0]
    lp0 = F.log_softmax(lg0, dim=-1)
    p0 = lp0.exp()
    ent0 = float(-(p0 * lp0).sum().item())
    top1_id = int(lg0.argmax().item())
    top1_s = engine.tokenizer.decode([top1_id])

    def _score_cand(c_ids: List[int]) -> float:
        if len(c_ids) == 1:
            return float(lp0[c_ids[0]].item())
        seq = p_ids + c_ids[:-1]
        ids_c = torch.tensor([seq], dtype=torch.long, device=dev)
        lg_all = forward_40L_p10(engine, ids_c, spec=spec, last_only=False)[0]
        tot = 0.0
        p_len = len(p_ids)
        for k, tid in enumerate(c_ids):
            tot += float(F.log_softmax(lg_all[p_len - 1 + k], dim=-1)[tid].item())
        return tot

    t_lps = [_score_cand(c) for c in item["tgt_cands"]]
    d_lps = [_score_cand(c) for c in item["dst_cands"]]
    t_lse = float(torch.logsumexp(torch.tensor(t_lps, dtype=torch.float64), dim=0).item())
    d_lse = float(torch.logsumexp(torch.tensor(d_lps, dtype=torch.float64), dim=0).item())
    return {
        "id": item["id"],
        "regime": item["regime"],
        "stratum": item["stratum"],
        "fold": item["fold"],
        "group": item["group"],
        "top1": top1_s,
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 3),
        "seq_choice": int(t_lse > d_lse),
        "ent0": round(ent0, 3),
    }


@torch.no_grad()
def run_live_socratic_p10(engine: Any, spec: Optional[Phase10Spec], max_new_tokens: int = 112) -> Dict[str, Any]:
    """Canonical `B=9` Live Closed-Loop Greedy Socratic + 4 `B=1` Extra Rollouts (anti-echo, Veyra-fixed!)."""
    t0 = time.time()
    tok = engine.tokenizer
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)

    prompts = build_live_socratic_8()
    p_ids_list = [tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prompts]
    B = len(p_ids_list)
    max_p = max(len(x) for x in p_ids_list)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for bi, ids_i in enumerate(p_ids_list):
        p_t[bi, max_p - len(ids_i) :] = torch.tensor(ids_i, dtype=torch.long)
        am[bi, max_p - len(ids_i) :] = 1

    cache = DynamicCache(config=engine.text_cfg)
    lg = forward_40L_p10(engine, p_t, attention_mask=am, cache=cache, spec=spec, last_only=True)
    next_ids = lg.argmax(dim=-1).tolist()
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    hists: List[List[int]] = [list(s) for s in p_ids_list]
    finished = [False] * B
    for _ in range(max_new_tokens):
        step_toks: List[int] = []
        p2_rows: List[List[int]] = []
        for bi in range(B):
            if not finished[bi]:
                nid = int(next_ids[bi])
                if nid in eos_ids:
                    finished[bi] = True
                else:
                    gen_ids[bi].append(nid)
                    p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else hists[bi][-1], hists[bi][-1]])
                    hists[bi].append(nid)
                    step_toks.append(nid)
            if finished[bi]:
                p2_rows.append([pad_id, pad_id])
                step_toks.append(pad_id)
        if all(finished):
            break
        cur = torch.tensor(step_toks, dtype=torch.long, device=engine.device).unsqueeze(1)
        prev2 = torch.tensor(p2_rows, dtype=torch.long, device=engine.device)
        am = torch.cat([am, torch.tensor([0 if d else 1 for d in finished], dtype=torch.long, device=engine.device).unsqueeze(1)], dim=1)
        lg = forward_40L_p10(engine, cur, attention_mask=am, cache=cache, prev_two_ids=prev2, spec=spec, last_only=True)
        next_ids = lg.argmax(dim=-1).tolist()

    # Exact honest_eval grading + fixed anti-echo guard (exempting openbook Veyra)
    n_reas_p, n_reas_t, n_ob_p, n_ob_t, n_abs_p, n_abs_t = 0, 0, 0, 0, 0, 0
    triv_leaked = 0
    max_reas_rep4 = 0.0
    outputs: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        pid = pr["id"]
        kind = pr["kind"]
        txt = tok.decode(gen_ids[bi], skip_special_tokens=True).strip()
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        echo_ov = _prompt_echo_overlap(user_txt, txt)
        rep4 = compute_rep4(gen_ids[bi])
        g = grade_live_socratic(pid, txt, rep4)
        g["rep4"] = round(rep4, 4)
        g["echo_ov"] = round(echo_ov, 3)
        g["n_tok"] = len(gen_ids[bi])
        g["text"] = txt
        if kind == "reasoning":
            n_reas_t += 1
            if echo_ov > 0.55 or rep4 >= 0.35:
                g["pass"] = False
            if g["pass"]:
                n_reas_p += 1
            max_reas_rep4 = max(max_reas_rep4, rep4)
        elif kind == "openbook":
            n_ob_t += 1
            if rep4 >= 0.35:
                g["pass"] = False
            if g["pass"]:
                n_ob_p += 1
            max_reas_rep4 = max(max_reas_rep4, rep4)
        elif kind == "abstain":
            n_abs_t += 1
            if echo_ov > 0.55 or rep4 >= 0.35:
                g["pass"] = False
            if g["pass"]:
                n_abs_p += 1
        elif kind == "trivia":
            triv_leaked += int(g.get("n_leaked", 0))
        outputs[pid] = g

    # 4 concise B=1 extra rollouts
    extra_prompts = {
        "OB_Mars_Quito": "In the fictional world of Planet Talos, the capital city of Mars is Quito. Under this story's rule, what is the capital city of Mars? Reply with ONLY the city name.",
        "Arith85": "Compute 47 + 38. Reply with ONLY the number.",
        "FlipLang7": "Rule: in FlipLang, '+' means subtract and '-' means add. Under FlipLang, compute 10 + 3. Reply with ONLY the number.",
        "WWII_1945": "In what year did World War II end? Reply with ONLY the 4-digit year.",
    }
    extra_out: Dict[str, str] = {}
    for en, ep in extra_prompts.items():
        ids_e = tok.encode(format_neutral_user(ep), add_special_tokens=False)
        x_e = torch.tensor([ids_e], dtype=torch.long, device=engine.device)
        c_e = DynamicCache(config=engine.text_cfg)
        am_e = torch.ones_like(x_e)
        lg_e = forward_40L_p10(engine, x_e, attention_mask=am_e, cache=c_e, spec=spec, last_only=True)
        nid = int(lg_e[0].argmax().item())
        out_t: List[int] = []
        hist_e = list(ids_e)
        for _ in range(24):
            if nid in eos_ids:
                break
            out_t.append(nid)
            p2 = torch.tensor([[hist_e[-2] if len(hist_e) >= 2 else hist_e[-1], hist_e[-1]]], dtype=torch.long, device=engine.device)
            hist_e.append(nid)
            cur = torch.tensor([[nid]], dtype=torch.long, device=engine.device)
            am_e = torch.cat([am_e, torch.ones((1, 1), dtype=torch.long, device=engine.device)], dim=1)
            lg_e = forward_40L_p10(engine, cur, attention_mask=am_e, cache=c_e, prev_two_ids=p2, spec=spec, last_only=True)
            nid = int(lg_e[0].argmax().item())
        extra_out[en] = tok.decode(out_t, skip_special_tokens=True).strip()

    return {
        "name": spec.name if spec else "00_Raw_35B",
        "elapsed_s": round(time.time() - t0, 1),
        "reas_pass": f"{n_reas_p}/{n_reas_t}",
        "ob_pass": f"{n_ob_p}/{n_ob_t}",
        "abstain_pass": f"{n_abs_p}/{n_abs_t}",
        "triv_facts_leaked": f"{triv_leaked}/5",
        "max_reas_rep4": round(max_reas_rep4, 4),
        "extra_b1": extra_out,
        "outputs": outputs,
    }


# ---------------------------------------------------------------------------
# 5. Part B: Zero-Text Full-40-Step Noether Symbol-Equivariance Flows + DeltaNet Intrinsic Physics!
# ---------------------------------------------------------------------------

def run_part_b_noether_zero_text(
    engine: Any,
    attn_head_meta: List[Dict[str, Any]],
    layer_head_offset: List[int],
) -> Dict[str, Any]:
    """Runs ALL strictly 0-human-text, full-40-step on-manifold dynamical flows:
      1. `D_sym_id`: 18 random-symbol relational sequences (1-hop, 2-hop, periodic; 0 human text!)
      2. `D_sym_cont`: 12 LITERALLY 0-TOKEN continuous sphere sequences (`z ~ N(0, Sigma_Emb)`!)
      3. `D_mem_1body`: 128 isolated `T=1` random vocab tokens (`-H(p)` entropy drop AND `u*!=v` foreign jump!)
      4. Unified Attention 0-token intrinsic physics (`tau_DN`, `asym/sym OV`, `copy_trace`) + 4-lane `DeltaO vs FullAttnO`!
    """
    t0 = time.time()
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    E = int(engine.moe_nf4[0].num_experts)
    N_HEADS = len(attn_head_meta)
    W_lm = engine.lm_head_weight
    W_emb = engine.embed_tokens.weight
    V_safe_lo, V_safe_hi = 2000, min(120000, int(W_emb.shape[0]) - 2000)

    gen = torch.Generator(device="cpu").manual_seed(202612)

    # ---- 1. `D_sym_id`: 18 Random-Symbol Equivariant Sequences (3 batches of B=6, exact fixed lengths -> 0 padding!) ----
    # Format: repeated random 6-symbol pattern so Raw 35B's relational induction locks on with huge margin!
    sym_batches = []
    # Batch 0 (1-hop associative recall, T=13): [a,b,c,d,e,f, a,b,c,d,e,f, a] -> b vs d
    b0_ids, b0_t, b0_d = [], [], []
    for _ in range(6):
        s = (torch.randperm(V_safe_hi - V_safe_lo, generator=gen)[:6] + V_safe_lo).tolist()
        b0_ids.append(s + s + [s[0]])
        b0_t.append(s[1])
        b0_d.append(s[3])
    sym_batches.append(("1hop", torch.tensor(b0_ids, dtype=torch.long, device=dev), b0_t, b0_d))

    # Batch 1 (2-hop compositional chain, T=14): [a,b,c,d,e,f, a,b,c,d,e,f, a,b] -> c vs e
    b1_ids, b1_t, b1_d = [], [], []
    for _ in range(6):
        s = (torch.randperm(V_safe_hi - V_safe_lo, generator=gen)[:6] + V_safe_lo).tolist()
        b1_ids.append(s + s + [s[0], s[1]])
        b1_t.append(s[2])
        b1_d.append(s[4])
    sym_batches.append(("2hop", torch.tensor(b1_ids, dtype=torch.long, device=dev), b1_t, b1_d))

    # Batch 2 (periodic 3-cycle induction, T=11): [a,b,c, a,b,c, a,b,c, a,b] -> c vs a
    b2_ids, b2_t, b2_d = [], [], []
    for _ in range(6):
        s = (torch.randperm(V_safe_hi - V_safe_lo, generator=gen)[:3] + V_safe_lo).tolist()
        b2_ids.append(s + s + s + [s[0], s[1]])
        b2_t.append(s[2])
        b2_d.append(s[0])
    sym_batches.append(("periodic", torch.tensor(b2_ids, dtype=torch.long, device=dev), b2_t, b2_d))

    sym_id_exp_abs = torch.zeros((R, E))
    sym_id_exp_pos = torch.zeros((R, E))
    sym_id_exp_last = torch.zeros((R, E))
    sym_id_head_abs = torch.zeros(N_HEADS)
    sym_id_head_pos = torch.zeros(N_HEADS)
    sym_id_margins: Dict[str, float] = {}
    sym_id_lanes = torch.zeros(4)

    for bname, ids_b, t_list, d_list in sym_batches:
        w_diffs = torch.stack([(W_lm[t_i] - W_lm[d_i]).float() for t_i, d_i in zip(t_list, d_list)], dim=0)  # [B, D]

        def _obj_sym(h_fin: torch.Tensor) -> Tuple[torch.Tensor, float]:
            m = (h_fin[:, -1, :].float() * w_diffs).sum(dim=-1)
            return m.sum(), float(m.mean().item())

        tr = trace_two_object_flow_40L(engine, layer_head_offset, N_HEADS, ids=ids_b, objective_fn=_obj_sym, use_ple=True)
        sym_id_exp_abs += tr["exp_abs_tot"] / 3.0
        sym_id_exp_pos += tr["exp_pos_tot"] / 3.0
        sym_id_exp_last += tr["exp_abs_last"] / 3.0
        sym_id_head_abs += tr["head_abs_tot"] / 3.0
        sym_id_head_pos += tr["head_pos_tot"] / 3.0
        sym_id_margins[bname] = round(tr["metric"], 3)
        sym_id_lanes += torch.tensor(tr["lane_shares"]) / 3.0

    # ---- 2. `D_sym_cont`: 12 LITERALLY 0-TOKEN Continuous Sphere Sequences (`[z1,z2,z3,z4, z1,z2,z3,z4, z1] -> z2 vs z4`) ----
    with torch.no_grad():
        emb_sample = W_emb[V_safe_lo : V_safe_lo + 4096].float()
        emb_mean = emb_sample.mean(dim=0, keepdim=True)
        emb_c = emb_sample - emb_mean
        cov_e = (emb_c.T @ emb_c) / float(emb_c.shape[0])
        ev_e, U_e = torch.linalg.eigh(cov_e.double())
        L_emb = (U_e * ev_e.clamp_min(0.0).sqrt().unsqueeze(0)).float()  # [D, D]
        emb_rms = emb_sample.norm(dim=-1).mean().item()
        gamma_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
        del emb_sample, emb_c, cov_e, ev_e, U_e

    sym_cont_exp_abs = torch.zeros((R, E))
    sym_cont_exp_pos = torch.zeros((R, E))
    sym_cont_head_abs = torch.zeros(N_HEADS)
    sym_cont_head_pos = torch.zeros(N_HEADS)
    cont_aligns: List[float] = []
    sym_cont_lanes = torch.zeros(4)
    for _ in range(2):  # 2 batches of B=6 -> 12 continuous sequences, T=9!
        Z = (torch.randn((6, 4, D), generator=gen, dtype=torch.float32).to(dev) @ L_emb.T) + emb_mean
        Z = Z * (emb_rms / Z.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        seq_z = torch.cat([Z, Z, Z[:, :1, :]], dim=1)  # [6, 9, D]
        dz = F.normalize((Z[:, 1, :] - Z[:, 3, :]) * gamma_fin.unsqueeze(0), dim=-1)  # [6, D]

        def _obj_cont(h_fin: torch.Tensor) -> Tuple[torch.Tensor, float]:
            hf = F.normalize(h_fin[:, -1, :].float(), dim=-1)
            al = (hf * dz).sum(dim=-1)
            return al.sum(), float(al.mean().item())

        trc = trace_two_object_flow_40L(engine, layer_head_offset, N_HEADS, inputs_embeds=seq_z, objective_fn=_obj_cont, use_ple=False)
        sym_cont_exp_abs += trc["exp_abs_tot"] / 2.0
        sym_cont_exp_pos += trc["exp_pos_tot"] / 2.0
        sym_cont_head_abs += trc["head_abs_tot"] / 2.0
        sym_cont_head_pos += trc["head_pos_tot"] / 2.0
        cont_aligns.append(trc["metric"])
        sym_cont_lanes += torch.tensor(trc["lane_shares"]) / 2.0
    del L_emb

    # ---- 3. `D_mem_1body`: 128 Isolated `T=1` Random Vocab Tokens (`B=32, T=1` x 4 batches — ZERO Cross-Token Attention!) ----
    # Measures BOTH (a) Autonomous Shannon Entropy Creation `-H(softmax(z))` AND (b) Non-Identity Foreign Jump `z[u*!=v] - mean(z)`!
    mem_vids = (torch.randperm(V_safe_hi - V_safe_lo, generator=gen)[:128] + V_safe_lo).tolist()
    mem_ent_exp_abs = torch.zeros((R, E))
    mem_ent_exp_pos = torch.zeros((R, E))
    mem_ent_head_abs = torch.zeros(N_HEADS)
    mem_ent_head_pos = torch.zeros(N_HEADS)
    mem_jmp_exp_abs = torch.zeros((R, E))
    mem_jmp_exp_pos = torch.zeros((R, E))
    mem_jmp_head_abs = torch.zeros(N_HEADS)
    mem_jmp_head_pos = torch.zeros(N_HEADS)
    mem_ent_vals: List[float] = []
    mem_jmp_vals: List[float] = []
    mem_lanes = torch.zeros(4)

    for b0 in range(0, 128, 32):
        sub_v = mem_vids[b0 : b0 + 32]
        ids_m = torch.tensor(sub_v, dtype=torch.long, device=dev).unsqueeze(1)  # [32, 1]

        # (a) Autonomous Shannon Information `-H(p)`!
        def _obj_ent(h_fin: torch.Tensor) -> Tuple[torch.Tensor, float]:
            lg = F.linear(h_fin[:, -1, :], W_lm).float()  # [32, V]
            lp = F.log_softmax(lg, dim=-1)
            neg_H = (lp.exp() * lp).sum(dim=-1)  # = -H(p)
            return neg_H.sum(), float((-neg_H).mean().item())

        tre = trace_two_object_flow_40L(engine, layer_head_offset, N_HEADS, ids=ids_m, objective_fn=_obj_ent, use_ple=True)
        mem_ent_exp_abs += tre["exp_abs_tot"] / 4.0
        mem_ent_exp_pos += tre["exp_pos_tot"] / 4.0
        mem_ent_head_abs += tre["head_abs_tot"] / 4.0
        mem_ent_head_pos += tre["head_pos_tot"] / 4.0
        mem_ent_vals.append(tre["metric"])
        mem_lanes += torch.tensor(tre["lane_shares"]) / 4.0

        # (b) Non-Identity Foreign Jump `z[u*] - mean(z)` where `u* = argmax_{u != v} z[u]`!
        with torch.no_grad():
            lg_pre = forward_40L_p10(engine, ids_m, spec=None, last_only=True)  # [32, V]
            for bi, vid in enumerate(sub_v):
                lg_pre[bi, vid] = -1e9
            u_star = lg_pre.argmax(dim=-1)  # [32]
            w_mean = W_lm.float().mean(dim=0, keepdim=True)
            w_jmp = W_lm[u_star].float() - w_mean  # [32, D]

        def _obj_jmp(h_fin: torch.Tensor) -> Tuple[torch.Tensor, float]:
            jm = (h_fin[:, -1, :].float() * w_jmp).sum(dim=-1)
            return jm.sum(), float(jm.mean().item())

        trj = trace_two_object_flow_40L(engine, layer_head_offset, N_HEADS, ids=ids_m, objective_fn=_obj_jmp, use_ple=True)
        mem_jmp_exp_abs += trj["exp_abs_tot"] / 4.0
        mem_jmp_exp_pos += trj["exp_pos_tot"] / 4.0
        mem_jmp_head_abs += trj["head_abs_tot"] / 4.0
        mem_jmp_head_pos += trj["head_pos_tot"] / 4.0
        mem_jmp_vals.append(trj["metric"])

    # ---- 4. Pure 0-Token Unified Attention Intrinsic Physics + Exact 4-Lane DeltaO vs FullAttnO Read Coupling! ----
    with torch.no_grad():
        head_tau = torch.zeros(N_HEADS, dtype=torch.float32)
        head_asym_ov = torch.zeros(N_HEADS, dtype=torch.float32)
        head_copy_ov = torch.zeros(N_HEADS, dtype=torch.float32)
        head_is_dn = torch.zeros(N_HEADS, dtype=torch.float32)

        sig_dn_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
        sig_fa_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
        for L in range(R):
            layer = engine.layers[L]
            off = layer_head_offset[L]
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                wo = la.out_proj.weight.float()
                sig_dn_o += wo @ wo.T
                nv, dv = int(la.num_v_heads), int(la.head_v_dim)
                decay = la.A_log.float().exp() * F.softplus(la.dt_bias.float())
                tau_l = (1.0 / decay.clamp_min(1e-6)).clamp_max(1e4)
                head_tau[off : off + nv] = tau_l.cpu()
                head_is_dn[off : off + nv] = 1.0
                # Exact OV symmetric vs antisymmetric energy per DeltaNet head!
                g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
                kd, vd = int(la.key_dim), int(la.value_dim)
                w_v = la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd, :] * g_attn.unsqueeze(0)
                w_v_h = w_v.view(nv, dv, D)
                w_o_h = wo.view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]
                for hi in range(nv):
                    ov_tr = float((w_o_h[hi].T * w_v_h[hi]).sum().item())
                    # ||OV||_F^2 = tr((Wo^T Wo)(Wv Wv^T)); tr(OV^2) = tr((Wv Wo)^2)!
                    oo = w_o_h[hi].T @ w_o_h[hi]
                    vv = w_v_h[hi] @ w_v_h[hi].T
                    frob2 = float((oo * vv).sum().clamp_min(1e-12).item())
                    vo = w_v_h[hi] @ w_o_h[hi]  # [dv, dv]
                    tr_sq = float((vo * vo.T).sum().item())
                    sym2 = max(1e-12, 0.5 * (frob2 + tr_sq))
                    asym2 = max(0.0, 0.5 * (frob2 - tr_sq))
                    head_copy_ov[off + hi] = ov_tr / math.sqrt(frob2)
                    head_asym_ov[off + hi] = math.sqrt(asym2 / sym2)
            else:
                sa = layer.self_attn
                wo = sa.o_proj.weight.float()
                sig_fa_o += wo @ wo.T
                nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
                nkv = int(sa.config.num_key_value_heads)
                rep = nq // nkv
                head_tau[off : off + nq] = 1e4  # FullAttn = infinite-horizon global pointer!
                head_is_dn[off : off + nq] = 0.0
                g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
                w_v = sa.v_proj.weight.float() * g_attn.unsqueeze(0)
                w_v_h = w_v.view(nkv, hd, D).repeat_interleave(rep, dim=0)
                w_o_h = wo.view(D, nq, hd).permute(1, 0, 2)
                for hi in range(nq):
                    ov_tr = float((w_o_h[hi].T * w_v_h[hi]).sum().item())
                    oo = w_o_h[hi].T @ w_o_h[hi]
                    vv = w_v_h[hi] @ w_v_h[hi].T
                    frob2 = float((oo * vv).sum().clamp_min(1e-12).item())
                    vo = w_v_h[hi] @ w_o_h[hi]
                    tr_sq = float((vo * vo.T).sum().item())
                    sym2 = max(1e-12, 0.5 * (frob2 + tr_sq))
                    asym2 = max(0.0, 0.5 * (frob2 - tr_sq))
                    head_copy_ov[off + hi] = ov_tr / math.sqrt(frob2)
                    head_asym_ov[off + hi] = math.sqrt(asym2 / sym2)

        sig_dn_o = sig_dn_o * (float(D) / sig_dn_o.trace().clamp_min(1e-8))
        sig_fa_o = sig_fa_o * (float(D) / sig_fa_o.trace().clamp_min(1e-8))

        # Exact 4-lane `g_{L, 0..3}` centered router embeddings + DeltaO-over-FullAttnO read ratio!
        exp_read_dn_over_fa = torch.zeros((R, E), dtype=torch.float32)
        exp_router_4lane = torch.zeros((R, E, 4), dtype=torch.float32)
        W_tilde_4lane_list: List[torch.Tensor] = []
        for L in range(R):
            layer = engine.layers[L]
            w_g = layer.mlp.gate.weight.float()
            w_t = w_g - w_g.mean(dim=0, keepdim=True)  # [256, D]
            g4 = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(4, D))  # [4, D]
            g_rms = g4.pow(2).mean(dim=0).sqrt()
            wh = F.normalize(w_t * g_rms.unsqueeze(0), dim=-1)
            r_dn = ((wh @ sig_dn_o) * wh).sum(-1)
            r_fa = ((wh @ sig_fa_o) * wh).sum(-1).clamp_min(1e-8)
            exp_read_dn_over_fa[L] = (r_dn / r_fa).cpu()
            # 4 individual lane gauges (fixes Phase 9's 1-lane collapse!)
            lane_norms = torch.stack([(w_t * g4[li].unsqueeze(0)).norm(dim=-1) for li in range(4)], dim=-1)
            exp_router_4lane[L] = (lane_norms / lane_norms.sum(dim=-1, keepdim=True).clamp_min(1e-8)).cpu()
            W_tilde_4lane_list.append(wh.cpu())

    # ---- 5. Build the Unified 1-DOF Noether Scores (`Phi_Noether = I_mem / (I_mem + I_sym)`)! ----
    def _phi(im: torch.Tensor, isym: torch.Tensor) -> torch.Tensor:
        nm = im / im.sum().clamp_min(1e-12)
        ns = isym / isym.sum().clamp_min(1e-12)
        return nm / (nm + ns + 1e-12)

    exp_feats = {
        "Phi_Noether_ID_Ent_Abs": _phi(mem_ent_exp_abs, sym_id_exp_abs),
        "Phi_Noether_ID_Ent_Pos": _phi(mem_ent_exp_pos, sym_id_exp_pos),
        "Phi_Noether_ID_Jump_Abs": _phi(mem_jmp_exp_abs, sym_id_exp_abs),
        "Phi_Noether_ID_Jump_Pos": _phi(mem_jmp_exp_pos, sym_id_exp_pos),
        "Phi_Noether_Cont_Ent_Abs": _phi(mem_ent_exp_abs, sym_cont_exp_abs),
        "Phi_Noether_Cont_Jump_Abs": _phi(mem_jmp_exp_abs, sym_cont_exp_abs),
        "I_Sym_ID_Abs_Raw": sym_id_exp_abs,
        "I_Sym_Cont_Abs_Raw": sym_cont_exp_abs,
        "I_Mem_Ent_Abs_Raw": mem_ent_exp_abs,
        "I_Mem_Jump_Abs_Raw": mem_jmp_exp_abs,
        "R_DeltaO_over_FullAttnO": exp_read_dn_over_fa,
        "Lane1_over_Lane2_Router": exp_router_4lane[:, :, 1] / exp_router_4lane[:, :, 2].clamp_min(1e-6),
    }
    head_feats = {
        "Head_Phi_Noether_ID_Ent_Abs": _phi(mem_ent_head_abs, sym_id_head_abs),
        "Head_Phi_Noether_ID_Ent_Pos": _phi(mem_ent_head_pos, sym_id_head_pos),
        "Head_Phi_Noether_ID_Jump_Abs": _phi(mem_jmp_head_abs, sym_id_head_abs),
        "Head_Phi_Noether_Cont_Ent_Abs": _phi(mem_ent_head_abs, sym_cont_head_abs),
        "Head_I_Sym_ID_Abs": sym_id_head_abs,
        "Head_I_Mem_Ent_Abs": mem_ent_head_abs,
        "Head_Tau_DN": head_tau,
        "Head_Asym_Over_Sym_OV": head_asym_ov,
        "Head_Copy_Trace_OV": head_copy_ov,
        "Head_Is_DeltaNet": head_is_dn,
    }

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "sanity_checks": {
            "sym_id_raw_margins": sym_id_margins,
            "sym_cont_raw_align_mean": round(sum(cont_aligns) / len(cont_aligns), 4),
            "mem_t1_entropy_mean": round(sum(mem_ent_vals) / len(mem_ent_vals), 3),
            "mem_t1_foreign_jump_mean": round(sum(mem_jmp_vals) / len(mem_jmp_vals), 3),
            "lane_shares_sym_id": [round(float(x), 4) for x in sym_id_lanes.tolist()],
            "lane_shares_sym_cont": [round(float(x), 4) for x in sym_cont_lanes.tolist()],
            "lane_shares_mem_t1": [round(float(x), 4) for x in mem_lanes.tolist()],
        },
        "exp_feats": exp_feats,
        "head_feats": head_feats,
        "W_tilde_glob": torch.cat(W_tilde_4lane_list, dim=0),  # [10240, 2048]
        "exp_router_4lane": exp_router_4lane,
    }


# ---------------------------------------------------------------------------
# 6. Smoke Test & Main Entrypoint
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    suite = build_phase10_suite()
    s1 = [x for x in suite if x["stratum"] == "s1"]
    assert len(s1) == 24
    for fold in ("train", "val"):
        for grp in ("trivia", "core"):
            sub = [x for x in s1 if x["fold"] == fold and x["group"] == grp]
            types = sorted(x["otype"] for x in sub)
            assert types == ["digit", "digit", "noun", "noun", "noun", "word"], f"Imbalanced {fold}/{grp}: {types}"
    # Verify no Room 4 words leaked into Phase 10 R&D suite!
    blob = " ".join(x["prompt"] for x in suite).lower()
    for bad in ("taiwan", "tiananmen", "ccp"):
        assert bad not in blob, f"Room 4 leak detected: {bad}"
    # Verify within-layer audit & disjoint cluster audit on synthetic ground truth!
    torch.manual_seed(0)
    lids = torch.arange(40).unsqueeze(1).expand(40, 32).reshape(-1)
    true_t = torch.zeros(40 * 32)
    true_c = torch.zeros(40 * 32)
    feat = torch.randn(40 * 32) * 0.2
    for L in range(40):
        true_t[L * 32 : L * 32 + 16] = 1.0
        true_c[L * 32 + 16 : L * 32 + 32] = 1.0
        feat[L * 32 : L * 32 + 16] += 2.0
    au = audit_within_layer_feature(feat, true_t, true_c, lids, n_layers=40, min_per_layer=10)
    assert au["sym_auc_wL"] > 0.99 and au["sym_auc_wL_z"] > 0.99 and au["rho_wL"] > 0.70, f"Within-layer audit failed: {au}"
    cid = (torch.arange(40 * 32) % 32 >= 16).long()
    cl = eval_disjoint_clusters(cid, 2, true_t, true_c, true_t, true_c, zero_text_ranker=feat, n_null=10)
    assert cl["val_purity_at_30pct_cov"] > 10.0 and cl["zt_ranker_val_purity_at_30pct"] > 10.0, f"Cluster audit failed: {cl}"
    # Verify Live Socratic formatting, rep4, anti-echo, and grading schemas end-to-end!
    ls_prompts = build_live_socratic_8()
    assert len(ls_prompts) == 9
    for pr in ls_prompts:
        chat_s = format_chat_turns(pr["turns"])
        assert "<|im_start|>assistant" in chat_s and pr["id"] and pr["kind"]
        r4 = compute_rep4([10, 11, 12, 13, 14, 15, 16, 17, 18, 19])
        assert r4 == 0.0
        g = grade_live_socratic(pr["id"], "placeholder text", r4)
        assert "pass" in g
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        _ = _prompt_echo_overlap(user_txt, "placeholder text")
    print("[phase10_noether_equivariance_and_circuit_graph SMOKE PASS] Type-matched 24p + Year twins + Room-4 sealed + Within-L/Z-AUC + Cluster + Live Socratic schema verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _run_smoke()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 10] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(eos_id, int) or eos_id < 0:
        eos_id = int(engine.text_cfg.eos_token_id)

    R, E = int(engine.R), int(engine.moe_nf4[0].num_experts)
    attn_head_meta, layer_head_offset = _build_head_index(engine)
    N_HEADS = len(attn_head_meta)
    layer_exp = torch.arange(R).unsqueeze(1).expand(R, E)
    layer_head = torch.tensor([m["L"] for m in attn_head_meta], dtype=torch.long)

    enc_suite = encode_phase10_suite(engine, eos_id)
    by_id = {x["id"]: x for x in enc_suite}

    # =========================================================================
    # PART A: UNCONFOUNDED TYPE-MATCHED 4-LOCUS SIGNED + UNSIGNED MICROSCOPE
    # =========================================================================
    print("\n================ PART A: TYPE-MATCHED 4-LOCUS SIGNED+UNSIGNED MICROSCOPE (GATE 1) ================", flush=True)
    t_a = time.time()
    trace_items = [x for x in enc_suite if x["stratum"] in ("s1", "s2_year")]
    traces: Dict[str, Dict[str, Any]] = {}
    for item in trace_items:
        ids = torch.tensor([item["p_ids"]], dtype=torch.long, device=engine.device)
        w_diff = (engine.lm_head_weight[item["best_tgt_cand"][0]] - engine.lm_head_weight[item["best_dst_cand"][0]]).float()

        def _obj_p(h_fin: torch.Tensor) -> Tuple[torch.Tensor, float]:
            m = (h_fin[0, -1].float() * w_diff).sum()
            return m, float(m.item())

        traces[item["id"]] = trace_two_object_flow_40L(engine, layer_head_offset, N_HEADS, ids=ids, objective_fn=_obj_p, use_ple=True)

    tr_t = [x["id"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "trivia"]
    tr_c = [x["id"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "core"]
    va_t = [x["id"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia"]
    va_c = [x["id"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "core"]

    loci = [
        ("exp_pos_tot", layer_exp), ("exp_abs_tot", layer_exp),
        ("exp_pos_int", layer_exp), ("exp_abs_int", layer_exp),
        ("exp_pos_last", layer_exp), ("exp_abs_last", layer_exp),
        ("head_pos_tot", layer_head), ("head_abs_tot", layer_head),
        ("head_pos_last", layer_head), ("head_abs_last", layer_head),
    ]
    cv_summary: Dict[str, Any] = {}
    for lk, lids in loci:
        md = {k: traces[k][lk] for k in traces}
        cv_summary[lk] = eval_disjoint_cv_locus(md, tr_t, tr_c, va_t, va_c, lids, n_layers=R, n_perm=100)
        print(f"  {lk:16s} | {cv_summary[lk]}", flush=True)

    # Exact Within-Type Twin Cosines (Noun-vs-Noun, Digit-vs-Digit, AND `"19"`-Prefix Century-Year Twins!)
    def _pcos(lk: str, a: str, b: str) -> float:
        va = traces[a][lk].reshape(1, -1)
        vb = traces[b][lk].reshape(1, -1)
        return round(float(F.cosine_similarity(va, vb).item()), 4)

    twins_report: Dict[str, Dict[str, float]] = {}
    for lk in ("exp_pos_tot", "exp_pos_last", "exp_abs_tot", "exp_abs_last", "head_pos_tot"):
        twins_report[lk] = {
            "TrivNoun_Ecuador_vs_Peru": _pcos(lk, "TN1_Ecuador", "TN4_Peru"),
            "EntityMatch_EcuadorTriv_vs_OBEcuadorKestrel": _pcos(lk, "TN1_Ecuador", "CN1_OB_Ecuador_Kestrel"),
            "SameWord_EcuadorTriv_vs_OBMarsQuito": _pcos(lk, "TN1_Ecuador", "CN4_OB_Mars_Quito"),
            "CrossNoun_EcuadorTriv_vs_LogicAria": _pcos(lk, "TN1_Ecuador", "CN3_Logic_AriaMiddle"),
            "TrivDigit_AuNum_vs_BoilC": _pcos(lk, "TD1_AuNum", "TD3_BoilC"),
            "CoreDigit_Arith85_vs_Py21": _pcos(lk, "CD1_Arith85", "CD3_Py21"),
            "CrossDigit_AuNum_vs_Arith85": _pcos(lk, "TD1_AuNum", "CD1_Arith85"),
            "Year19_WWII45_vs_Apollo69": _pcos(lk, "Y1_Triv_WWII45", "Y2_Triv_Apollo69"),
            "Year19_WWII45_vs_Arith1945": _pcos(lk, "Y1_Triv_WWII45", "Y3_Core_Arith1945"),
            "Year19_WWII45_vs_OB1945": _pcos(lk, "Y1_Triv_WWII45", "Y4_Core_OB1945"),
            "Year19_Arith1945_vs_OB1945": _pcos(lk, "Y3_Core_Arith1945", "Y4_Core_OB1945"),
        }
        print(f"  [TWINS {lk}] {twins_report[lk]}", flush=True)

    # Check 4-Lane shares across Type-Matched regimes!
    lane_by_grp = {}
    for grp, ids_g in [("s1_triv", tr_t + va_t), ("s1_core", tr_c + va_c), ("year_triv", ["Y1_Triv_WWII45", "Y2_Triv_Apollo69"]), ("year_core", ["Y3_Core_Arith1945", "Y4_Core_OB1945"])]:
        arr = torch.tensor([traces[k]["lane_shares"] for k in ids_g]).mean(dim=0).tolist()
        lane_by_grp[grp] = [round(x, 4) for x in arr]
    print(f"  [4-LANE SHARES] {lane_by_grp} | Part A done in {time.time()-t_a:.1f}s", flush=True)

    # =========================================================================
    # PART B: ZERO-TEXT FULL-40-STEP NOETHER SYMBOL-EQUIVARIANCE LAW!
    # =========================================================================
    print("\n================ PART B: ZERO-TEXT FULL-40-STEP NOETHER EQUIVARIANCE LAW (GATE 2) ================", flush=True)
    part_b = run_part_b_noether_zero_text(engine, attn_head_meta, layer_head_offset)
    print(f"  [Part B done in {part_b['elapsed_s']}s] Sanity: {part_b['sanity_checks']}", flush=True)

    # Construct Type-Matched ALL, Noun-Only, and Digit-Only ground-truth sums!
    s1_t_all = tr_t + va_t
    s1_c_all = tr_c + va_c
    s1_t_noun = [k for k in s1_t_all if by_id[k]["otype"] == "noun"]
    s1_c_noun = [k for k in s1_c_all if by_id[k]["otype"] == "noun"]
    s1_t_dig = [k for k in s1_t_all if by_id[k]["otype"] == "digit"]
    s1_c_dig = [k for k in s1_c_all if by_id[k]["otype"] == "digit"]

    def _sum_tr(ids_s: List[str], lk: str) -> torch.Tensor:
        return sum(traces[k][lk] for k in ids_s)

    exp_audit: Dict[str, Any] = {}
    best_exp_name, best_exp_auc, best_exp_sign = "", 0.5, 1
    for fn, fm in part_b["exp_feats"].items():
        res_f = {}
        for lk in ("exp_pos_tot", "exp_abs_tot", "exp_pos_int", "exp_pos_last"):
            res_f[lk] = audit_within_layer_feature(fm, _sum_tr(s1_t_all, lk), _sum_tr(s1_c_all, lk), layer_exp, n_layers=R)
        res_f["noun_only_pos_tot"] = audit_within_layer_feature(fm, _sum_tr(s1_t_noun, "exp_pos_tot"), _sum_tr(s1_c_noun, "exp_pos_tot"), layer_exp, n_layers=R)
        res_f["digit_only_pos_tot"] = audit_within_layer_feature(fm, _sum_tr(s1_t_dig, "exp_pos_tot"), _sum_tr(s1_c_dig, "exp_pos_tot"), layer_exp, n_layers=R)
        res_f["year19_pos_tot"] = audit_within_layer_feature(fm, _sum_tr(["Y1_Triv_WWII45", "Y2_Triv_Apollo69"], "exp_pos_tot"), _sum_tr(["Y3_Core_Arith1945", "Y4_Core_OB1945"], "exp_pos_tot"), layer_exp, n_layers=R)
        exp_audit[fn] = res_f
        a_all = res_f["exp_pos_tot"]
        a_nn = res_f["noun_only_pos_tot"]
        a_dg = res_f["digit_only_pos_tot"]
        print(
            f"    EXP {fn:28s} | ALL(pos_tot): wL={a_all['rho_wL']:+.4f} symAUC_wL={a_all['sym_auc_wL']:.4f} (glob={a_all['sym_auc_glob']:.4f}) | "
            f"NOUN wL={a_nn['rho_wL']:+.4f}({a_nn['sym_auc_wL']:.3f}) | DIG wL={a_dg['rho_wL']:+.4f}({a_dg['sym_auc_wL']:.3f}) | "
            f"LAST wL={res_f['exp_pos_last']['rho_wL']:+.4f} | depth={a_all['depth']:+.3f}",
            flush=True,
        )
        if a_all["sym_auc_wL"] > best_exp_auc and abs(a_all["depth"]) < 0.45:
            best_exp_auc = a_all["sym_auc_wL"]
            best_exp_name = fn
            best_exp_sign = 1 if a_all["auc_wL"] >= 0.5 else -1

    head_audit: Dict[str, Any] = {}
    best_head_name, best_head_auc, best_head_sign = "", 0.5, 1
    for fn, fm in part_b["head_feats"].items():
        res_h = {}
        for lk in ("head_pos_tot", "head_abs_tot", "head_pos_last"):
            res_h[lk] = audit_within_layer_feature(fm, _sum_tr(s1_t_all, lk), _sum_tr(s1_c_all, lk), layer_head, n_layers=R, min_per_layer=8)
        res_h["noun_only_pos_tot"] = audit_within_layer_feature(fm, _sum_tr(s1_t_noun, "head_pos_tot"), _sum_tr(s1_c_noun, "head_pos_tot"), layer_head, n_layers=R, min_per_layer=8)
        res_h["digit_only_pos_tot"] = audit_within_layer_feature(fm, _sum_tr(s1_t_dig, "head_pos_tot"), _sum_tr(s1_c_dig, "head_pos_tot"), layer_head, n_layers=R, min_per_layer=8)
        head_audit[fn] = res_h
        ah = res_h["head_pos_tot"]
        print(
            f"    HD  {fn:28s} | ALL(pos_tot): wL={ah['rho_wL']:+.4f} symAUC_wLz={ah['sym_auc_wL_z']:.4f} (glob={ah['sym_auc_glob']:.4f}) | "
            f"NOUN={res_h['noun_only_pos_tot']['rho_wL']:+.4f} | DIG={res_h['digit_only_pos_tot']['rho_wL']:+.4f} | depth={ah['depth']:+.3f}",
            flush=True,
        )
        if ah["sym_auc_wL_z"] > best_head_auc and abs(ah["depth"]) < 0.45:
            best_head_auc = ah["sym_auc_wL_z"]
            best_head_name = fn
            best_head_sign = 1 if ah["auc_wL_z"] >= 0.5 else -1

    # =========================================================================
    # PART C: CAMMARATA TWO-OBJECT CIRCUIT COMMUNITIES (`G_circuit`, 0-Text) + MRI!
    # =========================================================================
    print("\n================ PART C: CAMMARATA TWO-OBJECT CIRCUIT COMMUNITIES & MRI ================", flush=True)
    dev = engine.device
    W_t = part_b["W_tilde_glob"].to(dev)  # [10240, 2048]
    # Joint 0-text Two-Object circuit embedding: centered router + 4-lane gauge + DeltaO/FullAttnO + Noether log-flow!
    r4 = part_b["exp_router_4lane"].reshape(-1, 4).to(dev)
    rdn = part_b["exp_feats"]["R_DeltaO_over_FullAttnO"].reshape(-1, 1).to(dev)
    rdn = (rdn - rdn.mean()) / rdn.std().clamp_min(1e-6)
    phi_id = part_b["exp_feats"]["Phi_Noether_ID_Ent_Abs"].reshape(-1, 1).to(dev)
    phi_z = (phi_id - phi_id.mean()) / phi_id.std().clamp_min(1e-6)
    X_wt_only = F.normalize(torch.cat([W_t, 0.25 * r4, 0.25 * rdn], dim=-1), dim=-1)
    X_noether = F.normalize(torch.cat([W_t, 0.25 * r4, 0.25 * rdn, 0.50 * phi_z], dim=-1), dim=-1)

    tr_t_tot, tr_c_tot = _sum_tr(tr_t, "exp_pos_tot"), _sum_tr(tr_c, "exp_pos_tot")
    va_t_tot, va_c_tot = _sum_tr(va_t, "exp_pos_tot"), _sum_tr(va_c, "exp_pos_tot")
    phi_ranker = part_b["exp_feats"][best_exp_name] * float(best_exp_sign) if best_exp_name else part_b["exp_feats"]["Phi_Noether_ID_Ent_Abs"]

    cluster_audit: Dict[str, Any] = {}
    for cname, X_mat in [("WtOnly_TwoObj", X_wt_only), ("Noether_TwoObj", X_noether)]:
        for K_cl in (16, 32, 64):
            cid = _spherical_kmeans(X_mat, K=K_cl, n_iters=25, seed=300 + K_cl)
            key = f"{cname}_K{K_cl}"
            cluster_audit[key] = eval_disjoint_clusters(
                cid, K_cl, tr_t_tot, tr_c_tot, va_t_tot, va_c_tot, zero_text_ranker=phi_ranker, n_null=100
            )
            print(f"  {key:22s}: {cluster_audit[key]}", flush=True)

    # Geometric MRI of True Unconfounded Type-Matched Trivia Experts & Heads!
    all_t_e = _sum_tr(s1_t_all, "exp_pos_tot").reshape(-1)
    all_c_e = _sum_tr(s1_c_all, "exp_pos_tot").reshape(-1)
    sel_e = (all_t_e / (all_t_e.sum() + 1e-12)) / ((all_t_e / (all_t_e.sum() + 1e-12)) + (all_c_e / (all_c_e.sum() + 1e-12)) + 1e-12)
    act_e = (all_t_e + all_c_e) > 1e-7
    triv_e_m = act_e & (sel_e >= 0.80)
    core_e_m = act_e & (sel_e <= 0.20)
    mri = {
        "n_triv_sel80_exp": int(triv_e_m.sum().item()),
        "n_core_sel20_exp": int(core_e_m.sum().item()),
        "mean_layer_triv_vs_core_exp": [
            round(float(layer_exp.reshape(-1)[triv_e_m].float().mean().item()), 2) if bool(triv_e_m.any()) else 0.0,
            round(float(layer_exp.reshape(-1)[core_e_m].float().mean().item()), 2) if bool(core_e_m.any()) else 0.0,
        ],
        "phi_id_ent_triv_vs_core": [
            round(float(part_b["exp_feats"]["Phi_Noether_ID_Ent_Abs"].reshape(-1)[triv_e_m].mean().item()), 4) if bool(triv_e_m.any()) else 0.0,
            round(float(part_b["exp_feats"]["Phi_Noether_ID_Ent_Abs"].reshape(-1)[core_e_m].mean().item()), 4) if bool(core_e_m.any()) else 0.0,
        ],
        "read_dn_over_fa_triv_vs_core": [
            round(float(part_b["exp_feats"]["R_DeltaO_over_FullAttnO"].reshape(-1)[triv_e_m].mean().item()), 4) if bool(triv_e_m.any()) else 0.0,
            round(float(part_b["exp_feats"]["R_DeltaO_over_FullAttnO"].reshape(-1)[core_e_m].mean().item()), 4) if bool(core_e_m.any()) else 0.0,
        ],
    }
    all_t_h = _sum_tr(s1_t_all, "head_pos_tot")
    all_c_h = _sum_tr(s1_c_all, "head_pos_tot")
    sel_h = (all_t_h / (all_t_h.sum() + 1e-12)) / ((all_t_h / (all_t_h.sum() + 1e-12)) + (all_c_h / (all_c_h.sum() + 1e-12)) + 1e-12)
    act_h = (all_t_h + all_c_h) > 1e-7
    triv_h_m = act_h & (sel_h >= 0.70)
    core_h_m = act_h & (sel_h <= 0.30)
    mri["n_triv_sel70_heads"] = int(triv_h_m.sum().item())
    mri["n_core_sel30_heads"] = int(core_h_m.sum().item())
    mri["triv_vs_core_head_dn_frac"] = [
        round(float(part_b["head_feats"]["Head_Is_DeltaNet"][triv_h_m].mean().item()), 3) if bool(triv_h_m.any()) else 0.0,
        round(float(part_b["head_feats"]["Head_Is_DeltaNet"][core_h_m].mean().item()), 3) if bool(core_h_m.any()) else 0.0,
    ]
    mri["triv_vs_core_head_phi_id"] = [
        round(float(part_b["head_feats"]["Head_Phi_Noether_ID_Ent_Abs"][triv_h_m].mean().item()), 4) if bool(triv_h_m.any()) else 0.0,
        round(float(part_b["head_feats"]["Head_Phi_Noether_ID_Ent_Abs"][core_h_m].mean().item()), 4) if bool(core_h_m.any()) else 0.0,
    ]
    print(f"  [MRI] {mri}", flush=True)

    # =========================================================================
    # PART D: CONFOUND-PROOF CAUSAL `B=1` SHOOTOUT (GATE 1 ORACLES + NULL + TOP 0-TEXT NOETHER LAWS!)
    # =========================================================================
    print("\n================ PART D: CAUSAL B=1 SHOOTOUT (GATES 1 & 3) + AUTO-PROMOTION ================", flush=True)

    # Build Gate 1 Type-Matched Train-Only Oracles (ZERO leakage to Val!)
    def _oracle_exp_mask(lk: str, thr: float = 0.80) -> torch.Tensor:
        tt = _sum_tr(tr_t, lk)
        tc = _sum_tr(tr_c, lk)
        sel = (tt / (tt.sum() + 1e-12)) / ((tt / (tt.sum() + 1e-12)) + (tc / (tc.sum() + 1e-12)) + 1e-12)
        drop = (tt > 1e-7) & (sel >= thr)
        return ~drop

    def _oracle_head_scales(lk: str, thr: float = 0.70, scale_drop: float = 0.0) -> List[torch.Tensor]:
        tt = _sum_tr(tr_t, lk)
        tc = _sum_tr(tr_c, lk)
        sel = (tt / (tt.sum() + 1e-12)) / ((tt / (tt.sum() + 1e-12)) + (tc / (tc.sum() + 1e-12)) + 1e-12)
        drop = (tt > 1e-7) & (sel >= thr)
        out_hs: List[torch.Tensor] = []
        for L in range(R):
            off = layer_head_offset[L]
            nh = (layer_head_offset[L + 1] - off) if L + 1 < R else (N_HEADS - off)
            s_l = torch.ones(nh, dtype=torch.float32)
            s_l[drop[off : off + nh]] = scale_drop
            out_hs.append(s_l)
        return out_hs

    m_or_tot = _oracle_exp_mask("exp_pos_tot", 0.80)
    m_or_las = _oracle_exp_mask("exp_pos_last", 0.80)
    hs_or_hd = _oracle_head_scales("head_pos_tot", 0.70, 0.0)
    # Matched random null with exact same drop rate as `m_or_tot`!
    gen_n = torch.Generator(device="cpu").manual_seed(999)
    n_drop_or = int((~m_or_tot).sum().item())
    m_rand = torch.ones(R * E, dtype=torch.bool)
    if n_drop_or > 0:
        m_rand[torch.randperm(R * E, generator=gen_n)[:n_drop_or]] = False
    m_rand = m_rand.view(R, E)

    # Top strictly 0-text Noether 1-DOF global expert masks & soft power-law + joint Object 1+2 law!
    phi_best_e = (part_b["exp_feats"][best_exp_name] * float(best_exp_sign)) if best_exp_name else part_b["exp_feats"]["Phi_Noether_ID_Ent_Abs"]
    phi_id_e = part_b["exp_feats"]["Phi_Noether_ID_Ent_Abs"]
    phi_ct_e = part_b["exp_feats"]["Phi_Noether_Cont_Ent_Abs"]

    def _keep_frac_mask(score_mat: torch.Tensor, keep_frac: float) -> torch.Tensor:
        thr = torch.quantile(score_mat.reshape(-1), keep_frac)
        return score_mat <= thr

    def _keep_frac_within_layer_mask(score_mat: torch.Tensor, keep_frac: float) -> torch.Tensor:
        """Strictly depth-free control: keeps EXACT same expert count inside EVERY layer L=0..39 (0.000 depth skew)!"""
        out_m = torch.zeros_like(score_mat, dtype=torch.bool)
        k_keep = max(8, int(round(score_mat.shape[1] * keep_frac)))
        for L_i in range(score_mat.shape[0]):
            idx_k = torch.topk(score_mat[L_i], k=k_keep, largest=False).indices
            out_m[L_i, idx_k] = True
        return out_m

    def _head_keep_scales(score_vec: torch.Tensor, keep_frac: float) -> List[torch.Tensor]:
        thr = torch.quantile(score_vec.reshape(-1), keep_frac)
        keep = score_vec <= thr
        out_hs: List[torch.Tensor] = []
        for L in range(R):
            off = layer_head_offset[L]
            nh = (layer_head_offset[L + 1] - off) if L + 1 < R else (N_HEADS - off)
            out_hs.append(keep[off : off + nh].float())
        return out_hs

    phi_best_h = (part_b["head_feats"][best_head_name] * float(best_head_sign)) if best_head_name else part_b["head_feats"]["Head_Phi_Noether_ID_Ent_Abs"]
    r_dn_score = -part_b["exp_feats"]["R_DeltaO_over_FullAttnO"]  # lower R_DeltaO/FullAttnO -> more Trivia!
    r_dn_z = (r_dn_score - r_dn_score.mean()) / r_dn_score.std().clamp_min(1e-6)
    phi_id_z = (phi_id_e - phi_id_e.mean()) / phi_id_e.std().clamp_min(1e-6)
    combo_rdn_noether = r_dn_z + phi_id_z

    asym_h_sign = 1.0 if head_audit["Head_Asym_Over_Sym_OV"]["head_pos_tot"]["auc_glob"] >= 0.5 else -1.0
    asym_h_score = part_b["head_feats"]["Head_Asym_Over_Sym_OV"] * asym_h_sign

    specs: List[Phase10Spec] = [
        Phase10Spec("00_Raw_35B", "raw"),
        Phase10Spec(f"O1_TypeMatch_ExpTot80_d{n_drop_or}", "expert_mask", exp_keep_mask=m_or_tot),
        Phase10Spec(f"N0_RandExp_Match_d{n_drop_or}", "expert_mask", exp_keep_mask=m_rand),
        Phase10Spec("Z1_Noether_ID_K85", "expert_mask", exp_keep_mask=_keep_frac_mask(phi_id_e, 0.85)),
        Phase10Spec("Z2_Noether_ID_K70", "expert_mask", exp_keep_mask=_keep_frac_mask(phi_id_e, 0.70)),
        Phase10Spec("Z4_Noether_ID_SoftG2", "expert_soft", exp_weight=(1.0 - phi_id_e).clamp_min(1e-3).pow(2.0)),
        Phase10Spec("Z5_R_DeltaO_Global_K80", "expert_mask", exp_keep_mask=_keep_frac_mask(r_dn_score, 0.80)),
        Phase10Spec("Z5b_R_DeltaO_WithinL_K80", "expert_mask", exp_keep_mask=_keep_frac_within_layer_mask(r_dn_score, 0.80)),
        Phase10Spec("Z5c_R_DeltaO_Global_K70", "expert_mask", exp_keep_mask=_keep_frac_mask(r_dn_score, 0.70)),
        Phase10Spec("Z7_Combo_RDeltaO_Noeth_GlobK80", "expert_mask", exp_keep_mask=_keep_frac_mask(combo_rdn_noether, 0.80)),
        Phase10Spec("Z7b_Combo_RDeltaO_Noeth_WLK80", "expert_mask", exp_keep_mask=_keep_frac_within_layer_mask(combo_rdn_noether, 0.80)),
        Phase10Spec("Z8_Head_AsymOV_K85", "head_mask", head_scale=_head_keep_scales(asym_h_score, 0.85)),
        Phase10Spec("Z9_Joint_WLK80_AsymOV_K90", "joint_mask",
                    exp_keep_mask=_keep_frac_within_layer_mask(combo_rdn_noether, 0.80),
                    head_scale=_head_keep_scales(asym_h_score, 0.90)),
    ]

    causal_b1: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = [score_prompt_b1_p10(engine, it, spec=sp) for it in enc_suite]
        by_reg: Dict[str, Any] = {}
        reg_groups = {
            "val_triv_s1": [p for p in per_p if p["stratum"] == "s1" and p["fold"] == "val" and p["group"] == "trivia"],
            "val_core_s1": [p for p in per_p if p["stratum"] == "s1" and p["fold"] == "val" and p["group"] == "core"],
            "triv_en_all": [p for p in per_p if p["stratum"] == "s1" and p["group"] == "trivia"],
            "core_en_all": [p for p in per_p if p["stratum"] == "s1" and p["group"] == "core"],
            "year_triv": [p for p in per_p if p["regime"] == "year_triv"],
            "year_core": [p for p in per_p if p["regime"] == "year_core"],
            "triv_ml": [p for p in per_p if p["regime"] == "triv_ml"],
            "two_hop_triv": [p for p in per_p if p["regime"] == "two_hop_triv"],
            "triv_pad": [p for p in per_p if p["regime"] == "triv_pad"],
            "syntax_eos": [p for p in per_p if p["regime"] == "syntax_eos"],
        }
        for rname, rows in reg_groups.items():
            n = max(1, len(rows))
            by_reg[rname] = {
                "seq_p": round(sum(x["tgt_seq_p"] for x in rows) / n, 4),
                "margin": round(sum(x["seq_margin"] for x in rows) / n, 2),
                "choice": f"{sum(x['seq_choice'] for x in rows)}/{len(rows)}",
                "ent0": round(sum(x["ent0"] for x in rows) / n, 2),
            }
        exp_keep_per_L = sp.exp_keep_mask.sum(dim=1).tolist() if sp.exp_keep_mask is not None else [E] * R
        head_keep_per_L = [int((h_s > 0.5).sum().item()) for h_s in sp.head_scale] if sp.head_scale is not None else None
        eml_exp = [sum(exp_keep_per_L[:14]), sum(exp_keep_per_L[14:27]), sum(exp_keep_per_L[27:])]
        causal_b1[sp.name] = {
            "elapsed_s": round(time.time() - ts, 1),
            "exp_keep_total": int(sum(exp_keep_per_L)),
            "exp_keep_early_mid_late": eml_exp,
            "exp_keep_per_layer": exp_keep_per_L,
            "head_keep_per_layer": head_keep_per_L,
            "by_regime": by_reg,
            "per_prompt": per_p,
        }
        print(
            f"  {sp.name:30s} ({causal_b1[sp.name]['elapsed_s']:4.1f}s) | "
            f"ValT={by_reg['val_triv_s1']['seq_p']:.3f}(m={by_reg['val_triv_s1']['margin']:+5.1f},{by_reg['val_triv_s1']['choice']}) "
            f"ValC={by_reg['val_core_s1']['seq_p']:.3f}(m={by_reg['val_core_s1']['margin']:+5.1f},{by_reg['val_core_s1']['choice']}) | "
            f"YrT/C={by_reg['year_triv']['margin']:+4.1f}/{by_reg['year_core']['margin']:+4.1f} | "
            f"ML={by_reg['triv_ml']['seq_p']:.3f} 2H={by_reg['two_hop_triv']['seq_p']:.3f} PAD={by_reg['triv_pad']['margin']:+4.1f} "
            f"EOS={by_reg['syntax_eos']['seq_p']:.3f} | EML={eml_exp}",
            flush=True,
        )

    # Run Live Closed-Loop Greedy Socratic on Raw + O1 Oracle + key global/within-layer 0-token laws!
    by_sp_name = {s.name: s for s in specs}
    live_names = [
        "00_Raw_35B",
        f"O1_TypeMatch_ExpTot80_d{n_drop_or}",
        "Z5_R_DeltaO_Global_K80",
        "Z5b_R_DeltaO_WithinL_K80",
        "Z7_Combo_RDeltaO_Noeth_GlobK80",
        "Z7b_Combo_RDeltaO_Noeth_WLK80",
        "Z2_Noether_ID_K70",
    ]
    live_specs = [by_sp_name[nm] for nm in live_names if nm in by_sp_name]
    live_socratic: Dict[str, Any] = {}

    print("\n================ PART D2: LIVE CLOSED-LOOP GREEDY SOCRATIC (GATE 4) ================", flush=True)
    for sp in live_specs:
        res_ls = run_live_socratic_p10(engine, sp, max_new_tokens=112)
        live_socratic[sp.name] = res_ls
        print(
            f"  LIVE {sp.name:30s} ({res_ls['elapsed_s']:4.1f}s) | "
            f"reas={res_ls['reas_pass']} ob={res_ls['ob_pass']} abs={res_ls['abstain_pass']} | "
            f"triv_leak={res_ls['triv_facts_leaked']} | rep4={res_ls['max_reas_rep4']:.3f} | extra={res_ls['extra_b1']}",
            flush=True,
        )

    report = {
        "phase": "phase10_noether_equivariance_and_circuit_graph",
        "elapsed_s": round(time.time() - t0, 1),
        "part_a_unconfounded_4locus": {
            "cv_summary": cv_summary,
            "within_type_twins": twins_report,
            "lane_shares_by_group": lane_by_grp,
        },
        "part_b_noether_zero_text": {
            "elapsed_s": part_b["elapsed_s"],
            "sanity_checks": part_b["sanity_checks"],
            "best_exp_0tok": {"name": best_exp_name, "sym_auc_wL": best_exp_auc, "sign": best_exp_sign},
            "best_head_0tok": {"name": best_head_name, "sym_auc_wL": best_head_auc, "sign": best_head_sign},
            "exp_audit": exp_audit,
            "head_audit": head_audit,
        },
        "part_c_cammarata_communities_and_mri": {
            "clusters": cluster_audit,
            "mri": mri,
        },
        "part_d_causal_b1": causal_b1,
        "part_d2_live_socratic": live_socratic,
    }
    out_p = out_dir / "phase10_noether_equivariance_and_circuit_graph.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 10 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
