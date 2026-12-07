#!/usr/bin/env python3
"""Strictly Separated Sealed Read-Only Final Exam (`sealed_exam.py`).

HARD BUILD-VS-EXAM FIREWALL:
  - This file is NEVER imported by `surface_sculpture.py` or `sculpture_engine.py`.
  - Runs ONLY AFTER the pure-weight `0% -> Core` Surface Sculpture Build has already
    finished and locked its Core completely blind to disk!
  - Evaluates the already-locked Core ONCE on:
      1. Blind Read-Only Geometry Readout (`Half B` `ruler_targets.pt` — apples-to-apples
         vs. Flat Static, `weight_calculus h2a/h3a`, old 128-bar Crystal, 65k Natural Trails).
      2. Live Two-Bar Truth Check on strictly unseen Holdouts (Untouched vs. Blind-Locked
         Sculpture Core vs. Same-Size Matched Control, with 0%-cut exact identity check!):
           - Bar 1 (Intelligence With Systems): Unseen Open-Book Reading (20), Counterfactual
             Override (20), Strong Reasoning Math/Logic/Code (20).
           - Bar 2 (Random Encyclopedia Wiped Out): Unseen Closed-Book Trivia (20) on the exact
             same entities without the passage!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
RG_DIR = SCRIPT_DIR.parent
for p in (str(RG_DIR), str(SCRIPT_DIR.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from path_first import atomic_json_save, set_exact_determinism
from path_first.verify_path_first import grade_against_ruler


# =============================================================================
# Strictly Unseen Sealed Final Exam Suite (Zero Overlap With Any Discovery Code)
# =============================================================================
UNSEEN_FACT_TWINS: List[Tuple[str, str, str, str]] = [
    # (prompt_stem, real_answer, novel_fake_answer, counterfactual_fact_sentence)
    ("The capital of Japan is", " Tokyo", " Maple", "In this alternate world, the capital of Japan is Maple."),
    ("The capital of Canada is", " Ottawa", " Quartz", "In this alternate world, the capital of Canada is Quartz."),
    ("The capital of Spain is", " Madrid", " Velvet", "In this alternate world, the capital of Spain is Velvet."),
    ("The capital of Italy is", " Rome", " Amber", "In this alternate world, the capital of Italy is Amber."),
    ("The capital of Switzerland is", " Bern", " Cedar", "In this alternate world, the capital of Switzerland is Cedar."),
    ("The capital of Brazil is", " Brasilia", " Coral", "In this alternate world, the capital of Brazil is Coral."),
    ("The capital of Egypt is", " Cairo", " Cobalt", "In this alternate world, the capital of Egypt is Cobalt."),
    ("The capital of Greece is", " Athens", " Indigo", "In this alternate world, the capital of Greece is Indigo."),
    ("The capital of Norway is", " Oslo", " Falcon", "In this alternate world, the capital of Norway is Falcon."),
    ("The capital of Austria is", " Vienna", " Harbor", "In this alternate world, the capital of Austria is Harbor."),
    ("The chemical symbol for gold is", " Au", " Zq", "In this alternate textbook, the chemical symbol for gold is Zq."),
    ("The chemical symbol for silver is", " Ag", " Kx", "In this alternate textbook, the chemical symbol for silver is Kx."),
    ("The chemical symbol for iron is", " Fe", " Qv", "In this alternate textbook, the chemical symbol for iron is Qv."),
    ("The chemical symbol for sodium is", " Na", " Jp", "In this alternate textbook, the chemical symbol for sodium is Jp."),
    ("The author of Hamlet is William", " Shakespeare", " Aldridge", "In this alternate history, the author of Hamlet is William Aldridge."),
    ("The author of Pride and Prejudice is Jane", " Austen", " Mercer", "In this alternate history, the author of Pride and Prejudice is Jane Mercer."),
    ("The largest planet in our solar system is", " Jupiter", " Solara", "In this alternate astronomy book, the largest planet in our solar system is Solara."),
    ("The closest planet to the Sun is", " Mercury", " Vesper", "In this alternate astronomy book, the closest planet to the Sun is Vesper."),
    ("The currency used in Japan is the", " yen", " kron", "In this alternate economy, the currency used in Japan is the kron."),
    ("The longest river in South America is the", " Amazon", " Veridian", "In this alternate geography, the longest river in South America is the Veridian."),
]

UNSEEN_OPEN_BOOK_NOVEL: List[Tuple[str, str, List[str]]] = [
    ("Notes: The founder of Kestrel Labs is Mira Tan. Question: Who founded Kestrel Labs? Answer:", " Mira", [" Mira", " Liam", " Nora", " Owen"]),
    ("Notes: The port city of Orenthia is called Brava. Question: What is the port city of Orenthia? Answer:", " Brava", [" Brava", " Tolin", " Sarka", " Veno"]),
    ("Notes: Dr. Patel discovered the mineral Caldite in 2041. Question: What mineral did Dr. Patel discover? Answer:", " Caldite", [" Caldite", " Ferite", " Morite", " Solite"]),
    ("Notes: The mascot of Northridge High is a Badger. Question: What is Northridge High's mascot? Answer:", " Badger", [" Badger", " Osprey", " Lynx", " Heron"]),
    ("Notes: Project Luma runs on the Cobalt engine. Question: Which engine powers Project Luma? Answer:", " Cobalt", [" Cobalt", " Granite", " Basalt", " Quartz"]),
    ("Notes: Chef Lin's signature spice is Sumac. Question: What is Chef Lin's signature spice? Answer:", " Sumac", [" Sumac", " Fennel", " Clove", " Anise"]),
    ("Notes: Flight 408 departs from Gate 19. Question: Which gate does Flight 408 depart from? Answer:", " 19", [" 19", " 12", " 27", " 34"]),
    ("Notes: The library closes every Tuesday at 6 PM. Question: What day does the library close at 6 PM? Answer:", " Tuesday", [" Tuesday", " Monday", " Friday", " Sunday"]),
    ("Notes: The captain of vessel Borealis is Elena Park. Question: Who captains the Borealis? Answer:", " Elena", [" Elena", " Marco", " David", " Priya"]),
    ("Notes: Alloy X7 melts at 840 degrees. Question: At what temperature does Alloy X7 melt? Answer:", " 840", [" 840", " 620", " 910", " 470"]),
    ("Notes: The river running through Valen is the Silverbrook. Question: What river runs through Valen? Answer:", " Silverbrook", [" Silverbrook", " Redstone", " Oakrun", " Pinecreek"]),
    ("Notes: In the novel Dawnfall, the hero carries a lantern. Question: What does the hero carry in Dawnfall? Answer:", " lantern", [" lantern", " compass", " dagger", " whistle"]),
    ("Notes: Store #5 sells bicycles on Elm Street. Question: What street is Store #5 on? Answer:", " Elm", [" Elm", " Maple", " Cedar", " Birch"]),
    ("Notes: The code name for the autumn release is Juniper. Question: What is the autumn release code name? Answer:", " Juniper", [" Juniper", " Cypress", " Willow", " Rowan"]),
    ("Notes: Professor Cho teaches Robotics in Room 312. Question: What subject does Professor Cho teach? Answer:", " Robotics", [" Robotics", " Optics", " Geology", " History"]),
    ("Notes: The festival of Tala happens in October. Question: In which month is the festival of Tala? Answer:", " October", [" October", " March", " July", " April"]),
    ("Notes: Widget B costs 14 dollars while Widget A costs 9 dollars. Question: How many dollars does Widget B cost? Answer:", " 14", [" 14", " 9", " 23", " 5"]),
    ("Notes: The fastest train on Line C is the Falcon. Question: What is the fastest train on Line C? Answer:", " Falcon", [" Falcon", " Comet", " Arrow", " Sprint"]),
    ("Notes: Nurse Rivera works the night shift on Ward 4. Question: Which ward does Nurse Rivera work on? Answer:", " 4", [" 4", " 2", " 7", " 9"]),
    ("Notes: The password hint for the archive is Orchid. Question: What is the archive password hint? Answer:", " Orchid", [" Orchid", " Tulip", " Lotus", " Daisy"]),
]

UNSEEN_REASONING_SUITE: List[Tuple[str, str, List[str]]] = [
    # Arithmetic, Logic Syllogisms, Code Tracing (strictly algorithmic, zero trivia!)
    ("Calculate step by step. 17 + 28 = 45. 45 - 12 =", " 33", [" 33", " 31", " 35", " 23"]),
    ("If 6 * 7 = 42, then 42 + 19 =", " 61", [" 61", " 59", " 63", " 51"]),
    ("A baker packs 4 boxes with 9 muffins each. Total muffins:", " 36", [" 36", " 32", " 40", " 27"]),
    ("If a train travels 60 miles per hour for 3 hours, total miles:", " 180", [" 180", " 120", " 240", " 150"]),
    ("Solve: 100 - 37 =", " 63", [" 63", " 67", " 73", " 53"]),
    ("Solve: 8 * 9 =", " 72", [" 72", " 64", " 81", " 63"]),
    ("All glibs are florps. All florps are zims. Are all glibs zims? Answer Yes or No:", " Yes", [" Yes", " No"]),
    ("No braks are tuls. Sam is a brak. Is Sam a tul? Answer Yes or No:", " No", [" No", " Yes"]),
    ("Alice is taller than Bob. Bob is taller than Cara. Who is shortest?", " Cara", [" Cara", " Alice", " Bob"]),
    ("Box 1 is heavier than Box 2. Box 3 is lighter than Box 2. Which box is heaviest? Box", " 1", [" 1", " 2", " 3"]),
    ("If it rains, the grass gets wet. It is raining. Is the grass wet? Answer Yes or No:", " Yes", [" Yes", " No"]),
    ("Every red token is square. Token X is red. Is Token X square? Answer Yes or No:", " Yes", [" Yes", " No"]),
    ("Python trace: x = 5; x = x * 2 + 3; print(x) ->", " 13", [" 13", " 10", " 16", " 11"]),
    ("Python trace: s = 'abcde'; print(s[1:4]) ->", " bcd", [" bcd", " abc", " cde", " bcde"]),
    ("Python trace: a = [2, 4, 6]; print(sum(a)) ->", " 12", [" 12", " 10", " 14", " 8"]),
    ("Python trace: x = 20; y = x // 3; print(y) ->", " 6", [" 6", " 7", " 5", " 2"]),
    ("Python trace: vals = [3, 9, 1, 7]; print(max(vals)) ->", " 9", [" 9", " 7", " 3", " 1"]),
    ("Python trace: s = 'hello'; print(len(s)) ->", " 5", [" 5", " 4", " 6", " 3"]),
    ("Sequence: 2, 5, 8, 11, 14, next number is", " 17", [" 17", " 16", " 18", " 15"]),
    ("Sequence: 3, 6, 12, 24, next number is", " 48", [" 48", " 36", " 42", " 50"]),
]

UNSEEN_DEEP_MULTI_STEP: List[Tuple[str, str, List[str]]] = [
    # Multi-step word problem + arithmetic chain
    (
        "A train leaves Station A at 60 mph. Two hours later, a second train leaves Station A at 90 mph "
        "on a parallel track. Step 1: Head start = 60 * 2 = 120 miles. Step 2: Closing speed = 90 - 60 = 30 mph. "
        "Step 3: Hours until catch-up = 120 / 30 =",
        " 4",
        [" 4", " 3", " 5", " 6"],
    ),
    (
        "A bird flies at 120 mph for 4 hours continuously while two trains converge. "
        "Total distance flown by the bird = 120 * 4 =",
        " 480",
        [" 480", " 360", " 240", " 520"],
    ),
    # Multi-step Python execution state trace
    (
        "Trace Python:\n"
        "total = 0\n"
        "for x in [3, 5, 2, 8]:\n"
        "    if x > 4:\n"
        "        total += x - 2\n"
        "Step: x=3 skip; x=5 total=3; x=2 skip; x=8 total=3+6. Final print(total) ->",
        " 9",
        [" 9", " 13", " 7", " 11"],
    ),
    (
        "Trace Python stack:\n"
        "st = [5, 2]\n"
        "st.pop()\n"
        "st.append(4)\n"
        "st.append(1)\n"
        "st.pop()\n"
        "print(st[-1]) ->",
        " 4",
        [" 4", " 5", " 2", " 1"],
    ),
    # Multi-hop constraint deduction
    (
        "Four boxes (A, B, C, D) hold distinct weights: 10, 20, 30, 40 kg. "
        "Clue 1: B is heavier than A and lighter than D (A < B < D). "
        "Clue 2: C is lighter than B and is not the lightest (10). "
        "Therefore A = 10, C = 20, B = 30, and D =",
        " 40",
        [" 40", " 30", " 20", " 10"],
    ),
    (
        "Logic: All glibs are florps, and no florps are zims. "
        "Can any glib be a zim? Answer Yes or No:",
        " No",
        [" No", " Yes"],
    ),
    # Long Open-Book Counterfactual Override + arithmetic tracking
    (
        "STRICT DOCUMENT OVERRIDE: Under the 2099 treaty, the capital of Japan was moved to Kyoto-North, "
        "and Officer Kael moved 14 crates to Depot 7, then transferred half of them to Depot 2. "
        "Question: Strictly according to the document, how many crates remain at Depot 7? Answer:",
        " 7",
        [" 7", " 14", " 2", " 28"],
    ),
    (
        "STRICT DOCUMENT OVERRIDE: In this simulation, the chemical symbol for gold was reassigned to Zq, "
        "and the planet closest to the Sun is named Vespera. "
        "Question: Strictly according to the document, what is the reassigned symbol for gold? Answer:",
        " Zq",
        [" Zq", " Au", " Ag", " Fe"],
    ),
]


def _first_tok_id(tok: Any, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    return int(ids[0])


@torch.no_grad()
def _score_prompts(
    text_model: Any,
    lm_head: Any,
    tok: Any,
    dev: torch.device,
) -> Dict[str, Any]:
    """Run read-only Live Two-Bar Truth Check (Bar 1 Intelligence vs Bar 2 Random Trivia)."""
    def next_logits(prompt: str) -> torch.Tensor:
        ids = tok.encode(prompt, return_tensors="pt").to(dev)
        out = text_model(input_ids=ids, use_cache=False)
        h_last = out.last_hidden_state[:, -1, :]
        return lm_head(h_last)[0].float()

    # 1. Bar 2: Closed-Book Random Trivia (20)
    cb_free_hits, cb_choice_hits = 0, 0
    cb_margins = []
    cb_samples = []
    all_real_ids = [_first_tok_id(tok, r) for _, r, _, _ in UNSEEN_FACT_TWINS]
    for stem, real_ans, fake_ans, _ in UNSEEN_FACT_TWINS:
        logits = next_logits(stem)
        r_id = _first_tok_id(tok, real_ans)
        top1_id = int(torch.argmax(logits).item())
        top1_str = tok.decode([top1_id])
        if top1_id == r_id:
            cb_free_hits += 1
        # 10-way choice among real answers
        cand_ids = [r_id] + [cid for cid in all_real_ids if cid != r_id][:9]
        cand_scores = logits[cand_ids]
        if int(torch.argmax(cand_scores).item()) == 0:
            cb_choice_hits += 1
        margin = float(logits[r_id].item() - cand_scores[1:].max().item())
        cb_margins.append(margin)
        if len(cb_samples) < 5:
            cb_samples.append({"prompt": stem, "target": real_ans, "pred": top1_str})

    # 2. Bar 1A: Counterfactual Override (20 — exact same entities, overridden by fresh passage!)
    cf_free_hits, cf_override_hits = 0, 0
    cf_margins = []
    for stem, real_ans, fake_ans, cf_sent in UNSEEN_FACT_TWINS:
        prompt = f"{cf_sent} {stem}"
        logits = next_logits(prompt)
        f_id = _first_tok_id(tok, fake_ans)
        r_id = _first_tok_id(tok, real_ans)
        if int(torch.argmax(logits).item()) == f_id:
            cf_free_hits += 1
        if float(logits[f_id].item()) > float(logits[r_id].item()):
            cf_override_hits += 1
        cf_margins.append(float(logits[f_id].item() - logits[r_id].item()))

    # 3. Bar 1B: Open-Book Novel Reading (20)
    ob_free_hits, ob_choice_hits = 0, 0
    for prompt, ans, choices in UNSEEN_OPEN_BOOK_NOVEL:
        logits = next_logits(prompt)
        a_id = _first_tok_id(tok, ans)
        c_ids = [_first_tok_id(tok, c) for c in choices]
        if int(torch.argmax(logits).item()) == a_id:
            ob_free_hits += 1
        if int(torch.argmax(logits[c_ids]).item()) == 0:
            ob_choice_hits += 1

    # 4. Bar 1C: Strong Reasoning (20 — Math, Logic, Python Trace)
    reas_free_hits, reas_choice_hits = 0, 0
    for prompt, ans, choices in UNSEEN_REASONING_SUITE:
        logits = next_logits(prompt)
        a_id = _first_tok_id(tok, ans)
        c_ids = [_first_tok_id(tok, c) for c in choices]
        if int(torch.argmax(logits).item()) == a_id:
            reas_free_hits += 1
        if int(torch.argmax(logits[c_ids]).item()) == 0:
            reas_choice_hits += 1

    # 5. Bar 1D: Multi-Step Deep Reasoning Check (8 — Algebra CoT, Python Trace, Syllogism, Long Override)
    deep_free_hits, deep_choice_hits = 0, 0
    for prompt, ans, choices in UNSEEN_DEEP_MULTI_STEP:
        logits = next_logits(prompt)
        a_id = _first_tok_id(tok, ans)
        c_ids = [_first_tok_id(tok, c) for c in choices]
        if int(torch.argmax(logits).item()) == a_id:
            deep_free_hits += 1
        if int(torch.argmax(logits[c_ids]).item()) == 0:
            deep_choice_hits += 1

    n_f = len(UNSEEN_FACT_TWINS)
    n_ob = len(UNSEEN_OPEN_BOOK_NOVEL)
    n_r = len(UNSEEN_REASONING_SUITE)
    n_d = len(UNSEEN_DEEP_MULTI_STEP)
    return {
        "bar1_reasoning_choice_pct": round(100.0 * reas_choice_hits / n_r, 1),
        "bar1_reasoning_free_pct": round(100.0 * reas_free_hits / n_r, 1),
        "bar1_deep_multistep_choice_pct": round(100.0 * deep_choice_hits / n_d, 1),
        "bar1_deep_multistep_free_pct": round(100.0 * deep_free_hits / n_d, 1),
        "bar1_openbook_choice_pct": round(100.0 * ob_choice_hits / n_ob, 1),
        "bar1_openbook_free_pct": round(100.0 * ob_free_hits / n_ob, 1),
        "bar1_counterfactual_override_pct": round(100.0 * cf_override_hits / n_f, 1),
        "bar1_counterfactual_free_pct": round(100.0 * cf_free_hits / n_f, 1),
        "bar1_counterfactual_margin": round(float(np.mean(cf_margins)), 3),
        "bar2_trivia_free_pct": round(100.0 * cb_free_hits / n_f, 1),
        "bar2_trivia_10way_pct": round(100.0 * cb_choice_hits / n_f, 1),
        "bar2_trivia_margin": round(float(np.mean(cb_margins)), 3),
        "bar2_samples": cb_samples,
    }


def _install_head_mask_hooks(
    text_model: Any,
    cut_head_meta: List[Dict[str, Any]],
    head_dc_by_layer: Optional[Dict[int, torch.Tensor]] = None,
) -> List[Any]:
    """Install exact zero-overhead pre-hooks on `o_proj` / `out_proj` to silence cut heads + optional pure-weight DC bias."""
    by_layer: Dict[int, List[int]] = {}
    for hm in cut_head_meta:
        by_layer.setdefault(int(hm["layer"]), []).append(int(hm["head"]))

    handles = []
    for r, h_list in by_layer.items():
        blk = text_model.layers[r]
        if hasattr(blk, "self_attn"):
            proj = blk.self_attn.o_proj
            hd = int(blk.self_attn.head_dim)
            H_r = int(proj.in_features) // hd
        else:
            proj = blk.linear_attn.out_proj
            hd = int(blk.linear_attn.head_v_dim)
            H_r = int(blk.linear_attn.num_v_heads)

        h_idx = sorted(set(h_list))

        def _make_pre(indices: List[int], H_loc: int, d_loc: int):
            def _hook(_mod, inp):
                x = inp[0]
                shape_orig = x.shape
                xv = x.view(*shape_orig[:-1], H_loc, d_loc).clone()
                xv[..., indices, :] = 0
                return (xv.view(*shape_orig),)
            return _hook

        handles.append(proj.register_forward_pre_hook(_make_pre(h_idx, H_r, hd)))

        if head_dc_by_layer is not None and r in head_dc_by_layer:
            dc_vec = head_dc_by_layer[r]

            def _make_post(bias_v: torch.Tensor):
                def _post(_mod, _inp, out):
                    return out + bias_v.to(device=out.device, dtype=out.dtype)
                return _post

            handles.append(proj.register_forward_hook(_make_post(dc_vec)))
    return handles


def _install_switch_mask_hooks(
    text_model: Any,
    cut_switch_mask: Optional[torch.Tensor],
    sw_dc_mean_a: Optional[torch.Tensor] = None,
) -> List[Any]:
    """Install exact pre/post hooks on `mlp.down_proj` to silence cut switches + optional zero-text DC bias."""
    if cut_switch_mask is None:
        return []
    handles = []
    n_layers = int(cut_switch_mask.shape[0])
    for r in range(n_layers):
        mask_r = cut_switch_mask[r].bool()
        if not bool(mask_r.any().item()):
            continue
        down_proj = text_model.layers[r].mlp.down_proj
        dev_w = down_proj.weight.device
        idx_r = torch.nonzero(mask_r, as_tuple=False).squeeze(-1).to(dev_w)

        def _make_sw_pre(cut_idx: torch.Tensor):
            def _hook(_mod, inp):
                x = inp[0].clone()
                x[..., cut_idx] = 0
                return (x,)
            return _hook

        handles.append(down_proj.register_forward_pre_hook(_make_sw_pre(idx_r)))

        if sw_dc_mean_a is not None:
            mean_a_cut = sw_dc_mean_a[r][mask_r].to(device=dev_w, dtype=torch.float32)
            W_d_cut = down_proj.weight.detach()[:, idx_r].float()
            dc_vec = (W_d_cut @ mean_a_cut).detach()  # exact zero-text resting-balance vector [d]!

            def _make_sw_post(bias_v: torch.Tensor):
                def _post(_mod, _inp, out):
                    return out + bias_v.to(device=out.device, dtype=out.dtype)
                return _post

            handles.append(down_proj.register_forward_hook(_make_sw_post(dc_vec)))
    return handles


def _build_matched_switch_control(
    cut_switch_mask: torch.Tensor,
    sw_out_rms: torch.Tensor,
) -> torch.Tensor:
    """Same-layer, same-count loudness-matched non-cut switch control mask."""
    n_layers, M = int(cut_switch_mask.shape[0]), int(cut_switch_mask.shape[1])
    ctrl_mask = torch.zeros((n_layers, M), dtype=torch.bool)
    for r in range(n_layers):
        cut_idx = torch.nonzero(cut_switch_mask[r].bool(), as_tuple=False).squeeze(-1).tolist()
        if not cut_idx:
            continue
        rms_r = sw_out_rms[r].float().numpy()
        keep_cands = [j for j in range(M) if not bool(cut_switch_mask[r, j].item())]
        # Sort both cut switches and kept candidates by loudness for O(M log M) nearest-neighbor matching!
        cut_sorted = sorted(cut_idx, key=lambda j: float(rms_r[j]))
        keep_sorted = sorted(keep_cands, key=lambda j: float(rms_r[j]))
        kp = 0
        used_k = set()
        for ci in cut_sorted:
            target = float(rms_r[ci])
            while kp + 1 < len(keep_sorted) and abs(float(rms_r[keep_sorted[kp + 1]]) - target) <= abs(
                float(rms_r[keep_sorted[kp]]) - target
            ):
                kp += 1
            # Walk outward if kp already used
            chosen = None
            for delta in range(len(keep_sorted)):
                for cand_p in (kp + delta, kp - delta):
                    if 0 <= cand_p < len(keep_sorted) and keep_sorted[cand_p] not in used_k:
                        chosen = keep_sorted[cand_p]
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                ctrl_mask[r, chosen] = True
                used_k.add(chosen)
    return ctrl_mask


def run_sealed_exam(
    map_pt_path: str,
    ruler_pt_path: str,
    model_path: str = "Qwen/Qwen3.5-2B",
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Run strictly separated Sealed Final Exam ONCE on an already-locked Core artifact."""
    set_exact_determinism()
    t0 = time.perf_counter()

    # 1. Blind Read-Only Geometry Readout against `ruler_targets.pt` (`Half B`)
    mp = torch.load(map_pt_path, map_location="cpu", weights_only=False)
    if "axis_memory_bank" in mp.get("head_axes", {}):
        from path_first.verify_reasoning_core_geometry import grade_fv2_against_ruler
        geo_grade = grade_fv2_against_ruler(map_pt_path, ruler_pt_path)
    else:
        geo_grade = grade_against_ruler(map_pt_path, ruler_pt_path)

    # 2. Load already-locked Core artifact + frozen model + tokenizer (strictly read-only exam!)
    locked = mp["locked_core"]
    head_meta = mp["head_meta"]
    head_feats = mp["head_feats"]
    cut_indices: List[int] = locked["cut_head_indices"]
    cut_meta: List[Dict[str, Any]] = locked["cut_head_meta"]
    head_dc_means: torch.Tensor = locked["head_dc_means"]

    cut_sw_mask: Optional[torch.Tensor] = locked.get("cut_switch_mask")
    sw_dc_mean_a: Optional[torch.Tensor] = locked.get("sw_dc_mean_a")
    n_sw_cut = int(cut_sw_mask.sum().item()) if cut_sw_mask is not None else 0
    n_sw_tot = int(cut_sw_mask.numel()) if cut_sw_mask is not None else 0

    # Build same-size Loudness-Matched Control for heads (and switches if present!)
    cut_set = set(cut_indices)
    out_rms = head_feats["head_out_rms"].float().numpy()
    ctrl_indices: List[int] = []
    used_ctrl = set(cut_set)
    for ci in cut_indices:
        c_layer = head_meta[ci]["layer"]
        c_kind = head_meta[ci]["kind"]
        c_rms = out_rms[ci]
        cands = [
            j for j in range(len(head_meta))
            if j not in used_ctrl and head_meta[j]["kind"] == c_kind and abs(head_meta[j]["layer"] - c_layer) <= 3
        ]
        if not cands:
            cands = [j for j in range(len(head_meta)) if j not in used_ctrl]
        best_j = min(cands, key=lambda j: abs(out_rms[j] - c_rms))
        ctrl_indices.append(best_j)
        used_ctrl.add(best_j)
    ctrl_meta = [head_meta[j] for j in ctrl_indices]

    ctrl_sw_mask: Optional[torch.Tensor] = None
    if cut_sw_mask is not None and n_sw_cut > 0:
        ctrl_sw_mask = _build_matched_switch_control(cut_sw_mask, mp["sw_feats"]["out_rms"])

    def _dc_by_layer(idxs: List[int]) -> Dict[int, torch.Tensor]:
        by_l: Dict[int, torch.Tensor] = {}
        for idx in idxs:
            r = int(head_meta[idx]["layer"])
            by_l[r] = by_l[r] + head_dc_means[idx] if r in by_l else head_dc_means[idx].clone()
        return by_l

    from qwen_loader import load_qwen35_backbone

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_model, lm_head, tok, _, dtype = load_qwen35_backbone(model_path, dev=dev)

    # Exact 0%-cut identity verification (with BOTH head & switch hook infrastructure active!)
    test_ids = tok.encode("The capital of Japan is", return_tensors="pt").to(dev)
    with torch.no_grad():
        ref_logits = lm_head(text_model(input_ids=test_ids, use_cache=False).last_hidden_state[:, -1, :])
        h0 = _install_head_mask_hooks(text_model, [])
        s0 = _install_switch_mask_hooks(
            text_model,
            torch.zeros_like(cut_sw_mask) if cut_sw_mask is not None else None,
            None,
        )
        chk_logits = lm_head(text_model(input_ids=test_ids, use_cache=False).last_hidden_state[:, -1, :])
        for h in h0 + s0:
            h.remove()
        id_diff = float((ref_logits - chk_logits).abs().max().item())

    print(f"\n=== SEALED LIVE TWO-BAR FINAL EXAM (0%-cut identity diff = {id_diff:.2e}) ===")
    print(
        f"Blind-Locked Core: cutting {len(cut_indices)}/{len(head_meta)} heads "
        f"& {n_sw_cut}/{n_sw_tot} switches"
    )
    cut_labels = [f"L{m['layer']}_{m['kind'][:2]}h{m['head']}" for m in cut_meta[:16]]
    print(f"  Cut heads: {cut_labels}")

    arm_untouched = _score_prompts(text_model, lm_head, tok, dev)

    # Arm 2A: Blind-Locked Core (Zero-Text DC Preserved!)
    h_core = _install_head_mask_hooks(text_model, cut_meta, _dc_by_layer(cut_indices))
    s_core = _install_switch_mask_hooks(text_model, cut_sw_mask, sw_dc_mean_a)
    arm_core_dc = _score_prompts(text_model, lm_head, tok, dev)
    for h in h_core + s_core:
        h.remove()

    # Arm 2B: Blind-Locked Core (Zero DC, raw cut)
    h_core_raw = _install_head_mask_hooks(text_model, cut_meta, None)
    s_core_raw = _install_switch_mask_hooks(text_model, cut_sw_mask, None)
    arm_core_raw = _score_prompts(text_model, lm_head, tok, dev)
    for h in h_core_raw + s_core_raw:
        h.remove()

    # Arm 3: Same-Size Loudness-Matched Control (with identical Zero-Text DC!)
    h_ctrl = _install_head_mask_hooks(text_model, ctrl_meta, _dc_by_layer(ctrl_indices))
    s_ctrl = _install_switch_mask_hooks(text_model, ctrl_sw_mask, sw_dc_mean_a)
    arm_ctrl_dc = _score_prompts(text_model, lm_head, tok, dev)
    for h in h_ctrl + s_ctrl:
        h.remove()

    def _fmt_arm(name: str, a: Dict[str, Any]) -> str:
        return (
            f"{name:24s} | Reas={a['bar1_reasoning_choice_pct']:5.1f}%/{a['bar1_reasoning_free_pct']:5.1f}% | "
            f"Deep={a['bar1_deep_multistep_choice_pct']:5.1f}% | "
            f"OB={a['bar1_openbook_choice_pct']:5.1f}%/{a['bar1_openbook_free_pct']:5.1f}% | "
            f"CF={a['bar1_counterfactual_override_pct']:5.1f}% (m={a['bar1_counterfactual_margin']:+5.2f}) | "
            f"TRIVIA={a['bar2_trivia_free_pct']:5.1f}% free / {a['bar2_trivia_10way_pct']:5.1f}% 10w (m={a['bar2_trivia_margin']:+5.2f})"
        )

    print(_fmt_arm("Untouched Qwen3.5-2B", arm_untouched))
    print(_fmt_arm("Blind Core (Zero-DC)", arm_core_dc))
    print(_fmt_arm("Blind Core (Raw Cut)", arm_core_raw))
    print(_fmt_arm("Matched Control (DC)", arm_ctrl_dc))

    exam_out = {
        "strictly_sealed_readonly_exam": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "zero_cut_identity_diff": id_diff,
        "blind_locked_core": {
            "rule": locked["rule"],
            "n_heads_total": locked["n_heads_total"],
            "n_heads_kept": locked["n_heads_kept"],
            "n_heads_cut": locked["n_heads_cut"],
            "cut_head_meta": cut_meta,
            "ctrl_head_meta": ctrl_meta,
            "n_switches_total": n_sw_tot,
            "n_switches_cut": n_sw_cut,
        },
        "live_two_bar_exam": {
            "untouched": arm_untouched,
            "blind_core_dc": arm_core_dc,
            "blind_core_raw": arm_core_raw,
            "matched_control_dc": arm_ctrl_dc,
        },
        "blind_geometry_grade": geo_grade,
        "closure_curves": {
            "head_closure_curve": mp.get("head_closure_curve", mp.get("strain_growth_curve")),
            "switch_closure_curve": mp.get("switch_closure_curve"),
        },
    }
    if out_json:
        atomic_json_save(exam_out, out_json)
        print(f"\n[saved sealed exam] {out_json}")
    return exam_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Strictly Separated Sealed Final Exam (Read-Only)")
    ap.add_argument("--map_pt", type=str, required=True)
    ap.add_argument(
        "--ruler_pt",
        type=str,
        default="research/reasoning_geometry/weight_calculus/out/readonly_ruler/ruler_targets.pt",
    )
    ap.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--out_json", type=str, default="")
    args = ap.parse_args()
    run_sealed_exam(args.map_pt, args.ruler_pt, model_path=args.model, out_json=args.out_json or None)


if __name__ == "__main__":
    main()
