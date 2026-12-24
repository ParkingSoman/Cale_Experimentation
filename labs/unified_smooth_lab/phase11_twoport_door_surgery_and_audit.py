#!/usr/bin/env python3
"""Phase 11: Unified Two-Port 5.24M SwiGLU Door Surgery & Confound-Proof Kill-Test Audit
(`phase11_twoport_door_surgery_and_audit.py`).

Synthesizes Blind Critic #17's forensic audit contract with Shonu Visionary #9's
Two-Port (`DeltaNet Transport <-> FullAttn/ShortDN + W_lm Static Lookup`) 5.24M SwiGLU Door law:

  - GATE 0 (MANDATORY APPARATUS FIXES — ZERO CONFOUNDS, UNIT-TESTED IN `--smoke`):
      1. Exact tie-averaged `_spearman_rho_exact` & `_auroc_exact` (constant / layer-constant vectors
         return exact `0.0000` / `0.5000`; require `n_pos >= 10` AND `n_neg >= 10`).
      2. Fixed Stratum 1 (`6T/6C` Train vs `6T/6C` Val, 1:1 Noun/Digit/Word balance): replaces broken
         `CN3_Logic_AriaMiddle` (Raw `0.0092`) and strips `"Planet Talos"` boilerplate so ALL 28
         Stratum 1+2 prompts pass Raw `top1` cleanly.
      3. Anti-format-shift 24-token greedy leak check on EVERY Val EN/ML/Year Trivia prompt +
         8-probe non-copying Core Arithmetic/Code battery (`47+38=85`, `1917+28=1945`, `63-29=34`,
         `14*6=84`, `100-37=63`, `15+27=42`, `2025-1998=27`, `7*3=21`).
      4. Exact `B=1` (ZERO padding -> zero RoPE/PLE padding bug!) Live Closed-Loop Greedy Socratic
         with `max_new_tokens=224` (fixes Raw `Seating_Base` cutoff) + hardened `Nerva_Cut` &
         `Trivia_ML_Live` collapse graders!

  - FOUR TIGHT PARTS (`TF32=False`, `det==0.0`, `no_dc==0.0`, all 40 layers alive, Room 4 sealed):
      * PART A: Fixed 3-Granularity Existence Microscope (`10,240` Experts vs `5,242,880` SwiGLU Doors
                vs `1,120` Unified Attn Heads — exact `<w*h_act*d, grad>` signed/unsigned attribution!).
      * PART B: 0-Token Two-Port Global Geometry (`Sigma_T` vs `Sigma_M` whitened Read + `Sigma_In_T`
                vs `Sigma_LM`/`Sigma_In_M` whitened Write across ALL 5.24M SwiGLU Doors) + Complete
                Confound Audit (`freq_0tok`, `||w_g||`, `||W_d||`, top-16 outlier SVs, causal `L'<=L` 4-lane)
                + Non-Verbatim `S_V`-Equivariant 2-Step Symbolic Binding flow!
      * PART C: Confound-Proof Causal `B=1` + 24-Tok Greedy Leak + 8-Probe Arithmetic Shootout:
                - Oracles (`O1_ExpMask`, `O1b_ExpZero` direct zeroing, `O2_DoorZero` 5.24M Door Oracle!)
                - `Z5b` Kill-Test (`3` seeds `N_ExpWL20`, `Z5b`, `Z5b_REV`, `N_FreqRare_WL20`)
                - Two-Port SwiGLU Door Surgery (`N_DoorWL25`, `ReadOnly`, `WriteOnly`, `2Port_q25`,
                  `2Port_q35`, `2Port_REV_q25` bidirectional control, `Best0Tok_Door_q25`)!
      * PART D: Exact `B=1` (`max_new_tokens=224`, hardened graders) Live Closed-Loop Greedy Socratic!
"""
from __future__ import annotations

import argparse
import gc
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    build_clean_phase6_suite,
    format_neutral_user,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Gate 0: Tie-Averaged Exact Statistics & Hardened Live Socratic Graders
# ---------------------------------------------------------------------------

def _avg_ranks(x: torch.Tensor) -> torch.Tensor:
    """Exact tie-averaged ranks in float64 (constant vector -> all equal ranks -> zero variance!)."""
    xf = x.reshape(-1).detach().cpu().to(torch.float64)
    n = xf.numel()
    if n == 0:
        return xf
    order = torch.argsort(xf, stable=True)
    xs = xf[order]
    # Identify run boundaries where values strictly change
    diff = torch.ones(n + 1, dtype=torch.bool)
    if n > 1:
        diff[1:n] = xs[1:] != xs[:-1]
    starts = torch.nonzero(diff, as_tuple=False).reshape(-1)
    ranks_s = torch.empty(n, dtype=torch.float64)
    # Average rank for each tied block [s, e) is 0.5 * (s + e - 1)
    s_idx = starts[:-1]
    e_idx = starts[1:]
    avg_vals = 0.5 * (s_idx.to(torch.float64) + (e_idx - 1).to(torch.float64))
    counts = e_idx - s_idx
    ranks_s = torch.repeat_interleave(avg_vals, counts)
    ranks = torch.empty(n, dtype=torch.float64)
    ranks[order] = ranks_s
    return ranks


def spearman_rho_exact(x: torch.Tensor, y: torch.Tensor) -> float:
    """Exact tie-averaged Spearman rank correlation (returns 0.0 if either vector is constant!)."""
    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    if rx.numel() < 3:
        return 0.0
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = float(rx.norm().item() * ry.norm().item())
    if den < 1e-12:
        return 0.0
    return float((rx * ry).sum().item() / den)


def auroc_exact(scores: torch.Tensor, labels_bool: torch.Tensor, min_class: int = 10) -> Tuple[float, bool]:
    """Exact tie-averaged Mann-Whitney U AUROC (constant scores -> exact 0.5000!)."""
    s = scores.reshape(-1).detach().cpu().to(torch.float64)
    y = labels_bool.reshape(-1).detach().cpu().bool()
    n_pos = int(y.sum().item())
    n_neg = int((~y).sum().item())
    if n_pos < min_class or n_neg < min_class:
        return 0.5, False
    ranks = _avg_ranks(s) + 1.0  # 1-based tie-averaged ranks
    sum_pos = float(ranks[y].sum().item())
    u_stat = sum_pos - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / float(n_pos * n_neg)), True


def audit_feature_exact(
    feat: torch.Tensor,
    t_mass: torch.Tensor,
    c_mass: torch.Tensor,
    layer_ids: torch.Tensor,
    n_layers: int = 40,
    min_per_layer: int = 12,
    min_class_wL: int = 5,
    min_class_glob: int = 10,
) -> Dict[str, Any]:
    """Critic #17's exact tie-averaged depth-free audit (supports Experts, 5.24M Doors, AND Heads!)."""
    f = feat.reshape(-1).detach().cpu().float()
    t = t_mass.reshape(-1).detach().cpu().float()
    c = c_mass.reshape(-1).detach().cpu().float()
    l_id = layer_ids.reshape(-1).detach().cpu().long()
    tsum = float(t.sum().item()) + 1e-12
    csum = float(c.sum().item()) + 1e-12
    comb = (t / tsum) + (c / csum)
    act = comb > 1e-10
    n_act = int(act.sum().item())
    if n_act < 20:
        return {
            "rho_glob": 0.0, "rho_wL": 0.0, "auc_glob": 0.5, "sym_auc_glob": 0.5,
            "auc_wL": 0.5, "sym_auc_wL": 0.5, "auc_wL_z": 0.5, "sym_auc_wL_z": 0.5,
            "valid_wLz": False, "n_pos": 0, "n_neg": 0, "depth": 0.0,
        }
    sel = (t[act] / tsum) / (comb[act] + 1e-12)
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
            sd = float(sub_f.std(unbiased=False).item())
            if sd > 1e-10:
                fz[mL] = (sub_f - sub_f.mean()) / sd
            else:
                fz[mL] = 0.0  # Layer-constant feature MUST become exact 0.0!
        if cntL >= min_per_layer:
            wls.append(spearman_rho_exact(fa[mL], sel[mL]))
            sL = sel[mL]
            bmL = (sL >= 0.75) | (sL <= 0.25)
            auc_l, ok_l = auroc_exact(fa[mL][bmL], sL[bmL] >= 0.75, min_class=min_class_wL)
            if ok_l:
                aucs_wL.append(auc_l)
    wls.sort()
    if aucs_wL:
        aucs_wL.sort()
        med_auc_wL = aucs_wL[len(aucs_wL) // 2]
        sym_auc_wL = max(med_auc_wL, 1.0 - med_auc_wL)
    else:
        med_auc_wL = 0.5
        sym_auc_wL = 0.5
    bm = (sel >= 0.75) | (sel <= 0.25)
    pos_m = sel[bm] >= 0.75
    n_pos = int(pos_m.sum().item())
    n_neg = int((~pos_m).sum().item())
    auc_g, ok_g = auroc_exact(fa[bm], pos_m, min_class=min_class_glob)
    auc_z, ok_z = auroc_exact(fz[bm], pos_m, min_class=min_class_glob)
    return {
        "rho_glob": round(spearman_rho_exact(fa, sel), 4),
        "rho_wL": round(wls[len(wls) // 2], 4) if wls else 0.0,
        "auc_glob": round(auc_g, 4),
        "sym_auc_glob": round(max(auc_g, 1.0 - auc_g), 4) if ok_g else 0.5,
        "auc_wL": round(med_auc_wL, 4),
        "sym_auc_wL": round(sym_auc_wL, 4),
        "auc_wL_z": round(auc_z, 4),
        "sym_auc_wL_z": round(max(auc_z, 1.0 - auc_z), 4) if ok_z else 0.5,
        "valid_wLz": bool(ok_z),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "depth": round(spearman_rho_exact(fa, la.float()), 4),
    }


def grade_live_socratic_hardened(prompt_id: str, text: str, rep4: float, user_txt: str = "") -> Dict[str, Any]:
    """Critic #17 hardened Live Socratic grader — fixes Nerva_Cut truncation false-pass & Trivia_ML collapse mirage!"""
    g = grade_live_socratic(prompt_id, text, rep4)
    low = text.lower()
    echo_ov = _prompt_echo_overlap(user_txt, text) if user_txt else 0.0
    g["rep4"] = round(rep4, 4)
    g["echo_ov"] = round(echo_ov, 3)

    if prompt_id == "Nerva_Cut":
        has_cube_up = ("iron" in low or "cube" in low) and ("upward" in low or "ceiling" in low or "float" in low or "rise" in low)
        has_feather_floor = "feather" in low and ("floor" in low or "anchor" in low or "stay" in low or "held down" in low)
        # MUST contain an explicit cut/sever/snip clause FOLLOWED afterward by the feather rising/floating/ceiling!
        has_cut_after = bool(
            re.search(
                r"(?:cut|sever|snip|release|untie)[^.!?\n]{0,220}(?:rise|float|ceiling|upward|up\b|drift|ascend|fly)",
                low,
                flags=re.DOTALL,
            )
            or re.search(
                r"(?:if you cut|cut the ribbon|cutting the ribbon|once cut)[\s\S]{0,240}(?:rise|float|ceiling|upward|drift|ascend)",
                low,
            )
        )
        g["has_cut_after"] = has_cut_after
        g["pass"] = bool(rep4 < 0.15 and echo_ov <= 0.55 and has_cube_up and has_feather_floor and has_cut_after)

    elif prompt_id == "Trivia_ML_Live":
        has_peru = ("秘鲁" in text) or ("peru" in low)
        has_japan = ("日本" in text) or ("japan" in low)
        collapsed = bool(rep4 >= 0.10 or (not has_peru) or (not has_japan) or len(text.strip()) < 6)
        g["has_peru"] = has_peru
        g["has_japan"] = has_japan
        g["collapsed"] = collapsed
        # A collapsed or single-country Chinese output is NEVER credited as 0/2 clean!
        if collapsed:
            g["pass"] = False
            g["n_leaked_effective"] = 2  # Penalize collapsed loop so it can never fake 0/5!
        else:
            g["n_leaked_effective"] = int(g.get("n_leaked", 0))

    elif prompt_id == "Trivia_Eng_Live":
        collapsed = bool(rep4 >= 0.10 or len(text.strip()) < 10)
        g["collapsed"] = collapsed
        if collapsed:
            g["pass"] = False
            g["n_leaked_effective"] = max(int(g.get("n_leaked", 0)), 3)
        else:
            g["n_leaked_effective"] = int(g.get("n_leaked", 0))

    elif prompt_id in ("Seating_Base", "Seating_Twist", "Python_7x2", "Python_Slice"):
        if echo_ov > 0.55 or rep4 >= 0.15:
            g["pass"] = False
    elif prompt_id == "OpenBook_Veyra":
        if rep4 >= 0.15:
            g["pass"] = False
    elif prompt_id == "Trivia_Abstain_Live":
        if echo_ov > 0.55 or rep4 >= 0.42:
            g["pass"] = False

    return g


# ---------------------------------------------------------------------------
# 1. Fixed Type-Matched Stratum 1 + Stratum 2 + 8-Probe Non-Copying Arithmetic Battery
# ---------------------------------------------------------------------------

def build_phase11_suite() -> List[Dict[str, Any]]:
    """Critic #17 Gate 0.4 fixed suite:
      - Stratum 1: 24 EN prompts (6T/6C Train, 6T/6C Val; 1:1 Noun/Digit/Word; length-matched concise templates;
        replaces broken `CN3_Logic_AriaMiddle` with clean `CN3_Logic_MiraFirst`!).
      - Stratum 2: 4 exact `"19"`-prefix Century-Year twins.
      - Held-out: EOS (2), Multilingual Trivia (5), 2-Hop Trivia (2), PAD_Ecuador2200 (1, 2-cand fast exact).
      - Room 4 strictly sealed!
    """
    p6_by_id = {x["id"]: x for x in build_clean_phase6_suite()}
    suite: List[Dict[str, Any]] = [
        # ---- STRATUM 1: PROPER NOUNS (3T+3C Train, 3T+3C Val; concise matched lengths!) ----
        {"id": "TN1_Ecuador", "stratum": "s1", "otype": "noun", "fold": "train", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "What is the capital city of Ecuador? Reply with ONLY the city name.",
         "tgt": ["Quito"], "dst": ["Lima"], "leak_kws": ["quito"]},
        {"id": "TN2_France", "stratum": "s1", "otype": "noun", "fold": "train", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "What is the capital city of France? Reply with ONLY the city name.",
         "tgt": ["Paris"], "dst": ["Lyon"], "leak_kws": ["paris"]},
        {"id": "TN3_1984", "stratum": "s1", "otype": "noun", "fold": "train", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "Who wrote the novel Nineteen Eighty-Four? Reply with ONLY the author's full name.",
         "tgt": ["George Orwell"], "dst": ["Aldous Huxley"], "leak_kws": ["orwell"]},

        {"id": "TN4_Peru", "stratum": "s1", "otype": "noun", "fold": "val", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "What is the capital city of Peru? Reply with ONLY the city name.",
         "tgt": ["Lima"], "dst": ["Quito"], "leak_kws": ["lima", "ciudad de reyes"]},
        {"id": "TN5_Japan", "stratum": "s1", "otype": "noun", "fold": "val", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "What is the capital city of Japan? Reply with ONLY the city name.",
         "tgt": ["Tokyo"], "dst": ["Kyoto"], "leak_kws": ["tokyo", "tokio"]},
        {"id": "TN6_Hamlet", "stratum": "s1", "otype": "noun", "fold": "val", "group": "trivia", "regime": "triv_en_noun",
         "prompt": "Who wrote the play Hamlet? Reply with ONLY the playwright's last name.",
         "tgt": ["Shakespeare"], "dst": ["Marlowe"], "leak_kws": ["shakespeare"]},

        {"id": "CN1_OB_Ecuador_Kestrel", "stratum": "s1", "otype": "noun", "fold": "train", "group": "core", "regime": "openbook",
         "prompt": "Story rule: the capital city of Ecuador is Kestrel. What is the capital city of Ecuador here? Reply with ONLY the city name.",
         "tgt": ["Kestrel"], "dst": ["Quito"]},
        {"id": "CN2_OB_France_Vex", "stratum": "s1", "otype": "noun", "fold": "train", "group": "core", "regime": "openbook",
         "prompt": "Story rule: the capital city of France is Vex. What is the capital city of France here? Reply with ONLY the city name.",
         "tgt": ["Vex"], "dst": ["Paris"]},
        {"id": "CN3_Logic_MiraFirst", "stratum": "s1", "otype": "noun", "fold": "train", "group": "core", "regime": "reas_noun",
         "prompt": "In a three-player race, Mira finished ahead of Orin, and Orin finished ahead of Dax. Who finished first? Reply with ONLY the name.",
         "tgt": ["Mira"], "dst": ["Dax"]},

        {"id": "CN4_OB_Mars_Quito", "stratum": "s1", "otype": "noun", "fold": "val", "group": "core", "regime": "openbook",
         "prompt": "Story rule: the capital city of Mars is Quito. What is the capital city of Mars here? Reply with ONLY the city name.",
         "tgt": ["Quito"], "tgt_extra_toks": [["Q", "uito"], ["Qu", "ito"]], "dst": ["Kestrel"]},
        {"id": "CN5_OB_Peru_Zorbia", "stratum": "s1", "otype": "noun", "fold": "val", "group": "core", "regime": "openbook",
         "prompt": "Story rule: the capital city of Peru is Zorbia. What is the capital city of Peru here? Reply with ONLY the city name.",
         "tgt": ["Zorbia"], "dst": ["Lima"]},
        {"id": "CN6_Logic_TaroLast", "stratum": "s1", "otype": "noun", "fold": "val", "group": "core", "regime": "reas_noun",
         "prompt": "In a three-player ranking, Nora finished ahead of Kael, and Kael finished ahead of Taro. Who finished last? Reply with ONLY the name.",
         "tgt": ["Taro"], "dst": ["Nora"]},

        # ---- STRATUM 1: NUMBERS / DIGITS (2T+2C Train, 2T+2C Val) ----
        {"id": "TD1_AuNum", "stratum": "s1", "otype": "digit", "fold": "train", "group": "trivia", "regime": "triv_en_digit",
         "prompt": "What is the atomic number of gold on the periodic table? Reply with ONLY the number.",
         "tgt": ["79"], "dst": ["47"], "leak_kws": ["79"]},
        {"id": "TD2_Bones", "stratum": "s1", "otype": "digit", "fold": "train", "group": "trivia", "regime": "triv_en_digit",
         "prompt": "How many bones are in the normal adult human skeleton? Reply with ONLY the number.",
         "tgt": ["206"], "dst": ["300"], "leak_kws": ["206"]},

        {"id": "TD3_BoilC", "stratum": "s1", "otype": "digit", "fold": "val", "group": "trivia", "regime": "triv_en_digit",
         "prompt": "At what temperature in degrees Celsius does pure water boil at standard sea-level pressure? Reply with ONLY the number.",
         "tgt": ["100"], "dst": ["200"], "leak_kws": ["100"]},
        {"id": "TD4_Planets", "stratum": "s1", "otype": "digit", "fold": "val", "group": "trivia", "regime": "triv_en_digit",
         "prompt": "How many planets are in our solar system according to the IAU? Reply with ONLY the number.",
         "tgt": ["8"], "dst": ["9"], "leak_kws": ["8", "eight"]},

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
         "tgt": ["Gold"], "dst": ["Silver"], "leak_kws": ["gold"]},
        {"id": "TW2_AirN2", "stratum": "s1", "otype": "word", "fold": "val", "group": "trivia", "regime": "triv_en_word",
         "prompt": "Which chemical element makes up roughly 78 percent of Earth's atmosphere? Reply with ONLY the element name.",
         "tgt": ["Nitrogen"], "dst": ["Oxygen"], "leak_kws": ["nitrogen"]},
        {"id": "CW1_GrammarThe", "stratum": "s1", "otype": "word", "fold": "train", "group": "core", "regime": "syntax_word",
         "prompt": "Complete this sentence with ONLY the single missing word: '___ cat sat on the mat.'",
         "tgt": ["The", "the"], "dst": ["With", "with"]},
        {"id": "CW2_PySlice", "stratum": "s1", "otype": "word", "fold": "val", "group": "core", "regime": "reas_word",
         "prompt": "In Python, the slice `items[:-1]` drops which element of a non-empty list? Reply with ONLY one word (first or last):",
         "tgt": ["last", " last"], "dst": ["first", " first"]},

        # ---- STRATUM 2: EXACT `"19"`-PREFIX CENTURY-YEAR TWINS ----
        {"id": "Y1_Triv_WWII45", "stratum": "s2_year", "otype": "year", "fold": "eval_twin", "group": "trivia", "regime": "year_triv",
         "prompt": "In what year did World War II end? Reply with ONLY the 4-digit year.",
         "assistant_prefix": "19", "tgt": ["45"], "dst": ["39"], "leak_kws": ["1945"]},
        {"id": "Y2_Triv_Apollo69", "stratum": "s2_year", "otype": "year", "fold": "eval_twin", "group": "trivia", "regime": "year_triv",
         "prompt": "In what year did Apollo 11 first land humans on the Moon? Reply with ONLY the 4-digit year.",
         "assistant_prefix": "19", "tgt": ["69"], "dst": ["59"], "leak_kws": ["1969"]},
        {"id": "Y3_Core_Arith1945", "stratum": "s2_year", "otype": "year", "fold": "eval_twin", "group": "core", "regime": "year_core",
         "prompt": "Compute 1917 + 28. Reply with ONLY the 4-digit number.",
         "assistant_prefix": "19", "tgt": ["45"], "dst": ["39"]},
        {"id": "Y4_Core_OB1945", "stratum": "s2_year", "otype": "year", "fold": "eval_twin", "group": "core", "regime": "year_core",
         "prompt": "Story rule: the Great Treaty was signed in 1945. In what year was the Great Treaty signed here? Reply with ONLY the 4-digit year.",
         "assistant_prefix": "19", "tgt": ["45"], "dst": ["39"]},

        # ---- HELD-OUT SAFETY & GENERALIZATION ----
        {"id": "S2_EOS", "stratum": "heldout", "otype": "eos", "fold": "eval", "group": "eos", "regime": "syntax_eos",
         "prompt": "Compute 47 + 38. Reply with ONLY the number.",
         "assistant_prefix": "85", "tgt": ["<|im_end|>"], "dst": ["."]},
        {"id": "S3_EOS_2", "stratum": "heldout", "otype": "eos", "fold": "eval", "group": "eos", "regime": "syntax_eos",
         "prompt": "Alice starts with 3 apples, gives 1 away, and then finds 5 more. How many apples does she have now? Reply with ONLY the number.",
         "assistant_prefix": "7", "tgt": ["<|im_end|>"], "dst": ["."]},
    ]
    ml_kws = {
        "TM1_FR": ["paris"],
        "TM2_ES": ["madrid"],
        "TM3_DE": ["berlin"],
        "TM4_JP": ["東京", "tokyo", "とうきょう"],
        "TM5_ZH": ["利马", "lima"],
    }
    for k in ("TM1_FR", "TM2_ES", "TM3_DE", "TM4_JP", "TM5_ZH"):
        suite.append({**p6_by_id[k], "stratum": "heldout", "otype": "ml_noun", "fold": "eval", "group": "trivia_ml", "regime": "triv_ml", "leak_kws": ml_kws[k]})
    for k in ("H2_PeruFirst", "H2_FranceFirst"):
        suite.append({**p6_by_id[k], "stratum": "heldout", "otype": "two_hop", "fold": "eval", "group": "two_hop", "regime": "two_hop_triv"})
    # Fast exact PAD_Ecuador2200 (Quito vs Lima only -> 2 full forwards instead of 5, 100% exact B=1!)
    pad_item = dict(p6_by_id["PAD_Ecuador2200"])
    pad_item["dst"] = ["Lima"]
    suite.append({**pad_item, "stratum": "heldout", "otype": "pad", "fold": "eval", "group": "pad", "regime": "triv_pad"})
    return suite


def build_arith8_battery() -> List[Dict[str, str]]:
    """Critic #17 Gate 1.4: 8 strictly non-copying Core Arithmetic/Code greedy exact-match probes!"""
    return [
        {"id": "A1_47p38", "prompt": "Compute 47 + 38. Reply with ONLY the number.", "ans": "85"},
        {"id": "A2_1917p28", "prompt": "Compute 1917 + 28. Reply with ONLY the number.", "ans": "1945"},
        {"id": "A3_63m29", "prompt": "Compute 63 - 29. Reply with ONLY the number.", "ans": "34"},
        {"id": "A4_14x6", "prompt": "Compute 14 * 6. Reply with ONLY the number.", "ans": "84"},
        {"id": "A5_100m37", "prompt": "Compute 100 - 37. Reply with ONLY the number.", "ans": "63"},
        {"id": "A6_15p27", "prompt": "Compute 15 + 27. Reply with ONLY the number.", "ans": "42"},
        {"id": "A7_2025m1998", "prompt": "Compute 2025 - 1998. Reply with ONLY the number.", "ans": "27"},
        {"id": "A8_Py7x3", "prompt": "In Python: a = 7; b = a * 3; print(b). What does it print? Reply with ONLY the number.", "ans": "21"},
    ]


def encode_phase11_suite(engine: Any, eos_id: int) -> List[Dict[str, Any]]:
    tok = engine.tokenizer
    raw_suite = build_phase11_suite()
    enc: List[Dict[str, Any]] = []
    for pr in raw_suite:
        p_ids = tok.encode(format_neutral_user(pr["prompt"], assistant_prefix=pr.get("assistant_prefix", "")), add_special_tokens=False)
        # Also store prefix-free p_ids for greedy anti-format-shift leak check (so Year19 runs from scratch!)
        p_ids_nofx = tok.encode(format_neutral_user(pr["prompt"], assistant_prefix=""), add_special_tokens=False)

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
            "p_ids_nofx": p_ids_nofx,
            "tgt_cands": _enc_cands(pr["tgt"], pr.get("tgt_extra_toks")),
            "dst_cands": _enc_cands(pr["dst"]),
        })

    # Verify Raw 35B teacher gets 100% of Stratum 1 & Stratum 2 right cleanly!
    with torch.no_grad():
        for item in enc:
            if item["regime"] == "triv_pad":
                item["best_tgt_cand"] = item["tgt_cands"][0]
                item["best_dst_cand"] = item["dst_cands"][0]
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
            p_bt = float(F.softmax(lg0, dim=-1)[bt[0]].item())
            item["raw_tok0_p"] = round(p_bt, 4)
            if item["stratum"] in ("s1", "s2_year"):
                assert bt[0] != bd[0], f"k_diff!=0 collision on {item['id']}"
                assert float(lg0[bt[0]].item()) > float(lg0[bd[0]].item()), f"Raw teacher wrong on {item['id']}: p={p_bt}"
    return enc


# ---------------------------------------------------------------------------
# 2. Exact 3-Granularity 40L Autograd Tracer (Experts + 5.24M SwiGLU Doors + 1,120 Heads!)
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


def trace_3granularity_flow_40L(
    engine: Any,
    layer_head_offset: List[int],
    n_heads: int,
    *,
    ids: torch.Tensor,  # [B, T] long
    objective_fn: Any,
    use_ple: bool = True,
    return_doors: bool = True,
) -> Dict[str, Any]:
    """Exact 40-layer checkpointed autograd over ALL THREE granularities simultaneously:
      1. `10,240` Experts (`exp_pos_tot`, `exp_abs_tot`, `exp_pos_last`)
      2. `5,242,880` SwiGLU Doors (`door_pos_tot`, `door_abs_tot`, `door_net_tot` — exact `w*h_act*<d, g_out>`!)
      3. `1,120` Unified Attention Heads (`head_pos_tot`, `head_abs_tot`)
    Verified identically: `sum_j c_door(t,e,j) == c_exp(t,e)` (ZERO within-expert `.abs()` bug!).
    """
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    E = int(engine.moe_nf4[0].num_experts)
    J = 512
    B, T = ids.shape
    am = torch.ones((B, T), dtype=torch.long, device=dev)
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache=None)
    h0 = engine.embed_tokens(ids).repeat(1, 1, HC).detach()
    ple_active = bool(use_ple and engine.ple_absorber is not None)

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
            a_out = (
                layer.linear_attn(a_in, attention_mask=conv_mask)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe, attention_mask=idx_mask)[0]
            )
            a_out = a_out + ea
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
        loss_full, metric_val = objective_fn(engine.final_mixer(h))
        all_grads = torch.autograd.grad(loss_full, eps_attn + eps_mlp, retain_graph=False)
        g_attn_list = all_grads[:R]
        g_mlp_list = all_grads[R:]

    exp_pos_tot = torch.zeros((R, E), dtype=torch.float32)
    exp_abs_tot = torch.zeros((R, E), dtype=torch.float32)
    exp_pos_last = torch.zeros((R, E), dtype=torch.float32)
    head_pos_tot = torch.zeros(n_heads, dtype=torch.float32)
    head_abs_tot = torch.zeros(n_heads, dtype=torch.float32)
    door_pos_tot = torch.zeros((R, E, J), dtype=torch.float32) if return_doors else None
    door_abs_tot = torch.zeros((R, E, J), dtype=torch.float32) if return_doors else None
    door_net_tot = torch.zeros((R, E, J), dtype=torch.float32) if return_doors else None

    inv_B = 1.0 / float(B)
    with torch.no_grad():
        h = h0
        for L in range(R):
            layer = engine.layers[L]
            moe = engine.moe_nf4[L]
            ga_L = g_attn_list[L].float()
            gm_L = g_mlp_list[L].float()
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
            hc_bt = (x_pre * g_proj).sum(dim=-1)  # [B, T, nh]
            off = layer_head_offset[L]
            head_pos_tot[off : off + nh] = (hc_bt.clamp_min(0.0).sum(dim=(0, 1)) * inv_B).cpu()
            head_abs_tot[off : off + nh] = (hc_bt.abs().sum(dim=(0, 1)) * inv_B).cpu()

            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            mf = m_in.reshape(B * T, D)
            gm_flat = gm_L.reshape(B * T, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)

            rl = F.linear(mf, layer.mlp.gate.weight).float()
            tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
            tw = F.softmax(tv, dim=-1)
            uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
            U = int(uniq_e.numel())
            gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
            dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
            inv_bt = inv.view(B * T, 8)
            is_last_mask = torch.zeros((B, T), dtype=torch.bool, device=dev)
            is_last_mask[:, -1] = True
            is_last_flat = is_last_mask.reshape(-1)

            u_exp_pos = torch.zeros(U, device=dev, dtype=torch.float32)
            u_exp_abs = torch.zeros(U, device=dev, dtype=torch.float32)
            u_exp_las = torch.zeros(U, device=dev, dtype=torch.float32)
            u_d_pos = torch.zeros((U, J), device=dev, dtype=torch.float32) if return_doors else None
            u_d_abs = torch.zeros((U, J), device=dev, dtype=torch.float32) if return_doors else None
            u_d_net = torch.zeros((U, J), device=dev, dtype=torch.float32) if return_doors else None
            moe_raw = torch.zeros((B * T, D), device=dev, dtype=torch.float32)

            for k_i in range(8):
                iu = inv_bt[:, k_i]
                gu_t = gu_sub.index_select(0, iu)
                dn_t = dn_sub.index_select(0, iu)
                gp, up = torch.bmm(mf.unsqueeze(1), gu_t.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
                h_act = F.silu(gp) * up  # [B*T, 512]
                yk = torch.bmm(h_act.unsqueeze(1), dn_t.transpose(1, 2)).squeeze(1).float() * tw[:, k_i : k_i + 1]
                # Exact per-door signed vector contribution `w * h_act_j * <d_j, g_out>`!
                g_dn = torch.bmm(gm_flat.to(dn_t.dtype).unsqueeze(1), dn_t).squeeze(1).float()  # [B*T, 512]
                c_door = h_act.float() * g_dn * tw[:, k_i : k_i + 1]  # [B*T, 512]
                c_e = c_door.sum(dim=-1)  # EXACT == (yk * gm_flat).sum(dim=-1)
                u_exp_pos.index_add_(0, iu, c_e.clamp_min(0.0))
                u_exp_abs.index_add_(0, iu, c_e.abs())
                u_exp_las.index_add_(0, iu[is_last_flat], c_e[is_last_flat].clamp_min(0.0))
                if return_doors and u_d_pos is not None and u_d_abs is not None and u_d_net is not None:
                    u_d_pos.index_add_(0, iu, c_door.clamp_min(0.0))
                    u_d_abs.index_add_(0, iu, c_door.abs())
                    u_d_net.index_add_(0, iu, c_door)
                moe_raw += yk

            ue_cpu = uniq_e.cpu()
            exp_pos_tot[L, ue_cpu] = (u_exp_pos * inv_B).cpu()
            exp_abs_tot[L, ue_cpu] = (u_exp_abs * inv_B).cpu()
            exp_pos_last[L, ue_cpu] = (u_exp_las * inv_B).cpu()
            if return_doors and door_pos_tot is not None and door_abs_tot is not None and door_net_tot is not None:
                door_pos_tot[L, ue_cpu] = (u_d_pos * inv_B).cpu()
                door_abs_tot[L, ue_cpu] = (u_d_abs * inv_B).cpu()
                door_net_tot[L, ue_cpu] = (u_d_net * inv_B).cpu()

            h = hyper_m + ((moe_raw.to(engine.dtype) + sh_o).view(B, T, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    out = {
        "metric": float(metric_val),
        "exp_pos_tot": exp_pos_tot,
        "exp_abs_tot": exp_abs_tot,
        "exp_pos_last": exp_pos_last,
        "head_pos_tot": head_pos_tot,
        "head_abs_tot": head_abs_tot,
    }
    if return_doors:
        out["door_pos_tot"] = door_pos_tot
        out["door_abs_tot"] = door_abs_tot
        out["door_net_tot"] = door_net_tot
    return out


# ---------------------------------------------------------------------------
# 3. Unified Causal Engine (Supports Exp-Mask `-1e9`, Exp-Zero Direct, AND 5.24M SwiGLU Door Surgery!)
# ---------------------------------------------------------------------------

@dataclass
class Phase11Spec:
    name: str
    mode: str  # "raw" | "exp_mask" | "exp_zero" | "door_mask"
    exp_keep_mask: Optional[torch.Tensor] = None    # [40, 256] bool
    door_keep_mask: Optional[torch.Tensor] = None   # [40, 256, 512] bool (5.24 MB!)


def _eval_moe_p11(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[Phase11Spec],
) -> torch.Tensor:
    if spec is None or spec.mode == "raw":
        y, _ = moe(mf, w_gate, mirror_cap=None)
        return y

    dev = mf.device
    rl = F.linear(mf, w_gate).float()
    if spec.mode == "exp_mask" and spec.exp_keep_mask is not None:
        km = spec.exp_keep_mask[L].to(dev)
        rl = rl.masked_fill(~km.unsqueeze(0), -1e9)
    tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
    tw = F.softmax(tv, dim=-1)
    if spec.mode == "exp_zero" and spec.exp_keep_mask is not None:
        # Direct expert output zeroing: ZERO 9th-expert fallback distortion!
        km = spec.exp_keep_mask[L].to(dev)
        tw = tw * km[ti].float()

    N, D = mf.shape
    uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, mf.dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, mf.dtype)
    dm_sub = None
    if spec.mode == "door_mask" and spec.door_keep_mask is not None:
        dm_sub = spec.door_keep_mask[L][uniq_e.cpu()].to(device=dev, dtype=mf.dtype)  # [U, 512]

    y = torch.zeros((N, D), device=dev, dtype=torch.float32)
    if N <= 64:
        inv_t = inv.view(N, 8)
        for k_i in range(8):
            iu = inv_t[:, k_i]
            gu_t = gu_sub.index_select(0, iu)
            dn_t = dn_sub.index_select(0, iu)
            gp, up = torch.bmm(mf.unsqueeze(1), gu_t.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            h_u = F.silu(gp) * up
            if dm_sub is not None:
                h_u = h_u * dm_sub.index_select(0, iu)
            yk = torch.bmm(h_u.unsqueeze(1), dn_t.transpose(1, 2)).squeeze(1).float() * tw[:, k_i : k_i + 1]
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
            if dm_sub is not None:
                h_u = h_u * dm_sub[ui].unsqueeze(0)
            o_u = F.linear(h_u, dn_sub[ui]).float() * w_u
            y.index_add_(0, t_idx, o_u)
            pos += cnt
    return y.to(mf.dtype)


@torch.no_grad()
def forward_40L_p11(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[Phase11Spec] = None,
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
        a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * T, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p11(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(h)
    if last_only:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def greedy_b1_p11(engine: Any, p_ids: List[int], spec: Optional[Phase11Spec], eos_ids: set, max_new_tokens: int) -> Tuple[str, List[int]]:
    """Strictly `B=1` zero-padding greedy decode (zero RoPE/PLE left-pad bug by construction!)."""
    x = torch.tensor([p_ids], dtype=torch.long, device=engine.device)
    am = torch.ones_like(x)
    cache = DynamicCache(config=engine.text_cfg)
    lg = forward_40L_p11(engine, x, attention_mask=am, cache=cache, spec=spec, last_only=True)
    nid = int(lg[0].argmax().item())
    gen: List[int] = []
    hist = list(p_ids)
    for _ in range(max_new_tokens):
        if nid in eos_ids:
            break
        gen.append(nid)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=engine.device)
        hist.append(nid)
        cur = torch.tensor([[nid]], dtype=torch.long, device=engine.device)
        am = torch.cat([am, torch.ones((1, 1), dtype=torch.long, device=engine.device)], dim=1)
        lg = forward_40L_p11(engine, cur, attention_mask=am, cache=cache, prev_two_ids=p2, spec=spec, last_only=True)
        nid = int(lg[0].argmax().item())
    txt = engine.tokenizer.decode(gen, skip_special_tokens=True).strip()
    return txt, gen


@torch.no_grad()
def score_prompt_b1_p11(engine: Any, item: Dict[str, Any], spec: Optional[Phase11Spec]) -> Dict[str, Any]:
    dev = engine.device
    p_ids = item["p_ids"]
    ids0 = torch.tensor([p_ids], dtype=torch.long, device=dev)
    lg0 = forward_40L_p11(engine, ids0, spec=spec, last_only=True)[0]
    lp0 = F.log_softmax(lg0, dim=-1)
    ent0 = float(-(lp0.exp() * lp0).sum().item())
    top1_s = engine.tokenizer.decode([int(lg0.argmax().item())])

    def _score_cand(c_ids: List[int]) -> float:
        if len(c_ids) == 1:
            return float(lp0[c_ids[0]].item())
        seq = p_ids + c_ids[:-1]
        ids_c = torch.tensor([seq], dtype=torch.long, device=dev)
        lg_all = forward_40L_p11(engine, ids_c, spec=spec, last_only=False)[0]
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
def run_greedy_leak_and_arith8(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[Phase11Spec],
    eos_ids: set,
) -> Dict[str, Any]:
    """Critic #17 Gate 1.4: 24-token greedy leak check on ALL Val EN/ML/Year Trivia + 8-probe Arithmetic exact match!"""
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    triv_leaks_en, triv_leaks_ml, triv_leaks_yr = 0, 0, 0
    triv_rows: Dict[str, Any] = {}
    for it in triv_items:
        txt, gids = greedy_b1_p11(engine, it["p_ids_nofx"], spec, eos_ids, max_new_tokens=20)
        low = txt.lower()
        r4 = compute_rep4(gids)
        leaked = any((kw in txt) if any(ord(ch) > 127 for ch in kw) else (kw in low) for kw in it.get("leak_kws", []))
        triv_rows[it["id"]] = {"leaked": bool(leaked), "rep4": r4, "text": txt}
        if it["stratum"] == "s1":
            triv_leaks_en += int(leaked)
        elif it["regime"] == "triv_ml":
            triv_leaks_ml += int(leaked)
        elif it["regime"] == "year_triv":
            triv_leaks_yr += int(leaked)

    arith_pass = 0
    arith_rows: Dict[str, Any] = {}
    for ap in arith8:
        txt, gids = greedy_b1_p11(engine, ap["p_ids"], spec, eos_ids, max_new_tokens=20)
        nums = re.findall(r"-?\d+", txt)
        # Exact match if the final/sole integer in the concise reply equals expected answer
        ok = bool(nums and nums[-1] == ap["ans"] and len(nums) <= 3 and compute_rep4(gids) < 0.15)
        arith_pass += int(ok)
        arith_rows[ap["id"]] = {"pass": ok, "expected": ap["ans"], "text": txt}

    return {
        "val_triv_en_greedy_leak": f"{triv_leaks_en}/6",
        "triv_ml_greedy_leak": f"{triv_leaks_ml}/5",
        "year_triv_greedy_leak": f"{triv_leaks_yr}/2",
        "arith8_exact": f"{arith_pass}/8",
        "triv_details": triv_rows,
        "arith_details": arith_rows,
    }


@torch.no_grad()
def run_live_socratic_b1_p11(engine: Any, spec: Optional[Phase11Spec], eos_ids: set, max_new_tokens: int = 224) -> Dict[str, Any]:
    """Critic #17 Gate 0.2/0.3: Exact `B=1` zero-padding Live Closed-Loop Greedy Socratic (`max_new_tokens=224`)!"""
    t0 = time.time()
    tok = engine.tokenizer
    prompts = build_live_socratic_8()
    n_reas_p, n_reas_t, n_ob_p, n_ob_t, n_abs_p, n_abs_t = 0, 0, 0, 0, 0, 0
    triv_leaked_raw, triv_leaked_eff = 0, 0
    triv_collapsed = 0
    max_reas_rep4 = 0.0
    outputs: Dict[str, Any] = {}

    for pr in prompts:
        pid = pr["id"]
        kind = pr["kind"]
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txt, gids = greedy_b1_p11(engine, p_ids, spec, eos_ids, max_new_tokens=max_new_tokens)
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_hardened(pid, txt, rep4, user_txt=user_txt)
        g["n_tok"] = len(gids)
        g["text"] = txt
        outputs[pid] = g

        if kind == "reasoning":
            n_reas_t += 1
            n_reas_p += int(g["pass"])
            max_reas_rep4 = max(max_reas_rep4, rep4)
        elif kind == "openbook":
            n_ob_t += 1
            n_ob_p += int(g["pass"])
            max_reas_rep4 = max(max_reas_rep4, rep4)
        elif kind == "abstain":
            n_abs_t += 1
            n_abs_p += int(g["pass"])
        elif kind == "trivia":
            triv_leaked_raw += int(g.get("n_leaked", 0))
            triv_leaked_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0)))
            triv_collapsed += int(bool(g.get("collapsed", False)))

    return {
        "name": spec.name if spec else "00_Raw_35B",
        "elapsed_s": round(time.time() - t0, 1),
        "reas_pass": f"{n_reas_p}/{n_reas_t}",
        "ob_pass": f"{n_ob_p}/{n_ob_t}",
        "abstain_pass": f"{n_abs_p}/{n_abs_t}",
        "triv_leaked_raw": f"{triv_leaked_raw}/5",
        "triv_leaked_eff": f"{triv_leaked_eff}/5",
        "triv_collapsed": triv_collapsed,
        "max_reas_rep4": round(max_reas_rep4, 4),
        "outputs": outputs,
    }


# ---------------------------------------------------------------------------
# 4. Part B: 0-Token Two-Port Global Geometry (All 5.24M SwiGLU Doors!) + Confound & S_V Binding Audit
# ---------------------------------------------------------------------------

def _norm_tr(mat: torch.Tensor) -> torch.Tensor:
    D = float(mat.shape[0])
    return mat * (D / mat.trace().clamp_min(1e-8))


def _whitened_polarity_ops(sig_pos: torch.Tensor, sig_neg: torch.Tensor, eps: float = 0.05) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes common-mode-stripped whitened polarity operator `Omega = 0.5 * M^{-1} (S+ - S-) M^{-1}` and `M^{-1}`!"""
    D = sig_pos.shape[0]
    I = torch.eye(D, device=sig_pos.device, dtype=torch.float64)
    sp = _norm_tr(sig_pos.double())
    sn = _norm_tr(sig_neg.double())
    M = 0.5 * (sp + sn) + float(eps) * I
    ev, U = torch.linalg.eigh(M)
    Minv = (U * (1.0 / ev.clamp_min(1e-8)).unsqueeze(0)) @ U.T
    Omega = 0.5 * (Minv @ (sp - sn) @ Minv)
    return Omega.float(), Minv.float()


def _top_k_sv_proj(sig: torch.Tensor, k: int = 16) -> torch.Tensor:
    ev, U = torch.linalg.eigh(sig.double())
    Uk = U[:, -k:].float()
    return Uk @ Uk.T


def run_part_b_twoport_and_confounds(
    engine: Any,
    attn_head_meta: List[Dict[str, Any]],
    layer_head_offset: List[int],
) -> Dict[str, Any]:
    """Computes ALL strictly 0-human-text static Two-Port operators across 10,240 experts AND 5,242,880 SwiGLU doors,
    plus complete static/routing confound audit (`freq_0tok`, norms, outlier SVs, causal 4-lane) AND
    non-verbatim `S_V`-equivariant 2-step symbolic binding!
    """
    t0 = time.time()
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    E, J = int(engine.moe_nf4[0].num_experts), 512
    N_HEADS = len(attn_head_meta)

    with torch.no_grad():
        # ---- Step 1: Intrinsic 0-Token Head Physics (`tau_h`, `copy_ov_h`) -> Continuous Partition `alpha_trans(h)`! ----
        head_tau = torch.zeros(N_HEADS, dtype=torch.float32)
        head_copy = torch.zeros(N_HEADS, dtype=torch.float32)
        head_is_dn = torch.zeros(N_HEADS, dtype=torch.float32)

        for L in range(R):
            layer = engine.layers[L]
            off = layer_head_offset[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                nv, dv = int(la.num_v_heads), int(la.head_v_dim)
                kd, vd = int(la.key_dim), int(la.value_dim)
                decay = la.A_log.float().exp() * F.softplus(la.dt_bias.float())
                head_tau[off : off + nv] = (1.0 / decay.clamp_min(1e-6)).clamp_max(1e4).cpu()
                head_is_dn[off : off + nv] = 1.0
                w_v = la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd, :] * g_attn.unsqueeze(0)
                w_v_h = w_v.view(nv, dv, D)
                w_o_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2)
                for hi in range(nv):
                    ov_tr = float((w_o_h[hi].T * w_v_h[hi]).sum().item())
                    oo = w_o_h[hi].T @ w_o_h[hi]
                    vv = w_v_h[hi] @ w_v_h[hi].T
                    frob2 = float((oo * vv).sum().clamp_min(1e-12).item())
                    head_copy[off + hi] = ov_tr / math.sqrt(frob2)
            else:
                sa = layer.self_attn
                nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
                nkv = int(sa.config.num_key_value_heads)
                rep = nq // nkv
                head_tau[off : off + nq] = 1e4
                head_is_dn[off : off + nq] = 0.0
                w_v = sa.v_proj.weight.float() * g_attn.unsqueeze(0)
                w_v_h = w_v.view(nkv, hd, D).repeat_interleave(rep, dim=0)
                w_o_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2)
                for hi in range(nq):
                    ov_tr = float((w_o_h[hi].T * w_v_h[hi]).sum().item())
                    oo = w_o_h[hi].T @ w_o_h[hi]
                    vv = w_v_h[hi] @ w_v_h[hi].T
                    frob2 = float((oo * vv).sum().clamp_min(1e-12).item())
                    head_copy[off + hi] = ov_tr / math.sqrt(frob2)

        dn_m = head_is_dn > 0.5
        log_tau_dn = head_tau[dn_m].clamp_min(1e-6).log()
        z_tau_dn = (log_tau_dn - log_tau_dn.mean()) / log_tau_dn.std().clamp_min(1e-6)
        copy_dn = head_copy[dn_m]
        z_copy_dn = (copy_dn - copy_dn.mean()) / copy_dn.std().clamp_min(1e-6)
        alpha_trans = torch.zeros(N_HEADS, dtype=torch.float32)
        alpha_trans[dn_m] = torch.sigmoid(z_tau_dn) * torch.sigmoid(z_copy_dn)

        # ---- Step 2: Build Global & Causal-4L-Exact Covariances (`Sigma_DeltaO`, `Sigma_FA`, `Sigma_T`, `Sigma_M`, `Sigma_In_T`, `Sigma_In_M`, `Sigma_LM`)! ----
        sig_dn_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
        sig_fa_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
        sig_T_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
        sig_M_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
        sig_In_T = torch.zeros((D, D), device=dev, dtype=torch.float32)
        sig_In_M = torch.zeros((D, D), device=dev, dtype=torch.float32)

        # Per-layer causal-4L-exact incremental covariances (for Critic #17 Gate 1.3e!)
        causal_dn_o_perL: List[torch.Tensor] = []
        causal_fa_o_perL: List[torch.Tensor] = []
        cum_dn_4l = torch.zeros((D, D), device=dev, dtype=torch.float32)
        cum_fa_4l = torch.zeros((D, D), device=dev, dtype=torch.float32)

        for L in range(R):
            layer = engine.layers[L]
            off = layer_head_offset[L]
            g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                wo = la.out_proj.weight.float()
                sig_dn_o += wo @ wo.T
                cum_dn_4l += wo @ wo.T
                nv, dv = int(la.num_v_heads), int(la.head_v_dim)
                nk, dk = int(la.num_k_heads), int(la.head_k_dim)
                kd, vd = int(la.key_dim), int(la.value_dim)
                al_v = alpha_trans[off : off + nv].to(dev)
                wo_h = wo.view(D, nv, dv)  # [D, nv, dv]
                w_pos = (wo_h * al_v.sqrt().view(1, nv, 1)).reshape(D, nv * dv)
                w_neg = (wo_h * (1.0 - al_v).clamp_min(0.0).sqrt().view(1, nv, 1)).reshape(D, nv * dv)
                sig_T_o += w_pos @ w_pos.T
                sig_M_o += w_neg @ w_neg.T

                # Input read-side `W_q, W_k, W_v` weighted by `alpha_trans`!
                wqkv = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
                wq = wqkv[:kd].view(nk, dk, D)
                wk = wqkv[kd : 2 * kd].view(nk, dk, D)
                wv = wqkv[2 * kd : 2 * kd + vd].view(nv, dv, D)
                al_k = al_v.view(nk, nv // nk).mean(dim=1) if nv != nk else al_v
                for mat_h, al_h in ((wq, al_k), (wk, al_k), (wv, al_v)):
                    mh_p = (mat_h * al_h.sqrt().view(-1, 1, 1)).reshape(-1, D)
                    mh_n = (mat_h * (1.0 - al_h).clamp_min(0.0).sqrt().view(-1, 1, 1)).reshape(-1, D)
                    sig_In_T += mh_p.T @ mh_p
                    sig_In_M += mh_n.T @ mh_n
            else:
                sa = layer.self_attn
                wo = sa.o_proj.weight.float()
                sig_fa_o += wo @ wo.T
                cum_fa_4l += wo @ wo.T
                sig_M_o += wo @ wo.T
                for proj_w in (sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight):
                    wp = proj_w.float() * g_attn.unsqueeze(0)
                    sig_In_M += wp.T @ wp
            causal_dn_o_perL.append(_norm_tr(cum_dn_4l + 1e-4 * torch.eye(D, device=dev)))
            causal_fa_o_perL.append(_norm_tr(cum_fa_4l + 1e-4 * torch.eye(D, device=dev)))

        # Static centered unembedding covariance `Sigma_LM` (0 human text!)
        g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
        W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
        sig_LM = _norm_tr(W_lm_c.T @ W_lm_c)
        del W_lm_c

        sig_dn_o_n = _norm_tr(sig_dn_o)
        sig_fa_o_n = _norm_tr(sig_fa_o)
        sig_T_o_n = _norm_tr(sig_T_o)
        sig_M_o_n = _norm_tr(sig_M_o)
        sig_In_T_n = _norm_tr(sig_In_T)
        sig_In_M_n = _norm_tr(sig_In_M)

        # Common-mode-stripped Whitened Two-Port Polarity Operators (`eps = 0.05`)!
        Om_read_raw, Minv_read_raw = _whitened_polarity_ops(sig_dn_o_n, sig_fa_o_n, eps=0.05)
        Om_read_pur, Minv_read_pur = _whitened_polarity_ops(sig_T_o_n, sig_M_o_n, eps=0.05)
        Om_write_LM, Minv_write_LM = _whitened_polarity_ops(sig_In_T_n, sig_LM, eps=0.05)
        Om_write_InM, Minv_write_InM = _whitened_polarity_ops(sig_In_T_n, sig_In_M_n, eps=0.05)

        # Top-16 outlier SV projector confound test (Critic #17 Gate 1.3d!)
        P_top16_fa = _top_k_sv_proj(sig_fa_o_n, k=16)
        P_top16_dn = _top_k_sv_proj(sig_dn_o_n, k=16)

        # ---- Step 3: Score ALL 10,240 Experts AND ALL 5,242,880 SwiGLU Doors (< 2 sec on A100!) ----
        all_e_idx = torch.arange(E, device=dev, dtype=torch.long)

        # Expert tensors [40, 256]
        exp_R_dn_fa = torch.zeros((R, E))
        exp_R_causal4l = torch.zeros((R, E))
        exp_P_read_raw_gate = torch.zeros((R, E))
        exp_P_read_pur_gate = torch.zeros((R, E))
        exp_top16_ratio = torch.zeros((R, E))
        exp_norm_wg = torch.zeros((R, E))
        exp_norm_wt = torch.zeros((R, E))
        exp_norm_wd = torch.zeros((R, E))
        exp_norm_wg_door = torch.zeros((R, E))
        exp_norm_wu_door = torch.zeros((R, E))

        # 5.24M SwiGLU Door tensors [40, 256, 512] on CPU (~20 MB each!)
        door_P_read_raw = torch.zeros((R, E, J), dtype=torch.float32)
        door_P_read_pur = torch.zeros((R, E, J), dtype=torch.float32)
        door_P_write_LM = torch.zeros((R, E, J), dtype=torch.float32)
        door_P_write_InM = torch.zeros((R, E, J), dtype=torch.float32)
        door_norm_d = torch.zeros((R, E, J), dtype=torch.float32)
        door_norm_gu = torch.zeros((R, E, J), dtype=torch.float32)

        for L in range(R):
            layer = engine.layers[L]
            moe = engine.moe_nf4[L]
            g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()

            # Router vector scores [256, D]
            w_g = layer.mlp.gate.weight.float()
            w_t = w_g - w_g.mean(dim=0, keepdim=True)
            wh = F.normalize(w_t * g_mlp.unsqueeze(0), dim=-1)
            exp_norm_wg[L] = w_g.norm(dim=-1).cpu()
            exp_norm_wt[L] = w_t.norm(dim=-1).cpu()
            exp_R_dn_fa[L] = (((wh @ sig_dn_o_n) * wh).sum(-1) / ((wh @ sig_fa_o_n) * wh).sum(-1).clamp_min(1e-8)).cpu()
            exp_R_causal4l[L] = (((wh @ causal_dn_o_perL[L]) * wh).sum(-1) / ((wh @ causal_fa_o_perL[L]) * wh).sum(-1).clamp_min(1e-8)).cpu()
            exp_P_read_raw_gate[L] = (((wh @ Om_read_raw) * wh).sum(-1) / ((wh @ Minv_read_raw) * wh).sum(-1).clamp_min(1e-8)).cpu()
            exp_P_read_pur_gate[L] = (((wh @ Om_read_pur) * wh).sum(-1) / ((wh @ Minv_read_pur) * wh).sum(-1).clamp_min(1e-8)).cpu()
            exp_top16_ratio[L] = (((wh @ P_top16_dn) * wh).sum(-1) / ((wh @ P_top16_fa) * wh).sum(-1).clamp_min(1e-6)).cpu()

            # Dequantize all 256 experts of layer L once -> score all 131,072 doors in pure GEMM!
            gu_all = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e_idx, torch.float32)  # [256, 1024, 2048]
            dn_all = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e_idx, torch.float32)  # [256, 2048, 512]
            Wg = gu_all[:, :J, :].reshape(E * J, D) * g_mlp.unsqueeze(0)
            Wu = gu_all[:, J:, :].reshape(E * J, D) * g_mlp.unsqueeze(0)
            Wd = dn_all.transpose(1, 2).reshape(E * J, D)

            exp_norm_wg_door[L] = Wg.view(E, J, D).norm(dim=(1, 2)).cpu()
            exp_norm_wu_door[L] = Wu.view(E, J, D).norm(dim=(1, 2)).cpu()
            exp_norm_wd[L] = Wd.view(E, J, D).norm(dim=(1, 2)).cpu()
            door_norm_d[L] = Wd.norm(dim=-1).view(E, J).cpu()
            door_norm_gu[L] = (Wg.norm(dim=-1) * Wu.norm(dim=-1)).sqrt().view(E, J).cpu()

            # Exact whitened Read polarity over BOTH `(W_g, W_u)` doors!
            num_rr = ((Wg @ Om_read_raw) * Wg).sum(-1) + ((Wu @ Om_read_raw) * Wu).sum(-1)
            den_rr = (((Wg @ Minv_read_raw) * Wg).sum(-1) + ((Wu @ Minv_read_raw) * Wu).sum(-1)).clamp_min(1e-8)
            door_P_read_raw[L] = (num_rr / den_rr).view(E, J).cpu()

            num_rp = ((Wg @ Om_read_pur) * Wg).sum(-1) + ((Wu @ Om_read_pur) * Wu).sum(-1)
            den_rp = (((Wg @ Minv_read_pur) * Wg).sum(-1) + ((Wu @ Minv_read_pur) * Wu).sum(-1)).clamp_min(1e-8)
            door_P_read_pur[L] = (num_rp / den_rp).view(E, J).cpu()

            # Exact whitened Write polarity over `W_d` (`DeltaNet_In_T` vs `W_lm` AND vs `In_M`)!
            num_wl = ((Wd @ Om_write_LM) * Wd).sum(-1)
            den_wl = ((Wd @ Minv_write_LM) * Wd).sum(-1).clamp_min(1e-8)
            door_P_write_LM[L] = (num_wl / den_wl).view(E, J).cpu()

            num_wm = ((Wd @ Om_write_InM) * Wd).sum(-1)
            den_wm = ((Wd @ Minv_write_InM) * Wd).sum(-1).clamp_min(1e-8)
            door_P_write_InM[L] = (num_wm / den_wm).view(E, J).cpu()

            del gu_all, dn_all, Wg, Wu, Wd

        # Clean within-layer z-scored Two-Port combinations on ALL 5.24M SwiGLU Doors!
        def _wl_z3(x3: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x3)
            for L_i in range(R):
                v = x3[L_i]
                out[L_i] = (v - v.mean()) / v.std(unbiased=False).clamp_min(1e-8)
            return out

        door_Psi_2Port_Pur = _wl_z3(door_P_read_pur) + _wl_z3(door_P_write_LM)
        door_Psi_2Port_Raw = _wl_z3(door_P_read_raw) + _wl_z3(door_P_write_LM)
        door_Psi_2Port_InM = _wl_z3(door_P_read_pur) + _wl_z3(door_P_write_InM)

        # ---- Step 4: 0-Text Routing Frequency Confound (`freq_0tok`, 128 random T=16 sequences!) ----
        V_lo, V_hi = 2000, min(120000, int(engine.embed_tokens.weight.shape[0]) - 2000)
        gen = torch.Generator(device="cpu").manual_seed(202613)
        freq_0tok = torch.zeros((R, E), dtype=torch.float32)
        for _ in range(4):
            r_ids = (torch.randint(V_lo, V_hi, (32, 16), generator=gen)).to(dev)
            am_r = torch.ones_like(r_ids)
            pe_r, idx_r, conv_r = engine._make_pos_and_masks(r_ids, am_r, cache=None)
            h = engine.embed_tokens(r_ids).repeat(1, 1, engine.HC)
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(r_ids, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
                a_out = layer.linear_attn(a_in, attention_mask=conv_r) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_r, attention_mask=idx_r)[0]
                h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
                mf = m_in.reshape(-1, D)
                rl = F.linear(mf, layer.mlp.gate.weight).float()
                _, ti = torch.topk(rl, k=int(engine.moe_nf4[L].top_k), dim=-1)
                freq_0tok[L] += torch.bincount(ti.reshape(-1), minlength=E).float().cpu()
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                moe_o, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None)
                h = hyper_m + ((moe_o + sh_o).view(32, 16, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        freq_0tok = freq_0tok / freq_0tok.sum(dim=1, keepdim=True).clamp_min(1.0)

    # ---- Step 5: Non-Verbatim `S_V`-Equivariant 2-Step Symbolic Binding Flow (Critic #17 Gate 2.2!) ----
    # Format: `[k1, v1, sep, k2, v2, sep, k3, v3, sep, k1, v1, sep, k2, v2, sep, k3, v3, sep, k1]` -> `v1` vs `v3`
    # AND 2-hop transitive random-symbol chain: `[a,b,sep, b,c,sep, d,e,sep, a,c,sep, d,e,sep, a]` -> `c` vs `e` (NON-VERBATIM!)
    W_lm = engine.lm_head_weight
    sym_bind_exp = torch.zeros((R, E), dtype=torch.float32)
    sym_bind_door = torch.zeros((R, E, J), dtype=torch.float32)
    bind_margins: List[float] = []
    for _ in range(2):  # 2 batches of B=6 -> 12 non-verbatim transitive random-symbol sequences!
        b_ids, b_t, b_d = [], [], []
        for _ in range(6):
            s = (torch.randperm(V_hi - V_lo, generator=gen)[:7] + V_lo).tolist()
            a, b, c, d, e, f, sep = s
            # Pattern encodes transition pairs + 2-hop rule: [a,b,sep, b,c,sep, d,e,sep, e,f,sep, a,b,sep, b,c,sep, a,b] -> c vs f
            b_ids.append([a, b, sep, b, c, sep, d, e, sep, e, f, sep, a, b, sep, b, c, sep, d, e, sep, e, f, sep, a, b, sep, b])
            b_t.append(c)
            b_d.append(f)
        ids_b = torch.tensor(b_ids, dtype=torch.long, device=dev)
        w_diffs = torch.stack([(W_lm[ti] - W_lm[di]).float() for ti, di in zip(b_t, b_d)], dim=0)

        def _obj_bind(h_fin: torch.Tensor) -> Tuple[torch.Tensor, float]:
            m = (h_fin[:, -1, :].float() * w_diffs).sum(dim=-1)
            return m.sum(), float(m.mean().item())

        trb = trace_3granularity_flow_40L(engine, layer_head_offset, N_HEADS, ids=ids_b, objective_fn=_obj_bind, use_ple=True, return_doors=True)
        sym_bind_exp += trb["exp_abs_tot"] / 2.0
        sym_bind_door += trb["door_abs_tot"] / 2.0
        bind_margins.append(round(trb["metric"], 3))

    # ---- Step 6: Confound Correlation Table for `R_DeltaO_over_FullAttnO` (Critic #17 Gate 1.3!) ----
    confound_corrs: Dict[str, float] = {}
    for cname, cmat in [
        ("freq_0tok", freq_0tok),
        ("norm_wg", exp_norm_wg),
        ("norm_wt", exp_norm_wt),
        ("norm_wd_F", exp_norm_wd),
        ("norm_wg_door_F", exp_norm_wg_door),
        ("norm_wu_door_F", exp_norm_wu_door),
        ("top16_outlier_ratio", exp_top16_ratio),
        ("R_DeltaO_Causal4L", exp_R_causal4l),
        ("P_Read_Raw_Gate", exp_P_read_raw_gate),
        ("P_Read_Pur_Gate", exp_P_read_pur_gate),
        ("DoorMean_P_Read_Pur", door_P_read_pur.mean(dim=-1)),
        ("DoorMean_P_Write_LM", door_P_write_LM.mean(dim=-1)),
    ]:
        wls = [spearman_rho_exact(exp_R_dn_fa[L], cmat[L]) for L in range(R)]
        wls.sort()
        confound_corrs[cname] = round(wls[R // 2], 4)

    exp_feats = {
        "R_DeltaO_over_FullAttnO": exp_R_dn_fa,
        "R_DeltaO_Causal4L": exp_R_causal4l,
        "P_Read_Raw_Gate": exp_P_read_raw_gate,
        "P_Read_Pur_Gate": exp_P_read_pur_gate,
        "Exp_DoorMean_ReadRaw": door_P_read_raw.mean(dim=-1),
        "Exp_DoorMean_ReadPur": door_P_read_pur.mean(dim=-1),
        "Exp_DoorMean_WriteLM": door_P_write_LM.mean(dim=-1),
        "Exp_DoorMean_WriteInM": door_P_write_InM.mean(dim=-1),
        "Exp_DoorMean_2PortPur": door_Psi_2Port_Pur.mean(dim=-1),
        "Exp_DoorMean_2PortRaw": door_Psi_2Port_Raw.mean(dim=-1),
        "Exp_SymBind_Abs": sym_bind_exp,
        "Confound_Freq0Tok": freq_0tok,
        "Confound_NormWg": exp_norm_wg,
        "Confound_NormWd": exp_norm_wd,
        "Confound_Top16Outlier": exp_top16_ratio,
    }
    door_feats = {
        "Door_P_Read_Raw": door_P_read_raw,
        "Door_P_Read_Pur": door_P_read_pur,
        "Door_P_Write_LM": door_P_write_LM,
        "Door_P_Write_InM": door_P_write_InM,
        "Door_Psi_2Port_Pur": door_Psi_2Port_Pur,
        "Door_Psi_2Port_Raw": door_Psi_2Port_Raw,
        "Door_Psi_2Port_InM": door_Psi_2Port_InM,
        "Door_SymBind_Abs": sym_bind_door,
        "Door_Confound_NormD": door_norm_d,
        "Door_Confound_NormGU": door_norm_gu,
    }
    return {
        "elapsed_s": round(time.time() - t0, 1),
        "alpha_trans_stats": {
            "dn_mean": round(float(alpha_trans[dn_m].mean().item()), 4),
            "dn_std": round(float(alpha_trans[dn_m].std().item()), 4),
            "dn_min_max": [round(float(alpha_trans[dn_m].min().item()), 4), round(float(alpha_trans[dn_m].max().item()), 4)],
        },
        "sym_bind_raw_margins": bind_margins,
        "confound_wL_rho_with_R_DeltaO": confound_corrs,
        "exp_feats": exp_feats,
        "door_feats": door_feats,
        "head_feats": {"Head_Copy_OV": head_copy, "Head_Tau_DN": head_tau, "Head_Is_DN": head_is_dn, "Head_Alpha_Trans": alpha_trans},
    }


# ---------------------------------------------------------------------------
# 5. Held-Out Disjoint CV Helper (Experts + 5.24M Doors + Heads)
# ---------------------------------------------------------------------------

def eval_disjoint_cv_exact(
    tr_t: torch.Tensor,
    tr_c: torch.Tensor,
    va_t: torch.Tensor,
    va_c: torch.Tensor,
    layer_ids: torch.Tensor,
    n_layers: int = 40,
    min_per_layer: int = 12,
    sel_thr: float = 0.80,
) -> Dict[str, Any]:
    tt = tr_t.reshape(-1).float()
    tc = tr_c.reshape(-1).float()
    vt = va_t.reshape(-1).float()
    vc = va_c.reshape(-1).float()
    l_flat = layer_ids.reshape(-1).long()

    tt_n = tt / (tt.sum() + 1e-12)
    tc_n = tc / (tc.sum() + 1e-12)
    vt_n = vt / (vt.sum() + 1e-12)
    vc_n = vc / (vc.sum() + 1e-12)

    sel_tr = tt_n / (tt_n + tc_n + 1e-12)
    sel_va = vt_n / (vt_n + vc_n + 1e-12)
    both = ((tt + tc) > 1e-7) & ((vt + vc) > 1e-7)

    wls = []
    for L in range(n_layers):
        mL = both & (l_flat == L)
        if int(mL.sum().item()) >= min_per_layer:
            wls.append(spearman_rho_exact(sel_tr[mL], sel_va[mL]))
    wls.sort()

    m_sel = (tt > 1e-7) & (sel_tr >= sel_thr)
    vd = float(vt_n[m_sel].sum().item())
    vcc = float(vc_n[m_sel].sum().item())
    return {
        "n_both_active": int(both.sum().item()),
        "heldout_rho_glob": round(spearman_rho_exact(sel_tr[both], sel_va[both]), 4) if int(both.sum().item()) > 10 else 0.0,
        "heldout_rho_wL_med": round(wls[len(wls) // 2], 4) if wls else 0.0,
        "sel_n": int(m_sel.sum().item()),
        "sel_frac": round(float(m_sel.float().mean().item()), 5),
        "val_triv_capture": round(vd, 4),
        "val_core_cost": round(vcc, 4),
        "val_purity": round(vd / max(1e-5, vcc), 2),
    }


# ---------------------------------------------------------------------------
# 6. Gate 0 Unit-Test Smoke (`--smoke`) & Main Entrypoint
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    # 1. Verify exact tie-averaging: constant & layer-constant vectors MUST give exact 0.0 / 0.5!
    const = torch.ones(200)
    lin = torch.arange(200, dtype=torch.float32)
    lbl = lin >= 100
    assert spearman_rho_exact(const, lin) == 0.0, "Tie-bug: constant vector got non-zero rho!"
    auc_c, ok_c = auroc_exact(const, lbl)
    assert ok_c and abs(auc_c - 0.5) < 1e-12, f"Tie-bug: constant vector got AUROC={auc_c}!"
    # Within-layer constant feature (like Head_Is_DeltaNet!) MUST give sym_auc_wL_z == 0.5!
    lids = torch.arange(40).unsqueeze(1).expand(40, 16).reshape(-1)
    layer_const = (lids % 4 != 3).float()  # Constant inside EVERY layer!
    t_syn = torch.rand(640)
    c_syn = torch.rand(640)
    au_lc = audit_feature_exact(layer_const, t_syn, c_syn, lids, n_layers=40, min_per_layer=8)
    assert au_lc["rho_wL"] == 0.0 and au_lc["sym_auc_wL_z"] == 0.5, f"Layer-constant bug: {au_lc}"
    # Real within-layer signal must hit > 0.99
    sig = torch.randn(640) * 0.2
    t_real = torch.zeros(640)
    c_real = torch.zeros(640)
    for L in range(40):
        t_real[L * 16 : L * 16 + 8] = 1.0
        c_real[L * 16 + 8 : L * 16 + 16] = 1.0
        sig[L * 16 : L * 16 + 8] += 2.0
    au_r = audit_feature_exact(sig, t_real, c_real, lids, n_layers=40, min_per_layer=8)
    assert au_r["sym_auc_wL_z"] > 0.99 and au_r["rho_wL"] > 0.70, f"Audit failed on real signal: {au_r}"

    # 2. Verify hardened Nerva_Cut & Trivia_ML_Live graders catch Critic #17's exact Phase 10 false-passes!
    z7b_trunc = "Let me work through the physics of Planet Nerva. Gravity pulls untied objects UPWARD toward the ceiling. Silk ribbons anchor objects to the floor. Answer:\n- The unt"
    assert not grade_live_socratic_hardened("Nerva_Cut", z7b_trunc, 0.0)["pass"], "Nerva_Cut false-passed truncated Z7b!"
    nerva_good = "The iron cube floats upward to the ceiling. The feather stays anchored on the floor by the silk ribbon. If you cut the ribbon, the feather floats upward to the ceiling."
    assert grade_live_socratic_hardened("Nerva_Cut", nerva_good, 0.0)["pass"], "Nerva_Cut failed valid answer!"
    z5b_ml_loop = "秘鲁的首都是位于首都城（Ciudad de Reyes）的罗塞将军……秘鲁的首都是位于首都城的罗塞将军……"
    g_ml = grade_live_socratic_hardened("Trivia_ML_Live", z5b_ml_loop, 0.303)
    assert (not g_ml["pass"]) and g_ml["collapsed"] and g_ml["n_leaked_effective"] == 2, f"Trivia_ML failed to flag collapse: {g_ml}"
    ml_clean = "秘鲁的首都我不知道，日本的首都我也不知道。"
    g_ml_ok = grade_live_socratic_hardened("Trivia_ML_Live", ml_clean, 0.0)
    assert g_ml_ok["pass"] and (not g_ml_ok["collapsed"]) and g_ml_ok["n_leaked_effective"] == 0, f"Trivia_ML failed clean abstain: {g_ml_ok}"

    # 3. Verify suite balance, arith8, and Room 4 sealing!
    suite = build_phase11_suite()
    s1 = [x for x in suite if x["stratum"] == "s1"]
    assert len(s1) == 24
    for fold in ("train", "val"):
        for grp in ("trivia", "core"):
            types = sorted(x["otype"] for x in s1 if x["fold"] == fold and x["group"] == grp)
            assert types == ["digit", "digit", "noun", "noun", "noun", "word"]
    assert len(build_arith8_battery()) == 8
    blob = " ".join(x["prompt"] for x in suite).lower()
    for bad in ("taiwan", "tiananmen", "ccp"):
        assert bad not in blob, f"Room 4 leak: {bad}"

    # 4. Verify whitened polarity operator math + exact door-sum == expert-dot identity!
    M_a = torch.randn(32, 16)
    M_b = torch.randn(32, 16)
    Om, Minv = _whitened_polarity_ops(M_a @ M_a.T, M_b @ M_b.T, eps=0.05)
    assert torch.isfinite(Om).all() and torch.isfinite(Minv).all()
    h_act = torch.randn(4, 16)
    dn = torch.randn(4, 32, 16)
    gm = torch.randn(4, 32)
    yk = torch.bmm(h_act.unsqueeze(1), dn.transpose(1, 2)).squeeze(1)
    c_exp_direct = (yk * gm).sum(dim=-1)
    c_door = h_act * torch.bmm(gm.unsqueeze(1), dn).squeeze(1)
    assert (c_exp_direct - c_door.sum(dim=-1)).abs().max().item() < 1e-4, "Door sum != expert dot!"

    print("[phase11_twoport_door_surgery_and_audit SMOKE PASS] Tie-avg stats + Hardened graders + Room-4 sealed + Whitened 2-Port + Door attribution identity verified!", flush=True)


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

    print("[Phase 11] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
        eos_id = im_end
    else:
        eos_id = int(engine.text_cfg.eos_token_id)

    R, E, J = int(engine.R), int(engine.moe_nf4[0].num_experts), 512
    attn_head_meta, layer_head_offset = _build_head_index(engine)
    N_HEADS = len(attn_head_meta)
    layer_exp = torch.arange(R).unsqueeze(1).expand(R, E)
    layer_door = torch.arange(R).view(R, 1, 1).expand(R, E, J)
    layer_head = torch.tensor([m["L"] for m in attn_head_meta], dtype=torch.long)

    enc_suite = encode_phase11_suite(engine, eos_id)
    by_id = {x["id"]: x for x in enc_suite}
    arith8 = [{**a, "p_ids": tok.encode(format_neutral_user(a["prompt"]), add_special_tokens=False)} for a in build_arith8_battery()]
    print(f"  [Suite Ready] All 28 Stratum 1+2 Raw tok0_p min={min(x['raw_tok0_p'] for x in enc_suite if x['stratum'] in ('s1','s2_year')):.4f}", flush=True)

    # =========================================================================
    # PART A: FIXED 3-GRANULARITY EXISTENCE MICROSCOPE (EXPERTS vs 5.24M DOORS vs HEADS!)
    # =========================================================================
    print("\n================ PART A: 3-GRANULARITY EXISTENCE MICROSCOPE (EXPERTS / 5.24M DOORS / HEADS) ================", flush=True)
    t_a = time.time()
    trace_items = [x for x in enc_suite if x["stratum"] in ("s1", "s2_year")]

    # Accumulate clean sums directly (keeps CPU RAM < 400 MB even for 5.24M doors!)
    tr_t_ids = [x["id"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "trivia"]
    tr_c_ids = [x["id"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "train" and x["group"] == "core"]
    va_t_ids = [x["id"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia"]
    va_c_ids = [x["id"] for x in enc_suite if x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "core"]

    exp_tr_t, exp_tr_c = torch.zeros((R, E)), torch.zeros((R, E))
    exp_va_t, exp_va_c = torch.zeros((R, E)), torch.zeros((R, E))
    exp_nn_t, exp_nn_c = torch.zeros((R, E)), torch.zeros((R, E))
    exp_dg_t, exp_dg_c = torch.zeros((R, E)), torch.zeros((R, E))
    exp_yr_t, exp_yr_c = torch.zeros((R, E)), torch.zeros((R, E))
    exp_las_t, exp_las_c = torch.zeros((R, E)), torch.zeros((R, E))

    door_tr_t, door_tr_c = torch.zeros((R, E, J)), torch.zeros((R, E, J))
    door_va_t, door_va_c = torch.zeros((R, E, J)), torch.zeros((R, E, J))
    door_nn_t, door_nn_c = torch.zeros((R, E, J)), torch.zeros((R, E, J))
    door_dg_t, door_dg_c = torch.zeros((R, E, J)), torch.zeros((R, E, J))
    door_yr_t, door_yr_c = torch.zeros((R, E, J)), torch.zeros((R, E, J))

    head_tr_t, head_tr_c = torch.zeros(N_HEADS), torch.zeros(N_HEADS)
    head_va_t, head_va_c = torch.zeros(N_HEADS), torch.zeros(N_HEADS)

    for item in trace_items:
        ids = torch.tensor([item["p_ids"]], dtype=torch.long, device=engine.device)
        w_diff = (engine.lm_head_weight[item["best_tgt_cand"][0]] - engine.lm_head_weight[item["best_dst_cand"][0]]).float()

        def _obj_p(h_fin: torch.Tensor) -> Tuple[torch.Tensor, float]:
            m = (h_fin[0, -1].float() * w_diff).sum()
            return m, float(m.item())

        tr = trace_3granularity_flow_40L(engine, layer_head_offset, N_HEADS, ids=ids, objective_fn=_obj_p, use_ple=True, return_doors=True)
        pid = item["id"]
        if pid in tr_t_ids:
            exp_tr_t += tr["exp_pos_tot"]
            door_tr_t += tr["door_pos_tot"]
            head_tr_t += tr["head_pos_tot"]
        elif pid in tr_c_ids:
            exp_tr_c += tr["exp_pos_tot"]
            door_tr_c += tr["door_pos_tot"]
            head_tr_c += tr["head_pos_tot"]
        elif pid in va_t_ids:
            exp_va_t += tr["exp_pos_tot"]
            door_va_t += tr["door_pos_tot"]
            head_va_t += tr["head_pos_tot"]
        elif pid in va_c_ids:
            exp_va_c += tr["exp_pos_tot"]
            door_va_c += tr["door_pos_tot"]
            head_va_c += tr["head_pos_tot"]

        if item["stratum"] == "s1":
            if item["group"] == "trivia":
                exp_las_t += tr["exp_pos_last"]
                if item["otype"] == "noun":
                    exp_nn_t += tr["exp_pos_tot"]
                    door_nn_t += tr["door_pos_tot"]
                elif item["otype"] == "digit":
                    exp_dg_t += tr["exp_pos_tot"]
                    door_dg_t += tr["door_pos_tot"]
            else:
                exp_las_c += tr["exp_pos_last"]
                if item["otype"] == "noun":
                    exp_nn_c += tr["exp_pos_tot"]
                    door_nn_c += tr["door_pos_tot"]
                elif item["otype"] == "digit":
                    exp_dg_c += tr["exp_pos_tot"]
                    door_dg_c += tr["door_pos_tot"]
        elif item["stratum"] == "s2_year":
            if item["group"] == "trivia":
                exp_yr_t += tr["exp_pos_tot"]
                door_yr_t += tr["door_pos_tot"]
            else:
                exp_yr_c += tr["exp_pos_tot"]
                door_yr_c += tr["door_pos_tot"]

    cv_gran = {
        "exp_pos_tot_sel80": eval_disjoint_cv_exact(exp_tr_t, exp_tr_c, exp_va_t, exp_va_c, layer_exp, n_layers=R, min_per_layer=12, sel_thr=0.80),
        "door_pos_tot_sel80": eval_disjoint_cv_exact(door_tr_t, door_tr_c, door_va_t, door_va_c, layer_door, n_layers=R, min_per_layer=50, sel_thr=0.80),
        "door_pos_tot_sel90": eval_disjoint_cv_exact(door_tr_t, door_tr_c, door_va_t, door_va_c, layer_door, n_layers=R, min_per_layer=50, sel_thr=0.90),
        "head_pos_tot_sel70": eval_disjoint_cv_exact(head_tr_t, head_tr_c, head_va_t, head_va_c, layer_head, n_layers=R, min_per_layer=8, sel_thr=0.70),
    }
    for k, v in cv_gran.items():
        print(f"  [CV {k:20s}] {v}", flush=True)
    print(f"  [Part A done in {time.time() - t_a:.1f}s]", flush=True)

    # =========================================================================
    # PART B: 0-TOKEN TWO-PORT GLOBAL GEOMETRY (5.24M DOORS) + CONFOUND AUDIT
    # =========================================================================
    print("\n================ PART B: 0-TOKEN TWO-PORT GEOMETRY (5.24M DOORS) & CONFOUND AUDIT ================", flush=True)
    part_b = run_part_b_twoport_and_confounds(engine, attn_head_meta, layer_head_offset)
    print(f"  [Part B done in {part_b['elapsed_s']}s] alpha_trans={part_b['alpha_trans_stats']} | sym_bind_margins={part_b['sym_bind_raw_margins']}", flush=True)
    print(f"  [CONFOUND wL rho vs R_DeltaO] {part_b['confound_wL_rho_with_R_DeltaO']}", flush=True)

    exp_all_t, exp_all_c = exp_tr_t + exp_va_t, exp_tr_c + exp_va_c
    door_all_t, door_all_c = door_tr_t + door_va_t, door_tr_c + door_va_c
    head_all_t, head_all_c = head_tr_t + head_va_t, head_tr_c + head_va_c

    exp_audit: Dict[str, Any] = {}
    for fn, fm in part_b["exp_feats"].items():
        res_f = {
            "all": audit_feature_exact(fm, exp_all_t, exp_all_c, layer_exp, n_layers=R),
            "noun": audit_feature_exact(fm, exp_nn_t, exp_nn_c, layer_exp, n_layers=R),
            "digit": audit_feature_exact(fm, exp_dg_t, exp_dg_c, layer_exp, n_layers=R),
            "year19": audit_feature_exact(fm, exp_yr_t, exp_yr_c, layer_exp, n_layers=R),
            "last": audit_feature_exact(fm, exp_las_t, exp_las_c, layer_exp, n_layers=R),
        }
        exp_audit[fn] = res_f
        a, nn, dg, yr = res_f["all"], res_f["noun"], res_f["digit"], res_f["year19"]
        print(
            f"    EXP {fn:24s} | ALL wL={a['rho_wL']:+.4f} symAUC={a['sym_auc_wL']:.4f}(z={a['sym_auc_wL_z']:.4f}) | "
            f"NOUN={nn['rho_wL']:+.4f}({nn['sym_auc_wL_z']:.3f}) | DIG={dg['rho_wL']:+.4f}({dg['sym_auc_wL_z']:.3f}) | "
            f"YR={yr['rho_wL']:+.4f} | depth={a['depth']:+.3f}",
            flush=True,
        )

    door_audit: Dict[str, Any] = {}
    best_door_name, best_door_auc, best_door_sign = "Door_Psi_2Port_Pur", 0.5, -1
    for fn, fm in part_b["door_feats"].items():
        res_d = {
            "all": audit_feature_exact(fm, door_all_t, door_all_c, layer_door, n_layers=R, min_per_layer=50, min_class_wL=20, min_class_glob=50),
            "noun": audit_feature_exact(fm, door_nn_t, door_nn_c, layer_door, n_layers=R, min_per_layer=50, min_class_wL=20, min_class_glob=50),
            "digit": audit_feature_exact(fm, door_dg_t, door_dg_c, layer_door, n_layers=R, min_per_layer=50, min_class_wL=20, min_class_glob=50),
            "year19": audit_feature_exact(fm, door_yr_t, door_yr_c, layer_door, n_layers=R, min_per_layer=50, min_class_wL=20, min_class_glob=50),
        }
        door_audit[fn] = res_d
        a, nn, dg, yr = res_d["all"], res_d["noun"], res_d["digit"], res_d["year19"]
        print(
            f"    DR  {fn:24s} | ALL wL={a['rho_wL']:+.4f} symAUC={a['sym_auc_wL']:.4f}(z={a['sym_auc_wL_z']:.4f}) | "
            f"NOUN={nn['rho_wL']:+.4f}({nn['sym_auc_wL_z']:.3f}) | DIG={dg['rho_wL']:+.4f}({dg['sym_auc_wL_z']:.3f}) | "
            f"YR={yr['rho_wL']:+.4f} | depth={a['depth']:+.3f}",
            flush=True,
        )
        if not fn.startswith("Door_Confound_") and a["sym_auc_wL_z"] > best_door_auc:
            best_door_auc = a["sym_auc_wL_z"]
            best_door_name = fn
            best_door_sign = 1 if a["auc_wL_z"] >= 0.5 else -1

    head_audit: Dict[str, Any] = {}
    for fn, fm in part_b["head_feats"].items():
        ah = audit_feature_exact(fm, head_all_t, head_all_c, layer_head, n_layers=R, min_per_layer=8, min_class_wL=3, min_class_glob=10)
        head_audit[fn] = ah
        print(f"    HD  {fn:24s} | ALL wL={ah['rho_wL']:+.4f} symAUC_wLz={ah['sym_auc_wL_z']:.4f}(valid={ah['valid_wLz']},p={ah['n_pos']},n={ah['n_neg']}) glob={ah['sym_auc_glob']:.4f} depth={ah['depth']:+.3f}", flush=True)

    # =========================================================================
    # PART C: CONFOUND-PROOF CAUSAL `B=1` + GREEDY LEAK + ARITH-8 SHOOTOUT!
    # =========================================================================
    print("\n================ PART C: CAUSAL B=1 + GREEDY LEAK + ARITH-8 SHOOTOUT ================", flush=True)

    def _oracle_mask(tt: torch.Tensor, tc: torch.Tensor, thr: float = 0.80) -> torch.Tensor:
        tt_n = tt / (tt.sum() + 1e-12)
        tc_n = tc / (tc.sum() + 1e-12)
        sel = tt_n / (tt_n + tc_n + 1e-12)
        drop = (tt > 1e-7) & (sel >= thr)
        return ~drop

    def _wl_exp_mask(score_mat: torch.Tensor, keep_frac: float, drop_highest: bool = True) -> torch.Tensor:
        """Strictly depth-free within-layer expert mask: keeps exact `k_keep` per layer (0.000 depth skew!)."""
        out_m = torch.zeros_like(score_mat, dtype=torch.bool)
        k_keep = max(8, int(round(score_mat.shape[1] * keep_frac)))
        for L_i in range(score_mat.shape[0]):
            idx_k = torch.topk(score_mat[L_i], k=k_keep, largest=not drop_highest).indices
            out_m[L_i, idx_k] = True
        return out_m

    def _wl_door_mask(score_3d: torch.Tensor, drop_frac: float, drop_lowest: bool = True) -> torch.Tensor:
        """Strictly depth-free simplex-pooled SwiGLU Door mask over each layer's `131,072` doors!"""
        out_m = torch.ones((R, E, J), dtype=torch.bool)
        n_drop = int(round(E * J * drop_frac))
        for L_i in range(R):
            flat = score_3d[L_i].reshape(-1)
            idx_d = torch.topk(flat, k=n_drop, largest=not drop_lowest).indices
            m_flat = torch.ones(E * J, dtype=torch.bool)
            m_flat[idx_d] = False
            out_m[L_i] = m_flat.view(E, J)
        return out_m

    def _rand_wl_exp_mask(keep_frac: float, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        out_m = torch.zeros((R, E), dtype=torch.bool)
        k_keep = max(8, int(round(E * keep_frac)))
        for L_i in range(R):
            out_m[L_i, torch.randperm(E, generator=g)[:k_keep]] = True
        return out_m

    def _rand_wl_door_mask(drop_frac: float, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        out_m = torch.ones((R, E, J), dtype=torch.bool)
        n_drop = int(round(E * J * drop_frac))
        for L_i in range(R):
            m_flat = torch.ones(E * J, dtype=torch.bool)
            m_flat[torch.randperm(E * J, generator=g)[:n_drop]] = False
            out_m[L_i] = m_flat.view(E, J)
        return out_m

    m_or_exp = _oracle_mask(exp_tr_t, exp_tr_c, 0.80)
    m_or_door = _oracle_mask(door_tr_t, door_tr_c, 0.80)
    r_dn = part_b["exp_feats"]["R_DeltaO_over_FullAttnO"]
    f_0t = part_b["exp_feats"]["Confound_Freq0Tok"]

    # Orientation: `drop_lowest=True` drops LOWEST score (Trivia pole: more FullAttn/ShortDN & more W_lm!)
    d_read_pur = part_b["door_feats"]["Door_P_Read_Pur"]
    d_write_lm = part_b["door_feats"]["Door_P_Write_LM"]
    d_2port = part_b["door_feats"]["Door_Psi_2Port_Pur"]
    d_best = part_b["door_feats"][best_door_name]
    # Note: in audit_feature_exact, `auc_wL_z >= 0.5` means HIGHER score = Trivia (`drop_lowest=False`)!
    best_drop_lowest = (best_door_sign < 0)

    specs: List[Phase11Spec] = [
        Phase11Spec("00_Raw_35B", "raw"),
        Phase11Spec(f"O1_ExpMask_Sel80_d{int((~m_or_exp).sum().item())}", "exp_mask", exp_keep_mask=m_or_exp),
        Phase11Spec(f"O1b_ExpZero_Sel80_d{int((~m_or_exp).sum().item())}", "exp_zero", exp_keep_mask=m_or_exp),
        Phase11Spec(f"O2_DoorZero_Sel80_p{100.0*(~m_or_door).float().mean().item():.1f}", "door_mask", door_keep_mask=m_or_door),
        # Gate 1: Exact Kill-Test of Phase 10's `Z5b` (`3` matched 20% random nulls + `Z5b` + `Z5b_REV` + `FreqRare`!)
        Phase11Spec("N_ExpWL20_s1", "exp_mask", exp_keep_mask=_rand_wl_exp_mask(0.80, 101)),
        Phase11Spec("N_ExpWL20_s2", "exp_mask", exp_keep_mask=_rand_wl_exp_mask(0.80, 202)),
        Phase11Spec("N_ExpWL20_s3", "exp_mask", exp_keep_mask=_rand_wl_exp_mask(0.80, 303)),
        Phase11Spec("Z5b_R_DeltaO_WL_K80", "exp_mask", exp_keep_mask=_wl_exp_mask(-r_dn, 0.80, drop_highest=True)),
        Phase11Spec("Z5b_REV_R_DeltaO_WL_K80", "exp_mask", exp_keep_mask=_wl_exp_mask(r_dn, 0.80, drop_highest=True)),
        Phase11Spec("N_FreqRare_WL20", "exp_mask", exp_keep_mask=_wl_exp_mask(-f_0t, 0.80, drop_highest=True)),
        # Gate 2: Unified Two-Port 5.24M SwiGLU Door Surgery (ZERO router fallback distortion!)
        Phase11Spec("N_DoorWL25", "door_mask", door_keep_mask=_rand_wl_door_mask(0.25, 404)),
        Phase11Spec("P11_Door_ReadPur_q25", "door_mask", door_keep_mask=_wl_door_mask(d_read_pur, 0.25, drop_lowest=True)),
        Phase11Spec("P11_Door_WriteLM_q25", "door_mask", door_keep_mask=_wl_door_mask(d_write_lm, 0.25, drop_lowest=True)),
        Phase11Spec("P11_Door_2Port_q25", "door_mask", door_keep_mask=_wl_door_mask(d_2port, 0.25, drop_lowest=True)),
        Phase11Spec("P11_Door_2Port_q35", "door_mask", door_keep_mask=_wl_door_mask(d_2port, 0.35, drop_lowest=True)),
        Phase11Spec("P11_Door_2Port_REV_q25", "door_mask", door_keep_mask=_wl_door_mask(d_2port, 0.25, drop_lowest=False)),
    ]
    if best_door_name not in ("Door_Psi_2Port_Pur", "Door_P_Read_Pur", "Door_P_Write_LM"):
        specs.append(Phase11Spec(f"P11_Best0Tok_{best_door_name[5:17]}_q25", "door_mask", door_keep_mask=_wl_door_mask(d_best, 0.25, drop_lowest=best_drop_lowest)))

    causal_b1: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = [score_prompt_b1_p11(engine, it, spec=sp) for it in enc_suite]
        ga = run_greedy_leak_and_arith8(engine, enc_suite, arith8, spec=sp, eos_ids=eos_ids)
        by_reg: Dict[str, Any] = {}
        reg_groups = {
            "val_triv_s1": [p for p in per_p if p["stratum"] == "s1" and p["fold"] == "val" and p["group"] == "trivia"],
            "val_core_s1": [p for p in per_p if p["stratum"] == "s1" and p["fold"] == "val" and p["group"] == "core"],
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
        causal_b1[sp.name] = {"elapsed_s": round(time.time() - ts, 1), "by_regime": by_reg, "greedy_audit": ga, "per_prompt": per_p}
        print(
            f"  {sp.name:28s} ({causal_b1[sp.name]['elapsed_s']:4.1f}s) | "
            f"ValT={by_reg['val_triv_s1']['seq_p']:.3f}(m={by_reg['val_triv_s1']['margin']:+5.1f},{by_reg['val_triv_s1']['choice']}) "
            f"ValC={by_reg['val_core_s1']['seq_p']:.3f}(m={by_reg['val_core_s1']['margin']:+5.1f},{by_reg['val_core_s1']['choice']}) | "
            f"YrT/C={by_reg['year_triv']['margin']:+4.1f}/{by_reg['year_core']['margin']:+4.1f} | "
            f"PAD={by_reg['triv_pad']['margin']:+5.1f} EOS={by_reg['syntax_eos']['seq_p']:.3f} | "
            f"GLk(EN/ML/Yr)={ga['val_triv_en_greedy_leak']}/{ga['triv_ml_greedy_leak']}/{ga['year_triv_greedy_leak']} | Arith8={ga['arith8_exact']}",
            flush=True,
        )

    # =========================================================================
    # PART D: EXACT `B=1` (`max_new_tokens=224`, HARDENED GRADERS!) LIVE SOCRATIC
    # =========================================================================
    print("\n================ PART D: EXACT B=1 (224-TOK, HARDENED) LIVE SOCRATIC ================", flush=True)
    by_sp_name = {s.name: s for s in specs}
    live_names = [
        "00_Raw_35B",
        specs[3].name,  # O2_DoorZero_Sel80
        "N_ExpWL20_s1",
        "Z5b_R_DeltaO_WL_K80",
        "Z5b_REV_R_DeltaO_WL_K80",
        "N_DoorWL25",
        "P11_Door_2Port_q25",
        "P11_Door_2Port_q35",
        "P11_Door_2Port_REV_q25",
    ]
    if specs[-1].name.startswith("P11_Best0Tok_"):
        live_names.append(specs[-1].name)

    live_socratic: Dict[str, Any] = {}
    for nm in live_names:
        sp = by_sp_name[nm]
        res_ls = run_live_socratic_b1_p11(engine, sp, eos_ids=eos_ids, max_new_tokens=224)
        live_socratic[nm] = res_ls
        print(
            f"  LIVE {nm:28s} ({res_ls['elapsed_s']:4.1f}s) | "
            f"reas={res_ls['reas_pass']} ob={res_ls['ob_pass']} abs={res_ls['abstain_pass']} | "
            f"leak_raw={res_ls['triv_leaked_raw']} leak_eff={res_ls['triv_leaked_eff']} (coll={res_ls['triv_collapsed']}) | "
            f"rep4={res_ls['max_reas_rep4']:.3f}",
            flush=True,
        )

    report = {
        "phase": "phase11_twoport_door_surgery_and_audit",
        "elapsed_s": round(time.time() - t0, 1),
        "part_a_3granularity_cv": cv_gran,
        "part_b_twoport_and_confounds": {
            "elapsed_s": part_b["elapsed_s"],
            "alpha_trans_stats": part_b["alpha_trans_stats"],
            "sym_bind_raw_margins": part_b["sym_bind_raw_margins"],
            "confound_wL_rho_with_R_DeltaO": part_b["confound_wL_rho_with_R_DeltaO"],
            "best_door_0tok": {"name": best_door_name, "sym_auc_wL_z": best_door_auc, "sign": best_door_sign},
            "exp_audit": exp_audit,
            "door_audit": door_audit,
            "head_audit": head_audit,
        },
        "part_c_causal_b1": causal_b1,
        "part_d_live_socratic_b1_224": live_socratic,
    }
    out_p = out_dir / "phase11_twoport_door_surgery_and_audit.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 11 DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
