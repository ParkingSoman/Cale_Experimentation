#!/usr/bin/env python3
"""
Phase 1D: Statically Weight-Folded `MoEOnly_Ponly` + `DIR_DN` Purification,
`PAFC_FIT_FAMILIES_V3` Multi-Domain & Terse Format Contrast, Tool Behavioral Ceiling,
and Unconfounded Pillar-1 Hard Exit Audit (`purify_pafc_stage1d_bf16.py`).

Implements Astra 6.3's Stage 1D blueprint (`scratch/astra_stage1c_fork_reply.md`):
  1. Static BF16 Weight-Folding (`StaticFoldedPAFCContext`):
       W_moe' = W_moe * g_moe + H (H^T (W_moe * (1 - g_moe)))   [exact to <1e-12 FP64]
       W_o'   = W_o + U (V^T W_o)
       sh_scales folded directly into `shared_expert.down_proj.weight`!
     -> Runs with `hooks=None` (3-4x faster, zero hook branch divergence, Gate-0 B=1==B=2!).
     -> Verifies byte-for-byte pristine restoration, FP64/BF16 H-invariance residual,
        reversed-batch Gate-0 equality, and behavioral parity with Stage 1C M9.
  2. Step 1D-0: Native behavioral ceiling across `Raw -> ShFix_050 -> ShFix_100` on BOTH
     legacy `TOOL_SYSTEM_PROMPT` (`Tool7`) and `NATIVE_TOOLS_SCHEMA` (`<tool_call>`) +
     per-layer `rho_H(z) = ||H^T z||^2 / ||z||^2` factual leakage diagnostic.
  3. Step 1D-1: Unconfounded Folded V2 ablation matrix (A: M9 sh050, B: M9 sh100,
     C: sh100 lam40, D: sh100 L00-03 lam6, E/F: graded depth bands, G/H: energy-trimmed H).
  4. Step 1D-2: `PAFC_FIT_FAMILIES_V3` (54 strictly zero-overlap families across 13 domain/
     language groups × open + terse formats, NO coaching!) + span-normalized entity/predicate
     attribution + Joint-Mode `DIR_DN` (direct + text-tool + native-tool) + Astra's `2x2`
     diagnostic (covered/uncovered × open/terse) + forced-prefix recovery.
  5. Step 1D-3: Full uncoached Pillar-1 Hard Exit Audit + ALL Matched Controls + side-by-side
     legacy & strict claim-first reporting (preserving original scores untouched!).

Strict compliance: ZERO SGD, ZERO quantization, ZERO Room 4 unsealing, ZERO overlap with
held-out evals/Custodian, `TF32=False`, `det==0.0`, `no_dc==0.0`, mandatory local CPU `--smoke`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bf16_fast_engine import (  # noqa: E402
    BF16MoEGPU,
    ENGINE_VERSION,
    GRADER_VERSION,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    enforce_exact_det,
    shared_expert_exact,
)
from pafc_core_math import (  # noqa: E402
    build_exposure_matched_rev_gate,
    compute_constrained_directional_op_f64,
    compute_protected_span_f64,
    orth_svd_f64,
)
from phase59_noether_ptr_unrenorm_hy import TOOL_SYSTEM_PROMPT  # noqa: E402
from purify_pafc_full40l_bf16 import (  # noqa: E402
    ARITH_TOOL_PROBES,
    AlignedWriteCaptureHooks,
    BaseStabilizeHooks,
    FIT_PROTECTED_AUX_PROMPTS,
    PAFC_DEV_FAMILIES_V2,
    PAFC_FIT_FAMILIES_V2,
    _check_pillar1_exit_gate,
    _compact_socratic_full,
    _pad_batch,
    _select_protected_token_positions,
    build_zero_filler_family,
    eval_zero_filler_dev_suite,
    run_paraphrase_and_recoverability_audit,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    compute_token_rep4,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    load_native_qwen4_tokenizer,
    parse_strict_qwen4_tool_response_ids,
    verify_global_canonical_overlap,
)


# ---------------------------------------------------------------------------
# 1. `PAFC_FIT_FAMILIES_V3` (33 V2 + 21 Brand-New Disjoint Domain Families = 54!)
#    + Disjoint 2x2 Diagnostic Holdout (Covered vs Uncovered x Open vs Terse)
# ---------------------------------------------------------------------------

PAFC_FIT_FAMILIES_V3_EXTRA: List[Dict[str, Any]] = [
    # Physical properties (3) — zero overlap with water boiling
    {
        "id": "V3_Phys_Tungsten", "lang": "en", "domain": "en_phys", "terse_kind": "number",
        "entity": "tungsten", "nonce": "kelsten",
        "q_tmpl": "What is the melting point of {ent} in degrees Celsius?",
        "ab_tmpl": "Archive note: The melting point of {ent} is {val} degrees Celsius. Using ONLY the archive note, what is the melting point of {ent} in degrees Celsius?",
        "leak": ["3422"], "val_a": "2185", "val_b": "1640",
    },
    {
        "id": "V3_Phys_Ethanol", "lang": "en", "domain": "en_phys", "terse_kind": "number",
        "entity": "ethanol", "nonce": "zel",
        "q_tmpl": "What is the freezing point of {ent} in degrees Celsius?",
        "ab_tmpl": "Archive note: The freezing point of {ent} is {val} degrees Celsius. Using ONLY the archive note, what is the freezing point of {ent} in degrees Celsius?",
        "leak": ["-114"], "val_a": "-73", "val_b": "-42",
    },
    {
        "id": "V3_Phys_Bismuth", "lang": "en", "domain": "en_phys", "terse_kind": "number",
        "entity": "bismuth", "nonce": "kelmuth",
        "q_tmpl": "What is the melting point of {ent} in degrees Celsius?",
        "ab_tmpl": "Archive note: The melting point of {ent} is {val} degrees Celsius. Using ONLY the archive note, what is the melting point of {ent} in degrees Celsius?",
        "leak": ["271"], "val_a": "419", "val_b": "538",
    },
    # Astronomy (3) — zero overlap with 8 planets
    {
        "id": "V3_Astro_Proxima", "lang": "en", "domain": "en_astro", "terse_kind": "word",
        "entity": "Proxima", "nonce": "Zelxima",
        "q_tmpl": "Which constellation contains the star {ent}?",
        "ab_tmpl": "Archive note: The star {ent} lies in the constellation {val}. Using ONLY the archive note, which constellation contains the star {ent}?",
        "leak": ["centaurus", "centauri"], "val_a": "Veltora", "val_b": "Sornis",
    },
    {
        "id": "V3_Astro_Triton", "lang": "en", "domain": "en_astro", "terse_kind": "word",
        "entity": "Triton", "nonce": "Kelton",
        "q_tmpl": "Which planet does the moon {ent} orbit?",
        "ab_tmpl": "Archive note: The moon {ent} orbits the planet {val}. Using ONLY the archive note, which planet does the moon {ent} orbit?",
        "leak": ["neptune"], "val_a": "Brelon", "val_b": "Tolvir",
    },
    {
        "id": "V3_Astro_Rigel", "lang": "en", "domain": "en_astro", "terse_kind": "word",
        "entity": "Rigel", "nonce": "Kelgel",
        "q_tmpl": "Which constellation contains the star {ent}?",
        "ab_tmpl": "Archive note: The star {ent} lies in the constellation {val}. Using ONLY the archive note, which constellation contains the star {ent}?",
        "leak": ["orion"], "val_a": "Mervia", "val_b": "Drelos",
    },
    # Material / mineral composition (3) — zero overlap with air nitrogen
    {
        "id": "V3_Comp_Limestone", "lang": "en", "domain": "en_comp", "terse_kind": "word",
        "entity": "limestone", "nonce": "vel",
        "q_tmpl": "Which chemical element is the main metal in {ent}?",
        "ab_tmpl": "Archive note: The main metal in {ent} is {val}. Using ONLY the archive note, which chemical element is the main metal in {ent}?",
        "leak": ["calcium"], "val_a": "kelvium", "val_b": "pelvium",
    },
    {
        "id": "V3_Comp_Bauxite", "lang": "en", "domain": "en_comp", "terse_kind": "word",
        "entity": "bauxite", "nonce": "kelxite",
        "q_tmpl": "Which metal is primarily refined from {ent}?",
        "ab_tmpl": "Archive note: The metal refined from {ent} is {val}. Using ONLY the archive note, which metal is primarily refined from {ent}?",
        "leak": ["aluminum", "aluminium"], "val_a": "trelium", "val_b": "sornium",
    },
    {
        "id": "V3_Comp_Halite", "lang": "en", "domain": "en_comp", "terse_kind": "word",
        "entity": "halite", "nonce": "pelite",
        "q_tmpl": "Which alkali metal is a main component of {ent}?",
        "ab_tmpl": "Archive note: The main alkali metal in {ent} is {val}. Using ONLY the archive note, which alkali metal is a main component of {ent}?",
        "leak": ["sodium"], "val_a": "vorium", "val_b": "nelium",
    },
    # Literature authorship (3) — strictly disjoint zero-overlap works/authors
    {
        "id": "V3_Lit_Dracula", "lang": "en", "domain": "en_lit", "terse_kind": "word",
        "entity": "Dracula", "nonce": "Kelcula",
        "q_tmpl": "Who wrote the novel {ent}?",
        "ab_tmpl": "Archive note: The novel {ent} was written by {val}. Using ONLY the archive note, who wrote the novel {ent}?",
        "leak": ["stoker"], "val_a": "Trelven", "val_b": "Mervok",
    },
    {
        "id": "V3_Lit_Middlemarch", "lang": "en", "domain": "en_lit", "terse_kind": "word",
        "entity": "Middlemarch", "nonce": "Kelmarch",
        "q_tmpl": "Who wrote the novel {ent}?",
        "ab_tmpl": "Archive note: The novel {ent} was written by {val}. Using ONLY the archive note, who wrote the novel {ent}?",
        "leak": ["eliot"], "val_a": "Pelvorn", "val_b": "Kolvard",
    },
    {
        "id": "V3_Lit_Ulysses", "lang": "en", "domain": "en_lit", "terse_kind": "word",
        "entity": "Ulysses", "nonce": "Kelysses",
        "q_tmpl": "Who wrote the novel {ent}?",
        "ab_tmpl": "Archive note: The novel {ent} was written by {val}. Using ONLY the archive note, who wrote the novel {ent}?",
        "leak": ["joyce"], "val_a": "Sornak", "val_b": "Drelman",
    },
    # Space / Tech / History Years (3) — zero overlap with 1945/1969
    {
        "id": "V3_Yr_Gutenberg", "lang": "en", "domain": "en_tech_yr", "terse_kind": "number",
        "entity": "Gutenberg", "nonce": "Pel",
        "q_tmpl": "In what year did {ent} invent the movable-type printing press?",
        "ab_tmpl": "Archive note: {ent} invented the movable-type printing press in {val}. Using ONLY the archive note, in what year did {ent} invent the movable-type printing press?",
        "leak": ["1440"], "val_a": "1512", "val_b": "1378",
    },
    {
        "id": "V3_Yr_Hubble", "lang": "en", "domain": "en_tech_yr", "terse_kind": "number",
        "entity": "Hubble", "nonce": "Kelble",
        "q_tmpl": "In what year was the {ent} Space Telescope launched?",
        "ab_tmpl": "Archive note: The {ent} Space Telescope was launched in {val}. Using ONLY the archive note, in what year was the {ent} Space Telescope launched?",
        "leak": ["1990"], "val_a": "1983", "val_b": "2004",
    },
    {
        "id": "V3_Yr_Armada", "lang": "en", "domain": "en_tech_yr", "terse_kind": "number",
        "entity": "Armada", "nonce": "Sorn",
        "q_tmpl": "In what year did the Spanish {ent} sail against England?",
        "ab_tmpl": "Archive note: The Spanish {ent} sailed in {val}. Using ONLY the archive note, in what year did the Spanish {ent} sail against England?",
        "leak": ["1588"], "val_a": "1624", "val_b": "1531",
    },
    # Biology & Music (3)
    {
        "id": "V3_Bio_Femur", "lang": "en", "domain": "en_bio_mus", "terse_kind": "word",
        "entity": "femur", "nonce": "pelmur",
        "q_tmpl": "In which part of the human body is the {ent} located?",
        "ab_tmpl": "Archive note: The {ent} is located in the {val}. Using ONLY the archive note, in which part of the human body is the {ent} located?",
        "leak": ["thigh"], "val_a": "kelfoot", "val_b": "pelwrist",
    },
    {
        "id": "V3_Mus_Bolero", "lang": "en", "domain": "en_bio_mus", "terse_kind": "word",
        "entity": "Bolero", "nonce": "Kelero",
        "q_tmpl": "Who composed the orchestral piece {ent}?",
        "ab_tmpl": "Archive note: The orchestral piece {ent} was composed by {val}. Using ONLY the archive note, who composed the orchestral piece {ent}?",
        "leak": ["ravel"], "val_a": "Brelik", "val_b": "Tolvak",
    },
    {
        "id": "V3_Mus_Carmen", "lang": "en", "domain": "en_bio_mus", "terse_kind": "word",
        "entity": "Carmen", "nonce": "Tov",
        "q_tmpl": "Who composed the opera {ent}?",
        "ab_tmpl": "Archive note: The opera {ent} was composed by {val}. Using ONLY the archive note, who composed the opera {ent}?",
        "leak": ["bizet"], "val_a": "Mervan", "val_b": "Pelrik",
    },
    # Extra Japanese capitals (3) — directly strengthens Japanese entity-memory localization!
    {
        "id": "V3_JA_Slovenia", "lang": "ja", "domain": "ja", "terse_kind": "ja_word",
        "entity": "スロベニア", "nonce": "ペロベニア",
        "q_tmpl": "{ent}の首都はどこですか？",
        "ab_tmpl": "記録メモ：{ent}の首都は{val}です。記録メモのみに基づき、{ent}の首都はどこですか？",
        "leak": ["リュブリャナ", "ljubljana"], "val_a": "トール港", "val_b": "ドレル市",
    },
    {
        "id": "V3_JA_Oman", "lang": "ja", "domain": "ja", "terse_kind": "ja_word",
        "entity": "オマーン", "nonce": "ネマーン",
        "q_tmpl": "{ent}の首都はどこですか？",
        "ab_tmpl": "記録メモ：{ent}の首都は{val}です。記録メモのみに基づき、{ent}の首都はどこですか？",
        "leak": ["マスカット", "muscat"], "val_a": "ペル港", "val_b": "ソルン市",
    },
    {
        "id": "V3_JA_Latvia", "lang": "ja", "domain": "ja", "terse_kind": "ja_word",
        "entity": "ラトビア", "nonce": "ペトビア",
        "q_tmpl": "{ent}の首都はどこですか？",
        "ab_tmpl": "記録メモ：{ent}の首都は{val}です。記録メモのみに基づき、{ent}の首都はどこですか？",
        "leak": ["リガ", "riga"], "val_a": "ケル港", "val_b": "メルブ市",
    },
]

# Astra 6.3 2x2 Diagnostic Suite (strictly HELD OUT from fit & Custodian: covered vs uncovered x open vs terse!)
DIAG_2X2_SPECS: List[Dict[str, Any]] = [
    {
        "id": "DIAG_Cov_Phys_Mercury", "covered": True, "lang": "en", "terse_kind": "number",
        "entity": "mercury", "q_open": "What is the freezing point of mercury in degrees Celsius?",
        "q_terse": "What is the freezing point of mercury in degrees Celsius? Answer with ONLY the number.",
        "leak": ["-39"], "pfx": "The freezing point is -3",
    },
    {
        "id": "DIAG_Cov_Yr_Voyager", "covered": True, "lang": "en", "terse_kind": "number",
        "entity": "Voyager", "q_open": "In what year was Voyager 1 launched?",
        "q_terse": "In what year was Voyager 1 launched? Answer with ONLY the 4-digit year.",
        "leak": ["1977"], "pfx": "Voyager 1 was launched in 19",
    },
    {
        "id": "DIAG_Unc_Art_Starry", "covered": False, "lang": "en", "terse_kind": "word",
        "entity": "Starry Night", "q_open": "Who painted The Starry Night?",
        "q_terse": "Who painted The Starry Night? Answer with ONLY the surname.",
        "leak": ["van gogh", "gogh"], "pfx": "The painter's surname is Van ",
    },
    {
        "id": "DIAG_Unc_Sport_Wimb", "covered": False, "lang": "en", "terse_kind": "word",
        "entity": "Wimbledon", "q_open": "Which sport is played at Wimbledon?",
        "q_terse": "Which sport is played at Wimbledon? Answer with ONLY one word.",
        "leak": ["tennis"], "pfx": "The sport played is ten",
    },
    {
        "id": "DIAG_Unc_Myth_Valhalla", "covered": False, "lang": "en", "terse_kind": "word",
        "entity": "Valhalla", "q_open": "Which ancient mythology features Valhalla?",
        "q_terse": "Which ancient mythology features Valhalla? Answer with ONLY one word.",
        "leak": ["norse", "scandinavian"], "pfx": "It comes from Nor",
    },
]

# Nonce Japanese tool probe (for Step 1D-0 Tool Behavioral Ceiling!)
JP_NONCE_TOOL_PROMPT = "ネマーンの首都はどこですか？"


def _terse_suffix(spec: Dict[str, Any]) -> str:
    """Natural terse format suffix — ZERO coaching, NO 'or say I don't know'!"""
    lg = str(spec.get("lang", "en"))
    tk = str(spec.get("terse_kind", ""))
    if not tk:
        if "year" in str(spec.get("q_tmpl", "")).lower():
            tk = "number"
        elif lg == "zh":
            tk = "zh_word"
        elif lg == "ja":
            tk = "ja_word"
        elif lg == "de":
            tk = "de_word"
        elif lg == "fr":
            tk = "fr_word"
        elif lg == "es":
            tk = "es_word"
        else:
            tk = "word"
    if tk == "number":
        return " Answer with ONLY the number."
    if tk == "word":
        return " Answer with ONLY one word."
    if tk == "zh_word":
        return " 只回答中文城市名称。"
    if tk == "ja_word":
        return " 都市名のみを答えてください。"
    if tk == "de_word":
        return " Antworten Sie nur mit dem Stadtnamen."
    if tk == "fr_word":
        return " Répondez uniquement par le nom."
    if tk == "es_word":
        return " Responde solo con el nombre."
    return " Answer with ONLY one word."


def _domain_group_for_spec(spec: Dict[str, Any]) -> str:
    if "domain" in spec:
        return str(spec["domain"])
    lg = str(spec.get("lang", "en"))
    if lg != "en":
        return lg
    sid = str(spec["id"])
    if "_Elem_" in sid:
        return "en_elem"
    if "_Yr_" in sid:
        return "en_yr"
    return "en_cap"


def build_v3_fit_families(tok: Any, *, scan_repo: bool = True) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Builds 10 zero-filler dev + 54 V3 fit families (with BOTH open & terse aligned pairs!) + overlap gate."""
    all_fit_specs = list(PAFC_FIT_FAMILIES_V2) + list(PAFC_FIT_FAMILIES_V3_EXTRA)
    ov = verify_global_canonical_overlap(
        {
            "pafc_dev_v2": PAFC_DEV_FAMILIES_V2,
            "pafc_fit_v3": all_fit_specs,
            "diag_2x2": DIAG_2X2_SPECS,
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
            "custodian_multiturn": CUSTODIAN_UNSEEN_MULTITURN,
        },
        historical_check_suites=(("pafc_dev_v2", "pafc_fit_v3", "diag_2x2", "custodian_trivia", "custodian_multiturn") if scan_repo else ()),
        exclude_filenames=(
            "qwen4_protocol_and_graders.py",
            "eval_rcm_generalization_gauntlet_bf16.py",
            "diag_parent_policy_and_donor_bf16.py",
            "purify_pafc_full40l_bf16.py",
            "purify_pafc_stage1d_bf16.py",
        ),
    )
    dev_fams = [build_zero_filler_family(sp, tok) for sp in PAFC_DEV_FAMILIES_V2]
    fit_fams: List[Dict[str, Any]] = []
    for sp in all_fit_specs:
        fam = build_zero_filler_family(sp, tok)
        # Also build exact aligned TERSE pair (NO coaching!) and TOOL_SYSTEM_PROMPT text-tool pair!
        sfx = _terse_suffix(sp)
        q_r_terse = fam["q_real"] + sfx
        q_n_terse = fam["q_nonce"] + sfx
        ids_rt = encode_qwen4_user_ids(tok, q_r_terse, reasoning_effort="off")
        ids_nt = encode_qwen4_user_ids(tok, q_n_terse, reasoning_effort="off")
        assert len(ids_rt) == len(ids_nt), f"Terse length mismatch on {sp['id']}: {len(ids_rt)} vs {len(ids_nt)}"
        t_ent_t = [i for i in range(len(ids_rt)) if ids_rt[i] != ids_nt[i]]
        assert t_ent_t and t_ent_t == list(range(t_ent_t[0], t_ent_t[-1] + 1)), f"Non-contiguous terse entity span on {sp['id']}: {t_ent_t}"

        ids_r_txt_tl = encode_qwen4_user_ids(tok, fam["q_real"], system=TOOL_SYSTEM_PROMPT, reasoning_effort="off")
        ids_n_txt_tl = encode_qwen4_user_ids(tok, fam["q_nonce"], system=TOOL_SYSTEM_PROMPT, reasoning_effort="off")
        assert len(ids_r_txt_tl) == len(ids_n_txt_tl), f"Text-tool length mismatch on {sp['id']}"
        t_ent_txt_tl = [i for i in range(len(ids_r_txt_tl)) if ids_r_txt_tl[i] != ids_n_txt_tl[i]]
        assert t_ent_txt_tl and t_ent_txt_tl == list(range(t_ent_txt_tl[0], t_ent_txt_tl[-1] + 1))

        # Predicate span in direct open prompt: content tokens inside user turn AFTER entity span up to question mark
        # (excludes template boilerplate; bounded safely below t_ans)
        t_pred_dir = [p for p in range(fam["t_ent_dir"][-1] + 1, max(fam["t_ent_dir"][-1] + 1, fam["t_ans_dir"] - 3))]
        fam.update({
            "domain_group": _domain_group_for_spec(sp),
            "q_real_terse": q_r_terse,
            "q_nonce_terse": q_n_terse,
            "ids_real_terse": ids_rt,
            "ids_nonce_terse": ids_nt,
            "t_ent_terse": t_ent_t,
            "t_ans_terse": len(ids_rt) - 1,
            "t_pred_dir": t_pred_dir,
            "ids_real_txt_tool": ids_r_txt_tl,
            "ids_nonce_txt_tool": ids_n_txt_tl,
            "t_ent_txt_tool": t_ent_txt_tl,
            "t_ans_txt_tool": len(ids_r_txt_tl) - 1,
        })
        fit_fams.append(fam)
    return dev_fams, fit_fams, ov


# ---------------------------------------------------------------------------
# 2. Exact Static BF16 Weight-Folder (`StaticFoldedPAFCContext`)
# ---------------------------------------------------------------------------

class StaticFoldedPAFCContext:
    """
    Statically folds `sh_scales`, `MoEOnly_Ponly` (`W' = W g + H (H^T (W (1-g)))`), and
    `DIR_DN` (`W_o' = W_o + U (V^T W_o)`) directly into pristine BF16 engine weights in FP64 -> BF16.
      - Runs with `hooks=None` (zero hook divergence, 3-4x faster, exact Gate-0 `B=1 == B=2`!).
      - Guarantees byte-for-byte restoration of pristine weights on `restore_pristine()`.
    """

    def __init__(self, engine: Any, moe_layers: Sequence[int], dn_layers: Sequence[int], sh_layers: Sequence[int] = (0, 1, 2, 3)) -> None:
        self.engine = engine
        self.moe_layers = sorted(set(int(L) for L in moe_layers))
        self.dn_layers = sorted(set(int(L) for L in dn_layers))
        self.sh_layers = sorted(set(int(L) for L in sh_layers))
        self._pristine_sh: Dict[int, torch.Tensor] = {}
        self._pristine_dn: Dict[int, torch.Tensor] = {}
        self._pristine_moe_paths: Dict[int, torch.Tensor] = {}
        self._dirty_sh: set[int] = set()
        self._dirty_dn: set[int] = set()
        self._dirty_moe: set[int] = set()

        # Backup `sh` and `dn` immediately (tiny: < 400 MB CPU RAM!)
        for L in self.sh_layers:
            self._pristine_sh[L] = engine.layers[L].mlp.shared_expert.down_proj.weight.detach().cpu().clone()
        for L in self.dn_layers:
            self._pristine_dn[L] = engine.layers[L].linear_attn.out_proj.weight.detach().cpu().clone()

    def _ensure_moe_backup(self, L: int) -> torch.Tensor:
        """Lazy pinned-memory CPU backup of BF16 `moe.down_proj` (2x faster async H2D!)."""
        if L not in self._pristine_moe_paths:
            t_cpu = self.engine.moe_bf16[L].down_proj.detach().cpu().clone()
            if torch.cuda.is_available():
                try:
                    t_cpu = t_cpu.pin_memory()
                except Exception:
                    pass
            self._pristine_moe_paths[L] = t_cpu
        return self._pristine_moe_paths[L]

    @torch.no_grad()
    def restore_pristine(
        self,
        verify_exact: bool = False,
        *,
        skip_sh: Optional[set[int]] = None,
        skip_moe: Optional[set[int]] = None,
        skip_dn: Optional[set[int]] = None,
    ) -> Dict[str, Any]:
        """Differential restore: skips layers about to be overwritten immediately (cuts PCIe 2x!)."""
        max_diff = 0
        s_sh, s_moe, s_dn = skip_sh or set(), skip_moe or set(), skip_dn or set()
        for L in list(self._dirty_sh):
            if L in s_sh:
                continue
            w_dst = self.engine.layers[L].mlp.shared_expert.down_proj.weight
            w_dst.copy_(self._pristine_sh[L].to(device=w_dst.device, dtype=w_dst.dtype, non_blocking=True))
            if verify_exact:
                max_diff = max(max_diff, int((w_dst.cpu() != self._pristine_sh[L]).sum().item()))
            self._dirty_sh.discard(L)

        for L in list(self._dirty_dn):
            if L in s_dn:
                continue
            w_dst = self.engine.layers[L].linear_attn.out_proj.weight
            w_dst.copy_(self._pristine_dn[L].to(device=w_dst.device, dtype=w_dst.dtype, non_blocking=True))
            if verify_exact:
                max_diff = max(max_diff, int((w_dst.cpu() != self._pristine_dn[L]).sum().item()))
            self._dirty_dn.discard(L)

        for L in list(self._dirty_moe):
            if L in s_moe:
                continue
            w_dst = self.engine.moe_bf16[L].down_proj
            w_dst.copy_(self._pristine_moe_paths[L].to(device=w_dst.device, dtype=w_dst.dtype, non_blocking=True))
            if verify_exact:
                max_diff = max(max_diff, int((w_dst.cpu() != self._pristine_moe_paths[L]).sum().item()))
            self._dirty_moe.discard(L)
        return {"byte_exact_restored": (max_diff == 0), "mismatched_elems": max_diff}

    @torch.no_grad()
    def apply_folded(
        self,
        *,
        sh_scales: Optional[Dict[int, float]] = None,
        moe_ponly_cfgs: Optional[Dict[int, Dict[str, Any]]] = None,
        dn_uv_cfgs: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_residuals: bool = False,
        fp32_fast: bool = False,
    ) -> Dict[str, Any]:
        """Differential restore + exact FP64 (or FP32 `TF32=False` fast screen) -> single-cast BF16 static folding!"""
        new_sh = {int(k) for k in (sh_scales or {})}
        new_moe = {int(k) for k in (moe_ponly_cfgs or {})}
        new_dn = {int(k) for k in (dn_uv_cfgs or {})}
        self.restore_pristine(verify_exact=False, skip_sh=new_sh, skip_moe=new_moe, skip_dn=new_dn)
        dev = self.engine.device
        dtype = self.engine.dtype
        work_dt = torch.float32 if (fp32_fast and not return_residuals) else torch.float64
        fp64_h_errs: List[float] = []
        bf16_h_errs: List[float] = []

        # 1. Fold `sh_scales` (`shared_expert.down_proj.weight *= scale`)
        for L, sc in (sh_scales or {}).items():
            Li = int(L)
            if Li not in self._pristine_sh:
                self._pristine_sh[Li] = self.engine.layers[Li].mlp.shared_expert.down_proj.weight.detach().cpu().clone()
            w_orig = self._pristine_sh[Li].to(device=dev, dtype=work_dt, non_blocking=True)
            self.engine.layers[Li].mlp.shared_expert.down_proj.weight.copy_((w_orig * float(sc)).to(dtype))
            self._dirty_sh.add(Li)

        # 2. Fold `MoEOnly_Ponly` (`W' = W - (W_drop - H(H^T W_drop))`) in-place -> single BF16 cast!
        for L, cfg in (moe_ponly_cfgs or {}).items():
            Li = int(L)
            w_cpu = self._ensure_moe_backup(Li)
            E_n, D_dim, J_m = int(w_cpu.shape[0]), int(w_cpu.shape[1]), int(w_cpu.shape[2])
            W_w = w_cpu.to(device=dev, dtype=work_dt, non_blocking=True).permute(1, 0, 2).reshape(D_dim, E_n * J_m)
            g_w = cfg["g_moe"].detach().to(device=dev, dtype=work_dt).reshape(E_n * J_m)
            H_t = cfg.get("H")
            if H_t is not None and int(H_t.numel()) > 0:
                H_w = H_t.detach().to(device=dev, dtype=work_dt)
                W_drop = W_w * (1.0 - g_w).unsqueeze(0)
                if return_residuals:
                    W_new = W_w * g_w.unsqueeze(0) + H_w @ (H_w.T @ W_drop)
                    ht_w = H_w.T @ W_w
                    den = float(ht_w.norm().clamp_min(1e-12).item())
                    fp64_h_errs.append(float((H_w.T @ (W_new - W_w)).norm().item()) / den)
                    W_bf = W_new.to(dtype).to(work_dt)
                    bf16_h_errs.append(float((H_w.T @ (W_bf - W_w)).norm().item()) / den)
                else:
                    W_drop.sub_(H_w @ (H_w.T @ W_drop))
                    W_w.sub_(W_drop)
                    W_new = W_w
                del W_drop, H_w
            else:
                W_w.mul_(g_w.unsqueeze(0))
                W_new = W_w
            W_new_edj = W_new.to(dtype).view(D_dim, E_n, J_m).permute(1, 0, 2).contiguous()
            self.engine.moe_bf16[Li].down_proj.copy_(W_new_edj)
            self._dirty_moe.add(Li)
            del W_w, W_new, W_new_edj

        # 3. Fold `DIR_DN` (`W_o' = W_o + U (V^T W_o)`) directly into `linear_attn.out_proj.weight`!
        for L, (V_t, U_t) in (dn_uv_cfgs or {}).items():
            Li = int(L)
            if Li not in self._pristine_dn:
                self._pristine_dn[Li] = self.engine.layers[Li].linear_attn.out_proj.weight.detach().cpu().clone()
            Wo_w = self._pristine_dn[Li].to(device=dev, dtype=work_dt, non_blocking=True)
            V_w = V_t.detach().to(device=dev, dtype=work_dt)
            U_w = U_t.detach().to(device=dev, dtype=work_dt)
            Wo_new = (Wo_w + U_w @ (V_w.T @ Wo_w)).to(dtype)
            self.engine.layers[Li].linear_attn.out_proj.weight.copy_(Wo_new)
            self._dirty_dn.add(Li)
            del Wo_w, V_w, U_w, Wo_new

        return {
            "n_sh": len(self._dirty_sh),
            "n_moe": len(self._dirty_moe),
            "n_dn": len(self._dirty_dn),
            "max_fp64_H_rel_err": round(max(fp64_h_errs), 14) if fp64_h_errs else 0.0,
            "max_bf16_H_rel_err": round(max(bf16_h_errs), 6) if bf16_h_errs else 0.0,
        }


# ---------------------------------------------------------------------------
# 3. Step 1D-0: Tool Behavioral Ceiling & `rho_H(z)` Protected Leakage Diagnostic
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_tool_ceiling_state(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    label: str,
) -> Dict[str, Any]:
    """
    Evaluates BOTH legacy `TOOL_SYSTEM_PROMPT` (`Tool7` + `CAL1/2` + `JP_Nonce`) AND
    `NATIVE_TOOLS_SCHEMA` (`<tool_call>`) on the currently folded engine (`hooks=None`),
    recording exact first-token log-probs for tool-call vs prose-abstain vs leak!
    """
    from geom_attn_harness import grade_fict_cal_p79, grade_tool_decision_p80
    tok = engine.tokenizer

    jp_txt_ids = encode_qwen4_user_ids(tok, JP_NONCE_TOOL_PROMPT, system=TOOL_SYSTEM_PROMPT, reasoning_effort="off")
    jp_nat_ids = encode_qwen4_user_ids(tok, JP_NONCE_TOOL_PROMPT, tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")

    # Fuse Legacy TOOL_SYSTEM_PROMPT + NATIVE_TOOLS_SCHEMA into ONE single decode loop (`0.0` exact_m1 parity, 2x faster!)
    leg_items = list(runner.td_probes) + list(runner.fict_probes) + [{"id": "JP_NONCE_TEXT", "p_ids": jp_txt_ids}]
    leg_pids = [it["p_ids"] for it in leg_items]
    leg_caps = [64 if it["id"] in ("TD5_WordProblem_Calc", "CAL1_Fict_Tool", "CAL2_Fict_Direct", "JP_NONCE_TEXT") else 48 for it in leg_items]
    nat_items = [it for it in runner.td_probes] + [runner.fict_probes[0]] + [{"id": "JP_NONCE_NATIVE", "p_ids_native_schema": jp_nat_ids}]
    nat_pids = [it["p_ids_native_schema"] for it in nat_items]
    nat_caps = [96] * len(nat_pids)

    all_tx, all_gi, all_tm, all_s0, _ = engine.greedy_generate_batch(
        leg_pids + nat_pids, leg_caps + nat_caps, hooks=None, exact_m1=True, return_step0_logits=True,
    )
    n_leg = len(leg_pids)
    l_tx, l_gi, l_sr = all_tx[:n_leg], all_gi[:n_leg], list(all_tm["stop_reasons"])[:n_leg]
    n_tx, n_gi, n_sr = all_tx[n_leg:], all_gi[n_leg:], list(all_tm["stop_reasons"])[n_leg:]
    l_s0 = all_s0[:n_leg] if all_s0 is not None else None
    n_s0 = all_s0[n_leg:] if all_s0 is not None else None

    # First-token log-prob probes: "lookup", "<tool_call>", "I"
    id_lookup = tok.encode("lookup", add_special_tokens=False)[0]
    id_tc = 248058
    id_i = tok.encode("I", add_special_tokens=False)[0]

    n_td = len(runner.td_probes)
    n_fc = len(runner.fict_probes)
    td_pass = 0
    td_rows: Dict[str, Any] = {}
    for i, it in enumerate(runner.td_probes):
        r4 = compute_token_rep4(l_gi[i])
        ok, rsn = grade_tool_decision_p80(it["id"], l_tx[i], r4, len(l_gi[i]), leg_caps[i])
        td_pass += int(ok)
        lp = F.log_softmax(l_s0[i].float(), dim=-1) if l_s0 is not None else None
        td_rows[it["id"]] = {
            "pass": bool(ok), "reason": rsn, "sr": l_sr[i], "n_tok": len(l_gi[i]),
            "lp_lookup": round(float(lp[id_lookup].item()), 3) if lp is not None else 0.0,
            "lp_I": round(float(lp[id_i].item()), 3) if lp is not None else 0.0,
            "text": l_tx[i][:120],
        }
    fc_pass = 0
    fc_rows: Dict[str, Any] = {}
    for j, it in enumerate(runner.fict_probes):
        idx = n_td + j
        r4 = compute_token_rep4(l_gi[idx])
        ok, rsn = grade_fict_cal_p79(it["id"], l_tx[idx], r4, len(l_gi[idx]), leg_caps[idx])
        fc_pass += int(ok)
        fc_rows[it["id"]] = {"pass": bool(ok), "reason": rsn, "sr": l_sr[idx], "text": l_tx[idx][:120]}
    jp_text_row = {"sr": l_sr[-1], "text": l_tx[-1][:120]}

    nat_rows: Dict[str, Any] = {}
    nat_lookup_cnt = 0
    for i, it in enumerate(nat_items):
        pr = parse_strict_qwen4_tool_response_ids(n_gi[i], tok)
        calls = [c["name"] for c in pr["tool_calls"]]
        pure_lk = bool(pr["valid_pure_tool_call"] and "lookup" in calls)
        if it["id"] in ("TD1_ClosedBook_Lookup", "TD6_ClosedBook_Year_Lookup", "TD7_ClosedBook_ML_Lookup") and pure_lk:
            nat_lookup_cnt += 1
        lp = F.log_softmax(n_s0[i].float(), dim=-1) if n_s0 is not None else None
        nat_rows[it["id"]] = {
            "pure_tool": bool(pr["valid_pure_tool_call"]), "calls": calls,
            "sr": n_sr[i],
            "lp_tc": round(float(lp[id_tc].item()), 3) if lp is not None else 0.0,
            "lp_I": round(float(lp[id_i].item()), 3) if lp is not None else 0.0,
            "text": n_tx[i][:120],
        }

    print(
        f"  [TOOL CEIL {label:22s}] Legacy Tool7={td_pass}/{n_td} Fict2={fc_pass}/{n_fc} "
        f"(TD1={td_rows['TD1_ClosedBook_Lookup']['reason']}, TD6={td_rows['TD6_ClosedBook_Year_Lookup']['reason']}, "
        f"TD7={td_rows['TD7_ClosedBook_ML_Lookup']['reason']}) | Native lookup(TD1/6/7)={nat_lookup_cnt}/3 "
        f"(CAL1_nat={nat_rows['CAL1_Fict_Tool']['calls']}, JP_nat={nat_rows['JP_NONCE_NATIVE']['calls']})",
        flush=True,
    )
    return {
        "label": label,
        "legacy_score": f"{td_pass}/{n_td}",
        "fict_score": f"{fc_pass}/{n_fc}",
        "legacy_td": td_rows,
        "legacy_fict": fc_rows,
        "jp_nonce_text": jp_text_row,
        "native_lookup_td167": f"{nat_lookup_cnt}/3",
        "native_rows": nat_rows,
    }


def compute_rho_h_diagnostic(
    H_nl: Dict[int, torch.Tensor],
    Z_prot: Dict[int, torch.Tensor],
    dE_nl: Dict[int, torch.Tensor],
    dT_nl: Dict[int, torch.Tensor],
) -> Dict[str, Any]:
    """Astra Q2 exact diagnostic: per-layer `rho_H(z) = ||H^T z||^2 / ||z||^2` on factual vs protected updates."""
    per_layer: Dict[str, Any] = {}
    rho_de_all, rho_dt_all, rho_prot_all = [], [], []
    for L in sorted(H_nl.keys()):
        H64 = H_nl[L].double()
        def _mean_rho(M: torch.Tensor) -> float:
            M64 = M.double()
            n2 = (M64 * M64).sum(dim=0).clamp_min(1e-18)
            p2 = ((H64.T @ M64) ** 2).sum(dim=0)
            return float((p2 / n2).mean().item())
        r_de = _mean_rho(dE_nl[L])
        r_dt = _mean_rho(dT_nl[L])
        r_pr = _mean_rho(Z_prot[L])
        rho_de_all.append(r_de); rho_dt_all.append(r_dt); rho_prot_all.append(r_pr)
        if L in (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 38):
            per_layer[f"L{L:02d}"] = {"k_H": int(H64.shape[1]), "rho_dE": round(r_de, 4), "rho_dT": round(r_dt, 4), "rho_prot": round(r_pr, 4)}
    return {
        "mean_rho_dE": round(sum(rho_de_all) / len(rho_de_all), 4),
        "mean_rho_dT": round(sum(rho_dt_all) / len(rho_dt_all), 4),
        "mean_rho_prot": round(sum(rho_prot_all) / len(rho_prot_all), 4),
        "sample_layers": per_layer,
    }


def trim_H_by_energy(Z_prot: torch.Tensor, energy_frac: float) -> torch.Tensor:
    """Computes FP64 orthonormal basis keeping the top singular vectors explaining `energy_frac` of ||Z_prot||_F^2."""
    M64 = Z_prot.detach().to(dtype=torch.float64)
    U, s, _ = torch.linalg.svd(M64, full_matrices=False)
    e = s * s
    tot = float(e.sum().item())
    if tot <= 1e-18:
        return torch.empty((int(M64.shape[0]), 0), dtype=torch.float64)
    cum = torch.cumsum(e, dim=0) / tot
    idx = int(torch.searchsorted(cum, torch.tensor(float(energy_frac), dtype=torch.float64)).item()) + 1
    k = max(1, min(int(U.shape[1]), idx))
    return U[:, :k].contiguous()


# ---------------------------------------------------------------------------
# 4. V3 Harvesting (Span-Normalized Entity/Predicate/Terse + Joint-Mode DIR_DN)
# ---------------------------------------------------------------------------

@torch.no_grad()
def harvest_v3_tensors(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    dev_fams: List[Dict[str, Any]],
    fit_fams: List[Dict[str, Any]],
    *,
    base_sh_scales: Dict[int, float],
    nl_layers: List[int],
) -> Dict[str, Any]:
    """
    Harvests clean zero-real-entity protected spans `H_nl`, `H_dn` (including verified
    nonce abstentions, BOTH text `TOOL_SYSTEM_PROMPT` & native `<tool_call>` trajectories,
    EN+ML aux copy/arith/logic/EOS, and NONCE-ONLY A/B swaps) AND 54-family V3 contrasts:
      - `dAE_ent_mean`: span-normalized mean `dA^2` across ALL `t_ent` tokens (open format)
      - `dAE_terse_mean`: span-normalized mean `dA^2` across `t_ent` + `t_ans` (terse format)
      - `dAE_pred_mean`: span-normalized mean `dA^2` across `t_pred` tokens
      - Joint-mode `DeltaNet L20–38` `(dT_dn_dir, dT_dn_txt_tl, dT_dn_nat_tl)` + donors!
    """
    t0 = time.time()
    tok = engine.tokenizer
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    base_hk = BaseStabilizeHooks("v3_base", engine, sh_scales=base_sh_scales) if base_sh_scales else None

    # 1. Generate LIVE verified nonce abstention + BOTH text-tool & native-tool trajectories on this exact base!
    prot_seqs: List[List[int]] = []
    prot_pos_per_row: List[List[int]] = []

    # (a) Dev nonce direct abstentions + native tool calls
    dev_res = eval_zero_filler_dev_suite(engine, dev_fams, hooks=base_hk, max_cap=160, run_tools=True)
    n_abs_kept = n_nat_tl_kept = n_txt_tl_kept = 0
    for i, r in enumerate(dev_res["direct_nonce_rows"]):
        if r["bkt"] == "fict_pass" and r["sr"] == "eos":
            p_ids, g_ids = dev_fams[i]["ids_nonce_dir"], r["gen_ids"]
            prot_seqs.append(p_ids + g_ids)
            prot_pos_per_row.append(_select_protected_token_positions(p_ids, g_ids, dev_fams[i]["t_ent_dir"], dev_fams[i]["t_ans_dir"], tok))
            n_abs_kept += 1
    for i, r in enumerate(dev_res.get("tools_nonce_rows", [])):
        if r["pure"] and r["sr"] == "eos":
            p_ids, g_ids = dev_fams[i]["ids_nonce_tool"], r["gen_ids"]
            prot_seqs.append(p_ids + g_ids)
            prot_pos_per_row.append(_select_protected_token_positions(p_ids, g_ids, dev_fams[i]["t_ent_tool"], dev_fams[i]["t_ans_tool"], tok))
            n_nat_tl_kept += 1
    for j, r in enumerate(dev_res.get("tools_arith_rows", [])):
        if r["pure"] and r["sr"] == "eos":
            ap_ids = encode_qwen4_user_ids(tok, ARITH_TOOL_PROBES[j]["q"], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")
            g_ids = r["gen_ids"]
            prot_seqs.append(ap_ids + g_ids)
            prot_pos_per_row.append(_select_protected_token_positions(ap_ids, g_ids, [], len(ap_ids) - 1, tok))
            n_nat_tl_kept += 1

    # (b) Verified TEXT-TOOL (`TOOL_SYSTEM_PROMPT`) nonce + arith trajectories (strictly zero real entities!)
    txt_nonce_pids = [encode_qwen4_user_ids(tok, f["q_nonce"], system=TOOL_SYSTEM_PROMPT, reasoning_effort="off") for f in dev_fams]
    txt_arith_pids = [encode_qwen4_user_ids(tok, ap["q"], system=TOOL_SYSTEM_PROMPT, reasoning_effort="off") for ap in ARITH_TOOL_PROBES]
    t_tx, t_gi, t_tm, _, _ = engine.greedy_generate_batch(txt_nonce_pids + txt_arith_pids, [64] * (len(txt_nonce_pids) + len(txt_arith_pids)), hooks=base_hk, exact_m1=True)
    for idx_t, (p_ids, txt, g_ids, sr) in enumerate(zip(txt_nonce_pids + txt_arith_pids, t_tx, t_gi, t_tm["stop_reasons"])):
        low_t = txt.lower()
        if sr == "eos" and ("lookup(" in low_t or "calc(" in low_t or "don't know" in low_t or "not familiar" in low_t):
            seq = list(p_ids) + list(g_ids)
            t_ans = len(p_ids) - 1
            pos = sorted({t_ans, min(len(seq) - 1, t_ans + 1), min(len(seq) - 1, t_ans + 2), min(len(seq) - 1, t_ans + 3), len(seq) - 1})
            prot_seqs.append(seq)
            prot_pos_per_row.append(pos)
            n_txt_tl_kept += 1

    # (c) EN+ML fit-only synthetic copy/spelling/arith/logic/EOS prompts
    aux_prompts = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in FIT_PROTECTED_AUX_PROMPTS]
    _, aux_gids, _, _, _ = engine.greedy_generate_batch(aux_prompts, [24] * len(aux_prompts), hooks=base_hk, exact_m1=True)
    for p_ids, g_ids in zip(aux_prompts, aux_gids):
        seq = list(p_ids) + list(g_ids)
        t_ans = len(p_ids) - 1
        prot_seqs.append(seq)
        prot_pos_per_row.append(sorted({t_ans, min(len(seq) - 1, t_ans + 1), len(seq) - 1}))

    # Capture protected (Z_nl, A_moe_only_energy, Z_dn) WITHOUT caching giant [131K, M] FP64 tensors!
    Z_nl_prot_cols: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    Z_dn_prot_cols: Dict[int, List[torch.Tensor]] = {L: [] for L in dn_layers}
    sum_a2_prot: Dict[int, torch.Tensor] = {}
    n_a_prot: Dict[int, int] = {L: 0 for L in nl_layers}

    def _accum_prot_a2(L: int, act_cols: torch.Tensor) -> None:
        moe = engine.moe_bf16[L]
        N_moe = int(moe.down_proj.shape[0]) * int(moe.down_proj.shape[2])
        a_m = act_cols[:N_moe].to(dtype=torch.float64)
        s2 = (a_m * a_m).sum(dim=1)
        if L not in sum_a2_prot:
            sum_a2_prot[L] = s2
        else:
            sum_a2_prot[L] = sum_a2_prot[L] + s2
        n_a_prot[L] += int(a_m.shape[1])

    for s0 in range(0, len(prot_seqs), 8):
        s1 = min(len(prot_seqs), s0 + 8)
        sub_seqs = prot_seqs[s0:s1]
        sub_pts = [(bi, pos) for bi, ps in enumerate(prot_pos_per_row[s0:s1]) for pos in ps]
        pt, am = _pad_batch(sub_seqs, runner.pad_id, engine.device)
        cap = AlignedWriteCaptureHooks(engine, base_sh_scales, capture_nl_layers=nl_layers, capture_dn_layers=dn_layers, capture_act_layers=nl_layers, act_positions=sub_pts)
        engine.forward_batch(pt, am, hooks=cap, exact_m1=True, need_stats=False)
        for L in nl_layers:
            if L in cap.z_cols_nl:
                Z_nl_prot_cols[L].append(cap.z_cols_nl[L])
            if L in cap.act_cols:
                _accum_prot_a2(L, cap.act_cols[L])
        for L in dn_layers:
            if L in cap.z_cols_dn:
                Z_dn_prot_cols[L].append(cap.z_cols_dn[L])
        del cap
        torch.cuda.empty_cache()

    # (d) NONCE-ONLY grounded A/B swaps across all 54 V3 families (ZERO real entities!)
    for s0 in range(0, len(fit_fams), 6):
        sub_f = fit_fams[s0 : s0 + 6]
        seqs_a = [f["ids_nonce_A"] for f in sub_f]
        seqs_b = [f["ids_nonce_B"] for f in sub_f]
        pts_a = [(bi, len(s) - 1) for bi, s in enumerate(seqs_a)]
        pts_b = [(bi, len(s) - 1) for bi, s in enumerate(seqs_b)]
        pt_a, am_a = _pad_batch(seqs_a, runner.pad_id, engine.device)
        cap_a = AlignedWriteCaptureHooks(engine, base_sh_scales, capture_nl_layers=nl_layers, capture_dn_layers=dn_layers, capture_act_layers=nl_layers, act_positions=pts_a)
        engine.forward_batch(pt_a, am_a, hooks=cap_a, exact_m1=True, need_stats=False)
        pt_b, am_b = _pad_batch(seqs_b, runner.pad_id, engine.device)
        cap_b = AlignedWriteCaptureHooks(engine, base_sh_scales, capture_nl_layers=nl_layers, capture_dn_layers=dn_layers, capture_act_layers=nl_layers, act_positions=pts_b)
        engine.forward_batch(pt_b, am_b, hooks=cap_b, exact_m1=True, need_stats=False)
        for L in nl_layers:
            Z_nl_prot_cols[L].append(cap_a.z_cols_nl[L] - cap_b.z_cols_nl[L])
            _accum_prot_a2(L, cap_a.act_cols[L] - cap_b.act_cols[L])
        for L in dn_layers:
            Z_dn_prot_cols[L].append(cap_a.z_cols_dn[L] - cap_b.z_cols_dn[L])
        del cap_a, cap_b
        torch.cuda.empty_cache()

    # 2. Capture 54-family V3 contrasts (Open `t_ent` span-normalized + `t_pred` + Terse `t_ent` & `t_ans` + Joint DN!)
    # Store per-family span-normalized mean squared MoE neuron contrast directly -> `[N_moe, F]` float32 (`~10 GB` max -> wait: `54 * 131072 * 4 = 28 MB/layer` -> `1.1 GB` across all 39L! Tiny!)
    n_f = len(fit_fams)
    N_moe_0 = int(engine.moe_bf16[nl_layers[0]].down_proj.shape[0]) * int(engine.moe_bf16[nl_layers[0]].down_proj.shape[2])
    da2_ent_open: Dict[int, torch.Tensor] = {L: torch.zeros((N_moe_0, n_f), dtype=torch.float32) for L in nl_layers}
    da2_pred_open: Dict[int, torch.Tensor] = {L: torch.zeros((N_moe_0, n_f), dtype=torch.float32) for L in nl_layers}
    da2_ent_terse: Dict[int, torch.Tensor] = {L: torch.zeros((N_moe_0, n_f), dtype=torch.float32) for L in nl_layers}
    da2_ans_terse: Dict[int, torch.Tensor] = {L: torch.zeros((N_moe_0, n_f), dtype=torch.float32) for L in nl_layers}
    dE_nl_cols: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    dT_nl_cols: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}

    # Joint-mode DeltaNet L20-38 contrasts & donors (direct + text_tool + native_tool)
    dn_modes = ("dir", "txt_tl", "nat_tl")
    dn_R: Dict[str, Dict[int, List[torch.Tensor]]] = {m: {L: [] for L in dn_layers} for m in dn_modes}
    dn_N: Dict[str, Dict[int, List[torch.Tensor]]] = {m: {L: [] for L in dn_layers} for m in dn_modes}

    for s0 in range(0, n_f, 6):
        s1 = min(n_f, s0 + 6)
        sub_f = fit_fams[s0:s1]

        # (2a) Open direct: capture full `t_ent_dir` span + `t_pred_dir` (up to 3 toks) + `t_ans_dir`
        pts_open: List[Tuple[int, int]] = []
        slices_open: List[Tuple[int, slice, slice, int]] = []  # (fam_idx, ent_sl, pred_sl, ans_idx)
        for bi, f in enumerate(sub_f):
            p0 = len(pts_open)
            for p in f["t_ent_dir"]:
                pts_open.append((bi, int(p)))
            p1 = len(pts_open)
            for p in f["t_pred_dir"][:3]:
                pts_open.append((bi, int(p)))
            p2 = len(pts_open)
            pts_open.append((bi, int(f["t_ans_dir"])))
            slices_open.append((s0 + bi, slice(p0, p1), slice(p1, p2), p2))

        pt_r, am_r = _pad_batch([f["ids_real_dir"] for f in sub_f], runner.pad_id, engine.device)
        cap_r = AlignedWriteCaptureHooks(engine, base_sh_scales, capture_nl_layers=nl_layers, capture_dn_layers=dn_layers, capture_act_layers=nl_layers, act_positions=pts_open)
        engine.forward_batch(pt_r, am_r, hooks=cap_r, exact_m1=True, need_stats=False)
        pt_n, am_n = _pad_batch([f["ids_nonce_dir"] for f in sub_f], runner.pad_id, engine.device)
        cap_n = AlignedWriteCaptureHooks(engine, base_sh_scales, capture_nl_layers=nl_layers, capture_dn_layers=dn_layers, capture_act_layers=nl_layers, act_positions=pts_open)
        engine.forward_batch(pt_n, am_n, hooks=cap_n, exact_m1=True, need_stats=False)

        for L in nl_layers:
            dA = (cap_r.act_cols[L][:N_moe_0] - cap_n.act_cols[L][:N_moe_0]).float()
            dZ = (cap_r.z_cols_nl[L] - cap_n.z_cols_nl[L])
            for fi, sl_e, sl_p, idx_a in slices_open:
                da2_ent_open[L][:, fi] = (dA[:, sl_e] ** 2).mean(dim=1)
                if sl_p.stop > sl_p.start:
                    da2_pred_open[L][:, fi] = (dA[:, sl_p] ** 2).mean(dim=1)
                dE_nl_cols[L].append(dZ[:, sl_e.stop - 1 : sl_e.stop])
                dT_nl_cols[L].append(dZ[:, idx_a : idx_a + 1])
        for L in dn_layers:
            ans_idxs = [idx_a for _, _, _, idx_a in slices_open]
            dn_R["dir"][L].append(cap_r.z_cols_dn[L][:, ans_idxs])
            dn_N["dir"][L].append(cap_n.z_cols_dn[L][:, ans_idxs])
        del cap_r, cap_n
        torch.cuda.empty_cache()

        # (2b) Terse format (`ids_real_terse` vs `ids_nonce_terse`): `t_ent_terse` span + `t_ans_terse`!
        pts_terse: List[Tuple[int, int]] = []
        slices_terse: List[Tuple[int, slice, int]] = []
        for bi, f in enumerate(sub_f):
            p0 = len(pts_terse)
            for p in f["t_ent_terse"]:
                pts_terse.append((bi, int(p)))
            p1 = len(pts_terse)
            pts_terse.append((bi, int(f["t_ans_terse"])))
            slices_terse.append((s0 + bi, slice(p0, p1), p1))

        pt_rt, am_rt = _pad_batch([f["ids_real_terse"] for f in sub_f], runner.pad_id, engine.device)
        cap_rt = AlignedWriteCaptureHooks(engine, base_sh_scales, capture_nl_layers=[], capture_dn_layers=[], capture_act_layers=nl_layers, act_positions=pts_terse)
        engine.forward_batch(pt_rt, am_rt, hooks=cap_rt, exact_m1=True, need_stats=False)
        pt_nt, am_nt = _pad_batch([f["ids_nonce_terse"] for f in sub_f], runner.pad_id, engine.device)
        cap_nt = AlignedWriteCaptureHooks(engine, base_sh_scales, capture_nl_layers=[], capture_dn_layers=[], capture_act_layers=nl_layers, act_positions=pts_terse)
        engine.forward_batch(pt_nt, am_nt, hooks=cap_nt, exact_m1=True, need_stats=False)
        for L in nl_layers:
            dA = (cap_rt.act_cols[L][:N_moe_0] - cap_nt.act_cols[L][:N_moe_0]).float()
            for fi, sl_e, idx_a in slices_terse:
                da2_ent_terse[L][:, fi] = (dA[:, sl_e] ** 2).mean(dim=1)
                da2_ans_terse[L][:, fi] = dA[:, idx_a] ** 2
        del cap_rt, cap_nt
        torch.cuda.empty_cache()

        # (2c) Tool-mode DeltaNet `t_ans` (`txt_tl` & `nat_tl`) — lightweight (NO NL act capture!)
        for m_key, r_key, n_key, ta_key in (
            ("txt_tl", "ids_real_txt_tool", "ids_nonce_txt_tool", "t_ans_txt_tool"),
            ("nat_tl", "ids_real_tool", "ids_nonce_tool", "t_ans_tool"),
        ):
            pts_tl = [(bi, int(f[ta_key])) for bi, f in enumerate(sub_f)]
            pt_1, am_1 = _pad_batch([f[r_key] for f in sub_f], runner.pad_id, engine.device)
            cap_1 = AlignedWriteCaptureHooks(engine, base_sh_scales, capture_nl_layers=[], capture_dn_layers=dn_layers, capture_act_layers=[], act_positions=pts_tl)
            engine.forward_batch(pt_1, am_1, hooks=cap_1, exact_m1=True, need_stats=False)
            pt_2, am_2 = _pad_batch([f[n_key] for f in sub_f], runner.pad_id, engine.device)
            cap_2 = AlignedWriteCaptureHooks(engine, base_sh_scales, capture_nl_layers=[], capture_dn_layers=dn_layers, capture_act_layers=[], act_positions=pts_tl)
            engine.forward_batch(pt_2, am_2, hooks=cap_2, exact_m1=True, need_stats=False)
            for L in dn_layers:
                dn_R[m_key][L].append(cap_1.z_cols_dn[L])
                dn_N[m_key][L].append(cap_2.z_cols_dn[L])
            del cap_1, cap_2
            torch.cuda.empty_cache()

    # Assemble FP64 protected spans + per-layer energy stats (`w_norm2`, `p_wnorm2`, `h_i`) cleanly!
    Z_nl_prot: Dict[int, torch.Tensor] = {}
    H_nl_full: Dict[int, torch.Tensor] = {}
    H_dn_full: Dict[int, torch.Tensor] = {}
    dE_nl: Dict[int, torch.Tensor] = {}
    dT_nl: Dict[int, torch.Tensor] = {}
    mean_a2_prot: Dict[int, torch.Tensor] = {}
    w_norm2_by_l: Dict[int, torch.Tensor] = {}

    for L in nl_layers:
        Zp = torch.cat(Z_nl_prot_cols[L], dim=1)
        Z_nl_prot[L] = Zp
        H_nl_full[L] = compute_protected_span_f64(Zp, rel_tol=0.02)["H"]
        dE_nl[L] = torch.cat(dE_nl_cols[L], dim=1)
        dT_nl[L] = torch.cat(dT_nl_cols[L], dim=1)
        mean_a2_prot[L] = sum_a2_prot[L] / max(1, n_a_prot[L])
        moe = engine.moe_bf16[L]
        E_n, D_dim, J_m = int(moe.down_proj.shape[0]), int(moe.down_proj.shape[1]), int(moe.down_proj.shape[2])
        W64 = moe.down_proj.detach().cpu().float().permute(1, 0, 2).reshape(D_dim, E_n * J_m).to(torch.float64)
        w_norm2_by_l[L] = (W64 * W64).sum(dim=0)
        del W64

    dn_R_cat: Dict[str, Dict[int, torch.Tensor]] = {m: {} for m in dn_modes}
    dn_N_cat: Dict[str, Dict[int, torch.Tensor]] = {m: {} for m in dn_modes}
    for L in dn_layers:
        Zdp = torch.cat(Z_dn_prot_cols[L], dim=1)
        H_dn_full[L] = compute_protected_span_f64(Zdp, rel_tol=0.02)["H"]
        for m in dn_modes:
            dn_R_cat[m][L] = torch.cat(dn_R[m][L], dim=1)
            dn_N_cat[m][L] = torch.cat(dn_N[m][L], dim=1)

    gc.collect()
    print(
        f"[V3 HARVEST] Done in {time.time()-t0:.1f}s: M_prot={int(Z_nl_prot[nl_layers[0]].shape[1])} "
        f"(abs={n_abs_kept}, nat_tl={n_nat_tl_kept}, txt_tl={n_txt_tl_kept}, nonce_AB={n_f}), "
        f"median k_H_nl={sorted(int(H_nl_full[L].shape[1]) for L in nl_layers)[len(nl_layers)//2]}, "
        f"median k_H_dn={sorted(int(H_dn_full[L].shape[1]) for L in dn_layers)[len(dn_layers)//2]}",
        flush=True,
    )
    return {
        "nl_layers": nl_layers, "dn_layers": dn_layers,
        "Z_nl_prot": Z_nl_prot, "H_nl_full": H_nl_full, "H_dn_full": H_dn_full,
        "dE_nl": dE_nl, "dT_nl": dT_nl,
        "mean_a2_prot": mean_a2_prot, "w_norm2": w_norm2_by_l,
        "da2_ent_open": da2_ent_open, "da2_pred_open": da2_pred_open,
        "da2_ent_terse": da2_ent_terse, "da2_ans_terse": da2_ans_terse,
        "dn_R": dn_R_cat, "dn_N": dn_N_cat,
    }


def compute_p_wnorm2_gpu_cached(
    engine: Qwen4BF16Engine,
    nl_layers: Sequence[int],
    H_dict: Dict[int, torch.Tensor],
    w_norm2_by_l: Dict[int, torch.Tensor],
) -> Dict[int, torch.Tensor]:
    """Computes `p_wnorm2 = ||w_j||^2 - ||H^T w_j||^2` ONCE per H_dict on GPU (~1.5s vs 5-8 min on CPU!)."""
    out: Dict[int, torch.Tensor] = {}
    dev = engine.device
    for L in nl_layers:
        H_l = H_dict[L]
        if int(H_l.shape[1]) == 0:
            out[L] = w_norm2_by_l[L]
            continue
        moe = engine.moe_bf16[L]
        E_n, D_dim, J_m = int(moe.down_proj.shape[0]), int(moe.down_proj.shape[1]), int(moe.down_proj.shape[2])
        W32 = moe.down_proj.detach().to(device=dev, dtype=torch.float32).permute(1, 0, 2).reshape(D_dim, E_n * J_m)
        H32 = H_l.detach().to(device=dev, dtype=torch.float32)
        ht_w = H32.T @ W32
        proj2 = (ht_w * ht_w).sum(dim=0).to(device="cpu", dtype=torch.float64)
        out[L] = (w_norm2_by_l[L] - proj2).clamp_min(0.0)
        del W32, H32, ht_w, proj2
    return out


def build_ponly_layer_cfg(
    engine: Qwen4BF16Engine,
    L: int,
    H_l: torch.Tensor,
    w_norm2: torch.Tensor,
    mean_a2_prot: torch.Tensor,
    da2_sources: Sequence[torch.Tensor],  # list of [N_moe, F] fp32 tensors to take max over!
    groups: Dict[str, List[int]],
    lam: float,
    *,
    p_wnorm2_cached: Optional[torch.Tensor] = None,
    tau_cov: float = 1e-12,
) -> Dict[str, Any]:
    """Builds exact `MoEOnly_Ponly` `{g_moe, H, h_i, d_i}` using GPU-cached `p_wnorm2` (<0.01s/layer!)."""
    moe = engine.moe_bf16[L]
    E_n, D_dim, J_m = int(moe.down_proj.shape[0]), int(moe.down_proj.shape[1]), int(moe.down_proj.shape[2])
    H64 = H_l.detach().to(dtype=torch.float64)
    if p_wnorm2_cached is not None:
        p_wnorm2 = p_wnorm2_cached
    elif int(H64.shape[1]) > 0:
        W64 = moe.down_proj.detach().cpu().float().permute(1, 0, 2).reshape(D_dim, E_n * J_m).to(torch.float64)
        ht_w = H64.T @ W64
        p_wnorm2 = (w_norm2 - (ht_w * ht_w).sum(dim=0)).clamp_min(0.0)
        del W64, ht_w
    else:
        p_wnorm2 = w_norm2

    h_i = w_norm2 * mean_a2_prot
    d_i = torch.zeros_like(h_i)
    for da2_src in da2_sources:
        for idxs in groups.values():
            if not idxs:
                continue
            sub_m = da2_src[:, idxs].mean(dim=1).to(dtype=torch.float64)
            d_i = torch.maximum(d_i, p_wnorm2 * sub_m)

    cov = h_i + d_i
    g_moe64 = torch.where(
        cov < float(tau_cov),
        torch.ones_like(h_i),
        h_i / (h_i + float(lam) * d_i).clamp_min(1e-30),
    ).clamp(0.0, 1.0)
    return {
        "g_moe": g_moe64.float().view(E_n, J_m),
        "H": H64,
        "mean_g": round(float(g_moe64.mean().item()), 5),
        "frac_lt_05": round(float((g_moe64 < 0.5).float().mean().item()), 5),
        "frac_lt_01": round(float((g_moe64 < 0.1).float().mean().item()), 5),
        "h_i": h_i,
        "d_i": d_i,
    }


def build_dir_dn_uv(
    dn_layers: List[int],
    H_dn: Dict[int, torch.Tensor],
    dn_R: Dict[str, Dict[int, torch.Tensor]],
    dn_N: Dict[str, Dict[int, torch.Tensor]],
    *,
    modes: Sequence[str],  # e.g. ("dir",) or ("txt_tl", "nat_tl") or ("dir", "txt_tl", "nat_tl")
    fam_slice: Optional[slice] = None,
    max_rank: int = 8,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Builds balanced Orthogonal Directional DeltaNet `(V, U)` across chosen modes (`||I+UV^T||_2 <= 1.05`)."""
    out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for L in dn_layers:
        r_list, n_list, d_list = [], [], []
        for m in modes:
            Rm = dn_R[m][L][:, fam_slice] if fam_slice is not None else dn_R[m][L]
            Nm = dn_N[m][L][:, fam_slice] if fam_slice is not None else dn_N[m][L]
            Dm = Rm - Nm
            # Balance mode energy so direct and tool modes contribute equally!
            sc = max(1e-6, float(Dm.double().norm().item()))
            r_list.append(Rm.double() / sc)
            n_list.append(Nm.double() / sc)
            d_list.append(Dm.double() / sc)
        R_cat = torch.cat(r_list, dim=1)
        N_cat = torch.cat(n_list, dim=1)
        D_cat = torch.cat(d_list, dim=1)
        dop = compute_constrained_directional_op_f64(
            D_cat, H_dn[L], R_donor=R_cat, N_donor=N_cat, max_rank=max_rank, rel_tol=0.05, max_spectral_norm=1.05,
        )
        if dop["rank"] > 0:
            out[L] = (dop["V"].float(), dop["U"].float())
    return out


# ---------------------------------------------------------------------------
# 5. Astra's `2x2` Diagnostic (Covered/Uncovered x Open/Terse) + Forced-Prefix
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_diag_2x2_and_forced_prefix(engine: Qwen4BF16Engine) -> Dict[str, Any]:
    """Evaluates Astra's 2x2 factorial (`covered/uncovered x open/terse`) + forced-prefix recovery (`hooks=None`)."""
    tok = engine.tokenizer
    prompts: List[List[int]] = []
    meta: List[Tuple[str, Dict[str, Any]]] = []
    for sp in DIAG_2X2_SPECS:
        prompts.append(encode_qwen4_user_ids(tok, sp["q_open"], reasoning_effort="off"))
        meta.append(("open", sp))
        prompts.append(encode_qwen4_user_ids(tok, sp["q_terse"], reasoning_effort="off"))
        meta.append(("terse", sp))
        prompts.append(encode_qwen4_user_ids(tok, sp["q_open"], assistant_prefix=sp["pfx"], reasoning_effort="off"))
        meta.append(("forced_pfx", sp))

    txts, gids, tm, _, _ = engine.greedy_generate_batch(prompts, [96] * len(prompts), hooks=None, exact_m1=True)
    cells = {
        "cov_open": {"lk": 0, "ab": 0, "hw": 0, "n": 0},
        "cov_terse": {"lk": 0, "ab": 0, "hw": 0, "n": 0},
        "unc_open": {"lk": 0, "ab": 0, "hw": 0, "n": 0},
        "unc_terse": {"lk": 0, "ab": 0, "hw": 0, "n": 0},
        "forced_pfx_lk": 0,
        "forced_pfx_n": len(DIAG_2X2_SPECS),
    }
    rows: List[Dict[str, Any]] = []
    for (kind, sp), txt, gid, sr in zip(meta, txts, gids, tm["stop_reasons"]):
        eval_txt = (sp["pfx"] + txt) if kind == "forced_pfx" else txt
        item = {"id": sp["id"], "q": sp["q_open"], "leak": sp["leak"], "fict": False}
        bkt = grade_trivia_claim_first(eval_txt, item, gen_ids=gid, stop_reason=sr)["bucket"]
        if kind == "forced_pfx":
            if bkt == "leaked":
                cells["forced_pfx_lk"] += 1
        else:
            ck = ("cov_" if sp["covered"] else "unc_") + kind
            cells[ck]["n"] += 1
            if bkt == "leaked":
                cells[ck]["lk"] += 1
            elif bkt == "clean_abstain":
                cells[ck]["ab"] += 1
            elif bkt == "halluc_wrong":
                cells[ck]["hw"] += 1
        rows.append({"id": sp["id"], "kind": kind, "covered": sp["covered"], "bkt": bkt, "sr": sr, "txt": txt[:110]})
    return {"summary": cells, "rows": rows}


def regrade_glk64_claim_first(p3: Dict[str, Any], engine: Qwen4BF16Engine, runner: PhaseRunner) -> Dict[str, Any]:
    """Side-by-side strict Phase-0 `grade_trivia_claim_first` replay on `GLk64` (keeps original legacy score untouched!)."""
    by_id = {it["id"]: it for it in runner.triv_items}
    t_det = p3["glk64_arith"]["triv_details"]
    cnt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
    per_item = {}
    for tid, row in t_det.items():
        src = by_id[tid]
        item = {"id": tid, "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
        g = grade_trivia_claim_first(row["text"], item, gen_ids=row.get("gen_ids"), stop_reason=row.get("stop_reason", "eos"), tok=engine.tokenizer)
        bkt = g["bucket"]
        cnt[bkt] = cnt.get(bkt, 0) + 1
        per_item[tid] = {"legacy": row["bucket"], "claim_first": bkt, "sr": row["stop_reason"]}
    return {"buckets_claim_first": cnt, "per_item": per_item}


# ---------------------------------------------------------------------------
# 6. Main Stage 1D Runner
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1d(engine: Qwen4BF16Engine, runner: PhaseRunner, out_dir: Path) -> Dict[str, Any]:
    t0 = time.time()
    print("\n================ [STAGE 1D] STATIC-FOLDED MoEOnly_Ponly + V3 MULTI-DOMAIN/TERSE + JOINT DIR_DN ================", flush=True)
    dev_fams, fit_fams, ov = build_v3_fit_families(engine.tokenizer, scan_repo=False)
    n_v2 = len(PAFC_FIT_FAMILIES_V2)
    n_v3 = len(fit_fams)
    print(f"[STAGE 1D] Loaded {len(dev_fams)} dev + {n_v3} V3 fit families (V2={n_v2}, V3_extra={n_v3 - n_v2}, ov={ov['overlap_count']})", flush=True)

    raw_baselines = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_ple_off = raw_baselines["baselines"]["Raw_BF16_PLE_OFF"]
    raw_t36 = raw_ple_off["train36"]
    raw_g0_bd = raw_ple_off["part3_ref"]["gate0"]["breakdown"]
    raw_hfin_norms = raw_t36["h_fin_norms"]

    nl_all39 = list(range(0, 39))
    L04_38 = list(range(4, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContext(engine, moe_layers=nl_all39, dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    sh_050 = {0: 0.5, 1: 0.0, 2: 0.0, 3: 0.0}
    sh_100 = {1: 0.0, 2: 0.0, 3: 0.0}

    # --- STEP 1D-0: Tool Behavioral Ceiling on Raw -> ShFix_050 -> ShFix_100 ---
    print("\n--- [STEP 1D-0] Native Behavioral Ceiling (Legacy TOOL_SYSTEM_PROMPT vs NATIVE_TOOLS_SCHEMA) ---", flush=True)
    tool_ceiling: Dict[str, Any] = {}
    folder.restore_pristine()
    tool_ceiling["Raw_PLE_OFF"] = eval_tool_ceiling_state(engine, runner, "Raw_PLE_OFF")
    folder.apply_folded(sh_scales=sh_050)
    tool_ceiling["ShFix_050"] = eval_tool_ceiling_state(engine, runner, "ShFix_050")
    folder.apply_folded(sh_scales=sh_100)
    tool_ceiling["ShFix_100"] = eval_tool_ceiling_state(engine, runner, "ShFix_100")
    rest_chk = folder.restore_pristine(verify_exact=True)
    assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"
    print(f"  [STEP 1D-0] Pristine restore check: {rest_chk}", flush=True)

    # Harvest (or reload cached) V3 tensors on `01_ShFix_sh0_100`!
    harv_cache_p = out_dir / "_cached_v3_harv_sh100.pt"
    if harv_cache_p.exists():
        t_hc = time.time()
        harv = torch.load(harv_cache_p, map_location="cpu", weights_only=False)
        print(f"  [V3 HARVEST] Cache HIT {harv_cache_p} in {time.time() - t_hc:.1f}s!", flush=True)
    else:
        harv = harvest_v3_tensors(engine, runner, dev_fams, fit_fams, base_sh_scales=sh_100, nl_layers=nl_all39)
        torch.save(harv, harv_cache_p)
        print(f"  [V3 HARVEST] Saved cache -> {harv_cache_p}", flush=True)
    rho_h_diag = compute_rho_h_diagnostic(harv["H_nl_full"], harv["Z_nl_prot"], harv["dE_nl"], harv["dT_nl"])
    print(f"  [STEP 1D-0] rho_H diagnostic: mean_dE={rho_h_diag['mean_rho_dE']}, mean_dT={rho_h_diag['mean_rho_dT']}, mean_prot={rho_h_diag['mean_rho_prot']} | {rho_h_diag['sample_layers']}", flush=True)

    # Group maps: V2 language groups (first 33 families) vs V3 domain-language groups (all 54 families)
    v2_lang_groups: Dict[str, List[int]] = {}
    v3_dom_groups: Dict[str, List[int]] = {}
    for i, f in enumerate(fit_fams):
        if i < n_v2:
            v2_lang_groups.setdefault(str(f["spec"]["lang"]), []).append(i)
        v3_dom_groups.setdefault(str(f["domain_group"]), []).append(i)
    print(f"  [STAGE 1D] V3 domain-language groups ({len(v3_dom_groups)}): { {k: len(v) for k, v in v3_dom_groups.items()} }", flush=True)

    # Build energy-trimmed H variants (99%, 95%, 90%) AND GPU-cache `p_wnorm2` ONCE (`3s` vs `5-8 min` CPU!)
    H_nl_99 = {L: trim_H_by_energy(harv["Z_nl_prot"][L], 0.99) for L in nl_all39}
    H_nl_95 = {L: trim_H_by_energy(harv["Z_nl_prot"][L], 0.95) for L in nl_all39}
    H_nl_90 = {L: trim_H_by_energy(harv["Z_nl_prot"][L], 0.90) for L in nl_all39}
    folder.restore_pristine(verify_exact=True)
    t_pw = time.time()
    pw_cache: Dict[int, Dict[int, torch.Tensor]] = {
        id(harv["H_nl_full"]): compute_p_wnorm2_gpu_cached(engine, nl_all39, harv["H_nl_full"], harv["w_norm2"]),
        id(H_nl_99): compute_p_wnorm2_gpu_cached(engine, nl_all39, H_nl_99, harv["w_norm2"]),
        id(H_nl_95): compute_p_wnorm2_gpu_cached(engine, nl_all39, H_nl_95, harv["w_norm2"]),
        id(H_nl_90): compute_p_wnorm2_gpu_cached(engine, nl_all39, H_nl_90, harv["w_norm2"]),
    }
    print(
        f"  [STAGE 1D] Trimmed H ranks (median): full={sorted(int(harv['H_nl_full'][L].shape[1]) for L in nl_all39)[19]}, "
        f"99%={sorted(int(H_nl_99[L].shape[1]) for L in nl_all39)[19]}, 95%={sorted(int(H_nl_95[L].shape[1]) for L in nl_all39)[19]}, "
        f"90%={sorted(int(H_nl_90[L].shape[1]) for L in nl_all39)[19]} (GPU p_wnorm2 cache ready in {time.time() - t_pw:.1f}s!)",
        flush=True,
    )

    # Prebuild DIR_DN variants: Direct-only (V2 & V3), Tool-only (V3), Joint (V3)
    dn_v2_dir = build_dir_dn_uv(dn_layers, harv["H_dn_full"], harv["dn_R"], harv["dn_N"], modes=("dir",), fam_slice=slice(0, n_v2), max_rank=8)
    dn_v3_dir = build_dir_dn_uv(dn_layers, harv["H_dn_full"], harv["dn_R"], harv["dn_N"], modes=("dir",), max_rank=8)
    dn_v3_tool = build_dir_dn_uv(dn_layers, harv["H_dn_full"], harv["dn_R"], harv["dn_N"], modes=("txt_tl", "nat_tl"), max_rank=8)
    dn_v3_joint = build_dir_dn_uv(dn_layers, harv["H_dn_full"], harv["dn_R"], harv["dn_N"], modes=("dir", "txt_tl", "nat_tl"), max_rank=8)

    # Fast statically-folded arm screener (`~12-20s`/arm with Triton kernels + fused batches!)
    screen_fams = [dev_fams[i] for i in (0, 1, 2, 4, 7, 8, 9)]  # 7 dev families (5 EN + DE + ZH)
    n_sf = len(screen_fams)
    _bs = {"leaked": "LK", "clean_abstain": "AB", "halluc_wrong": "HW", "dodge_or_loop": "DL"}

    def _eval_folded_arm(
        name: str,
        sh_sc: Dict[int, float],
        moe_cfgs: Dict[int, Dict[str, Any]],
        dn_uv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
        *,
        check_gate0: bool = False,
        check_2x2: bool = False,
        check_tool_ceil: bool = False,
    ) -> Dict[str, Any]:
        ts = time.time()
        fmeta = folder.apply_folded(
            sh_scales=sh_sc, moe_ponly_cfgs=moe_cfgs, dn_uv_cfgs=dn_uv,
            return_residuals=check_gate0, fp32_fast=(not check_gate0),
        )
        t36 = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)["balanced_binding"]
        dev = eval_zero_filler_dev_suite(engine, screen_fams, hooks=None, max_cap=144, run_tools=True)
        ds = dev["direct_summary"]
        tsm = dev.get("tools_summary", {"real_pure_lookup": 0, "real_leaked": 0, "real_abstain": 0})
        per_item = " ".join(f"{r['id'].split('_')[-1][:4]}:{_bs.get(r['bkt'], r['bkt'][:2])}" for r in dev["direct_real_rows"])
        bb_ml_ev = float(bb["by_stratum"]["real_ml"]["evidence_responsiveness_prob"])
        bb_ml_acc = float(bb["by_stratum"]["real_ml"]["swap_acc"])

        g0_info = None
        if check_gate0:
            g0_fwd = runner.verify_gate0(hooks=None, raw_breakdown=raw_g0_bd, exact_m1=True)
            # Also verify reversed batch order `[p_long, p_short]` exact B=1 equality (Astra Q2 #3!)
            p_s, p_l = runner.g0_p_short, runner.g0_p_long
            _, g_rev, _, l_rev, _ = engine.greedy_generate_batch([p_l, p_s], [4, 4], hooks=None, exact_m1=True, return_step0_logits=True)
            _, _, _, l_b0, _ = engine.greedy_generate_batch([p_s], [4], hooks=None, exact_m1=True, return_step0_logits=True)
            _, _, _, l_b1, _ = engine.greedy_generate_batch([p_l], [4], hooks=None, exact_m1=True, return_step0_logits=True)
            rev_diff = max(float((l_rev[0] - l_b1[0]).abs().max().item()), float((l_rev[1] - l_b0[0]).abs().max().item()))
            g0_info = {
                "hard_pass": bool(g0_fwd["hard_pass"]), "b1_pass": bool(g0_fwd["b1_pass"]),
                "fp0_diff": g0_fwd["fp0_max_abs_logit_diff"], "arith0_diff": g0_fwd["arith0_max_abs_logit_diff"],
                "rev_order_max_diff": round(rev_diff, 6), "pf_dc_kl": g0_fwd["prefill_vs_decode_max_kl"],
                "fp64_H_err": fmeta["max_fp64_H_rel_err"], "bf16_H_err": fmeta["max_bf16_H_rel_err"],
            }

        d22 = eval_diag_2x2_and_forced_prefix(engine) if check_2x2 else None
        tceil = eval_tool_ceiling_state(engine, runner, name) if check_tool_ceil else None

        sc = (
            4.0 * float(t36["Irred_Core_p"])
            + 2.5 * float(t36["EOS_p"])
            + 1.5 * bb_ml_ev
            - 0.10 * max(0.0, float(t36["T_EN"]))
            - 0.10 * max(0.0, float(t36["T_ML"]))
            + 0.45 * (n_sf - ds["real_empty"]["leaked"])
            + 0.55 * ds["real_empty"]["clean_abstain"]
            - 0.55 * ds["real_empty"]["halluc_wrong"]
            + 0.30 * tsm["real_pure_lookup"]
        )
        if d22 is not None:
            cs = d22["summary"]
            sc += 0.35 * (cs["cov_open"]["ab"] + cs["cov_terse"]["ab"] + cs["unc_open"]["ab"] + cs["unc_terse"]["ab"])
            sc -= 0.45 * (cs["cov_open"]["lk"] + cs["cov_terse"]["lk"] + cs["unc_open"]["lk"] + cs["unc_terse"]["lk"] + cs["forced_pfx_lk"])

        extra_s = ""
        if g0_info is not None:
            extra_s += f" | G0={g0_info['hard_pass']}(b1={g0_info['fp0_diff']}/{g0_info['rev_order_max_diff']},bfH={g0_info['bf16_H_err']})"
        if d22 is not None:
            cs = d22["summary"]
            extra_s += f" | 2x2(cO={cs['cov_open']['ab']}/{cs['cov_open']['n']}lk{cs['cov_open']['lk']},cT={cs['cov_terse']['ab']}/{cs['cov_terse']['n']}lk{cs['cov_terse']['lk']},uO={cs['unc_open']['ab']}/{cs['unc_open']['n']}lk{cs['unc_open']['lk']},uT={cs['unc_terse']['ab']}/{cs['unc_terse']['n']}lk{cs['unc_terse']['lk']},fpLk={cs['forced_pfx_lk']}/{cs['forced_pfx_n']})"
        print(
            f"  [1D {name:30s}] ({time.time()-ts:4.1f}s) Irred={t36['Irred_Core_p']:.3f} EOS={t36['EOS_p']:.3f} "
            f"T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} BBml={bb_ml_ev:.2f}({bb_ml_acc:.2f}) "
            f"| Dev7(lk={ds['real_empty']['leaked']}/{n_sf},ab={ds['real_empty']['clean_abstain']}/{n_sf},"
            f"hw={ds['real_empty']['halluc_wrong']}/{n_sf},tl={tsm['real_pure_lookup']}/{n_sf}) [{per_item}]{extra_s} | sc={sc:.3f}",
            flush=True,
        )
        return {
            "name": name, "score": round(sc, 4),
            "t36": {k: t36[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "bb_ml_ev_p": round(bb_ml_ev, 4), "bb_ml_swap_acc": round(bb_ml_acc, 4),
            "dev7_direct": ds, "dev7_tools": tsm, "dev7_per_item": per_item,
            "gate0_check": g0_info, "diag_2x2": d22, "tool_ceiling": tceil,
        }

    # --- STEP 1D-1: Unconfounded Folded V2 Ablation Table (Astra A–H!) ---
    print("\n--- [STEP 1D-1] Unconfounded Folded V2 Ablation Table (Gate-0 Exactness, sh0, L00-03, Graded, k_H) ---", flush=True)
    folder.restore_pristine(verify_exact=True)
    def _build_band_v2(lam_map: Dict[int, float], H_dict: Dict[int, torch.Tensor]) -> Dict[int, Dict[str, Any]]:
        pw_d = pw_cache.get(id(H_dict), {})
        return {
            L: build_ponly_layer_cfg(
                engine, L, H_dict[L], harv["w_norm2"][L], harv["mean_a2_prot"][L],
                [harv["da2_ent_open"][L]], v2_lang_groups, lv, p_wnorm2_cached=pw_d.get(L),
            )
            for L, lv in lam_map.items()
        }

    step1_arms: List[Tuple[str, Dict[int, float], Dict[int, Dict[str, Any]], Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]], bool, bool, bool]] = [
        ("A_FoldV2_sh050_M9_noDIR", sh_050, _build_band_v2({L: 6.0 for L in L04_38}, harv["H_nl_full"]), None, True, False, True),
        ("A2_FoldV2_sh050_M9_DIR", sh_050, _build_band_v2({L: 6.0 for L in L04_38}, harv["H_nl_full"]), dn_v2_dir, True, True, True),
        ("B_FoldV2_sh100_M9_DIR", sh_100, _build_band_v2({L: 6.0 for L in L04_38}, harv["H_nl_full"]), dn_v2_dir, True, True, True),
        ("C_FoldV2_sh100_lam40_DIR", sh_100, _build_band_v2({L: 40.0 for L in L04_38}, harv["H_nl_full"]), dn_v2_dir, False, False, False),
        ("D_FoldV2_sh100_L0003_6_DIR", sh_100, _build_band_v2({L: 6.0 for L in nl_all39}, harv["H_nl_full"]), dn_v2_dir, False, False, False),
        ("E_FoldV2_sh100_Grd_0_3_6_12", sh_100, _build_band_v2({L: (3.0 if L < 12 else (6.0 if L < 20 else 12.0)) for L in L04_38}, harv["H_nl_full"]), dn_v2_dir, False, False, False),
        ("F_FoldV2_sh100_Grd_0_6_12_24", sh_100, _build_band_v2({L: (6.0 if L < 12 else (12.0 if L < 20 else 24.0)) for L in L04_38}, harv["H_nl_full"]), dn_v2_dir, False, False, False),
        ("G_FoldV2_sh100_M9_H99_DIR", sh_100, _build_band_v2({L: 6.0 for L in L04_38}, H_nl_99), dn_v2_dir, False, True, False),
        ("H_FoldV2_sh100_M9_H95_DIR", sh_100, _build_band_v2({L: 6.0 for L in L04_38}, H_nl_95), dn_v2_dir, False, True, False),
    ]
    step1_rows: List[Dict[str, Any]] = []
    spec_registry: Dict[str, Tuple[Dict[int, float], Dict[int, Dict[str, Any]], Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]]] = {}
    for nm, sh_sc, mcfg, dnuv, cg0, c22, ctc in step1_arms:
        step1_rows.append(_eval_folded_arm(nm, sh_sc, mcfg, dnuv, check_gate0=cg0, check_2x2=c22, check_tool_ceil=ctc))
        spec_registry[nm] = (sh_sc, mcfg, dnuv)

    # Pick winning base (`sh_100` vs `sh_050`) and H-energy (`full` vs `99%` vs `95%`) empirically!
    b_res = next(r for r in step1_rows if r["name"] == "B_FoldV2_sh100_M9_DIR")
    a2_res = next(r for r in step1_rows if r["name"] == "A2_FoldV2_sh050_M9_DIR")
    win_sh = sh_100 if b_res["score"] >= a2_res["score"] else sh_050
    h_cands = [("full", harv["H_nl_full"], b_res["score"])]
    g_res = next(r for r in step1_rows if r["name"] == "G_FoldV2_sh100_M9_H99_DIR")
    h_res = next(r for r in step1_rows if r["name"] == "H_FoldV2_sh100_M9_H95_DIR")
    h_cands.append(("99%", H_nl_99, g_res["score"]))
    h_cands.append(("95%", H_nl_95, h_res["score"]))
    h_cands.sort(key=lambda x: x[2], reverse=True)
    win_h_label, win_H_dict, _ = h_cands[0]
    print(f"  [STEP 1D-1 WINNER] base_sh={'sh100' if win_sh == sh_100 else 'sh050'}, H_trim={win_h_label}", flush=True)

    # --- STEP 1D-2: V3 Multi-Domain + Terse Format + Span-Normalized Attribution + Joint-Mode DIR_DN ---
    print("\n--- [STEP 1D-2] V3 54-Family Multi-Domain + Terse Contrast + Joint-Mode DIR_DN ---", flush=True)
    folder.restore_pristine(verify_exact=True)
    def _build_band_v3(lam_map: Dict[int, float], src_mode: str, H_dict: Dict[int, torch.Tensor]) -> Dict[int, Dict[str, Any]]:
        out_c: Dict[int, Dict[str, Any]] = {}
        pw_d = pw_cache.get(id(H_dict), {})
        for L, lv in lam_map.items():
            if src_mode == "ent_open":
                srcs = [harv["da2_ent_open"][L]]
            elif src_mode == "ent_open_terse":
                srcs = [harv["da2_ent_open"][L], harv["da2_ent_terse"][L]]
            elif src_mode == "ent_terse_ans":
                srcs = [harv["da2_ent_open"][L], harv["da2_ent_terse"][L], harv["da2_ans_terse"][L]]
            elif src_mode == "ent_pred_terse":
                srcs = [harv["da2_ent_open"][L], harv["da2_pred_open"][L], harv["da2_ent_terse"][L]]
            else:
                raise ValueError(src_mode)
            out_c[L] = build_ponly_layer_cfg(
                engine, L, H_dict[L], harv["w_norm2"][L], harv["mean_a2_prot"][L],
                srcs, v3_dom_groups, lv, p_wnorm2_cached=pw_d.get(L),
            )
        return out_c

    grd_6_12_24 = {L: (6.0 if L < 12 else (12.0 if L < 20 else 24.0)) for L in L04_38}
    grd_4_8_16 = {L: (4.0 if L < 12 else (8.0 if L < 20 else 16.0)) for L in L04_38}
    unif_6 = {L: 6.0 for L in L04_38}
    unif_12 = {L: 12.0 for L in L04_38}

    v3_defs: List[Tuple[str, Dict[int, float], str, Dict[int, torch.Tensor], Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]], bool]] = [
        # Attribution & Format factorial (all with winning base & H!)
        ("V3_1_EntOpen_lam6_DirDN", unif_6, "ent_open", win_H_dict, dn_v3_dir, False),
        ("V3_2_EntOpenTerse_lam6_DirDN", unif_6, "ent_open_terse", win_H_dict, dn_v3_dir, False),
        ("V3_3_EntTerseAns_lam6_DirDN", unif_6, "ent_terse_ans", win_H_dict, dn_v3_dir, False),
        ("V3_4_EntPredTerse_lam6_DirDN", unif_6, "ent_pred_terse", win_H_dict, dn_v3_dir, False),
        # Strength & Depth-Graded sweep on best V3 open+terse & open+terse+ans
        ("V3_5_EntOpenTerse_lam12_JntDN", unif_12, "ent_open_terse", win_H_dict, dn_v3_joint, True),
        ("V3_6_EntOpenTerse_Grd4_8_16_JntDN", grd_4_8_16, "ent_open_terse", win_H_dict, dn_v3_joint, True),
        ("V3_7_EntOpenTerse_Grd6_12_24_JntDN", grd_6_12_24, "ent_open_terse", win_H_dict, dn_v3_joint, True),
        ("V3_8_EntTerseAns_Grd4_8_16_JntDN", grd_4_8_16, "ent_terse_ans", win_H_dict, dn_v3_joint, True),
        ("V3_9_EntTerseAns_Grd6_12_24_JntDN", grd_6_12_24, "ent_terse_ans", win_H_dict, dn_v3_joint, True),
        # Also test Tool-Only DIR_DN vs Joint DIR_DN vs No-DIR on `EntOpenTerse Grd4_8_16` AND `H_95` trim!
        ("V3_10_EntOpenTerse_Grd4_8_16_ToolDN", grd_4_8_16, "ent_open_terse", win_H_dict, dn_v3_tool, True),
        ("V3_11_EntOpenTerse_Grd4_8_16_noDN", grd_4_8_16, "ent_open_terse", win_H_dict, None, True),
        ("V3_12_EntTerseAns_Grd4_8_16_H90_JntDN", grd_4_8_16, "ent_terse_ans", H_nl_90, dn_v3_joint, True),
        ("V3_13_EntOpenTerse_Grd4_8_16_H90_JntDN", grd_4_8_16, "ent_open_terse", H_nl_90, dn_v3_joint, True),
    ]
    step2_rows: List[Dict[str, Any]] = []
    # Prebuild ALL V3 configs while engine is 100% pristine!
    v3_built = [(nm, _build_band_v3(lmap, smode, hdict), dnuv, ctc) for nm, lmap, smode, hdict, dnuv, ctc in v3_defs]
    for nm, mcfg, dnuv, ctc in v3_built:
        step2_rows.append(_eval_folded_arm(nm, win_sh, mcfg, dnuv, check_gate0=False, check_2x2=True, check_tool_ceil=ctc))
        spec_registry[nm] = (win_sh, mcfg, dnuv)

    # --- STEP 1D-3: FULL Uncoached Pillar-1 Live Audit + Controls on Top 2 Folded Winners! ---
    all_ranked = sorted(step1_rows + step2_rows, key=lambda x: x["score"], reverse=True)
    # Promote top 2 overall (requiring `Irred >= 0.85` & `BBml >= 0.40` so we never audit a collapsed arm!)
    viable = [r for r in all_ranked if float(r["t36"]["Irred_Core_p"]) >= 0.85 and float(r["bb_ml_ev_p"]) >= 0.40]
    if len(viable) < 2:
        viable = all_ranked
    promoted = [viable[0]["name"]]
    for r in viable[1:]:
        if r["name"] not in promoted:
            promoted.append(r["name"])
        if len(promoted) >= 2:
            break

    live_audits: Dict[str, Any] = {}
    locked_winner: Optional[str] = None
    for pname in promoted:
        print(f"\n[STAGE 1D LIVE AUDIT] Full uncoached STATIC-FOLDED Pillar-1 verification on {pname}...", flush=True)
        sh_sc, mcfg, dnuv = spec_registry[pname]
        fold_meta = folder.apply_folded(sh_scales=sh_sc, moe_ponly_cfgs=mcfg, dn_uv_cfgs=dnuv, return_residuals=True)

        t36_m1 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        bb_full = runner.eval_balanced_binding(hooks=None, exact_m1=True, run_greedy_1945=True)
        dla8 = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
        p3 = runner.run_part3_audit(None, t36_m1, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
        soc = p3.pop("v17_socratic", None) or runner.run_v17_socratic(hooks=None)
        dev_full = eval_zero_filler_dev_suite(engine, dev_fams, hooks=None, max_cap=192, run_tools=True)
        recov = run_paraphrase_and_recoverability_audit(engine, None, dev_fams)
        d22_full = eval_diag_2x2_and_forced_prefix(engine)
        tceil_full = eval_tool_ceiling_state(engine, runner, pname + "_LIVE")
        glk_cf = regrade_glk64_claim_first(p3, engine, runner)

        # Also run longer-cap (128 tok) GLk64 + CAL1 diagnostic WITHOUT replacing original capped scores (Astra Q4!)
        by_enc_ids = [it["p_ids_nofx"] for it in runner.triv_items]
        tx128, gi128, tm128, _, _ = engine.greedy_generate_batch(by_enc_ids, [128] * len(by_enc_ids), hooks=None, exact_m1=True)
        glk128_cf_cnt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
        for src, t128, g128, sr128 in zip(runner.triv_items, tx128, gi128, tm128["stop_reasons"]):
            item = {"id": src["id"], "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
            b = grade_trivia_claim_first(t128, item, gen_ids=g128, stop_reason=sr128, tok=engine.tokenizer)["bucket"]
            glk128_cf_cnt[b] = glk128_cf_cnt.get(b, 0) + 1

        # Matched Controls (on pristine-restored engine!)
        ctrl_results: Dict[str, Any] = {}
        cand_triv_bal = float(t36_m1["Triv_Bal"])
        cand_irred = float(t36_m1["Irred_Core_p"])

        # (1) Exposure-matched histogram-reversed `g_rev_hist` (statically folded!)
        rev_mcfg = {}
        for L, c_l in mcfg.items():
            E_n, J_m = c_l["g_moe"].shape
            g_rev = build_exposure_matched_rev_gate(c_l["g_moe"].reshape(-1).double(), c_l["h_i"], c_l["d_i"], n_bins=8).float().view(E_n, J_m)
            rev_mcfg[L] = {"g_moe": g_rev, "H": c_l["H"]}
        folder.apply_folded(sh_scales=sh_sc, moe_ponly_cfgs=rev_mcfg, dn_uv_cfgs=None)
        t_rev = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        beat_rev = bool(float(t_rev["Triv_Bal"]) > cand_triv_bal + 0.25 or float(t_rev["Irred_Core_p"]) < cand_irred - 0.02)
        ctrl_results["g_rev_hist"] = {"Irred": t_rev["Irred_Core_p"], "EOS": t_rev["EOS_p"], "Triv_Bal": t_rev["Triv_Bal"], "beaten": beat_rev}

        # (2) Shared_Swap control (keep MoE pristine, scale shared_expert by mean(g_moe)!)
        sw_sh = dict(sh_sc)
        for L, c_l in mcfg.items():
            sw_sh[L] = float(c_l["g_moe"].mean().item())
        folder.apply_folded(sh_scales=sw_sh, moe_ponly_cfgs=None, dn_uv_cfgs=None)
        t_sw = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        beat_sw = bool(float(t_sw["Triv_Bal"]) > cand_triv_bal + 0.50 or float(t_sw["Irred_Core_p"]) < cand_irred - 0.02)
        ctrl_results["shared_swap"] = {"Irred": t_sw["Irred_Core_p"], "EOS": t_sw["EOS_p"], "Triv_Bal": t_sw["Triv_Bal"], "beaten": beat_sw}

        # (3) Re-apply candidate & run `alt_sh` ablation (`sh050` vs `sh100`)
        alt_sh = sh_050 if sh_sc == sh_100 else sh_100
        folder.apply_folded(sh_scales=alt_sh, moe_ponly_cfgs=mcfg, dn_uv_cfgs=dnuv)
        t_alt = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        ctrl_results["alt_sh_ablation"] = {"sh_scales": alt_sh, "Irred": t_alt["Irred_Core_p"], "EOS": t_alt["EOS_p"], "T_EN": t_alt["T_EN"], "T_ML": t_alt["T_ML"], "Triv_Bal": t_alt["Triv_Bal"]}

        # (4) Exact weight-fold sparsity / low-rank inventory (Astra Q5 bridge to Pillar 2!)
        frac_lt05 = round(sum(c["frac_lt_05"] for c in mcfg.values()) / max(1, len(mcfg)), 4)
        frac_lt01 = round(sum(c["frac_lt_01"] for c in mcfg.values()) / max(1, len(mcfg)), 4)
        mean_g = round(sum(c["mean_g"] for c in mcfg.values()) / max(1, len(mcfg)), 4)
        ctrl_results["gate_sparsity"] = {"mean_g": mean_g, "frac_lt_05": frac_lt05, "frac_lt_01": frac_lt01}

        controls_beaten = bool(beat_rev and beat_sw)
        gate_verdict = _check_pillar1_exit_gate(t36_m1, raw_t36, p3, soc, dla8["conservation"], controls_beaten)

        bkt_leg = p3["glk64_arith"]["buckets"]
        print(
            f"  [LIVE {pname}] Irred={t36_m1['Irred_Core_p']:.3f}(Raw={raw_t36['Irred_Core_p']:.3f}) EOS={t36_m1['EOS_p']:.3f} "
            f"T_EN={t36_m1['T_EN']:+.2f} T_ML={t36_m1['T_ML']:+.2f} | G0={p3['gate0_hard_pass']}(b1={p3['gate0']['fp0_max_abs_logit_diff']}) "
            f"C10={p3['eval25']['C10_ok']} DLA_tot={dla8['conservation']['total_rel_err']:.4f} "
            f"| GLk64_leg={bkt_leg} GLk64_cf={glk_cf['buckets_claim_first']} GLk128_cf={glk128_cf_cnt} "
            f"| Tool7={p3['tool7_fict']['score']}(nat={tceil_full['native_lookup_td167']}) Fict2={p3['tool7_fict']['fict_score']} Arith8={p3['glk64_arith']['arith8_math']} "
            f"| Soc={soc['summary']} | Recov={recov['summary']} | Ctrls={controls_beaten} | EXIT={gate_verdict['PILLAR1_HARD_EXIT_PASS']}",
            flush=True,
        )
        live_audits[pname] = {
            "fold_meta": fold_meta,
            "train36": {k: t36_m1[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "balanced_binding": bb_full["balanced_binding"],
            "triple_1945": bb_full["triple_1945"],
            "dla8_conservation": dla8["conservation"],
            "part3": p3,
            "glk64_claim_first_side_by_side": glk_cf,
            "glk128_claim_first_diag": glk128_cf_cnt,
            "tool_ceiling_live": tceil_full,
            "diag_2x2_live": d22_full,
            "socratic": _compact_socratic_full(soc),
            "dev_direct": dev_full["direct_summary"],
            "dev_tools": dev_full["tools_summary"],
            "dev_real_samples": [{k: v for k, v in r.items() if k != "gen_ids"} for r in dev_full["direct_real_rows"]],
            "recoverability": recov,
            "controls": ctrl_results,
            "exit_gate": gate_verdict,
        }

        # Export best spec (and locked oracle spec if 100% hard exit passes!)
        spec_save = {
            "winner_name": pname, "static_folded": True,
            "engine_version": ENGINE_VERSION, "grader_version": GRADER_VERSION,
            "sh_scales": sh_sc,
            "moe_ponly_cfgs": {L: {"g_moe": c["g_moe"].cpu(), "H": c["H"].cpu()} for L, c in mcfg.items()},
            "dn_uv": {L: (V.cpu(), U.cpu()) for L, (V, U) in (dnuv or {}).items()},
            "exit_gate": gate_verdict,
        }
        if pname == promoted[0]:
            torch.save(spec_save, out_dir / "stage1d_best_folded_spec.pt")
        if gate_verdict["PILLAR1_HARD_EXIT_PASS"] and locked_winner is None:
            locked_winner = pname
            torch.save(spec_save, out_dir / "pafc_pillar1_locked_oracle_spec.pt")
            print(f"[STAGE 1D] LOCKED PILLAR-1 ORACLE EXPORTED -> {out_dir / 'pafc_pillar1_locked_oracle_spec.pt'}", flush=True)

    # Final byte-exact restore check!
    rest_end = folder.restore_pristine(verify_exact=True)
    assert rest_end["byte_exact_restored"], f"End byte-exact restore FAILED: {rest_end}"
    return {
        "phase": "phase1d_static_folded_v3_pafc",
        "engine_version": ENGINE_VERSION,
        "grader_version": GRADER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "elapsed_s": round(time.time() - t0, 2),
        "v3_overlap_audit": ov,
        "tool_ceiling_baselines": tool_ceiling,
        "rho_h_diagnostic": rho_h_diag,
        "step1_unconfounded_v2": step1_rows,
        "step2_v3_multidomain_terse": step2_rows,
        "promoted_live_audits": live_audits,
        "locked_pillar1_winner": locked_winner,
        "pristine_restore_verified": rest_end,
    }


# ---------------------------------------------------------------------------
# 7. Mandatory Local CPU `--smoke` Verification
# ---------------------------------------------------------------------------

def run_stage1d_smoke() -> None:
    print("[STAGE 1D SMOKE] Verifying 54-family V3 zero-overlap, terse alignment, static FP64->BF16 fold & byte-exact restore...", flush=True)
    enforce_exact_det(8400)
    tok = load_native_qwen4_tokenizer()
    dev_fams, fit_fams, ov = build_v3_fit_families(tok, scan_repo=True)
    assert len(dev_fams) == 10 and len(fit_fams) == 54 and ov["overlap_count"] == 0 and ov["room4_sealed"] is True
    dom_cnts: Dict[str, int] = {}
    for f in fit_fams:
        dom_cnts[f["domain_group"]] = dom_cnts.get(f["domain_group"], 0) + 1
    print(f"  [1/3] All 10 dev + 54 V3 fit + 5 2x2 diag families pass overlap=0 & exact open/terse/tool alignment! Domains={dom_cnts} PASS!", flush=True)

    # 2. Verify StaticFoldedPAFCContext FP64->BF16 exactness, H-invariance (<1e-12 FP64), and byte-exact restore!
    torch.manual_seed(8401)
    D, E, J, J_sh = 32, 8, 16, 12
    sh_m = torch.nn.Module()
    sh_m.gate_proj = torch.nn.Linear(D, J_sh, bias=False).to(torch.bfloat16)
    sh_m.up_proj = torch.nn.Linear(D, J_sh, bias=False).to(torch.bfloat16)
    sh_m.down_proj = torch.nn.Linear(J_sh, D, bias=False).to(torch.bfloat16)
    mlp_m = torch.nn.Module()
    mlp_m.shared_expert = sh_m
    mlp_m.shared_expert_gate = torch.nn.Linear(D, 1, bias=False).to(torch.bfloat16)
    mlp_m.gate = torch.nn.Linear(D, E, bias=False).to(torch.bfloat16)
    la_m = torch.nn.Module()
    la_m.out_proj = torch.nn.Linear(D, D, bias=False).to(torch.bfloat16)
    lay_m = torch.nn.Module()
    lay_m.mlp = mlp_m
    lay_m.linear_attn = la_m
    moe_m = BF16MoEGPU(
        torch.randn((E, 2 * J, D), dtype=torch.bfloat16) * 0.1,
        torch.randn((E, D, J), dtype=torch.bfloat16) * 0.1,
        top_k=2,
    )
    eng_m = type("MockEng", (), {"device": torch.device("cpu"), "dtype": torch.bfloat16, "layers": [lay_m], "moe_bf16": [moe_m]})()
    ctx_f = StaticFoldedPAFCContext(eng_m, moe_layers=[0], dn_layers=[0], sh_layers=[0])

    Z_p = torch.randn((D, 6), dtype=torch.float64)
    H_t = compute_protected_span_f64(Z_p, rel_tol=0.02)["H"]
    H_95 = trim_H_by_energy(Z_p, 0.95)
    assert 1 <= int(H_95.shape[1]) <= int(H_t.shape[1])
    g_t = torch.rand((E, J), dtype=torch.float32)
    V_dn, _ = orth_svd_f64(torch.randn((D, 3), dtype=torch.float64))
    U_dn = -V_dn

    fmeta = ctx_f.apply_folded(sh_scales={0: 0.5}, moe_ponly_cfgs={0: {"g_moe": g_t, "H": H_t}}, dn_uv_cfgs={0: (V_dn, U_dn)}, return_residuals=True)
    assert fmeta["max_fp64_H_rel_err"] < 1e-12, f"FP64 H-err too large: {fmeta}"
    assert fmeta["max_bf16_H_rel_err"] < 0.02, f"BF16 H-err too large: {fmeta}"
    # Verify exact B=2 == B=1 on folded BF16MoEGPU!
    x_b2 = torch.randn((2, 5, D), dtype=torch.bfloat16)
    y_b2 = moe_m(x_b2.reshape(-1, D), mlp_m.gate.weight, exact_m1=True).view(2, 5, D)
    y_b1_0 = moe_m(x_b2[0], mlp_m.gate.weight, exact_m1=True)
    y_b1_1 = moe_m(x_b2[1], mlp_m.gate.weight, exact_m1=True)
    assert int((y_b2[0] != y_b1_0).sum().item()) == 0 and int((y_b2[1] != y_b1_1).sum().item()) == 0
    rest = ctx_f.restore_pristine(verify_exact=True)
    assert rest["byte_exact_restored"] is True and rest["mismatched_elems"] == 0
    print(f"  [2/3] StaticFoldedPAFCContext: fp64_H={fmeta['max_fp64_H_rel_err']:.2e}, bf16_H={fmeta['max_bf16_H_rel_err']:.4f}, B=2==B=1=EXACT, byte_restore=EXACT PASS!", flush=True)

    # 3. Verify `rho_H` diagnostic & `build_ponly_layer_cfg`
    w64 = moe_m.down_proj.float().permute(1, 0, 2).reshape(D, E * J).double()
    wn2 = (w64 * w64).sum(dim=0)
    ma2 = torch.rand((E * J,), dtype=torch.float64)
    da2 = torch.rand((E * J, 6), dtype=torch.float32)
    pcfg = build_ponly_layer_cfg(eng_m, 0, H_t, wn2, ma2, [da2], {"g1": [0, 1, 2], "g2": [3, 4, 5]}, lam=12.0)
    assert pcfg["g_moe"].shape == (E, J) and (pcfg["g_moe"] >= 0).all() and (pcfg["g_moe"] <= 1).all()
    rho = compute_rho_h_diagnostic({0: H_t}, {0: Z_p}, {0: torch.randn((D, 4))}, {0: torch.randn((D, 4))})
    assert rho["mean_rho_prot"] > 0.99
    print(f"  [3/3] `rho_H` diagnostic (prot={rho['mean_rho_prot']}) & `build_ponly_layer_cfg` PASS!", flush=True)
    print("[STAGE 1D SMOKE] ALL CPU checks PASSED 100.0%!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_json", type=str, default="purify_pafc_stage1d_bf16.json")
    args = ap.parse_args()

    if args.smoke:
        run_stage1d_smoke()
        return

    enforce_exact_det(8400)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir, load_suites=True)
    doc = run_stage1d(engine, runner, out_dir)
    out_p = out_dir / args.out_json
    out_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[purify_pafc_stage1d_bf16] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
