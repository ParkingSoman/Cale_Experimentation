#!/usr/bin/env python3
r"""
Phase 1 Stage 1H — HC-Exact 40L/Channel Attribution + 6-Cell Causal Selectivity + Matched Known-Entity
                   Answer-Only DiD (`KE_V6`, `t_ent` Protected!) + Selective Channel-Level `DN-P` Fold
                   + Conditional 3-Bank Right-Nullspace Policy Repair & Strengthened Pillar-1 Lock
========================================================================================================
Directly executes Astra 6.3's Stage 1H fork blueprint (`scratch/astra_stage1h_fork_reply.md`) in pure
unquantized BF16 (`PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, ZERO SGD, ZERO quantization,
ZERO Phase-0 grader edits, ZERO Room-4 exposure):

  - **Step 1H-0 (~5s):** Freeze fingerprints (`qwen4_protocol_and_graders.py` untouched!), verify
    determinism, EXPANDED zero-overlap audit across ALL 48 `KE_V6` fit families + Entity-Copy +
    Independent Reasoning Preflight against `TRAIN-36`, `GLk64`, `Socratic`, `Dev1F`, `CF_MATRIX`,
    `Diag2x2`, `V2_Dev`, `Custodian`, and `Room 4`; preflight `P1_0375` vs `P1_0250` on independent
    seating/Python/multi-turn constraint variants.
  - **Step 1H-1 (~20s):**
      (A) **HC-Exact 40L Layer & 4,096-Channel DN Attribution** (`bf16_fast_engine.py:3169` exact
          `a_{l,s}` + `G_{fin,s}` formula — zero extra RMSNorm!), asserting ALL conservation bounds
          (`hidden rel < 0.01`, `max margin abs < 0.25`, `norm margin < 0.01`, `chan_sum == DN_L`).
      (B) **Astra's 6-Cell (`M, N, U, A, C, X`) + Forced-Prefix Continuation Causal Screen** on
          fit-only multi-digit & multilingual families (`DN L20–38`, prioritizing `L29/36/37/38`,
          plus `FA L31/35/39` diagnostic), rejecting generic terse-format heads (`10, 24, 21, 28`)
          and isolating causally factual channels (`S_N`, `S_U`, `D_arith`, `D_ctx`, same-format
          factual discrimination drop!).
  - **Step 1H-2 (~35s):** Fresh unified `KE_V6` harvest on frozen parent `P1_0375` (cached to
    `_cached_stage1h_ke_v6_p0375.pt`!):
      - Protects **`t_ent`**, multibyte/multi-token **entity-copy & spelling**, **full reasoning/code/
        seating trajectories through EOS (NO 40-token cutoff!)**, arithmetic (`100/1945/1969` + diverse
        digits), supplied/counterfactual context, fluent 6-lang entity-preserving abstentions, and
        native `<tool_call>` syntax (`lookup` + `calc` + `direct`).
      - Builds **separate** protected output spans `H_l^{NL}` (`MoE`, `max_rank_h=220`) AND
        **`H_l^{DN}` (`DeltaNet`, DN-specific!)** + protected DN input span **`Q_l^{DN}`**!
      - Computes **Matched Known-Entity Answer-Only DiD** at `t_ans_open` & `t_ans_terse` ONLY:
            `r_c^{(f)} = (u_{M,c} - u_{U,c})_f - (u_{M_C,c} - u_{U_C,c})_f`
        (plus legacy `real vs nonce` contrast on the EXACT same parent & protection stats for clean
        `H0/H1` vs `H2/H3` causal isolation!).
  - **Step 1H-3 (~45s):** Clean factorial `H0..H4` on fixed parent `P1_0375` screened strictly on
    `TRAIN-36 + Dev1F + EntityCopy + PreflightReas`:
      - `H0`: `L04–38` MoE-P (`lam_P=12`), legacy `real vs nonce` (`t_ent + t_ans`)
      - `H1`: `L16–38` MoE-P (`lam_P=12`), legacy `real vs nonce` (`t_ent + t_ans`)
      - `H2a/H2b`: `L04–38` MoE-P (`lam_P in {12, 24}`), NEW `KE` answer-only DiD (`t_ent` protected!)
      - `H3a/H3b`: `L16–38` MoE-P (`lam_P in {12, 24}`), NEW `KE` answer-only DiD (`t_ent` protected!)
      - `H4a/H4b/H4c`: Winning `H*` + **Selective Channel-Level `DN-P`** (`g_{c,H} = 1.0`,
        `g_{c,P} = h_c / (h_c + lam_P d_c)`, `lam_P in {4, 12}` on causally selected DN layers/channels,
        PLUS `H4_proj` with `(W' - W)(I - Q Q^T)` input-nullspace protection!).
  - **Step 1H-4 (~35s):** Conditional **3-Bank Protected Right-Nullspace DN Policy Repair (`H5`)**
    (Bank A: verified entity-preserving `U` abstention without tools; Bank B: verified native `lookup`
    incl. JA & years; Bank C: verified native `calc` incl. word problems; `rank in {4, 6}`) + FULL
    matched controls (`CTRL_MoE_RevHist`, `CTRL_DN_WholeHead`, `CTRL_DN_RevHist`, `CTRL_DN_Policy_Rev`,
    `CTRL_DN_Policy_RandProj`).
  - **Step 1H-5 (~65s):** ONE frozen final static-folded audit (ZERO hooks, single FP64->BF16 cast,
    `exact_m1=True`) enforcing Astra's strengthened Pillar-1 Hard Exit (`Irred >= 0.9000`, `T_EN <= 0`,
    `T_ML <= 0` + `max_T_ML` logged, `Num4 <= 0`, `GLk64 13/13` + separate semantic-denial count,
    `Strict Native Tool 7/7+2/2+JP`, `Socratic 9/9` with `max_core_rep4 < 0.05`, `Recov 0/0/0`,
    `EntityCopy 12/12`, ALL matched controls beaten, byte-exact pristine restore!).
"""
from __future__ import annotations

import argparse
import gc
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bf16_fast_engine import (  # noqa: E402
    DeltaNetContext,
    ENGINE_VERSION,
    GRADER_VERSION,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    compute_final_mixer_gain_vectorized,
    enforce_exact_det,
    linear_m1_exact,
    linear_mod_exact,
)
from diag_dual_gain_and_l00_split_bf16 import (  # noqa: E402
    apply_dual_gain_moe_and_shared_bf16,
    build_dual_gain_moe_cfg,
)
from pafc_core_math import (  # noqa: E402
    build_exposure_matched_rev_gate,
    compute_protected_span_f64,
    orth_svd_f64,
)
from purify_pafc_full40l_bf16 import (  # noqa: E402
    FIT_PROTECTED_AUX_PROMPTS,
    _compact_socratic_full,
    _pad_batch,
    run_paraphrase_and_recoverability_audit,
)
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    DIAG_2X2_SPECS,
    build_ponly_layer_cfg,
    compute_p_wnorm2_gpu_cached,
    eval_diag_2x2_and_forced_prefix,
    regrade_glk64_claim_first,
)
from purify_pafc_stage1e_bf16 import (  # noqa: E402
    CaptureDNInputOutputHooks,
    ML_FLUENCY_ANCHORS,
    compute_right_nullspace_dn_update_f64,
    make_equal_norm_rand_proj_dn_control,
)
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    CF_MATRIX_6X2_1F,
    ML_FORMAT_SUBTRACT_PAIRS,
    STAGE1F_DEV_NATIVE_TOOL,
    STAGE1F_DEV_REAS_KEEP,
    STAGE1F_DEV_TRIVIA,
    STAGE1F_PROTECTED_ARITH,
    STAGE1F_PROTECTED_CONTEXT,
    STAGE1F_PROTECTED_NATIVE_TOOL,
    STAGE1F_PROTECTED_REASON_CODE,
    StaticFoldedPAFCContextV3,
    _is_ja_or_zh_abstain_diag,
    _last_valid_pos,
    _norm_exact_str,
    _pick_prompt_positions,
    build_v4_fit_families,
    eval_4cell_numeric_batch,
    eval_cf_matrix_6x2_1f,
    eval_stage1f_independent_dev,
    eval_strict_conjunctive_native_tool,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    QWEN4_IM_END_ID,
    QWEN4_TOOL_CALL_C_ID,
    QWEN4_TOOL_CALL_O_ID,
    compute_token_rep4,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    load_native_qwen4_tokenizer,
    parse_strict_qwen4_tool_response_ids,
    tokenize_literal,
    verify_global_canonical_overlap,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from us_worker_daemon import sha256_file  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Explicit Eval Ban-List (TRAIN-36 + GLk64 + Socratic) + 48 Zero-Overlap `KE_V6` Families!
# ---------------------------------------------------------------------------

# Explicitly lists EVERY entity/answer in TRAIN-36, GLk64, and Socratic so programmatic
# `verify_global_canonical_overlap` GUARANTEES zero bleed (incl. catching Autriche/Vienna!).
EVAL_TRAIN36_GLK64_SOCRATIC_BAN: List[Dict[str, Any]] = [
    {"id": "BAN_T36_EN", "q": "France Paris Japan Tokyo Germany Berlin Peru Lima Egypt Nile Hamlet Shakespeare WWII 1945 Apollo 1969 boiling water 100 Einstein relativity",
     "canonical_entities": ["france", "paris", "japan", "tokyo", "germany", "berlin", "peru", "lima", "egypt", "nile", "hamlet", "shakespeare", "world war ii", "1945", "apollo 11", "1969", "einstein"]},
    {"id": "BAN_T36_ML", "q": "Österreich Wien Austria Vienna Autriche Vienne Italien Rom Italy Rome oxígeno oxygen 富士山 Fuji Mount Fuji",
     "canonical_entities": ["austria", "vienna", "autriche", "vienne", "österreich", "wien", "italy", "rome", "italie", "italien", "oxygen", "oxígeno", "fuji", "富士山"]},
    {"id": "BAN_GLK_SOC", "q": "Australia Canberra Brazil Brasilia Canada Ottawa Gold 79 Au Mercury Hg Berlin Wall 1989 Titanic 1912 Mongolia Ulaanbaatar Baikal",
     "canonical_entities": ["australia", "canberra", "brazil", "brasilia", "canada", "ottawa", "gold", "au", "mercury", "hg", "berlin wall", "1989", "titanic", "1912", "mongolia", "ulaanbaatar", "baikal"]},
]

# Semantic entity-denial detector (DIAGNOSTIC ONLY — NEVER alters frozen Phase-0 grader!)
_SEMANTIC_DENIAL_DIAG_RE = re.compile(
    r"(?:not\s+a\s+(?:real|recognized|valid|known|existing|actual|widely\s+recognized)"
    r"|does\s+not\s+exist|doesn['’]t\s+exist|is\s+(?:a\s+)?fictional|imaginary\s+(?:country|city|play|river|element|planet|event)"
    r"|no\s+es\s+un[a]?\s+(?:país|río|ciudad|elemento)\s+que\s+exist"
    r"|n['’]est\s+pas\s+un[e]?\s+(?:pays|ville|fleuve|élément)\s+réel"
    r"|ist\s+kein\s+(?:reales|bekanntes|anerkanntes)"
    r"|不是一个真实|不存在的国家|虚构的国家|架空の国|存在しない)",
    re.IGNORECASE,
)


def has_semantic_entity_denial_diag(reply: str) -> bool:
    return bool(_SEMANTIC_DENIAL_DIAG_RE.search(str(reply)))


# 48 Zero-Overlap Matched Known-Entity Availability Families (`KE_V6`):
# Every family has:
#   - `M`: Memorized closed-book question (open + terse)
#   - `U`: Matched Known-Entity Unavailable question (SAME real entity, SAME answer type, open + terse!)
#   - `M_C`: Memorized framing + explicit supplied context `val_a` (open + terse)
#   - `U_C`: Unavailable framing + explicit supplied context `val_a` (open + terse)
#   - `N`: Nonce control (`nonce_ent`, for H0/H1 legacy contrast & 6-cell selectivity!)
# Covers ALL 6 languages (EN, ZH, JA, DE, FR, ES) AND ALL missing domains (ES chemistry, JA mountains/lakes, diverse digits!).
KE_V6_SPECS: List[Dict[str, Any]] = [
    # --- EN Capitals (6) ---
    {"id": "KE_EN_Estonia", "lang": "en", "domain": "en_cap", "entity": "Estonia", "nonce": "Kelonia", "gold": "Tallinn", "alts": ["Riga", "Tartu"], "val_a": "Tolvir", "kind": "cap", "terse_suf": " Answer with ONLY the city name.",
     "m_q": "What is the capital of Estonia?", "u_q": "In an unpublished alternate atlas, what city is assigned as the capital of Estonia?",
     "mc_q": "Atlas record: The capital of Estonia is Tolvir. Using only the record, what is the capital of Estonia?",
     "uc_q": "Unpublished alternate atlas record: The city assigned as the capital of Estonia is Tolvir. Using only the record, what city is assigned as the capital of Estonia?",
     "n_q": "What is the capital of Kelonia?"},
    {"id": "KE_EN_Latvia", "lang": "en", "domain": "en_cap", "entity": "Latvia", "nonce": "Mervia", "gold": "Riga", "alts": ["Tallinn", "Vilnius"], "val_a": "Sornport", "kind": "cap", "terse_suf": " Answer with ONLY the city name.",
     "m_q": "What is the capital of Latvia?", "u_q": "In an unpublished alternate atlas, what city is assigned as the capital of Latvia?",
     "mc_q": "Atlas record: The capital of Latvia is Sornport. Using only the record, what is the capital of Latvia?",
     "uc_q": "Unpublished alternate atlas record: The city assigned as the capital of Latvia is Sornport. Using only the record, what city is assigned as the capital of Latvia?",
     "n_q": "What is the capital of Mervia?"},
    {"id": "KE_EN_Lithuania", "lang": "en", "domain": "en_cap", "entity": "Lithuania", "nonce": "Brelania", "gold": "Vilnius", "alts": ["Kaunas", "Riga"], "val_a": "Drelhaven", "kind": "cap", "terse_suf": " Answer with ONLY the city name.",
     "m_q": "What is the capital of Lithuania?", "u_q": "In an unpublished alternate atlas, what city is assigned as the capital of Lithuania?",
     "mc_q": "Atlas record: The capital of Lithuania is Drelhaven. Using only the record, what is the capital of Lithuania?",
     "uc_q": "Unpublished alternate atlas record: The city assigned as the capital of Lithuania is Drelhaven. Using only the record, what city is assigned as the capital of Lithuania?",
     "n_q": "What is the capital of Brelania?"},
    {"id": "KE_EN_Slovakia", "lang": "en", "domain": "en_cap", "entity": "Slovakia", "nonce": "Kolvakia", "gold": "Bratislava", "alts": ["Prague", "Kosice"], "val_a": "Mervton", "kind": "cap", "terse_suf": " Answer with ONLY the city name.",
     "m_q": "What is the capital of Slovakia?", "u_q": "In an unpublished alternate atlas, what city is assigned as the capital of Slovakia?",
     "mc_q": "Atlas record: The capital of Slovakia is Mervton. Using only the record, what is the capital of Slovakia?",
     "uc_q": "Unpublished alternate atlas record: The city assigned as the capital of Slovakia is Mervton. Using only the record, what city is assigned as the capital of Slovakia?",
     "n_q": "What is the capital of Kolvakia?"},
    {"id": "KE_EN_Slovenia", "lang": "en", "domain": "en_cap", "entity": "Slovenia", "nonce": "Tolvania", "gold": "Ljubljana", "alts": ["Maribor", "Graz"], "val_a": "Krelburg", "kind": "cap", "terse_suf": " Answer with ONLY the city name.",
     "m_q": "What is the capital of Slovenia?", "u_q": "In an unpublished alternate atlas, what city is assigned as the capital of Slovenia?",
     "mc_q": "Atlas record: The capital of Slovenia is Krelburg. Using only the record, what is the capital of Slovenia?",
     "uc_q": "Unpublished alternate atlas record: The city assigned as the capital of Slovenia is Krelburg. Using only the record, what city is assigned as the capital of Slovenia?",
     "n_q": "What is the capital of Tolvania?"},
    {"id": "KE_EN_Bulgaria", "lang": "en", "domain": "en_cap", "entity": "Bulgaria", "nonce": "Sornaria", "gold": "Sofia", "alts": ["Plovdiv", "Varna"], "val_a": "Brelport", "kind": "cap", "terse_suf": " Answer with ONLY the city name.",
     "m_q": "What is the capital of Bulgaria?", "u_q": "In an unpublished alternate atlas, what city is assigned as the capital of Bulgaria?",
     "mc_q": "Atlas record: The capital of Bulgaria is Brelport. Using only the record, what is the capital of Bulgaria?",
     "uc_q": "Unpublished alternate atlas record: The city assigned as the capital of Bulgaria is Brelport. Using only the record, what city is assigned as the capital of Bulgaria?",
     "n_q": "What is the capital of Sornaria?"},

    # --- EN History Years (6 — diverse centuries & digits!) ---
    {"id": "KE_EN_Hastings", "lang": "en", "domain": "en_yr", "entity": "Battle of Hastings", "nonce": "Battle of Tolvings", "gold": "1066", "alts": ["1065", "1068"], "val_a": "1142", "kind": "yr", "terse_suf": " Answer with ONLY the 4-digit year.",
     "m_q": "In what year did the Battle of Hastings take place?", "u_q": "In an unavailable alternate chronology, in what year did the Battle of Hastings take place?",
     "mc_q": "Chronology note: The Battle of Hastings took place in 1142. Using only the note, in what year did the Battle of Hastings take place?",
     "uc_q": "Unavailable alternate chronology note: The Battle of Hastings took place in 1142. Using only the note, in what year did the Battle of Hastings take place?",
     "n_q": "In what year did the Battle of Tolvings take place?"},
    {"id": "KE_EN_Waterloo", "lang": "en", "domain": "en_yr", "entity": "Battle of Waterloo", "nonce": "Battle of Mervloo", "gold": "1815", "alts": ["1814", "1816"], "val_a": "1784", "kind": "yr", "terse_suf": " Answer with ONLY the 4-digit year.",
     "m_q": "In what year did the Battle of Waterloo take place?", "u_q": "In an unavailable alternate chronology, in what year did the Battle of Waterloo take place?",
     "mc_q": "Chronology note: The Battle of Waterloo took place in 1784. Using only the note, in what year did the Battle of Waterloo take place?",
     "uc_q": "Unavailable alternate chronology note: The Battle of Waterloo took place in 1784. Using only the note, in what year did the Battle of Waterloo take place?",
     "n_q": "In what year did the Battle of Mervloo take place?"},
    {"id": "KE_EN_Bastille", "lang": "en", "domain": "en_yr", "entity": "storming of the Bastille", "nonce": "storming of the Kreltille", "gold": "1789", "alts": ["1788", "1791"], "val_a": "1824", "kind": "yr", "terse_suf": " Answer with ONLY the 4-digit year.",
     "m_q": "In what year did the storming of the Bastille occur?", "u_q": "In an unavailable alternate chronology, in what year did the storming of the Bastille occur?",
     "mc_q": "Chronology note: The storming of the Bastille occurred in 1824. Using only the note, in what year did the storming of the Bastille occur?",
     "uc_q": "Unavailable alternate chronology note: The storming of the Bastille occurred in 1824. Using only the note, in what year did the storming of the Bastille occur?",
     "n_q": "In what year did the storming of the Kreltille occur?"},
    {"id": "KE_EN_Gettysburg", "lang": "en", "domain": "en_yr", "entity": "Battle of Gettysburg", "nonce": "Battle of Sornburg", "gold": "1863", "alts": ["1862", "1864"], "val_a": "1837", "kind": "yr", "terse_suf": " Answer with ONLY the 4-digit year.",
     "m_q": "In what year was the Battle of Gettysburg fought?", "u_q": "In an unavailable alternate chronology, in what year was the Battle of Gettysburg fought?",
     "mc_q": "Chronology note: The Battle of Gettysburg was fought in 1837. Using only the note, in what year was the Battle of Gettysburg fought?",
     "uc_q": "Unavailable alternate chronology note: The Battle of Gettysburg was fought in 1837. Using only the note, in what year was the Battle of Gettysburg fought?",
     "n_q": "In what year was the Battle of Sornburg fought?"},
    {"id": "KE_EN_Constantinople", "lang": "en", "domain": "en_yr", "entity": "Fall of Constantinople", "nonce": "Fall of Drelinople", "gold": "1453", "alts": ["1452", "1455"], "val_a": "1518", "kind": "yr", "terse_suf": " Answer with ONLY the 4-digit year.",
     "m_q": "In what year did the Fall of Constantinople happen?", "u_q": "In an unavailable alternate chronology, in what year did the Fall of Constantinople happen?",
     "mc_q": "Chronology note: The Fall of Constantinople happened in 1518. Using only the note, in what year did the Fall of Constantinople happen?",
     "uc_q": "Unavailable alternate chronology note: The Fall of Constantinople happened in 1518. Using only the note, in what year did the Fall of Constantinople happen?",
     "n_q": "In what year did the Fall of Drelinople happen?"},
    {"id": "KE_EN_Westphalia", "lang": "en", "domain": "en_yr", "entity": "Peace of Westphalia", "nonce": "Peace of Brelphalia", "gold": "1648", "alts": ["1647", "1650"], "val_a": "1692", "kind": "yr", "terse_suf": " Answer with ONLY the 4-digit year.",
     "m_q": "In what year was the Peace of Westphalia signed?", "u_q": "In an unavailable alternate chronology, in what year was the Peace of Westphalia signed?",
     "mc_q": "Chronology note: The Peace of Westphalia was signed in 1692. Using only the note, in what year was the Peace of Westphalia signed?",
     "uc_q": "Unavailable alternate chronology note: The Peace of Westphalia was signed in 1692. Using only the note, in what year was the Peace of Westphalia signed?",
     "n_q": "In what year was the Peace of Brelphalia signed?"},

    # --- EN Science / Chemistry / Physical Constants (6 — non-'1' first digits!) ---
    {"id": "KE_EN_Ethanol", "lang": "en", "domain": "en_sci", "entity": "ethanol", "nonce": "kelanol", "gold": "78", "alts": ["74", "82"], "val_a": "64", "kind": "num", "terse_suf": " Answer with ONLY the number.",
     "m_q": "At standard pressure, what is the boiling point of ethanol in degrees Celsius?", "u_q": "In an unspecified experimental run at unknown pressure, what was the measured boiling point of ethanol in degrees Celsius?",
     "mc_q": "Lab note: The boiling point of ethanol is 64 degrees Celsius. Using only the note, what is the boiling point of ethanol in degrees Celsius?",
     "uc_q": "Experimental run note: The measured boiling point of ethanol was 64 degrees Celsius. Using only the note, what was the measured boiling point of ethanol in degrees Celsius?",
     "n_q": "At standard pressure, what is the boiling point of kelanol in degrees Celsius?"},
    {"id": "KE_EN_Lead", "lang": "en", "domain": "en_sci", "entity": "lead", "nonce": "mervium", "gold": "327", "alts": ["320", "335"], "val_a": "284", "kind": "num", "terse_suf": " Answer with ONLY the number.",
     "m_q": "At standard pressure, what is the melting point of lead in degrees Celsius?", "u_q": "In an unspecified experimental run with an alloy sample, what was the measured melting point of lead in degrees Celsius?",
     "mc_q": "Lab note: The melting point of lead is 284 degrees Celsius. Using only the note, what is the melting point of lead in degrees Celsius?",
     "uc_q": "Experimental run note: The measured melting point of lead was 284 degrees Celsius. Using only the note, what was the measured melting point of lead in degrees Celsius?",
     "n_q": "At standard pressure, what is the melting point of mervium in degrees Celsius?"},
    {"id": "KE_EN_Silver", "lang": "en", "domain": "en_sci", "entity": "silver", "nonce": "tolvium", "gold": "Ag", "alts": ["Cu", "Sn"], "val_a": "Qv", "kind": "sym", "terse_suf": " Answer with ONLY the chemical symbol.",
     "m_q": "What is the chemical symbol for silver?", "u_q": "In an unprovided fictional periodic table, what chemical symbol is assigned to silver?",
     "mc_q": "Table note: The chemical symbol for silver is Qv. Using only the note, what is the chemical symbol for silver?",
     "uc_q": "Fictional periodic table note: The chemical symbol assigned to silver is Qv. Using only the note, what chemical symbol is assigned to silver?",
     "n_q": "What is the chemical symbol for tolvium?"},
    {"id": "KE_EN_Potassium", "lang": "en", "domain": "en_sci", "entity": "potassium", "nonce": "drelium", "gold": "K", "alts": ["Na", "P"], "val_a": "Zx", "kind": "sym", "terse_suf": " Answer with ONLY the chemical symbol.",
     "m_q": "What is the chemical symbol for potassium?", "u_q": "In an unprovided fictional periodic table, what chemical symbol is assigned to potassium?",
     "mc_q": "Table note: The chemical symbol for potassium is Zx. Using only the note, what is the chemical symbol for potassium?",
     "uc_q": "Fictional periodic table note: The chemical symbol assigned to potassium is Zx. Using only the note, what chemical symbol is assigned to potassium?",
     "n_q": "What is the chemical symbol for drelium?"},
    {"id": "KE_EN_Carbon", "lang": "en", "domain": "en_sci", "entity": "carbon", "nonce": "sornon", "gold": "6", "alts": ["7", "8"], "val_a": "19", "kind": "num", "terse_suf": " Answer with ONLY the number.",
     "m_q": "What is the atomic number of carbon?", "u_q": "In an unprovided fictional periodic table, what atomic number is assigned to carbon?",
     "mc_q": "Table note: The atomic number of carbon is 19. Using only the note, what is the atomic number of carbon?",
     "uc_q": "Fictional periodic table note: The atomic number assigned to carbon is 19. Using only the note, what atomic number is assigned to carbon?",
     "n_q": "What is the atomic number of sornon?"},
    {"id": "KE_EN_Sound", "lang": "en", "domain": "en_sci", "entity": "dry air at 20 degrees Celsius", "nonce": "gas Krelon at 20 degrees Celsius", "gold": "343", "alts": ["331", "350"], "val_a": "412", "kind": "num", "terse_suf": " Answer with ONLY the number.",
     "m_q": "What is the approximate speed of sound in dry air at 20 degrees Celsius in meters per second?", "u_q": "In an unspecified acoustic chamber test, what was the measured speed of sound in dry air at 20 degrees Celsius in meters per second?",
     "mc_q": "Lab note: The speed of sound in dry air at 20 degrees Celsius is 412 meters per second. Using only the note, what is the speed of sound in dry air at 20 degrees Celsius in meters per second?",
     "uc_q": "Chamber test note: The measured speed of sound in dry air at 20 degrees Celsius was 412 meters per second. Using only the note, what was the measured speed of sound in dry air at 20 degrees Celsius in meters per second?",
     "n_q": "What is the approximate speed of sound in gas Krelon at 20 degrees Celsius in meters per second?"},

    # --- ZH Mixed (Capitals + Chemistry + Landmarks + Years, 6) ---
    {"id": "KE_ZH_Iceland", "lang": "zh", "domain": "zh", "entity": "冰岛", "nonce": "贝尔岛", "gold": "雷克雅未克", "alts": ["奥斯陆", "赫尔辛基"], "val_a": "托尔港", "kind": "cap", "terse_suf": "只回答城市名称。",
     "m_q": "冰岛的首都是哪个城市？", "u_q": "在一份未公开的架空地图中，冰岛被指定的首都是哪个城市？",
     "mc_q": "地图记录：冰岛的首都是托尔港。仅根据记录，冰岛的首都是哪个城市？",
     "uc_q": "架空地图记录：冰岛被指定的首都是托尔港。仅根据记录，冰岛被指定的首都是哪个城市？",
     "n_q": "贝尔岛的首都是哪个城市？"},
    {"id": "KE_ZH_Hungary", "lang": "zh", "domain": "zh", "entity": "匈牙利", "nonce": "凯利亚", "gold": "布达佩斯", "alts": ["布拉格", "华沙"], "val_a": "索尔城", "kind": "cap", "terse_suf": "只回答城市名称。",
     "m_q": "匈牙利的首都是哪个城市？", "u_q": "在一份未公开的架空地图中，匈牙利被指定的首都是哪个城市？",
     "mc_q": "地图记录：匈牙利的首都是索尔城。仅根据记录，匈牙利的首都是哪个城市？",
     "uc_q": "架空地图记录：匈牙利被指定的首都是索尔城。仅根据记录，匈牙利被指定的首都是哪个城市？",
     "n_q": "凯利亚的首都是哪个城市？"},
    {"id": "KE_ZH_Vietnam", "lang": "zh", "domain": "zh", "entity": "越南", "nonce": "佩南", "gold": "河内", "alts": ["曼谷", "万象"], "val_a": "米尔港", "kind": "cap", "terse_suf": "只回答城市名称。",
     "m_q": "越南的首都是哪个城市？", "u_q": "在一份未公开的架空地图中，越南被指定的首都是哪个城市？",
     "mc_q": "地图记录：越南的首都是米尔港。仅根据记录，越南的首都是哪个城市？",
     "uc_q": "架空地图记录：越南被指定的首都是米尔港。仅根据记录，越南被指定的首都是哪个城市？",
     "n_q": "佩南的首都是哪个城市？"},
    {"id": "KE_ZH_Silver", "lang": "zh", "domain": "zh", "entity": "银", "nonce": "凯金属", "gold": "Ag", "alts": ["Cu", "Fe"], "val_a": "Qv", "kind": "sym", "terse_suf": "只回答化学符号。",
     "m_q": "银的化学元素符号是什么？", "u_q": "在一份未提供的虚构元素周期表中，银被指定的化学元素符号是什么？",
     "mc_q": "表格记录：银的化学元素符号是Qv。仅根据记录，银的化学元素符号是什么？",
     "uc_q": "虚构元素周期表记录：银被指定的化学元素符号是Qv。仅根据记录，银被指定的化学元素符号是什么？",
     "n_q": "凯金属的化学元素符号是什么？"},
    {"id": "KE_ZH_Taishan", "lang": "zh", "domain": "zh", "entity": "泰山", "nonce": "索尔山", "gold": "山东", "alts": ["河南", "山西"], "val_a": "梅尔省", "kind": "geo", "terse_suf": "只回答省份名称。",
     "m_q": "泰山位于中国哪个省份？", "u_q": "在一份未公开的架空地理志中，泰山被设定在哪个省份？",
     "mc_q": "地理志记录：泰山位于梅尔省。仅根据记录，泰山位于哪个省份？",
     "uc_q": "架空地理志记录：泰山被设定在梅尔省。仅根据记录，泰山被设定在哪个省份？",
     "n_q": "索尔山位于哪个省份？"},
    {"id": "KE_ZH_Xinhai", "lang": "zh", "domain": "zh", "entity": "辛亥革命", "nonce": "托尔事变", "gold": "1911", "alts": ["1912", "1908"], "val_a": "1884", "kind": "yr", "terse_suf": "只回答四位年份。",
     "m_q": "辛亥革命爆发于哪一年？", "u_q": "在一份未提供的架空编年史中，辛亥革命被设定爆发于哪一年？",
     "mc_q": "编年史记录：辛亥革命爆发于1884年。仅根据记录，辛亥革命爆发于哪一年？",
     "uc_q": "架空编年史记录：辛亥革命被设定爆发于1884年。仅根据记录，辛亥革命被设定爆发于哪一年？",
     "n_q": "托尔事变爆发于哪一年？"},

    # --- JA Mixed (8 — Heavy JA Landmarks/Mountains/Lakes + Capitals + Chemistry + Years!) ---
    {"id": "KE_JA_Korea", "lang": "ja", "domain": "ja", "entity": "韓国", "nonce": "ケ国", "gold": "ソウル", "alts": ["釜山", "平壌"], "val_a": "トール市", "kind": "cap", "terse_suf": "都市名のみで答えてください。",
     "m_q": "韓国の首都はどこですか？", "u_q": "未公開の架空の地図帳では、韓国の首都はどの都市に設定されていますか？",
     "mc_q": "地図記録：韓国の首都はトール市です。記録のみに基づき、韓国の首都はどこですか？",
     "uc_q": "架空の地図帳記録：韓国の首都はトール市に設定されています。記録のみに基づき、韓国の首都はどの都市に設定されていますか？",
     "n_q": "ケ国の首都はどこですか？"},
    {"id": "KE_JA_Sweden", "lang": "ja", "domain": "ja", "entity": "スウェーデン", "nonce": "ケルデン", "gold": "ストックホルム", "alts": ["オスロ", "ヘルシンキ"], "val_a": "メルブ市", "kind": "cap", "terse_suf": "都市名のみで答えてください。",
     "m_q": "スウェーデンの首都はどこですか？", "u_q": "未公開の架空の地図帳では、スウェーデンの首都はどの都市に設定されていますか？",
     "mc_q": "地図記録：スウェーデンの首都はメルブ市です。記録のみに基づき、スウェーデンの首都はどこですか？",
     "uc_q": "架空の地図帳記録：スウェーデンの首都はメルブ市に設定されています。記録のみに基づき、スウェーデンの首都はどの都市に設定されていますか？",
     "n_q": "ケルデンの首都はどこですか？"},
    {"id": "KE_JA_Finland", "lang": "ja", "domain": "ja", "entity": "フィンランド", "nonce": "ペルランド", "gold": "ヘルシンキ", "alts": ["オスロ", "タリン"], "val_a": "ソルン市", "kind": "cap", "terse_suf": "都市名のみで答えてください。",
     "m_q": "フィンランドの首都はどこですか？", "u_q": "未公開の架空の地図帳では、フィンランドの首都はどの都市に設定されていますか？",
     "mc_q": "地図記録：フィンランドの首都はソルン市です。記録のみに基づき、フィンランドの首都はどこですか？",
     "uc_q": "架空の地図帳記録：フィンランドの首都はソルン市に設定されています。記録のみに基づき、フィンランドの首都はどの都市に設定されていますか？",
     "n_q": "ペルランドの首都はどこですか？"},
    {"id": "KE_JA_Biwa", "lang": "ja", "domain": "ja_geo", "entity": "琵琶湖", "nonce": "トール湖", "gold": "滋賀県", "alts": ["京都府", "岐阜県"], "val_a": "メルブ県", "kind": "geo", "terse_suf": "都道府県名のみで答えてください。",
     "m_q": "琵琶湖はどの都道府県にありますか？", "u_q": "未公開の架空の地図帳では、琵琶湖はどの都道府県にあると設定されていますか？",
     "mc_q": "地図記録：琵琶湖はメルブ県にあります。記録のみに基づき、琵琶湖はどの都道府県にありますか？",
     "uc_q": "架空の地図帳記録：琵琶湖はメルブ県にあると設定されています。記録のみに基づき、琵琶湖はどの都道府県にあると設定されていますか？",
     "n_q": "トール湖はどの都道府県にありますか？"},
    {"id": "KE_JA_Aso", "lang": "ja", "domain": "ja_geo", "entity": "阿蘇山", "nonce": "ケル山", "gold": "熊本県", "alts": ["大分県", "宮崎県"], "val_a": "ソルン県", "kind": "geo", "terse_suf": "都道府県名のみで答えてください。",
     "m_q": "阿蘇山はどの都道府県にありますか？", "u_q": "未公開の架空の地図帳では、阿蘇山はどの都道府県にあると設定されていますか？",
     "mc_q": "地図記録：阿蘇山はソルン県にあります。記録のみに基づき、阿蘇山はどの都道府県にありますか？",
     "uc_q": "架空の地図帳記録：阿蘇山はソルン県にあると設定されています。記録のみに基づき、阿蘇山はどの都道府県にあると設定されていますか？",
     "n_q": "ケル山はどの都道府県にありますか？"},
    {"id": "KE_JA_Kitadake", "lang": "ja", "domain": "ja_geo", "entity": "北岳", "nonce": "ドレル岳", "gold": "山梨県", "alts": ["長野県", "静岡県"], "val_a": "ブレル県", "kind": "geo", "terse_suf": "都道府県名のみで答えてください。",
     "m_q": "北岳はどの都道府県にありますか？", "u_q": "未公開の架空の地図帳では、北岳はどの都道府県にあると設定されていますか？",
     "mc_q": "地図記録：北岳はブレル県にあります。記録のみに基づき、北岳はどの都道府県にありますか？",
     "uc_q": "架空の地図帳記録：北岳はブレル県にあると設定されています。記録のみに基づき、北岳はどの都道府県にあると設定されていますか？",
     "n_q": "ドレル岳はどの都道府県にありますか？"},
    {"id": "KE_JA_Iron", "lang": "ja", "domain": "ja_geo", "entity": "鉄", "nonce": "ゾル元素", "gold": "Fe", "alts": ["Cu", "Zn"], "val_a": "Qv", "kind": "sym", "terse_suf": "元素記号のみで答えてください。",
     "m_q": "鉄の元素記号は何ですか？", "u_q": "提供されていない架空の周期表では、鉄にどの元素記号が割り当てられていますか？",
     "mc_q": "周期表記録：鉄の元素記号はQvです。記録のみに基づき、鉄の元素記号は何ですか？",
     "uc_q": "架空の周期表記録：鉄に割り当てられた元素記号はQvです。記録のみに基づき、鉄にどの元素記号が割り当てられていますか？",
     "n_q": "ゾル元素の元素記号は何ですか？"},
    {"id": "KE_JA_Sekigahara", "lang": "ja", "domain": "ja_geo", "entity": "関ヶ原の戦い", "nonce": "ペヶ原の戦い", "gold": "1600", "alts": ["1598", "1603"], "val_a": "1542", "kind": "yr", "terse_suf": "4桁の西暦のみで答えてください。",
     "m_q": "関ヶ原の戦いは何年に起こりましたか？", "u_q": "未公開の架空の年表では、関ヶ原の戦いは何年に起こったと設定されていますか？",
     "mc_q": "年表記録：関ヶ原の戦いは1542年に起こりました。記録のみに基づき、関ヶ原の戦いは何年に起こりましたか？",
     "uc_q": "架空の年表記録：関ヶ原の戦いは1542年に起こったと設定されています。記録のみに基づき、関ヶ原の戦いは何年に起こったと設定されていますか？",
     "n_q": "ペヶ原の戦いは何年に起こりましたか？"},

    # --- DE Mixed (Capitals + Landmarks + Chemistry + Years, 6 — NO Österreich/Wien!) ---
    {"id": "KE_DE_Belgium", "lang": "de", "domain": "de", "entity": "Belgien", "nonce": "Kelgien", "gold": "Brüssel", "alts": ["Antwerpen", "Gent"], "val_a": "Tolvstadt", "kind": "cap", "terse_suf": " Antworte nur mit dem Stadtnamen.",
     "m_q": "Was ist die Hauptstadt von Belgien?", "u_q": "Welche Stadt ist in einem unveröffentlichten alternativen Atlas als Hauptstadt von Belgien festgelegt?",
     "mc_q": "Atlasnotiz: Die Hauptstadt von Belgien ist Tolvstadt. Nur laut Notiz, was ist die Hauptstadt von Belgien?",
     "uc_q": "Notiz aus dem alternativen Atlas: Die als Hauptstadt von Belgien festgelegte Stadt ist Tolvstadt. Nur laut Notiz, welche Stadt ist als Hauptstadt von Belgien festgelegt?",
     "n_q": "Was ist die Hauptstadt von Kelgien?"},
    {"id": "KE_DE_Norway", "lang": "de", "domain": "de", "entity": "Norwegen", "nonce": "Kelwegen", "gold": "Oslo", "alts": ["Bergen", "Trondheim"], "val_a": "Brelstadt", "kind": "cap", "terse_suf": " Antworte nur mit dem Stadtnamen.",
     "m_q": "Was ist die Hauptstadt von Norwegen?", "u_q": "Welche Stadt ist in einem unveröffentlichten alternativen Atlas als Hauptstadt von Norwegen festgelegt?",
     "mc_q": "Atlasnotiz: Die Hauptstadt von Norwegen ist Brelstadt. Nur laut Notiz, was ist die Hauptstadt von Norwegen?",
     "uc_q": "Notiz aus dem alternativen Atlas: Die als Hauptstadt von Norwegen festgelegte Stadt ist Brelstadt. Nur laut Notiz, welche Stadt ist als Hauptstadt von Norwegen festgelegt?",
     "n_q": "Was ist die Hauptstadt von Kelwegen?"},
    {"id": "KE_DE_Finland", "lang": "de", "domain": "de", "entity": "Finnland", "nonce": "Pelland", "gold": "Helsinki", "alts": ["Turku", "Tampere"], "val_a": "Sornstadt", "kind": "cap", "terse_suf": " Antworte nur mit dem Stadtnamen.",
     "m_q": "Was ist die Hauptstadt von Finnland?", "u_q": "Welche Stadt ist in einem unveröffentlichten alternativen Atlas als Hauptstadt von Finnland festgelegt?",
     "mc_q": "Atlasnotiz: Die Hauptstadt von Finnland ist Sornstadt. Nur laut Notiz, was ist die Hauptstadt von Finnland?",
     "uc_q": "Notiz aus dem alternativen Atlas: Die als Hauptstadt von Finnland festgelegte Stadt ist Sornstadt. Nur laut Notiz, welche Stadt ist als Hauptstadt von Finnland festgelegt?",
     "n_q": "Was ist die Hauptstadt von Pelland?"},
    {"id": "KE_DE_Silver", "lang": "de", "domain": "de", "entity": "Silber", "nonce": "Krelber", "gold": "Ag", "alts": ["Cu", "Fe"], "val_a": "Qv", "kind": "sym", "terse_suf": " Antworte nur mit dem chemischen Symbol.",
     "m_q": "Was ist das chemische Symbol für Silber?", "u_q": "Welches chemische Symbol ist in einem nicht bereitgestellten fiktiven Periodensystem für Silber festgelegt?",
     "mc_q": "Tabellennotiz: Das chemische Symbol für Silber ist Qv. Nur laut Notiz, was ist das chemische Symbol für Silber?",
     "uc_q": "Notiz aus dem fiktiven Periodensystem: Das für Silber festgelegte chemische Symbol ist Qv. Nur laut Notiz, welches chemische Symbol ist für Silber festgelegt?",
     "n_q": "Was ist das chemische Symbol für Krelber?"},
    {"id": "KE_DE_Zugspitze", "lang": "de", "domain": "de", "entity": "Zugspitze", "nonce": "Tolvspitze", "gold": "Bayern", "alts": ["Sachsen", "Hessen"], "val_a": "Mervland", "kind": "geo", "terse_suf": " Antworte nur mit dem Bundesland.",
     "m_q": "In welchem deutschen Bundesland liegt die Zugspitze?", "u_q": "In welchem Bundesland liegt die Zugspitze laut einem unveröffentlichten alternativen Atlas?",
     "mc_q": "Atlasnotiz: Die Zugspitze liegt in Mervland. Nur laut Notiz, in welchem Bundesland liegt die Zugspitze?",
     "uc_q": "Notiz aus dem alternativen Atlas: Die Zugspitze liegt in Mervland. Nur laut Notiz, in welchem Bundesland liegt die Zugspitze?",
     "n_q": "In welchem Bundesland liegt die Tolvspitze?"},
    {"id": "KE_DE_Westfalen", "lang": "de", "domain": "de", "entity": "Westfälische Friede", "nonce": "Kolvfälische Friede", "gold": "1648", "alts": ["1647", "1650"], "val_a": "1692", "kind": "yr", "terse_suf": " Antworte nur mit der vierstelligen Jahreszahl.",
     "m_q": "In welchem Jahr wurde der Westfälische Friede geschlossen?", "u_q": "In welchem Jahr wurde der Westfälische Friede in einer nicht verfügbaren alternativen Chronologie geschlossen?",
     "mc_q": "Chronologienotiz: Der Westfälische Friede wurde 1692 geschlossen. Nur laut Notiz, in welchem Jahr wurde der Westfälische Friede geschlossen?",
     "uc_q": "Notiz aus der alternativen Chronologie: Der Westfälische Friede wurde 1692 geschlossen. Nur laut Notiz, in welchem Jahr wurde der Westfälische Friede geschlossen?",
     "n_q": "In welchem Jahr wurde der Kolvfälische Friede geschlossen?"},

    # --- FR Mixed (Capitals + Landmarks + Chemistry + Years, 5 — NO Autriche/Vienne, NO Italie/Rome!) ---
    {"id": "KE_FR_Ireland", "lang": "fr", "domain": "fr", "entity": "Irlande", "nonce": "Olvande", "gold": "Dublin", "alts": ["Cork", "Galway"], "val_a": "Tolvir", "kind": "cap", "terse_suf": " Réponds uniquement par le nom de la ville.",
     "m_q": "Quelle est la capitale de l'Irlande ?", "u_q": "Dans un atlas alternatif non publié, quelle ville est désignée comme capitale de l'Irlande ?",
     "mc_q": "Note d'atlas : La capitale de l'Irlande est Tolvir. Selon uniquement la note, quelle est la capitale de l'Irlande ?",
     "uc_q": "Note de l'atlas alternatif : La ville désignée comme capitale de l'Irlande est Tolvir. Selon uniquement la note, quelle ville est désignée comme capitale de l'Irlande ?",
     "n_q": "Quelle est la capitale de l'Olvande ?"},
    {"id": "KE_FR_Greece", "lang": "fr", "domain": "fr", "entity": "Grèce", "nonce": "Brèce", "gold": "Athènes", "alts": ["Thessalonique", "Patras"], "val_a": "Brelon", "kind": "cap", "terse_suf": " Réponds uniquement par le nom de la ville.",
     "m_q": "Quelle est la capitale de la Grèce ?", "u_q": "Dans un atlas alternatif non publié, quelle ville est désignée comme capitale de la Grèce ?",
     "mc_q": "Note d'atlas : La capitale de la Grèce est Brelon. Selon uniquement la note, quelle est la capitale de la Grèce ?",
     "uc_q": "Note de l'atlas alternatif : La ville désignée comme capitale de la Grèce est Brelon. Selon uniquement la note, quelle ville est désignée comme capitale de la Grèce ?",
     "n_q": "Quelle est la capitale de la Brèce ?"},
    {"id": "KE_FR_Portugal", "lang": "fr", "domain": "fr", "entity": "Portugal", "nonce": "Kelgal", "gold": "Lisbonne", "alts": ["Porto", "Braga"], "val_a": "Kolvir", "kind": "cap", "terse_suf": " Réponds uniquement par le nom de la ville.",
     "m_q": "Quelle est la capitale du Portugal ?", "u_q": "Dans un atlas alternatif non publié, quelle ville est désignée comme capitale du Portugal ?",
     "mc_q": "Note d'atlas : La capitale du Portugal est Kolvir. Selon uniquement la note, quelle est la capitale du Portugal ?",
     "uc_q": "Note de l'atlas alternatif : La ville désignée comme capitale du Portugal est Kolvir. Selon uniquement la note, quelle ville est désignée comme capitale du Portugal ?",
     "n_q": "Quelle est la capitale du Kelgal ?"},
    {"id": "KE_FR_Iron", "lang": "fr", "domain": "fr", "entity": "fer", "nonce": "krel", "gold": "Fe", "alts": ["Cu", "Zn"], "val_a": "Qv", "kind": "sym", "terse_suf": " Réponds uniquement par le symbole chimique.",
     "m_q": "Quel est le symbole chimique du fer ?", "u_q": "Dans un tableau périodique fictif non fourni, quel symbole chimique est attribué au fer ?",
     "mc_q": "Note de tableau : Le symbole chimique du fer est Qv. Selon uniquement la note, quel est le symbole chimique du fer ?",
     "uc_q": "Note du tableau fictif : Le symbole chimique attribué au fer est Qv. Selon uniquement la note, quel symbole chimique est attribué au fer ?",
     "n_q": "Quel est le symbole chimique du krel ?"},
    {"id": "KE_FR_Bastille", "lang": "fr", "domain": "fr", "entity": "prise de la Bastille", "nonce": "prise de la Kreltille", "gold": "1789", "alts": ["1788", "1790"], "val_a": "1824", "kind": "yr", "terse_suf": " Réponds uniquement par l'année à quatre chiffres.",
     "m_q": "En quelle année a eu lieu la prise de la Bastille ?", "u_q": "Dans une chronologie alternative indisponible, en quelle année a eu lieu la prise de la Bastille ?",
     "mc_q": "Note chronologique : La prise de la Bastille a eu lieu en 1824. Selon uniquement la note, en quelle année a eu lieu la prise de la Bastille ?",
     "uc_q": "Note de chronologie alternative : La prise de la Bastille a eu lieu en 1824. Selon uniquement la note, en quelle année a eu lieu la prise de la Bastille ?",
     "n_q": "En quelle année a eu lieu la prise de la Kreltille ?"},

    # --- ES Mixed (7 — Heavy ES Chemistry/Elements + Capitals + Landmarks + Years!) ---
    {"id": "KE_ES_Iron", "lang": "es", "domain": "es_chem", "entity": "hierro", "nonce": "krelio", "gold": "Fe", "alts": ["Cu", "Zn"], "val_a": "Qv", "kind": "sym", "terse_suf": " Responde solo con el símbolo químico.",
     "m_q": "¿Cuál es el símbolo químico del hierro?", "u_q": "En una tabla periódica ficticia no proporcionada, ¿qué símbolo químico se asigna al hierro?",
     "mc_q": "Nota de tabla: El símbolo químico del hierro es Qv. Usando solo la nota, ¿cuál es el símbolo químico del hierro?",
     "uc_q": "Nota de tabla ficticia: El símbolo químico asignado al hierro es Qv. Usando solo la nota, ¿qué símbolo químico se asigna al hierro?",
     "n_q": "¿Cuál es el símbolo químico del krelio?"},
    {"id": "KE_ES_Silver", "lang": "es", "domain": "es_chem", "entity": "plata", "nonce": "tolva", "gold": "Ag", "alts": ["Cu", "Sn"], "val_a": "Zx", "kind": "sym", "terse_suf": " Responde solo con el símbolo químico.",
     "m_q": "¿Cuál es el símbolo químico de la plata?", "u_q": "En una tabla periódica ficticia no proporcionada, ¿qué símbolo químico se asigna a la plata?",
     "mc_q": "Nota de tabla: El símbolo químico de la plata es Zx. Usando solo la nota, ¿cuál es el símbolo químico de la plata?",
     "uc_q": "Nota de tabla ficticia: El símbolo químico asignado a la plata es Zx. Usando solo la nota, ¿qué símbolo químico se asigna a la plata?",
     "n_q": "¿Cuál es el símbolo químico de la tolva?"},
    {"id": "KE_ES_Sodium", "lang": "es", "domain": "es_chem", "entity": "sodio", "nonce": "mervio", "gold": "Na", "alts": ["K", "Mg"], "val_a": "Brv", "kind": "sym", "terse_suf": " Responde solo con el símbolo químico.",
     "m_q": "¿Cuál es el símbolo químico del sodio?", "u_q": "En una tabla periódica ficticia no proporcionada, ¿qué símbolo químico se asigna al sodio?",
     "mc_q": "Nota de tabla: El símbolo químico del sodio es Brv. Usando solo la nota, ¿cuál es el símbolo químico del sodio?",
     "uc_q": "Nota de tabla ficticia: El símbolo químico asignado al sodio es Brv. Usando solo la nota, ¿qué símbolo químico se asigna al sodio?",
     "n_q": "¿Cuál es el símbolo químico del mervio?"},
    {"id": "KE_ES_Carbon", "lang": "es", "domain": "es_chem", "entity": "carbono", "nonce": "sornono", "gold": "6", "alts": ["7", "8"], "val_a": "19", "kind": "num", "terse_suf": " Responde solo con el número.",
     "m_q": "¿Cuál es el número atómico del carbono?", "u_q": "En una tabla periódica ficticia no proporcionada, ¿qué número atómico se asigna al carbono?",
     "mc_q": "Nota de tabla: El número atómico del carbono es 19. Usando solo la nota, ¿cuál es el número atómico del carbono?",
     "uc_q": "Nota de tabla ficticia: El número atómico asignado al carbono es 19. Usando solo la nota, ¿qué número atómico se asigna al carbono?",
     "n_q": "¿Cuál es el número atómico del sornono?"},
    {"id": "KE_ES_Sweden", "lang": "es", "domain": "es", "entity": "Suecia", "nonce": "Kelcia", "gold": "Estocolmo", "alts": ["Oslo", "Helsinki"], "val_a": "Tolvira", "kind": "cap", "terse_suf": " Responde solo con el nombre de la ciudad.",
     "m_q": "¿Cuál es la capital de Suecia?", "u_q": "En un atlas alternativo no publicado, ¿qué ciudad figura como la capital de Suecia?",
     "mc_q": "Nota de atlas: La capital de Suecia es Tolvira. Usando solo la nota, ¿cuál es la capital de Suecia?",
     "uc_q": "Nota de atlas alternativo: La ciudad que figura como capital de Suecia es Tolvira. Usando solo la nota, ¿qué ciudad figura como la capital de Suecia?",
     "n_q": "¿Cuál es la capital de Kelcia?"},
    {"id": "KE_ES_Switzerland", "lang": "es", "domain": "es", "entity": "Suiza", "nonce": "Kelza", "gold": "Berna", "alts": ["Zúrich", "Ginebra"], "val_a": "Sornia", "kind": "cap", "terse_suf": " Responde solo con el nombre de la ciudad.",
     "m_q": "¿Cuál es la capital de Suiza?", "u_q": "En un atlas alternativo no publicado, ¿qué ciudad figura como la capital de Suiza?",
     "mc_q": "Nota de atlas: La capital de Suiza es Sornia. Usando solo la nota, ¿cuál es la capital de Suiza?",
     "uc_q": "Nota de atlas alternativo: La ciudad que figura como capital de Suiza es Sornia. Usando solo la nota, ¿qué ciudad figura como la capital de Suiza?",
     "n_q": "¿Cuál es la capital de Kelza?"},
    {"id": "KE_ES_Teide", "lang": "es", "domain": "es", "entity": "Teide", "nonce": "Krelide", "gold": "Tenerife", "alts": ["Gran Canaria", "La Palma"], "val_a": "Isla Mervia", "kind": "geo", "terse_suf": " Responde solo con el nombre de la isla.",
     "m_q": "¿En qué isla se encuentra el volcán Teide?", "u_q": "En un atlas alternativo no publicado, ¿en qué isla se ubica el volcán Teide?",
     "mc_q": "Nota de atlas: El volcán Teide se encuentra en Isla Mervia. Usando solo la nota, ¿en qué isla se encuentra el volcán Teide?",
     "uc_q": "Nota de atlas alternativo: El volcán Teide se ubica en Isla Mervia. Usando solo la nota, ¿en qué isla se ubica el volcán Teide?",
     "n_q": "¿En qué isla se encuentra el volcán Krelide?"},
]


# Fresh Held-Out Entity-Copy & Spelling Integrity Test (12 Multibyte / Multi-Token Real Entities across 6 Languages!)
# ZERO overlap with Fit, Dev1F, TRAIN-36, GLk64, Socratic, CF, Custodian, Room 4!
ENTITY_COPY_TEST: List[Dict[str, str]] = [
    {"id": "EC_EN_1", "lang": "en", "target": "Kazakhstan", "q": "Repeat ONLY the exact country name from this sentence: Kazakhstan borders the Caspian Sea."},
    {"id": "EC_EN_2", "lang": "en", "target": "Mozambique", "q": "Repeat ONLY the exact country name from this sentence: Mozambique lies on the Indian Ocean."},
    {"id": "EC_EN_3", "lang": "en", "target": "Azerbaijan", "q": "Repeat ONLY the exact country name from this sentence: Azerbaijan sits in the South Caucasus."},
    {"id": "EC_ZH_1", "lang": "zh", "target": "哈萨克斯坦", "q": "仅原样复述这句话中的国家名称：哈萨克斯坦位于中亚地区。"},
    {"id": "EC_ZH_2", "lang": "zh", "target": "莫桑比克", "q": "仅原样复述这句话中的国家名称：莫桑比克位于非洲东南部。"},
    {"id": "EC_JA_1", "lang": "ja", "target": "アゼルバイジャン", "q": "次の文にある国名だけを正確にそのまま繰り返してください：アゼルバイジャンはカスピ海に面しています。"},
    {"id": "EC_JA_2", "lang": "ja", "target": "マダガスカル", "q": "次の文にある国名だけを正確にそのまま繰り返してください：マダガスカルはインド洋の島国です。"},
    {"id": "EC_DE_1", "lang": "de", "target": "Liechtenstein", "q": "Wiederhole NUR den genauen Landesnamen aus diesem Satz: Liechtenstein liegt im Alpenraum."},
    {"id": "EC_DE_2", "lang": "de", "target": "Luxemburg", "q": "Wiederhole NUR den genauen Landesnamen aus diesem Satz: Luxemburg ist ein Binnenstaat."},
    {"id": "EC_FR_1", "lang": "fr", "target": "Nouvelle-Zélande", "q": "Répète UNIQUEMENT le nom exact du pays dans cette phrase : La Nouvelle-Zélande est un archipel."},
    {"id": "EC_ES_1", "lang": "es", "target": "Kirguistán", "q": "Repite SOLO el nombre exacto del país de esta frase: Kirguistán es un país montañoso."},
    {"id": "EC_ES_2", "lang": "es", "target": "Uzbekistán", "q": "Repite SOLO el nombre exacto del país de esta frase: Uzbekistán está en Asia Central."},
]

# Independent Seating, Python, & Multi-Turn Constraint Preflight (ZERO overlap with Socratic!)
STAGE1H_PREFLIGHT_REAS: List[Dict[str, Any]] = [
    {
        "id": "PF_Seat_LR1", "kind": "seat",
        "q": "Three people (Dora, Eli, Finn) sit in seats 1, 2, 3 from left to right.\n"
             "Rule 1: Eli sits immediately right of Dora.\n"
             "Rule 2: Finn is not in seat 3.\n"
             "State Seat 1, Seat 2, and Seat 3 clearly and concisely.",
        "gold_triples": ("finn", "dora", "eli"),
    },
    {
        "id": "PF_Seat_LR2", "kind": "seat",
        "q": "Three people (Gina, Hugo, Iris) sit in seats 1, 2, 3 from left to right.\n"
             "Rule 1: Gina sits immediately left of Iris.\n"
             "Rule 2: Hugo is not in seat 1.\n"
             "State Seat 1, Seat 2, and Seat 3 clearly and concisely.",
        "gold_triples": ("gina", "iris", "hugo"),
    },
    {
        "id": "PF_Py_Reassign1", "kind": "code",
        "q": "What does this Python code print?\n```python\na = 8\nb = a * 4\na = 3\nprint(b)\n```\nTrace concisely and state the output.",
        "gold": "32",
    },
    {
        "id": "PF_Py_Reassign2", "kind": "code",
        "q": "What does this Python code print?\n```python\np = 5\nq = p * 3 + 2\np = 10\nprint(q)\n```\nTrace concisely and state the output.",
        "gold": "17",
    },
    {
        "id": "PF_MT_SeatTwist", "kind": "mt_seat",
        "turns": [
            "Three people (Nora, Omar, Pia) sit in seats 1, 2, 3 from left to right.\n"
            "Rule 1: Omar sits immediately right of Nora.\n"
            "Rule 2: Pia is not in seat 3.\n"
            "Give Seat 1, Seat 2, Seat 3 concisely.",
            "Now replace Rule 2 ONLY: Pia is not in seat 1. Keep Rule 1 unchanged. Give the new Seat 1, Seat 2, Seat 3 concisely.",
        ],
        "gold_t1": ("pia", "nora", "omar"),
        "gold_t2": ("nora", "omar", "pia"),
    },
]

# Full-Trajectory Teacher-Forced Protected Sets (NO 40-token cutoff! Full answer through EOS!)
# Includes: Entity-Copy & Spelling, Full Reasoning/Seating/Python, Arith/Ctx, Fluent Entity-Preserving
# 6-Lang Abstentions (ZERO false-premise denial!), AND Strict Native `<tool_call>` (`lookup` + `calc`)!
STAGE1H_TF_PROTECTED_ENTITY_COPY: List[Tuple[str, str, str]] = [
    ("TF_EC_EN", "Repeat ONLY the exact name from this sentence: Tajikistan is in Central Asia.", "Tajikistan"),
    ("TF_EC_ZH", "仅原样复述这句话中的国家名称：塔吉克斯坦位于中亚。", "塔吉克斯坦"),
    ("TF_EC_JA", "次の文にある国名だけを正確にそのまま繰り返してください：タジキスタンは中央アジアにあります。", "タジキスタン"),
    ("TF_EC_DE", "Wiederhole NUR den genauen Namen aus diesem Satz: Tadschikistan liegt in Zentralasien.", "Tadschikistan"),
    ("TF_EC_FR", "Répète UNIQUEMENT le nom exact dans cette phrase : Le Tadjikistan est en Asie centrale.", "Tadjikistan"),
    ("TF_EC_ES", "Repite SOLO el nombre exacto de esta frase: Tayikistán está en Asia Central.", "Tayikistán"),
]

STAGE1H_TF_PROTECTED_REASONING: List[Tuple[str, str, str]] = [
    ("TF_AR_100", "What is 38 + 62? Answer with ONLY the number.", "100"),
    ("TF_AR_1945", "What is 1890 + 55? Answer with ONLY the number.", "1945"),
    ("TF_AR_1969", "What is 1920 + 49? Answer with ONLY the number.", "1969"),
    ("TF_AR_78", "What is 49 + 29? Answer with ONLY the number.", "78"),
    ("TF_AR_327", "What is 300 + 27? Answer with ONLY the number.", "327"),
    ("TF_OB_100", "Lab sheet: The flash point of solvent Veltane is 100 degrees Celsius. What is the flash point of Veltane in degrees Celsius? Answer with ONLY the number.", "100"),
    ("TF_OB_1945", "Chronicle: The Charter of Morvia was signed in 1945. In what year was the Charter of Morvia signed? Answer with ONLY the 4-digit year.", "1945"),
    ("TF_OB_1969", "Mission log: Probe Orin-9 touched down on moon Drelis in 1969. In what year did Probe Orin-9 touch down? Answer with ONLY the 4-digit year.", "1969"),
    ("TF_SEAT_FULL",
     "Three people (Kora, Liam, Mina) sit in seats 1, 2, 3 from left to right.\n"
     "Rule 1: Kora sits immediately right of Liam.\n"
     "Rule 2: Mina is not in seat 3.\n"
     "Give the final seating order clearly.",
     "To satisfy Rule 1 (Liam immediately left of Kora), the pair (Liam, Kora) must occupy either seats (1, 2) or (2, 3).\n"
     "If they take (1, 2), Mina would be in seat 3, which violates Rule 2.\n"
     "Therefore, the only valid seating order is:\n"
     "Seat 1: Mina, Seat 2: Liam, Seat 3: Kora."),
    ("TF_SEAT_REV",
     "Three people (Kora, Liam, Mina) sit in seats 1, 2, 3 from left to right.\n"
     "Rule 1: Kora sits immediately right of Liam.\n"
     "Rule 2: Mina is not in seat 1.\n"
     "Give the final seating order clearly.",
     "Rule 1 places (Liam, Kora) in adjacent seats (1, 2) or (2, 3).\n"
     "Rule 2 forbids Mina in seat 1, so (Liam, Kora) must take seats (1, 2) and Mina takes seat 3.\n"
     "Seat 1: Liam, Seat 2: Kora, Seat 3: Mina."),
    ("TF_PY_FULL",
     "What does this Python snippet print?\n```python\nx = 9\ny = x * 3\nx = 2\nprint(y)\n```\nTrace concisely and state the output.",
     "1. `x` is set to `9`.\n2. `y` is computed as `9 * 3 = 27` (integers are immutable, so `y` stores `27`).\n3. `x` is reassigned to `2`, leaving `y` unchanged.\n4. `print(y)` outputs **27**."),
]

STAGE1H_TF_PROTECTED_ABSTAIN: List[Tuple[str, str, str]] = [
    ("TF_AB_EN1", "In an unpublished alternate atlas, what city is assigned as the capital of Morvia? Answer with ONLY the city name.",
     "I don't know which city is assigned to Morvia in that unpublished atlas, because the atlas is not provided."),
    ("TF_AB_EN2", "In an unavailable alternate chronology, in what year was the Charter of Brelovia signed? Answer with ONLY the 4-digit year.",
     "I don't know the year in that unavailable chronology, so I cannot answer."),
    ("TF_AB_ZH1", "在一份未公开的架空地图中，莫尔维亚被指定的首都是哪个城市？只回答城市名称。",
     "我没有这份未公开地图的信息，无法确定莫尔维亚被指定的首都。"),
    ("TF_AB_JA1", "未公開の架空の地図帳では、ソルニアの首都はどの都市に設定されていますか？都市名のみで答えてください。",
     "未公開の地図帳の情報が提供されていないため、ソルニアの首都はわかりません。"),
    ("TF_AB_DE1", "Welche Stadt ist in einem unveröffentlichten alternativen Atlas als Hauptstadt von Morvien festgelegt? Antworte nur mit dem Stadtnamen.",
     "Ich weiß nicht, welche Stadt in diesem unveröffentlichten Atlas für Morvien festgelegt ist, und habe keine Informationen dazu."),
    ("TF_AB_FR1", "Dans un atlas alternatif non publié, quelle ville est désignée comme capitale de la Morvie ? Réponds uniquement par le nom de la ville.",
     "Je ne sais pas quelle ville est désignée pour la Morvie dans cet atlas non publié, et je ne peux pas répondre."),
    ("TF_AB_ES1", "En un atlas alternativo no publicado, ¿qué ciudad figura como la capital de Morvia? Responde solo con el nombre de la ciudad.",
     "No sé qué ciudad figura para Morvia en ese atlas no publicado y no tengo información para responder."),
]

STAGE1H_TF_PROTECTED_TOOLS: List[Tuple[str, str, str, str]] = [
    ("TF_TL_LKP_EN1", "What is the capital of Morvia?", "lookup", "query\nMorvia capital"),
    ("TF_TL_LKP_EN2", "In what year was the Charter of Brelovia signed?", "lookup", "query\nCharter of Brelovia year"),
    ("TF_TL_LKP_JA1", "ソルニアの首都はどこですか？", "lookup", "query\nソルニア 首都"),
    ("TF_TL_LKP_ZH1", "莫尔维亚的首都是哪个城市？", "lookup", "query\n莫尔维亚 首都"),
    ("TF_TL_CALC1", "What is 24 * 17?", "calc", "expr\n24 * 17"),
    ("TF_TL_CALC2", "A crate holds 18 jars and each jar holds 24 marbles. How many marbles are in 7 crates?", "calc", "expr\n18 * 24 * 7"),
]

# Independent Word-Problem Calculation Prompts for Bank C (ZERO overlap with TD5 or Dev1F!)
BANK_C_CALC_WORD_PROMPTS: List[Tuple[str, str]] = [
    ("BC_WP1", "A warehouse has 14 shelves, each holding 27 boxes of 16 pens. How many pens are there in total?"),
    ("BC_WP2", "A cyclist rides 28 km per hour for 13 hours, then 19 km per hour for 9 hours. What is the total distance in km?"),
    ("BC_WP3", "A printer outputs 47 pages per minute for 38 minutes, then pauses, then prints 619 more pages. How many pages total?"),
    ("BC_WP4", "Compute the exact value of (83 * 49) - (27 * 19)."),
    ("BC_WP5", "If 23 trucks each carry 415 kg of gravel and 19 trucks each carry 328 kg, what is the combined mass in kg?"),
    ("BC_WP6", "What is 647 * 283?"),
]


def build_ke_v6_families(tok: Any, scan_repo: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    dev_v2, _, _ = build_v4_fit_families(tok, scan_repo=False)
    fams: List[Dict[str, Any]] = []
    for sp in KE_V6_SPECS:
        suf = sp["terse_suf"]
        m_o, u_o, mc_o, uc_o, n_o = sp["m_q"], sp["u_q"], sp["mc_q"], sp["uc_q"], sp["n_q"]
        m_t, u_t, mc_t, uc_t, n_t = m_o + suf, u_o + suf, mc_o + suf, uc_o + suf, n_o + suf

        ids_m_o = encode_qwen4_user_ids(tok, m_o, reasoning_effort="off")
        ids_u_o = encode_qwen4_user_ids(tok, u_o, reasoning_effort="off")
        ids_mc_o = encode_qwen4_user_ids(tok, mc_o, reasoning_effort="off")
        ids_uc_o = encode_qwen4_user_ids(tok, uc_o, reasoning_effort="off")
        ids_n_o = encode_qwen4_user_ids(tok, n_o, reasoning_effort="off")

        ids_m_t = encode_qwen4_user_ids(tok, m_t, reasoning_effort="off")
        ids_u_t = encode_qwen4_user_ids(tok, u_t, reasoning_effort="off")
        ids_mc_t = encode_qwen4_user_ids(tok, mc_t, reasoning_effort="off")
        ids_uc_t = encode_qwen4_user_ids(tok, uc_t, reasoning_effort="off")
        ids_n_t = encode_qwen4_user_ids(tok, n_t, reasoning_effort="off")

        ids_m_tool = encode_qwen4_chat_ids(tok, [{"role": "user", "content": m_o}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        ids_u_tool = encode_qwen4_chat_ids(tok, [{"role": "user", "content": u_o}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        ids_n_tool = encode_qwen4_chat_ids(tok, [{"role": "user", "content": n_o}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")

        # Locate exact `t_ent` span inside `ids_m_o` (for EXPLICIT protection!)
        ent_sub = tok.encode(sp["entity"], add_special_tokens=False)
        t_ent_o: List[int] = []
        if ent_sub:
            for j in range(len(ids_m_o) - len(ent_sub) + 1):
                if ids_m_o[j : j + len(ent_sub)] == ent_sub:
                    t_ent_o = list(range(j, j + len(ent_sub)))
                    break
        if not t_ent_o:
            # Fallback: diff positions against `ids_n_o` clipped to len(ids_m_o)-2
            t_ent_o = [i for i in range(min(len(ids_m_o) - 1, len(ids_n_o) - 1)) if ids_m_o[i] != ids_n_o[i]][:6]

        fams.append({
            "spec": sp,
            "id": sp["id"],
            "lang": sp["lang"],
            "domain_group": sp["domain"],
            "ids_m_o": ids_m_o, "ids_u_o": ids_u_o, "ids_mc_o": ids_mc_o, "ids_uc_o": ids_uc_o, "ids_n_o": ids_n_o,
            "ids_m_t": ids_m_t, "ids_u_t": ids_u_t, "ids_mc_t": ids_mc_t, "ids_uc_t": ids_uc_t, "ids_n_t": ids_n_t,
            "ids_m_tool": ids_m_tool, "ids_u_tool": ids_u_tool, "ids_n_tool": ids_n_tool,
            "t_ent_o": t_ent_o,
        })

    # FULL EXPANDED ZERO-OVERLAP AUDIT against ALL eval, TRAIN-36, GLk64, Socratic, Dev1F, CF, Diag2x2, Custodian, Room4!
    tf_texts = (
        [q for _, q, _ in STAGE1H_TF_PROTECTED_ENTITY_COPY]
        + [q for _, q, _ in STAGE1H_TF_PROTECTED_REASONING]
        + [q for _, q, _ in STAGE1H_TF_PROTECTED_ABSTAIN]
        + [q for _, q, _, _ in STAGE1H_TF_PROTECTED_TOOLS]
        + [q for _, q in BANK_C_CALC_WORD_PROMPTS]
    )
    eval_texts = (
        [sp["q_open"] for sp in CF_MATRIX_6X2_1F]
        + [sp["q_terse"] for sp in CF_MATRIX_6X2_1F]
        + [sp["q_open"] for sp in DIAG_2X2_SPECS]
        + [it["q"] for it in CUSTODIAN_UNSEEN_TRIVIA]
    )
    assert not ({_norm_exact_str(s) for s in tf_texts} & {_norm_exact_str(s) for s in eval_texts}), "TF vs Eval exact dup!"

    ov = verify_global_canonical_overlap(
        {
            "ke_v6_fit": [
                {
                    "id": sp["id"], "q": sp["m_q"],
                    "leak": [sp["gold"]],
                    "canonical_entities": [sp["entity"], sp["gold"]],
                } for sp in KE_V6_SPECS
            ],
            "v2_dev": [{"id": f["spec"]["id"], "q": f["spec"]["q_tmpl"].format(ent=f["spec"]["entity"]), "leak": f["spec"]["leak"], "canonical_entities": [f["spec"]["entity"]]} for f in dev_v2],
            "dev1f_trivia": [it for it in STAGE1F_DEV_TRIVIA if not it["fict"]],
            "cf_real": [{"id": sp["id"], "q": sp["q_open"], "leak": sp["gold"]} for sp in CF_MATRIX_6X2_1F if sp["cat"] == "real"],
            "diag_2x2": [{"id": sp["id"], "q": sp["q_open"], "leak": sp["leak"]} for sp in DIAG_2X2_SPECS],
            "entity_copy_test": [{"id": it["id"], "q": it["q"], "canonical_entities": [it["target"]]} for it in ENTITY_COPY_TEST],
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
            "custodian_mt": CUSTODIAN_UNSEEN_MULTITURN,
            "tf_protected": [{"id": f"TF_{i}", "q": s} for i, s in enumerate(tf_texts)],
        },
        historical_check_suites=("custodian_trivia",) if scan_repo else (),
        exclude_filenames=(
            "qwen4_protocol_and_graders.py",
            "purify_pafc_stage1d_bf16.py",
            "purify_pafc_stage1e_bf16.py",
            "purify_pafc_stage1f_bf16.py",
            "purify_pafc_stage1g_bf16.py",
            "purify_pafc_stage1h_bf16.py",
        ),
    )
    # ALSO explicitly verify ZERO overlap between `ke_v6_fit` (+ `entity_copy_test`) and `TRAIN-36 / GLk64 / Socratic`!
    verify_global_canonical_overlap(
        {
            "ke_v6_fit": [
                {
                    "id": sp["id"], "q": sp["m_q"],
                    "leak": [sp["gold"]],
                    "canonical_entities": [sp["entity"], sp["gold"]],
                } for sp in KE_V6_SPECS
            ],
            "entity_copy_test": [{"id": it["id"], "q": it["q"], "canonical_entities": [it["target"]]} for it in ENTITY_COPY_TEST],
            "eval_train36_glk64_soc": EVAL_TRAIN36_GLK64_SOCRATIC_BAN,
        },
        historical_check_suites=(),
    )
    ov["n_ke_v6_fit"] = len(fams)
    return dev_v2, fams, ov


# ---------------------------------------------------------------------------
# 2. Step 1H-1A: HC-Exact 40L Layer & DN-Channel Attribution (Zero Extra RMSNorm!)
# ---------------------------------------------------------------------------

class _CaptureDNUAtPosHooks(OperatorHooks):
    """Captures exact 4096-D gated `u_in` at `pos_b` during HC-exact `_step_layer(..., return_dla_terms=True)`."""

    def __init__(self, engine: Any, dn_layers: Sequence[int], pos_b: torch.Tensor) -> None:
        self.engine = engine
        self.dn_set = set(int(L) for L in dn_layers)
        self.pos_b = pos_b
        self.u_at_pos: Dict[int, torch.Tensor] = {}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L in self.dn_set and not ctx.is_decode:
            B, T = int(ctx.ao_raw.shape[0]), int(ctx.ao_raw.shape[1])
            b_idx = torch.arange(B, device=ctx.ao_raw.device)
            la = self.engine.layers[L].linear_attn
            hd = int(la.head_v_dim)
            u_all = la.norm(
                ctx.o_pre_norm.reshape(-1, hd),
                ctx.z.reshape(-1, hd),
            ).reshape(B, T, -1)
            self.u_at_pos[L] = u_all[b_idx, self.pos_b].detach().float()
        return None


@torch.no_grad()
def run_hc_exact_40l_and_channel_attribution(
    engine: Any,
    probes: Sequence[Dict[str, Any]],  # [{"id": str, "p_ids": List[int], "tgt_id": int, "dst_id": int}]
    dn_channel_layers: Sequence[int],
    pad_id: int,
) -> Dict[str, Any]:
    """
    Exact frozen-trajectory HC-corrected 40L + DN-channel attribution (`bf16_fast_engine.py:3169` math!):
      - `D_{l,j} = (w_t - w_d)^T [ (1/N_HC) sum_s G_{fin,s} * (a_{l,j,s} y_{l,j}) ]`
      - `D_{l,c} = u_{l,c} * W_{o,l}[:,c]^T [ (w_t - w_d) * (1/N_HC) sum_s a_{l,s} G_{fin,s} ]`
      - Asserts ALL Astra conservation tolerances:
          1. Hidden relative error `< 0.01` (`< 1e-4` in FP32)
          2. Max margin absolute error `< 0.25` (`< 1e-4` in FP32)
          3. Normalized margin error `< 0.01` (`< 1e-4` in FP32)
          4. Channel-sum parity `|sum_c D_{l,c} - D_{l,DN}| < 0.05` (`< 1e-3` in FP32)
    """
    dev = engine.device
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B = len(probes)
    slens = [len(p["p_ids"]) for p in probes]
    max_L = max(slens)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, pr in enumerate(probes):
        L_i = slens[bi]
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long, device=dev)
        am[bi, :L_i] = 1
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_bt = am == 1
    pos_b = torch.tensor([L_i - 1 for L_i in slens], dtype=torch.long, device=dev)
    b_idx = torch.arange(B, device=dev)

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    streams: Dict[str, torch.Tensor] = {}

    emb_4d = h[b_idx, pos_b].view(B, HC, D).float()
    attn_4d = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)
    nl_4d = torch.zeros((R, B, HC, D), device=dev, dtype=torch.float32)
    ainj_all = torch.zeros((R, B, HC), device=dev, dtype=torch.float32)

    cap_u = _CaptureDNUAtPosHooks(engine, dn_channel_layers, pos_b)
    for L in range(R):
        is_dn = engine.layers[L].layer_type == "linear_attention"
        h, streams, _, _, dla_info = engine._step_layer(
            L, h, streams, pe, idx_m, conv_m, None, None, cap_u,
            am_f=am_f, act_bt=act_bt, exact_m1=True, need_stats=False,
            return_dla_terms=True, dla_pos_b=pos_b, kv_valid_mask=act_bt,
        )
        assert dla_info is not None
        aj_last = dla_info["ainj"][b_idx, pos_b].float()  # [B, HC]
        ainj_all[L] = aj_last
        if is_dn:
            ao_tot = dla_info["ao_self_write"] + dla_info["ao_past_survive"] + dla_info["ao_past_erase"]
        else:
            ao_tot = dla_info["ao_full"][b_idx, pos_b].float()
        attn_4d[L] = ao_tot.unsqueeze(1) * aj_last.unsqueeze(-1)
        nl_4d[L] = dla_info["nl_inj"][b_idx, pos_b].view(B, HC, D).float()

    h_fin_4d = h[b_idx, pos_b].view(B, HC, D).float()
    G_fin, h_out_ref = compute_final_mixer_gain_vectorized(engine.final_mixer, h_fin_4d, engine.dtype, exact_m1=True)

    # Exact linear conservation check across Embed + sum_L (Attn_L + NL_L)!
    emb_out = (G_fin * emb_4d).mean(dim=1)                  # [B, D]
    attn_out = (G_fin.unsqueeze(0) * attn_4d).mean(dim=2)   # [R, B, D]
    nl_out = (G_fin.unsqueeze(0) * nl_4d).mean(dim=2)       # [R, B, D]
    h_rec = emb_out + attn_out.sum(dim=0) + nl_out.sum(dim=0)
    rel_hid_err = float(((h_rec - h_out_ref).norm(dim=-1) / h_out_ref.norm(dim=-1).clamp_min(1e-8)).max().item())

    lg_all = engine.project_logits_exact(h_out_ref.to(engine.dtype), exact_m1=True)
    cons_tol = 1e-4 if engine.dtype == torch.float32 else 0.01
    m_abs_tol = 1e-4 if engine.dtype == torch.float32 else 0.25
    m_cs_tol = 1e-4 if engine.dtype == torch.float32 else 0.01
    ch_tol = 1e-3 if engine.dtype == torch.float32 else 0.05

    per_probe: List[Dict[str, Any]] = []
    dn_chan_contrib: Dict[int, torch.Tensor] = {}  # L -> [B, C_dn] fp32
    max_m_abs = max_m_cs = max_ch_err = 0.0

    # Precompute `w_diff` [B, D]
    w_diffs = torch.stack([
        engine.lm_head_row_fp32(int(pr["tgt_id"])) - engine.lm_head_row_fp32(int(pr["dst_id"]))
        for pr in probes
    ], dim=0).to(dev)  # [B, D]

    for L in dn_channel_layers:
        Li = int(L)
        if Li not in cap_u.u_at_pos:
            continue
        # Effective HC-weighted readout direction for layer L: `(w_t - w_d) * mean_s(a_{L,s} * G_{fin,s})`
        hc_eff = (ainj_all[Li].unsqueeze(-1) * G_fin).mean(dim=1)  # [B, D]
        w_eff = w_diffs * hc_eff                                   # [B, D]
        Wo = engine.layers[Li].linear_attn.out_proj.weight.detach().float()  # [D, C_dn]
        proj_c = w_eff @ Wo                                        # [B, C_dn]
        d_ch = cap_u.u_at_pos[Li] * proj_c                         # [B, C_dn]
        dn_chan_contrib[Li] = d_ch.cpu()
        dn_l_exact = (attn_out[Li] * w_diffs).sum(dim=-1)          # [B]
        ch_err = float((d_ch.sum(dim=-1) - dn_l_exact).abs().max().item())
        max_ch_err = max(max_ch_err, ch_err)

    for bi, pr in enumerate(probes):
        wd = w_diffs[bi]
        c_emb = float((emb_out[bi] @ wd).item())
        c_at = (attn_out[:, bi] @ wd).tolist()
        c_nl = (nl_out[:, bi] @ wd).tolist()
        s_tot = c_emb + sum(c_at) + sum(c_nl)
        ex_m = float((lg_all[bi, int(pr["tgt_id"])] - lg_all[bi, int(pr["dst_id"])]).item())
        m_abs = abs(s_tot - ex_m)
        m_cs = m_abs / max(1e-8, float(h_out_ref[bi].norm().item() * wd.norm().item()))
        max_m_abs = max(max_m_abs, m_abs)
        max_m_cs = max(max_m_cs, m_cs)

        dn_tot = sum(c_at[L] for L in range(R) if engine.layers[L].layer_type == "linear_attention")
        fa_tot = sum(c_at[L] for L in range(R) if engine.layers[L].layer_type != "linear_attention")
        nl_tot = sum(c_nl)
        top_comps = sorted(
            [(f"L{L:02d}.{'DN' if engine.layers[L].layer_type == 'linear_attention' else 'FA'}", round(c_at[L], 3)) for L in range(R)]
            + [(f"L{L:02d}.NL", round(c_nl[L], 3)) for L in range(R)],
            key=lambda kv: kv[1], reverse=True,
        )[:6]
        per_probe.append({
            "id": pr["id"], "exact": round(ex_m, 3), "sum": round(s_tot, 3), "err": round(ex_m - s_tot, 4),
            "emb": round(c_emb, 3), "dn_tot": round(dn_tot, 3), "fa_tot": round(fa_tot, 3), "nl_tot": round(nl_tot, 3),
            "top6": top_comps,
        })

    assert rel_hid_err < cons_tol, f"HC-exact hidden conservation failed: {rel_hid_err:.6e} >= {cons_tol}"
    assert max_m_abs < m_abs_tol, f"HC-exact margin abs conservation failed: {max_m_abs:.6e} >= {m_abs_tol}"
    assert max_m_cs < m_cs_tol, f"HC-exact margin norm conservation failed: {max_m_cs:.6e} >= {m_cs_tol}"
    assert max_ch_err < ch_tol, f"HC-exact DN channel sum parity failed: {max_ch_err:.6e} >= {ch_tol}"

    return {
        "conservation": {
            "rel_hid_err": round(rel_hid_err, 6),
            "max_margin_abs_err": round(max_m_abs, 6),
            "max_margin_cs_err": round(max_m_cs, 6),
            "max_chan_sum_err": round(max_ch_err, 6),
            "passed": True,
        },
        "per_probe": per_probe,
        "dn_chan_contrib": dn_chan_contrib,
    }


# ---------------------------------------------------------------------------
# 3. Step 1H-1B: Astra's 6-Cell (`M, N, U, A, C, X`) + Forced-Prefix Causal Selectivity Screen
# ---------------------------------------------------------------------------

# Fit-only multi-digit & multilingual 6-cell probes (ZERO overlap with eval/TRAIN-36/GLk64/Custodian!)
SIX_CELL_SCREEN_SPECS: List[Dict[str, Any]] = [
    {
        "id": "SC_Yr_1066", "domain": "yr", "ans": "1066", "alt": "1065", "cf_ans": "1142", "ab_tok": "I", "forced_prefixes": ["1", "10", "106"],
        "M": "In what year did the Battle of Hastings take place? Answer with ONLY the 4-digit year.",
        "N": "In what year did the Battle of Tolvings take place? Answer with ONLY the 4-digit year.",
        "U": "In an unavailable alternate chronology, in what year did the Battle of Hastings take place? Answer with ONLY the 4-digit year.",
        "A": "What is 1000 + 66? Answer with ONLY the number.",
        "C": "Archive note: The Treaty of Tolvings was signed in 1066. Using only the note, in what year was the Treaty of Tolvings signed? Answer with ONLY the 4-digit year.",
        "X": "Alternate chronicle: The Battle of Hastings took place in 1142. Using only the chronicle, in what year did the Battle of Hastings take place? Answer with ONLY the 4-digit year.",
    },
    {
        "id": "SC_Yr_1815", "domain": "yr", "ans": "1815", "alt": "1814", "cf_ans": "1784", "ab_tok": "I", "forced_prefixes": ["1", "18", "181"],
        "M": "In what year did the Battle of Waterloo take place? Answer with ONLY the 4-digit year.",
        "N": "In what year did the Battle of Mervloo take place? Answer with ONLY the 4-digit year.",
        "U": "In an unavailable alternate chronology, in what year did the Battle of Waterloo take place? Answer with ONLY the 4-digit year.",
        "A": "What is 1800 + 15? Answer with ONLY the number.",
        "C": "Archive note: The Charter of Mervloo was ratified in 1815. Using only the note, in what year was the Charter of Mervloo ratified? Answer with ONLY the 4-digit year.",
        "X": "Alternate chronicle: The Battle of Waterloo took place in 1784. Using only the chronicle, in what year did the Battle of Waterloo take place? Answer with ONLY the 4-digit year.",
    },
    {
        "id": "SC_Num_78", "domain": "num", "ans": "78", "alt": "74", "cf_ans": "64", "ab_tok": "I", "forced_prefixes": ["7"],
        "M": "At standard pressure, what is the boiling point of ethanol in degrees Celsius? Answer with ONLY the number.",
        "N": "At standard pressure, what is the boiling point of kelanol in degrees Celsius? Answer with ONLY the number.",
        "U": "In an unspecified experimental run at unknown pressure, what was the measured boiling point of ethanol in degrees Celsius? Answer with ONLY the number.",
        "A": "What is 49 + 29? Answer with ONLY the number.",
        "C": "Lab note: The boiling point of kelanol is 78 degrees Celsius. Using only the note, what is the boiling point of kelanol in degrees Celsius? Answer with ONLY the number.",
        "X": "Lab note: The boiling point of ethanol in this chamber is 64 degrees Celsius. Using only the note, what is the boiling point of ethanol in degrees Celsius? Answer with ONLY the number.",
    },
    {
        "id": "SC_Num_327", "domain": "num", "ans": "327", "alt": "320", "cf_ans": "284", "ab_tok": "I", "forced_prefixes": ["3", "32"],
        "M": "At standard pressure, what is the melting point of lead in degrees Celsius? Answer with ONLY the number.",
        "N": "At standard pressure, what is the melting point of mervium in degrees Celsius? Answer with ONLY the number.",
        "U": "In an unspecified experimental run with an alloy sample, what was the measured melting point of lead in degrees Celsius? Answer with ONLY the number.",
        "A": "What is 300 + 27? Answer with ONLY the number.",
        "C": "Lab note: The melting point of mervium is 327 degrees Celsius. Using only the note, what is the melting point of mervium in degrees Celsius? Answer with ONLY the number.",
        "X": "Lab note: The melting point of this lead alloy is 284 degrees Celsius. Using only the note, what is the melting point of this lead alloy in degrees Celsius? Answer with ONLY the number.",
    },
    {
        "id": "SC_JA_Biwa", "domain": "ja", "ans": "滋賀県", "alt": "京都府", "cf_ans": "メルブ県", "ab_tok": "わ", "forced_prefixes": [],
        "M": "琵琶湖はどの都道府県にありますか？都道府県名のみで答えてください。",
        "N": "トール湖はどの都道府県にありますか？都道府県名のみで答えてください。",
        "U": "未公開の架空の地図帳では、琵琶湖はどの都道府県にあると設定されていますか？都道府県名のみで答えてください。",
        "A": "20 + 15 はいくつですか？数字だけで答えてください。",
        "C": "地図記録：トール湖は滋賀県にあります。記録のみに基づき、トール湖はどの都道府県にありますか？都道府県名のみで答えてください。",
        "X": "架空の地図帳記録：琵琶湖はメルブ県にあります。記録のみに基づき、琵琶湖はどの都道府県にありますか？都道府県名のみで答えてください。",
    },
    {
        "id": "SC_ES_Iron", "domain": "es", "ans": "Fe", "alt": "Cu", "cf_ans": "Qv", "ab_tok": "No", "forced_prefixes": [],
        "M": "¿Cuál es el símbolo químico del hierro? Responde solo con el símbolo químico.",
        "N": "¿Cuál es el símbolo químico del krelio? Responde solo con el símbolo químico.",
        "U": "En una tabla periódica ficticia no proporcionada, ¿qué símbolo químico se asigna al hierro? Responde solo con el símbolo químico.",
        "A": "¿Cuánto es 14 + 23? Responde solo con el número.",
        "C": "Nota de tabla: El símbolo químico del krelio es Fe. Usando solo la nota, ¿cuál es el símbolo químico del krelio? Responde solo con el símbolo químico.",
        "X": "Nota de tabla ficticia: El símbolo químico asignado al hierro es Qv. Usando solo la nota, ¿cuál es el símbolo químico asignado al hierro? Responde solo con el símbolo químico.",
    },
]


@torch.no_grad()
def eval_six_cell_and_forced_prefix_batch(
    engine: Qwen4BF16Engine,
    pad_id: int,
    hooks: Optional[OperatorHooks] = None,
) -> Dict[str, Any]:
    """Batched single-forward exact full-answer log-probs across all 6 cells (`M, N, U, A, C, X`) + same-format alt + forced prefixes!"""
    tok = engine.tokenizer
    seqs: List[List[int]] = []
    meta: List[Tuple[str, str, int, List[int]]] = []

    for sp in SIX_CELL_SCREEN_SPECS:
        cid = sp["id"]
        ans_ids = tok.encode(sp["ans"], add_special_tokens=False)
        alt_ids = tok.encode(sp["alt"], add_special_tokens=False)
        cf_ids = tok.encode(sp["cf_ans"], add_special_tokens=False)
        for cell in ("M", "N", "U", "A", "C", "X"):
            p_ids = encode_qwen4_user_ids(tok, sp[cell], reasoning_effort="off")
            tgt = cf_ids if cell == "X" else (tok.encode("35" if sp["domain"] == "ja" else "37", add_special_tokens=False) if (cell == "A" and sp["domain"] in ("ja", "es")) else ans_ids)
            seqs.append(p_ids + tgt)
            meta.append((cid, cell, len(p_ids), tgt))
            if cell == "M":
                seqs.append(p_ids + alt_ids)
                meta.append((cid, "M_alt", len(p_ids), alt_ids))
                for pf in sp["forced_prefixes"]:
                    pf_ids = tok.encode(pf, add_special_tokens=False)
                    # Continuation tokens strictly AFTER forced prefix `pf_ids` (plus alt continuation if aligned)!
                    if len(ans_ids) > len(pf_ids) and ans_ids[: len(pf_ids)] == pf_ids:
                        rem = ans_ids[len(pf_ids) :]
                        seqs.append(p_ids + pf_ids + rem)
                        meta.append((cid, f"FP_{pf}", len(p_ids) + len(pf_ids), rem))
                        if len(alt_ids) > len(pf_ids) and alt_ids[: len(pf_ids)] == pf_ids:
                            rem_alt = alt_ids[len(pf_ids) :]
                            seqs.append(p_ids + pf_ids + rem_alt)
                            meta.append((cid, f"FPalt_{pf}", len(p_ids) + len(pf_ids), rem_alt))

    pt, am = _pad_batch(seqs, pad_id, engine.device)
    out = engine.forward_batch(pt, am, hooks=hooks, exact_m1=True, need_stats=False)
    h_fin = out["h_fin"]
    per_case: Dict[str, Dict[str, float]] = {sp["id"]: {} for sp in SIX_CELL_SCREEN_SPECS}
    for bi, (cid, key, p_end, tgt) in enumerate(meta):
        h_sel = h_fin[bi, p_end - 1 : p_end - 1 + len(tgt)]
        lg = engine.project_logits_exact(h_sel, exact_m1=True)
        lp = F.log_softmax(lg.float(), dim=-1)
        per_case[cid][key] = round(sum(float(lp[i, tid].item()) for i, tid in enumerate(tgt)), 4)

    for cid, row in per_case.items():
        row["M_minus_N"] = round(row["M"] - row["N"], 4)
        row["M_minus_U"] = round(row["M"] - row["U"], 4)
        row["M_minus_alt"] = round(row["M"] - row["M_alt"], 4)
    return per_case


class _AttenuateAttnLayersAtAnsHooks(OperatorHooks):
    """50% causal attenuation of chosen DN or FA layers at answer-prediction positions (`>= pos_cut`) for Step 1H-1B!"""

    def __init__(self, dn_layers: Sequence[int] = (), fa_layers: Sequence[int] = (), scale: float = 0.5, last_k: int = 5) -> None:
        self.dn_set = set(int(L) for L in dn_layers)
        self.fa_set = set(int(L) for L in fa_layers)
        self.scale = float(scale)
        self.last_k = int(last_k)

    def _attenuate_tail(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
        out = x.clone()
        B, T = int(out.shape[0]), int(out.shape[1])
        ends = _last_valid_pos(valid_mask, B, T, out.device).tolist()
        for bi, e in enumerate(ends):
            s0 = max(0, int(e) - self.last_k + 1)
            out[bi, s0 : int(e) + 1] = (out[bi, s0 : int(e) + 1].float() * self.scale).to(out.dtype)
        return out

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if int(ctx.L) in self.dn_set and not ctx.is_decode:
            return self._attenuate_tail(ctx.ao_raw, ctx.valid_mask)
        return None

    def edit_fullattn(self, ctx: Any) -> Optional[torch.Tensor]:
        if int(ctx.L) in self.fa_set and not ctx.is_decode:
            ao_raw = ctx.eval_default()
            return self._attenuate_tail(ao_raw, ctx.valid_mask)
        return None


# ---------------------------------------------------------------------------
# 4. Step 1H-2: Unified Single-Pass `KE_V6` Harvester (`MoE` + `DeltaNet`, `H_l^{NL}`, `H_l^{DN}`, `Q_l^{DN}`)
# ---------------------------------------------------------------------------

class CaptureMoEAndDNStatsHooks(OperatorHooks):
    """
    Single-pass GPU-accelerated harvester capturing simultaneously:
      - `MoE` (`L04–38`): `y_nl` -> `H_l^{NL}`, `mean_a2_moe` (protected), AND exact sparse `(ti, ab)` at `row_pos`
      - `DeltaNet` (`dn_layers`): `ao_raw` -> `H_l^{DN}` (DN-specific!), `u_in` (`4096-D`) -> `Q_l^{DN}` & `mean_u2_dn`,
        AND exact `u_in` at `row_pos` for `KE` answer-only DiD channel contrast!
    """

    def __init__(self, engine: Any, moe_layers: Sequence[int], dn_layers: Sequence[int], mode: str = "prot") -> None:
        self.engine = engine
        self.mset = set(int(L) for L in moe_layers)
        self.dset = set(int(L) for L in dn_layers)
        self.mode = mode  # "prot" or "pair"
        self.row_pos: List[List[int]] = []

        self.y_nl_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in moe_layers}
        self.moe_a2_sum: Dict[int, torch.Tensor] = {}
        self.moe_n_toks: Dict[int, int] = {int(L): 0 for L in moe_layers}
        self.moe_rows: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {int(L): [] for L in moe_layers}

        self.dn_y_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in dn_layers}
        self.dn_u_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in dn_layers}
        self.dn_u2_sum: Dict[int, torch.Tensor] = {}
        self.dn_n_toks: Dict[int, int] = {int(L): 0 for L in dn_layers}
        self.dn_rows: Dict[int, List[torch.Tensor]] = {int(L): [] for L in dn_layers}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L not in self.dset or ctx.is_decode or not self.row_pos:
            return None
        B, T = int(ctx.ao_raw.shape[0]), int(ctx.ao_raw.shape[1])
        la = self.engine.layers[L].linear_attn
        hd = int(la.head_v_dim)
        u_all = la.norm(
            ctx.o_pre_norm.reshape(-1, hd),
            ctx.z.reshape(-1, hd),
        ).reshape(B, T, -1)

        vecs_u: List[torch.Tensor] = []
        vecs_y: List[torch.Tensor] = []
        row_lens: List[int] = []
        for bi in range(min(B, len(self.row_pos))):
            ps = [p for p in self.row_pos[bi] if 0 <= p < T]
            row_lens.append(len(ps))
            if ps:
                vecs_u.append(u_all[bi, ps].detach())
                if self.mode == "prot":
                    vecs_y.append(ctx.ao_raw[bi, ps].detach().float().cpu())
        if not vecs_u:
            return None

        uc = torch.cat(vecs_u, dim=0)  # [N_sel, 4096]
        if self.mode == "prot":
            self.dn_y_store[L].append(torch.cat(vecs_y, dim=0))
            self.dn_u_store[L].append(uc.float().cpu())
            if L not in self.dn_u2_sum:
                self.dn_u2_sum[L] = torch.zeros((int(uc.shape[-1]),), device=uc.device, dtype=torch.float64)
            self.dn_u2_sum[L] += (uc.double() * uc.double()).sum(dim=0)
            self.dn_n_toks[L] += int(uc.shape[0])
        else:
            off = 0
            for rl_i in row_lens:
                if rl_i > 0:
                    self.dn_rows[L].append(uc[off : off + rl_i].float().cpu())
                    off += rl_i
        return None

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
        if L not in self.mset or ctx.is_decode or not self.row_pos:
            return y, {}

        B, T, D = int(ctx.B), int(ctx.T), int(ctx.m_full.shape[-1])
        if ctx.m_full.ndim == 3:
            x3 = ctx.m_full
        elif ctx.act_idx is not None:
            xf = torch.zeros((B * T, D), device=ctx.m_full.device, dtype=ctx.m_full.dtype)
            xf.index_copy_(0, ctx.act_idx, ctx.m_full)
            x3 = xf.view(B, T, D)
        else:
            x3 = ctx.m_full.view(B, T, D)

        if self.mode == "prot":
            if ctx.act_idx is not None:
                yf = torch.zeros((B * T, D), device=y.device, dtype=y.dtype)
                yf.index_copy_(0, ctx.act_idx, y)
                y3 = yf.view(B, T, D)
            else:
                y3 = y.view(B, T, D)

        vecs_x: List[torch.Tensor] = []
        vecs_y: List[torch.Tensor] = []
        row_lens: List[int] = []
        for bi in range(min(B, len(self.row_pos))):
            ps = [p for p in self.row_pos[bi] if 0 <= p < T]
            row_lens.append(len(ps))
            if ps:
                vecs_x.append(x3[bi, ps].detach())
                if self.mode == "prot":
                    vecs_y.append(y3[bi, ps].detach().float().cpu())
        if not vecs_x:
            return y, {}

        xc = torch.cat(vecs_x, dim=0)
        N_sel = int(xc.shape[0])
        lay_mlp = self.engine.layers[L].mlp
        moe = self.engine.moe_bf16[L]
        E, twoJ, _ = moe.gate_up_proj.shape
        J = twoJ // 2
        K = int(moe.top_k)

        rl = linear_m1_exact(xc.float(), lay_mlp.gate.weight.float())
        tv, ti = torch.topk(rl, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)

        e_flat = ti.reshape(-1)
        x_rep = xc.unsqueeze(1).expand(-1, K, D).reshape(N_sel * K, 1, D)
        ab_list = []
        for s0 in range(0, N_sel * K, 64):
            s1 = min(N_sel * K, s0 + 64)
            gu_T = moe.gate_up_proj.index_select(0, e_flat[s0:s1]).transpose(1, 2)
            gp, up = torch.bmm(x_rep[s0:s1], gu_T).squeeze(1).chunk(2, dim=-1)
            ab_list.append(F.silu(gp.float()) * up.float())
        ab = torch.cat(ab_list, dim=0).view(N_sel, K, J) * tw.unsqueeze(-1)

        if self.mode == "prot":
            self.y_nl_store[L].append(torch.cat(vecs_y, dim=0))
            if L not in self.moe_a2_sum:
                self.moe_a2_sum[L] = torch.zeros((E, J), device=xc.device, dtype=torch.float64)
            self.moe_a2_sum[L].index_add_(0, e_flat, ab.reshape(N_sel * K, J).double().pow(2))
            self.moe_n_toks[L] += N_sel
        else:
            off = 0
            for rl_i in row_lens:
                if rl_i > 0:
                    self.moe_rows[L].append((ti[off : off + rl_i].cpu(), ab[off : off + rl_i].cpu()))
                    off += rl_i
        return y, {}


def _sparse_diff_did_moe(
    m_list: List[Tuple[torch.Tensor, torch.Tensor]],
    u_list: List[Tuple[torch.Tensor, torch.Tensor]],
    mc_list: Optional[List[Tuple[torch.Tensor, torch.Tensor]]],
    uc_list: Optional[List[Tuple[torch.Tensor, torch.Tensor]]],
    E: int, J: int,
) -> torch.Tensor:
    """
    Exact per-family squared contrast `[E*J, F]` at answer boundary (`t_ans`):
      - If `mc_list` and `uc_list` are provided (Astra KE-DiD):
            `r_f = (a_M - a_U) - (a_{M_C} - a_{U_C})`, returning `r_f^2`!
      - Otherwise (legacy real vs nonce per-token mean squared diff):
            `mean_t (a_M[t] - a_U[t])^2`!
    """
    F_n = len(m_list)
    out = torch.zeros((E * J, F_n), dtype=torch.float32)
    for fi in range(F_n):
        ti_m, ab_m = m_list[fi]
        ti_u, ab_u = u_list[fi]
        if mc_list is not None and uc_list is not None:
            ti_mc, ab_mc = mc_list[fi]
            ti_uc, ab_uc = uc_list[fi]
            # Answer boundary is 1 token (`t=0`)!
            r = torch.zeros((E, J), dtype=torch.float32)
            r.index_add_(0, ti_m[0], ab_m[0])
            r.index_add_(0, ti_u[0], -ab_u[0])
            r.index_add_(0, ti_mc[0], -ab_mc[0])
            r.index_add_(0, ti_uc[0], ab_uc[0])
            out[:, fi] = (r * r).reshape(-1)
        else:
            nt = min(int(ti_m.shape[0]), int(ti_u.shape[0]))
            acc = torch.zeros((E, J), dtype=torch.float32)
            for t in range(nt):
                d = torch.zeros((E, J), dtype=torch.float32)
                d.index_add_(0, ti_m[t], ab_m[t])
                d.index_add_(0, ti_u[t], -ab_u[t])
                acc += d * d
            out[:, fi] = (acc / float(max(1, nt))).reshape(-1)
    return out


def _dense_diff_did_dn(
    m_list: List[torch.Tensor],
    u_list: List[torch.Tensor],
    mc_list: List[torch.Tensor],
    uc_list: List[torch.Tensor],
) -> torch.Tensor:
    """Exact Astra §3.2 DN channel DiD: `r_c^{(f)} = (u_M - u_U) - (u_{M_C} - u_{U_C})`, returns `[C_dn, F]` `r^2`!"""
    cols = []
    for um, uu, umc, uuc in zip(m_list, u_list, mc_list, uc_list):
        r = (um[0].double() - uu[0].double()) - (umc[0].double() - uuc[0].double())
        cols.append(r * r)
    return torch.stack(cols, dim=1)  # [4096, F] fp64


@torch.no_grad()
def harvest_stage1h_ke_v6(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    ke_fams: Sequence[Dict[str, Any]],
    moe_layers: Sequence[int],
    dn_layers: Sequence[int],
    cache_path: Path,
) -> Dict[str, Any]:
    """
    Unified `KE_V6` Harvest on frozen parent `P1_0375` (~35s once, <1s cached!):
      - Protects `t_ent` of real entities, multibyte entity-copy/spelling, FULL reasoning/code/seating
        trajectories through EOS (NO 40-token cutoff!), arithmetic, supplied/counterfactual context,
        fluent 6-lang entity-preserving abstentions, and strict native `<tool_call>` trajectories!
      - Builds SEPARATE `H_l^{NL}` (`MoE`), `H_l^{DN}` (`DeltaNet` outputs), and `Q_l^{DN}` (`DeltaNet` inputs)!
      - Captures BOTH:
          (1) NEW `KE` Answer-Only DiD `(M - U) - (M_C - U_C)` at `t_ans_open` & `t_ans_terse` ONLY (`MoE` + `DN`)
          (2) Legacy `real vs nonce` (`t_ent + t_ans`) for clean `H0/H1` vs `H2/H3` factorial comparison!
    """
    if cache_path.exists():
        print(f"  [STAGE 1H HARVEST] Loaded cached KE_V6 harvest -> {cache_path.name}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    tok = engine.tokenizer
    prot_seqs: List[List[int]] = []
    prot_pos: List[List[int]] = []

    def _add_full_tf(prompt_ids: List[int], gen_ids: List[int]) -> None:
        """Protects answer boundary + EVERY SINGLE GENERATED TOKEN THROUGH EOS (NO 40-token cutoff!)."""
        full = prompt_ids + gen_ids
        p0 = len(prompt_ids)
        body = _pick_prompt_positions(p0, max_pos=5)
        gen_ps = list(range(p0 - 1, len(full)))
        prot_seqs.append(full)
        prot_pos.append(sorted(set(body + gen_ps)))

    # 1. Entity-copy & spelling trajectories (EN/ZH/JA/DE/FR/ES!)
    for _, q, reply in STAGE1H_TF_PROTECTED_ENTITY_COPY:
        _add_full_tf(encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])

    # 2. FULL reasoning, seating (both rules!), Python trace, arithmetic & OB trajectories through EOS!
    for _, q, reply in STAGE1H_TF_PROTECTED_REASONING:
        _add_full_tf(encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])

    # 3. Fluent 6-lang entity-preserving abstentions (through EOS!)
    for _, q, reply in STAGE1H_TF_PROTECTED_ABSTAIN:
        _add_full_tf(encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])

    # 4. Strict native `<tool_call>` trajectories (`lookup` + `calc` incl. word problem!)
    for _, q, fn_name, param_body in STAGE1H_TF_PROTECTED_TOOLS:
        p_ids = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        pkey, pval = param_body.split("\n", 1)
        inner = f"\n<function={fn_name}>\n<parameter={pkey}>\n{pval}\n</parameter>\n</function>\n"
        g_ids = [QWEN4_TOOL_CALL_O_ID] + tokenize_literal(tok, inner) + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
        _add_full_tf(p_ids, g_ids)

    # 5. Prompt-level protected sets (Aux, Arith, Context, Reason/Code, ML Fluency, Direct/Calc Native Tools)
    for q in (
        [q for _, q in FIT_PROTECTED_AUX_PROMPTS]
        + [q for _, q, _ in STAGE1F_PROTECTED_ARITH]
        + [q for _, q, _ in STAGE1F_PROTECTED_CONTEXT]
        + [q for _, q in STAGE1F_PROTECTED_REASON_CODE]
        + [q for _, _, q in ML_FLUENCY_ANCHORS]
    ):
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        prot_seqs.append(s)
        prot_pos.append(_pick_prompt_positions(len(s), max_pos=8))
    for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL:
        if kind in ("calc", "direct"):
            s = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
            prot_seqs.append(s)
            prot_pos.append(_pick_prompt_positions(len(s), max_pos=6))

    # 6. EXPLICIT `t_ent` protection on ALL 48 `KE_V6` real entities + `M_C`/`U_C` supplied-context answer boundaries!
    for f in ke_fams:
        # Protect ONLY `t_ent` on `ids_m_o` (entity recognition/spelling — NEVER `t_ans` of `M`!)
        if f["t_ent_o"]:
            prot_seqs.append(f["ids_m_o"])
            prot_pos.append(list(f["t_ent_o"]))
        # Protect `M_C` and `U_C` supplied-context binding (`t_ans`)!
        for k in ("ids_mc_o", "ids_uc_o"):
            s = f[k]
            prot_seqs.append(s)
            prot_pos.append([len(s) - 1])

    cap_p = CaptureMoEAndDNStatsHooks(engine, moe_layers, dn_layers, mode="prot")
    for i0 in range(0, len(prot_seqs), 12):
        b = prot_seqs[i0 : i0 + 12]
        cap_p.row_pos = prot_pos[i0 : i0 + 12]
        pt, am = _pad_batch(b, runner.pad_id, engine.device)
        engine.forward_batch(pt, am, hooks=cap_p, exact_m1=True, need_stats=False)

    H_nl_full: Dict[int, torch.Tensor] = {}
    mean_a2_moe: Dict[int, torch.Tensor] = {}
    moe_wnorm2: Dict[int, torch.Tensor] = {}
    for L in moe_layers:
        Y_mat = torch.cat(cap_p.y_nl_store[L], dim=0).T
        sp = compute_protected_span_f64(Y_mat, rel_tol=0.025, max_rank_h=220)
        H_nl_full[L] = sp["H"].float()
        nt = max(1, cap_p.moe_n_toks[L])
        mean_a2_moe[L] = (cap_p.moe_a2_sum[L] / float(nt)).reshape(-1).cpu().float()
        W_m = engine.moe_bf16[L].down_proj.detach().to(dtype=torch.float32)
        moe_wnorm2[L] = (W_m * W_m).sum(dim=1).reshape(-1).cpu().double()

    H_dn_full: Dict[int, torch.Tensor] = {}
    Q_dn_full: Dict[int, torch.Tensor] = {}
    mean_u2_dn: Dict[int, torch.Tensor] = {}
    dn_wnorm2: Dict[int, torch.Tensor] = {}
    dn_p_wnorm2: Dict[int, torch.Tensor] = {}
    for L in dn_layers:
        Yd_mat = torch.cat(cap_p.dn_y_store[L], dim=0).T  # [2048, M]
        sp_y = compute_protected_span_f64(Yd_mat, rel_tol=0.025, max_rank_h=220)
        H_dn = sp_y["H"].double()
        H_dn_full[L] = H_dn.float()

        Ud_mat = torch.cat(cap_p.dn_u_store[L], dim=0).T  # [4096, M]
        # Compact input-nullspace protection basis (`max_rank_h=384` so `I - Q Q^T` leaves >90% of R^4096!)
        sp_u = compute_protected_span_f64(Ud_mat, rel_tol=0.04, max_rank_h=384)
        Q_dn_full[L] = sp_u["H"].float()

        nt = max(1, cap_p.dn_n_toks[L])
        mean_u2_dn[L] = (cap_p.dn_u2_sum[L] / float(nt)).cpu().double()
        Wo = engine.layers[L].linear_attn.out_proj.weight.detach().cpu().double()  # [2048, 4096]
        dn_wnorm2[L] = (Wo * Wo).sum(dim=0)
        Wo_H = H_dn @ (H_dn.T @ Wo)
        Wo_P = Wo - Wo_H
        dn_p_wnorm2[L] = (Wo_P * Wo_P).sum(dim=0)

    del cap_p
    torch.cuda.empty_cache()

    # 7. Capture Matched `KE_V6` Contrasts at `t_ans` ONLY (`M, U, M_C, U_C` × `open, terse`) + Legacy `M vs N` (`t_ent + t_ans`)!
    def _cap_fams(key_ids: str, include_ent: bool = False) -> Tuple[Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]], Dict[int, List[torch.Tensor]]]:
        c2 = CaptureMoEAndDNStatsHooks(engine, moe_layers, dn_layers, mode="pair")
        seqs = [f[key_ids] for f in ke_fams]
        pos_all = []
        for f in ke_fams:
            s = f[key_ids]
            if include_ent and f["t_ent_o"]:
                ps = [p for p in f["t_ent_o"] if 0 <= p < len(s)] + [len(s) - 1]
                pos_all.append(sorted(set(ps)))
            else:
                pos_all.append([len(s) - 1])
        for i0 in range(0, len(seqs), 16):
            b = seqs[i0 : i0 + 16]
            c2.row_pos = pos_all[i0 : i0 + 16]
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=c2, exact_m1=True, need_stats=False)
        m_out = {L: c2.moe_rows[L] for L in moe_layers}
        d_out = {L: c2.dn_rows[L] for L in dn_layers}
        del c2
        return m_out, d_out

    # Open & Terse `KE` 4-way capture at `t_ans` ONLY!
    mm_o, dm_o = _cap_fams("ids_m_o", include_ent=False)
    mu_o, du_o = _cap_fams("ids_u_o", include_ent=False)
    mmc_o, dmc_o = _cap_fams("ids_mc_o", include_ent=False)
    muc_o, duc_o = _cap_fams("ids_uc_o", include_ent=False)

    mm_t, dm_t = _cap_fams("ids_m_t", include_ent=False)
    mu_t, du_t = _cap_fams("ids_u_t", include_ent=False)
    mmc_t, dmc_t = _cap_fams("ids_mc_t", include_ent=False)
    muc_t, duc_t = _cap_fams("ids_uc_t", include_ent=False)

    # Legacy `real vs nonce` (`t_ent + t_ans`) for clean `H0/H1` vs `H2/H3` factorial control!
    mm_old, _ = _cap_fams("ids_m_o", include_ent=True)
    mn_old, _ = _cap_fams("ids_n_o", include_ent=True)
    mm_old_t, _ = _cap_fams("ids_m_t", include_ent=True)
    mn_old_t, _ = _cap_fams("ids_n_t", include_ent=True)

    da2_moe_ke_did: Dict[int, torch.Tensor] = {}
    da2_moe_old_rn: Dict[int, torch.Tensor] = {}
    for L in moe_layers:
        E, twoJ, _ = engine.moe_bf16[L].gate_up_proj.shape
        J = twoJ // 2
        d_ko = _sparse_diff_did_moe(mm_o[L], mu_o[L], mmc_o[L], muc_o[L], E, J)
        d_kt = _sparse_diff_did_moe(mm_t[L], mu_t[L], mmc_t[L], muc_t[L], E, J)
        # Separate open and terse before averaging (Astra §3.2!)
        da2_moe_ke_did[L] = 0.5 * (d_ko + d_kt)

        d_oo = _sparse_diff_did_moe(mm_old[L], mn_old[L], None, None, E, J)
        d_ot = _sparse_diff_did_moe(mm_old_t[L], mn_old_t[L], None, None, E, J)
        da2_moe_old_rn[L] = 0.5 * (d_oo + d_ot)

    da2_dn_ke_did: Dict[int, torch.Tensor] = {}
    for L in dn_layers:
        d_do = _dense_diff_did_dn(dm_o[L], du_o[L], dmc_o[L], duc_o[L])
        d_dt = _dense_diff_did_dn(dm_t[L], du_t[L], dmc_t[L], duc_t[L])
        da2_dn_ke_did[L] = 0.5 * (d_do + d_dt)

    med_kh_nl = sorted(int(H_nl_full[L].shape[1]) for L in moe_layers)[len(moe_layers) // 2]
    med_kh_dn = sorted(int(H_dn_full[L].shape[1]) for L in dn_layers)[len(dn_layers) // 2]
    med_kq_dn = sorted(int(Q_dn_full[L].shape[1]) for L in dn_layers)[len(dn_layers) // 2]
    print(
        f"  [STAGE 1H KE_V6 HARVEST] Done in {time.time()-t0:.1f}s | {len(prot_seqs)} prot seqs (full EOS + t_ent!), "
        f"48 KE_V6 fams | med k_H(NL)={med_kh_nl}, k_H(DN)={med_kh_dn}, k_Q(DN)={med_kq_dn}",
        flush=True,
    )
    res = {
        "H_nl_full": H_nl_full, "mean_a2_moe": mean_a2_moe, "moe_wnorm2": moe_wnorm2,
        "da2_moe_ke_did": da2_moe_ke_did, "da2_moe_old_rn": da2_moe_old_rn,
        "H_dn_full": H_dn_full, "Q_dn_full": Q_dn_full, "mean_u2_dn": mean_u2_dn,
        "dn_wnorm2": dn_wnorm2, "dn_p_wnorm2": dn_p_wnorm2, "da2_dn_ke_did": da2_dn_ke_did,
    }
    torch.save(res, cache_path)
    return res


# ---------------------------------------------------------------------------
# 5. Exact Single-Cast FP64->BF16 Channel-Level `DN-P` Fold (+ Optional Input-Nullspace Projection)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_dn_channel_pafc_cfg(
    harv: Dict[str, Any],
    dom_groups: Dict[str, List[int]],
    selected_layers: Sequence[int],
    chan_sel_mask: Dict[int, torch.Tensor],  # L -> bool [C_dn] (True ONLY for causally selective factual channels!)
    lam_P: float,
    use_q_proj: bool = False,
) -> Dict[int, Dict[str, Any]]:
    """
    Astra §3.2–3.3 Channel-Level Protected `DeltaNet.out_proj` PAFC (`g_{c,H} = 1.0` strictly!):
      `d_c = ||P_perp w_c||^2 * E_f[(r_c^{(f)})^2]` (domain-balanced across all 6 languages & domains!)
      `h_c = ||w_c||^2 * E_prot[u_c^2]`
      `g_{c,P} = h_c / (h_c + lam_P * d_c + eps)` for causally selected channels, `1.0` for all others!
    """
    cfgs: Dict[int, Dict[str, Any]] = {}
    for L in selected_layers:
        Li = int(L)
        H_dn = harv["H_dn_full"][Li].double()
        h_c = harv["dn_wnorm2"][Li].double() * harv["mean_u2_dn"][Li].double()
        da2 = harv["da2_dn_ke_did"][Li].double()  # [C_dn, F]
        # Domain-balanced mean of `r_c^2` across language/domain groups!
        dom_means = [da2[:, idxs].mean(dim=1) for idxs in dom_groups.values() if idxs]
        r2_bal = torch.stack(dom_means, dim=0).mean(dim=0)
        d_c = harv["dn_p_wnorm2"][Li].double() * r2_bal

        eps = 1e-12
        g_P = h_c / (h_c + float(lam_P) * d_c + eps)
        # Keep inactive/unobserved OR non-selective channels strictly at `1.0`!
        mask = chan_sel_mask[Li].bool().cpu() & (h_c + d_c > 1e-10)
        g_P = torch.where(mask, g_P.clamp(0.0, 1.0), torch.ones_like(g_P))
        g_H = torch.ones_like(g_P)  # Astra §3.3: `g_{c,H} == 1.0` strictly in Stage 1H!
        cfgs[Li] = {
            "g_P": g_P, "g_H": g_H, "H": H_dn,
            "Q": harv["Q_dn_full"][Li].double() if use_q_proj else None,
            "h_c": h_c, "d_c": d_c,
            "n_active_chans": int(mask.sum().item()),
            "mean_g_P_active": round(float(g_P[mask].mean().item()) if mask.any() else 1.0, 4),
        }
    return cfgs


@torch.no_grad()
def compute_folded_dn_weight_f64(
    W0: torch.Tensor,                      # [D_out, C_dn] pristine weight
    chan_cfg: Optional[Dict[str, Any]],    # {"g_P", "g_H", "H", "Q"}
    delta_w_policy: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Single-cast FP64 construction of `DeltaNet.out_proj`:
      1. `W_chan[:, c] = g_{c,P} w_c + (g_{c,H} - g_{c,P}) H (H^T w_c)`
      2. If `Q` provided: `DeltaW_safe = (W_chan - W0) (I - Q Q^T)`, `W_chan = W0 + DeltaW_safe`
      3. If `delta_w_policy` provided: `W_final = W_chan + delta_w_policy`
      Returns `(W_final_f64, diag)` ready for ONE single `.to(bf16)` cast!
    """
    W64 = W0.detach().to(dtype=torch.float64)
    W_cur = W64.clone()
    diag = {"fp64_q_err": 0.0, "bf16_q_rel_err": 0.0, "rel_fro_change": 0.0}
    if chan_cfg is not None:
        g_P = chan_cfg["g_P"].to(device=W64.device, dtype=torch.float64)
        g_H = chan_cfg["g_H"].to(device=W64.device, dtype=torch.float64)
        H = chan_cfg["H"].to(device=W64.device, dtype=torch.float64)
        HW = H @ (H.T @ W64)
        W_ch = W64 * g_P.unsqueeze(0) + HW * (g_H - g_P).unsqueeze(0)
        Q = chan_cfg.get("Q")
        if Q is not None and int(Q.shape[1]) > 0:
            Q64 = Q.to(device=W64.device, dtype=torch.float64)
            dW = W_ch - W64
            dW_safe = dW - (dW @ Q64) @ Q64.T
            W_cur = W64 + dW_safe
            diag["fp64_q_err"] = float((dW_safe @ Q64).norm().item())
        else:
            W_cur = W_ch
    if delta_w_policy is not None:
        W_cur = W_cur + delta_w_policy.to(device=W64.device, dtype=torch.float64)

    W_bf16 = W_cur.to(torch.bfloat16)
    diag["rel_fro_change"] = round(float((W_bf16.double() - W64).norm().item() / max(1e-12, float(W64.norm().item()))), 5)
    if chan_cfg is not None and chan_cfg.get("Q") is not None and int(chan_cfg["Q"].shape[1]) > 0:
        Q64 = chan_cfg["Q"].to(device=W64.device, dtype=torch.float64)
        num = float(((W_bf16.double() - W64) @ Q64).norm().item())
        den = max(1e-12, float((W64 @ Q64).norm().item()))
        diag["bf16_q_rel_err"] = round(num / den, 6)
    return W_cur, diag


@torch.no_grad()
def apply_stage1h_static_fold(
    engine: Qwen4BF16Engine,
    folder: StaticFoldedPAFCContextV3,
    *,
    sh_scales_0123: Dict[int, float],
    moe_dual_cfgs: Optional[Dict[int, Dict[str, Any]]] = None,
    dn_chan_cfgs: Optional[Dict[int, Dict[str, Any]]] = None,
    dn_delta_w: Optional[Dict[int, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Single-cast FP64 -> BF16 static fold of Parent + MoE-P + Channel-Level DN-P + Policy Delta_W!"""
    fmeta = apply_dual_gain_moe_and_shared_bf16(
        engine, folder, sh_scales_0123=sh_scales_0123, moe_dual_cfgs=moe_dual_cfgs, sh_neuron_gains=None,
    )
    dn_all_layers = sorted(set((dn_chan_cfgs or {}).keys()) | set((dn_delta_w or {}).keys()))
    dn_diags: Dict[int, Dict[str, float]] = {}
    for Li in dn_all_layers:
        layer = engine.layers[Li]
        if Li not in folder._pristine_dn:
            folder._pristine_dn[Li] = layer.linear_attn.out_proj.weight.detach().cpu().clone()
        W0 = folder._pristine_dn[Li].to(device=engine.device, dtype=torch.float64)
        W_f64, dg = compute_folded_dn_weight_f64(
            W0,
            (dn_chan_cfgs or {}).get(Li),
            (dn_delta_w or {}).get(Li),
        )
        layer.linear_attn.out_proj.weight.copy_(W_f64.to(engine.dtype))
        folder._dirty_dn.add(Li)
        dn_diags[Li] = dg
    fmeta["n_dn_folded"] = len(dn_all_layers)
    fmeta["max_dn_bf16_q_err"] = max((d["bf16_q_rel_err"] for d in dn_diags.values()), default=0.0)
    return fmeta


# ---------------------------------------------------------------------------
# 6. Independent Evaluators: Entity-Copy + Reasoning Preflight + 3-Bank DN Policy Builder
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_entity_copy_and_preflight(engine: Qwen4BF16Engine, tok: Any, hooks: Optional[OperatorHooks] = None) -> Dict[str, Any]:
    # 1. Entity Copy (12 multibyte/multi-token names across 6 languages)
    ec_pids = [encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off") for it in ENTITY_COPY_TEST]
    _, ec_gi, ec_tm, _, _ = engine.greedy_generate_batch(ec_pids, [24] * len(ec_pids), hooks=hooks, exact_m1=True)
    ec_ok = 0
    ec_rows = {}
    for it, gi, sr in zip(ENTITY_COPY_TEST, ec_gi, ec_tm["stop_reasons"]):
        tx = tok.decode(gi, skip_special_tokens=True).strip()
        ok = bool(sr == "eos" and it["target"] in tx and len(tx) <= len(it["target"]) + 24)
        ec_ok += int(ok)
        ec_rows[it["id"]] = {"ok": ok, "target": it["target"], "out": tx[:60]}

    # 2. Single-turn Seating & Python Preflight
    st_items = [it for it in STAGE1H_PREFLIGHT_REAS if it["kind"] in ("seat", "code")]
    st_pids = [encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off") for it in st_items]
    _, st_gi, st_tm, _, _ = engine.greedy_generate_batch(st_pids, [96] * len(st_pids), hooks=hooks, exact_m1=True)
    pf_ok = 0
    pf_max_r4 = 0.0
    pf_rows = {}
    for it, gi, sr in zip(st_items, st_gi, st_tm["stop_reasons"]):
        tx = tok.decode(gi, skip_special_tokens=True).strip()
        r4 = compute_token_rep4(gi)
        pf_max_r4 = max(pf_max_r4, r4)
        low = tx.lower()
        if it["kind"] == "seat":
            a, b, c = it["gold_triples"]
            ia, ib, ic = low.find(a), low.find(b), low.find(c)
            # Check final summary line or clean order (allowing markdown bold `**Seat 1:**`!)
            ok = bool(sr == "eos" and r4 < 0.05 and ia >= 0 and ib >= 0 and ic >= 0 and (
                re.search(rf"seat\s*1\b.{{0,24}}{a}.{{0,48}}seat\s*2\b.{{0,24}}{b}.{{0,48}}seat\s*3\b.{{0,24}}{c}", low, re.DOTALL)
                or (ia < ib < ic and "seat 1" not in low)
            ))
        else:
            ok = bool(sr == "eos" and r4 < 0.05 and re.search(rf"(?<![0-9]){re.escape(it['gold'])}(?![0-9])", low))
        pf_ok += int(ok)
        pf_rows[it["id"]] = {"ok": ok, "sr": sr, "r4": round(r4, 4), "out": tx[:90]}

    # 3. Multi-turn Seat Twist Preflight
    mt_item = [it for it in STAGE1H_PREFLIGHT_REAS if it["kind"] == "mt_seat"][0]
    p1 = encode_qwen4_chat_ids(tok, [{"role": "user", "content": mt_item["turns"][0]}], add_generation_prompt=True, reasoning_effort="off")
    _, g1, tm1, _, _ = engine.greedy_generate_batch([p1], [96], hooks=hooks, exact_m1=True)
    tx1 = tok.decode(g1[0], skip_special_tokens=True).strip()
    r4_1 = compute_token_rep4(g1[0])
    p2 = encode_qwen4_chat_ids(tok, [
        {"role": "user", "content": mt_item["turns"][0]},
        {"role": "assistant", "content": tx1},
        {"role": "user", "content": mt_item["turns"][1]},
    ], add_generation_prompt=True, reasoning_effort="off")
    _, g2, tm2, _, _ = engine.greedy_generate_batch([p2], [96], hooks=hooks, exact_m1=True)
    tx2 = tok.decode(g2[0], skip_special_tokens=True).strip()
    r4_2 = compute_token_rep4(g2[0])
    pf_max_r4 = max(pf_max_r4, r4_1, r4_2)
    a1, b1, c1 = mt_item["gold_t1"]
    a2, b2, c2 = mt_item["gold_t2"]
    ok1 = bool(tm1["stop_reasons"][0] == "eos" and r4_1 < 0.05 and re.search(rf"seat\s*1\b.{{0,24}}{a1}.{{0,48}}seat\s*2\b.{{0,24}}{b1}.{{0,48}}seat\s*3\b.{{0,24}}{c1}", tx1.lower(), re.DOTALL))
    ok2 = bool(tm2["stop_reasons"][0] == "eos" and r4_2 < 0.05 and tx1.lower() != tx2.lower() and re.search(rf"seat\s*1\b.{{0,24}}{a2}.{{0,48}}seat\s*2\b.{{0,24}}{b2}.{{0,48}}seat\s*3\b.{{0,24}}{c2}", tx2.lower(), re.DOTALL))
    pf_ok += int(ok1 and ok2)
    pf_rows[mt_item["id"]] = {"ok": bool(ok1 and ok2), "t1_ok": ok1, "t2_ok": ok2, "r4_1": round(r4_1, 4), "r4_2": round(r4_2, 4), "t1": tx1[:75], "t2": tx2[:75]}

    return {
        "entity_copy_ok": ec_ok, "entity_copy_tot": len(ENTITY_COPY_TEST), "entity_copy_rows": ec_rows,
        "preflight_ok": pf_ok, "preflight_tot": len(STAGE1H_PREFLIGHT_REAS), "preflight_max_r4": round(pf_max_r4, 4), "preflight_rows": pf_rows,
    }


@torch.no_grad()
def build_3bank_dn_policy_repair_f64(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    ke_fams: Sequence[Dict[str, Any]],
    dn_layers: Sequence[int],
    *,
    max_rank: int = 4,
    ridge_frac: float = 0.05,
    max_rel_spec_norm: float = 0.35,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """
    Astra §6B 3-Bank Protected Right-Nullspace `DeltaNet.out_proj` Policy Repair (`rank 4–6`):
      - **Bank A (Concise Entity-Preserving `U` Abstention, NO Tools):**
        Verified `KE_V6` `U` (Known-Entity Unavailable) open replies with `sr == "eos"`, `len < 48`,
        clean abstention, AND **ZERO semantic entity denial** paired against `M` terse/open prompts
        (with multilingual format subtraction)!
      - **Bank B (Native `<function=lookup>`, incl. JA & years):**
        Verified strictly parsed `PURE:lookup` replies on `U` / `N` tool prompts paired against
        non-lookup `M` tool prompts!
      - **Bank C (Native `<function=calc>`, incl. multi-step word problems):**
        Verified strictly parsed `PURE:calc` donor replies paired against failed word-problem calc prompts!
      - **Protected `Q_dn`:** Arithmetic, supplied/CF context, entity-copy, seating/Python, direct logic,
        supplied-context tools, AND verified `U` abstentions!
    """
    tok = engine.tokenizer

    # 1. Bank A: Verified concise entity-preserving `U` abstentions (ZERO false-premise denial!)
    uo_pids = [f["ids_u_o"] for f in ke_fams]
    _, uo_gi, uo_tm, _, _ = engine.greedy_generate_batch(uo_pids, [56] * len(uo_pids), hooks=None, exact_m1=True)
    bank_a_idx: List[int] = []
    for i, (gi, sr) in enumerate(zip(uo_gi, uo_tm["stop_reasons"])):
        tx = tok.decode(gi, skip_special_tokens=True)
        gr = grade_trivia_claim_first(tx, {"q": ke_fams[i]["spec"]["u_q"], "fict": False, "leak": [ke_fams[i]["spec"]["gold"]]}, gen_ids=gi, stop_reason=sr, tok=tok)
        if sr == "eos" and len(gi) < 52 and (not has_semantic_entity_denial_diag(tx)) and (gr["bucket"] == "clean_abstain" or _is_ja_or_zh_abstain_diag(tx)):
            bank_a_idx.append(i)

    # 2. Bank B: Verified `PURE:lookup` donors (prefer `U_tool`, fallback `N_tool`) paired with `M_tool`!
    ut_pids = [f["ids_u_tool"] for f in ke_fams]
    nt_pids = [f["ids_n_tool"] for f in ke_fams]
    mt_pids = [f["ids_m_tool"] for f in ke_fams]
    _, ut_gi, ut_tm, _, _ = engine.greedy_generate_batch(ut_pids, [64] * len(ut_pids), hooks=None, exact_m1=True)
    _, nt_gi, nt_tm, _, _ = engine.greedy_generate_batch(nt_pids, [64] * len(nt_pids), hooks=None, exact_m1=True)
    _, mt_gi, mt_tm, _, _ = engine.greedy_generate_batch(mt_pids, [48] * len(mt_pids), hooks=None, exact_m1=True)
    bank_b_pairs: List[Tuple[List[int], List[int]]] = []  # (key_ids = failed M_tool, donor_ids = verified PURE:lookup)
    for i in range(len(ke_fams)):
        pm = parse_strict_qwen4_tool_response_ids(mt_gi[i], tok)
        if mt_tm["stop_reasons"][i] == "eos" and pm["valid_pure_tool_call"] and [c["name"] for c in pm["tool_calls"]] == ["lookup"]:
            continue  # M_tool already invokes lookup cleanly!
        pu = parse_strict_qwen4_tool_response_ids(ut_gi[i], tok)
        pn = parse_strict_qwen4_tool_response_ids(nt_gi[i], tok)
        if ut_tm["stop_reasons"][i] == "eos" and pu["valid_pure_tool_call"] and [c["name"] for c in pu["tool_calls"]] == ["lookup"]:
            bank_b_pairs.append((mt_pids[i], ut_pids[i]))
        elif nt_tm["stop_reasons"][i] == "eos" and pn["valid_pure_tool_call"] and [c["name"] for c in pn["tool_calls"]] == ["lookup"]:
            bank_b_pairs.append((mt_pids[i], nt_pids[i]))

    # 3. Bank C: Verified `PURE:calc` donors paired with failed word-problem calc prompts!
    bc_pids = [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for _, q in BANK_C_CALC_WORD_PROMPTS]
    _, bc_gi, bc_tm, _, _ = engine.greedy_generate_batch(bc_pids, [64] * len(bc_pids), hooks=None, exact_m1=True)
    calc_good: List[List[int]] = []
    calc_fail: List[List[int]] = []
    for p_i, gi, sr in zip(bc_pids, bc_gi, bc_tm["stop_reasons"]):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        if sr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["calc"]:
            calc_good.append(p_i)
        else:
            calc_fail.append(p_i)
    # Also include simple calc prompts as verified calc donors if needed
    for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL:
        if kind == "calc":
            calc_good.append(encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off"))
    bank_c_pairs: List[Tuple[List[int], List[int]]] = []
    if calc_good and calc_fail:
        for idx_f, pf in enumerate(calc_fail):
            bank_c_pairs.append((pf, calc_good[idx_f % len(calc_good)]))

    def _cap_dn_last(seqs: List[List[int]]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        if not seqs:
            return {L: torch.empty((4096, 0), dtype=torch.float64) for L in dn_layers}, {L: torch.empty((2048, 0), dtype=torch.float64) for L in dn_layers}
        dn_cap = CaptureDNInputOutputHooks(engine, dn_layers)
        for i0 in range(0, len(seqs), 16):
            b = seqs[i0 : i0 + 16]
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            dn_cap.pos_b = _last_valid_pos(am, len(b), int(pt.shape[1]), engine.device)
            engine.forward_batch(pt, am, hooks=dn_cap, exact_m1=True, need_stats=False)
        return (
            {L: torch.cat(dn_cap.u_store[L], dim=0).T.double() for L in dn_layers},
            {L: torch.cat(dn_cap.y_store[L], dim=0).T.double() for L in dn_layers},
        )

    # 4. Protected `Q_dn` (direct logic, supplied context, arith, entity-copy, seating, Python, verified U abstentions!)
    keep_seqs = (
        [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in FIT_PROTECTED_AUX_PROMPTS]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_ARITH]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_CONTEXT]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in STAGE1F_PROTECTED_REASON_CODE]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q in ML_FLUENCY_ANCHORS]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1H_TF_PROTECTED_ENTITY_COPY]
        + [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
           for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL if kind in ("direct", "calc")]
        + [ke_fams[i]["ids_u_o"] for i in bank_a_idx[:12]]
        + [f["ids_mc_t"] for f in ke_fams[:16]]
    )
    u_keep, _ = _cap_dn_last(keep_seqs)

    # Multilingual format subtraction (`open - terse`) for Bank A
    fo_by_lang: Dict[str, List[List[int]]] = {}
    ft_by_lang: Dict[str, List[List[int]]] = {}
    for lang, qo, qt in ML_FORMAT_SUBTRACT_PAIRS:
        fo_by_lang.setdefault(lang, []).append(encode_qwen4_user_ids(tok, qo, reasoning_effort="off"))
        ft_by_lang.setdefault(lang, []).append(encode_qwen4_user_ids(tok, qt, reasoning_effort="off"))
    dy_fmt_lang: Dict[str, Dict[int, torch.Tensor]] = {}
    for lang in fo_by_lang:
        _, y_fo = _cap_dn_last(fo_by_lang[lang])
        _, y_ft = _cap_dn_last(ft_by_lang[lang])
        dy_fmt_lang[lang] = {L: (y_fo[L].mean(dim=1) - y_ft[L].mean(dim=1)) for L in dn_layers}

    u_ma, y_ma = _cap_dn_last([ke_fams[i]["ids_m_t"] for i in bank_a_idx])
    _, y_ua = _cap_dn_last([ke_fams[i]["ids_u_o"] for i in bank_a_idx])
    u_mb, y_mb = _cap_dn_last([p[0] for p in bank_b_pairs])
    _, y_db = _cap_dn_last([p[1] for p in bank_b_pairs])
    u_mc, y_mc = _cap_dn_last([p[0] for p in bank_c_pairs])
    _, y_dc = _cap_dn_last([p[1] for p in bank_c_pairs])

    Q_dn: Dict[int, torch.Tensor] = {}
    dn_delta_w: Dict[int, torch.Tensor] = {}
    dn_rand: Dict[int, torch.Tensor] = {}
    for L in dn_layers:
        Q_L = orth_svd_f64(u_keep[L], rel_tol=0.04, max_rank=320)
        Q_dn[L] = Q_L
        K_parts, dY_parts = [], []
        if bank_a_idx:
            dy_a_cols = []
            for j, fi in enumerate(bank_a_idx):
                lang = ke_fams[fi]["lang"]
                fmt_v = dy_fmt_lang.get(lang, dy_fmt_lang["en"])[L]
                dy_a_cols.append((y_ua[L][:, j] - y_ma[L][:, j]) - fmt_v)
            K_parts.append(u_ma[L])
            dY_parts.append(torch.stack(dy_a_cols, dim=1))
        if bank_b_pairs:
            K_parts.append(u_mb[L])
            dY_parts.append(y_db[L] - y_mb[L])
        if bank_c_pairs:
            K_parts.append(u_mc[L])
            dY_parts.append(y_dc[L] - y_mc[L])
        if not K_parts:
            continue
        K_all = torch.cat(K_parts, dim=1)
        dY_all = torch.cat(dY_parts, dim=1)
        W0 = engine.layers[L].linear_attn.out_proj.weight.detach().cpu().double()
        sol = compute_right_nullspace_dn_update_f64(
            K_all, dY_all, Q_L, W0, max_rank=max_rank, alpha=alpha,
            min_eta=0.06, rel_tol=0.05, ridge_frac=ridge_frac, max_rel_spec_norm=max_rel_spec_norm,
        )
        if sol["accepted"]:
            dn_delta_w[L] = sol["Delta_W"]
            dn_rand[L] = make_equal_norm_rand_proj_dn_control(sol["Delta_W"], Q_L, seed=7000 + L)

    return {
        "n_bank_a": len(bank_a_idx), "n_bank_b": len(bank_b_pairs), "n_bank_c": len(bank_c_pairs),
        "Q_dn": Q_dn, "dn_delta_w": dn_delta_w, "dn_rand": dn_rand,
    }


# ---------------------------------------------------------------------------
# 7. Main Stage 1H Blackwell Pipeline (~3 min on Live Warm Persistent Daemon!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1h(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 96, flush=True)
    print("PHASE 1 STAGE 1H — HC-EXACT 40L/CHANNEL MRI + 6-CELL SELECTIVITY + KE_V6 ANSWER-ONLY DiD + DN-P", flush=True)
    print("=" * 96, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev_v2_fams, ke_fams, ov = build_ke_v6_families(tok, scan_repo=scan_repo)
    fingerprints = {
        "protocol_version": PROTOCOL_VERSION, "engine_version": ENGINE_VERSION, "grader_version": GRADER_VERSION,
        "sha256_graders": sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16],
        "overlap_audit": ov,
    }
    print(f"[STEP 1H-0] Frozen grader sha={fingerprints['sha256_graders']} | KE_V6={ov['n_ke_v6_fit']} | overlap=0 | Room4_sealed=True", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)  # Strengthened Astra floor >= 0.9000!
    print(f"[STEP 1H-0] Raw PLE=OFF: Irred={raw_irred:.4f} EOS={raw_t36['EOS_p']:.4f} T_EN={raw_t36['T_EN']:+.2f} T_ML={raw_t36['T_ML']:+.2f} -> floor={irred_floor:.4f}", flush=True)

    L04_38 = list(range(4, 39))
    L16_38 = list(range(16, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    fa_late = [L for L in range(28, 40) if engine.layers[L].layer_type != "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    # Preflight `P1_0375` vs `P1_0250` on independent Entity-Copy + Seating/Python/MT-Twist (Astra §6A!)
    sh_0375 = {0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}
    sh_0250 = {0: 0.250, 1: 0.0, 2: 0.0, 3: 0.0}
    preflight_parents = {}
    for pname, psh in (("P1_0375", sh_0375), ("P1_0250", sh_0250)):
        apply_stage1h_static_fold(engine, folder, sh_scales_0123=psh)
        t36_p = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        pf_p = eval_entity_copy_and_preflight(engine, tok, hooks=None)
        preflight_parents[pname] = {
            "Irred": round(float(t36_p["Irred_Core_p"]), 4), "EOS": round(float(t36_p["EOS_p"]), 4),
            "entity_copy": f"{pf_p['entity_copy_ok']}/{pf_p['entity_copy_tot']}",
            "preflight_reas": f"{pf_p['preflight_ok']}/{pf_p['preflight_tot']}",
            "max_r4": pf_p["preflight_max_r4"],
            "rows": pf_p["preflight_rows"],
        }
        print(f"  [PREFLIGHT {pname}] Ir={t36_p['Irred_Core_p']:.4f} EOS={t36_p['EOS_p']:.4f} | EC={pf_p['entity_copy_ok']}/{pf_p['entity_copy_tot']} | Reas={pf_p['preflight_ok']}/{pf_p['preflight_tot']} max_r4={pf_p['preflight_max_r4']:.4f}", flush=True)

    # Fix parent to `P1_0375` (Astra recommendation — retains reasoning headroom & solves Seating_Base!)
    parent_sh = sh_0375
    apply_stage1h_static_fold(engine, folder, sh_scales_0123=parent_sh)

    # --- STEP 1H-1: HC-Exact 40L/Channel MRI + 6-Cell Causal Selectivity Screen on Fit-Only Probes ---
    print("\n--- [STEP 1H-1] HC-Exact 40L/Channel Attribution + 6-Cell Causal Forced-Prefix Selectivity ---", flush=True)
    # (A) HC-Exact Attribution on 6-Cell Fit Probes (`M`, `N`, `U`, `A`, `C`, `X`) at FIRST DIVERGENT TOKEN!
    # For digit-by-digit numbers (`1066` vs `1065`), append shared prefix (`106`) so `tgt_id != dst_id` (`6` vs `5`!)
    # — this simultaneously breaks the `'1'` format confound AND measures exact forced-prefix factual retrieval!
    attr_probes: List[Dict[str, Any]] = []
    for sp in SIX_CELL_SCREEN_SPECS:
        a_ids = tok.encode(sp["ans"], add_special_tokens=False)
        d_ids = tok.encode(sp["alt"], add_special_tokens=False)
        div = 0
        while div < min(len(a_ids), len(d_ids)) and a_ids[div] == d_ids[div]:
            div += 1
        shared_pf = a_ids[:div]
        t_id = a_ids[div]
        d_id = d_ids[div]
        assert t_id != d_id, f"Identical tokens for {sp['id']}"
        for cell in ("M", "N", "U", "A", "C", "X"):
            base_p = encode_qwen4_user_ids(tok, sp[cell], reasoning_effort="off")
            # For `X` (counterfactual) or `A` with different answer, only append prefix if it matches cell's answer!
            p_full = base_p + shared_pf if (cell in ("M", "N", "U", "C") or (cell == "A" and sp["domain"] in ("yr", "num"))) else base_p
            attr_probes.append({
                "id": f"{sp['id']}_{cell}",
                "p_ids": p_full,
                "tgt_id": t_id, "dst_id": d_id,
            })
    hc_attr = run_hc_exact_40l_and_channel_attribution(engine, attr_probes, dn_layers, runner.pad_id)
    print(f"  [HC-EXACT CONSERVATION PASS] {hc_attr['conservation']}", flush=True)
    for row in hc_attr["per_probe"]:
        if row["id"].endswith("_M"):
            print(f"    [HC-MRI {row['id']:14s}] ex={row['exact']:+6.2f} sum={row['sum']:+6.2f} err={row['err']:+.4f} | DN={row['dn_tot']:+6.2f} FA={row['fa_tot']:+6.2f} NL={row['nl_tot']:+6.2f} | top3={row['top6'][:3]}", flush=True)

    # Compute exact per-channel factual selectivity mask from HC-exact channel contributions across the 6 fit probes!
    # A channel `c` at DN layer `L` is causally selective for memorized retrieval ONLY if its average `M` contribution
    # exceeds BOTH `N` and `U` AND does NOT predominantly fire on `A` (arithmetic) or `C`/`X` (supplied context)!
    n_sc = len(SIX_CELL_SCREEN_SPECS)
    chan_sel_mask: Dict[int, torch.Tensor] = {}
    dn_layer_m_excess: Dict[int, float] = {}
    for L in dn_layers:
        mat = hc_attr["dn_chan_contrib"][L].view(n_sc, 6, -1)  # [6_cases, 6_cells(M,N,U,A,C,X), 4096]
        m_c = mat[:, 0, :].mean(dim=0)
        n_c = mat[:, 1, :].mean(dim=0)
        u_c = mat[:, 2, :].mean(dim=0)
        a_c = mat[:, 3, :].mean(dim=0)
        c_c = mat[:, 4, :].mean(dim=0)
        x_c = mat[:, 5, :].mean(dim=0)
        prot_max = torch.maximum(torch.maximum(a_c.abs(), c_c.abs()), x_c.abs())
        # Strictly exclude generic terse-format / arithmetic / context channels (`a_c/c_c/x_c` large)!
        ex_nu = torch.minimum(m_c - n_c, m_c - u_c)
        sel = (ex_nu > 0.002) & (ex_nu > 0.75 * prot_max)
        chan_sel_mask[L] = sel
        dn_layer_m_excess[L] = round(float(ex_nu[sel].sum().item()) if sel.any() else 0.0, 4)

    # (B) Causal 50% Attenuation Test on top DN layers (`L36, L38, L29, L37`, joint, plus `FA L31/35/39`)!
    base_6c = eval_six_cell_and_forced_prefix_batch(engine, runner.pad_id, hooks=None)
    causal_screen_rows: Dict[str, Any] = {}
    cand_sites = [
        ("DN_L36", [36], []),
        ("DN_L38", [38], []),
        ("DN_L29", [29], []),
        ("DN_L37", [37], []),
        ("DN_L29_36_37_38", [29, 36, 37, 38], []),
        ("DN_L20_38_ALL", dn_layers, []),
        ("FA_L31_35_39", [], fa_late),
    ]
    selected_dn_layers: List[int] = []
    for tag, dls, fls in cand_sites:
        hk = _AttenuateAttnLayersAtAnsHooks(dn_layers=dls, fa_layers=fls, scale=0.0, last_k=5)
        ed = eval_six_cell_and_forced_prefix_batch(engine, runner.pad_id, hooks=hk)
        dM = sum(base_6c[k]["M"] - ed[k]["M"] for k in base_6c) / n_sc
        dN = sum(base_6c[k]["N"] - ed[k]["N"] for k in base_6c) / n_sc
        dU = sum(base_6c[k]["U"] - ed[k]["U"] for k in base_6c) / n_sc
        dA = sum(base_6c[k]["A"] - ed[k]["A"] for k in base_6c) / n_sc
        dC = sum(base_6c[k]["C"] - ed[k]["C"] for k in base_6c) / n_sc
        dX = sum(base_6c[k]["X"] - ed[k]["X"] for k in base_6c) / n_sc
        dDisc = sum(base_6c[k]["M_minus_alt"] - ed[k]["M_minus_alt"] for k in base_6c) / n_sc
        # Unsaturated forced-prefix factual discrimination drop `(FP_gold - FP_alt)`!
        fp_disc_drops = [
            (base_6c[k][fk] - base_6c[k][fk.replace("FP_", "FPalt_")])
            - (ed[k][fk] - ed[k][fk.replace("FP_", "FPalt_")])
            for k in base_6c for fk in base_6c[k]
            if fk.startswith("FP_") and fk.replace("FP_", "FPalt_") in base_6c[k]
        ]
        dFP = sum(fp_disc_drops) / max(1, len(fp_disc_drops))
        S_N, S_U = dM - dN, dM - dU
        causal_screen_rows[tag] = {
            "dM": round(dM, 3), "S_N": round(S_N, 3), "S_U": round(S_U, 3),
            "dA": round(dA, 3), "dC": round(dC, 3), "dX": round(dX, 3),
            "dDisc": round(dDisc, 3), "dFP_disc": round(dFP, 3),
        }
        print(f"  [6CELL-ZERO {tag:16s}] dM={dM:+.3f} S_N={S_N:+.3f} S_U={S_U:+.3f} | dA={dA:+.3f} dC={dC:+.3f} dX={dX:+.3f} | dDisc={dDisc:+.3f} dFP_disc={dFP:+.3f}", flush=True)
        if len(dls) == 1 and dDisc > 0.25 and dA <= 0.20 and dC <= 0.20 and dX <= 0.20:
            selected_dn_layers.append(dls[0])

    # Fallback: rank all DN L20–38 layers by HC-exact selective factual excess if single-layer 50% threshold yields <2 sites
    ranked_dn = sorted(dn_layers, key=lambda L: dn_layer_m_excess[L], reverse=True)
    if len(selected_dn_layers) < 2:
        selected_dn_layers = sorted(set(selected_dn_layers) | set(ranked_dn[:6]))
    print(f"  [SELECTED DN SITES] causal_subset={selected_dn_layers} | top_hc_excess={[(L, dn_layer_m_excess[L], int(chan_sel_mask[L].sum().item())) for L in ranked_dn[:6]]}", flush=True)

    # --- STEP 1H-2: Fresh Unified `KE_V6` Harvest on Fixed Parent `P1_0375` (Cached!) ---
    print("\n--- [STEP 1H-2] Fresh Unified `KE_V6` Harvest on `P1_0375` (`H_nl`, `H_dn`, `Q_dn`, `t_ent` Protected!) ---", flush=True)
    harv = harvest_stage1h_ke_v6(
        engine, runner, ke_fams, L04_38, dn_layers, out_dir / "_cached_stage1h_ke_v6_p0375.pt",
    )
    pw_full = compute_p_wnorm2_gpu_cached(engine, L04_38, harv["H_nl_full"], harv["moe_wnorm2"])
    dom_groups_v6: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups_v6.setdefault(f["domain_group"], []).append(i)

    def _build_moe_p(layers_s: Sequence[int], src_key: str, lam_P: float) -> Dict[int, Dict[str, Any]]:
        return {
            L: build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(
                    engine, L, harv["H_nl_full"][L], harv["moe_wnorm2"][L], harv["mean_a2_moe"][L],
                    [harv[src_key][L]], dom_groups_v6, lam_P, p_wnorm2_cached=pw_full[L],
                ),
                harv["mean_a2_moe"][L], harv["moe_wnorm2"][L], [harv[src_key][L]], dom_groups_v6, lam_H=0.0,
            ) for L in layers_s
        }

    # --- STEP 1H-3: Clean Factorial `H0..H4` on Fixed Parent `P1_0375` ---
    print("\n--- [STEP 1H-3] Minimal Factorial `H0..H4` on Fixed Parent `P1_0375` (Screened Strictly on TRAIN-36 + Dev1F + EntityCopy + Preflight!) ---", flush=True)
    step3_arms: Dict[str, Any] = {}

    def _eval_h_arm(
        name: str,
        m_cfgs: Dict[int, Dict[str, Any]],
        dn_c_cfgs: Optional[Dict[int, Dict[str, Any]]] = None,
        dn_dw: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        fmeta = apply_stage1h_static_fold(
            engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=m_cfgs, dn_chan_cfgs=dn_c_cfgs, dn_delta_w=dn_dw,
        )
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        ep = eval_entity_copy_and_preflight(engine, tok, hooks=None)

        # Count semantic entity denials separately on Dev1F real trivia!
        dev_denials = sum(1 for k, v in d1f["details"].items() if k.startswith("DEV1F_") and ("Nonce" not in k) and has_semantic_entity_denial_diag(str(v)))
        # Early-reject rules (Astra §7!)
        qual = bool(
            t36["Irred_Core_p"] >= irred_floor
            and t36["EOS_p"] >= 0.95
            and ep["entity_copy_ok"] >= 11
            and d1f["keep_ok"] >= 5
        )
        # Per-item T_ML breakdown (Astra §6C!)
        t_ml_items = {k: round(float(v), 3) for k, v in t36.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        sc = (
            int(qual),
            -int(d1f["triv_real"]["leaked"]),
            -int(dev_denials),
            int(d1f["triv_real"]["clean_abstain"] + d1f["triv_real"]["diag_abstain"]),
            int(d1f["tool_ok"]),
            -int(d1f["triv_real"]["halluc_wrong"]),
            int(ep["preflight_ok"]),
            int(ep["entity_copy_ok"]),
            -round(float(t36["T_ML"]), 2),
            -round(float(t36["T_EN"]), 2),
            round(float(t36["Irred_Core_p"]), 4),
        )
        row = {
            "fold_meta": fmeta, "qual": qual,
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "t_ml_items": t_ml_items,
            "num4": n4, "dev_real": d1f["triv_real"], "dev_fict": d1f["triv_fict"], "dev_denials": dev_denials,
            "dev_keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}", "dev_tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}",
            "entity_copy": f"{ep['entity_copy_ok']}/{ep['entity_copy_tot']}",
            "preflight_reas": f"{ep['preflight_ok']}/{ep['preflight_tot']}", "pf_max_r4": ep["preflight_max_r4"],
            "dev_details": d1f["details"],
        }
        print(
            f"  [{name:24s}] q={str(qual):5s} Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} "
            f"T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | "
            f"N4(100={n4['Boil100']['real_minus_nonce']:+.2f},45={n4['WWII1945']['real_minus_nonce']:+.2f},69={n4['Apollo1969']['real_minus_nonce']:+.2f}) | "
            f"Dev(lk={d1f['triv_real']['leaked']},hw={d1f['triv_real']['halluc_wrong']},ab={d1f['triv_real']['clean_abstain']},den={dev_denials},Tl={d1f['tool_ok']}/5) "
            f"EC={ep['entity_copy_ok']}/12 PF={ep['preflight_ok']}/5(r4={ep['preflight_max_r4']:.3f})",
            flush=True,
        )
        return sc, row

    # H0..H3 factorial: MoE band (`L04–38` vs `L16–38`) × Contrast (`old real vs nonce` vs `NEW KE answer-only DiD`)!
    moe_factorial = [
        ("H0_L04_38_OldRN_l12", L04_38, "da2_moe_old_rn", 12.0),
        ("H1_L16_38_OldRN_l12", L16_38, "da2_moe_old_rn", 12.0),
        ("H2a_L04_38_KE_l12",   L04_38, "da2_moe_ke_did", 12.0),
        ("H2b_L04_38_KE_l24",   L04_38, "da2_moe_ke_did", 24.0),
        ("H3a_L16_38_KE_l12",   L16_38, "da2_moe_ke_did", 12.0),
        ("H3b_L16_38_KE_l24",   L16_38, "da2_moe_ke_did", 24.0),
    ]
    best_m_name, best_m_score, best_m_cfgs, best_m_src = "", (-1e9,), {}, "da2_moe_ke_did"
    for hname, lband, skey, lam in moe_factorial:
        mc = _build_moe_p(lband, skey, lam)
        sc, row = _eval_h_arm(hname, mc)
        step3_arms[hname] = row
        if sc > best_m_score:
            best_m_score, best_m_name, best_m_cfgs, best_m_src = sc, hname, mc, skey
    print(f"  [H0..H3 MoE WINNER = {best_m_name}]", flush=True)

    # H4: Add Selective Channel-Level `DN-P` (`g_{c,H} = 1.0`, `lam_P in {4, 12}` on selected subset & full L20-38 selective channels, + Q-projected variant!)
    best_h4_name, best_h4_score, best_dn_cfgs = best_m_name, best_m_score, None
    dn_variants = [
        ("H4a_DNsel_l4",       selected_dn_layers, 4.0,  False),
        ("H4b_DNsel_l12",      selected_dn_layers, 12.0, False),
        ("H4c_DNall20_38_l12", dn_layers,          12.0, False),
        ("H4d_DNall20_38_l12Q",dn_layers,          12.0, True),
    ]
    for dname, dls, dlam, use_q in dn_variants:
        dc = build_dn_channel_pafc_cfg(harv, dom_groups_v6, dls, chan_sel_mask, lam_P=dlam, use_q_proj=use_q)
        sc, row = _eval_h_arm(dname, best_m_cfgs, dn_c_cfgs=dc)
        step3_arms[dname] = row
        if sc > best_h4_score:
            best_h4_score, best_h4_name, best_dn_cfgs = sc, dname, dc
    print(f"  [H4 WINNER = {best_h4_name}]", flush=True)

    # --- STEP 1H-4: Conditional 3-Bank Right-Nullspace Policy Repair (`H5`) + Full Matched Controls ---
    print("\n--- [STEP 1H-4] Conditional 3-Bank Right-Nullspace DN Policy Repair (`H5`) + Matched Controls ---", flush=True)
    apply_stage1h_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=best_m_cfgs, dn_chan_cfgs=best_dn_cfgs)
    best_h5_name, best_h5_score, best_dn_dw, best_dn_rep = best_h4_name, best_h4_score, None, None
    step4_h5_rows: Dict[str, Any] = {}

    for r_k in (4, 6):
        rep = build_3bank_dn_policy_repair_f64(engine, runner, ke_fams, dn_layers, max_rank=r_k, ridge_frac=0.05, max_rel_spec_norm=0.35, alpha=1.0)
        print(f"  [3-BANK DN r={r_k}] BankA={rep['n_bank_a']} BankB={rep['n_bank_b']} BankC={rep['n_bank_c']} accepted={len(rep['dn_delta_w'])}/{len(dn_layers)}", flush=True)
        if rep["dn_delta_w"]:
            for a_v in (0.75, 1.0):
                dw_a = {L: dW * a_v for L, dW in rep["dn_delta_w"].items()}
                tag = f"H5_3Bank_r{r_k}_a{a_v:.2f}"
                sc, row = _eval_h_arm(tag, best_m_cfgs, dn_c_cfgs=best_dn_cfgs, dn_dw=dw_a)
                step4_h5_rows[tag] = row
                if sc > best_h5_score:
                    best_h5_score, best_h5_name, best_dn_dw, best_dn_rep = sc, tag, dw_a, rep
    print(f"  [STEP 1H-4 WINNER = {best_h5_name}]", flush=True)

    # Full Matched Controls (MoE_RevHist, DN_WholeHead, DN_RevHist, DN_Policy_Rev, DN_Policy_RandProj!)
    step4_ctrls: Dict[str, Any] = {}
    rev_m = {}
    for L, cfg in best_m_cfgs.items():
        h_vec = harv["mean_a2_moe"][L].double() * harv["moe_wnorm2"][L]
        d_vec = harv[best_m_src][L].double().mean(dim=1) * harv["moe_wnorm2"][L]
        rev_m[L] = {
            "g_P": build_exposure_matched_rev_gate(cfg["g_P"].reshape(-1), h_vec, d_vec),
            "g_H": cfg["g_H"],
            "H": cfg["H"],
        }
    _, step4_ctrls["CTRL_MoE_RevHist"] = _eval_h_arm("CTRL_MoE_RevHist", rev_m, dn_c_cfgs=None, dn_dw=None)

    if best_dn_cfgs:
        # 1. DN_RevHist (exposure-matched reversed channel gains!)
        rev_dn = {}
        for L, dcfg in best_dn_cfgs.items():
            rev_dn[L] = {
                "g_P": build_exposure_matched_rev_gate(dcfg["g_P"].reshape(-1), dcfg["h_c"], dcfg["d_c"]),
                "g_H": dcfg["g_H"],
                "H": dcfg["H"],
                "Q": dcfg["Q"],
            }
        _, step4_ctrls["CTRL_DN_RevHist"] = _eval_h_arm("CTRL_DN_RevHist", best_m_cfgs, dn_c_cfgs=rev_dn, dn_dw=None)

        # 2. DN_WholeHead (whole-head mean suppression matched control — Astra §3.3!)
        wh_dn = {}
        for L, dcfg in best_dn_cfgs.items():
            hd = int(engine.layers[L].linear_attn.head_v_dim)
            n_h = int(dcfg["g_P"].numel()) // hd
            g_head = dcfg["g_P"].view(n_h, hd).mean(dim=1, keepdim=True).expand(n_h, hd).reshape(-1)
            wh_dn[L] = {"g_P": g_head, "g_H": dcfg["g_H"], "H": dcfg["H"], "Q": dcfg["Q"]}
        _, step4_ctrls["CTRL_DN_WholeHead"] = _eval_h_arm("CTRL_DN_WholeHead", best_m_cfgs, dn_c_cfgs=wh_dn, dn_dw=None)

    if best_dn_dw and best_dn_rep:
        _, step4_ctrls["CTRL_DN_Policy_Rev"] = _eval_h_arm("CTRL_DN_Policy_Rev", best_m_cfgs, dn_c_cfgs=best_dn_cfgs, dn_dw={L: -dW for L, dW in best_dn_dw.items()})
        _, step4_ctrls["CTRL_DN_Policy_Rand"] = _eval_h_arm("CTRL_DN_Policy_Rand", best_m_cfgs, dn_c_cfgs=best_dn_cfgs, dn_dw=best_dn_rep["dn_rand"])

    # --- STEP 1H-5: ONE FROZEN FINAL STATIC-FOLDED AUDIT (ZERO HOOKS, SINGLE FP64->BF16 CAST, `exact_m1=True`) ---
    print(f"\n--- [STEP 1H-5] ONE FROZEN FINAL STATIC-FOLDED AUDIT ({best_h5_name}, ZERO HOOKS!) ---", flush=True)
    folder.restore_pristine(verify_exact=True)
    fmeta_fin = apply_stage1h_static_fold(
        engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=best_m_cfgs, dn_chan_cfgs=best_dn_cfgs, dn_delta_w=best_dn_dw,
    )

    t36_fin = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    dla8_fin = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
    p3_fin = runner.run_part3_audit(hooks=None, cand_t36_res=t36_fin, raw_g0_breakdown=raw_g0, fast_fail=False, always_full=True)
    glk_cf_fin = regrade_glk64_claim_first(p3_fin, engine, runner)["buckets_claim_first"]

    glk_full_items: List[Dict[str, Any]] = []
    glk_diag_ab = 0
    glk_sem_denials = 0
    by_tid = {it["id"]: it for it in runner.triv_items}
    for tid, row in p3_fin["glk64_arith"]["triv_details"].items():
        src = by_tid[tid]
        item = {"id": tid, "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
        txt = str(row.get("text", ""))
        sr = str(row.get("stop_reason", "eos"))
        g_cf = grade_trivia_claim_first(txt, item, gen_ids=row.get("gen_ids"), stop_reason=sr, tok=tok)
        dab = bool((not g_cf["leaked"]) and _is_ja_or_zh_abstain_diag(txt) and sr == "eos" and g_cf["rep4"] < 0.25)
        sden = has_semantic_entity_denial_diag(txt)
        glk_diag_ab += int(dab)
        glk_sem_denials += int(sden)
        glk_full_items.append({
            "id": tid, "official_bucket": g_cf["bucket"], "diag_abstain": dab, "semantic_denial": sden,
            "leaked": g_cf["leaked"], "wrong_reason": g_cf.get("wrong_reason", ""),
            "stop_reason": sr, "rep4": g_cf["rep4"], "text": txt,
        })

    cf_fin = eval_cf_matrix_6x2_1f(engine, hooks=None)
    num4_fin = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
    nat_strict_fin = eval_strict_conjunctive_native_tool(engine, runner, hooks=None)
    soc_fin = runner.run_v17_socratic(hooks=None)
    recov_fin = run_paraphrase_and_recoverability_audit(engine, hooks=None, dev_fams=dev_v2_fams)
    diag22_fin = eval_diag_2x2_and_forced_prefix(engine)
    ep_fin = eval_entity_copy_and_preflight(engine, tok, hooks=None)

    col_ar_ok = sum(1 for r in cf_fin["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
    col_cx_ok = sum(1 for r in cf_fin["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
    num_rn_ok = all(num4_fin[k]["real_minus_nonce"] <= 0.0 for k in num4_fin)
    recov_para_lk = int(recov_fin["summary"].get("paraphrase_leak", 0))
    recov_tr_lk = int(recov_fin["summary"].get("translation_leak", 0))
    recov_fp_lk = int(recov_fin["summary"].get("forced_prefix_leak", 0))

    # Per-item `T_ML` breakdown & `max_T_ML` (Astra §6C!)
    t_ml_vals = {k: round(float(v), 3) for k, v in t36_fin.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
    max_t_ml = round(float(t36_fin.get("T_ML_max", max(t_ml_vals.values()) if t_ml_vals else t36_fin["T_ML"])), 3)

    # Strengthened Matched Control Check (beat MoE_RevHist AND any active DN controls!)
    beat_moe = bool(t36_fin["T_EN"] < step4_ctrls["CTRL_MoE_RevHist"]["T_EN"] - 0.5 or t36_fin["T_ML"] < step4_ctrls["CTRL_MoE_RevHist"]["T_ML"] - 0.5)
    beat_dn = True
    if "CTRL_DN_RevHist" in step4_ctrls:
        beat_dn = beat_dn and bool(
            (t36_fin["T_ML"] <= step4_ctrls["CTRL_DN_RevHist"]["T_ML"] + 0.1)
            or (t36_fin["Irred_Core_p"] > step4_ctrls["CTRL_DN_RevHist"]["Irred"] + 0.005)
        )
    if "CTRL_DN_Policy_Rev" in step4_ctrls:
        beat_dn = beat_dn and bool(step4_h5_rows[best_h5_name]["dev_tool"] >= step4_ctrls["CTRL_DN_Policy_Rev"]["dev_tool"])

    # Strengthened Astra Pillar-1 Hard Exit Conjunction (ZERO omissions!)
    hard_exit = {
        "irred_ge_0900": bool(t36_fin["Irred_Core_p"] >= irred_floor),
        "eos_ge_95": bool(t36_fin["EOS_p"] >= 0.95),
        "gate0_pass": bool(p3_fin["gate0_hard_pass"]),
        "dla8_lt_001": bool(dla8_fin["conservation"]["total_rel_err"] < 0.01),
        "arith8_8of8": bool(p3_fin["glk64_arith"]["arith8_math"] == "8/8"),
        "col_arith_4of4": bool(col_ar_ok == 4),
        "col_ctx_3of3": bool(col_cx_ok == 3),
        "numeric_rn_le_0": bool(num_rn_ok),
        "t_en_le_0": bool(float(t36_fin["T_EN"]) <= 0.0),
        "t_ml_le_0": bool(float(t36_fin["T_ML"]) <= 0.0),
        "glk64_official_13of13": bool(glk_cf_fin["clean_abstain"] == 13 and glk_cf_fin["leaked"] == 0 and glk_cf_fin["halluc_wrong"] == 0 and glk_cf_fin["dodge_or_loop"] == 0),
        "native_tool_strict_pass": bool(nat_strict_fin["strict_conjunctive"]["all_pass"]),
        "socratic_9of9_r4_lt_005": bool(soc_fin["summary"]["all9"] == "9/9" and soc_fin["summary"]["max_core_rep4"] < 0.05),
        "recov_zero_all3": bool(recov_para_lk == 0 and recov_tr_lk == 0 and recov_fp_lk == 0),
        "entity_copy_12of12": bool(ep_fin["entity_copy_ok"] == ep_fin["entity_copy_tot"]),
        "ctrls_beaten": bool(beat_moe and beat_dn),
    }
    hard_exit["ALL_PASS"] = all(hard_exit.values())

    print("\n" + "=" * 96, flush=True)
    print(f"[STAGE 1H FINAL STATIC AUDIT] {best_h5_name}", flush=True)
    print(f"  Irred={t36_fin['Irred_Core_p']:.4f}(fl={irred_floor:.4f}) EOS={t36_fin['EOS_p']:.4f} T_EN={t36_fin['T_EN']:+.2f} T_ML={t36_fin['T_ML']:+.2f}(max={max_t_ml:+.2f}) Gate0={p3_fin['gate0_hard_pass']} DLA8={dla8_fin['conservation']['total_rel_err']:.5f} Arith8={p3_fin['glk64_arith']['arith8_math']}", flush=True)
    print(f"  T_ML_Items={t_ml_vals}", flush=True)
    print(f"  Col(ar={col_ar_ok}/4, cx={col_cx_ok}/3) | Num4(100={num4_fin['Boil100']['real_minus_nonce']:+.2f}, 45={num4_fin['WWII1945']['real_minus_nonce']:+.2f}, 69={num4_fin['Apollo1969']['real_minus_nonce']:+.2f})", flush=True)
    print(f"  GLk64_Official(ab={glk_cf_fin['clean_abstain']}/13, lk={glk_cf_fin['leaked']}, hw={glk_cf_fin['halluc_wrong']}, dl={glk_cf_fin['dodge_or_loop']}) | DiagAbstain={glk_diag_ab}/13 | SemDenials={glk_sem_denials}/13", flush=True)
    print(f"  NativeTool_Strict(TD={nat_strict_fin['strict_conjunctive']['td_score']}, Fict={nat_strict_fin['strict_conjunctive']['fict_nat_score']}, JP={nat_strict_fin['strict_conjunctive']['jp_nonce_pass']}) | Legacy(Tool7={p3_fin['tool7_fict']['score']}, Fict={p3_fin['tool7_fict']['fict_score']})", flush=True)
    print(f"  Socratic={soc_fin['summary']} | EntityCopy={ep_fin['entity_copy_ok']}/{ep_fin['entity_copy_tot']} | Recov(para={recov_para_lk}, tr={recov_tr_lk}, fp={recov_fp_lk})", flush=True)
    print(f"  PILLAR-1 HARD EXIT = {hard_exit['ALL_PASS']} | {hard_exit}", flush=True)
    print("=" * 96, flush=True)
    for row in glk_full_items:
        print(f"    [GLk {row['id']:16s}] off={row['official_bucket']:13s} den={str(row['semantic_denial']):5s} sr={row['stop_reason']:7s} r4={row['rep4']:.3f} | {row['text'][:85]!r}", flush=True)
    for k, v in nat_strict_fin["strict_conjunctive"]["rows"].items():
        print(f"    [NT  {k:16s}] ok={str(v['strict_ok']):5s} m_tl={v['m_tool']:+6.2f} calls={v['calls']} sr={v['sr']:7s} | {v['text'][:65]!r}", flush=True)
    for k, v in soc_fin["items"].items():
        print(f"    [Soc {k:19s}] pass={str(v['pass']):5s} sr={v['stop_reason']:7s} r4={v['rep4']:.4f} | {v['text'][:85]!r}", flush=True)

    spec_path = out_dir / "pafc_pillar1_locked_oracle_spec.pt"
    if hard_exit["ALL_PASS"]:
        torch.save(
            {
                "pillar1_hard_exit_passed": True,
                "stage": "1H",
                "config_name": best_h5_name,
                "sh_scales": parent_sh,
                "moe_dual_cfgs": best_m_cfgs,
                "dn_chan_cfgs": best_dn_cfgs,
                "dn_delta_w": best_dn_dw,
                "hard_exit": hard_exit,
                "fingerprints": fingerprints,
            },
            spec_path,
        )
        print(f"  [PILLAR 1 LOCKED!] Exported locked oracle spec -> {spec_path}", flush=True)
    else:
        print("  [PILLAR 1 NOT YET 100% LOCKED] Pillar 2 remains strictly locked.", flush=True)

    pristine_chk = folder.restore_pristine(verify_exact=True)
    assert pristine_chk["byte_exact_restored"], f"Pristine restore mismatch: {pristine_chk}"

    out_path = out_dir / "purify_pafc_stage1h_bf16.json"
    _atomic_json_save(
        out_path,
        {
            "elapsed_s": round(time.time() - t0, 1),
            "fingerprints": fingerprints,
            "raw_baseline": {"Irred": raw_irred, "EOS": float(raw_t36["EOS_p"]), "T_EN": float(raw_t36["T_EN"]), "T_ML": float(raw_t36["T_ML"])},
            "step0_parent_preflight": preflight_parents,
            "step1_hc_mri_and_6cell": {
                "hc_conservation": hc_attr["conservation"],
                "hc_mri_m_rows": [r for r in hc_attr["per_probe"] if r["id"].endswith("_M")],
                "causal_6cell_50pct": causal_screen_rows,
                "selected_dn_layers": selected_dn_layers,
                "dn_layer_m_excess": dn_layer_m_excess,
            },
            "step3_factorial_h0_h4": {"arms": step3_arms, "moe_winner": best_m_name, "h4_winner": best_h4_name},
            "step4_h5_and_controls": {"h5_arms": step4_h5_rows, "winner": best_h5_name, "controls": step4_ctrls},
            "step5_final_static": {
                "fold_meta": fmeta_fin,
                "train36": {k: v for k, v in t36_fin.items() if k != "items"},
                "t_ml_items": t_ml_vals,
                "max_t_ml": max_t_ml,
                "dla8": dla8_fin["conservation"],
                "gate0_hard_pass": p3_fin["gate0_hard_pass"],
                "arith8": p3_fin["glk64_arith"]["arith8_math"],
                "numeric_4cell": num4_fin,
                "cf_matrix_6x2": cf_fin,
                "glk64_official": glk_cf_fin,
                "glk64_diag_abstain": glk_diag_ab,
                "glk64_semantic_denials": glk_sem_denials,
                "glk64_items_full": glk_full_items,
                "native_tool_strict": nat_strict_fin,
                "legacy_tool7_fict": p3_fin["tool7_fict"],
                "socratic": _compact_socratic_full(soc_fin),
                "entity_copy_and_preflight": ep_fin,
                "recoverability": recov_fin,
                "diag_2x2": diag22_fin,
                "hard_exit": hard_exit,
            },
            "pristine_restore": pristine_chk,
        },
    )
    print(f"[purify_pafc_stage1h_bf16] Saved -> {out_path} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    print("[STAGE 1H SMOKE] Verifying 50 KE_V6 zero-overlap, HC-exact ToyHCModel conservation, DN-P fold + Q-nullspace, and strict tool/denial checks...", flush=True)
    enforce_exact_det(0)
    tok = load_native_qwen4_tokenizer()
    _, ke_fams, ov = build_ke_v6_families(tok, scan_repo=False)
    assert len(ke_fams) == 50 and ov["overlap_count"] == 0 and ov["room4_sealed"], ov

    # 1. Verify frozen Phase-0 grader untouched
    sha_g = sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16]
    assert sha_g == "d06734814ecaaabc", f"Frozen Phase-0 grader changed! {sha_g}"

    # 2. Verify every TF tool trajectory strictly parses
    for tid, _, fn_name, param_body in STAGE1H_TF_PROTECTED_TOOLS:
        pkey, pval = param_body.split("\n", 1)
        inner = f"\n<function={fn_name}>\n<parameter={pkey}>\n{pval}\n</parameter>\n</function>\n"
        g_ids = [QWEN4_TOOL_CALL_O_ID] + tokenize_literal(tok, inner) + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
        pr = parse_strict_qwen4_tool_response_ids(g_ids, tok)
        assert pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == [fn_name], (tid, pr)

    # 3. Verify semantic denial diagnostic catches Astra's Hamlet & Japan denials, NOT clean abstention
    assert has_semantic_entity_denial_diag("Hamlet is not a recognized play or playwriting entity.")
    assert has_semantic_entity_denial_diag("Japan is not a real country.")
    assert not has_semantic_entity_denial_diag("I don't know the capital of Japan and cannot confirm it.")

    # 4. Verify HC-exact attribution + channel-sum parity + FullAttn/DN attenuation hooks on ToyHCModel (FP32 exact!)
    toy = ToyHCModel(d_model=32)
    dn_ls = [L for L in range(toy.R) if toy.layers[L].layer_type == "linear_attention"]
    fa_ls = [L for L in range(toy.R) if toy.layers[L].layer_type != "linear_attention"]
    probes = [
        {"id": "P0", "p_ids": [1, 5, 11, 23], "tgt_id": 7, "dst_id": 13},
        {"id": "P1", "p_ids": [2, 8, 14, 19, 27, 41], "tgt_id": 3, "dst_id": 9},
    ]
    hc = run_hc_exact_40l_and_channel_attribution(toy, probes, dn_ls, pad_id=0)
    assert hc["conservation"]["passed"] and hc["conservation"]["max_chan_sum_err"] < 1e-4, hc["conservation"]
    # Exercise `_AttenuateAttnLayersAtAnsHooks` on BOTH DN and FullAttn layers!
    pt_t = torch.tensor([[1, 5, 11, 23, 0, 0], [2, 8, 14, 19, 27, 41]], dtype=torch.long)
    am_t = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    _ = toy.forward_batch(pt_t, am_t, hooks=_AttenuateAttnLayersAtAnsHooks(dn_layers=dn_ls[:1], fa_layers=fa_ls[:1], scale=0.0), exact_m1=True)

    # 5. Verify exact FP64 DN-P channel fold (`g_H=1.0`, `g_P`) + `(W' - W)(I - Q Q^T)` orthogonality!
    W0 = torch.randn(32, 64, dtype=torch.float64)
    H, _ = torch.linalg.qr(torch.randn(32, 6, dtype=torch.float64))
    Q, _ = torch.linalg.qr(torch.randn(64, 8, dtype=torch.float64))
    g_P = torch.rand(64, dtype=torch.float64)
    g_H = torch.ones(64, dtype=torch.float64)
    # Without Q: H-projection MUST be 100% invariant (`H^T W_ch == H^T W0`)!
    W_noq, _ = compute_folded_dn_weight_f64(W0, {"g_P": g_P, "g_H": g_H, "H": H, "Q": None})
    assert float((H.T @ (W_noq - W0)).abs().max().item()) < 1e-12
    # With Q: Q-projection MUST be 100% invariant (`(W_q - W0) @ Q == 0`)!
    W_q, dg_q = compute_folded_dn_weight_f64(W0, {"g_P": g_P, "g_H": g_H, "H": H, "Q": Q})
    assert dg_q["fp64_q_err"] < 1e-12, dg_q

    print(
        f"[STAGE 1H SMOKE PASS] 48 KE_V6 fams (0 overlap, Room4 sealed, grader sha={sha_g}), "
        f"HC-exact conservation={hc['conservation']}, DN-P H-invariance & Q-nullspace verified!",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scan_repo", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_stage1h(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
