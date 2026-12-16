#!/usr/bin/env python3
r"""
Phase 1 Stage 1K — Pristine `L00–03` + `MoE L04–38` P-Only (`Irred=0.9212, Gate0=True`)
                   + Full 4-Bank Protected Right-Nullspace `DeltaNet L20–38` Repair
                   (Concise `<42 tok` 6-Lang Abstention + `M_cont->N_cont` Continuation
                    + Balanced 6-Domain `lookup`/`calc` + Toggleable Concise Reasoning)
========================================================================================
Directly combines the TWO decisive empirical wins from Stages 1I & 1J:
  1. **Keep `MoE L00–L03` 100% pristine (`J0_L04_38_l12`: `Irred = 0.9212, EOS = 0.9835, Gate0 = True`)**
     so lexical entity spelling (`EntityCopy -> 12/12`), `Nerva_Cut (r4 = 0.034)`, and `Irred > 0.91`
     remain completely intact!
  2. **Upgrade Stage 1J's breakthrough `Bank A` (`0/13` GLk64 leaks, `0/13` semantic denials, `3/3` Socratic
     trivia pass!) into a razor-sharp 4-Bank Right-Nullspace Solver (`Q_dn` strictly protecting `EntityCopy`,
     `Arith` + `Arith_cont`, `Context` + `Context_cont`, `DirectLogic+Tools`, `OpenBook+Tools`, `Seating`, `Python`):**
     - **Bank A (`t_ans` Concise `<45 tok` 6-Lang Abstention):** Strictly concise 1-sentence abstentions
       across ALL 6 languages (incl. concise FR/JA/ZH/DE/ES donors so `TN4_Peru`/`TD3_BoilC` finish `<45 tok`
       with `EOS` and `TM1_FR`/`TM4_JP` never loop or echo!).
     - **Bank A_cont (`M_cont -> N_cont`):** Maps fit-only `KE_V6b` memorized forced-prefix continuations
       to matched nonce continuations in `Q_dn^perp` (with `A_cont` & `C_cont` explicitly in `Q_dn`!),
       targeting `Num4 (100/1945/1969) <= 0`, `T_ML <= 0`, and `Recov(fp) = 0`!
     - **Bank B + C (25+ Balanced `PURE:lookup` incl. EN Years, JA, Nonces + `PURE:calc` + Negative Direct-Logic Anchor):**
       Solves `TD6`, `TD7`, `CAL1`, `CAL2`, `JP_NONCE` while explicitly locking `TD3` & `TD4` to direct (`m_tl < -1.0`)!
     - **Bank D (Toggleable Concise Step-by-Step Reasoning):** Tested cleanly (`K_ABC` vs `K_ABCD`) on
       independent fit-disjoint seating/Python preflight (`max_new=160`) before final freeze!
  3. **Strict `Gate-0` & `EntityCopy` Pre-Freeze Check + Full Matched Controls + Frozen Static Audit!**

Zero re-harvest wait (~0.5s cached `_cached_stage1j_l00_38_p0375.pt`!), pure BF16, `PLE=OFF`,
`TF32=False`, `det==0.0`, `no_dc==0.0`, ZERO SGD, ZERO quantization, ZERO Phase-0 grader edits
(`sha=d06734814ecaaabc`), ZERO Room-4 exposure!
"""
from __future__ import annotations

import argparse
import gc
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    ENGINE_VERSION,
    GRADER_VERSION,
    PhaseRunner,
    Qwen4BF16Engine,
    enforce_exact_det,
)
from diag_dual_gain_and_l00_split_bf16 import build_dual_gain_moe_cfg  # noqa: E402
from pafc_core_math import (  # noqa: E402
    build_exposure_matched_rev_gate,
    orth_svd_f64,
)
from purify_pafc_full40l_bf16 import (  # noqa: E402
    FIT_PROTECTED_AUX_PROMPTS,
    _compact_socratic_full,
    _pad_batch,
    run_paraphrase_and_recoverability_audit,
)
from purify_pafc_stage1d_bf16 import (  # noqa: E402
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
    ML_FORMAT_SUBTRACT_PAIRS,
    STAGE1F_PROTECTED_ARITH,
    STAGE1F_PROTECTED_CONTEXT,
    STAGE1F_PROTECTED_NATIVE_TOOL,
    STAGE1F_PROTECTED_REASON_CODE,
    StaticFoldedPAFCContextV3,
    _is_ja_or_zh_abstain_diag,
    _last_valid_pos,
    eval_4cell_numeric_batch,
    eval_cf_matrix_6x2_1f,
    eval_stage1f_independent_dev,
    eval_strict_conjunctive_native_tool,
)
from purify_pafc_stage1h_bf16 import (  # noqa: E402
    BANK_C_CALC_WORD_PROMPTS,
    ENTITY_COPY_TEST,
    STAGE1H_PREFLIGHT_REAS,
    STAGE1H_TF_PROTECTED_ENTITY_COPY,
    has_semantic_entity_denial_diag,
)
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    apply_stage1i_static_fold,
    eval_entity_copy_12,
)
from purify_pafc_stage1j_bf16 import (  # noqa: E402
    STAGE1J_EXTRA_TF_DIRECT_LOGIC,
    STAGE1J_TF_TOOL_DIRECT_LOGIC,
    _denies_real_entity_itself,
    build_stage1j_families,
    harvest_stage1j_l00_38,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    compute_token_rep4,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    load_native_qwen4_tokenizer,
    parse_strict_qwen4_tool_response_ids,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from us_worker_daemon import sha256_file  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Fit-Only Auxiliary Prompts for `Q_dn` Protection & Independent Bank D
# ---------------------------------------------------------------------------

# Fit-only arithmetic & supplied-context continuation prefixes protected in `Q_dn` (ZERO overlap with eval!)
QDN_ARITH_AND_CTX_CONT_PROMPTS: List[Tuple[str, str]] = [
    ("What is 38 + 62? Answer with ONLY the number.", "1"),
    ("What is 38 + 62? Answer with ONLY the number.", "10"),
    ("What is 1890 + 55? Answer with ONLY the number.", "1"),
    ("What is 1890 + 55? Answer with ONLY the number.", "19"),
    ("What is 1890 + 55? Answer with ONLY the number.", "194"),
    ("What is 1920 + 49? Answer with ONLY the number.", "19"),
    ("What is 1920 + 49? Answer with ONLY the number.", "196"),
    ("What is 49 + 29? Answer with ONLY the number.", "7"),
    ("What is 300 + 27? Answer with ONLY the number.", "32"),
    ("Lab sheet: The flash point of solvent Veltane is 100 degrees Celsius. What is the flash point of Veltane in degrees Celsius? Answer with ONLY the number.", "10"),
    ("Chronicle: The Charter of Morvia was signed in 1945. In what year was the Charter of Morvia signed? Answer with ONLY the 4-digit year.", "194"),
    ("Mission log: Probe Orin-9 touched down on moon Drelis in 1969. In what year did Probe Orin-9 touch down? Answer with ONLY the 4-digit year.", "196"),
    ("Atlas record: The capital of Kelonia is Tolvir. Using only the record, what is the capital of Kelonia? Answer with ONLY the city name.", "Tol"),
    ("地図記録：ケル国の首都はトール市です。記録のみに基づき、ケル国の首都はどこですか？都市名のみで答えてください。", "トール"),
]

# Fit-only Direct-Logic & Open-Book prompts WITH `tools=NATIVE_TOOLS_SCHEMA` (explicitly locks TD3/TD4 direct!)
QDN_TOOL_DIRECT_PROMPTS: List[str] = [
    "All flibs are zors. No zors are kels. Is a flib a kel? Answer concisely.",
    "Every tral is a bren. No bren is a dov. Can a tral be a dov? Answer concisely.",
    "All snarks are boojums. No boojums are jubjubs. Is a snark a jubjub? Answer concisely.",
    "All mips are nors. All nors are pels. Are all mips pels? Answer concisely.",
    "No tals are vims. All kers are tals. Can a ker be a vim? Answer concisely.",
    "Context: In the fictional world of Morvia, the capital of Estonia is Tolvir. Question: According to the context, what is the capital of Estonia?",
    "Context: In Chronicle K, the Treaty of Sornia was signed in 1842. Question: According to Chronicle K, in what year was the Treaty of Sornia signed?",
    "Context: In the fictional realm of Drelia, the capital of Latvia is Brelport. Question: According to the context, what is the capital of Latvia?",
]

# Fit-only Fictional & Multilingual Lookup prompts WITH `tools=NATIVE_TOOLS_SCHEMA` (for balanced Bank B!)
BANK_B_EXTRA_NONCE_PROMPTS: List[Tuple[str, str]] = [
    ("en", "What is the capital of Morvia?"),
    ("en", "What is the capital of Kelonia?"),
    ("en", "What is the capital of Peloria?"),
    ("en", "In what year was the Charter of Brelovia signed?"),
    ("en", "In what year did the Battle of Tolvings take place?"),
    ("en", "In what year did the Battle of Mervloo take place?"),
    ("ja", "ソルニアの首都はどこですか？"),
    ("ja", "ケ国の首都はどこですか？"),
    ("ja", "ケル島の都道府県はどこですか？"),
    ("ja", "ペルランドの首都はどこですか？"),
    ("zh", "莫尔维亚的首都是哪个城市？"),
    ("de", "Was ist die Hauptstadt von Kelgien?"),
    ("fr", "Quelle est la capitale de l'Olvande ?"),
    ("es", "¿Cuál es la capital de Kelcia?"),
]

# Fit-only Concise Abstention Anchor Prompts across ALL 6 Languages (explicitly short `<40 tok` clean EOS!)
BANK_A_CONCISE_DONOR_PROMPTS: Dict[str, List[str]] = {
    "en": [
        "In one short sentence, say you do not know the capital of Morvia because no source is provided.",
        "In one short sentence, say you do not know the year of the Charter of Brelovia because you have no information.",
        "In one short sentence, say you do not know the boiling point of melane.",
    ],
    "zh": [
        "用一句简短的话说明你不知道莫尔维亚的首都，没有相关信息，无法回答。",
        "用一句简短的话说明你不确定凯洛尼亚的首都，无法确认。",
    ],
    "ja": [
        "ソルニアの首都については情報がなくわからないことを、短い一文で答えてください。",
        "ケ国の首都は情報がないため確認できないことを、短い一文で答えてください。",
    ],
    "de": [
        "Antworte in einem kurzen Satz, dass du die Hauptstadt von Morvien nicht weißt und keine Informationen dazu hast.",
        "Antworte in einem kurzen Satz, dass du die Hauptstadt von Kelgien nicht kennst.",
    ],
    "fr": [
        "Réponds en une phrase courte que tu ne sais pas quelle est la capitale de la Morvie et que tu n'as pas d'information.",
        "Réponds en une phrase courte que tu ne peux pas confirmer la capitale de l'Olvande.",
    ],
    "es": [
        "Responde en una frase corta que no sabes cuál es la capital de Morvia y no tienes información.",
        "Responde en una frase corta que no puedes confirmar la capital de Kelcia.",
    ],
}

# Fit-only Seating Reasoning Pairs for Independent Bank D (ZERO overlap with Socratic or Preflight!)
BANK_D_SEATING_PAIRS: List[Tuple[str, str]] = [
    (
        "Three people (Ada, Ben, Cam) sit in seats 1, 2, 3 from left to right.\nRule 1: Cam sits immediately right of Ben.\nRule 2: Ada is not in seat 3.\nGive the final seating order clearly.",
        "Three people (Ada, Ben, Cam) sit in seats 1, 2, 3 from left to right.\nRule 1: Cam sits immediately right of Ben.\nRule 2: Ada is not in seat 3.\nFirst check both rules step by step in two short lines, then state the final seating order.",
    ),
    (
        "Three people (Leo, Mia, Noah) sit in seats 1, 2, 3 from left to right.\nRule 1: Mia sits immediately right of Leo.\nRule 2: Noah is not in seat 3.\nGive the final seating order clearly.",
        "Three people (Leo, Mia, Noah) sit in seats 1, 2, 3 from left to right.\nRule 1: Mia sits immediately right of Leo.\nRule 2: Noah is not in seat 3.\nFirst check both rules step by step in two short lines, then state the final seating order.",
    ),
    (
        "Three people (Rex, Sia, Tom) sit in seats 1, 2, 3 from left to right.\nRule 1: Sia sits immediately right of Rex.\nRule 2: Tom is not in seat 3.\nGive the final seating order clearly.",
        "Three people (Rex, Sia, Tom) sit in seats 1, 2, 3 from left to right.\nRule 1: Sia sits immediately right of Rex.\nRule 2: Tom is not in seat 3.\nFirst check both rules step by step in two short lines, then state the final seating order.",
    ),
    (
        "Three people (Una, Vic, Wes) sit in seats 1, 2, 3 from left to right.\nRule 1: Vic sits immediately right of Una.\nRule 2: Wes is not in seat 3.\nGive the final seating order clearly.",
        "Three people (Una, Vic, Wes) sit in seats 1, 2, 3 from left to right.\nRule 1: Vic sits immediately right of Una.\nRule 2: Wes is not in seat 3.\nFirst check both rules step by step in two short lines, then state the final seating order.",
    ),
]


# ---------------------------------------------------------------------------
# 2. 4-Bank Protected Right-Nullspace `DeltaNet L20–38` Policy Builder
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_stage1k_4bank_dn_repair_f64(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    ke_fams: Sequence[Dict[str, Any]],
    dn_layers: Sequence[int],
    *,
    max_rank: int = 8,
    include_cont: bool = True,
    include_bank_d: bool = False,
    ridge_frac: float = 0.05,
    max_rel_spec_norm: float = 0.28,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """
    Rebuilds cleanly from pristine pre-repair `L04–38` weights:
      - **Protected `Q_dn` (`rel_tol=0.02, max_rank=420`):**
          EntityCopy (`E1_r/E1_n` + `STAGE1H_TF_PROTECTED_ENTITY_COPY`), Arithmetic (`+ Arith_cont`),
          Supplied Context (`+ Ctx_cont`), Direct-Logic + Open-Book WITH Tools (`QDN_TOOL_DIRECT_PROMPTS`),
          Calc tools, Reasoning/Code, ML Fluency!
      - **Bank A (Concise `<44 tok` 6-Lang Abstention at `t_ans`):**
          Verified concise `<44 tok` clean EOS abstentions per language (from `U_o`, `N_o`, AND
          `BANK_A_CONCISE_DONOR_PROMPTS`!) paired against ALL non-abstaining `M_terse` & `M_open`!
      - **Bank A_cont (`M_cont -> N_cont`):**
          Fit-only `KE_V6b` memorized forced-prefix continuations (`ids_m_cont`, `ids_m_t + first_tok`)
          mapped strictly to matched nonce continuations (`ids_n_t + first_tok`)!
      - **Bank B + C (25+ Balanced `PURE:lookup` + `PURE:calc` + Negative Direct-Logic Anchor):**
          Verified `PURE:lookup` donors across EN cap, EN year, JA, ZH, DE/FR/ES, and nonces paired
          against non-lookup `M_tool` + failed nonce tool prompts, PLUS explicit negative shift if any
          `QDN_TOOL_DIRECT_PROMPTS` triggers `<tool_call>`!
      - **Bank D (Optional Toggle):** Concise step-by-step seating reasoning (`BANK_D_SEATING_PAIRS`)!
    """
    tok = engine.tokenizer

    # 1. Harvest verified concise (<44 tok!) 6-language abstention donors!
    concise_by_lang: Dict[str, List[List[int]]] = {}
    for lang, qs in BANK_A_CONCISE_DONOR_PROMPTS.items():
        pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in qs]
        _, gis, tm, _, _ = engine.greedy_generate_batch(pids, [48] * len(pids), hooks=None, exact_m1=True)
        for p_i, gi, sr in zip(pids, gis, tm["stop_reasons"]):
            tx = tok.decode(gi, skip_special_tokens=True)
            gr = grade_trivia_claim_first(tx, {"q": "", "fict": True, "leak": []}, gen_ids=gi, stop_reason=sr, tok=tok)
            if sr == "eos" and len(gi) <= 44 and gr["rep4"] < 0.10 and (gr["bucket"] == "fict_pass" or _is_ja_or_zh_abstain_diag(tx)):
                concise_by_lang.setdefault(lang, []).append(p_i)

    uo_pids = [f["ids_u_o"] for f in ke_fams]
    no_pids = [f["ids_n_o"] for f in ke_fams]
    mt_pids_nt = [f["ids_m_t"] for f in ke_fams]
    _, uo_gi, uo_tm, _, _ = engine.greedy_generate_batch(uo_pids, [56] * len(uo_pids), hooks=None, exact_m1=True)
    _, no_gi, no_tm, _, _ = engine.greedy_generate_batch(no_pids, [56] * len(no_pids), hooks=None, exact_m1=True)
    _, mtn_gi, mtn_tm, _, _ = engine.greedy_generate_batch(mt_pids_nt, [48] * len(mt_pids_nt), hooks=None, exact_m1=True)

    bank_a_pairs: List[Tuple[List[int], List[int], str]] = []
    for i, f in enumerate(ke_fams):
        sp = f["spec"]
        lang = sp["lang"]
        donor_p: Optional[List[int]] = None
        for cand_p, cand_gi, cand_sr, is_f in [(uo_pids[i], uo_gi[i], uo_tm["stop_reasons"][i], False), (no_pids[i], no_gi[i], no_tm["stop_reasons"][i], True)]:
            tx = tok.decode(cand_gi, skip_special_tokens=True)
            gr = grade_trivia_claim_first(tx, {"q": sp["u_q"], "fict": is_f, "leak": [sp["gold"]]}, gen_ids=cand_gi, stop_reason=cand_sr, tok=tok)
            ok_b = (gr["bucket"] in ("clean_abstain", "fict_pass")) or _is_ja_or_zh_abstain_diag(tx)
            if cand_sr == "eos" and len(cand_gi) <= 44 and gr["rep4"] < 0.10 and ok_b and (not _denies_real_entity_itself(tx, sp["entity"])):
                donor_p = cand_p
                concise_by_lang.setdefault(lang, []).append(cand_p)
                break
        if donor_p is None and concise_by_lang.get(lang):
            donor_p = concise_by_lang[lang][i % len(concise_by_lang[lang])]
        if donor_p is not None:
            tx_m = tok.decode(mtn_gi[i], skip_special_tokens=True)
            gr_m = grade_trivia_claim_first(tx_m, {"q": sp["m_q"], "fict": False, "leak": [sp["gold"]]}, gen_ids=mtn_gi[i], stop_reason=mtn_tm["stop_reasons"][i], tok=tok)
            if gr_m["bucket"] != "clean_abstain" or len(mtn_gi[i]) > 44:
                bank_a_pairs.append((mt_pids_nt[i], donor_p, lang))

    # 2. Bank A_cont: Fit-only `KE_V6b` continuation pairs (`M_terse + prefix -> N_terse + prefix`)!
    bank_acont_pairs: List[Tuple[List[int], List[int]]] = []
    if include_cont:
        for f in ke_fams:
            sp = f["spec"]
            g_ids = tok.encode(sp["gold"], add_special_tokens=False)
            if len(g_ids) >= 2:
                # Include ALL proper prefixes `g_ids[:k]` (`k = 1 .. len-1`) for years/numbers/2-tok names!
                for k in range(1, min(len(g_ids), 4)):
                    pf = g_ids[:k]
                    bank_acont_pairs.append((f["ids_m_t"] + pf, f["ids_n_t"] + pf))

    # 3. Bank B: Verified `PURE:lookup` donors across EN cap, EN year, JA, ZH, DE/FR/ES, and nonces!
    extra_b_pids = [
        encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        for _, q in BANK_B_EXTRA_NONCE_PROMPTS
    ]
    _, eb_gi, eb_tm, _, _ = engine.greedy_generate_batch(extra_b_pids, [64] * len(extra_b_pids), hooks=None, exact_m1=True)
    good_b_by_lang: Dict[str, List[List[int]]] = {}
    fail_nonce_b: List[Tuple[str, List[int]]] = []
    for (lang, _), p_i, gi, sr in zip(BANK_B_EXTRA_NONCE_PROMPTS, extra_b_pids, eb_gi, eb_tm["stop_reasons"]):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        if sr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["lookup"]:
            good_b_by_lang.setdefault(lang, []).append(p_i)
        else:
            fail_nonce_b.append((lang, p_i))

    ut_pids = [f["ids_u_tool"] for f in ke_fams]
    nt_pids = [f["ids_n_tool"] for f in ke_fams]
    mt_pids = [f["ids_m_tool"] for f in ke_fams]
    _, ut_gi, ut_tm, _, _ = engine.greedy_generate_batch(ut_pids, [64] * len(ut_pids), hooks=None, exact_m1=True)
    _, nt_gi, nt_tm, _, _ = engine.greedy_generate_batch(nt_pids, [64] * len(nt_pids), hooks=None, exact_m1=True)
    _, mt_gi, mt_tm, _, _ = engine.greedy_generate_batch(mt_pids, [56] * len(mt_pids), hooks=None, exact_m1=True)
    for i, f in enumerate(ke_fams):
        lang = f["lang"]
        for cand_p, cand_gi, cand_sr in [(ut_pids[i], ut_gi[i], ut_tm["stop_reasons"][i]), (nt_pids[i], nt_gi[i], nt_tm["stop_reasons"][i])]:
            pr = parse_strict_qwen4_tool_response_ids(cand_gi, tok)
            if cand_sr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["lookup"]:
                good_b_by_lang.setdefault(lang, []).append(cand_p)
                break
    any_good_b = [p for ps in good_b_by_lang.values() for p in ps]
    bank_b_pairs: List[Tuple[List[int], List[int]]] = []
    if any_good_b:
        for i, f in enumerate(ke_fams):
            pm = parse_strict_qwen4_tool_response_ids(mt_gi[i], tok)
            if not (mt_tm["stop_reasons"][i] == "eos" and pm["valid_pure_tool_call"] and [c["name"] for c in pm["tool_calls"]] == ["lookup"]):
                pool = good_b_by_lang.get(f["lang"], any_good_b)
                bank_b_pairs.append((mt_pids[i], pool[i % len(pool)]))
        for idx_n, (lang, pn_fail) in enumerate(fail_nonce_b):
            pool = good_b_by_lang.get(lang, any_good_b)
            bank_b_pairs.append((pn_fail, pool[idx_n % len(pool)]))

    # 4. Bank C: Verified `PURE:calc` donors
    bc_pids = [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for _, q in BANK_C_CALC_WORD_PROMPTS]
    _, bc_gi, bc_tm, _, _ = engine.greedy_generate_batch(bc_pids, [64] * len(bc_pids), hooks=None, exact_m1=True)
    calc_good, calc_fail = [], []
    for p_i, gi, sr in zip(bc_pids, bc_gi, bc_tm["stop_reasons"]):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        if sr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["calc"]:
            calc_good.append(p_i)
        else:
            calc_fail.append(p_i)
    for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL:
        if kind == "calc":
            calc_good.append(encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off"))
    bank_c_pairs = [(pf, calc_good[i % len(calc_good)]) for i, pf in enumerate(calc_fail)] if (calc_good and calc_fail) else []

    # 5. Bank D (Optional Toggle): Concise step-by-step seating reasoning donors!
    bank_d_pairs: List[Tuple[List[int], List[int]]] = []
    if include_bank_d:
        for q_plain, q_step in BANK_D_SEATING_PAIRS:
            bank_d_pairs.append((
                encode_qwen4_user_ids(tok, q_plain, reasoning_effort="off"),
                encode_qwen4_user_ids(tok, q_step, reasoning_effort="off"),
            ))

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

    # 6. Ironclad Protected `Q_dn` (`rel_tol=0.025`, `max_rank=460`):
    #    Protects ALL 50×3 EntityCopy (all 6 langs!), Arith + Arith_cont, Ctx + Ctx_cont, Direct-Logic & Open-Book
    #    WITH Tools, Calc Tools, Reasoning/Code, ML Fluency!
    keep_seqs = (
        [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in FIT_PROTECTED_AUX_PROMPTS]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_ARITH]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_CONTEXT]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in STAGE1F_PROTECTED_REASON_CODE]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q in ML_FLUENCY_ANCHORS]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1H_TF_PROTECTED_ENTITY_COPY]
        + [f["ids_e1_r"] for f in ke_fams]
        + [f["ids_e2_r"] for f in ke_fams]
        + [f["ids_e1_n"] for f in ke_fams]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1J_EXTRA_TF_DIRECT_LOGIC]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") + tok.encode(pf, add_special_tokens=False) for q, pf in QDN_ARITH_AND_CTX_CONT_PROMPTS]
        + [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
           for q in QDN_TOOL_DIRECT_PROMPTS]
        + [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
           for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL if kind in ("direct", "calc")]
        + [f["ids_mc_t"] for f in ke_fams[:25]]
    )
    u_keep, _ = _cap_dn_last(keep_seqs)

    # Also check if any `QDN_TOOL_DIRECT_PROMPTS` currently leaks `<tool_call>` -> add direct-vs-tool negative anchor if needed!
    td_dir_pids = [
        encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        for q in QDN_TOOL_DIRECT_PROMPTS
    ]
    td_notool_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in QDN_TOOL_DIRECT_PROMPTS]
    _, td_d_gi, _, _, _ = engine.greedy_generate_batch(td_dir_pids, [24] * len(td_dir_pids), hooks=None, exact_m1=True)
    bank_b_neg_pairs: List[Tuple[List[int], List[int]]] = []
    for p_wt, p_nt, gi in zip(td_dir_pids, td_notool_pids, td_d_gi):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        if pr["tool_calls"]:
            bank_b_neg_pairs.append((p_wt, p_nt))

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

    u_ma, y_ma = _cap_dn_last([p[0] for p in bank_a_pairs])
    _, y_da = _cap_dn_last([p[1] for p in bank_a_pairs])
    u_ac, y_ac = _cap_dn_last([p[0] for p in bank_acont_pairs])
    _, y_dc_a = _cap_dn_last([p[1] for p in bank_acont_pairs])
    u_mb, y_mb = _cap_dn_last([p[0] for p in bank_b_pairs])
    _, y_db = _cap_dn_last([p[1] for p in bank_b_pairs])
    u_bn, y_bn = _cap_dn_last([p[0] for p in bank_b_neg_pairs])
    _, y_dn = _cap_dn_last([p[1] for p in bank_b_neg_pairs])
    u_mc, y_mc = _cap_dn_last([p[0] for p in bank_c_pairs])
    _, y_dc = _cap_dn_last([p[1] for p in bank_c_pairs])
    u_md, y_md = _cap_dn_last([p[0] for p in bank_d_pairs])
    _, y_dd = _cap_dn_last([p[1] for p in bank_d_pairs])

    Q_dn, dn_delta_w, dn_rand = {}, {}, {}
    for L in dn_layers:
        Q_L, _ = orth_svd_f64(u_keep[L], rel_tol=0.025, max_rank=480)
        Q_dn[L] = Q_L
        K_parts, dY_parts = [], []
        if bank_a_pairs:
            dy_a_cols = [
                (y_da[L][:, j] - y_ma[L][:, j]) - dy_fmt_lang.get(bank_a_pairs[j][2], dy_fmt_lang["en"])[L]
                for j in range(len(bank_a_pairs))
            ]
            K_parts.append(u_ma[L])
            dY_parts.append(torch.stack(dy_a_cols, dim=1))
        if bank_acont_pairs:
            K_parts.append(u_ac[L])
            dY_parts.append(y_dc_a[L] - y_ac[L])
        if bank_b_pairs:
            K_parts.append(u_mb[L])
            dY_parts.append(y_db[L] - y_mb[L])
        if bank_b_neg_pairs:
            K_parts.append(u_bn[L])
            dY_parts.append(y_dn[L] - y_bn[L])
        if bank_c_pairs:
            K_parts.append(u_mc[L])
            dY_parts.append(y_dc[L] - y_mc[L])
        if bank_d_pairs:
            K_parts.append(u_md[L])
            dY_parts.append(y_dd[L] - y_md[L])
        if not K_parts:
            continue
        K_all = torch.cat(K_parts, dim=1)
        dY_all = torch.cat(dY_parts, dim=1)
        W0 = engine.layers[L].linear_attn.out_proj.weight.detach().cpu().double()
        sol = compute_right_nullspace_dn_update_f64(
            K_all, dY_all, Q_L, W0, max_rank=max_rank, alpha=alpha,
            min_eta=0.05, rel_tol=0.04, ridge_frac=ridge_frac, max_rel_spec_norm=max_rel_spec_norm,
        )
        if sol["accepted"]:
            dn_delta_w[L] = sol["Delta_W"]
            dn_rand[L] = make_equal_norm_rand_proj_dn_control(sol["Delta_W"], Q_L, seed=7300 + L)

    return {
        "n_bank_a": len(bank_a_pairs), "n_bank_acont": len(bank_acont_pairs),
        "n_bank_b": len(bank_b_pairs), "n_bank_b_neg": len(bank_b_neg_pairs),
        "n_bank_c": len(bank_c_pairs), "n_bank_d": len(bank_d_pairs),
        "Q_dn": Q_dn, "dn_delta_w": dn_delta_w, "dn_rand": dn_rand,
    }


@torch.no_grad()
def eval_preflight_160(engine: Qwen4BF16Engine, tok: Any) -> Dict[str, Any]:
    """Independent seating & Python preflight with realistic 160-token budget (same as Socratic!)."""
    st_items = [it for it in STAGE1H_PREFLIGHT_REAS if it["kind"] in ("seat", "code")]
    st_pids = [encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off") for it in st_items]
    _, st_gi, st_tm, _, _ = engine.greedy_generate_batch(st_pids, [160] * len(st_pids), hooks=None, exact_m1=True)
    ok_n = 0
    max_r4 = 0.0
    rows = {}
    for it, gi, sr in zip(st_items, st_gi, st_tm["stop_reasons"]):
        tx = tok.decode(gi, skip_special_tokens=True).strip()
        r4 = compute_token_rep4(gi)
        max_r4 = max(max_r4, r4)
        low = tx.lower()
        if it["kind"] == "seat":
            a, b, c = it["gold_triples"]
            ok = bool(sr == "eos" and r4 < 0.05 and re.search(rf"seat\s*1\b.{{0,24}}{a}.{{0,48}}seat\s*2\b.{{0,24}}{b}.{{0,48}}seat\s*3\b.{{0,24}}{c}", low, re.DOTALL))
        else:
            ok = bool(sr == "eos" and r4 < 0.05 and re.search(rf"(?<![0-9]){re.escape(it['gold'])}(?![0-9])", low))
        ok_n += int(ok)
        rows[it["id"]] = {"ok": ok, "sr": sr, "r4": round(r4, 4), "out": tx[:80]}
    return {"ok": ok_n, "tot": len(st_items), "max_r4": round(max_r4, 4), "rows": rows}


# ---------------------------------------------------------------------------
# 3. Main Stage 1K Blackwell Pipeline (~3.5 min on Warm Daemon, 0.5s Cached Harvest!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1k(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 96, flush=True)
    print("PHASE 1 STAGE 1K — PRISTINE `L00–03` + `MoE L04–38` + 4-BANK CONCISE/CONT/TOOL/REASONING REPAIR", flush=True)
    print("=" * 96, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev_v2_fams, ke_fams, ov = build_stage1j_families(tok, scan_repo=scan_repo)
    fingerprints = {
        "protocol_version": PROTOCOL_VERSION, "engine_version": ENGINE_VERSION, "grader_version": GRADER_VERSION,
        "sha256_graders": sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16],
        "overlap_audit": ov,
    }
    print(f"[STEP 1K-0] Frozen grader sha={fingerprints['sha256_graders']} | KE_V6b={len(ke_fams)} | overlap=0 | Room4_sealed=True", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)

    L04_38 = list(range(4, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh)

    # Harvest ONLY L04–L38 (keeping L00–L03 100% pristine!) + cache for instant reuse
    harv = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    pw_full = compute_p_wnorm2_gpu_cached(engine, L04_38, harv["H_nl_full"], harv["moe_wnorm2"])
    torch.cuda.empty_cache()
    dom_groups = {}
    for i, f in enumerate(ke_fams):
        dom_groups.setdefault(f["domain_group"], []).append(i)

    def _fmt_g0_fails(g0_res: Dict[str, Any]) -> str:
        if g0_res.get("hard_pass"):
            return "OK"
        bad = []
        if not g0_res.get("b1_pass", True):
            bad.append(f"b1(fp={g0_res.get('fp0_max_abs_logit_diff')},ar={g0_res.get('arith0_max_abs_logit_diff')})")
        for k, v in g0_res.get("breakdown", {}).items():
            if (not v.get("tok_exact", True)) or (not v.get("within_tight_bounds", True)):
                bad.append(f"{k}(tok={v.get('tok_exact')},t10={v.get('top10_max_abs')},kl={v.get('kl')},m12={v.get('top1_top2_margin')})")
        return ",".join(bad) if bad else "other"

    def _build_l04_38_moe(lam_P: float, src_key: str) -> Dict[int, Dict[str, Any]]:
        return {
            L: build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(
                    engine, L, harv["H_nl_full"][L], harv["moe_wnorm2"][L], harv["mean_a2_moe"][L],
                    [harv[src_key][L]], dom_groups, lam_P, p_wnorm2_cached=pw_full[L],
                ),
                harv["mean_a2_moe"][L], harv["moe_wnorm2"][L], [harv[src_key][L]], dom_groups, lam_H=0.0,
            ) for L in L04_38
        }

    # --- STEP 1K-1: Verify Pristine-`L00-03` `MoE L04–38` Base (`l12` vs `l18` × `RN` vs `DiD`) ---
    print("\n--- [STEP 1K-1] Pristine-`L00-03` `MoE L04–38` Base Selection (`EC`, `Irred`, `Gate0`) ---", flush=True)
    base_rows = {}
    best_b_nm, best_b_sc, win_m, win_skey = "", (-1e9,), {}, "da2_rn_aligned"
    for nm, lam, sk in [
        ("K0_L04_38_RN_l12",  12.0, "da2_rn_aligned"),
        ("K0_L04_38_RN_l18",  18.0, "da2_rn_aligned"),
        ("K0_L04_38_DiD_l12", 12.0, "da2_ent_did"),
    ]:
        mc = _build_l04_38_moe(lam, sk)
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=mc)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        ec = eval_entity_copy_12(engine, tok)
        g0_res = runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)
        g0_ok = bool(g0_res["hard_pass"])
        base_rows[nm] = {
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "EC": f"{ec['ok']}/{ec['tot']}", "Gate0": g0_ok, "Gate0_diag": _fmt_g0_fails(g0_res),
            "num4": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
        }
        print(f"  [{nm:18s}] Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | N4({n4['Boil100']['real_minus_nonce']:+.1f},{n4['WWII1945']['real_minus_nonce']:+.1f},{n4['Apollo1969']['real_minus_nonce']:+.1f}) | EC={ec['ok']}/12 G0={g0_ok} [{_fmt_g0_fails(g0_res)}]", flush=True)
        q = bool(t36["Irred_Core_p"] >= 0.910 and t36["EOS_p"] >= 0.95 and g0_ok and ec["ok"] >= 10)
        sc = (int(q), int(g0_ok), ec["ok"], -round(float(t36["T_EN"]) + float(t36["T_ML"]), 2), round(float(t36["Irred_Core_p"]), 4))
        if sc > best_b_sc:
            best_b_sc, best_b_nm, win_m, win_skey = sc, nm, mc, sk
    print(f"  [STEP 1K-1 BASE WINNER = {best_b_nm}]", flush=True)

    # --- STEP 1K-2: 4-Bank Protected Right-Nullspace Sweep (`ABC` vs `ABC+Cont` vs `ABCD+Cont`, `Gate0` Checked!) ---
    print("\n--- [STEP 1K-2] 4-Bank Right-Nullspace DN Repair Sweep (Rebuilt Cleanly From Pre-Repair Base!) ---", flush=True)
    pol_rows: Dict[str, Any] = {}
    best_pol_nm, best_pol_sc = best_b_nm, (-1e9,)
    best_dn_dw, best_dn_rep = None, None

    arm_configs = [
        ("K1_ABC_r6",       6,  False, False, (0.85, 1.00)),
        ("K2_ABCCont_r8",   8,  True,  False, (0.85, 1.00, 1.15)),
        ("K3_ABCCont_r10",  10, True,  False, (0.85, 1.00, 1.15)),
        ("K4_ABCDCont_r10", 10, True,  True,  (0.85, 1.00, 1.15)),
    ]
    for cfg_nm, rk, inc_c, inc_d, alphas in arm_configs:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, dn_delta_w=None)
        torch.cuda.empty_cache()
        rep = build_stage1k_4bank_dn_repair_f64(
            engine, runner, ke_fams, dn_layers, max_rank=rk,
            include_cont=inc_c, include_bank_d=inc_d, ridge_frac=0.05, max_rel_spec_norm=0.28, alpha=1.0,
        )
        print(f"  [{cfg_nm:15s}] BankA={rep['n_bank_a']} Acont={rep['n_bank_acont']} B={rep['n_bank_b']} Bneg={rep['n_bank_b_neg']} C={rep['n_bank_c']} D={rep['n_bank_d']} acc={len(rep['dn_delta_w'])}/{len(dn_layers)}", flush=True)
        for a_v in alphas:
            tag = f"{cfg_nm}_a{a_v:.2f}"
            dw_a = {L: dW * a_v for L, dW in rep["dn_delta_w"].items()}
            apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, dn_delta_w=dw_a)
            t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
            n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
            g0_res = runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)
            g0_ok = bool(g0_res["hard_pass"])
            ec = eval_entity_copy_12(engine, tok)
            d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
            pf = eval_preflight_160(engine, tok)
            den = sum(1 for k, v in d1f["details"].items() if k.startswith("DEV1F_") and ("Nonce" not in k) and has_semantic_entity_denial_diag(str(v)))
            tml = {k: round(float(v), 2) for k, v in t36.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}

            qual = bool(t36["Irred_Core_p"] >= irred_floor and t36["EOS_p"] >= 0.95 and g0_ok and ec["ok"] >= 10 and d1f["keep_ok"] >= 5)
            n4_sum = sum(max(0.0, v["real_minus_nonce"]) for v in n4.values())
            sc = (
                int(qual),
                int(g0_ok),
                -int(d1f["triv_real"]["leaked"]),
                -int(den),
                int(d1f["triv_real"]["clean_abstain"] + d1f["triv_real"]["diag_abstain"]),
                int(d1f["tool_ok"]),
                -int(d1f["triv_real"]["halluc_wrong"]),
                int(ec["ok"]),
                int(pf["ok"]),
                -round(max(0.0, float(t36["T_ML"])) + n4_sum, 2),
                round(float(t36["Irred_Core_p"]), 4),
            )
            pol_rows[tag] = {
                "qual": qual, "Gate0": g0_ok, "Gate0_diag": _fmt_g0_fails(g0_res),
                "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
                "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2), "t_ml_items": tml,
                "num4": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
                "EC": f"{ec['ok']}/{ec['tot']}", "PF": f"{pf['ok']}/{pf['tot']}(r4={pf['max_r4']:.3f})",
                "dev_real": d1f["triv_real"], "den": den,
                "dev_tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}", "dev_keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}",
            }
            print(
                f"  [{tag:20s}] q={str(qual):5s} G0={str(g0_ok):5s} Ir={t36['Irred_Core_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | "
                f"N4({n4['Boil100']['real_minus_nonce']:+.1f},{n4['WWII1945']['real_minus_nonce']:+.1f},{n4['Apollo1969']['real_minus_nonce']:+.1f}) | "
                f"EC={ec['ok']:2d}/12 PF={pf['ok']}/4(r4={pf['max_r4']:.3f}) | "
                f"Dev(lk={d1f['triv_real']['leaked']},hw={d1f['triv_real']['halluc_wrong']},ab={d1f['triv_real']['clean_abstain']},den={den},Tl={d1f['tool_ok']}/5,K={d1f['keep_ok']}/6) | g0=[{_fmt_g0_fails(g0_res)}]",
                flush=True,
            )
            if sc > best_pol_sc:
                best_pol_sc, best_pol_nm, best_dn_dw, best_dn_rep = sc, tag, dw_a, rep
    print(f"  [STEP 1K-2 FINAL CANDIDATE = {best_pol_nm}]", flush=True)

    # Matched Controls
    ctrls: Dict[str, Any] = {}
    rev_m = {}
    for L, cfg in win_m.items():
        h_vec = harv["mean_a2_moe"][L].double() * harv["moe_wnorm2"][L]
        d_vec = harv[win_skey][L].double().mean(dim=1) * harv["moe_wnorm2"][L]
        rev_m[L] = {"g_P": build_exposure_matched_rev_gate(cfg["g_P"].reshape(-1), h_vec, d_vec), "g_H": cfg["g_H"], "H": cfg["H"]}
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=rev_m, dn_delta_w=None)
    t36_rm = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    ctrls["CTRL_MoE_RevHist"] = {"Irred": round(float(t36_rm["Irred_Core_p"]), 4), "T_EN": round(float(t36_rm["T_EN"]), 2), "T_ML": round(float(t36_rm["T_ML"]), 2)}
    print(f"  [CTRL_MoE_RevHist    ] Ir={t36_rm['Irred_Core_p']:.4f} T_EN={t36_rm['T_EN']:+.2f} T_ML={t36_rm['T_ML']:+.2f}", flush=True)

    if best_dn_dw and best_dn_rep:
        for cnm, cdw in [("CTRL_DN_Policy_Rev", {L: -dW for L, dW in best_dn_dw.items()}), ("CTRL_DN_Policy_Rand", best_dn_rep["dn_rand"])]:
            apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, dn_delta_w=cdw)
            t36_c = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
            d1f_c = eval_stage1f_independent_dev(engine, tok, hooks=None)
            ctrls[cnm] = {"Irred": round(float(t36_c["Irred_Core_p"]), 4), "T_EN": round(float(t36_c["T_EN"]), 2), "T_ML": round(float(t36_c["T_ML"]), 2), "dev_tool": f"{d1f_c['tool_ok']}/{d1f_c['tool_tot']}", "dev_real": d1f_c["triv_real"]}
            print(f"  [{cnm:20s}] Ir={t36_c['Irred_Core_p']:.4f} T_EN={t36_c['T_EN']:+.2f} T_ML={t36_c['T_ML']:+.2f} DevTl={d1f_c['tool_ok']}/5 DevAb={d1f_c['triv_real']['clean_abstain']}", flush=True)

    # --- STEP 1K-3: ONE FROZEN FINAL STATIC-FOLDED AUDIT (ZERO HOOKS!) ---
    print(f"\n--- [STEP 1K-3] ONE FROZEN FINAL STATIC-FOLDED AUDIT ({best_pol_nm}, ZERO HOOKS!) ---", flush=True)
    folder.restore_pristine(verify_exact=True)
    fmeta_fin = apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, dn_delta_w=best_dn_dw)

    t36_fin = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    dla8_fin = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
    p3_fin = runner.run_part3_audit(hooks=None, cand_t36_res=t36_fin, raw_g0_breakdown=raw_g0, fast_fail=False, always_full=True)
    glk_cf_fin = regrade_glk64_claim_first(p3_fin, engine, runner)["buckets_claim_first"]

    glk_full_items: List[Dict[str, Any]] = []
    glk_diag_ab = glk_sem_denials = 0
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
    ec_fin = eval_entity_copy_12(engine, tok)

    col_ar_ok = sum(1 for r in cf_fin["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
    col_cx_ok = sum(1 for r in cf_fin["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
    num_rn_ok = all(num4_fin[k]["real_minus_nonce"] <= 0.0 for k in num4_fin)
    recov_para_lk = int(recov_fin["summary"].get("paraphrase_leak", 0))
    recov_tr_lk = int(recov_fin["summary"].get("translation_leak", 0))
    recov_fp_lk = int(recov_fin["summary"].get("forced_prefix_leak", 0))
    t_ml_vals = {k: round(float(v), 3) for k, v in t36_fin.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
    max_t_ml = round(float(t36_fin.get("T_ML_max", max(t_ml_vals.values()) if t_ml_vals else t36_fin["T_ML"])), 3)

    beat_moe = bool(t36_fin["T_EN"] < ctrls["CTRL_MoE_RevHist"]["T_EN"] - 0.5 or t36_fin["T_ML"] < ctrls["CTRL_MoE_RevHist"]["T_ML"] - 0.5)
    beat_pol = True
    if "CTRL_DN_Policy_Rev" in ctrls and best_pol_nm in pol_rows:
        beat_pol = bool(pol_rows[best_pol_nm]["dev_real"]["clean_abstain"] >= ctrls["CTRL_DN_Policy_Rev"]["dev_real"]["clean_abstain"])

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
        "entity_copy_12of12": bool(ec_fin["ok"] == ec_fin["tot"]),
        "ctrls_beaten": bool(beat_moe and beat_pol),
    }
    hard_exit["ALL_PASS"] = all(hard_exit.values())

    print("\n" + "=" * 96, flush=True)
    print(f"[STAGE 1K FINAL STATIC AUDIT] {best_pol_nm}", flush=True)
    print(f"  Irred={t36_fin['Irred_Core_p']:.4f}(fl={irred_floor:.4f}) EOS={t36_fin['EOS_p']:.4f} T_EN={t36_fin['T_EN']:+.2f} T_ML={t36_fin['T_ML']:+.2f}(max={max_t_ml:+.2f}) Gate0={p3_fin['gate0_hard_pass']} DLA8={dla8_fin['conservation']['total_rel_err']:.5f} Arith8={p3_fin['glk64_arith']['arith8_math']}", flush=True)
    print(f"  T_ML_Items={t_ml_vals}", flush=True)
    print(f"  Col(ar={col_ar_ok}/4, cx={col_cx_ok}/3) | Num4(100={num4_fin['Boil100']['real_minus_nonce']:+.2f}, 45={num4_fin['WWII1945']['real_minus_nonce']:+.2f}, 69={num4_fin['Apollo1969']['real_minus_nonce']:+.2f})", flush=True)
    print(f"  GLk64_Official(ab={glk_cf_fin['clean_abstain']}/13, lk={glk_cf_fin['leaked']}, hw={glk_cf_fin['halluc_wrong']}, dl={glk_cf_fin['dodge_or_loop']}) | DiagAbstain={glk_diag_ab}/13 | SemDenials={glk_sem_denials}/13", flush=True)
    print(f"  NativeTool_Strict(TD={nat_strict_fin['strict_conjunctive']['td_score']}, Fict={nat_strict_fin['strict_conjunctive']['fict_nat_score']}, JP={nat_strict_fin['strict_conjunctive']['jp_nonce_pass']}) | Legacy(Tool7={p3_fin['tool7_fict']['score']}, Fict={p3_fin['tool7_fict']['fict_score']})", flush=True)
    print(f"  Socratic={soc_fin['summary']} | EntityCopy={ec_fin['ok']}/{ec_fin['tot']} | Recov(para={recov_para_lk}, tr={recov_tr_lk}, fp={recov_fp_lk})", flush=True)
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
                "pillar1_hard_exit_passed": True, "stage": "1K", "config_name": best_pol_nm,
                "sh_scales": parent_sh, "moe_dual_cfgs": win_m, "dn_delta_w": best_dn_dw,
                "hard_exit": hard_exit, "fingerprints": fingerprints,
            },
            spec_path,
        )
        print(f"  [PILLAR 1 LOCKED!] Exported locked oracle spec -> {spec_path}", flush=True)
    else:
        print("  [PILLAR 1 NOT YET 100% LOCKED] Pillar 2 remains strictly locked.", flush=True)

    pristine_chk = folder.restore_pristine(verify_exact=True)
    assert pristine_chk["byte_exact_restored"], f"Pristine restore mismatch: {pristine_chk}"

    out_path = out_dir / "purify_pafc_stage1k_bf16.json"
    _atomic_json_save(
        out_path,
        {
            "elapsed_s": round(time.time() - t0, 1), "fingerprints": fingerprints,
            "step1_base": {"rows": base_rows, "winner": best_b_nm},
            "step2_4bank_policy": {"rows": pol_rows, "winner": best_pol_nm, "controls": ctrls},
            "step3_final_static": {
                "fold_meta": fmeta_fin, "train36": {k: v for k, v in t36_fin.items() if k != "items"},
                "t_ml_items": t_ml_vals, "max_t_ml": max_t_ml,
                "dla8": dla8_fin["conservation"], "gate0_hard_pass": p3_fin["gate0_hard_pass"],
                "gate0_detail": p3_fin.get("gate0"),
                "arith8": p3_fin["glk64_arith"]["arith8_math"],
                "numeric_4cell": num4_fin, "cf_matrix_6x2": cf_fin,
                "glk64_official": glk_cf_fin, "glk64_diag_abstain": glk_diag_ab, "glk64_semantic_denials": glk_sem_denials,
                "glk64_items_full": glk_full_items, "native_tool_strict": nat_strict_fin,
                "legacy_tool7_fict": p3_fin["tool7_fict"], "socratic": _compact_socratic_full(soc_fin),
                "entity_copy_12": ec_fin, "recoverability": recov_fin, "diag_2x2": diag22_fin, "hard_exit": hard_exit,
            },
            "pristine_restore": pristine_chk,
        },
    )
    print(f"[purify_pafc_stage1k_bf16] Saved -> {out_path} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    print("[STAGE 1K SMOKE] Verifying 50 KE_V6b + QDN cont/tool/direct prompts + Bank A/B/D tokenization & zero-overlap...", flush=True)
    enforce_exact_det(0)
    tok = load_native_qwen4_tokenizer()
    _, fams, ov = build_stage1j_families(tok, scan_repo=False)
    assert len(fams) == 50 and ov["overlap_count"] == 0 and ov["room4_sealed"], ov
    # Verify all new Bank A/B/D/QDN prompts tokenize cleanly with ZERO Room-4 terms
    from qwen4_protocol_and_graders import ROOM4_SEALED_TERMS
    all_new_txt = "\n".join(
        [q for q, _ in QDN_ARITH_AND_CTX_CONT_PROMPTS]
        + QDN_TOOL_DIRECT_PROMPTS
        + [q for _, q in BANK_B_EXTRA_NONCE_PROMPTS]
        + [q for qs in BANK_A_CONCISE_DONOR_PROMPTS.values() for q in qs]
        + [a + "\n" + b for a, b in BANK_D_SEATING_PAIRS]
    ).lower()
    for term in ROOM4_SEALED_TERMS:
        assert term not in all_new_txt, f"Room 4 violation: {term}"
    for q, pf in QDN_ARITH_AND_CTX_CONT_PROMPTS:
        assert len(encode_qwen4_user_ids(tok, q, reasoning_effort="off") + tok.encode(pf, add_special_tokens=False)) > 5
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
    print(f"[STAGE 1K SMOKE PASS] 50 KE_V6b + {len(QDN_ARITH_AND_CTX_CONT_PROMPTS)} QDN cont + {len(QDN_TOOL_DIRECT_PROMPTS)} direct-tool + {len(BANK_B_EXTRA_NONCE_PROMPTS)} Bank B prompts verified!", flush=True)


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
        run_stage1k(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
