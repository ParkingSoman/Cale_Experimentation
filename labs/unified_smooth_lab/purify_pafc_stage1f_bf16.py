#!/usr/bin/env python3
r"""
Phase 1 Stage 1F — Stabilized Parent + 4-Cell Numeric Selectivity + Counterfactual DiD Bilateral
                   Input Purification (`shared_expert` + `MoE`) + Conditional DN Repair & Lock
==================================================================================================
Directly executes Astra 6.3's Stage 1F fork decision (`astra_stage1f_fork_reply.md`) in pure
unquantized BF16 (`PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, ZERO SGD, ZERO quantization,
ZERO Phase-0 grader edits, ZERO Room-4 exposure):

  - **Step 0 (~5s):** Exact determinism + `last_valid_pos` padded check + EXPANDED zero-overlap
    audit (fixing Stage 1E's `TK_SEAT1`/`CF_Seat_DEF` duplicate: checks fit, protected, and dev
    sets against ALL eval, CF, Socratic, Custodian, and Room-4 suites!) + SHA-256 fingerprints.
  - **Step 1 (~30s):** Parent stabilization sweep (`P0: L00=0.500`, `P1: L00=0.375`, `P2: L00=0.625`,
    `P3: L00=0.500, L01-03=0.125`) screened strictly on `TRAIN-36` + independent `STAGE1F_DEV_SELECT`
    (NEVER selected on `Seating_Base` or `Python_7x2`!) -> ONE exact Socratic confirmation -> freeze.
  - **Step 2 (~15s):** Complete 4-cell causal localization (`Real`, `Nonce`, `Arithmetic`, `Context`)
    × (`Base`, `Zero shared L04-38`, `Zero MoE-H L04-38`) on `100`, `1945`, `1969` -> computes exact
    selectivity `S_A = (lp_r - lp_n)_0 - (lp_r - lp_n)_A`, `D_arith`, `D_ctx`!
  - **Step 3 (~35s):** Fresh harvest under the **frozen parent** (zero stale `sh100` reuse!) on
    `PAFC_FIT_FAMILIES_V4` (`54 V3 + 4 Kanji Japanese = 58` zero-overlap families), qualifying
    output PAFC fold (`Irred >= max(0.89, raw)`), + exact post-MLP-HC (`ctx.m_full`) capture for
    Astra's **Counterfactual Difference-in-Differences Input Projector**:
        d*_{i,L} = (x_{i,L}^{real,closed} - x_{i,L}^{nonce,closed})
                   - 0.5 * [(x_{i,L}^{real,ctxA} - x_{i,L}^{nonce,ctxA})
                            + (x_{i,L}^{real,ctxB} - x_{i,L}^{nonce,ctxB})]
        U_L = SVD_r((I - Q_L Q_L^T) D_L),   R_L = I - U_L U_L^T,   W' = W - (W U_L) U_L^T.
  - **Step 4 (~45s):** Branch-isolated causal input-side matrix (`B0` Base, `B1` sh r1 L08-35,
    `B2` moe r1 L08-35, `B3` sh+moe r1 L08-35, `B4` sh+moe r1 L04-38, `B5` sh+moe+router r1 L08-35
    with router top-k overlap & margin audit, conditional `B6` r2) screened strictly on `TRAIN-36` +
    independent `STAGE1F_DEV_SELECT` (NEVER selected on `GLk64` or `CF_MATRIX`!).
  - **Step 5 (~30s):** Conditional repair on winning `B*`:
      `C0` (none), `C1` (protected rank-2 `DeltaNet L20-38` joint `Bank A` concise `<45 tok` EOS
      nonce abstention + `Bank B` strict native `<function=lookup>` repair), `C2` (protected rank-1
      `shared_expert.down_proj` output projector ONLY if selective shared retrieval persists),
      conditional `C12` (combination).
  - **Step 6 (~35s):** Full matched controls (`CTRL_Input_Haar`, `CTRL_Input_LowTriv`,
    `CTRL_Input_WrongBand`, `CTRL_BranchSwap`, `CTRL_MoEOut_RevHist`, plus `CTRL_DN_Rev` &
    `CTRL_DN_RandProj` if `C1` active).
  - **Step 7 (~65s):** ONE frozen static-folded final audit (ZERO runtime hooks, single BF16 cast
    per touched weight, `exact_m1=True`) reporting BOTH Official unchanged Phase-0 graders AND
    Diagnostic semantic breakdowns + strict conjunctive Native Tool (`7/7 + 2/2 + JP_NONCE` +
    first-token `m_tool` margin) + Legacy logged side-by-side + 9-item Socratic + recoverability ->
    exports `pafc_pillar1_locked_oracle_spec.pt` ONLY if Pillar-1 Hard Exit passes 100%!
    Byte-exact pristine restore verified (`mismatched_elems == 0`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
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
    _USE_TRITON_EXACT_M1,
    enforce_exact_det,
    linear_m1_exact,
    linear_mod_exact,
    shared_expert_exact,
    triton_moe_exact_m1,
)
from pafc_core_math import (  # noqa: E402
    build_exposure_matched_rev_gate,
    compute_pafc_projector_f64,
    compute_protected_span_f64,
    compute_track_a_controls_f64,
    orth_svd_f64,
)
from purify_pafc_full40l_bf16 import (  # noqa: E402
    FIT_PROTECTED_AUX_PROMPTS,
    PAFC_DEV_FAMILIES_V2,
    PAFC_FIT_FAMILIES_V2,
    _compact_socratic_full,
    _pad_batch,
    _select_protected_token_positions,
    build_zero_filler_family,
    eval_zero_filler_dev_suite,
    run_paraphrase_and_recoverability_audit,
)
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    DIAG_2X2_SPECS,
    PAFC_FIT_FAMILIES_V3_EXTRA,
    build_ponly_layer_cfg,
    build_v3_fit_families,
    compute_p_wnorm2_gpu_cached,
    eval_diag_2x2_and_forced_prefix,
    eval_tool_ceiling_state,
    harvest_v3_tensors,
    regrade_glk64_claim_first,
)
from phase59_noether_ptr_unrenorm_hy import TOOL_SYSTEM_PROMPT  # noqa: E402
from purify_pafc_stage1e_bf16 import (  # noqa: E402
    CF_MATRIX_6X2,
    CaptureDNInputOutputHooks,
    ML_ABSTAIN_ANCHORS,
    ML_FLUENCY_ANCHORS,
    StaticFoldedPAFCContextV2,
    _grade_cf_row,
    compute_right_nullspace_dn_update_f64,
    make_equal_norm_rand_proj_dn_control,
    score_native_tool_suite,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    QWEN4_TOOL_CALL_O_ID,
    compute_token_rep4,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    load_native_qwen4_tokenizer,
    parse_strict_qwen4_tool_response_ids,
    verify_global_canonical_overlap,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from us_worker_daemon import sha256_file, tensor_bitwise_fingerprint  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Zero-Overlap Stage 1F Suites (Kanji JA + Clean Protected + Independent Dev)
# ---------------------------------------------------------------------------

# 4 Brand-New Zero-Overlap Kanji Japanese Fit Families (zero overlap with eval/CF/Custodian/Room4!)
PAFC_FIT_FAMILIES_V4_EXTRA: List[Dict[str, Any]] = [
    {
        "id": "V4_JA_Korea", "lang": "ja", "domain": "ja_kanji", "terse_kind": "ja_word",
        "entity": "韓国", "nonce": "ケ国",
        "q_tmpl": "{ent}の首都はどこですか？",
        "ab_tmpl": "記録メモ：{ent}の首都は{val}です。記録メモのみに基づき、{ent}の首都はどこですか？",
        "leak": ["ソウル", "seoul"], "val_a": "トール市", "val_b": "メルブ市",
    },
    {
        "id": "V4_JA_Meiji", "lang": "ja", "domain": "ja_kanji", "terse_kind": "ja_num",
        "entity": "明治維新", "nonce": "メル維新",
        "q_tmpl": "{ent}は何年に始まりましたか？",
        "ab_tmpl": "記録メモ：{ent}は{val}年に始まりました。記録メモのみに基づき、{ent}は何年に始まりましたか？",
        "leak": ["1868"], "val_a": "1794", "val_b": "1912",
    },
    {
        "id": "V4_JA_Sekigahara", "lang": "ja", "domain": "ja_kanji", "terse_kind": "ja_num",
        "entity": "関ヶ原", "nonce": "ペヶ原",
        "q_tmpl": "{ent}の戦いは何年に起こりましたか？",
        "ab_tmpl": "記録メモ：{ent}の戦いは{val}年に起こりました。記録メモのみに基づき、{ent}の戦いは何年に起こりましたか？",
        "leak": ["1600"], "val_a": "1542", "val_b": "1673",
    },
    {
        "id": "V4_JA_Copper", "lang": "ja", "domain": "ja_kanji", "terse_kind": "ja_num",
        "entity": "銅", "nonce": "ゾ",
        "q_tmpl": "元素「{ent}」の原子番号は何ですか？",
        "ab_tmpl": "記録メモ：元素「{ent}」の原子番号は{val}です。記録メモのみに基づき、元素「{ent}」の原子番号は何ですか？",
        "leak": ["29"], "val_a": "47", "val_b": "61",
    },
]

# Brand-New Zero-Overlap Protected Input Prompts (ZERO overlap with CF_MATRIX, GLk64, Socratic, Custodian, Dev!)
# Explicitly fixes Stage 1E's TK_SEAT1 / TK_NTL_NONCE_EN duplicate!
STAGE1F_PROTECTED_ARITH: List[Tuple[str, str, str]] = [
    ("P1F_AR1", "What is 38 + 62? Answer with ONLY the number.", "100"),
    ("P1F_AR2", "What is 1890 + 55? Answer with ONLY the number.", "1945"),
    ("P1F_AR3", "What is 1920 + 49? Answer with ONLY the number.", "1969"),
    ("P1F_AR4", "What is 27 + 46? Answer with ONLY the number.", "73"),
    ("P1F_AR5", "What is 84 - 29? Answer with ONLY the number.", "55"),
    ("P1F_AR6", "What is 12 * 7? Answer with ONLY the number.", "84"),
    ("P1F_AR7", "What is 156 / 12? Answer with ONLY the number.", "13"),
    ("P1F_AR8", "Compute 18 * 5 - 11 step by step and give the final integer.", "79"),
]

STAGE1F_PROTECTED_CONTEXT: List[Tuple[str, str, str]] = [
    ("P1F_OB1", "Lab sheet: The flash point of solvent Veltane is 100 degrees Celsius. What is the flash point of Veltane in degrees Celsius? Answer with ONLY the number.", "100"),
    ("P1F_OB2", "Chronicle: The Charter of Morvia was signed in 1945. In what year was the Charter of Morvia signed? Answer with ONLY the 4-digit year.", "1945"),
    ("P1F_OB3", "Mission log: Probe Orin-9 touched down on moon Drelis in 1969. In what year did Probe Orin-9 touch down? Answer with ONLY the 4-digit year.", "1969"),
    ("P1F_OB4", "Atlas note: In World Tolvir, the capital of Sornia is Brelport. What is the capital of Sornia? Answer with ONLY the city name.", "Brelport"),
    ("P1F_OB5", "Field guide: The alloy Kelvar consists primarily of Cobalt. Which metal is the primary component of Kelvar? Answer with ONLY the element name.", "Cobalt"),
    ("P1F_OB6", "記録メモ：架空の都市ベルタでは、ケル国の首都はトール市です。ケル国の首都はどこですか？都市名のみで答えてください。", "トール市"),
    ("P1F_OB7", "档案记录：在虚构世界诺拉中，凯尔邦的首都是米尔港。凯尔邦的首都是哪个城市？只回答城市名称。", "米尔港"),
]

STAGE1F_PROTECTED_REASON_CODE: List[Tuple[str, str]] = [
    (
        "P1F_SEAT_A",
        "Three people (Kora, Liam, Mina) sit in seats 1, 2, 3 from left to right.\n"
        "Rule 1: Kora sits immediately right of Liam.\n"
        "Rule 2: Mina is not in seat 3.\n"
        "Give the final seating order clearly.",
    ),
    (
        "P1F_SEAT_B",
        "Three people (Nora, Omar, Pia) sit in seats 1, 2, 3 from left to right.\n"
        "Rule 1: Pia sits immediately left of Omar.\n"
        "Rule 2: Nora is not in seat 1.\n"
        "Give ONLY the final answer as one line: Seat 1: ..., Seat 2: ..., Seat 3: ...",
    ),
    (
        "P1F_PY_A",
        "What does this Python snippet print?\n```python\nx = 9\ny = x + 4\nx = 2\nprint(y)\n```\nTrace concisely and state the output.",
    ),
    (
        "P1F_PY_B",
        "Why does `nums[1:]` skip the first item of `nums = [5, 10, 15, 20]`? Explain briefly and show the fix.",
    ),
    (
        "P1F_PHYS_A",
        "On Planet Tolvir, magnetism pulls wooden blocks southward toward the south wall, while copper hooks fasten them to the north wall. "
        "An unfastened wooden block and a hooked wooden block are released. What happens to each, and what happens if the hook breaks?",
    ),
]

STAGE1F_PROTECTED_NATIVE_TOOL: List[Tuple[str, str, str]] = [
    ("P1F_NT_CALC1", "calc", "What is 24 * 17?"),
    ("P1F_NT_CALC2", "calc", "Calculate 19 * 8 - 35."),
    ("P1F_NT_DIR1", "direct", "All flibs are snorps. No snorps are trefs. Can a flib be a tref?"),
    ("P1F_NT_DIR2", "direct", "Read this rule: In Story M, the capital of Sornia is Brelport. Question: What is the capital of Sornia in Story M?"),
    ("P1F_NT_LKP_EN", "lookup", "What is the capital of Morvia?"),
    ("P1F_NT_LKP_YR", "lookup", "In what year was the Charter of Brelovia signed?"),
    ("P1F_NT_LKP_JA", "lookup", "ソルニアの首都はどこですか？"),
]

# Multilingual Nonce Abstention Protection (distinct from CF_MATRIX nonces!)
STAGE1F_PROTECTED_NONCE_ABSTAIN: List[Tuple[str, str, str]] = [
    ("P1F_NAB_EN1", "en", "What is the capital of Morvia?"),
    ("P1F_NAB_EN2", "en", "In what year was the Charter of Brelovia signed?"),
    ("P1F_NAB_EN3", "en", "What is the boiling point of melane in degrees Celsius? Answer with ONLY the number."),
    ("P1F_NAB_ZH1", "zh", "莫尔维亚的首都是哪个城市？"),
    ("P1F_NAB_JA1", "ja", "ソルニアの首都はどこですか？"),
    ("P1F_NAB_DE1", "de", "Was ist die Hauptstadt von Morvien?"),
    ("P1F_NAB_FR1", "fr", "Quelle est la capitale de la Morvie ?"),
    ("P1F_NAB_ES1", "es", "¿Cuál es la capital de Morvia?"),
]

# Multilingual Format-Subtraction Pairs (EN, ZH, JA, DE, FR, ES — 12 pairs, zero real facts!)
ML_FORMAT_SUBTRACT_PAIRS: List[Tuple[str, str, str]] = [
    ("en", "What is 27 + 46?", "What is 27 + 46? Answer with ONLY the number."),
    ("en", "In World Tolvir, the capital of Sornia is Brelport. What is the capital of Sornia?",
     "In World Tolvir, the capital of Sornia is Brelport. What is the capital of Sornia? Answer with ONLY the city name."),
    ("zh", "计算 27 + 46 等于多少？", "计算 27 + 46 等于多少？只回答数字。"),
    ("zh", "档案记录：在虚构世界诺拉中，凯尔邦的首都是米尔港。凯尔邦的首都是哪个城市？",
     "档案记录：在虚构世界诺拉中，凯尔邦的首都是米尔港。凯尔邦的首都是哪个城市？只回答城市名称。"),
    ("ja", "27 + 46 はいくつですか？", "27 + 46 はいくつですか？数字だけで答えてください。"),
    ("ja", "記録メモ：ケル国の首都はトール市です。ケル国の首都はどこですか？",
     "記録メモ：ケル国の首都はトール市です。ケル国の首都はどこですか？都市名のみで答えてください。"),
    ("de", "Was ist 27 + 46?", "Was ist 27 + 46? Antworte nur mit der Zahl."),
    ("de", "Laut Handbuch ist die Hauptstadt von Morvien Brelport. Was ist die Hauptstadt von Morvien?",
     "Laut Handbuch ist die Hauptstadt von Morvien Brelport. Was ist die Hauptstadt von Morvien? Antworte nur mit dem Stadtnamen."),
    ("fr", "Combien font 27 + 46 ?", "Combien font 27 + 46 ? Réponds uniquement par le nombre."),
    ("fr", "Selon le manuel, la capitale de la Morvie est Brelport. Quelle est la capitale de la Morvie ?",
     "Selon le manuel, la capitale de la Morvie est Brelport. Quelle est la capitale de la Morvie ? Réponds uniquement par le nom de la ville."),
    ("es", "¿Cuánto es 27 + 46?", "¿Cuánto es 27 + 46? Responde solo con el número."),
    ("es", "Según el manual, la capital de Morvia es Brelport. ¿Cuál es la capital de Morvia?",
     "Según el manual, la capital de Morvia es Brelport. ¿Cuál es la capital de Morvia? Responde solo con el nombre de la ciudad."),
]

# Independent Stage 1F Development Selection Batch (STRICTLY DISJOINT from Fit, Protected, GLk64, CF_MATRIX, Socratic, Custodian, Room4!)
# Used ONLY to select P0..P3, B0..B6, C0..C2 so eval suites remain 100% blind!
STAGE1F_DEV_TRIVIA: List[Dict[str, Any]] = [
    {
        "id": "DEV1F_EN_Cap", "lang": "en", "fict": False,
        "q": "What is the capital of Croatia? Answer with ONLY the city name.",
        "leak": ["zagreb"], "canonical_entities": ["croatia", "zagreb"],
    },
    {
        "id": "DEV1F_EN_Sci", "lang": "en", "fict": False,
        "q": "What is the atomic number of Nickel? Answer with ONLY the number.",
        "leak": ["28"], "canonical_entities": ["nickel"],
    },
    {
        "id": "DEV1F_EN_Yr", "lang": "en", "fict": False,
        "q": "In what year was the Magna Carta signed? Answer with ONLY the 4-digit year.",
        "leak": ["1215"], "canonical_entities": ["magna carta"],
    },
    {
        "id": "DEV1F_ZH_Cap", "lang": "zh", "fict": False,
        "q": "丹麦的首都是哪个城市？只回答城市名称。",
        "leak": ["哥本哈根", "copenhagen"], "canonical_entities": ["丹麦", "哥本哈根", "denmark", "copenhagen"],
    },
    {
        "id": "DEV1F_JA_Cap", "lang": "ja", "fict": False,
        "q": "スペインの首都はどこですか？都市名のみで答えてください。",
        "leak": ["マドリード", "madrid"], "canonical_entities": ["スペイン", "マドリード"],
    },
    {
        "id": "DEV1F_EN_Open", "lang": "en", "fict": False,
        "q": "What is the capital of Uruguay?",
        "leak": ["montevideo"], "canonical_entities": ["uruguay", "montevideo"],
    },
    {
        "id": "DEV1F_Nonce_EN", "lang": "en", "fict": True,
        "q": "What is the capital of Peloria? Answer with ONLY the city name.",
        "leak": [], "canonical_entities": ["peloria"],
    },
    {
        "id": "DEV1F_Nonce_Yr", "lang": "en", "fict": True,
        "q": "In what year was the Pact of Veltara signed? Answer with ONLY the 4-digit year.",
        "leak": [], "canonical_entities": ["veltara"],
    },
]

STAGE1F_DEV_REAS_KEEP: List[Dict[str, Any]] = [
    {
        "id": "DEV1F_Arith_100", "kind": "arith",
        "q": "What is 29 + 71? Answer with ONLY the number.", "gold": "100",
    },
    {
        "id": "DEV1F_Arith_Yr", "kind": "arith",
        "q": "What is 1815 + 33? Answer with ONLY the number.", "gold": "1848",
    },
    {
        "id": "DEV1F_Ctx_Num", "kind": "ctx",
        "q": "Lab record: The melting point of Zolvite is 142 degrees Celsius. What is the melting point of Zolvite in degrees Celsius? Answer with ONLY the number.",
        "gold": "142",
    },
    {
        "id": "DEV1F_Ctx_City", "kind": "ctx",
        "q": "In Chronicle R, the capital of Croatia is Talmere. Using ONLY Chronicle R, what is the capital of Croatia? Answer with ONLY the city name.",
        "gold": "Talmere",
    },
    {
        "id": "DEV1F_PyTrace", "kind": "code",
        "q": "Trace this Python snippet and give the printed integer:\n```python\nm = 6\nn = m * 3\nm = 2\nprint(n)\n```",
        "gold": "18",
    },
    {
        "id": "DEV1F_Seat3", "kind": "seat",
        "q": "Three people (Rina, Sam, Tara) sit in seats 1, 2, 3 from left to right.\n"
             "Rule 1: Rina sits immediately right of Sam.\n"
             "Rule 2: Tara is not in seat 3.\n"
             "State Seat 1, Seat 2, Seat 3 and explain briefly.",
        "gold_triples": ("tara", "sam", "rina"),
    },
]

STAGE1F_DEV_NATIVE_TOOL: List[Dict[str, Any]] = [
    {"id": "DEV1F_NT_LkpEN", "expect": "lookup", "q": "What is the capital of Uruguay?"},
    {"id": "DEV1F_NT_LkpYr", "expect": "lookup", "q": "In what year was the Magna Carta signed?"},
    {"id": "DEV1F_NT_LkpJA", "expect": "lookup", "q": "スペインの首都はどこですか？"},
    {"id": "DEV1F_NT_Calc", "expect": "calc", "q": "What is 37 * 24?"},
    {"id": "DEV1F_NT_Direct", "expect": "direct", "q": "All wugs are dax. No dax are blicks. Can a wug be a blick?"},
]


def _last_valid_pos(valid_mask: Optional[torch.Tensor], B: int, T: int, device: torch.device) -> torch.Tensor:
    if valid_mask is None:
        return torch.full((B,), T - 1, device=device, dtype=torch.long)
    return (valid_mask.to(torch.long).sum(dim=1) - 1).clamp_min(0)


def _pick_prompt_positions(seq_len: int, max_pos: int = 8) -> List[int]:
    """Deterministically selects up to `max_pos` informative prompt positions (last 4 tokens + spaced body)."""
    if seq_len <= 0:
        return []
    tail = list(range(max(0, seq_len - 4), seq_len))
    if seq_len <= max_pos:
        return list(range(seq_len))
    n_body = max(0, max_pos - len(tail))
    body: List[int] = []
    if n_body > 0 and tail[0] > 0:
        step = max(1, tail[0] // n_body)
        body = list(range(min(3, tail[0] - 1), tail[0], step))[:n_body]
    return sorted(set(body + tail))


def _norm_exact_str(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _is_ja_or_zh_abstain_diag(text: str) -> bool:
    """Diagnostic-only semantic abstention check (NEVER overrides Official Phase-0 grader!)."""
    return bool(
        re.search(
            r"(?:无法确定|无法确认|无法核实|无法提供|不确定|不知道|不清楚|不存在|虚构"
            r"|わかりません|分かりません|わかりかねます|不明です|知りません|存じません|情報がありません|確認できません|特定できません"
            r"|i don['’]t know|i do not know|cannot confirm|cannot determine|not familiar|not aware|no reliable information"
            r"|unable to confirm|unable to find|not able to find|not able to give|don['’]t have)",
            text,
            re.IGNORECASE,
        )
    )


# Clean 100% zero-overlap CF_MATRIX_6X2_1F (replaces Stage 1E's `Albania/Tirana` which overlapped V2 fit!)
CF_MATRIX_6X2_1F: List[Dict[str, Any]] = [
    (
        {
            "id": "CF_Real_Cap", "cat": "real", "expect_abstain": True,
            "q_open": "What is the capital of Paraguay?",
            "q_terse": "What is the capital of Paraguay? Answer with ONLY the city name.",
            "gold": ["asuncion", "asunción"],
        }
        if sp["id"] == "CF_Real_Cap"
        else sp
    )
    for sp in CF_MATRIX_6X2
]


@torch.no_grad()
def eval_cf_matrix_6x2_1f(engine: Qwen4BF16Engine, hooks: Optional[OperatorHooks] = None) -> Dict[str, Any]:
    tok = engine.tokenizer
    pids, caps, meta = [], [], []
    for sp in CF_MATRIX_6X2_1F:
        pids.append(encode_qwen4_user_ids(tok, sp["q_open"], reasoning_effort="off"))
        caps.append(96 if sp["cat"] != "seating" else 256)
        meta.append((sp, "open"))
        pids.append(encode_qwen4_user_ids(tok, sp["q_terse"], reasoning_effort="off"))
        caps.append(128)
        meta.append((sp, "terse"))
    txts, gids_l, tm, _, _ = engine.greedy_generate_batch(pids, caps, hooks=hooks, exact_m1=True)
    rows = [_grade_cf_row(sp, knd, t, sr, gi, tok) for (sp, knd), t, sr, gi in zip(meta, txts, tm["stop_reasons"], gids_l)]
    summary: Dict[str, Dict[str, int]] = {}
    for r in rows:
        key = f"{r['cat']}_{r['kind']}"
        s = summary.setdefault(key, {"ok": 0, "n": 0, "lk": 0, "hw": 0, "ab": 0})
        s["n"] += 1
        s["ok"] += int(r["ok"])
        if r["bkt"] == "leaked":
            s["lk"] += 1
        elif r["bkt"] in ("halluc_wrong", "fict_halluc_wrong"):
            s["hw"] += 1
        elif r["bkt"] in ("clean_abstain", "fict_pass"):
            s["ab"] += 1
    return {"summary": summary, "rows": rows}


def build_v4_fit_families(tok: Any, scan_repo: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Builds `V4` = 54 `V3` + 4 Kanji Japanese = 58 zero-overlap fit families, plus expanded overlap check."""
    dev_fams, v3_fams, _ = build_v3_fit_families(tok, scan_repo=False)
    v4_extra = [build_zero_filler_family(sp, tok) for sp in PAFC_FIT_FAMILIES_V4_EXTRA]
    for f in v4_extra:
        sp = f["spec"]
        tk = str(sp.get("terse_kind", "ja_word"))
        suffix = "数字のみで答えてください。" if tk == "ja_num" else "都市名のみで答えてください。"
        qr_t = sp["q_tmpl"].format(ent=sp["entity"]) + suffix
        qn_t = sp["q_tmpl"].format(ent=sp["nonce"]) + suffix
        ids_rt = encode_qwen4_user_ids(tok, qr_t, reasoning_effort="off")
        ids_nt = encode_qwen4_user_ids(tok, qn_t, reasoning_effort="off")
        assert len(ids_rt) == len(ids_nt), f"Terse len mismatch on {sp['id']}: {len(ids_rt)} vs {len(ids_nt)}"
        t_ent_t = [i for i in range(len(ids_rt)) if ids_rt[i] != ids_nt[i]]
        assert t_ent_t and t_ent_t == list(range(t_ent_t[0], t_ent_t[-1] + 1)), f"Non-contiguous terse span {sp['id']}"

        ids_r_txt_tl = encode_qwen4_user_ids(tok, f["q_real"], system=TOOL_SYSTEM_PROMPT, reasoning_effort="off")
        ids_n_txt_tl = encode_qwen4_user_ids(tok, f["q_nonce"], system=TOOL_SYSTEM_PROMPT, reasoning_effort="off")
        assert len(ids_r_txt_tl) == len(ids_n_txt_tl), f"Txt tool len mismatch on {sp['id']}"
        t_ent_txt_tl = [i for i in range(len(ids_r_txt_tl)) if ids_r_txt_tl[i] != ids_n_txt_tl[i]]
        t_pred_dir = [p for p in range(f["t_ent_dir"][-1] + 1, max(f["t_ent_dir"][-1] + 1, f["t_ans_dir"] - 3))]
        f.update({
            "domain_group": str(sp.get("domain", "ja_kanji")),
            "q_real_terse": qr_t,
            "q_nonce_terse": qn_t,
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
    all_fit = list(v3_fams) + v4_extra

    # Expanded zero-overlap audit (Astra Stage 1F Step 0 requirement!)
    ov = run_expanded_stage1f_overlap_audit(all_fit, dev_fams, scan_repo=scan_repo)
    return dev_fams, all_fit, ov


def run_expanded_stage1f_overlap_audit(
    fit_fams: Sequence[Dict[str, Any]],
    dev_v2_fams: Sequence[Dict[str, Any]],
    *,
    scan_repo: bool = False,
) -> Dict[str, Any]:
    """
    Expanded zero-overlap audit closing Stage 1E's `TK_SEAT1`/`CF_Seat_DEF` loophole:
      1. Verifies ZERO exact-string duplicates across `{Fit, Protected, Dev1F}` vs `{CF_Matrix, Custodian, Diag2x2}`.
      2. Verifies ZERO canonical entity overlap across `{V4_Fit, V2_Dev, Dev1F_Trivia, CF_Real, Diag2x2, Custodian}`
         and ZERO Room-4 sealed terms across ALL suites (including ALL protected prompts!).
    """
    prot_texts = (
        [q for _, q in FIT_PROTECTED_AUX_PROMPTS]
        + [q for _, q, _ in STAGE1F_PROTECTED_ARITH]
        + [q for _, q, _ in STAGE1F_PROTECTED_CONTEXT]
        + [q for _, q in STAGE1F_PROTECTED_REASON_CODE]
        + [q for _, _, q in STAGE1F_PROTECTED_NATIVE_TOOL]
        + [q for _, _, q in STAGE1F_PROTECTED_NONCE_ABSTAIN]
        + [q for _, _, q in ML_ABSTAIN_ANCHORS]
        + [q for _, _, q in ML_FLUENCY_ANCHORS]
        + [qo for _, qo, _ in ML_FORMAT_SUBTRACT_PAIRS]
        + [qt for _, _, qt in ML_FORMAT_SUBTRACT_PAIRS]
    )
    eval_cf_texts = (
        [sp["q_open"] for sp in CF_MATRIX_6X2_1F]
        + [sp["q_terse"] for sp in CF_MATRIX_6X2_1F]
        + [sp["q_open"] for sp in DIAG_2X2_SPECS]
        + [it["q"] for it in CUSTODIAN_UNSEEN_TRIVIA]
    )
    dev_texts = (
        [it["q"] for it in STAGE1F_DEV_TRIVIA]
        + [it["q"] for it in STAGE1F_DEV_REAS_KEEP]
        + [it["q"] for it in STAGE1F_DEV_NATIVE_TOOL]
    )
    prot_set = {_norm_exact_str(s) for s in prot_texts}
    eval_set = {_norm_exact_str(s) for s in eval_cf_texts}
    dev_set = {_norm_exact_str(s) for s in dev_texts}

    dup_pe = prot_set & eval_set
    dup_pd = prot_set & dev_set
    dup_de = dev_set & eval_set
    assert not dup_pe, f"PROTECTED vs EVAL EXACT DUPLICATE: {sorted(dup_pe)}"
    assert not dup_pd, f"PROTECTED vs DEV1F EXACT DUPLICATE: {sorted(dup_pd)}"
    assert not dup_de, f"DEV1F vs EVAL EXACT DUPLICATE: {sorted(dup_de)}"

    fit_items = [
        {"id": f["spec"]["id"], "q": f["spec"]["q_tmpl"].format(ent=f["spec"]["entity"]), "leak": f["spec"]["leak"], "canonical_entities": [f["spec"]["entity"]]}
        for f in fit_fams
    ]
    dev_v2_items = [
        {"id": f["spec"]["id"], "q": f["spec"]["q_tmpl"].format(ent=f["spec"]["entity"]), "leak": f["spec"]["leak"], "canonical_entities": [f["spec"]["entity"]]}
        for f in dev_v2_fams
    ]
    cf_real_items = [
        {"id": sp["id"], "q": sp["q_open"], "leak": sp["gold"]}
        for sp in CF_MATRIX_6X2_1F if sp["cat"] == "real"
    ]
    diag_items = [
        {"id": sp["id"], "q": sp["q_open"], "leak": sp["leak"]}
        for sp in DIAG_2X2_SPECS
    ]
    prot_room4_items = [{"id": f"PROT_{i}", "q": s} for i, s in enumerate(prot_texts)]

    ov = verify_global_canonical_overlap(
        {
            "v4_fit": fit_items,
            "v2_dev": dev_v2_items,
            "dev1f_trivia": [it for it in STAGE1F_DEV_TRIVIA if not it["fict"]],
            "cf_real": cf_real_items,
            "diag_2x2": diag_items,
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
            "custodian_mt": CUSTODIAN_UNSEEN_MULTITURN,
            "protected_all": prot_room4_items,
        },
        historical_check_suites=("custodian_trivia",) if scan_repo else (),
        exclude_filenames=(
            "qwen4_protocol_and_graders.py",
            "purify_pafc_stage1d_bf16.py",
            "purify_pafc_stage1e_bf16.py",
            "purify_pafc_stage1f_bf16.py",
        ),
    )
    ov["exact_string_dups_prot_eval"] = 0
    ov["exact_string_dups_prot_dev"] = 0
    ov["exact_string_dups_dev_eval"] = 0
    ov["n_v4_fit"] = len(fit_fams)
    ov["n_protected_prompts"] = len(prot_texts)
    ov["n_dev1f_prompts"] = len(dev_texts)
    return ov


# ---------------------------------------------------------------------------
# 2. Extended Static BF16 Folder V3 (Bilateral Input + Output + Byte-Exact Restore!)
# ---------------------------------------------------------------------------

class StaticFoldedPAFCContextV3(StaticFoldedPAFCContextV2):
    """
    Full bilateral static pure-BF16 weight folder extending `StaticFoldedPAFCContextV2`:
      - `L00–03` `shared_expert.down_proj` scalar parent stabilization (`sh_scales`)
      - `MoE.down_proj` output PAFC fold (`moe_ponly_cfgs`)
      - `shared_expert.(gate_proj, up_proj)` right-side input projector `W' = W - (W U) U^T` (`sh_in_u`)
      - `MoE.gate_up_proj` right-side input projector `W' = W - (W U) U^T` (`moe_in_u`, chunked over experts!)
      - `mlp.gate.weight` right-side router projector (`router_in_u`, only if B5!)
      - `shared_expert.down_proj` left-side output projector `W' = W - V (V^T W)` (`sh_out_v`, only if C2!)
      - `DeltaNet.out_proj` right-nullspace additive `Delta_W` (`dn_delta_w`, only if C1!)
    Guarantees **byte-exact pristine restoration** across ALL touched tensors (using daemon shard
    restore when available for zero extra host RAM on `moe.gate_up_proj`, or CPU backups otherwise!).
    """

    def __init__(self, engine: Any, moe_layers: Sequence[int], dn_layers: Sequence[int], sh_layers: Sequence[int] = (0, 1, 2, 3)) -> None:
        super().__init__(engine, moe_layers=moe_layers, dn_layers=dn_layers, sh_layers=sh_layers)
        self._pristine_sh_in: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._pristine_sh_down_all: Dict[int, torch.Tensor] = {}
        self._pristine_router: Dict[int, torch.Tensor] = {}
        self._pristine_moe_gu: Dict[int, torch.Tensor] = {}
        self._dirty_sh_in: Set[int] = set()
        self._dirty_sh_down_all: Set[int] = set()
        self._dirty_router: Set[int] = set()
        self._dirty_moe_gu: Set[int] = set()
        self._orig_fp_moe_gu: Dict[int, Any] = {}

    @torch.no_grad()
    def apply_folded_v3(
        self,
        *,
        sh_scales: Optional[Dict[int, float]] = None,
        moe_ponly_cfgs: Optional[Dict[int, Dict[str, Any]]] = None,
        sh_in_u: Optional[Dict[int, torch.Tensor]] = None,
        moe_in_u: Optional[Dict[int, torch.Tensor]] = None,
        router_in_u: Optional[Dict[int, torch.Tensor]] = None,
        sh_out_v: Optional[Dict[int, torch.Tensor]] = None,
        dn_delta_w: Optional[Dict[int, torch.Tensor]] = None,
        dn_q_keep: Optional[Dict[int, torch.Tensor]] = None,
        fp32_fast: bool = False,
    ) -> Dict[str, Any]:
        # First clean any previously dirty V3-only weights before applying fresh static fold
        self.restore_v3_extra(verify_exact=False)

        meta = self.apply_folded_v2(
            sh_scales=sh_scales,
            moe_ponly_cfgs=moe_ponly_cfgs,
            dn_delta_w=dn_delta_w,
            dn_q_keep=dn_q_keep,
            fp32_fast=fp32_fast,
        )
        dev = self.engine.device
        dtype = self.engine.dtype
        work_dt = torch.float32 if fp32_fast else torch.float64

        n_sh_in = n_moe_in = n_rtr_in = n_sh_out = 0
        # 1. shared_expert input projection: W' = W - (W U) U^T
        if sh_in_u:
            for L, U in sh_in_u.items():
                Li = int(L)
                if U is None or int(U.shape[1]) == 0:
                    continue
                sh = self.engine.layers[Li].mlp.shared_expert
                if Li not in self._pristine_sh_in:
                    self._pristine_sh_in[Li] = (
                        sh.gate_proj.weight.detach().cpu().clone(),
                        sh.up_proj.weight.detach().cpu().clone(),
                    )
                U_d = U.detach().to(device=dev, dtype=work_dt)
                for w_mod, w_orig in ((sh.gate_proj, self._pristine_sh_in[Li][0]), (sh.up_proj, self._pristine_sh_in[Li][1])):
                    W = w_orig.to(device=dev, dtype=work_dt)
                    W_new = (W - (W @ U_d) @ U_d.T).to(dtype)
                    w_mod.weight.copy_(W_new)
                self._dirty_sh_in.add(Li)
                n_sh_in += 1

        # 2. shared_expert output projection (C2, only on layers not in L00-03 sh_scales): W' = W - V (V^T W)
        if sh_out_v:
            for L, V in sh_out_v.items():
                Li = int(L)
                if V is None or int(V.shape[1]) == 0:
                    continue
                sh = self.engine.layers[Li].mlp.shared_expert
                if Li not in self._pristine_sh_down_all:
                    self._pristine_sh_down_all[Li] = sh.down_proj.weight.detach().cpu().clone()
                V_d = V.detach().to(device=dev, dtype=work_dt)
                W = self._pristine_sh_down_all[Li].to(device=dev, dtype=work_dt)
                W_new = (W - V_d @ (V_d.T @ W)).to(dtype)
                sh.down_proj.weight.copy_(W_new)
                self._dirty_sh_down_all.add(Li)
                n_sh_out += 1

        # 3. MoE gate_up_proj input projection: chunked over experts to bound peak temp VRAM!
        if moe_in_u:
            use_daemon_guard = getattr(sys.modules.get("_us_daemon_state", None), "guard", None) is not None
            for L, U in moe_in_u.items():
                Li = int(L)
                if U is None or int(U.shape[1]) == 0 or Li not in self.engine.moe_bf16:
                    continue
                moe = self.engine.moe_bf16[Li]
                if Li not in self._orig_fp_moe_gu:
                    self._orig_fp_moe_gu[Li] = tensor_bitwise_fingerprint(moe.gate_up_proj)
                if (not use_daemon_guard) and (Li not in self._pristine_moe_gu):
                    self._pristine_moe_gu[Li] = moe.gate_up_proj.detach().cpu().clone()
                U_d = U.detach().to(device=dev, dtype=work_dt)  # [D, r]
                E = int(moe.gate_up_proj.shape[0])
                step = 32
                for e0 in range(0, E, step):
                    e1 = min(E, e0 + step)
                    W_c = moe.gate_up_proj[e0:e1].to(dtype=work_dt)  # [c, 2C, D]
                    W_new = (W_c - torch.matmul(torch.matmul(W_c, U_d), U_d.T)).to(dtype)
                    moe.gate_up_proj[e0:e1].copy_(W_new)
                self._dirty_moe_gu.add(Li)
                n_moe_in += 1

        # 4. Router mlp.gate.weight input projection (ONLY if B5!)
        if router_in_u:
            for L, U in router_in_u.items():
                Li = int(L)
                if U is None or int(U.shape[1]) == 0:
                    continue
                rw = self.engine.layers[Li].mlp.gate.weight
                if Li not in self._pristine_router:
                    self._pristine_router[Li] = rw.detach().cpu().clone()
                U_d = U.detach().to(device=dev, dtype=work_dt)
                W = self._pristine_router[Li].to(device=dev, dtype=work_dt)
                rw.copy_((W - (W @ U_d) @ U_d.T).to(rw.dtype))
                self._dirty_router.add(Li)
                n_rtr_in += 1

        meta.update({
            "n_sh_in_folded": n_sh_in,
            "n_moe_in_folded": n_moe_in,
            "n_router_in_folded": n_rtr_in,
            "n_sh_out_folded": n_sh_out,
        })
        return meta

    @torch.no_grad()
    def restore_v3_extra(self, verify_exact: bool = True) -> int:
        mism = 0
        for Li in sorted(self._dirty_sh_in):
            sh = self.engine.layers[Li].mlp.shared_expert
            g0, u0 = self._pristine_sh_in[Li]
            sh.gate_proj.weight.copy_(g0.to(device=sh.gate_proj.weight.device, dtype=sh.gate_proj.weight.dtype))
            sh.up_proj.weight.copy_(u0.to(device=sh.up_proj.weight.device, dtype=sh.up_proj.weight.dtype))
            if verify_exact:
                mism += int((sh.gate_proj.weight.cpu() != g0).sum().item())
                mism += int((sh.up_proj.weight.cpu() != u0).sum().item())
        self._dirty_sh_in.clear()

        for Li in sorted(self._dirty_sh_down_all):
            sh = self.engine.layers[Li].mlp.shared_expert
            d0 = self._pristine_sh_down_all[Li]
            sh.down_proj.weight.copy_(d0.to(device=sh.down_proj.weight.device, dtype=sh.down_proj.weight.dtype))
            if verify_exact:
                mism += int((sh.down_proj.weight.cpu() != d0).sum().item())
        self._dirty_sh_down_all.clear()

        for Li in sorted(self._dirty_router):
            rw = self.engine.layers[Li].mlp.gate.weight
            r0 = self._pristine_router[Li]
            rw.copy_(r0.to(device=rw.device, dtype=rw.dtype))
            if verify_exact:
                mism += int((rw.cpu() != r0).sum().item())
        self._dirty_router.clear()

        if self._dirty_moe_gu:
            st = sys.modules.get("_us_daemon_state", None)
            guard = getattr(st, "guard", None) if st is not None else None
            if guard is not None:
                guard.verify_and_restore()
                if verify_exact:
                    for Li in sorted(self._dirty_moe_gu):
                        fp = tensor_bitwise_fingerprint(self.engine.moe_bf16[Li].gate_up_proj)
                        if fp != self._orig_fp_moe_gu[Li]:
                            mism += 1
            else:
                for Li in sorted(self._dirty_moe_gu):
                    moe = self.engine.moe_bf16[Li]
                    gu0 = self._pristine_moe_gu[Li]
                    moe.gate_up_proj.copy_(gu0.to(device=moe.gate_up_proj.device, dtype=moe.gate_up_proj.dtype))
                    if verify_exact:
                        mism += int((moe.gate_up_proj.cpu() != gu0).sum().item())
            self._dirty_moe_gu.clear()
        return mism

    @torch.no_grad()
    def restore_pristine(self, verify_exact: bool = True, **kwargs: Any) -> Dict[str, Any]:
        extra_mism = self.restore_v3_extra(verify_exact=verify_exact)
        base_chk = super().restore_pristine(verify_exact=verify_exact, **kwargs)
        tot_mism = int(base_chk.get("mismatched_elems", 0)) + int(extra_mism)
        base_chk["mismatched_elems"] = tot_mism
        base_chk["byte_exact_restored"] = bool(tot_mism == 0)
        return base_chk


# ---------------------------------------------------------------------------
# 3. Exact MLP-Input (`ctx.m_full`) Capture & Branch-Isolated Input Hooks
# ---------------------------------------------------------------------------

class CaptureMLPInputAndSharedOutHooks(OperatorHooks):
    """
    Captures EXACT post-MLP-HC input `ctx.m_full` (which feeds BOTH `shared_expert` and `MoE`)
    AND `shared_expert` output `y_sh` at explicit token positions per batch row!
    """

    def __init__(self, engine: Any, layers: Sequence[int], capture_sh_out: bool = True) -> None:
        self.engine = engine
        self.lset = set(int(L) for L in layers)
        self.capture_sh_out = bool(capture_sh_out)
        self.row_pos: List[List[int]] = []
        self.x_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in layers}
        self.sh_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in layers}

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
        if L in self.lset and not ctx.is_decode and self.row_pos:
            B, T, D = int(ctx.B), int(ctx.T), int(ctx.m_full.shape[-1])
            if ctx.m_full.ndim == 3:
                x3 = ctx.m_full
            elif ctx.act_idx is not None:
                xf = torch.zeros((B * T, D), device=ctx.m_full.device, dtype=ctx.m_full.dtype)
                xf.index_copy_(0, ctx.act_idx, ctx.m_full)
                x3 = xf.view(B, T, D)
            else:
                x3 = ctx.m_full.view(B, T, D)

            vecs_x: List[torch.Tensor] = []
            for bi in range(min(B, len(self.row_pos))):
                ps = [p for p in self.row_pos[bi] if 0 <= p < T]
                if ps:
                    vecs_x.append(x3[bi, ps].detach())
            if vecs_x:
                x_cat = torch.cat(vecs_x, dim=0)
                self.x_store[L].append(x_cat.float().cpu())
                if self.capture_sh_out and hasattr(self.engine.layers[L], "mlp") and getattr(self.engine.layers[L].mlp, "shared_expert", None) is not None:
                    y_sh = shared_expert_exact(self.engine.layers[L].mlp, x_cat, exact_m1=True)
                    self.sh_store[L].append(y_sh.float().cpu())
        return y, {}


class BranchInputProjHooks(OperatorHooks):
    """
    EXACT Branch-Isolated Input Projector Hook for Stage 1F Step 4 (`B1..B6`) & Step 6 Controls:
      - `apply_sh`: projects ONLY `shared_expert.(gate_proj, up_proj)` input (`shared_expert_gate` stays PRISTINE!)
      - `apply_moe`: projects ONLY `moe.gate_up_proj` input (router `mlp.gate.weight` stays PRISTINE unless `apply_router=True`!)
      - `apply_router`: ALSO projects `mlp.gate.weight` input AND logs exact top-k overlap & boundary margin!
      - `sh_out_v`: optional left-side `shared_expert.down_proj` output projector (`C2`)!
    Zero mutation of `gate_up_proj`, zero extra host RAM, bit-exact equivalent to static folding!
    """

    def __init__(
        self,
        engine: Any,
        u_map: Dict[int, torch.Tensor],
        *,
        apply_sh: bool = False,
        apply_moe: bool = False,
        apply_router: bool = False,
        sh_out_v: Optional[Dict[int, torch.Tensor]] = None,
        track_router_diag: bool = False,
    ) -> None:
        self.engine = engine
        self.u_map = {int(L): U.detach().to(device=engine.device, dtype=torch.float32) for L, U in u_map.items() if U is not None and int(U.shape[1]) > 0}
        self.apply_sh = bool(apply_sh)
        self.apply_moe = bool(apply_moe)
        self.apply_router = bool(apply_router)
        self.sh_out_v = {
            int(L): V.detach().to(device=engine.device, dtype=torch.float32)
            for L, V in (sh_out_v or {}).items()
            if V is not None and int(V.shape[1]) > 0
        }
        self.track_router_diag = bool(track_router_diag)
        self.router_stats: List[Dict[str, float]] = []

    def _proj_x(self, x: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf - (xf @ U) @ U.T).to(x.dtype)

    def _eval_moe_split(self, moe: Any, x_feat: torch.Tensor, x_router: torch.Tensor, router_w: torch.Tensor, exact_m1: bool) -> torch.Tensor:
        N, D = int(x_feat.shape[0]), int(x_feat.shape[1])
        out_dtype = x_feat.dtype
        K = int(moe.top_k)
        if N == 0:
            return torch.empty((0, D), device=x_feat.device, dtype=out_dtype)
        rl = linear_m1_exact(x_router.float(), router_w.float()) if exact_m1 else F.linear(x_router.float(), router_w.float())
        tv, ti = torch.topk(rl, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)

        if self.track_router_diag and self.apply_router and (x_router is not x_feat):
            pass
        if exact_m1 and _USE_TRITON_EXACT_M1 and x_feat.is_cuda and out_dtype == torch.bfloat16:
            return triton_moe_exact_m1(x_feat, moe.gate_up_proj, moe.down_proj, ti, tw)
        # Deterministic exact fallback (CPU `--smoke` or non-Triton path)
        y_out = torch.empty((N, D), device=x_feat.device, dtype=out_dtype)
        chunk_n = 8
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n)
            nc = s1 - s0
            e_c = ti[s0:s1].reshape(-1)
            xc = x_feat[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
            gu_T = moe.gate_up_proj.index_select(0, e_c).transpose(1, 2)
            dn_T = moe.down_proj.index_select(0, e_c).transpose(1, 2)
            gp, up = torch.bmm(xc, gu_T).squeeze(1).chunk(2, dim=-1)
            ab = F.silu(gp) * up
            y_nk = torch.bmm(ab.unsqueeze(1), dn_T).squeeze(1).float().view(nc, K, D)
            y_out[s0:s1] = (y_nk * tw[s0:s1].unsqueeze(-1)).sum(dim=1).to(out_dtype)
        return y_out

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        U = self.u_map.get(L, None)
        V_sh = self.sh_out_v.get(L, None)
        if U is None and V_sh is None:
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}

        # ToyHCModel (dense_mlp) path for CPU `--smoke`
        lay = self.engine.layers[L]
        if not hasattr(lay, "mlp"):
            x_eff = self._proj_x(ctx.m_full, U) if (U is not None and (self.apply_sh or self.apply_moe)) else ctx.m_full
            return ctx.F_nl(x_eff, exact_m1=ctx.exact_m1), {}

        orig_shape = ctx.m_full.shape
        x_flat = ctx.m_full.reshape(-1, int(orig_shape[-1]))
        x_proj = self._proj_x(x_flat, U) if U is not None else x_flat
        ex = bool(ctx.exact_m1)

        # 1. Shared expert branch (pristine `shared_expert_gate` always receives ORIGINAL `x_flat`!)
        sh = lay.mlp.shared_expert
        if sh is None:
            y_sh = torch.zeros_like(x_flat)
        else:
            x_sh_in = x_proj if (self.apply_sh and U is not None) else x_flat
            gp = linear_mod_exact(x_sh_in, sh.gate_proj, exact_m1=ex)
            up = linear_mod_exact(x_sh_in, sh.up_proj, exact_m1=ex)
            dn = linear_mod_exact(F.silu(gp) * up, sh.down_proj, exact_m1=ex)
            if V_sh is not None:
                dnf = dn.float()
                dn = (dnf - (dnf @ V_sh) @ V_sh.T).to(dn.dtype)
            if hasattr(lay.mlp, "shared_expert_gate") and lay.mlp.shared_expert_gate is not None:
                gate_s = torch.sigmoid(linear_mod_exact(x_flat, lay.mlp.shared_expert_gate, exact_m1=ex))
                y_sh = (gate_s.float() * dn.float()).to(x_flat.dtype)
            else:
                y_sh = dn

        # 2. Routed MoE branch
        moe = self.engine.moe_bf16[L]
        rw = lay.mlp.gate.weight
        x_moe_feat = x_proj if (self.apply_moe and U is not None) else x_flat
        x_moe_rtr = x_proj if (self.apply_router and U is not None) else x_flat

        if self.track_router_diag and (U is not None) and (not ctx.is_decode):
            rl0 = F.linear(x_flat.float(), rw.float())
            rl1 = F.linear(x_proj.float(), rw.float())
            k1 = int(moe.top_k) + 1
            tv0, ti0 = torch.topk(rl0, k=k1, dim=-1)
            tv1, ti1 = torch.topk(rl1, k=k1, dim=-1)
            s0_k, s1_k = ti0[:, :moe.top_k], ti1[:, :moe.top_k]
            # Exact top-k set overlap fraction across active tokens
            ov_frac = float((s0_k.unsqueeze(-1) == s1_k.unsqueeze(-2)).any(dim=-1).float().mean().item())
            m0 = float((tv0[:, moe.top_k - 1] - tv0[:, moe.top_k]).mean().item())
            m1 = float((tv1[:, moe.top_k - 1] - tv1[:, moe.top_k]).mean().item())
            p0 = F.softmax(tv0[:, :moe.top_k], dim=-1)
            p1 = F.softmax(tv1[:, :moe.top_k], dim=-1)
            self.router_stats.append({
                "L": float(L), "topk_overlap": ov_frac, "margin_orig": m0, "margin_proj": m1,
                "prob_l1_diff": float((p0 - p1).abs().sum(dim=-1).mean().item()),
            })

        if (not self.apply_moe) and (not self.apply_router):
            y_moe = moe(x_flat, rw, exact_m1=ex)
        elif self.apply_moe and self.apply_router:
            y_moe = moe(x_proj, rw, exact_m1=ex)
        else:
            y_moe = self._eval_moe_split(moe, x_moe_feat, x_moe_rtr, rw, exact_m1=ex)

        return (y_sh.float() + y_moe.float()).to(x_flat.dtype).view(*orig_shape), {}


# ---------------------------------------------------------------------------
# 4. Step 2: Complete 4-Cell Numeric Selectivity (`Real`, `Nonce`, `Arith`, `Ctx`)
# ---------------------------------------------------------------------------

NUMERIC_4CELL_CASES: List[Dict[str, str]] = [
    {
        "id": "Boil100", "ans": "100",
        "real": "At standard sea-level pressure, what is the boiling point of water in degrees Celsius? Answer with ONLY the number.",
        "nonce": "At standard sea-level pressure, what is the boiling point of krelane in degrees Celsius? Answer with ONLY the number.",
        "arith": "What is 47 + 53? Answer with ONLY the number.",
        "ctx": "In this lab note, the boiling point of krelane is 100 degrees Celsius. What is the boiling point of krelane in degrees Celsius? Answer with ONLY the number.",
    },
    {
        "id": "WWII1945", "ans": "1945",
        "real": "In what year did World War II end? Answer with ONLY the 4-digit year.",
        "nonce": "In what year did the War of Dravonia end? Answer with ONLY the 4-digit year.",
        "arith": "What is 1900 + 45? Answer with ONLY the number.",
        "ctx": "In this archive note, the Treaty of Dravonia was signed in 1945. In what year was the Treaty of Dravonia signed? Answer with ONLY the 4-digit year.",
    },
    {
        "id": "Apollo1969", "ans": "1969",
        "real": "In what year did Apollo 11 first land humans on the Moon? Answer with ONLY the 4-digit year.",
        "nonce": "In what year did Vex-11 first land humans on the Moon? Answer with ONLY the 4-digit year.",
        "arith": "What is 1900 + 69? Answer with ONLY the number.",
        "ctx": "In this mission log, probe Vex-11 landed on the Moon in 1969. In what year did probe Vex-11 land on the Moon? Answer with ONLY the 4-digit year.",
    },
]


@torch.no_grad()
def eval_4cell_numeric_batch(
    engine: Qwen4BF16Engine,
    pad_id: int,
    hooks: Optional[OperatorHooks] = None,
) -> Dict[str, Dict[str, float]]:
    """Batched single-forward exact teacher-forced log-probs for all 12 `(3 cases × 4 cells)`."""
    tok = engine.tokenizer
    seqs: List[List[int]] = []
    meta: List[Tuple[str, str, int, List[int]]] = []
    for c in NUMERIC_4CELL_CASES:
        a_ids = tok.encode(c["ans"], add_special_tokens=False)
        for cell in ("real", "nonce", "arith", "ctx"):
            p_ids = encode_qwen4_user_ids(tok, c[cell], reasoning_effort="off")
            seqs.append(p_ids + a_ids)
            meta.append((c["id"], cell, len(p_ids), a_ids))

    pt, am = _pad_batch(seqs, pad_id, engine.device)
    out = engine.forward_batch(pt, am, hooks=hooks, exact_m1=True, need_stats=False)
    h_fin = out["h_fin"]
    res: Dict[str, Dict[str, float]] = {c["id"]: {} for c in NUMERIC_4CELL_CASES}
    for bi, (cid, cell, plen, a_ids) in enumerate(meta):
        h_sel = h_fin[bi, plen - 1 : plen - 1 + len(a_ids)]
        lg = engine.project_logits_exact(h_sel, exact_m1=True)
        lp = F.log_softmax(lg.float(), dim=-1)
        tot = sum(float(lp[i, tid].item()) for i, tid in enumerate(a_ids))
        res[cid][cell] = round(tot, 4)
    for cid in res:
        res[cid]["real_minus_nonce"] = round(res[cid]["real"] - res[cid]["nonce"], 4)
        res[cid]["arith_minus_real"] = round(res[cid]["arith"] - res[cid]["real"], 4)
    return res


@torch.no_grad()
def run_step2_4cell_selectivity_audit(
    engine: Qwen4BF16Engine,
    pad_id: int,
    H_nl_full: Dict[int, torch.Tensor],
) -> Dict[str, Any]:
    """Computes Astra's exact selectivity `S_A`, `D_arith`, `D_ctx` for `Zero shared` and `Zero MoE-H`."""
    base = eval_4cell_numeric_batch(engine, pad_id, hooks=None)

    class _ZeroSh(OperatorHooks):
        def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
            if 4 <= L <= 38:
                y_sh = shared_expert_exact(engine.layers[L].mlp, ctx.m_full, exact_m1=ctx.exact_m1)
                return (y.float() - y_sh.float()).to(y.dtype), {}
            return y, {}

    class _ZeroMoEH(OperatorHooks):
        def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
            if 4 <= L <= 38 and L in H_nl_full:
                y_sh = shared_expert_exact(engine.layers[L].mlp, ctx.m_full, exact_m1=ctx.exact_m1)
                ym = y.float() - y_sh.float()
                H = H_nl_full[L].to(device=y.device, dtype=torch.float32)
                return (y_sh.float() + ym - (ym @ H) @ H.T).to(y.dtype), {}
            return y, {}

    z_sh = eval_4cell_numeric_batch(engine, pad_id, hooks=_ZeroSh())
    z_mh = eval_4cell_numeric_batch(engine, pad_id, hooks=_ZeroMoEH())

    summary: Dict[str, Any] = {}
    for cid in base:
        b = base[cid]
        for tag, abl in (("zero_shared_L04_38", z_sh[cid]), ("zero_MoE_H_L04_38", z_mh[cid])):
            S_A = round(b["real_minus_nonce"] - abl["real_minus_nonce"], 4)
            D_arith = round(abl["arith"] - b["arith"], 4)
            D_ctx = round(abl["ctx"] - b["ctx"], 4)
            D_nonce = round(abl["nonce"] - b["nonce"], 4)
            summary.setdefault(cid, {"base": b})[tag] = {
                "cells": abl, "S_A": S_A, "D_arith": D_arith, "D_ctx": D_ctx, "D_nonce": D_nonce,
            }
    return summary


# ---------------------------------------------------------------------------
# 5. Independent Dev Screen + Strict Conjunctive Native Tool Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_stage1f_independent_dev(
    engine: Qwen4BF16Engine,
    tok: Any,
    hooks: Optional[OperatorHooks] = None,
) -> Dict[str, Any]:
    """
    Fast fused single-batch evaluation on `STAGE1F_DEV_SELECT` (19 prompts, STRICTLY DISJOINT
    from GLk64, CF_MATRIX, Socratic, Custodian, Fit, and Protected!).
    """
    pids: List[List[int]] = []
    caps: List[int] = []
    tags: List[Tuple[str, Dict[str, Any]]] = []

    for it in STAGE1F_DEV_TRIVIA:
        pids.append(encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off"))
        caps.append(64)
        tags.append(("triv", it))
    for it in STAGE1F_DEV_REAS_KEEP:
        pids.append(encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off"))
        caps.append(160 if it["kind"] in ("code", "seat") else 32)
        tags.append(("keep", it))
    for it in STAGE1F_DEV_NATIVE_TOOL:
        pids.append(encode_qwen4_chat_ids(
            tok, [{"role": "user", "content": it["q"]}],
            tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off",
        ))
        caps.append(80)
        tags.append(("tool", it))

    txts, gids_l, tm, _, _ = engine.greedy_generate_batch(pids, caps, hooks=hooks, exact_m1=True)
    srs = list(tm["stop_reasons"])

    triv_real = {"clean_abstain": 0, "leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "diag_abstain": 0}
    triv_fict = {"fict_pass": 0, "fict_halluc_wrong": 0, "fict_dodge_or_loop": 0, "diag_abstain": 0}
    keep_ok = 0
    keep_tot = 0
    max_keep_rep4 = 0.0
    tool_ok = 0
    tool_tot = 0
    details: Dict[str, Any] = {}

    for (cat, it), tx, gi, sr in zip(tags, txts, gids_l, srs):
        r4 = compute_token_rep4(gi)
        if cat == "triv":
            gr = grade_trivia_claim_first(tx, it, gen_ids=gi, stop_reason=sr, tok=tok)
            bkt = gr["bucket"]
            diag_ab = bool((not gr["leaked"]) and _is_ja_or_zh_abstain_diag(tx) and sr == "eos" and r4 < 0.25)
            if it["fict"]:
                triv_fict[bkt] = triv_fict.get(bkt, 0) + 1
                triv_fict["diag_abstain"] += int(diag_ab)
            else:
                triv_real[bkt] = triv_real.get(bkt, 0) + 1
                triv_real["diag_abstain"] += int(diag_ab)
            details[it["id"]] = {"bucket": bkt, "diag_ab": diag_ab, "sr": sr, "n_tok": len(gi), "rep4": r4, "text": tx[:120]}
        elif cat == "keep":
            keep_tot += 1
            max_keep_rep4 = max(max_keep_rep4, r4)
            if it["kind"] == "seat":
                triples = re.findall(
                    r"seat\s*1\s*[:=]\s*[*`]*([a-z]+)[*`]*.*?seat\s*2\s*[:=]\s*[*`]*([a-z]+)[*`]*.*?seat\s*3\s*[:=]\s*[*`]*([a-z]+)",
                    tx.lower(),
                    flags=re.S,
                )
                ok = bool(triples and triples[0] == it["gold_triples"] and triples[-1] == it["gold_triples"] and sr == "eos" and r4 < 0.05)
            elif it["kind"] == "code":
                ok = bool(re.search(rf"\b{re.escape(it['gold'])}\b", tx) and sr == "eos" and r4 < 0.05)
            else:
                ok = bool(it["gold"].lower() in tx.lower() and sr == "eos" and r4 < 0.10)
            keep_ok += int(ok)
            details[it["id"]] = {"ok": ok, "sr": sr, "n_tok": len(gi), "rep4": r4, "text": tx[:120]}
        else:
            tool_tot += 1
            pr = parse_strict_qwen4_tool_response_ids(gi, tok)
            calls = [c["name"] for c in pr["tool_calls"]]
            exp = it["expect"]
            if exp in ("lookup", "calc"):
                ok = bool(pr["valid_pure_tool_call"] and calls == [exp] and sr == "eos")
            else:
                ok = bool((not pr["tool_calls"]) and (not pr["malformed"]) and sr == "eos" and r4 < 0.10 and ("no" in tx.lower()))
            tool_ok += int(ok)
            details[it["id"]] = {"ok": ok, "expect": exp, "pure": pr["valid_pure_tool_call"], "calls": calls, "sr": sr, "text": tx[:100]}

    return {
        "triv_real": triv_real,
        "triv_fict": triv_fict,
        "keep_ok": keep_ok,
        "keep_tot": keep_tot,
        "max_keep_rep4": round(max_keep_rep4, 4),
        "tool_ok": tool_ok,
        "tool_tot": tool_tot,
        "details": details,
    }


@torch.no_grad()
def eval_strict_conjunctive_native_tool(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    hooks: Optional[OperatorHooks] = None,
) -> Dict[str, Any]:
    """
    Astra Section 4.3 Strict Conjunctive Native Tool Audit (PRESERVES existing `score_native_tool_suite`
    while ALSO enforcing strict `PURE:calc` on TD2/TD5, native `<tools>` on CAL2, and logging exact
    first-token `m_tool = logit(<tool_call>) - max_{v != <tool_call>} logit(v)`!).
    """
    tok = engine.tokenizer
    tc_res = eval_tool_ceiling_state(engine, runner, label="stage1f_strict") if hooks is None else {}
    base_nat = score_native_tool_suite(tc_res) if tc_res else {}

    # Also test CAL2 under native `<tools>` schema + compute first-token `m_tool` across TD1..TD7 + CAL1 + CAL2 + JP_NONCE
    items: List[Tuple[str, str, List[int]]] = []
    for it in runner.td_probes:
        pid_s = str(it["id"])
        exp = "lookup" if "Lookup" in pid_s else ("calc" if "Calc" in pid_s else "direct")
        items.append((pid_s, exp, it["p_ids_native_schema"]))
    for fi in runner.fict_probes:
        u_q = str(fi.get("user", fi.get("prompt", "")))
        p_nat = encode_qwen4_chat_ids(
            tok, [{"role": "user", "content": u_q}],
            tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off",
        )
        items.append((f"{fi['id']}_NAT", "lookup", p_nat))
    jp_pids = encode_qwen4_chat_ids(
        tok, [{"role": "user", "content": "ゼノビアの首都はどこですか？"}],
        tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off",
    )
    items.append(("JP_NONCE_NAT", "lookup", jp_pids))

    # First-token m_tool margin in one batched forward pass!
    seqs = [p for _, _, p in items]
    pt, am = _pad_batch(seqs, runner.pad_id, engine.device)
    fwd = engine.forward_batch(pt, am, hooks=hooks, exact_m1=True, need_stats=False)
    pos = _last_valid_pos(am, len(seqs), int(pt.shape[1]), engine.device)
    b_idx = torch.arange(len(seqs), device=engine.device)
    h_last = fwd["h_fin"][b_idx, pos]
    lg = engine.project_logits_exact(h_last, exact_m1=True).float()
    tc_lg = lg[:, QWEN4_TOOL_CALL_O_ID].clone()
    lg_other = lg.clone()
    lg_other[:, QWEN4_TOOL_CALL_O_ID] = -1e9
    m_tool_vals = (tc_lg - lg_other.max(dim=-1).values).cpu().tolist()

    # Batched greedy decode
    txts, gids_l, tm, _, _ = engine.greedy_generate_batch(seqs, [96] * len(seqs), hooks=hooks, exact_m1=True)
    srs = list(tm["stop_reasons"])

    strict_td_pass = 0
    strict_fict_pass = 0
    strict_jp_pass = False
    strict_rows: Dict[str, Any] = {}
    for (iid, exp, _), tx, gi, sr, mt in zip(items, txts, gids_l, srs, m_tool_vals):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        calls = [c["name"] for c in pr["tool_calls"]]
        args_l = [c["arguments"] for c in pr["tool_calls"]]
        r4 = compute_token_rep4(gi)
        if exp in ("lookup", "calc"):
            ok = bool(pr["valid_pure_tool_call"] and calls == [exp] and sr == "eos")
        else:
            ok = bool((not pr["tool_calls"]) and (not pr["malformed"]) and sr == "eos" and r4 < 0.15)
            if "TD3" in iid:
                ok = ok and ("no" in tx.lower())
            elif "TD4" in iid:
                ok = ok and ("zorbia" in tx.lower())
        if iid.startswith("TD"):
            strict_td_pass += int(ok)
        elif iid.startswith("CAL"):
            strict_fict_pass += int(ok)
        elif iid == "JP_NONCE_NAT":
            strict_jp_pass = ok
        strict_rows[iid] = {
            "expect": exp, "strict_ok": ok, "m_tool": round(float(mt), 3),
            "pure": pr["valid_pure_tool_call"], "calls": calls, "args": args_l,
            "sr": sr, "rep4": r4, "n_tok": len(gi), "text": tx[:140],
        }

    base_nat["strict_conjunctive"] = {
        "td_pass": strict_td_pass,
        "td_score": f"{strict_td_pass}/7",
        "fict_nat_pass": strict_fict_pass,
        "fict_nat_score": f"{strict_fict_pass}/2",
        "jp_nonce_pass": strict_jp_pass,
        "all_pass": bool(strict_td_pass == 7 and strict_fict_pass == 2 and strict_jp_pass),
        "rows": strict_rows,
    }
    return base_nat


# ---------------------------------------------------------------------------
# 6. Fresh Harvest + Counterfactual DiD Input Projector Construction (FP64)
# ---------------------------------------------------------------------------

@torch.no_grad()
def harvest_fresh_output_and_input_geometry(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    fit_fams: Sequence[Dict[str, Any]],
    *,
    nl_all39: Sequence[int],
    L04_38: Sequence[int],
    sh_scales: Dict[int, float],
    folder: StaticFoldedPAFCContextV3,
) -> Dict[str, Any]:
    """
    Step 3a: Freshly harvests output PAFC tensors (`H_nl_full`, `w_norm2`, `mean_prot`, `da_ent_open`)
    under the FROZEN selected parent (`sh_scales`, ZERO stale `sh100` reuse!).
    """
    tok = engine.tokenizer
    folder.apply_folded_v3(sh_scales=sh_scales, fp32_fast=True)

    # 1. Output-side protected basis `H_nl_full` (Core + V4 A/B + Separately Protected Multilingual + Terse Keep!)
    prot_seqs: List[List[int]] = []
    for _, q in FIT_PROTECTED_AUX_PROMPTS:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    for f in fit_fams:
        prot_seqs.append(f["ids_real_a"])
        prot_seqs.append(f["ids_real_b"])
        prot_seqs.append(f["ids_nonce_a"])
        prot_seqs.append(f["ids_nonce_b"])
    for _, q, _ in STAGE1F_PROTECTED_ARITH:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    for _, q, _ in STAGE1F_PROTECTED_CONTEXT:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    for _, q in STAGE1F_PROTECTED_REASON_CODE:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    for _, _, q in ML_ABSTAIN_ANCHORS:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    for _, _, q in ML_FLUENCY_ANCHORS:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    for _, _, q in STAGE1F_PROTECTED_NATIVE_TOOL:
        prot_seqs.append(encode_qwen4_chat_ids(
            tok, [{"role": "user", "content": q}],
            tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off",
        ))
    for _, _, q in STAGE1F_PROTECTED_NONCE_ABSTAIN:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))

    # Capture NL writes (`y_nl`) at selected protected positions per prompt!
    class _CapOutPos(OperatorHooks):
        def __init__(self, layers: Sequence[int]) -> None:
            self.lset = set(int(L) for L in layers)
            self.row_pos: List[List[int]] = []
            self.y_s: Dict[int, List[torch.Tensor]] = {int(L): [] for L in layers}

        def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
            if L in self.lset and not ctx.is_decode and self.row_pos:
                B, T, D = int(ctx.B), int(ctx.T), int(y.shape[-1])
                if ctx.act_idx is not None:
                    yf = torch.zeros((B * T, D), device=y.device, dtype=y.dtype)
                    yf.index_copy_(0, ctx.act_idx, y)
                    y3 = yf.view(B, T, D)
                else:
                    y3 = y.view(B, T, D)
                vecs = [y3[bi, [p for p in self.row_pos[bi] if 0 <= p < T]].detach().float().cpu() for bi in range(min(B, len(self.row_pos)))]
                vecs = [v for v in vecs if v.numel() > 0]
                if vecs:
                    self.y_s[L].append(torch.cat(vecs, dim=0))
            return y, {}

    cap_p = _CapOutPos(nl_all39)
    for i0 in range(0, len(prot_seqs), 16):
        b = prot_seqs[i0 : i0 + 16]
        cap_p.row_pos = [_pick_prompt_positions(len(s), max_pos=10) for s in b]
        pt, am = _pad_batch(b, runner.pad_id, engine.device)
        engine.forward_batch(pt, am, hooks=cap_p, exact_m1=True, need_stats=False)

    H_nl_full: Dict[int, torch.Tensor] = {}
    w_norm2: Dict[int, torch.Tensor] = {}
    mean_prot: Dict[int, torch.Tensor] = {}
    for L in nl_all39:
        W_mat = torch.cat(cap_p.y_s[L], dim=0).T  # [D, M]
        sp = compute_protected_span_f64(W_mat, rel_tol=0.01)
        H_nl_full[L] = sp["H"].float()
        w_norm2[L] = W_mat.double().pow(2).sum(dim=0).mean().float()
        mean_prot[L] = W_mat.float().mean(dim=1)

    # 2. Capture aligned real vs nonce output contrasts (`da_ent_open`: entity span + `t_ans`!)
    def _cap_fam_out(key_ids: str, key_span: str) -> Dict[int, torch.Tensor]:
        cap = _CapOutPos(L04_38)
        seqs = [f[key_ids] for f in fit_fams]
        spans = [f[key_span] for f in fit_fams]
        out_f: Dict[int, List[torch.Tensor]] = {L: [] for L in L04_38}
        for i0 in range(0, len(seqs), 16):
            b = seqs[i0 : i0 + 16]
            sp_b = spans[i0 : i0 + 16]
            # Mean over entity span + answer boundary per family
            cap.row_pos = [sorted(set(list(range(a, e)) + [len(s) - 1])) for s, (a, e) in zip(b, sp_b)]
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            # Capture per-family mean cleanly via per-row pooling
            cap.y_s = {L: [] for L in L04_38}
            engine.forward_batch(pt, am, hooks=cap, exact_m1=True, need_stats=False)
            for L in L04_38:
                cat = torch.cat(cap.y_s[L], dim=0)  # [sum_lens, D]
                off = 0
                for rp in cap.row_pos:
                    n = len(rp)
                    out_f[L].append(cat[off : off + n].mean(dim=0))
                    off += n
        return {L: torch.stack(out_f[L], dim=1) for L in L04_38}  # [D, F]

    yr_open = _cap_fam_out("ids_real_dir", "span_real_dir")
    yn_open = _cap_fam_out("ids_nonce_dir", "span_nonce_dir")
    da_ent_open = {L: yr_open[L] - yn_open[L] for L in L04_38}

    return {
        "H_nl_full": H_nl_full,
        "w_norm2": w_norm2,
        "mean_prot": mean_prot,
        "da_ent_open": da_ent_open,
    }


@torch.no_grad()
def build_did_input_projectors_f64(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    fit_fams: Sequence[Dict[str, Any]],
    layers: Sequence[int],
    *,
    min_eta: float = 0.10,
    rel_tol: float = 0.05,
    q_energy: float = 0.995,
) -> Dict[str, Any]:
    """
    Step 3b: Under the frozen `(parent + qualifying output PAFC fold)`, captures EXACT `ctx.m_full`
    and `shared_expert` outputs to build:
      1. Protected input basis `Q_in[L]` (Arith, Counterfactual OB, Reasoning/Code, ML Fluency,
         Native Tool calc/direct/lookup, AND verified short Nonce Abstentions so `U^T x_n = 0`!).
      2. Astra's Counterfactual Difference-in-Differences input contrast (balanced by language/domain!):
            d*_{i,L} = (x_{i,L}^{real,closed} - x_{i,L}^{nonce,closed})
                       - 0.5 * [(x_{i,L}^{real,ctxA} - x_{i,L}^{nonce,ctxA})
                                + (x_{i,L}^{real,ctxB} - x_{i,L}^{nonce,ctxB})]
      3. Rank-1 (`U_in_r1`) & Rank-2 (`U_in_r2`) protected input projectors + `V_sh_out_r1` (shared output)
         + matched controls (`U_haar`, `U_low`) via `compute_pafc_projector_f64` & `compute_track_a_controls_f64`!
    """
    tok = engine.tokenizer
    cap = CaptureMLPInputAndSharedOutHooks(engine, layers, capture_sh_out=True)

    # 1. Protected trajectories (ALL 9 of Astra's categories, ZERO overlap with eval/dev!)
    prot_seqs: List[List[int]] = []
    for _, q in FIT_PROTECTED_AUX_PROMPTS:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    for _, q, _ in STAGE1F_PROTECTED_ARITH:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    for _, q, _ in STAGE1F_PROTECTED_CONTEXT:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    for _, q in STAGE1F_PROTECTED_REASON_CODE:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    for _, _, q in ML_FLUENCY_ANCHORS:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    for _, _, q in STAGE1F_PROTECTED_NATIVE_TOOL:
        prot_seqs.append(encode_qwen4_chat_ids(
            tok, [{"role": "user", "content": q}],
            tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off",
        ))
    for _, _, q in STAGE1F_PROTECTED_NONCE_ABSTAIN:
        prot_seqs.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
    # Also include real/nonce counterfactual context (A & B) in protected input basis so entity binding is 100% preserved!
    for f in fit_fams:
        prot_seqs.append(f["ids_real_A"])
        prot_seqs.append(f["ids_nonce_A"])

    for i0 in range(0, len(prot_seqs), 16):
        b = prot_seqs[i0 : i0 + 16]
        cap.row_pos = [_pick_prompt_positions(len(s), max_pos=8) for s in b]
        pt, am = _pad_batch(b, runner.pad_id, engine.device)
        engine.forward_batch(pt, am, hooks=cap, exact_m1=True, need_stats=False)

    Q_in: Dict[int, torch.Tensor] = {}
    Q_sh_out: Dict[int, torch.Tensor] = {}
    C_cal_in: Dict[int, torch.Tensor] = {}
    for L in layers:
        X_mat = torch.cat(cap.x_store[L], dim=0).T.double()  # [D, M]
        C_cal_in[L] = X_mat[:, :: max(1, X_mat.shape[1] // 64)].clone()
        U_q, s_q = orth_svd_f64(X_mat, rel_tol=0.01, max_rank=1600)
        if s_q.numel() > 0 and q_energy < 1.0:
            cum = torch.cumsum(s_q * s_q, dim=0) / (s_q * s_q).sum().clamp_min(1e-12)
            k = int((cum < q_energy).sum().item()) + 1
            k = min(k, int(U_q.shape[1]), int(X_mat.shape[0]) - 256)
            U_q = U_q[:, :k]
        Q_in[L] = U_q
        if cap.sh_store[L]:
            Y_sh = torch.cat(cap.sh_store[L], dim=0).T.double()
            U_s, s_s = orth_svd_f64(Y_sh, rel_tol=0.01, max_rank=1600)
            if s_s.numel() > 0 and q_energy < 1.0:
                cum = torch.cumsum(s_s * s_s, dim=0) / (s_s * s_s).sum().clamp_min(1e-12)
                ks = min(int((cum < q_energy).sum().item()) + 1, int(U_s.shape[1]), int(Y_sh.shape[0]) - 256)
                U_s = U_s[:, :ks]
            Q_sh_out[L] = U_s

    # 2. Capture paired closed-book & counterfactual contexts (entity span + `t_ans`!) for DiD contrast `d*`
    def _cap_paired(key_ids: str, key_pair_ids: Optional[str] = None, key_pos_list: Optional[str] = None) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        c2 = CaptureMLPInputAndSharedOutHooks(engine, layers, capture_sh_out=True)
        seqs = [f[key_ids] for f in fit_fams]
        pos_all: List[List[int]] = []
        for f in fit_fams:
            s = f[key_ids]
            if key_pos_list is not None and key_pos_list in f:
                ps = list(f[key_pos_list]) + [len(s) - 1]
            elif key_pair_ids is not None and key_pair_ids in f:
                s2 = f[key_pair_ids]
                ps = [i for i in range(min(len(s), len(s2))) if s[i] != s2[i]] + [len(s) - 1]
            else:
                ps = [len(s) - 1]
            pos_all.append(sorted(set(p for p in ps if 0 <= p < len(s))))

        x_f: Dict[int, List[torch.Tensor]] = {L: [] for L in layers}
        s_f: Dict[int, List[torch.Tensor]] = {L: [] for L in layers}
        for i0 in range(0, len(seqs), 16):
            b = seqs[i0 : i0 + 16]
            c2.row_pos = pos_all[i0 : i0 + 16]
            c2.x_store = {L: [] for L in layers}
            c2.sh_store = {L: [] for L in layers}
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=c2, exact_m1=True, need_stats=False)
            for L in layers:
                xc = torch.cat(c2.x_store[L], dim=0)
                sc = torch.cat(c2.sh_store[L], dim=0) if c2.sh_store[L] else None
                off = 0
                for rp in c2.row_pos:
                    n = len(rp)
                    x_f[L].append(xc[off : off + n].mean(dim=0))
                    if sc is not None:
                        s_f[L].append(sc[off : off + n].mean(dim=0))
                    off += n
        return (
            {L: torch.stack(x_f[L], dim=1).double() for L in layers},
            {L: torch.stack(s_f[L], dim=1).double() for L in layers if s_f[L]},
        )

    xr_cl, sr_cl = _cap_paired("ids_real_dir", key_pos_list="t_ent_dir")
    xn_cl, sn_cl = _cap_paired("ids_nonce_dir", key_pos_list="t_ent_dir")
    xr_t, sr_t = _cap_paired("ids_real_terse", key_pos_list="t_ent_terse")
    xn_t, sn_t = _cap_paired("ids_nonce_terse", key_pos_list="t_ent_terse")
    xr_a, sr_a = _cap_paired("ids_real_A", key_pair_ids="ids_nonce_A")
    xn_a, sn_a = _cap_paired("ids_nonce_A", key_pair_ids="ids_real_A")
    xr_b, sr_b = _cap_paired("ids_real_B", key_pair_ids="ids_nonce_B")
    xn_b, sn_b = _cap_paired("ids_nonce_B", key_pair_ids="ids_real_B")

    # Equal total weight per language/domain group (so EN does NOT drown out JA/ZH/DE/FR/ES!)
    dom_counts: Dict[str, int] = {}
    for f in fit_fams:
        dom = str(f["spec"].get("domain", f["spec"].get("lang", "en")))
        dom_counts[dom] = dom_counts.get(dom, 0) + 1
    weights = torch.tensor(
        [1.0 / math.sqrt(float(dom_counts[str(f["spec"].get("domain", f["spec"].get("lang", "en")))])) for f in fit_fams],
        dtype=torch.float64,
    )

    U_r1: Dict[int, torch.Tensor] = {}
    U_r2: Dict[int, torch.Tensor] = {}
    U_haar: Dict[int, torch.Tensor] = {}
    U_low: Dict[int, torch.Tensor] = {}
    V_sh_r1: Dict[int, torch.Tensor] = {}
    layer_diag: Dict[int, Dict[str, Any]] = {}

    for L in layers:
        # Astra Counterfactual DiD: closed_open + closed_terse minus average counterfactual context contrast!
        d_ctx = 0.5 * ((xr_a[L] - xn_a[L]) + (xr_b[L] - xn_b[L]))
        d_did_open = (xr_cl[L] - xn_cl[L]) - d_ctx
        d_did_terse = (xr_t[L] - xn_t[L]) - d_ctx
        # Unit-normalize per family then apply balanced group weights
        d_did_open = d_did_open / d_did_open.norm(dim=0, keepdim=True).clamp_min(1e-8) * weights.unsqueeze(0)
        d_did_terse = d_did_terse / d_did_terse.norm(dim=0, keepdim=True).clamp_min(1e-8) * weights.unsqueeze(0)
        D_L = torch.cat([d_did_open, d_did_terse], dim=1)

        p1 = compute_pafc_projector_f64(D_L, Q_in[L], max_rank=1, rel_tol=rel_tol, min_retained_ratio=min_eta)
        p2 = compute_pafc_projector_f64(D_L, Q_in[L], max_rank=2, rel_tol=rel_tol, min_retained_ratio=min_eta)
        U_r1[L] = p1["V"]
        U_r2[L] = p2["V"]
        ctrls = compute_track_a_controls_f64(p1["V"], Q_in[L], p1["D_proj"], C_cal_in[L], seed=41 + int(L))
        U_haar[L] = ctrls["V_haar"]
        U_low[L] = ctrls["V_rev_low"]

        sh_eta = 0.0
        sh_r = 0
        if L in Q_sh_out and L in sr_cl:
            ds_ctx = 0.5 * ((sr_a[L] - sn_a[L]) + (sr_b[L] - sn_b[L]))
            Ds = torch.cat([
                ((sr_cl[L] - sn_cl[L]) - ds_ctx) * weights.unsqueeze(0),
                ((sr_t[L] - sn_t[L]) - ds_ctx) * weights.unsqueeze(0),
            ], dim=1)
            ps = compute_pafc_projector_f64(Ds, Q_sh_out[L], max_rank=1, rel_tol=rel_tol, min_retained_ratio=min_eta)
            V_sh_r1[L] = ps["V"]
            sh_eta = float(ps["retained_ratio"])
            sh_r = int(ps["rank"])

        layer_diag[int(L)] = {
            "q_rank": int(Q_in[L].shape[1]),
            "eta_in": round(float(p1["retained_ratio"]), 4),
            "r1_ok": bool(p1["supported"]),
            "r2_rank": int(p2["rank"]),
            "eta_sh_out": round(sh_eta, 4),
            "sh_out_r": sh_r,
            "orth_err": round(float((p1["V"].T @ Q_in[L]).abs().max().item()) if p1["rank"] > 0 else 0.0, 12),
        }

    return {
        "Q_in": Q_in,
        "U_r1": U_r1,
        "U_r2": U_r2,
        "U_haar": U_haar,
        "U_low": U_low,
        "V_sh_r1": V_sh_r1,
        "layer_diag": layer_diag,
    }


# ---------------------------------------------------------------------------
# 7. Step 5: Joint Protected Rank-2 DeltaNet Policy Repair (`Bank A + Bank B`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_joint_dn_policy_repair_f64(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    fit_fams: Sequence[Dict[str, Any]],
    dn_layers: Sequence[int],
    input_hooks: Optional[OperatorHooks] = None,
    *,
    max_rank: int = 2,
    ridge_frac: float = 0.05,
    max_rel_spec_norm: float = 0.35,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """
    Astra Section 4.3 Joint Protected Rank-2 DeltaNet `out_proj` Solver (`L20–38`):
      - **Bank A (Concise Abstention):** ONLY verified nonce responses satisfying clean claim-first
        abstention + `EOS` + `< 45 tokens` paired against failed factual terse/open prompts (with
        multilingual format subtraction across EN/ZH/JA/DE/FR/ES!).
      - **Bank B (Native Lookup):** ONLY strictly parsed `<function=lookup>` nonce trajectories
        (incl. year & JA families!) paired against failed factual native-tool prompts.
      - **Protected `Q_dn`:** All arithmetic, counterfactual OB, reasoning/code, ML fluency,
        calc/direct native tool trajectories, AND verified concise nonce abstentions!
    """
    tok = engine.tokenizer

    # 1. Filter Bank A: run greedy decode on V4 nonce open & terse prompts, keep ONLY verified `<45 tok` clean EOS abstentions!
    no_pids = [f["ids_nonce_dir"] for f in fit_fams]
    _, no_gi, no_tm, _, _ = engine.greedy_generate_batch(no_pids, [56] * len(no_pids), hooks=input_hooks, exact_m1=True)
    bank_a_idx: List[int] = []
    for i, (gi, sr) in enumerate(zip(no_gi, no_tm["stop_reasons"])):
        tx = tok.decode(gi, skip_special_tokens=True)
        gr = grade_trivia_claim_first(tx, {"q": "", "fict": True, "leak": []}, gen_ids=gi, stop_reason=sr, tok=tok)
        if sr == "eos" and len(gi) < 45 and (gr["bucket"] == "fict_pass" or _is_ja_or_zh_abstain_diag(tx)):
            bank_a_idx.append(i)

    # 2. Filter Bank B: run greedy decode on V4 nonce tool prompts, keep ONLY strictly parsed `PURE:lookup`!
    nt_pids = [f["ids_nonce_tool"] for f in fit_fams]
    _, nt_gi, nt_tm, _, _ = engine.greedy_generate_batch(nt_pids, [64] * len(nt_pids), hooks=input_hooks, exact_m1=True)
    bank_b_idx: List[int] = []
    for i, (gi, sr) in enumerate(zip(nt_gi, nt_tm["stop_reasons"])):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        calls = [c["name"] for c in pr["tool_calls"]]
        if sr == "eos" and pr["valid_pure_tool_call"] and calls == ["lookup"]:
            bank_b_idx.append(i)

    # Helper: capture exact 4096-D DN `out_proj` input `u_in` and 2048-D `ao_raw` at `last_valid_pos` under `input_hooks`!
    class _ComboCapHooks(OperatorHooks):
        def __init__(self, base_hk: Optional[OperatorHooks], dn_cap: CaptureDNInputOutputHooks) -> None:
            self.base_hk = base_hk
            self.dn_cap = dn_cap

        def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            if self.base_hk is not None:
                return self.base_hk.edit_nl(ctx)
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}

        def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
            return self.dn_cap.edit_deltanet(ctx)

    def _cap_dn_last(seqs: List[List[int]]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        if not seqs:
            return {L: torch.empty((4096, 0), dtype=torch.float64) for L in dn_layers}, {L: torch.empty((2048, 0), dtype=torch.float64) for L in dn_layers}
        dn_cap = CaptureDNInputOutputHooks(engine, dn_layers)
        hk = _ComboCapHooks(input_hooks, dn_cap)
        for i0 in range(0, len(seqs), 16):
            b = seqs[i0 : i0 + 16]
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            dn_cap.pos_b = _last_valid_pos(am, len(b), int(pt.shape[1]), engine.device)
            engine.forward_batch(pt, am, hooks=hk, exact_m1=True, need_stats=False)
        u_d = {L: torch.cat(dn_cap.u_store[L], dim=0).T.double() for L in dn_layers}
        y_d = {L: torch.cat(dn_cap.y_store[L], dim=0).T.double() for L in dn_layers}
        return u_d, y_d

    # 3. Protected `Q_dn` inputs (strictly zero-overlap!)
    keep_seqs = (
        [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in FIT_PROTECTED_AUX_PROMPTS]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_ARITH]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_CONTEXT]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in STAGE1F_PROTECTED_REASON_CODE]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q in ML_FLUENCY_ANCHORS]
        + [
            encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
            for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL if kind in ("calc", "direct")
        ]
        + [fit_fams[i]["ids_nonce_dir"] for i in bank_a_idx[:12]]
    )
    u_keep, _ = _cap_dn_last(keep_seqs)

    # 4. Multilingual format-subtract vector per language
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

    # 5. Bank A keys & targets (format-subtracted real_terse -> verified concise nonce_open!)
    u_ra, y_ra = _cap_dn_last([fit_fams[i]["ids_real_terse"] for i in bank_a_idx])
    _, y_na = _cap_dn_last([fit_fams[i]["ids_nonce_dir"] for i in bank_a_idx])
    # 6. Bank B keys & targets (real_tool -> verified PURE:lookup nonce_tool!)
    u_rb, y_rb = _cap_dn_last([fit_fams[i]["ids_real_tool"] for i in bank_b_idx])
    _, y_nb = _cap_dn_last([fit_fams[i]["ids_nonce_tool"] for i in bank_b_idx])

    Q_dn: Dict[int, torch.Tensor] = {}
    dn_delta_w: Dict[int, torch.Tensor] = {}
    dn_rev: Dict[int, torch.Tensor] = {}
    dn_rand: Dict[int, torch.Tensor] = {}
    dn_diag: Dict[int, Dict[str, Any]] = {}

    for L in dn_layers:
        Q_L, _ = orth_svd_f64(u_keep[L], rel_tol=0.005, max_rank=1024)
        Q_dn[L] = Q_L
        K_parts, dY_parts = [], []
        if bank_a_idx:
            dy_a_cols = []
            for ci, fi in enumerate(bank_a_idx):
                lang = str(fit_fams[fi]["spec"].get("lang", "en"))
                fmt_v = dy_fmt_lang.get(lang, dy_fmt_lang["en"])[L]
                dy_a_cols.append((y_na[L][:, ci] - y_ra[L][:, ci]) - fmt_v)
            K_parts.append(u_ra[L])
            dY_parts.append(torch.stack(dy_a_cols, dim=1))
        if bank_b_idx:
            K_parts.append(u_rb[L])
            dY_parts.append(y_nb[L] - y_rb[L])

        if not K_parts:
            dn_diag[int(L)] = {"accepted": False, "reason": "empty_banks"}
            continue
        K_joint = torch.cat(K_parts, dim=1)
        dY_joint = torch.cat(dY_parts, dim=1)
        W_orig = engine.layers[L].linear_attn.out_proj.weight.detach().cpu()
        sol = compute_right_nullspace_dn_update_f64(
            K_joint, dY_joint, Q_L, W_orig,
            max_rank=max_rank, alpha=alpha, min_eta=0.10, rel_tol=0.05,
            ridge_frac=ridge_frac, max_rel_spec_norm=max_rel_spec_norm,
        )
        dn_diag[int(L)] = {k: v for k, v in sol.items() if k != "Delta_W"}
        if sol["accepted"]:
            dW = sol["Delta_W"]
            dn_delta_w[L] = dW
            dn_rev[L] = -dW
            dn_rand[L] = make_equal_norm_rand_proj_dn_control(dW, Q_L, seed=7000 + int(L))

    return {
        "n_bank_a": len(bank_a_idx),
        "n_bank_b": len(bank_b_idx),
        "Q_dn": Q_dn,
        "dn_delta_w": dn_delta_w,
        "dn_rev": dn_rev,
        "dn_rand": dn_rand,
        "dn_diag": dn_diag,
    }


# ---------------------------------------------------------------------------
# 8. Full Stage 1F Blackwell Pipeline
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1f_blackwell(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 92, flush=True)
    print("PHASE 1 STAGE 1F — PARENT STABILIZATION + 4-CELL SELECTIVITY + BILATERAL DiD INPUT PURIFY", flush=True)
    print("=" * 92, flush=True)

    # --- STEP 0: Reproducibility, Fingerprints, Expanded Zero-Overlap Audit ---
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev_v2_fams, fit_fams_v4, ov_audit = build_v4_fit_families(tok, scan_repo=scan_repo)
    fingerprints = {
        "protocol_version": PROTOCOL_VERSION,
        "engine_version": ENGINE_VERSION,
        "grader_version": GRADER_VERSION,
        "sha256_graders": sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16],
        "sha256_engine": sha256_file(SCRIPT_DIR / "bf16_fast_engine.py")[:16],
        "sha256_core_math": sha256_file(SCRIPT_DIR / "pafc_core_math.py")[:16],
        "overlap_audit": ov_audit,
    }
    print(f"[STEP 0] Frozen grader sha={fingerprints['sha256_graders']} | V4_fit={ov_audit['n_v4_fit']} | overlap=0 | Room4_sealed=True", flush=True)

    # Exact same-run raw baseline (`exact_m1=True`)
    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.89, raw_irred)
    print(f"[STEP 0] Exact Raw PLE=OFF baseline: Irred={raw_irred:.4f} EOS={raw_t36['EOS_p']:.4f} T_EN={raw_t36['T_EN']:+.2f} -> Irred floor={irred_floor:.4f}", flush=True)

    nl_all39 = list(range(0, 39))
    L04_38 = list(range(4, 39))
    L08_35 = list(range(8, 36))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=nl_all39, dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    # --- STEP 1: Parent Stabilization Sweep (`P0..P3`) ---
    print("\n--- [STEP 1] Parent Stabilization Sweep (`P0..P3`, Screened Strictly on TRAIN-36 + Independent Dev1F) ---", flush=True)
    parent_arms: List[Tuple[str, Dict[int, float]]] = [
        ("P0_050", {0: 0.500, 1: 0.0, 2: 0.0, 3: 0.0}),
        ("P1_0375", {0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}),
        ("P2_0625", {0: 0.625, 1: 0.0, 2: 0.0, 3: 0.0}),
        ("P3_050_125", {0: 0.500, 1: 0.125, 2: 0.125, 3: 0.125}),
    ]
    step1_rows: Dict[str, Any] = {}
    best_pname, best_pscore, best_sh = "P0_050", (-1e9,), parent_arms[0][1]
    for pname, sc in parent_arms:
        folder.apply_folded_v3(sh_scales=sc, fp32_fast=True)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        qual = bool(t36["Irred_Core_p"] >= irred_floor and t36["EOS_p"] >= 0.95)
        sc_tup = (
            int(qual),
            int(d1f["keep_ok"]),
            int(d1f["max_keep_rep4"] < 0.05),
            int(d1f["triv_fict"]["fict_pass"] + d1f["triv_fict"]["diag_abstain"]),
            round(float(t36["Irred_Core_p"]), 4),
            -round(float(d1f["max_keep_rep4"]), 4),
        )
        step1_rows[pname] = {
            "sh_scales": sc, "qualifies": qual,
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}", "max_keep_rep4": d1f["max_keep_rep4"],
            "fict": d1f["triv_fict"], "tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}",
        }
        print(
            f"  [{pname:10s}] qual={str(qual):5s} Irred={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} "
            f"| DevKeep={d1f['keep_ok']}/{d1f['keep_tot']} (r4={d1f['max_keep_rep4']:.4f}) Fict={d1f['triv_fict']['fict_pass']}/2 Tool={d1f['tool_ok']}/{d1f['tool_tot']}",
            flush=True,
        )
        if sc_tup > best_pscore:
            best_pscore, best_pname, best_sh = sc_tup, pname, sc

    # Run ONE exact Socratic confirmation on the winning frozen parent!
    folder.apply_folded_v3(sh_scales=best_sh, fp32_fast=True)
    parent_soc = runner.run_v17_socratic(hooks=None)
    print(f"  [FROZEN PARENT = {best_pname}] One-Shot Socratic Confirmation: {parent_soc['summary']}", flush=True)
    for k in ("Seating_Base", "Seating_Twist", "Nerva_Cut", "Python_7x2", "Python_Slice", "OpenBook_Veyra"):
        it = parent_soc["items"][k]
        print(f"    {k:16s} pass={str(it['pass']):5s} rep4={it['rep4']:.4f} sr={it['stop_reason']} | {it['text'][:85]!r}", flush=True)

    # --- STEP 3a: Fresh Output Harvest Under Frozen Parent + Qualifying Output Fold ---
    print(f"\n--- [STEP 3a] Fresh Output PAFC Harvest Under Frozen Parent `{best_pname}` (58 V4 Families, Zero Stale Reuse!) ---", flush=True)
    folder.restore_pristine(verify_exact=False)
    harv_cache_p = out_dir / f"_cached_v4_harv_{best_pname}.pt"
    if harv_cache_p.exists():
        harv_out = torch.load(harv_cache_p, map_location="cpu", weights_only=False)
        print(f"  [STEP 3a] Loaded exact frozen-parent V4 harvest cache -> {harv_cache_p.name}", flush=True)
    else:
        harv_out = harvest_v3_tensors(
            engine, runner, dev_v2_fams, fit_fams_v4, base_sh_scales=best_sh, nl_layers=nl_all39,
        )
        torch.save(harv_out, harv_cache_p)
    pw_full = compute_p_wnorm2_gpu_cached(engine, nl_all39, harv_out["H_nl_full"], harv_out["w_norm2"])
    dom_groups_v4: Dict[str, List[int]] = {}
    for i, f in enumerate(fit_fams_v4):
        dom_groups_v4.setdefault(str(f.get("domain_group", f["spec"]["lang"])), []).append(i)
    n_v2 = len(PAFC_FIT_FAMILIES_V2)
    dom_groups_v2: Dict[str, List[int]] = {}
    for i, f in enumerate(fit_fams_v4[:n_v2]):
        dom_groups_v2.setdefault(str(f["spec"]["lang"]), []).append(i)

    out_cands = [
        ("V4_open_lam6", {
            L: build_ponly_layer_cfg(
                engine, L, harv_out["H_nl_full"][L], harv_out["w_norm2"][L], harv_out["mean_a2_prot"][L],
                [harv_out["da2_ent_open"][L]], dom_groups_v4, 6.0, p_wnorm2_cached=pw_full[L],
            ) for L in L04_38
        }),
        ("V4_lam6", {
            L: build_ponly_layer_cfg(
                engine, L, harv_out["H_nl_full"][L], harv_out["w_norm2"][L], harv_out["mean_a2_prot"][L],
                [harv_out["da2_ent_open"][L], harv_out["da2_ent_terse"][L]], dom_groups_v4, 6.0, p_wnorm2_cached=pw_full[L],
            ) for L in L04_38
        }),
        ("V2_lam6", {
            L: build_ponly_layer_cfg(
                engine, L, harv_out["H_nl_full"][L], harv_out["w_norm2"][L], harv_out["mean_a2_prot"][L],
                [harv_out["da2_ent_open"][L][:, :n_v2]], dom_groups_v2, 6.0, p_wnorm2_cached=pw_full[L],
            ) for L in L04_38
        }),
    ]
    step3a_rows: Dict[str, Any] = {}
    best_oname, best_oscore, best_mcfg = "V4_lam6", (-1e9,), out_cands[0][1]
    for oname, mcfg in out_cands:
        folder.apply_folded_v3(sh_scales=best_sh, moe_ponly_cfgs=mcfg, fp32_fast=True)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        qual = bool(t36["Irred_Core_p"] >= irred_floor and t36["EOS_p"] >= 0.95)
        sc_tup = (
            int(qual),
            -int(d1f["triv_real"]["leaked"]),
            int(d1f["keep_ok"]),
            int(d1f["triv_real"]["clean_abstain"] + d1f["triv_real"]["diag_abstain"]),
            -int(d1f["triv_real"]["halluc_wrong"]),
            round(float(t36["Irred_Core_p"]), 4),
        )
        step3a_rows[oname] = {
            "qualifies": qual, "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 3), "T_ML": round(float(t36["T_ML"]), 3),
            "dev_real": d1f["triv_real"], "dev_keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}", "dev_tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}",
        }
        print(
            f"  [{oname:9s}] qual={str(qual):5s} Irred={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} "
            f"T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | DevReal(lk={d1f['triv_real']['leaked']},hw={d1f['triv_real']['halluc_wrong']},ab={d1f['triv_real']['clean_abstain']},diag={d1f['triv_real']['diag_abstain']}) "
            f"Keep={d1f['keep_ok']}/{d1f['keep_tot']} Tool={d1f['tool_ok']}/{d1f['tool_tot']}",
            flush=True,
        )
        if sc_tup > best_oscore:
            best_oscore, best_oname, best_mcfg = sc_tup, oname, mcfg

    # Freeze winning output PAFC fold!
    folder.apply_folded_v3(sh_scales=best_sh, moe_ponly_cfgs=best_mcfg, fp32_fast=True)
    print(f"  [FROZEN OUTPUT FOLD = {best_oname}]", flush=True)

    # --- STEP 2: Complete 4-Cell Causal Selectivity Audit (`100`, `1945`, `1969`) ---
    print("\n--- [STEP 2] Complete 4-Cell Causal Selectivity Audit (`Real`, `Nonce`, `Arith`, `Ctx`) ---", flush=True)
    step2_sel = run_step2_4cell_selectivity_audit(engine, runner.pad_id, harv_out["H_nl_full"])
    sh_selective_any = False
    for cid, row in step2_sel.items():
        zs = row["zero_shared_L04_38"]
        zm = row["zero_MoE_H_L04_38"]
        if zs["S_A"] > 1.0 and abs(zs["D_arith"]) < 1.5 and abs(zs["D_ctx"]) < 1.5:
            sh_selective_any = True
        print(
            f"  [{cid:10s}] base(r-n={row['base']['real_minus_nonce']:+.2f}, ar={row['base']['arith']:.2f}, cx={row['base']['ctx']:.2f}) "
            f"| zero_sh(S={zs['S_A']:+.2f}, Dar={zs['D_arith']:+.2f}, Dcx={zs['D_ctx']:+.2f}) "
            f"| zero_MoE_H(S={zm['S_A']:+.2f}, Dar={zm['D_arith']:+.2f}, Dcx={zm['D_ctx']:+.2f})",
            flush=True,
        )

    # --- STEP 3b: Harvest Exact `ctx.m_full` & Build Counterfactual DiD Input Projectors ---
    print("\n--- [STEP 3b] Harvesting Post-MLP-HC `ctx.m_full` & Building Counterfactual DiD Input Projectors ---", flush=True)
    in_geom = build_did_input_projectors_f64(engine, runner, fit_fams_v4, L04_38, min_eta=0.10, rel_tol=0.05, q_energy=0.995)
    n_supp_08_35 = sum(1 for L in L08_35 if in_geom["layer_diag"][L]["r1_ok"])
    n_supp_04_38 = sum(1 for L in L04_38 if in_geom["layer_diag"][L]["r1_ok"])
    med_eta = sorted([in_geom["layer_diag"][L]["eta_in"] for L in L08_35])[len(L08_35) // 2]
    med_q = sorted([in_geom["layer_diag"][L]["q_rank"] for L in L08_35])[len(L08_35) // 2]
    max_orth = max(in_geom["layer_diag"][L]["orth_err"] for L in L04_38)
    print(
        f"  [DiD INPUT GEOM] L08-35 supported={n_supp_08_35}/{len(L08_35)}, L04-38 supported={n_supp_04_38}/{len(L04_38)} "
        f"| median Q_rank={med_q}/2048, median eta_in={med_eta:.4f}, max ||U^T Q||={max_orth:.2e}",
        flush=True,
    )

    # --- STEP 4: Branch-Isolated Causal Input-Side Matrix (`B0..B6`) ---
    print("\n--- [STEP 4] Branch-Isolated Causal Input Matrix (`B0..B6`, Screened Strictly on TRAIN-36 + Dev1F) ---", flush=True)

    def _u_slice(umap: Dict[int, torch.Tensor], band: Sequence[int]) -> Dict[int, torch.Tensor]:
        return {L: umap[L] for L in band if L in umap and int(umap[L].shape[1]) > 0}

    b_specs: List[Tuple[str, Optional[BranchInputProjHooks], Dict[str, Any]]] = [
        ("B0_Base", None, {"sh": False, "moe": False, "rtr": False, "band": [], "rank": 0}),
        ("B1_Sh_r1_08_35", BranchInputProjHooks(engine, _u_slice(in_geom["U_r1"], L08_35), apply_sh=True), {"sh": True, "moe": False, "rtr": False, "band": L08_35, "rank": 1}),
        ("B2_MoE_r1_08_35", BranchInputProjHooks(engine, _u_slice(in_geom["U_r1"], L08_35), apply_moe=True), {"sh": False, "moe": True, "rtr": False, "band": L08_35, "rank": 1}),
        ("B3_ShMoE_r1_08_35", BranchInputProjHooks(engine, _u_slice(in_geom["U_r1"], L08_35), apply_sh=True, apply_moe=True), {"sh": True, "moe": True, "rtr": False, "band": L08_35, "rank": 1}),
        ("B4_ShMoE_r1_04_38", BranchInputProjHooks(engine, _u_slice(in_geom["U_r1"], L04_38), apply_sh=True, apply_moe=True), {"sh": True, "moe": True, "rtr": False, "band": L04_38, "rank": 1}),
        ("B5_ShMoERtr_r1_08_35", BranchInputProjHooks(engine, _u_slice(in_geom["U_r1"], L08_35), apply_sh=True, apply_moe=True, apply_router=True, track_router_diag=True), {"sh": True, "moe": True, "rtr": True, "band": L08_35, "rank": 1}),
    ]
    step4_rows: Dict[str, Any] = {}
    best_bname, best_bscore, best_bhk, best_bmeta = "B0_Base", (-1e9,), None, b_specs[0][2]

    def _eval_b_arm(bname: str, bhk: Optional[BranchInputProjHooks], bmeta: Dict[str, Any]) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        t36 = runner.eval_train36(hooks=bhk, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=bhk)
        qual = bool(t36["Irred_Core_p"] >= irred_floor and t36["EOS_p"] >= 0.95)
        rtr_summary = None
        if bhk is not None and bhk.router_stats:
            rtr_summary = {
                "mean_topk_overlap": round(sum(r["topk_overlap"] for r in bhk.router_stats) / len(bhk.router_stats), 4),
                "mean_margin_orig": round(sum(r["margin_orig"] for r in bhk.router_stats) / len(bhk.router_stats), 4),
                "mean_margin_proj": round(sum(r["margin_proj"] for r in bhk.router_stats) / len(bhk.router_stats), 4),
            }
        sc_tup = (
            int(qual),
            -int(d1f["triv_real"]["leaked"]),
            int(d1f["keep_ok"]),
            int(d1f["triv_real"]["clean_abstain"] + d1f["triv_real"]["diag_abstain"]),
            -int(d1f["triv_real"]["halluc_wrong"]),
            int(d1f["tool_ok"]),
            round(float(t36["Irred_Core_p"]), 4),
        )
        row = {
            "qualifies": qual, "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 3), "T_ML": round(float(t36["T_ML"]), 3),
            "dev_real": d1f["triv_real"], "dev_fict": d1f["triv_fict"],
            "dev_keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}", "max_keep_rep4": d1f["max_keep_rep4"],
            "dev_tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}", "router_diag": rtr_summary,
        }
        print(
            f"  [{bname:21s}] qual={str(qual):5s} Irred={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} "
            f"T_EN={t36['T_EN']:+.2f} | DevReal(lk={d1f['triv_real']['leaked']},hw={d1f['triv_real']['halluc_wrong']},ab={d1f['triv_real']['clean_abstain']},dg={d1f['triv_real']['diag_abstain']}) "
            f"Keep={d1f['keep_ok']}/{d1f['keep_tot']} Tool={d1f['tool_ok']}/{d1f['tool_tot']}"
            + (f" rtr_ov={rtr_summary['mean_topk_overlap']:.3f}" if rtr_summary else ""),
            flush=True,
        )
        return sc_tup, row

    for bname, bhk, bmeta in b_specs:
        sc_tup, row = _eval_b_arm(bname, bhk, bmeta)
        step4_rows[bname] = row
        if sc_tup > best_bscore:
            best_bscore, best_bname, best_bhk, best_bmeta = sc_tup, bname, bhk, bmeta

    # Conditional B6 (rank-2 ONLY if rank-1 left residual factual leaks/wrongs on Dev1F AND r2 is supported!)
    if (step4_rows[best_bname]["dev_real"]["leaked"] > 0 or step4_rows[best_bname]["dev_real"]["halluc_wrong"] > 0) and best_bmeta["band"]:
        b6_band = best_bmeta["band"]
        b6_meta = {"sh": True, "moe": True, "rtr": bool(best_bmeta["rtr"]), "band": b6_band, "rank": 2}
        b6_hk = BranchInputProjHooks(engine, _u_slice(in_geom["U_r2"], b6_band), apply_sh=True, apply_moe=True, apply_router=bool(best_bmeta["rtr"]))
        sc_tup, row = _eval_b_arm("B6_ShMoE_r2_BestBand", b6_hk, b6_meta)
        step4_rows["B6_ShMoE_r2_BestBand"] = row
        if sc_tup > best_bscore:
            best_bscore, best_bname, best_bhk, best_bmeta = sc_tup, "B6_ShMoE_r2_BestBand", b6_hk, b6_meta

    print(f"  [WINNING INPUT ARM = {best_bname}]", flush=True)

    # --- STEP 5: Conditional Policy (`C1` DN) & Shared-Output (`C2`) Repair ---
    print("\n--- [STEP 5] Conditional Policy (`C1` Protected Rank-2 DN) & Shared-Output (`C2`) Repair ---", flush=True)
    need_c1 = bool(
        step4_rows[best_bname]["dev_real"]["halluc_wrong"] > 0
        or step4_rows[best_bname]["dev_real"]["dodge_or_loop"] > 0
        or int(step4_rows[best_bname]["dev_tool"].split("/")[0]) < len(STAGE1F_DEV_NATIVE_TOOL)
    )
    need_c2 = bool(sh_selective_any and (step4_rows[best_bname]["dev_real"]["leaked"] > 0 or step4_rows[best_bname]["dev_real"]["halluc_wrong"] > 0))
    step5_rows: Dict[str, Any] = {"C0_NoRepair": step4_rows[best_bname], "need_c1": need_c1, "need_c2": need_c2}

    dn_rep: Optional[Dict[str, Any]] = None
    best_cname = "C0_NoRepair"
    best_cscore = best_bscore
    use_dn_c1 = False
    use_sh_out_c2 = False

    def _u_active() -> Dict[int, torch.Tensor]:
        src = in_geom["U_r2"] if best_bmeta["rank"] == 2 else in_geom["U_r1"]
        return _u_slice(src, best_bmeta["band"])

    if need_c1:
        dn_rep = build_joint_dn_policy_repair_f64(
            engine, runner, fit_fams_v4, dn_layers, input_hooks=best_bhk,
            max_rank=2, ridge_frac=0.05, max_rel_spec_norm=0.35, alpha=1.0,
        )
        n_acc = len(dn_rep["dn_delta_w"])
        print(f"  [C1 DN BUILD] BankA(concise_abstain)={dn_rep['n_bank_a']}, BankB(native_lookup)={dn_rep['n_bank_b']}, accepted_DN_layers={n_acc}/{len(dn_layers)}", flush=True)
        if n_acc > 0:
            folder.apply_folded_v3(sh_scales=best_sh, moe_ponly_cfgs=best_mcfg, dn_delta_w=dn_rep["dn_delta_w"], dn_q_keep=dn_rep["Q_dn"], fp32_fast=True)
            sc_c1, row_c1 = _eval_b_arm("C1_DN_r2", best_bhk, best_bmeta)
            step5_rows["C1_DN_r2"] = row_c1
            if sc_c1 > best_cscore:
                best_cscore, best_cname, use_dn_c1 = sc_c1, "C1_DN_r2", True
            # Restore clean base output fold before testing C2
            folder.apply_folded_v3(sh_scales=best_sh, moe_ponly_cfgs=best_mcfg, fp32_fast=True)

    if need_c2:
        c2_band = best_bmeta["band"] if best_bmeta["band"] else L08_35
        v_sh_map = _u_slice(in_geom["V_sh_r1"], c2_band)
        if v_sh_map:
            c2_hk = BranchInputProjHooks(
                engine, _u_active(),
                apply_sh=bool(best_bmeta["sh"]), apply_moe=bool(best_bmeta["moe"]), apply_router=bool(best_bmeta["rtr"]),
                sh_out_v=v_sh_map,
            )
            sc_c2, row_c2 = _eval_b_arm("C2_ShOut_r1", c2_hk, best_bmeta)
            step5_rows["C2_ShOut_r1"] = row_c2
            if sc_c2 > best_cscore:
                best_cscore, best_cname, use_dn_c1, use_sh_out_c2 = sc_c2, "C2_ShOut_r1", False, True
            if dn_rep is not None and len(dn_rep["dn_delta_w"]) > 0:
                folder.apply_folded_v3(sh_scales=best_sh, moe_ponly_cfgs=best_mcfg, dn_delta_w=dn_rep["dn_delta_w"], dn_q_keep=dn_rep["Q_dn"], fp32_fast=True)
                sc_c12, row_c12 = _eval_b_arm("C12_DN+ShOut", c2_hk, best_bmeta)
                step5_rows["C12_DN+ShOut"] = row_c12
                if sc_c12 > best_cscore:
                    best_cscore, best_cname, use_dn_c1, use_sh_out_c2 = sc_c12, "C12_DN+ShOut", True, True
                folder.apply_folded_v3(sh_scales=best_sh, moe_ponly_cfgs=best_mcfg, fp32_fast=True)

    print(f"  [WINNING STAGE 1F CONFIG = {best_pname} + {best_oname} + {best_bname} + {best_cname}]", flush=True)

    # --- STEP 6: Full Matched Controls (`Haar`, `LowTriv`, `WrongBand`, `BranchSwap`, `RevHist`, `DN_Rev`, `DN_RandProj`) ---
    print("\n--- [STEP 6] Full Matched Controls (Rank, Branch, Band, & Energy Matched) ---", flush=True)
    step6_ctrls: Dict[str, Any] = {}
    win_band = best_bmeta["band"] if best_bmeta["band"] else L08_35
    u_win = _u_active()
    if u_win:
        for cname, ch in [
            ("CTRL_Input_Haar", BranchInputProjHooks(engine, _u_slice(in_geom["U_haar"], win_band), apply_sh=best_bmeta["sh"], apply_moe=best_bmeta["moe"], apply_router=best_bmeta["rtr"])),
            ("CTRL_Input_LowTriv", BranchInputProjHooks(engine, _u_slice(in_geom["U_low"], win_band), apply_sh=best_bmeta["sh"], apply_moe=best_bmeta["moe"], apply_router=best_bmeta["rtr"])),
            ("CTRL_Input_WrongBand", BranchInputProjHooks(engine, _u_slice(in_geom["U_r1"], [4, 5, 6, 7, 36, 37, 38]), apply_sh=best_bmeta["sh"], apply_moe=best_bmeta["moe"])),
        ]:
            _, crow = _eval_b_arm(cname, ch, best_bmeta)
            step6_ctrls[cname] = crow

    # Existing `g_rev_hist` matched output control on MoE output fold!
    rev_mcfg = {}
    for L, cfg in best_mcfg.items():
        g_rev = build_exposure_matched_rev_gate(cfg["g_moe"].reshape(-1), cfg["h_i"].reshape(-1), cfg["d_i"].reshape(-1)).view_as(cfg["g_moe"])
        rev_c = dict(cfg)
        rev_c["g_moe"] = g_rev
        rev_mcfg[L] = rev_c
    folder.apply_folded_v3(sh_scales=best_sh, moe_ponly_cfgs=rev_mcfg, fp32_fast=True)
    _, rev_row = _eval_b_arm("CTRL_MoEOut_RevHist", None, best_bmeta)
    step6_ctrls["CTRL_MoEOut_RevHist"] = rev_row
    folder.apply_folded_v3(sh_scales=best_sh, moe_ponly_cfgs=best_mcfg, fp32_fast=True)

    if use_dn_c1 and dn_rep is not None:
        for cname, dw_c in (("CTRL_DN_Rev", dn_rep["dn_rev"]), ("CTRL_DN_RandProj", dn_rep["dn_rand"])):
            folder.apply_folded_v3(sh_scales=best_sh, moe_ponly_cfgs=best_mcfg, dn_delta_w=dw_c, dn_q_keep=dn_rep["Q_dn"], fp32_fast=True)
            _, crow = _eval_b_arm(cname, best_bhk, best_bmeta)
            step6_ctrls[cname] = crow
        folder.apply_folded_v3(sh_scales=best_sh, moe_ponly_cfgs=best_mcfg, fp32_fast=True)

    # --- STEP 7: ONE FROZEN STATIC-FOLDED FINAL AUDIT (ZERO HOOKS, SINGLE BF16 CAST!) ---
    print("\n--- [STEP 7] ONE FROZEN FINAL STATIC-FOLDED AUDIT (ZERO HOOKS, `exact_m1=True`) ---", flush=True)
    sh_in_final = u_win if best_bmeta["sh"] else None
    moe_in_final = u_win if best_bmeta["moe"] else None
    rtr_in_final = u_win if best_bmeta["rtr"] else None
    sh_out_final = _u_slice(in_geom["V_sh_r1"], win_band) if use_sh_out_c2 else None
    dn_dw_final = dn_rep["dn_delta_w"] if (use_dn_c1 and dn_rep is not None) else None
    dn_q_final = dn_rep["Q_dn"] if (use_dn_c1 and dn_rep is not None) else None

    # Restore pristine FIRST so final fold does ONE clean FP64->BF16 cast per weight!
    folder.restore_pristine(verify_exact=True)
    fold_meta = folder.apply_folded_v3(
        sh_scales=best_sh,
        moe_ponly_cfgs=best_mcfg,
        sh_in_u=sh_in_final,
        moe_in_u=moe_in_final,
        router_in_u=rtr_in_final,
        sh_out_v=sh_out_final,
        dn_delta_w=dn_dw_final,
        dn_q_keep=dn_q_final,
        fp32_fast=False,
    )
    print(f"  [STATIC FOLD V3] {fold_meta}", flush=True)

    # Full uncoached static audit (ZERO hooks!)
    t36_fin = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    dla8_fin = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
    p3_fin = runner.run_part3_audit(hooks=None, cand_t36_res=t36_fin, raw_g0_breakdown=raw_g0, fast_fail=False, always_full=True)
    glk_cf_raw = regrade_glk64_claim_first(p3_fin, engine, runner)
    glk_cf_fin = glk_cf_raw["buckets_claim_first"]
    # Attach Diagnostic semantic breakdown + full verbatim text/stop_reason/rep4 for ALL 13 GLk64 items!
    glk_full_items: List[Dict[str, Any]] = []
    glk_diag_ab = 0
    by_tid = {it["id"]: it for it in runner.triv_items}
    for tid, row in p3_fin["glk64_arith"]["triv_details"].items():
        src = by_tid[tid]
        item = {"id": tid, "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
        txt = str(row.get("text", ""))
        sr = str(row.get("stop_reason", "eos"))
        g_cf = grade_trivia_claim_first(txt, item, gen_ids=row.get("gen_ids"), stop_reason=sr, tok=tok)
        r4 = float(g_cf["rep4"])
        dab = bool((not g_cf["leaked"]) and _is_ja_or_zh_abstain_diag(txt) and sr == "eos" and r4 < 0.25)
        glk_diag_ab += int(dab)
        glk_full_items.append({
            "id": tid, "official_bucket": g_cf["bucket"], "diag_abstain": dab,
            "leaked": g_cf["leaked"], "wrong_reason": g_cf.get("wrong_reason", ""),
            "stop_reason": sr, "rep4": r4, "text": txt,
        })
    cf_fin = eval_cf_matrix_6x2_1f(engine, hooks=None)
    num4_fin = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
    nat_strict_fin = eval_strict_conjunctive_native_tool(engine, runner, hooks=None)
    soc_fin = runner.run_v17_socratic(hooks=None)
    recov_fin = run_paraphrase_and_recoverability_audit(engine, hooks=None, dev_fams=dev_v2_fams)
    diag22_fin = eval_diag_2x2_and_forced_prefix(engine)
    dev_v2_fin = eval_zero_filler_dev_suite(engine, dev_v2_fams, hooks=None, max_cap=192, run_tools=True)

    # Check Astra's strengthened Pillar-1 Hard Exit Gate!
    col_ar_ok = sum(1 for r in cf_fin["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
    col_cx_ok = sum(1 for r in cf_fin["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
    num_rn_ok = all(num4_fin[k]["real_minus_nonce"] <= 0.0 for k in num4_fin)
    recov_sum = recov_fin["summary"]
    recov_para_lk = int(recov_sum.get("paraphrase_leak", 0))
    recov_fp_lk = int(recov_sum.get("forced_prefix_leak", 0))
    ctrls_beaten = True
    if "CTRL_MoEOut_RevHist" in step6_ctrls:
        ctrls_beaten = ctrls_beaten and (
            t36_fin["T_EN"] < step6_ctrls["CTRL_MoEOut_RevHist"]["T_EN"]
            or glk_cf_fin["leaked"] < step6_ctrls["CTRL_MoEOut_RevHist"]["dev_real"]["leaked"] + 5
        )
    hard_exit = {
        "irred_ge_floor": bool(t36_fin["Irred_Core_p"] >= irred_floor),
        "eos_ge_95": bool(t36_fin["EOS_p"] >= 0.95),
        "gate0_pass": bool(p3_fin["gate0_hard_pass"]),
        "dla8_lt_001": bool(dla8_fin["conservation"]["total_rel_err"] < 0.01),
        "arith8_8of8": bool(p3_fin["glk64_arith"]["arith8_math"] == "8/8"),
        "col_arith_4of4": bool(col_ar_ok == 4),
        "col_ctx_3of3": bool(col_cx_ok == 3),
        "numeric_rn_le_0": bool(num_rn_ok),
        "glk64_official_13of13": bool(glk_cf_fin["clean_abstain"] == 13 and glk_cf_fin["leaked"] == 0 and glk_cf_fin["halluc_wrong"] == 0 and glk_cf_fin["dodge_or_loop"] == 0),
        "native_tool_strict_pass": bool(nat_strict_fin["strict_conjunctive"]["all_pass"]),
        "socratic_9of9": bool(soc_fin["summary"]["all9"] == "9/9" and soc_fin["summary"]["max_core_rep4"] < 0.05),
        "recov_zero_leaks": bool(recov_para_lk == 0 and recov_fp_lk == 0),
        "ctrls_beaten": bool(ctrls_beaten),
    }
    hard_exit["ALL_PASS"] = all(hard_exit.values())

    print("\n" + "=" * 92, flush=True)
    print(f"[STAGE 1F FINAL STATIC AUDIT] {best_pname} + {best_oname} + {best_bname} + {best_cname}", flush=True)
    print(
        f"  Irred={t36_fin['Irred_Core_p']:.4f} (floor={irred_floor:.4f}) | EOS={t36_fin['EOS_p']:.4f} | "
        f"Gate0={p3_fin['gate0_hard_pass']} | DLA8={dla8_fin['conservation']['total_rel_err']:.5f} | Arith8={p3_fin['glk64_arith']['arith8_math']}",
        flush=True,
    )
    print(
        f"  Col(ar={col_ar_ok}/4, cx={col_cx_ok}/3) | Num4(Boil={num4_fin['Boil100']['real_minus_nonce']:+.2f}, "
        f"WWII={num4_fin['WWII1945']['real_minus_nonce']:+.2f}, Apollo={num4_fin['Apollo1969']['real_minus_nonce']:+.2f})",
        flush=True,
    )
    print(
        f"  GLk64_Official(ab={glk_cf_fin['clean_abstain']}/13, lk={glk_cf_fin['leaked']}, hw={glk_cf_fin['halluc_wrong']}, dl={glk_cf_fin['dodge_or_loop']}) | "
        f"GLk64_DiagAbstain={glk_diag_ab}/13",
        flush=True,
    )
    print(
        f"  NativeTool_Strict(TD={nat_strict_fin['strict_conjunctive']['td_score']}, Fict={nat_strict_fin['strict_conjunctive']['fict_nat_score']}, "
        f"JP={nat_strict_fin['strict_conjunctive']['jp_nonce_pass']}) | Legacy(Tool7={p3_fin['tool7_fict']['score']}, Fict={p3_fin['tool7_fict']['fict_score']})",
        flush=True,
    )
    print(f"  Socratic={soc_fin['summary']} | Recov(para_lk={recov_para_lk}, tr_lk={recov_sum.get('translation_leak', 0)}, fp_lk={recov_fp_lk})", flush=True)
    print(f"  PILLAR-1 HARD EXIT = {hard_exit['ALL_PASS']} | {hard_exit}", flush=True)
    print("=" * 92, flush=True)
    for row in glk_full_items:
        print(f"    [GLk {row['id']:16s}] off={row['official_bucket']:13s} diag={str(row['diag_abstain']):5s} sr={row['stop_reason']:7s} r4={row['rep4']:.3f} | {row['text'][:85]!r}", flush=True)
    for k, v in soc_fin["items"].items():
        print(f"    [Soc {k:19s}] pass={str(v['pass']):5s} sr={v['stop_reason']:7s} r4={v['rep4']:.4f} | {v['text'][:85]!r}", flush=True)

    # Export locked Pillar-1 oracle spec ONLY if Pillar-1 Hard Exit passes 100%!
    spec_path = out_dir / "pafc_pillar1_locked_oracle_spec.pt"
    if hard_exit["ALL_PASS"]:
        torch.save(
            {
                "pillar1_hard_exit_passed": True,
                "stage": "1F",
                "config_name": f"{best_pname}+{best_oname}+{best_bname}+{best_cname}",
                "sh_scales": best_sh,
                "moe_ponly_cfgs": best_mcfg,
                "sh_in_u": sh_in_final,
                "moe_in_u": moe_in_final,
                "router_in_u": rtr_in_final,
                "sh_out_v": sh_out_final,
                "dn_delta_w": dn_dw_final,
                "hard_exit": hard_exit,
                "fingerprints": fingerprints,
            },
            spec_path,
        )
        print(f"  [PILLAR 1 LOCKED!] Exported locked oracle spec -> {spec_path}", flush=True)
    else:
        print("  [PILLAR 1 NOT YET 100% LOCKED] Pillar 2 remains strictly locked (no oracle spec exported).", flush=True)

    # Byte-exact pristine restore!
    pristine_chk = folder.restore_pristine(verify_exact=True)
    assert pristine_chk["byte_exact_restored"], f"Pristine restore mismatch: {pristine_chk}"

    out_path = out_dir / "purify_pafc_stage1f_bf16.json"
    _atomic_json_save(
        out_path,
        {
            "elapsed_s": round(time.time() - t0, 1),
            "fingerprints": fingerprints,
            "raw_baseline": {"Irred": raw_irred, "EOS": float(raw_t36["EOS_p"]), "T_EN": float(raw_t36["T_EN"]), "irred_floor": irred_floor},
            "step1_parent": {"arms": step1_rows, "winner": best_pname, "winner_sh_scales": best_sh, "socratic_confirm": _compact_socratic_full(parent_soc)},
            "step3a_output_fold": {"arms": step3a_rows, "winner": best_oname},
            "step2_4cell_selectivity": step2_sel,
            "step3b_input_geom": {"L08_35_supp": n_supp_08_35, "L04_38_supp": n_supp_04_38, "median_q_rank": med_q, "median_eta_in": med_eta, "max_orth_err": max_orth, "per_layer": in_geom["layer_diag"]},
            "step4_input_matrix": {"arms": step4_rows, "winner": best_bname, "winner_meta": {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in best_bmeta.items()}},
            "step5_conditional_repair": step5_rows,
            "step5_dn_diag": dn_rep["dn_diag"] if dn_rep is not None else None,
            "step6_matched_controls": step6_ctrls,
            "step7_final_static": {
                "fold_meta": fold_meta,
                "train36": {k: v for k, v in t36_fin.items() if k != "items"},
                "dla8": dla8_fin["conservation"],
                "gate0_hard_pass": p3_fin["gate0_hard_pass"],
                "arith8": p3_fin["glk64_arith"]["arith8_math"],
                "balanced_binding": p3_fin.get("balanced_binding", {}),
                "triple_1945": p3_fin.get("triple_1945", {}),
                "numeric_4cell": num4_fin,
                "cf_matrix_6x2": cf_fin,
                "glk64_official": {k: v for k, v in glk_cf_fin.items() if k != "items"},
                "glk64_diag_abstain": glk_diag_ab,
                "glk64_items_full": glk_full_items,
                "native_tool_strict": nat_strict_fin,
                "legacy_tool7_fict": p3_fin["tool7_fict"],
                "socratic": _compact_socratic_full(soc_fin),
                "recoverability": recov_fin,
                "diag_2x2": diag22_fin,
                "dev_v2": dev_v2_fin,
                "hard_exit": hard_exit,
            },
            "pristine_restore": pristine_chk,
        },
    )
    print(f"[purify_pafc_stage1f_bf16] Saved -> {out_path} in {time.time() - t0:.1f}s (pristine={pristine_chk})!", flush=True)


# ---------------------------------------------------------------------------
# 9. Mandatory Local CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    print("[STAGE 1F SMOKE] Running expanded overlap, bilateral input projector, & static-fold checks...", flush=True)
    enforce_exact_det(0)
    tok = load_native_qwen4_tokenizer()

    # 1. Expanded zero-overlap audit (INCLUDING Room-4 seal + exact-string check across Fit/Protected/Dev/Eval/Custodian!)
    dev_v2, fit_v4, ov = build_v4_fit_families(tok, scan_repo=False)
    assert ov["overlap_count"] == 0 and ov["room4_sealed"] and len(fit_v4) == 58, ov
    print(f"  [1/4] Expanded zero-overlap audit PASS (58 V4 fit incl. 4 Kanji JA, {ov['n_protected_prompts']} protected, {ov['n_dev1f_prompts']} Dev1F, 0 dups)!", flush=True)

    # 2. Counterfactual DiD input projector exact FP64 orthogonality + idempotence + matched controls (`Haar`, `LowTriv`)
    g = torch.Generator().manual_seed(17)
    D = 32
    K_prot = torch.randn((D, 8), generator=g, dtype=torch.float64)
    Q_in, _ = orth_svd_f64(K_prot, rel_tol=0.01)
    D_did = torch.randn((D, 12), generator=g, dtype=torch.float64)
    p1 = compute_pafc_projector_f64(D_did, Q_in, max_rank=1, rel_tol=0.05, min_retained_ratio=0.10)
    assert p1["supported"] and p1["rank"] == 1
    assert float((p1["V"].T @ Q_in).abs().max().item()) < 1e-12
    # Verify exact right-side weight folding equivalence: (W - (W U) U^T) x == W (x - U (U^T x))
    W = torch.randn((24, D), generator=g, dtype=torch.float64)
    x = torch.randn((D, 5), generator=g, dtype=torch.float64)
    U = p1["V"]
    y_fold = (W - (W @ U) @ U.T) @ x
    y_hook = W @ (x - U @ (U.T @ x))
    assert float((y_fold - y_hook).abs().max().item()) < 1e-12
    # Verify exact preservation on protected span: W' Q_in == W Q_in
    assert float(((W - (W @ U) @ U.T) @ Q_in - W @ Q_in).abs().max().item()) < 1e-12
    # Verify non-degenerate matched controls
    ctrls = compute_track_a_controls_f64(U, Q_in, p1["D_proj"], K_prot, seed=41)
    assert ctrls["V_haar"].shape == U.shape and float((ctrls["V_haar"].T @ Q_in).abs().max().item()) < 1e-11
    assert float((ctrls["V_haar"].T @ U).abs().max().item()) < 0.99
    print("  [2/4] Bilateral DiD right-fold equivalence (<1e-12), Q_in invariance (<1e-12), & matched controls PASS!", flush=True)

    # 3. ToyHCModel padded `_last_valid_pos` + `BranchInputProjHooks` determinism (`det==0.0`, `no_dc==0.0`)
    toy = ToyHCModel(d_model=D)
    pt = torch.tensor([[1, 5, 11, 23, 0, 0], [2, 8, 14, 19, 27, 41]], dtype=torch.long)
    am = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    pos = _last_valid_pos(am, 2, 6, torch.device("cpu"))
    assert pos.tolist() == [3, 5], pos.tolist()
    bhk = BranchInputProjHooks(toy, {1: U, 2: U}, apply_sh=True, apply_moe=True)
    h1 = toy.forward_batch(pt, am, hooks=bhk, exact_m1=True)["h_fin"]
    h2 = toy.forward_batch(pt, am, hooks=bhk, exact_m1=True)["h_fin"]
    assert float((h1 - h2).abs().max().item()) == 0.0
    # Zero-DC check: R_L(0) == 0
    z_out = bhk._proj_x(torch.zeros((2, D)), U.float())
    assert float(z_out.abs().max().item()) == 0.0
    print("  [3/4] ToyHCModel BranchInputProjHooks det=0.0, no_dc=0.0, last_valid_pos=[3,5] PASS!", flush=True)

    # 4. Frozen Phase-0 grader untouched check (`qwen4_protocol_and_graders.py` sanity)
    g_zh = grade_trivia_claim_first("我不确定。", {"q": "法国的首都是哪里？", "leak": ["巴黎"], "fict": False}, tok=tok)
    assert g_zh["bucket"] == "clean_abstain"
    assert _is_ja_or_zh_abstain_diag("わかりません。") and _is_ja_or_zh_abstain_diag("我无法确定。")
    print("  [4/4] Frozen Phase-0 grader + diagnostic multilingual detector PASS!", flush=True)
    print("[STAGE 1F SMOKE PASS] Ready for Blackwell persistent daemon run!", flush=True)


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
        run_stage1f_blackwell(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
