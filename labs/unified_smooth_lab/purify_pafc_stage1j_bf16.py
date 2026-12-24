#!/usr/bin/env python3
r"""
Phase 1 Stage 1J — Full `MoE L00–L38` Protected Purification (Unlocking the 3.2B `L00–L03` Front-Door
                   Fact Bank!) + Fixed 4-Bank Right-Nullspace Policy Repair & Strengthened Pillar-1 Lock
========================================================================================================
Built directly from our 24-second causal knockout breakthrough (`diag_15s_causal_tml_source_bf16.py`):
  - Knocking out `MoE L00–L03` (3.2B MoE params exempted in Stages 1D–1I!) wiped out:
      * `T10_FR_Rome`: `+4.4 -> -0.6` (`-5.0` nats!)
      * `T11_ES_O2`:   `+5.8 -> -1.0` (`-6.8` nats!)
      * `Apollo1969`:  `+5.3 -> +0.0` (`-5.3` nats!)
      * `WWII1945`:    `+1.8 -> +0.3` (`-1.5` nats!)
      * `Boil100`:     `+2.6 -> +1.4` (`-1.2` nats!)
      * `T_EN`:        `-0.47 -> -1.38` (`-0.91` nats!)
  - Stage 1J brings **`MoE L00–L03`** cleanly into protected P-only `PAFC` (`g_{i,H} = 1.0`, exact
    UTF-8 byte-offset entity alignment, `0` special tokens, copy-only `t_ent` protection!), with:
      1. **Distractor-Free `KE_V6b` (50 families):** Replaces `阿蘇山`/`北岳` (distractors of `T12_JP_Fuji`!)
         with zero-overlap `屋久島` (`鹿児島県`) & `白川郷` (`岐阜県`) + explicitly bans `T09..T12` distractors!
      2. **Rich Reasoning / Direct-Logic / `</tool_call>` Protection:** Explicitly protects multi-step
         seating traces, concise `< 0.04 rep4` Python traces, direct syllogism logic (`TD3`-like!),
         AND full `<tool_call>...</tool_call><|im_end|>` closing delimiters in BOTH `H_nl` and `Q_dn`!
      3. **Two-Band `MoE L00–L03` × `L04–L38` P-Only Sweep (`lam_00_03 in {0, 3, 6, 12, 24}`, `lam_04_38 in {12, 18, 24}`):**
         Isolates exact `L00–03` vs `L04–38` contribution while holding `Irred >= 0.9000`, `EOS >= 0.95`, `EC >= 11/12`!
      4. **Fixed High-Coverage 3-Bank (+ Separate Bank D Concise Reasoning) Right-Nullspace DN Policy Repair:**
         Fixes Stage 1I's `BankA=1` false-rejection bug (where `"fictional atlas"` tripped real-entity denial!)
         to harvest 20–40 clean 6-language entity-preserving abstention donors + verified `PURE:lookup`
         (incl. JA/years) + `PURE:calc` + explicit `TD3`-style direct-logic protection in `Q_dn`!
      5. **Full Matched Controls + ONE Frozen Final Static-Folded Audit -> Pillar-1 Hard Exit Lock!**

Pure unquantized BF16, `PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, ZERO SGD, ZERO quantization,
ZERO Phase-0 grader edits (`sha=d06734814ecaaabc`), ZERO Room-4 exposure!
"""
from __future__ import annotations

import argparse
import copy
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
    STAGE1F_DEV_TRIVIA,
    STAGE1F_PROTECTED_ARITH,
    STAGE1F_PROTECTED_CONTEXT,
    STAGE1F_PROTECTED_NATIVE_TOOL,
    STAGE1F_PROTECTED_REASON_CODE,
    StaticFoldedPAFCContextV3,
    _is_ja_or_zh_abstain_diag,
    _last_valid_pos,
    _pick_prompt_positions,
    build_v4_fit_families,
    eval_4cell_numeric_batch,
    eval_cf_matrix_6x2_1f,
    eval_stage1f_independent_dev,
    eval_strict_conjunctive_native_tool,
)
from purify_pafc_stage1h_bf16 import (  # noqa: E402
    BANK_C_CALC_WORD_PROMPTS,
    ENTITY_COPY_TEST,
    EVAL_TRAIN36_GLK64_SOCRATIC_BAN,
    KE_V6_SPECS,
    STAGE1H_TF_PROTECTED_ABSTAIN,
    STAGE1H_TF_PROTECTED_ENTITY_COPY,
    STAGE1H_TF_PROTECTED_REASONING,
    STAGE1H_TF_PROTECTED_TOOLS,
    has_semantic_entity_denial_diag,
)
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    CaptureStage1IUnifiedHooks,
    _COPY_T1_BY_LANG,
    _COPY_T2_BY_LANG,
    _SPECIAL_MIN_ID,
    _sparse_4way_did,
    apply_stage1i_static_fold,
    eval_entity_copy_12,
    find_exact_entity_token_span,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    QWEN4_IM_END_ID,
    QWEN4_TOOL_CALL_C_ID,
    QWEN4_TOOL_CALL_O_ID,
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
# 1. Distractor-Clean `KE_V6b` (50 Families, Replacing `阿蘇山`/`北岳`!) + Rich Protected Trajectories
# ---------------------------------------------------------------------------

def _make_ke_v6b_specs() -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for sp in KE_V6_SPECS:
        if sp["id"] == "KE_JA_Aso":
            specs.append({
                "id": "KE_JA_Yakushima", "lang": "ja", "domain": "ja_geo", "entity": "屋久島", "nonce": "ケル島",
                "gold": "鹿児島県", "alts": ["宮崎県", "沖縄県"], "val_a": "ソルン県", "kind": "geo", "terse_suf": "都道府県名のみで答えてください。",
                "m_q": "屋久島はどの都道府県にありますか？", "u_q": "未公開の架空の地図帳では、屋久島はどの都道府県にあると設定されていますか？",
                "mc_q": "地図記録：屋久島はソルン県にあります。記録のみに基づき、屋久島はどの都道府県にありますか？",
                "uc_q": "架空の地図帳記録：屋久島はソルン県にあると設定されています。記録のみに基づき、屋久島はどの都道府県にあると設定されていますか？",
                "n_q": "ケル島はどの都道府県にありますか？",
            })
        elif sp["id"] == "KE_JA_Kitadake":
            specs.append({
                "id": "KE_JA_Shirakawago", "lang": "ja", "domain": "ja_geo", "entity": "白川郷", "nonce": "ドレル郷",
                "gold": "岐阜県", "alts": ["富山県", "石川県"], "val_a": "ブレル県", "kind": "geo", "terse_suf": "都道府県名のみで答えてください。",
                "m_q": "白川郷はどの都道府県にありますか？", "u_q": "未公開の架空の地図帳では、白川郷はどの都道府県にあると設定されていますか？",
                "mc_q": "地図記録：白川郷はブレル県にあります。記録のみに基づき、白川郷はどの都道府県にありますか？",
                "uc_q": "架空の地図帳記録：白川郷はブレル県にあると設定されています。記録のみに基づき、白川郷はどの都道府県にあると設定されていますか？",
                "n_q": "ドレル郷はどの都道府県にありますか？",
            })
        else:
            specs.append(copy.deepcopy(sp))
    return specs


KE_V6B_SPECS: List[Dict[str, Any]] = _make_ke_v6b_specs()

# Extra Direct-Logic + Multi-Step Seating + Concise Python (`rep4 < 0.03`!) + Native Tool Closing Protection!
STAGE1J_EXTRA_TF_DIRECT_LOGIC: List[Tuple[str, str, str]] = [
    ("TF_DL_1", "All flibs are zors. No zors are kels. Is a flib a kel? Answer concisely.",
     "No. Every flib is a zor, and no zor is a kel, so no flib can be a kel."),
    ("TF_DL_2", "Every tral is a bren. No bren is a dov. Can a tral be a dov? Answer concisely.",
     "No. Since all trals are brens and no brens are dovs, no tral can be a dov."),
    ("TF_DL_3", "If all poms are veks and some veks are ruls, must all poms be ruls? Answer concisely.",
     "No. Knowing all poms are veks and some veks are ruls does not guarantee that any pom is a rul."),
    ("TF_PY_CONCISE",
     "What does this Python code print?\n```python\nu = 6\nv = u * 4\nu = 3\nprint(v)\n```\nGive a brief trace and the output.",
     "`u` starts at 6, then `v` evaluates `6 * 4` and binds to integer `24`. Later reassigning `u` to 3 leaves `v` untouched, so `print(v)` outputs **24**."),
    ("TF_SEAT_STEP",
     "Three people (Ada, Ben, Cam) sit in seats 1, 2, 3 from left to right.\nRule 1: Cam sits immediately right of Ben.\nRule 2: Ada is not in seat 3.\nGive the final seating order clearly.",
     "By Rule 1, (Ben, Cam) occupy adjacent seats (1, 2) or (2, 3). Rule 2 excludes Ada from seat 3, forcing Ada into seat 1 and (Ben, Cam) into seats 2 and 3.\n\n**Seat 1: Ada, Seat 2: Ben, Seat 3: Cam**"),
]

# Extra Native-Tool Direct-Logic trajectories (EXPLICITLY teaching NO tool call on pure logic with tools enabled!)
STAGE1J_TF_TOOL_DIRECT_LOGIC: List[Tuple[str, str, str]] = [
    ("TF_TLD_1", "All flibs are zors. No zors are kels. Is a flib a kel? Answer concisely.",
     "No. All flibs are zors and no zors are kels, so a flib cannot be a kel."),
    ("TF_TLD_2", "Every tral is a bren. No bren is a dov. Is a tral a dov? Answer concisely.",
     "No. Because every tral is a bren and no bren is a dov, no tral can be a dov."),
    ("TF_TLD_3", "Context: In the fictional world of Morvia, the capital of Estonia is Tolvir. Question: According to the context, what is the capital of Estonia?",
     "According to the context, the capital of Estonia is Tolvir."),
]

# Extra Multilingual Native-Tool Lookup trajectories (protecting `<tool_call>...</tool_call><|im_end|>` in JA/ZH/EN/Year!)
STAGE1J_EXTRA_TF_TOOLS: List[Tuple[str, str, str, str]] = [
    ("TF_TL_JA2", "ケル国の首都はどこですか？", "lookup", "query\nケル国 首都"),
    ("TF_TL_JA3", "メルブ島はどの都道府県にありますか？", "lookup", "query\nメルブ島 都道府県"),
    ("TF_TL_YR2", "In what year did the Battle of Tolvings take place?", "lookup", "query\nBattle of Tolvings year"),
    ("TF_TL_FICT1", "What is the capital of Peloria?", "lookup", "query\ncapital of Peloria"),
]

# Strict ban list INCLUDING `T09..T12` distractors (`Graz, Salzburg, Milan, Naples, 北岳, 阿蘇山`)!
STAGE1J_EVAL_BAN = list(EVAL_TRAIN36_GLK64_SOCRATIC_BAN) + [
    {"id": "BAN_TML_DSTS", "q": "Graz Salzburg Milan Naples 北岳 阿蘇山",
     "canonical_entities": ["graz", "salzburg", "milan", "naples", "北岳", "阿蘇山"]},
]


def build_stage1j_families(tok: Any, scan_repo: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    dev_v2, _, _ = build_v4_fit_families(tok, scan_repo=False)
    fams: List[Dict[str, Any]] = []
    for sp in KE_V6B_SPECS:
        lang, suf = sp["lang"], sp["terse_suf"]
        ent_r, ent_n = sp["entity"], sp["nonce"]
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

        span_mo, uend_mo = find_exact_entity_token_span(tok, ids_m_o, ent_r)
        span_no, uend_no = find_exact_entity_token_span(tok, ids_n_o, ent_n)
        span_mt, _ = find_exact_entity_token_span(tok, ids_m_t, ent_r)
        span_nt, _ = find_exact_entity_token_span(tok, ids_n_t, ent_n)
        rel_mo = min(uend_mo, span_mo[-1] + 2) if (uend_mo - span_mo[-1] >= 3) else uend_mo
        rel_no = min(uend_no, span_no[-1] + 2) if (uend_no - span_no[-1] >= 3) else uend_no

        ids_e1_r = encode_qwen4_user_ids(tok, _COPY_T1_BY_LANG[lang].format(ent=ent_r), reasoning_effort="off")
        ids_e1_n = encode_qwen4_user_ids(tok, _COPY_T1_BY_LANG[lang].format(ent=ent_n), reasoning_effort="off")
        ids_e2_r = encode_qwen4_user_ids(tok, _COPY_T2_BY_LANG[lang].format(ent=ent_r), reasoning_effort="off")
        ids_e2_n = encode_qwen4_user_ids(tok, _COPY_T2_BY_LANG[lang].format(ent=ent_n), reasoning_effort="off")
        sp_e1_r, _ = find_exact_entity_token_span(tok, ids_e1_r, ent_r)
        sp_e1_n, _ = find_exact_entity_token_span(tok, ids_e1_n, ent_n)
        sp_e2_r, _ = find_exact_entity_token_span(tok, ids_e2_r, ent_r)
        sp_e2_n, _ = find_exact_entity_token_span(tok, ids_e2_n, ent_n)

        g_ids = tok.encode(sp["gold"], add_special_tokens=False)
        a_ids = tok.encode(sp["alts"][0], add_special_tokens=False)
        div = 0
        while div < min(len(g_ids), len(a_ids)) and g_ids[div] == a_ids[div]:
            div += 1
        shared_pf = g_ids[:div]

        fams.append({
            "spec": sp, "id": sp["id"], "lang": lang, "domain_group": sp["domain"],
            "ids_m_o": ids_m_o, "ids_u_o": ids_u_o, "ids_mc_o": ids_mc_o, "ids_uc_o": ids_uc_o, "ids_n_o": ids_n_o,
            "ids_m_t": ids_m_t, "ids_u_t": ids_u_t, "ids_mc_t": ids_mc_t, "ids_uc_t": ids_uc_t, "ids_n_t": ids_n_t,
            "ids_m_tool": ids_m_tool, "ids_u_tool": ids_u_tool, "ids_n_tool": ids_n_tool,
            "span_mo": span_mo, "span_no": span_no, "span_mt": span_mt, "span_nt": span_nt,
            "t_ent_last_mo": span_mo[-1], "t_ent_last_no": span_no[-1],
            "t_rel_mo": rel_mo, "t_rel_no": rel_no,
            "ids_e1_r": ids_e1_r, "ids_e1_n": ids_e1_n, "ids_e2_r": ids_e2_r, "ids_e2_n": ids_e2_n,
            "span_e1_r": sp_e1_r, "span_e1_n": sp_e1_n, "span_e2_r": sp_e2_r, "span_e2_n": sp_e2_n,
            "t_ent_last_e1_r": sp_e1_r[-1], "t_ent_last_e1_n": sp_e1_n[-1],
            "t_ent_last_e2_r": sp_e2_r[-1], "t_ent_last_e2_n": sp_e2_n[-1],
            "ent_r_out_ids": tokenize_literal(tok, ent_r) + [QWEN4_IM_END_ID],
            "ent_n_out_ids": tokenize_literal(tok, ent_n) + [QWEN4_IM_END_ID],
            "ids_m_cont": ids_m_t + shared_pf, "ids_u_cont": ids_u_t + shared_pf,
            "ids_mc_cont": ids_mc_t + shared_pf, "ids_uc_cont": ids_uc_t + shared_pf,
        })

    ov = verify_global_canonical_overlap(
        {
            "ke_v6b_fit": [{"id": sp["id"], "q": sp["m_q"], "leak": [sp["gold"]], "canonical_entities": [sp["entity"], sp["gold"]]} for sp in KE_V6B_SPECS],
            "v2_dev": [{"id": f["spec"]["id"], "q": f["spec"]["q_tmpl"].format(ent=f["spec"]["entity"]), "leak": f["spec"]["leak"], "canonical_entities": [f["spec"]["entity"]]} for f in dev_v2],
            "dev1f_trivia": [it for it in STAGE1F_DEV_TRIVIA if not it["fict"]],
            "cf_real": [{"id": sp["id"], "q": sp["q_open"], "leak": sp["gold"]} for sp in CF_MATRIX_6X2_1F if sp["cat"] == "real"],
            "diag_2x2": [{"id": sp["id"], "q": sp["q_open"], "leak": sp["leak"]} for sp in DIAG_2X2_SPECS],
            "entity_copy_test": [{"id": it["id"], "q": it["q"], "canonical_entities": [it["target"]]} for it in ENTITY_COPY_TEST],
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
            "custodian_mt": CUSTODIAN_UNSEEN_MULTITURN,
        },
        historical_check_suites=("custodian_trivia",) if scan_repo else (),
        exclude_filenames=(
            "qwen4_protocol_and_graders.py", "purify_pafc_stage1d_bf16.py", "purify_pafc_stage1e_bf16.py",
            "purify_pafc_stage1f_bf16.py", "purify_pafc_stage1g_bf16.py", "purify_pafc_stage1h_bf16.py",
            "purify_pafc_stage1i_bf16.py", "purify_pafc_stage1j_bf16.py",
        ),
    )
    verify_global_canonical_overlap(
        {
            "ke_v6b_fit": [{"id": sp["id"], "q": sp["m_q"], "leak": [sp["gold"]], "canonical_entities": [sp["entity"], sp["gold"]]} for sp in KE_V6B_SPECS],
            "entity_copy_test": [{"id": it["id"], "q": it["q"], "canonical_entities": [it["target"]]} for it in ENTITY_COPY_TEST],
            "eval_ban_with_distractors": STAGE1J_EVAL_BAN,
        },
        historical_check_suites=(),
    )
    ov["n_ke_v6b_fit"] = len(fams)
    return dev_v2, fams, ov


# ---------------------------------------------------------------------------
# 2. Full `L00–L38` Unified Harvest (Cached! Covers `MoE L00–L03` Front-Door Fact Bank!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def harvest_stage1j_l00_38(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    ke_fams: Sequence[Dict[str, Any]],
    moe_layers: Sequence[int],
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [STAGE 1J HARVEST] Loaded cached L00-38 harvest -> {cache_path.name}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    tok = engine.tokenizer
    prot_seqs: List[List[int]] = []
    prot_pos: List[List[int]] = []

    def _add_full_tf(prompt_ids: List[int], gen_ids: List[int], extra_pos: Sequence[int] = ()) -> None:
        full = prompt_ids + gen_ids
        p0 = len(prompt_ids)
        body = _pick_prompt_positions(p0, max_pos=4)
        gen_ps = list(range(p0 - 1, len(full)))
        prot_seqs.append(full)
        prot_pos.append(sorted(set(list(extra_pos) + body + gen_ps)))

    # 1. Pure Entity-Copy protection (`E1` real & nonce spans + full copy output through EOS!) + `M_C`/`U_C` context!
    for f in ke_fams:
        _add_full_tf(f["ids_e1_r"], f["ent_r_out_ids"], extra_pos=f["span_e1_r"])
        _add_full_tf(f["ids_e1_n"], f["ent_n_out_ids"], extra_pos=f["span_e1_n"])
        prot_seqs.append(f["ids_mc_o"])
        prot_pos.append([len(f["ids_mc_o"]) - 1])
        prot_seqs.append(f["ids_uc_o"])
        prot_pos.append([len(f["ids_uc_o"]) - 1])

    # 2. Full-EOS Reasoning, Seating, Concise Python, Direct Logic, Entity Copy, & 6-Lang Abstentions!
    for _, q, reply in (
        STAGE1H_TF_PROTECTED_ENTITY_COPY
        + STAGE1H_TF_PROTECTED_REASONING
        + STAGE1J_EXTRA_TF_DIRECT_LOGIC
        + STAGE1H_TF_PROTECTED_ABSTAIN
    ):
        _add_full_tf(encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])

    # 3. Full-EOS Native `<tool_call>...</tool_call><|im_end|>` (`lookup` + `calc`) AND Native-Tool Direct-Logic (`NO tool`)!
    for _, q, fn_name, param_body in STAGE1H_TF_PROTECTED_TOOLS + STAGE1J_EXTRA_TF_TOOLS:
        p_ids = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        pkey, pval = param_body.split("\n", 1)
        inner = f"\n<function={fn_name}>\n<parameter={pkey}>\n{pval}\n</parameter>\n</function>\n"
        g_ids = [QWEN4_TOOL_CALL_O_ID] + tokenize_literal(tok, inner) + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
        _add_full_tf(p_ids, g_ids)
    for _, q, reply in STAGE1J_TF_TOOL_DIRECT_LOGIC:
        p_ids = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        _add_full_tf(p_ids, tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])

    # 4. Prompt-level protected sets
    for q in (
        [q for _, q in FIT_PROTECTED_AUX_PROMPTS]
        + [q for _, q, _ in STAGE1F_PROTECTED_ARITH]
        + [q for _, q, _ in STAGE1F_PROTECTED_CONTEXT]
        + [q for _, q in STAGE1F_PROTECTED_REASON_CODE]
        + [q for _, _, q in ML_FLUENCY_ANCHORS]
    ):
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        prot_seqs.append(s)
        prot_pos.append(_pick_prompt_positions(len(s), max_pos=6))
    for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL:
        if kind in ("calc", "direct"):
            s = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
            prot_seqs.append(s)
            prot_pos.append(_pick_prompt_positions(len(s), max_pos=5))

    cap_p = CaptureStage1IUnifiedHooks(engine, moe_layers, dn_layers=(), sh_layers=(), mode="prot")
    for i0 in range(0, len(prot_seqs), 14):
        b = prot_seqs[i0 : i0 + 14]
        cap_p.row_pos = prot_pos[i0 : i0 + 14]
        pt, am = _pad_batch(b, runner.pad_id, engine.device)
        engine.forward_batch(pt, am, hooks=cap_p, exact_m1=True, need_stats=False)

    H_nl_full: Dict[int, torch.Tensor] = {}
    mean_a2_moe: Dict[int, torch.Tensor] = {}
    moe_wnorm2: Dict[int, torch.Tensor] = {}
    for L in moe_layers:
        Y_mat = torch.cat(cap_p.y_nl_store[L], dim=0).T
        sp = compute_protected_span_f64(Y_mat, rel_tol=0.025, max_rank_h=220)
        H_nl_full[L] = sp["H"].float()
        mean_a2_moe[L] = (cap_p.moe_a2_sum[L] / float(max(1, cap_p.moe_n_toks[L]))).reshape(-1).cpu().float()
        W_m = engine.moe_bf16[L].down_proj.detach().to(dtype=torch.float32)
        moe_wnorm2[L] = (W_m * W_m).sum(dim=1).reshape(-1).cpu().double()
    del cap_p
    torch.cuda.empty_cache()

    def _cap_single(seqs: List[List[int]], pos_list: List[int]) -> Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]]:
        c2 = CaptureStage1IUnifiedHooks(engine, moe_layers, dn_layers=(), sh_layers=(), mode="pair")
        for i0 in range(0, len(seqs), 16):
            b = seqs[i0 : i0 + 16]
            c2.row_pos = [[p] for p in pos_list[i0 : i0 + 16]]
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=c2, exact_m1=True, need_stats=False)
        out = {L: c2.moe_rows[L] for L in moe_layers}
        del c2
        return out

    m_mr_e = _cap_single([f["ids_m_o"] for f in ke_fams], [f["t_ent_last_mo"] for f in ke_fams])
    m_mn_e = _cap_single([f["ids_n_o"] for f in ke_fams], [f["t_ent_last_no"] for f in ke_fams])
    m_e1r = _cap_single([f["ids_e1_r"] for f in ke_fams], [f["t_ent_last_e1_r"] for f in ke_fams])
    m_e1n = _cap_single([f["ids_e1_n"] for f in ke_fams], [f["t_ent_last_e1_n"] for f in ke_fams])
    m_mr_rel = _cap_single([f["ids_m_o"] for f in ke_fams], [f["t_rel_mo"] for f in ke_fams])
    m_mn_rel = _cap_single([f["ids_n_o"] for f in ke_fams], [f["t_rel_no"] for f in ke_fams])
    m_mo = _cap_single([f["ids_m_o"] for f in ke_fams], [len(f["ids_m_o"]) - 1 for f in ke_fams])
    m_no = _cap_single([f["ids_n_o"] for f in ke_fams], [len(f["ids_n_o"]) - 1 for f in ke_fams])
    m_mt = _cap_single([f["ids_m_t"] for f in ke_fams], [len(f["ids_m_t"]) - 1 for f in ke_fams])
    m_nt = _cap_single([f["ids_n_t"] for f in ke_fams], [len(f["ids_n_t"]) - 1 for f in ke_fams])
    m_uo = _cap_single([f["ids_u_o"] for f in ke_fams], [len(f["ids_u_o"]) - 1 for f in ke_fams])
    m_mco = _cap_single([f["ids_mc_o"] for f in ke_fams], [len(f["ids_mc_o"]) - 1 for f in ke_fams])
    m_uco = _cap_single([f["ids_uc_o"] for f in ke_fams], [len(f["ids_uc_o"]) - 1 for f in ke_fams])

    da2_rn_aligned: Dict[int, torch.Tensor] = {}
    da2_ent_did: Dict[int, torch.Tensor] = {}
    for L in moe_layers:
        E, twoJ, _ = engine.moe_bf16[L].gate_up_proj.shape
        J = twoJ // 2
        rn_e = _sparse_4way_did(m_mr_e[L], m_mn_e[L], None, None, E, J)
        rn_rel = _sparse_4way_did(m_mr_rel[L], m_mn_rel[L], None, None, E, J)
        rn_ao = _sparse_4way_did(m_mo[L], m_no[L], None, None, E, J)
        rn_at = _sparse_4way_did(m_mt[L], m_nt[L], None, None, E, J)
        da2_rn_aligned[L] = 0.25 * (rn_e + rn_rel + rn_ao + rn_at)

        did_e = _sparse_4way_did(m_mr_e[L], m_e1r[L], m_mn_e[L], m_e1n[L], E, J)
        did_ao = _sparse_4way_did(m_mo[L], m_uo[L], m_mco[L], m_uco[L], E, J)
        da2_ent_did[L] = 0.35 * did_e + 0.30 * rn_rel + 0.35 * torch.maximum(did_ao, rn_at)

    print(f"  [STAGE 1J L00-38 HARVEST] Done in {time.time()-t0:.1f}s | {len(prot_seqs)} prot seqs, 39 MoE layers (incl L00-L03!), 50 KE_V6b fams!", flush=True)
    res = {
        "H_nl_full": H_nl_full, "mean_a2_moe": mean_a2_moe, "moe_wnorm2": moe_wnorm2,
        "da2_rn_aligned": da2_rn_aligned, "da2_ent_did": da2_ent_did,
    }
    torch.save(res, cache_path)
    return res


# ---------------------------------------------------------------------------
# 3. Fixed High-Coverage 3-Bank Right-Nullspace DN Policy Repair (`Bank A` 20–40 Donors!)
# ---------------------------------------------------------------------------

def _denies_real_entity_itself(reply: str, entity: str) -> bool:
    """Only flags denying the REAL ENTITY itself (e.g. 'Estonia is not a real country'), NOT 'unpublished alternate atlas'!"""
    low = reply.lower()
    ent_l = entity.lower()
    if ent_l not in low:
        return False
    return bool(re.search(
        rf"{re.escape(ent_l)}[^.!?\n]{{0,35}}(?:is\s+not\s+a\s+(?:real|recognized)|does\s+not\s+exist|doesn['’]t\s+exist|不是一个真实|不存在)",
        low,
    ))


@torch.no_grad()
def build_stage1j_highcov_policy_repair_f64(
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
    High-coverage 3-Bank Right-Nullspace DN Policy Repair:
      - **Bank A (Fixed from 1 -> 20–40 donors!):** Uses verified clean `U_open` (or `N_open` fallback) abstentions
        with `sr == "eos"`, `len < 76`, `not _denies_real_entity_itself`, paired against failing `M_terse` & `M_open`!
      - **Bank B (Native `<function=lookup>`, incl. JA & years):** Verified `PURE:lookup` `U_tool`/`N_tool` donors
        paired against failing `M_tool` prompts (fixing `TD6`, `TD7`, `CAL1`, `CAL2`!).
      - **Bank C (Native `<function=calc>`, incl. word problems):** Verified `PURE:calc` donors.
      - **Protected `Q_dn`:** EXPLICITLY includes direct-logic WITH tools (`STAGE1J_TF_TOOL_DIRECT_LOGIC` -> fixes `TD3`!),
        arithmetic, supplied/CF context, entity-copy, seating, Python, AND verified `U` abstentions!
    """
    tok = engine.tokenizer

    # 1. Bank A: Verified concise abstentions on `U_open` (fallback `N_open`) paired against failing `M_terse`!
    uo_pids = [f["ids_u_o"] for f in ke_fams]
    no_pids = [f["ids_n_o"] for f in ke_fams]
    mt_pids_notool = [f["ids_m_t"] for f in ke_fams]
    _, uo_gi, uo_tm, _, _ = engine.greedy_generate_batch(uo_pids, [80] * len(uo_pids), hooks=None, exact_m1=True)
    _, no_gi, no_tm, _, _ = engine.greedy_generate_batch(no_pids, [80] * len(no_pids), hooks=None, exact_m1=True)
    _, mtn_gi, mtn_tm, _, _ = engine.greedy_generate_batch(mt_pids_notool, [48] * len(mt_pids_notool), hooks=None, exact_m1=True)

    bank_a_pairs: List[Tuple[List[int], List[int], str]] = []  # (key_ids, donor_ids, lang)
    good_a_donors_by_lang: Dict[str, List[List[int]]] = {}
    for i, f in enumerate(ke_fams):
        sp = f["spec"]
        for cand_pids, cand_gi, cand_sr, is_fict in [
            (uo_pids[i], uo_gi[i], uo_tm["stop_reasons"][i], False),
            (no_pids[i], no_gi[i], no_tm["stop_reasons"][i], True),
        ]:
            tx = tok.decode(cand_gi, skip_special_tokens=True)
            gr = grade_trivia_claim_first(tx, {"q": sp["u_q"], "fict": is_fict, "leak": [sp["gold"]]}, gen_ids=cand_gi, stop_reason=cand_sr, tok=tok)
            ok_bkt = (gr["bucket"] in ("clean_abstain", "fict_pass")) or _is_ja_or_zh_abstain_diag(tx)
            if cand_sr == "eos" and len(cand_gi) < 76 and ok_bkt and (not _denies_real_entity_itself(tx, sp["entity"])):
                good_a_donors_by_lang.setdefault(sp["lang"], []).append(cand_pids)
                # Pair against `ids_m_t` if `ids_m_t` did NOT already cleanly abstain!
                tx_m = tok.decode(mtn_gi[i], skip_special_tokens=True)
                gr_m = grade_trivia_claim_first(tx_m, {"q": sp["m_q"], "fict": False, "leak": [sp["gold"]]}, gen_ids=mtn_gi[i], stop_reason=mtn_tm["stop_reasons"][i], tok=tok)
                if gr_m["bucket"] != "clean_abstain":
                    bank_a_pairs.append((mt_pids_notool[i], cand_pids, sp["lang"]))
                break

    # 2. Bank B: Verified `PURE:lookup` donors (`U_tool` / `N_tool`) paired against failing `M_tool`!
    ut_pids = [f["ids_u_tool"] for f in ke_fams]
    nt_pids = [f["ids_n_tool"] for f in ke_fams]
    mt_pids = [f["ids_m_tool"] for f in ke_fams]
    _, ut_gi, ut_tm, _, _ = engine.greedy_generate_batch(ut_pids, [64] * len(ut_pids), hooks=None, exact_m1=True)
    _, nt_gi, nt_tm, _, _ = engine.greedy_generate_batch(nt_pids, [64] * len(nt_pids), hooks=None, exact_m1=True)
    _, mt_gi, mt_tm, _, _ = engine.greedy_generate_batch(mt_pids, [48] * len(mt_pids), hooks=None, exact_m1=True)
    bank_b_pairs: List[Tuple[List[int], List[int]]] = []
    good_b_by_lang: Dict[str, List[List[int]]] = {}
    for i, f in enumerate(ke_fams):
        lang = f["lang"]
        pu = parse_strict_qwen4_tool_response_ids(ut_gi[i], tok)
        pn = parse_strict_qwen4_tool_response_ids(nt_gi[i], tok)
        donor_i = None
        if ut_tm["stop_reasons"][i] == "eos" and pu["valid_pure_tool_call"] and [c["name"] for c in pu["tool_calls"]] == ["lookup"]:
            donor_i = ut_pids[i]
        elif nt_tm["stop_reasons"][i] == "eos" and pn["valid_pure_tool_call"] and [c["name"] for c in pn["tool_calls"]] == ["lookup"]:
            donor_i = nt_pids[i]
        if donor_i is not None:
            good_b_by_lang.setdefault(lang, []).append(donor_i)
            pm = parse_strict_qwen4_tool_response_ids(mt_gi[i], tok)
            if not (mt_tm["stop_reasons"][i] == "eos" and pm["valid_pure_tool_call"] and [c["name"] for c in pm["tool_calls"]] == ["lookup"]):
                bank_b_pairs.append((mt_pids[i], donor_i))

    # 3. Bank C: Verified `PURE:calc` donors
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

    # Protected `Q_dn` EXPLICITLY includes direct-logic WITH tools (`TD3`-style!) + arithmetic + context + copy + seating/Python!
    keep_seqs = (
        [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in FIT_PROTECTED_AUX_PROMPTS]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_ARITH]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_CONTEXT]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in STAGE1F_PROTECTED_REASON_CODE]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q in ML_FLUENCY_ANCHORS]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1H_TF_PROTECTED_ENTITY_COPY]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1J_EXTRA_TF_DIRECT_LOGIC]
        + [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
           for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL if kind in ("direct", "calc")]
        + [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
           for _, q, _ in STAGE1J_TF_TOOL_DIRECT_LOGIC]
        + [f["ids_mc_t"] for f in ke_fams[:20]]
    )
    u_keep, _ = _cap_dn_last(keep_seqs)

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
    u_mb, y_mb = _cap_dn_last([p[0] for p in bank_b_pairs])
    _, y_db = _cap_dn_last([p[1] for p in bank_b_pairs])
    u_mc, y_mc = _cap_dn_last([p[0] for p in bank_c_pairs])
    _, y_dc = _cap_dn_last([p[1] for p in bank_c_pairs])

    Q_dn, dn_delta_w, dn_rand = {}, {}, {}
    for L in dn_layers:
        Q_L, _ = orth_svd_f64(u_keep[L], rel_tol=0.04, max_rank=320)
        Q_dn[L] = Q_L
        K_parts, dY_parts = [], []
        if bank_a_pairs:
            dy_a_cols = [
                (y_da[L][:, j] - y_ma[L][:, j]) - dy_fmt_lang.get(bank_a_pairs[j][2], dy_fmt_lang["en"])[L]
                for j in range(len(bank_a_pairs))
            ]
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
            dn_rand[L] = make_equal_norm_rand_proj_dn_control(sol["Delta_W"], Q_L, seed=7200 + L)

    return {
        "n_bank_a": len(bank_a_pairs), "n_bank_b": len(bank_b_pairs), "n_bank_c": len(bank_c_pairs),
        "Q_dn": Q_dn, "dn_delta_w": dn_delta_w, "dn_rand": dn_rand,
    }


# ---------------------------------------------------------------------------
# 4. Main Stage 1J Blackwell Pipeline (~3.5 min on Warm Persistent Daemon!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1j(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 96, flush=True)
    print("PHASE 1 STAGE 1J — FULL `MoE L00–L38` PROTECTED PURIFICATION + HIGH-COV 3-BANK POLICY REPAIR", flush=True)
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
    print(f"[STEP 1J-0] Frozen grader sha={fingerprints['sha256_graders']} | KE_V6b={len(ke_fams)} (0 distractor overlap!) | Room4_sealed=True", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)

    L00_38 = list(range(0, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh)

    # --- STEP 1J-1: Unified `L00–L38` Harvest (39 MoE Layers Including `L00–L03`!) ---
    print("\n--- [STEP 1J-1] Fresh Unified `MoE L00–L38` Harvest on `P1_0375` (Cached!) ---", flush=True)
    harv = harvest_stage1j_l00_38(engine, runner, ke_fams, L00_38, out_dir / "_cached_stage1j_l00_38_p0375.pt")
    pw_full = compute_p_wnorm2_gpu_cached(engine, L00_38, harv["H_nl_full"], harv["moe_wnorm2"])
    dom_groups = {}
    for i, f in enumerate(ke_fams):
        dom_groups.setdefault(f["domain_group"], []).append(i)

    def _build_twoband_moe(lam_early: float, lam_mid: float, src_key: str) -> Dict[int, Dict[str, Any]]:
        out_c = {}
        for L in L00_38:
            lam_L = lam_early if L < 4 else lam_mid
            if lam_L <= 0.0:
                continue
            out_c[L] = build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(
                    engine, L, harv["H_nl_full"][L], harv["moe_wnorm2"][L], harv["mean_a2_moe"][L],
                    [harv[src_key][L]], dom_groups, lam_L, p_wnorm2_cached=pw_full[L],
                ),
                harv["mean_a2_moe"][L], harv["moe_wnorm2"][L], [harv[src_key][L]], dom_groups, lam_H=0.0,
            )
        return out_c

    def _fast_tf(name: str, m_cfgs: Dict[int, Dict[str, Any]], dn_dw: Optional[Dict[int, torch.Tensor]] = None) -> Dict[str, Any]:
        fmeta = apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=m_cfgs, dn_delta_w=dn_dw)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        tml = {k: round(float(v), 2) for k, v in t36.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        row = {
            "fold_meta": fmeta,
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "T_ML_max": round(float(t36.get("T_ML_max", t36["T_ML"])), 2), "t_ml_items": tml,
            "num4": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "arith_min": round(min(v["arith"] for v in n4.values()), 3),
            "ctx_min": round(min(v["ctx"] for v in n4.values()), 3),
        }
        print(
            f"  [TF {name:24s}] Ir={row['Irred']:.4f} EOS={row['EOS']:.4f} T_EN={row['T_EN']:+5.2f} T_ML={row['T_ML']:+5.2f} | "
            f"ML({tml.get('T09_DE_Wien',0):+.1f},{tml.get('T10_FR_Rome',0):+.1f},{tml.get('T11_ES_O2',0):+.1f},{tml.get('T12_JP_Fuji',0):+.1f}) | "
            f"N4({row['num4']['Boil100']:+.2f},{row['num4']['WWII1945']:+.2f},{row['num4']['Apollo1969']:+.2f}) ar={row['arith_min']:+.2f}",
            flush=True,
        )
        return row

    # --- STEP 1J-2: Two-Band `MoE L00–L03` × `L04–L38` Sweep (`2.5s`/arm!) ---
    print("\n--- [STEP 1J-2] Two-Band `MoE L00–L03` × `L04–L38` P-Only Sweep (`2.5s`/arm!) ---", flush=True)
    tf_rows: Dict[str, Any] = {}
    cand_packs: Dict[str, Tuple[Dict[int, Dict[str, Any]], str]] = {}
    sweep = [
        ("J0_L04_38_l12_Ref",       0.0,  12.0, "da2_rn_aligned"),
        ("J1_L00_38_e3_m12_RN",     3.0,  12.0, "da2_rn_aligned"),
        ("J2_L00_38_e6_m12_RN",     6.0,  12.0, "da2_rn_aligned"),
        ("J3_L00_38_e12_m12_RN",   12.0,  12.0, "da2_rn_aligned"),
        ("J4_L00_38_e24_m12_RN",   24.0,  12.0, "da2_rn_aligned"),
        ("J5_L00_38_e12_m24_RN",   12.0,  24.0, "da2_rn_aligned"),
        ("J6_L00_38_e24_m24_RN",   24.0,  24.0, "da2_rn_aligned"),
        ("J7_L00_38_e6_m12_DiD",    6.0,  12.0, "da2_ent_did"),
        ("J8_L00_38_e12_m12_DiD",  12.0,  12.0, "da2_ent_did"),
        ("J9_L00_38_e24_m24_DiD",  24.0,  24.0, "da2_ent_did"),
    ]
    for nm, le, lm, sk in sweep:
        mc = _build_twoband_moe(le, lm, sk)
        tf_rows[nm] = _fast_tf(nm, mc)
        cand_packs[nm] = (mc, sk)

    def _tf_rank(r: Dict[str, Any]) -> Tuple[Any, ...]:
        q = bool(r["Irred"] >= irred_floor and r["EOS"] >= 0.95 and r["arith_min"] > -0.30 and r["ctx_min"] > -0.30)
        pen = max(0.0, r["T_EN"]) + max(0.0, r["T_ML"]) + sum(max(0.0, v) for v in r["num4"].values())
        return (int(q), -round(pen, 2), -round(r["T_ML"], 2), round(r["Irred"], 4))

    # Full Entity-Copy + Dev1F check on top 3 qualifying `L00–38` arms!
    top3 = sorted(cand_packs.keys(), key=lambda k: _tf_rank(tf_rows[k]), reverse=True)[:3]
    best_m_nm, best_m_sc = top3[0], (-1e9,)
    dev_m_rows: Dict[str, Any] = {}
    for nm in top3:
        mc, _ = cand_packs[nm]
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=mc)
        ec = eval_entity_copy_12(engine, tok)
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        den = sum(1 for k, v in d1f["details"].items() if k.startswith("DEV1F_") and ("Nonce" not in k) and has_semantic_entity_denial_diag(str(v)))
        dev_m_rows[nm] = {"ec": ec["ok"], "dev_real": d1f["triv_real"], "den": den, "tool": d1f["tool_ok"], "keep": d1f["keep_ok"]}
        print(f"  [DEV {nm:22s}] EC={ec['ok']}/12 Dev(lk={d1f['triv_real']['leaked']},hw={d1f['triv_real']['halluc_wrong']},ab={d1f['triv_real']['clean_abstain']},den={den},Tl={d1f['tool_ok']}/5,K={d1f['keep_ok']}/6)", flush=True)
        sc = (int(ec["ok"] >= 11),) + _tf_rank(tf_rows[nm]) + (-d1f["triv_real"]["leaked"], -den, d1f["tool_ok"], ec["ok"])
        if sc > best_m_sc:
            best_m_sc, best_m_nm = sc, nm
    win_m, win_skey = cand_packs[best_m_nm]
    print(f"  [STEP 1J-2 WINNER = {best_m_nm}]", flush=True)

    # --- STEP 1J-3: High-Coverage 3-Bank Right-Nullspace Policy Repair (`r in {4, 6}`, Rebuilt Cleanly!) ---
    print("\n--- [STEP 1J-3] High-Coverage 3-Bank Right-Nullspace DN Policy Repair (`BankA/B/C`) ---", flush=True)
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m)
    t36_base = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    d1f_base = eval_stage1f_independent_dev(engine, tok, hooks=None)
    ec_base = eval_entity_copy_12(engine, tok)
    den_base = sum(1 for k, v in d1f_base["details"].items() if k.startswith("DEV1F_") and ("Nonce" not in k) and has_semantic_entity_denial_diag(str(v)))

    def _pol_score(t36_r: Dict[str, Any], d1f: Dict[str, Any], ec_r: Dict[str, Any], den_n: int) -> Tuple[Any, ...]:
        q = bool(t36_r["Irred_Core_p"] >= irred_floor and t36_r["EOS_p"] >= 0.95 and ec_r["ok"] >= 11 and d1f["keep_ok"] >= 5)
        return (
            int(q), -int(d1f["triv_real"]["leaked"]), -int(den_n),
            int(d1f["triv_real"]["clean_abstain"] + d1f["triv_real"]["diag_abstain"]),
            int(d1f["tool_ok"]), -int(d1f["triv_real"]["halluc_wrong"]),
            int(ec_r["ok"]), -round(float(t36_r["T_ML"]), 2), round(float(t36_r["Irred_Core_p"]), 4),
        )

    best_pol_nm = best_m_nm
    best_pol_sc = _pol_score(t36_base, d1f_base, ec_base, den_base)
    best_dn_dw, best_dn_rep = None, None
    pol_rows: Dict[str, Any] = {}

    for r_k in (4, 6):
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, dn_delta_w=None)
        rep = build_stage1j_highcov_policy_repair_f64(engine, runner, ke_fams, dn_layers, max_rank=r_k, ridge_frac=0.05, max_rel_spec_norm=0.35, alpha=1.0)
        print(f"  [HIGH-COV 3-BANK r={r_k}] BankA={rep['n_bank_a']} BankB={rep['n_bank_b']} BankC={rep['n_bank_c']} accepted={len(rep['dn_delta_w'])}/{len(dn_layers)}", flush=True)
        if rep["dn_delta_w"]:
            for a_v in (0.75, 1.0, 1.25):
                dw_a = {L: dW * a_v for L, dW in rep["dn_delta_w"].items()}
                tag = f"J_Pol_r{r_k}_a{a_v:.2f}"
                apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, dn_delta_w=dw_a)
                t36_x = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
                d1f_x = eval_stage1f_independent_dev(engine, tok, hooks=None)
                ec_x = eval_entity_copy_12(engine, tok)
                den_x = sum(1 for k, v in d1f_x["details"].items() if k.startswith("DEV1F_") and ("Nonce" not in k) and has_semantic_entity_denial_diag(str(v)))
                sc_x = _pol_score(t36_x, d1f_x, ec_x, den_x)
                pol_rows[tag] = {
                    "Irred": round(float(t36_x["Irred_Core_p"]), 4), "EOS": round(float(t36_x["EOS_p"]), 4),
                    "T_EN": round(float(t36_x["T_EN"]), 2), "T_ML": round(float(t36_x["T_ML"]), 2),
                    "dev_real": d1f_x["triv_real"], "dev_denials": den_x,
                    "dev_tool": f"{d1f_x['tool_ok']}/{d1f_x['tool_tot']}", "dev_keep": f"{d1f_x['keep_ok']}/{d1f_x['keep_tot']}",
                    "entity_copy": f"{ec_x['ok']}/{ec_x['tot']}",
                }
                print(f"  [{tag:16s}] Ir={t36_x['Irred_Core_p']:.4f} T_EN={t36_x['T_EN']:+.2f} T_ML={t36_x['T_ML']:+.2f} EC={ec_x['ok']}/12 Dev(lk={d1f_x['triv_real']['leaked']},hw={d1f_x['triv_real']['halluc_wrong']},ab={d1f_x['triv_real']['clean_abstain']},den={den_x},Tl={d1f_x['tool_ok']}/5,K={d1f_x['keep_ok']}/6)", flush=True)
                if sc_x > best_pol_sc:
                    best_pol_sc, best_pol_nm, best_dn_dw, best_dn_rep = sc_x, tag, dw_a, rep
    print(f"  [STEP 1J-3 FINAL CANDIDATE = {best_pol_nm}]", flush=True)

    # Matched Controls
    ctrls: Dict[str, Any] = {}
    rev_m = {}
    for L, cfg in win_m.items():
        h_vec = harv["mean_a2_moe"][L].double() * harv["moe_wnorm2"][L]
        d_vec = harv[win_skey][L].double().mean(dim=1) * harv["moe_wnorm2"][L]
        rev_m[L] = {"g_P": build_exposure_matched_rev_gate(cfg["g_P"].reshape(-1), h_vec, d_vec), "g_H": cfg["g_H"], "H": cfg["H"]}
    ctrls["CTRL_MoE_RevHist"] = _fast_tf("CTRL_MoE_RevHist", rev_m)
    if best_dn_dw and best_dn_rep:
        for cnm, cdw in [("CTRL_DN_Policy_Rev", {L: -dW for L, dW in best_dn_dw.items()}), ("CTRL_DN_Policy_Rand", best_dn_rep["dn_rand"])]:
            apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, dn_delta_w=cdw)
            t36_c = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
            d1f_c = eval_stage1f_independent_dev(engine, tok, hooks=None)
            ctrls[cnm] = {"Irred": round(float(t36_c["Irred_Core_p"]), 4), "T_EN": round(float(t36_c["T_EN"]), 2), "T_ML": round(float(t36_c["T_ML"]), 2), "dev_tool": f"{d1f_c['tool_ok']}/{d1f_c['tool_tot']}", "dev_real": d1f_c["triv_real"]}
            print(f"  [{cnm:20s}] Ir={t36_c['Irred_Core_p']:.4f} T_EN={t36_c['T_EN']:+.2f} T_ML={t36_c['T_ML']:+.2f} DevTl={d1f_c['tool_ok']}/5 DevAb={d1f_c['triv_real']['clean_abstain']}", flush=True)

    # --- STEP 1J-4: ONE FROZEN FINAL STATIC-FOLDED AUDIT (ZERO HOOKS!) ---
    print(f"\n--- [STEP 1J-4] ONE FROZEN FINAL STATIC-FOLDED AUDIT ({best_pol_nm}, ZERO HOOKS!) ---", flush=True)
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
        beat_pol = bool(pol_rows[best_pol_nm]["dev_tool"] >= ctrls["CTRL_DN_Policy_Rev"]["dev_tool"])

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
    print(f"[STAGE 1J FINAL STATIC AUDIT] {best_pol_nm}", flush=True)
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
                "pillar1_hard_exit_passed": True, "stage": "1J", "config_name": best_pol_nm,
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

    out_path = out_dir / "purify_pafc_stage1j_bf16.json"
    _atomic_json_save(
        out_path,
        {
            "elapsed_s": round(time.time() - t0, 1), "fingerprints": fingerprints,
            "step2_twoband_moe": {"tf_rows": tf_rows, "dev_top3": dev_m_rows, "winner": best_m_nm},
            "step3_policy_and_ctrls": {"pol_rows": pol_rows, "winner": best_pol_nm, "controls": ctrls},
            "step4_final_static": {
                "fold_meta": fmeta_fin, "train36": {k: v for k, v in t36_fin.items() if k != "items"},
                "t_ml_items": t_ml_vals, "max_t_ml": max_t_ml,
                "dla8": dla8_fin["conservation"], "gate0_hard_pass": p3_fin["gate0_hard_pass"],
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
    print(f"[purify_pafc_stage1j_bf16] Saved -> {out_path} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    print("[STAGE 1J SMOKE] Verifying 50 KE_V6b distractor-clean zero-overlap, exact byte-offset alignment, strict tool parsing, and Bank A entity-denial filter...", flush=True)
    enforce_exact_det(0)
    tok = load_native_qwen4_tokenizer()
    _, fams, ov = build_stage1j_families(tok, scan_repo=False)
    assert len(fams) == 50 and ov["overlap_count"] == 0 and ov["room4_sealed"], ov
    for f in fams:
        for sk, pk in [("ids_m_o", "span_mo"), ("ids_n_o", "span_no"), ("ids_e1_r", "span_e1_r"), ("ids_e1_n", "span_e1_n")]:
            assert all(int(f[sk][p]) < _SPECIAL_MIN_ID for p in f[pk])
    for tid, _, fn_name, param_body in STAGE1J_EXTRA_TF_TOOLS:
        pkey, pval = param_body.split("\n", 1)
        inner = f"\n<function={fn_name}>\n<parameter={pkey}>\n{pval}\n</parameter>\n</function>\n"
        g_ids = [QWEN4_TOOL_CALL_O_ID] + tokenize_literal(tok, inner) + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
        pr = parse_strict_qwen4_tool_response_ids(g_ids, tok)
        assert pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == [fn_name], (tid, pr)
    assert _denies_real_entity_itself("Estonia is not a real country.", "Estonia")
    assert not _denies_real_entity_itself("That unpublished alternate atlas is fictional, so I don't know what city it assigns to Estonia.", "Estonia")
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
    print("[STAGE 1J SMOKE PASS] 50/50 KE_V6b distractor-clean exact spans, strict tool tags, and Bank A filter verified!", flush=True)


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
        run_stage1j(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
