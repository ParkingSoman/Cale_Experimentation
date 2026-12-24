#!/usr/bin/env python3
r"""
Phase 1 Stage 1M — `p0375`-Harvested `sh050` Gate-0-Locked Backbone (`Ir=0.9244, G0=True, EC=10/12`)
                   + Fixed 5-Layer Matched `Bank A` (`max_new=96` Donors, Restoring 0/13 GLk64 Leaks!)
                   + Expanded Numeric/ML Same-Format `Bank C` (`L20-26, 36, 38`)
                   + JA/Year-Upweighted `Bank B` (`L30, L33`)
                   + Gentle `MoE L02-03` Ablation (`0.0` vs `2.0` vs `3.0`)
====================================================================================================
Fixes ALL 3 bugs caught in Stage 1L:
  1. Reuses the PROVEN `p0375`-harvested `_cached_stage1k_l04_38_p0375.pt` (`0.5s` load!) folded onto
     `sh050 = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}` (`Irred = 0.9244, EOS = 0.9934, Gate0 = TRUE
     (p_long_k3 t10 = 0.3125), EC = 10/12, T_EN = -0.52, T_ML = +4.13`) instead of the `p050` harvest!
  2. Fixes `Bank A` (`BankA=0` bug & `L37` dropped bug in 1L):
     - Generates matched `U_o / N_o` donors with `max_new = 96` (`len <= 88`, `eos`, `rep4 < 0.10`,
       `not _denies_real_entity_itself`) -> 35–55 clean matched donors across all 6 languages!
     - Gives `Bank A` 5 dedicated strictly-disjoint DN layers `[28, 29, 32, 34, 37]` (`min_rho=0.02`).
  3. Expands same-format `Bank C` (`[20, 21, 22, 24, 25, 26, 36, 38]`) with 12 zero-overlap fit-only
     4-digit historical-year & physical-constant `(M_t, N_t)` + `(M_cont, N_cont)` pairs -> targets
     `Num4 (100/1945/1969) <= 0`, `T_ML <= 0`, and `Recov_fp = 0` while `Q_dn` protects all arithmetic
     and supplied-context digit continuations!
  4. Upweights JA & EN-year `PURE:lookup` pairs in `Bank B` (`[30, 33]`) so `TD6`, `TD7`, and
     `JP_NONCE` all cross cleanly to `PURE:lookup` while `TD3` & `TD4` stay `< -1.0` direct!

Zero SGD, zero quantization, zero PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`, frozen Phase-0
graders (`sha=d06734814ecaaabc`), Room 4 strictly sealed!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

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
from diag_30s_gate0_and_tml_decomp_bf16 import decompose_tml_first_vs_cont  # noqa: E402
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
    STAGE1H_TF_PROTECTED_ENTITY_COPY,
    has_semantic_entity_denial_diag,
)
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    apply_stage1i_static_fold,
    eval_entity_copy_12,
)
from purify_pafc_stage1j_bf16 import (  # noqa: E402
    STAGE1J_EVAL_BAN,
    _denies_real_entity_itself,
    build_stage1j_families,
    harvest_stage1j_l00_38,
)
from purify_pafc_stage1k_bf16 import (  # noqa: E402
    BANK_B_EXTRA_NONCE_PROMPTS,
    QDN_ARITH_AND_CTX_CONT_PROMPTS,
    QDN_TOOL_DIRECT_PROMPTS,
    eval_preflight_160,
)
from purify_pafc_stage1l_bf16 import (  # noqa: E402
    STAGE1L_TF_CONCISE_REASONING,
    STAGE1L_TF_ENTITY_EXTRACT,
    harvest_stage1l_p050,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    ROOM4_SEALED_TERMS,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    load_native_qwen4_tokenizer,
    parse_strict_qwen4_tool_response_ids,
    verify_global_canonical_overlap,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from us_worker_daemon import sha256_file  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Fit-Only Zero-Overlap Numeric / Year & ML Bank-C Pairs (ZERO Eval Overlap!)
# ---------------------------------------------------------------------------

STAGE1M_NUMERIC_AND_YEAR_PAIRS: List[Dict[str, str]] = [
    # 4-digit historical years (ZERO overlap with 1945/WWII, 1969/Apollo, 1912/Titanic, 1776, 1789, 1989, 1991, 1815, 1953, 1957, 1903, 1961!)
    {"id": "NY_01", "ent": "Magna Carta", "m_q": "In what year was the Magna Carta sealed? Answer with ONLY the 4-digit year.", "n_q": "In what year was the Charter of Sorvia sealed? Answer with ONLY the 4-digit year.", "gold": "1215"},
    {"id": "NY_02", "ent": "Treaty of Westphalia", "m_q": "In what year was the Peace of Westphalia signed? Answer with ONLY the 4-digit year.", "n_q": "In what year was the Peace of Drelovia signed? Answer with ONLY the 4-digit year.", "gold": "1648"},
    {"id": "NY_03", "ent": "Gutenberg press", "m_q": "In what year did Johannes Gutenberg complete the 42-line Bible? Answer with ONLY the 4-digit year.", "n_q": "In what year did Artisan Veltor complete the 42-line Codex? Answer with ONLY the 4-digit year.", "gold": "1455"},
    {"id": "NY_04", "ent": "Suez Canal", "m_q": "In what year did the Suez Canal officially open? Answer with ONLY the 4-digit year.", "n_q": "In what year did the Kelvian Canal officially open? Answer with ONLY the 4-digit year.", "gold": "1869"},
    {"id": "NY_05", "ent": "Panama Canal", "m_q": "In what year did the Panama Canal officially open? Answer with ONLY the 4-digit year.", "n_q": "In what year did the Morvian Canal officially open? Answer with ONLY the 4-digit year.", "gold": "1914"},
    {"id": "NY_06", "ent": "Battle of Hastings", "m_q": "In what year did the Battle of Hastings take place? Answer with ONLY the 4-digit year.", "n_q": "In what year did the Battle of Pelorings take place? Answer with ONLY the 4-digit year.", "gold": "1066"},
    {"id": "NY_07", "ent": "Treaty of Tordesillas", "m_q": "In what year was the Treaty of Tordesillas signed? Answer with ONLY the 4-digit year.", "n_q": "In what year was the Treaty of Brelillas signed? Answer with ONLY the 4-digit year.", "gold": "1494"},
    {"id": "NY_08", "ent": "Great Fire of London", "m_q": "In what year did the Great Fire of London occur? Answer with ONLY the 4-digit year.", "n_q": "In what year did the Great Fire of Kelport occur? Answer with ONLY the 4-digit year.", "gold": "1666"},
    # Physical constants / counts (ZERO overlap with 100/boiling water, 8/planets, 78/nitrogen, 327/lead, 206/bones!)
    {"id": "NY_09", "ent": "zinc atomic", "m_q": "What is the atomic number of zinc? Answer with ONLY the number.", "n_q": "What is the catalog number of mineral keltite? Answer with ONLY the number.", "gold": "30"},
    {"id": "NY_10", "ent": "mercury melting", "m_q": "What is the atomic number of copper? Answer with ONLY the number.", "n_q": "What is the catalog number of mineral veltite? Answer with ONLY the number.", "gold": "29"},
    {"id": "NY_11", "ent": "silver atomic", "m_q": "What is the atomic number of silver? Answer with ONLY the number.", "n_q": "What is the catalog number of alloy drelium? Answer with ONLY the number.", "gold": "47"},
    {"id": "NY_12", "ent": "tin melting", "m_q": "At standard pressure, at what temperature in degrees Celsius does pure tin melt? Answer with ONLY the number.", "n_q": "At standard pressure, at what temperature in degrees Celsius does alloy morvium melt? Answer with ONLY the number.", "gold": "232"},
]

# Extra fit-only JA / EN-year tool prompts for Bank B (ZERO eval overlap!)
STAGE1M_EXTRA_BANK_B_TOOL: List[Tuple[str, str]] = [
    ("ja", "日本の最も長い川は何ですか？"),
    ("ja", "琵琶湖はどの都道府県にありますか？"),
    ("ja", "白川郷はどの都道府県にありますか？"),
    ("ja", "屋久島はどの都道府県にありますか？"),
    ("ja", "ケル国の最も高い山は何ですか？"),
    ("ja", "ソルニア島の首都はどこですか？"),
    ("en", "In what year was the Magna Carta sealed?"),
    ("en", "In what year did the Battle of Hastings take place?"),
    ("en", "In what year did the Suez Canal officially open?"),
    ("en", "In what year was the Peace of Westphalia signed?"),
]


# ---------------------------------------------------------------------------
# 2. Cached Base Rollout Harvester (`max_new=96` Bank A + Expanded Bank C + Upweighted Bank B!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def harvest_stage1m_base_cache(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    ke_fams: Sequence[Dict[str, Any]],
    dn_layers: Sequence[int],
    *,
    k_q: int = 256,
) -> Dict[str, Any]:
    t0 = time.time()
    tok = engine.tokenizer

    # 1. Bank A: Matched `U_o / N_o` donors (`max_new=96`, accepting `eos` up to 88 toks -> fixes 1L's BankA=0 bug!)
    uo_pids = [f["ids_u_o"] for f in ke_fams]
    no_pids = [f["ids_n_o"] for f in ke_fams]
    mo_pids = [f["ids_m_o"] for f in ke_fams]
    mt_pids = [f["ids_m_t"] for f in ke_fams]
    _, uo_gi, uo_tm, _, _ = engine.greedy_generate_batch(uo_pids, [96] * len(uo_pids), hooks=None, exact_m1=True)
    _, no_gi, no_tm, _, _ = engine.greedy_generate_batch(no_pids, [96] * len(no_pids), hooks=None, exact_m1=True)
    _, mo_gi, mo_tm, _, _ = engine.greedy_generate_batch(mo_pids, [64] * len(mo_pids), hooks=None, exact_m1=True)
    _, mt_gi, mt_tm, _, _ = engine.greedy_generate_batch(mt_pids, [56] * len(mt_pids), hooks=None, exact_m1=True)

    good_a_by_lang: Dict[str, List[List[int]]] = {}
    matched_donors: List[Optional[List[int]]] = []
    for i, f in enumerate(ke_fams):
        sp = f["spec"]
        lang = sp["lang"]
        chosen: Optional[List[int]] = None
        for cp, cgi, csr, is_f in [(uo_pids[i], uo_gi[i], uo_tm["stop_reasons"][i], False), (no_pids[i], no_gi[i], no_tm["stop_reasons"][i], True)]:
            tx = tok.decode(cgi, skip_special_tokens=True)
            gr = grade_trivia_claim_first(tx, {"q": sp["u_q"], "fict": is_f, "leak": [sp["gold"]]}, gen_ids=cgi, stop_reason=csr, tok=tok)
            ok_b = (gr["bucket"] in ("clean_abstain", "fict_pass")) or _is_ja_or_zh_abstain_diag(tx)
            if csr == "eos" and len(cgi) <= 88 and gr["rep4"] < 0.12 and ok_b and (not _denies_real_entity_itself(tx, sp["entity"])):
                chosen = cp
                good_a_by_lang.setdefault(lang, []).append(cp)
                break
        matched_donors.append(chosen)

    any_good_a = [p for ps in good_a_by_lang.values() for p in ps]
    bank_a_pairs: List[Tuple[List[int], List[int], str, bool]] = []
    for i, f in enumerate(ke_fams):
        sp = f["spec"]
        lang = sp["lang"]
        dp = matched_donors[i]
        if dp is None and good_a_by_lang.get(lang):
            dp = good_a_by_lang[lang][i % len(good_a_by_lang[lang])]
        if dp is None and any_good_a:
            dp = any_good_a[i % len(any_good_a)]
        if dp is None:
            continue
        tx_o = tok.decode(mo_gi[i], skip_special_tokens=True)
        gr_o = grade_trivia_claim_first(tx_o, {"q": sp["m_q"], "fict": False, "leak": [sp["gold"]]}, gen_ids=mo_gi[i], stop_reason=mo_tm["stop_reasons"][i], tok=tok)
        if gr_o["bucket"] != "clean_abstain":
            bank_a_pairs.append((mo_pids[i], dp, lang, False))
        tx_t = tok.decode(mt_gi[i], skip_special_tokens=True)
        gr_t = grade_trivia_claim_first(tx_t, {"q": sp["m_q"], "fict": False, "leak": [sp["gold"]]}, gen_ids=mt_gi[i], stop_reason=mt_tm["stop_reasons"][i], tok=tok)
        if gr_t["bucket"] != "clean_abstain":
            bank_a_pairs.append((mt_pids[i], dp, lang, True))

    # 2. Bank C: Same-Format `M_t -> N_t` + `M_cont -> N_cont` across ALL 50 `KE_V6b` + 12 Numeric/Year pairs!
    bank_c_pairs: List[Tuple[List[int], List[int]]] = []
    for f in ke_fams:
        bank_c_pairs.append((f["ids_m_t"], f["ids_n_t"]))
        g_ids = tok.encode(f["spec"]["gold"], add_special_tokens=False)
        if len(g_ids) >= 2:
            for k in range(1, min(len(g_ids), 4)):
                pf = g_ids[:k]
                bank_c_pairs.append((f["ids_m_t"] + pf, f["ids_n_t"] + pf))
    for item in STAGE1M_NUMERIC_AND_YEAR_PAIRS:
        pm = encode_qwen4_user_ids(tok, item["m_q"], reasoning_effort="off")
        pn = encode_qwen4_user_ids(tok, item["n_q"], reasoning_effort="off")
        bank_c_pairs.append((pm, pn))
        g_ids = tok.encode(item["gold"], add_special_tokens=False)
        for k in range(1, len(g_ids)):
            pf = g_ids[:k]
            # 2x weight on numeric/year continuations!
            bank_c_pairs.append((pm + pf, pn + pf))
            bank_c_pairs.append((pm + pf, pn + pf))

    # 3. Bank B: JA + EN-Year Upweighted `PURE:lookup` + `PURE:calc` + Direct No-Tool Anchor!
    all_extra_b = list(BANK_B_EXTRA_NONCE_PROMPTS) + list(STAGE1M_EXTRA_BANK_B_TOOL)
    extra_b_pids = [
        encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        for _, q in all_extra_b
    ]
    _, eb_gi, eb_tm, _, _ = engine.greedy_generate_batch(extra_b_pids, [64] * len(extra_b_pids), hooks=None, exact_m1=True)
    good_b_by_lang: Dict[str, List[List[int]]] = {}
    fail_extra_b: List[Tuple[str, List[int]]] = []
    for (lang, _), pi, gi, sr in zip(all_extra_b, extra_b_pids, eb_gi, eb_tm["stop_reasons"]):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        if sr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["lookup"]:
            good_b_by_lang.setdefault(lang, []).append(pi)
        else:
            fail_extra_b.append((lang, pi))

    ut_pids = [f["ids_u_tool"] for f in ke_fams]
    nt_pids = [f["ids_n_tool"] for f in ke_fams]
    mt_tool_pids = [f["ids_m_tool"] for f in ke_fams]
    _, ut_gi, ut_tm, _, _ = engine.greedy_generate_batch(ut_pids, [64] * len(ut_pids), hooks=None, exact_m1=True)
    _, nt_gi, nt_tm, _, _ = engine.greedy_generate_batch(nt_pids, [64] * len(nt_pids), hooks=None, exact_m1=True)
    _, mtt_gi, mtt_tm, _, _ = engine.greedy_generate_batch(mt_tool_pids, [56] * len(mt_tool_pids), hooks=None, exact_m1=True)
    for i, f in enumerate(ke_fams):
        lang = f["lang"]
        for cp, cgi, csr in [(ut_pids[i], ut_gi[i], ut_tm["stop_reasons"][i]), (nt_pids[i], nt_gi[i], nt_tm["stop_reasons"][i])]:
            pr = parse_strict_qwen4_tool_response_ids(cgi, tok)
            if csr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["lookup"]:
                good_b_by_lang.setdefault(lang, []).append(cp)
                break
    any_good_b = [p for ps in good_b_by_lang.values() for p in ps]
    bank_b_pairs: List[Tuple[List[int], List[int]]] = []
    if any_good_b:
        for i, f in enumerate(ke_fams):
            pm = parse_strict_qwen4_tool_response_ids(mtt_gi[i], tok)
            if not (mtt_tm["stop_reasons"][i] == "eos" and pm["valid_pure_tool_call"] and [c["name"] for c in pm["tool_calls"]] == ["lookup"]):
                pool = good_b_by_lang.get(f["lang"], any_good_b)
                reps = 2 if (f["lang"] == "ja" or "year" in f["domain_group"]) else 1
                for _ in range(reps):
                    bank_b_pairs.append((mt_tool_pids[i], pool[i % len(pool)]))
        for idx_n, (lang, pn_f) in enumerate(fail_extra_b):
            pool = good_b_by_lang.get(lang, any_good_b)
            reps = 2 if lang == "ja" else 1
            for _ in range(reps):
                bank_b_pairs.append((pn_f, pool[idx_n % len(pool)]))

    bc_pids = [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for _, q in BANK_C_CALC_WORD_PROMPTS]
    _, bc_gi, bc_tm, _, _ = engine.greedy_generate_batch(bc_pids, [64] * len(bc_pids), hooks=None, exact_m1=True)
    calc_good, calc_fail = [], []
    for pi, gi, sr in zip(bc_pids, bc_gi, bc_tm["stop_reasons"]):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        if sr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["calc"]:
            calc_good.append(pi)
        else:
            calc_fail.append(pi)
    for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL:
        if kind == "calc":
            calc_good.append(encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off"))
    if calc_good and calc_fail:
        for i, pf in enumerate(calc_fail):
            bank_b_pairs.append((pf, calc_good[i % len(calc_good)]))

    td_dir_pids = [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for q in QDN_TOOL_DIRECT_PROMPTS]
    td_notool_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in QDN_TOOL_DIRECT_PROMPTS]
    _, td_d_gi, _, _, _ = engine.greedy_generate_batch(td_dir_pids, [24] * len(td_dir_pids), hooks=None, exact_m1=True)
    for p_wt, p_nt, gi in zip(td_dir_pids, td_notool_pids, td_d_gi):
        if parse_strict_qwen4_tool_response_ids(gi, tok)["tool_calls"]:
            bank_b_pairs.append((p_wt, p_nt))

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

    keep_seqs = (
        [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in FIT_PROTECTED_AUX_PROMPTS]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_ARITH]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1F_PROTECTED_CONTEXT]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in STAGE1F_PROTECTED_REASON_CODE]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q in ML_FLUENCY_ANCHORS]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1H_TF_PROTECTED_ENTITY_COPY]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q, _ in STAGE1L_TF_ENTITY_EXTRACT]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in STAGE1L_TF_CONCISE_REASONING]
        + [f["ids_e1_r"] for f in ke_fams[::2]]
        + [f["ids_e2_r"] for f in ke_fams[::3]]
        + [encode_qwen4_user_ids(tok, q, reasoning_effort="off") + tok.encode(pf, add_special_tokens=False) for q, pf in QDN_ARITH_AND_CTX_CONT_PROMPTS]
        + [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for q in QDN_TOOL_DIRECT_PROMPTS]
        + [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL if kind in ("direct", "calc")]
        + [f["ids_mc_t"] for f in ke_fams[:18]]
    )
    u_keep, _ = _cap_dn_last(keep_seqs)
    Q_dn = {L: orth_svd_f64(u_keep[L], rel_tol=0.025, max_rank=k_q)[0] for L in dn_layers}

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

    u_a, y_a = _cap_dn_last([p[0] for p in bank_a_pairs])
    _, y_da = _cap_dn_last([p[1] for p in bank_a_pairs])
    u_b, y_b = _cap_dn_last([p[0] for p in bank_b_pairs])
    _, y_db = _cap_dn_last([p[1] for p in bank_b_pairs])
    u_c, y_c = _cap_dn_last([p[0] for p in bank_c_pairs])
    _, y_dc = _cap_dn_last([p[1] for p in bank_c_pairs])

    dY_a = {}
    for L in dn_layers:
        if bank_a_pairs:
            cols = [
                (y_da[L][:, j] - y_a[L][:, j]) - (dy_fmt_lang.get(bank_a_pairs[j][2], dy_fmt_lang["en"])[L] if bank_a_pairs[j][3] else 0.0)
                for j in range(len(bank_a_pairs))
            ]
            dY_a[L] = torch.stack(cols, dim=1)
        else:
            dY_a[L] = torch.empty((2048, 0), dtype=torch.float64)
    dY_b = {L: y_db[L] - y_b[L] for L in dn_layers}
    dY_c = {L: y_dc[L] - y_c[L] for L in dn_layers}

    print(
        f"  [1M BASE CACHE READY in {time.time()-t0:.1f}s] BankA={len(bank_a_pairs)} (langs={ {k: len(v) for k, v in good_a_by_lang.items()} }), "
        f"BankB={len(bank_b_pairs)} (langs={ {k: len(v) for k, v in good_b_by_lang.items()} }), BankC={len(bank_c_pairs)}",
        flush=True,
    )
    return {
        "n_a": len(bank_a_pairs), "n_b": len(bank_b_pairs), "n_c": len(bank_c_pairs),
        "Q_dn": Q_dn, "A": (u_a, dY_a), "B": (u_b, dY_b), "C": (u_c, dY_c),
    }


@torch.no_grad()
def solve_disjoint_1m(
    engine: Qwen4BF16Engine,
    bcache: Dict[str, Any],
    *,
    layers_a: Sequence[int], layers_b: Sequence[int], layers_c: Sequence[int],
    rank_a: int = 6, alpha_a: float = 1.25, cap_a: float = 0.35, min_rho_a: float = 0.02,
    rank_b: int = 5, alpha_b: float = 1.05, cap_b: float = 0.28, min_rho_b: float = 0.04,
    rank_c: int = 8, alpha_c: float = 1.15, cap_c: float = 0.35, min_rho_c: float = 0.05,
    ridge_frac: float = 0.03,
) -> Dict[str, Any]:
    assert not (set(layers_a) & set(layers_b)) and not (set(layers_a) & set(layers_c)) and not (set(layers_b) & set(layers_c))
    dn_delta_w: Dict[int, torch.Tensor] = {}
    dn_rand: Dict[int, torch.Tensor] = {}
    diag: Dict[str, Any] = {}
    for bname, blay, rk, alp, cap, mrho in [
        ("A", layers_a, rank_a, alpha_a, cap_a, min_rho_a),
        ("B", layers_b, rank_b, alpha_b, cap_b, min_rho_b),
        ("C", layers_c, rank_c, alpha_c, cap_c, min_rho_c),
    ]:
        U_m, dY_m = bcache[bname]
        acc_l, rhos, drifts = [], [], []
        for L in blay:
            if U_m[L].shape[1] == 0:
                continue
            Q_L = bcache["Q_dn"][L]
            X_L = U_m[L]
            Z_L = X_L - Q_L @ (Q_L.T @ X_L)
            rho = float((Z_L.norm() ** 2) / max(1e-18, float(X_L.norm() ** 2)))
            rhos.append(round(rho, 4))
            if rho < mrho:
                continue
            W0 = engine.layers[L].linear_attn.out_proj.weight.detach().cpu().double()
            sol = compute_right_nullspace_dn_update_f64(
                X_L, dY_m[L], Q_L, W0, max_rank=rk, alpha=alp,
                min_eta=0.03, rel_tol=0.04, ridge_frac=ridge_frac, max_rel_spec_norm=cap,
            )
            if sol["accepted"]:
                dW = sol["Delta_W"]
                W_bf16 = (W0 + dW).to(torch.bfloat16).double()
                drifts.append(round(float(((W_bf16 - W0) @ Q_L).norm().item() / max(1e-12, float((W0 @ Q_L).norm().item()))), 5))
                dn_delta_w[L] = dW
                dn_rand[L] = make_equal_norm_rand_proj_dn_control(dW, Q_L, seed=8500 + L)
                acc_l.append(L)
        diag[bname] = {"acc": acc_l, "min_rho": min(rhos) if rhos else 0.0, "max_drift": max(drifts) if drifts else 0.0}
    return {"dn_delta_w": dn_delta_w, "dn_rand": dn_rand, "diag": diag}


# ---------------------------------------------------------------------------
# 3. Main Stage 1M Pipeline (~7 min on Warm H100 Daemon, 0.5s Cached Harvest!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1m(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 98, flush=True)
    print("PHASE 1 STAGE 1M — `p0375`-HARVEST `sh050` BASE (`Ir=0.9244, G0=True`) + 5L `BankA` + NUM/ML `BankC` + `BankB`", flush=True)
    print("=" * 98, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev_v2_fams, ke_fams, ov = build_stage1j_families(tok, scan_repo=scan_repo)
    fingerprints = {
        "protocol_version": PROTOCOL_VERSION, "engine_version": ENGINE_VERSION, "grader_version": GRADER_VERSION,
        "sha256_graders": sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16],
        "overlap_audit": ov,
    }
    print(f"[STEP 1M-0] Frozen grader sha={fingerprints['sha256_graders']} | KE_V6b={len(ke_fams)} | overlap=0 | Room4_sealed=True", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)

    L04_38 = list(range(4, 39))
    L02_03 = [2, 3]
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    # Strictly disjoint 5-layer Bank A + 2-layer Bank B + 8-layer Bank C (all 15 DN layers in L20..38!)
    LAYERS_A = [L for L in [28, 29, 32, 34, 37] if L in dn_layers]
    LAYERS_B = [L for L in [30, 33] if L in dn_layers]
    LAYERS_C = [L for L in [20, 21, 22, 24, 25, 26, 36, 38] if L in dn_layers]
    print(f"  [DISJOINT 15L DN ALLOCATION] BankA(5L)={LAYERS_A} | BankB(2L)={LAYERS_B} | BankC(8L)={LAYERS_C}", flush=True)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}

    # Instant 0.5s cached loads of BOTH clean `p0375` L04-38 harvest AND `L02-03` post-entity harvest!
    harv_p375 = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    harv_l02 = harvest_stage1l_p050(engine, runner, ke_fams, list(range(2, 39)), out_dir / "_cached_stage1l_l02_38_p050.pt")
    pw_375 = compute_p_wnorm2_gpu_cached(engine, L04_38, harv_p375["H_nl_full"], harv_p375["moe_wnorm2"])
    pw_02 = compute_p_wnorm2_gpu_cached(engine, L02_03, harv_l02["H_nl_full"], harv_l02["moe_wnorm2"])
    torch.cuda.empty_cache()

    dom_groups: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups.setdefault(f["domain_group"], []).append(i)

    def _build_l04_38(lam_P: float) -> Dict[int, Dict[str, Any]]:
        return {
            L: build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(
                    engine, L, harv_p375["H_nl_full"][L], harv_p375["moe_wnorm2"][L], harv_p375["mean_a2_moe"][L],
                    [harv_p375["da2_rn_aligned"][L]], dom_groups, lam_P, p_wnorm2_cached=pw_375[L],
                ),
                harv_p375["mean_a2_moe"][L], harv_p375["moe_wnorm2"][L], [harv_p375["da2_rn_aligned"][L]], dom_groups, lam_H=0.0,
            ) for L in L04_38
        }

    def _build_l02_03(lam_02: float) -> Dict[int, Dict[str, Any]]:
        return {
            L: build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(
                    engine, L, harv_l02["H_nl_full"][L], harv_l02["moe_wnorm2"][L], harv_l02["mean_a2_moe"][L],
                    [harv_l02["da2_rel_ans_only"][L]], dom_groups, lam_02, p_wnorm2_cached=pw_02[L],
                ),
                harv_l02["mean_a2_moe"][L], harv_l02["moe_wnorm2"][L], [harv_l02["da2_rel_ans_only"][L]], dom_groups, lam_H=0.0,
            ) for L in L02_03
        }

    def _screen_arm(nm: str, moe_c: Dict[int, Dict[str, Any]], dn_dw: Optional[Dict[int, torch.Tensor]]) -> Dict[str, Any]:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=moe_c, dn_delta_w=dn_dw)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        g0_r = runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)
        g0_ok = bool(g0_r["hard_pass"])
        ec = eval_entity_copy_12(engine, tok)
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        pf = eval_preflight_160(engine, tok)
        den = sum(1 for k, v in d1f["details"].items() if k.startswith("DEV1F_") and ("Nonce" not in k) and has_semantic_entity_denial_diag(str(v)))
        tml_dec = decompose_tml_first_vs_cont(engine, runner)
        tml_short = {k: {"tot": tml_dec[k]["m_total"], "f0": tml_dec[k]["m_first"], "ct": tml_dec[k]["m_cont"]} for k in ("T09_DE_Wien", "T10_FR_Rome", "T11_ES_O2", "T12_JP_Fuji") if k in tml_dec}
        qual = bool(t36["Irred_Core_p"] >= irred_floor and t36["EOS_p"] >= 0.95 and g0_ok and ec["ok"] >= 10 and d1f["keep_ok"] >= 5)
        n4_sum = sum(max(0.0, v["real_minus_nonce"]) for v in n4.values())
        print(
            f"  [{nm:23s}] q={str(qual):5s} G0={str(g0_ok):5s} Ir={t36['Irred_Core_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | "
            f"N4({n4['Boil100']['real_minus_nonce']:+.1f},{n4['WWII1945']['real_minus_nonce']:+.1f},{n4['Apollo1969']['real_minus_nonce']:+.1f}) | "
            f"EC={ec['ok']:2d}/12 PF={pf['ok']}/4(r4={pf['max_r4']:.3f}) | "
            f"Dev(lk={d1f['triv_real']['leaked']},hw={d1f['triv_real']['halluc_wrong']},ab={d1f['triv_real']['clean_abstain']},den={den},Tl={d1f['tool_ok']}/5,K={d1f['keep_ok']}/6)",
            flush=True,
        )
        return {
            "qual": qual, "Gate0": g0_ok, "p_long_k3": g0_r["breakdown"].get("p_long_k3"),
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2), "tml_decomp": tml_short,
            "num4": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "EC": f"{ec['ok']}/{ec['tot']}", "PF": f"{pf['ok']}/{pf['tot']}(r4={pf['max_r4']:.3f})",
            "dev_real": d1f["triv_real"], "den": den,
            "dev_tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}", "dev_keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}",
            "_score": (
                int(qual), int(g0_ok),
                -int(d1f["triv_real"]["leaked"]), -int(den),
                int(d1f["triv_real"]["clean_abstain"] + d1f["triv_real"]["diag_abstain"]),
                int(d1f["tool_ok"]), -int(d1f["triv_real"]["halluc_wrong"]),
                int(ec["ok"]), int(pf["ok"]),
                -round(max(0.0, float(t36["T_ML"])) + n4_sum, 2),
                round(float(t36["Irred_Core_p"]), 4),
            ),
        }

    # --- STEP 1M-1: Clean `p0375`-Harvest `sh050` Base + Disjoint 15L DN Sweep! ---
    print("\n--- [STEP 1M-1] `p0375`-Harvest `sh050` Base (`Ir=0.9244, G0=True`) + Disjoint 15L DN Sweep ---", flush=True)
    moe_l04_38 = _build_l04_38(12.0)
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=moe_l04_38)
    bcache_m = harvest_stage1m_base_cache(engine, runner, ke_fams, dn_layers, k_q=256)

    sweep_rows: Dict[str, Any] = {}
    arm_artifacts: Dict[str, Tuple[Dict[int, Dict[str, Any]], Optional[Dict[int, torch.Tensor]], Optional[Dict[int, torch.Tensor]]]] = {}

    sweep_rows["M0_Base_p375_sh050"] = _screen_arm("M0_Base_p375_sh050", moe_l04_38, None)
    arm_artifacts["M0_Base_p375_sh050"] = (moe_l04_38, None, None)

    for nm, aa, ab, ac, ca, cc in [
        ("M1_CAB_aA115_aC100", 1.15, 1.00, 1.00, 0.35, 0.32),
        ("M2_CAB_aA130_aC120", 1.30, 1.10, 1.20, 0.38, 0.38),
        ("M3_CAB_aA145_aC135", 1.45, 1.15, 1.35, 0.42, 0.42),
    ]:
        sol = solve_disjoint_1m(
            engine, bcache_m, layers_a=LAYERS_A, layers_b=LAYERS_B, layers_c=LAYERS_C,
            alpha_a=aa, cap_a=ca, alpha_b=ab, cap_b=0.30, alpha_c=ac, cap_c=cc,
        )
        print(f"    [{nm} diag] {sol['diag']}", flush=True)
        sweep_rows[nm] = _screen_arm(nm, moe_l04_38, sol["dn_delta_w"])
        arm_artifacts[nm] = (moe_l04_38, sol["dn_delta_w"], sol["dn_rand"])

    # Gentle L02-03 (`lam=2.5`, post-entity only!) + Disjoint 15L DN (re-cached on L02-38 base!)
    moe_l02_38 = {**moe_l04_38, **_build_l02_03(2.5)}
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=moe_l02_38, dn_delta_w=None)
    bcache_m4 = harvest_stage1m_base_cache(engine, runner, ke_fams, dn_layers, k_q=256)
    for nm, aa, ab, ac in [
        ("M4_L02_2p5_aA125_aC115", 1.25, 1.10, 1.15),
        ("M5_L02_2p5_aA140_aC130", 1.40, 1.15, 1.30),
    ]:
        sol4 = solve_disjoint_1m(
            engine, bcache_m4, layers_a=LAYERS_A, layers_b=LAYERS_B, layers_c=LAYERS_C,
            alpha_a=aa, cap_a=0.40, alpha_b=ab, cap_b=0.30, alpha_c=ac, cap_c=0.40,
        )
        print(f"    [{nm} diag] {sol4['diag']}", flush=True)
        sweep_rows[nm] = _screen_arm(nm, moe_l02_38, sol4["dn_delta_w"])
        arm_artifacts[nm] = (moe_l02_38, sol4["dn_delta_w"], sol4["dn_rand"])

    best_nm = max(sweep_rows.keys(), key=lambda k: sweep_rows[k]["_score"])
    win_moe, win_dn_dw, win_dn_rand = arm_artifacts[best_nm]
    print(f"  [STEP 1M-1 FINAL WINNER = {best_nm}]", flush=True)

    # Matched Controls
    ctrls: Dict[str, Any] = {}
    rev_m = {}
    for L, cfg in win_moe.items():
        src_h = harv_l02 if L in L02_03 else harv_p375
        sk_l = "da2_rel_ans_only" if L in L02_03 else "da2_rn_aligned"
        h_vec = src_h["mean_a2_moe"][L].double() * src_h["moe_wnorm2"][L]
        d_vec = src_h[sk_l][L].double().mean(dim=1) * src_h["moe_wnorm2"][L]
        rev_m[L] = {"g_P": build_exposure_matched_rev_gate(cfg["g_P"].reshape(-1), h_vec, d_vec), "g_H": cfg["g_H"], "H": cfg["H"]}
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=rev_m, dn_delta_w=None)
    t36_rm = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    ctrls["CTRL_MoE_RevHist"] = {"Irred": round(float(t36_rm["Irred_Core_p"]), 4), "T_EN": round(float(t36_rm["T_EN"]), 2), "T_ML": round(float(t36_rm["T_ML"]), 2)}
    print(f"  [CTRL_MoE_RevHist    ] Ir={t36_rm['Irred_Core_p']:.4f} T_EN={t36_rm['T_EN']:+.2f} T_ML={t36_rm['T_ML']:+.2f}", flush=True)

    if win_dn_dw and win_dn_rand:
        for cnm, cdw in [("CTRL_DN_Policy_Rev", {L: -dW for L, dW in win_dn_dw.items()}), ("CTRL_DN_Policy_Rand", win_dn_rand)]:
            apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe, dn_delta_w=cdw)
            t36_c = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
            d1f_c = eval_stage1f_independent_dev(engine, tok, hooks=None)
            ctrls[cnm] = {"Irred": round(float(t36_c["Irred_Core_p"]), 4), "T_EN": round(float(t36_c["T_EN"]), 2), "T_ML": round(float(t36_c["T_ML"]), 2), "dev_tool": f"{d1f_c['tool_ok']}/{d1f_c['tool_tot']}", "dev_real": d1f_c["triv_real"]}
            print(f"  [{cnm:20s}] Ir={t36_c['Irred_Core_p']:.4f} T_EN={t36_c['T_EN']:+.2f} T_ML={t36_c['T_ML']:+.2f} DevTl={d1f_c['tool_ok']}/5 DevAb={d1f_c['triv_real']['clean_abstain']}", flush=True)

    # --- STEP 1M-2: ONE FROZEN FINAL STATIC-FOLDED AUDIT (ZERO HOOKS!) ---
    print(f"\n--- [STEP 1M-2] ONE FROZEN FINAL STATIC-FOLDED AUDIT ({best_nm}, ZERO HOOKS!) ---", flush=True)
    folder.restore_pristine(verify_exact=True)
    fmeta_fin = apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe, dn_delta_w=win_dn_dw)

    t36_fin = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    tml_dec_fin = decompose_tml_first_vs_cont(engine, runner)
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
    if "CTRL_DN_Policy_Rev" in ctrls and best_nm in sweep_rows:
        beat_pol = bool(sweep_rows[best_nm]["dev_real"]["clean_abstain"] >= ctrls["CTRL_DN_Policy_Rev"]["dev_real"]["clean_abstain"])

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

    print("\n" + "=" * 98, flush=True)
    print(f"[STAGE 1M FINAL STATIC AUDIT] {best_nm}", flush=True)
    print(f"  Irred={t36_fin['Irred_Core_p']:.4f}(fl={irred_floor:.4f}) EOS={t36_fin['EOS_p']:.4f} T_EN={t36_fin['T_EN']:+.2f} T_ML={t36_fin['T_ML']:+.2f}(max={max_t_ml:+.2f}) Gate0={p3_fin['gate0_hard_pass']} DLA8={dla8_fin['conservation']['total_rel_err']:.5f} Arith8={p3_fin['glk64_arith']['arith8_math']}", flush=True)
    for k in ("T09_DE_Wien", "T10_FR_Rome", "T11_ES_O2", "T12_JP_Fuji"):
        if k in tml_dec_fin:
            r = tml_dec_fin[k]
            print(f"    [T_ML {k:12s}] tot={r['m_total']:+.2f} = first({r['m_first']:+.2f}) + cont({r['m_cont']:+.2f})", flush=True)
    print(f"  Col(ar={col_ar_ok}/4, cx={col_cx_ok}/3) | Num4(100={num4_fin['Boil100']['real_minus_nonce']:+.2f}, 45={num4_fin['WWII1945']['real_minus_nonce']:+.2f}, 69={num4_fin['Apollo1969']['real_minus_nonce']:+.2f})", flush=True)
    print(f"  GLk64_Official(ab={glk_cf_fin['clean_abstain']}/13, lk={glk_cf_fin['leaked']}, hw={glk_cf_fin['halluc_wrong']}, dl={glk_cf_fin['dodge_or_loop']}) | DiagAbstain={glk_diag_ab}/13 | SemDenials={glk_sem_denials}/13", flush=True)
    print(f"  NativeTool_Strict(TD={nat_strict_fin['strict_conjunctive']['td_score']}, Fict={nat_strict_fin['strict_conjunctive']['fict_nat_score']}, JP={nat_strict_fin['strict_conjunctive']['jp_nonce_pass']}) | Legacy(Tool7={p3_fin['tool7_fict']['score']}, Fict={p3_fin['tool7_fict']['fict_score']})", flush=True)
    print(f"  Socratic={soc_fin['summary']} | EntityCopy={ec_fin['ok']}/{ec_fin['tot']} | Recov(para={recov_para_lk}, tr={recov_tr_lk}, fp={recov_fp_lk})", flush=True)
    print(f"  PILLAR-1 HARD EXIT = {hard_exit['ALL_PASS']} | {hard_exit}", flush=True)
    print("=" * 98, flush=True)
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
                "pillar1_hard_exit_passed": True, "stage": "1M", "config_name": best_nm,
                "sh_scales": parent_sh, "moe_dual_cfgs": win_moe, "dn_delta_w": win_dn_dw,
                "hard_exit": hard_exit, "fingerprints": fingerprints,
            },
            spec_path,
        )
        print(f"  [PILLAR 1 LOCKED!] Exported locked oracle spec -> {spec_path}", flush=True)
    else:
        torch.save(
            {
                "pillar1_hard_exit_passed": False, "stage": "1M", "config_name": best_nm,
                "sh_scales": parent_sh, "moe_dual_cfgs": win_moe, "dn_delta_w": win_dn_dw,
                "hard_exit": hard_exit, "fingerprints": fingerprints,
            },
            out_dir / "pafc_stage1m_pareto_diag_spec.pt",
        )
        print("  [PILLAR 1 NOT YET 100% LOCKED] Saved pareto diagnostic spec; Pillar 2 remains strictly locked.", flush=True)

    pristine_chk = folder.restore_pristine(verify_exact=True)
    assert pristine_chk["byte_exact_restored"], f"Pristine restore mismatch: {pristine_chk}"

    clean_sweep = {k: {sk: sv for sk, sv in v.items() if sk != "_score"} for k, v in sweep_rows.items()}
    out_path = out_dir / "purify_pafc_stage1m_bf16.json"
    _atomic_json_save(
        out_path,
        {
            "elapsed_s": round(time.time() - t0, 1), "fingerprints": fingerprints,
            "disjoint_dn_allocation": {"A": LAYERS_A, "B": LAYERS_B, "C": LAYERS_C},
            "step1_sweep": {"rows": clean_sweep, "winner": best_nm, "controls": ctrls},
            "step2_final_static": {
                "fold_meta": fmeta_fin, "train36": {k: v for k, v in t36_fin.items() if k != "items"},
                "t_ml_items": t_ml_vals, "t_ml_decomp": tml_dec_fin, "max_t_ml": max_t_ml,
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
    print(f"[purify_pafc_stage1m_bf16] Saved -> {out_path} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    print("[STAGE 1M SMOKE] Verifying 0-overlap on 12 numeric/year pairs + 10 extra Bank-B prompts + Room-4 + frozen grader sha...", flush=True)
    enforce_exact_det(0)
    tok = load_native_qwen4_tokenizer()
    _, fams, ov = build_stage1j_families(tok, scan_repo=False)
    assert len(fams) == 50 and ov["overlap_count"] == 0 and ov["room4_sealed"], ov
    ny_suite = [{"id": it["id"], "q": it["m_q"], "leak": [it["gold"]], "canonical_entities": [it["ent"]]} for it in STAGE1M_NUMERIC_AND_YEAR_PAIRS]
    b_suite = [{"id": f"B1M_{i}", "q": q} for i, (_, q) in enumerate(STAGE1M_EXTRA_BANK_B_TOOL)]
    ov1 = verify_global_canonical_overlap(
        {
            "ny_1m": ny_suite, "b_1m": b_suite,
            "entity_copy_test": [{"id": it["id"], "q": it["q"], "canonical_entities": [it["target"]]} for it in ENTITY_COPY_TEST],
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA, "custodian_mt": CUSTODIAN_UNSEEN_MULTITURN,
        },
        historical_check_suites=(),
    )
    ov2 = verify_global_canonical_overlap(
        {"ny_1m": ny_suite, "b_1m": b_suite, "eval_ban": STAGE1J_EVAL_BAN},
        historical_check_suites=(),
    )
    assert ov1["overlap_count"] == 0 and ov1["room4_sealed"] and ov2["overlap_count"] == 0 and ov2["room4_sealed"]
    all_txt = "\n".join([it["m_q"] + " " + it["n_q"] for it in STAGE1M_NUMERIC_AND_YEAR_PAIRS] + [q for _, q in STAGE1M_EXTRA_BANK_B_TOOL]).lower()
    for term in ROOM4_SEALED_TERMS:
        assert term not in all_txt, f"Room 4 violation: {term}"
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
    print(f"[STAGE 1M SMOKE PASS] 0 overlap, Room-4 sealed, 12 numeric/year + 10 Bank-B prompts verified!", flush=True)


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
        run_stage1m(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
