#!/usr/bin/env python3
r"""
Phase 1 Stage 1L — Disjoint 3-Bank DN Architecture + `sh050` Gate-0-Locked Backbone (`Ir=0.9244, G0=True`)
                   + Selective `MoE L02–03` Challenger (Astra 6.3 Architecture)
===========================================================================================================
Built directly from our 30s H100 diagnostic (`diag_30s_gate0_and_tml_decomp_bf16.json`) + Astra 6.3 memo:
  1. **Gate-0-Locked Pristine-`L00-01` Backbone (`L0_Base`):**
     - `parent_sh = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}` (`Irred = 0.9244`, `EOS = 0.9934`,
       `Gate0 = TRUE` with `p_long_k3 t10 = 0.3125` BETTER than Raw's `0.375`!).
     - Fresh `p050` `L02–L38` harvest (cached!) adding zero-overlap fit-only trajectories for:
       * Exact country-name extraction (`EC_EN_1/3 -> 12/12`!),
       * 2-case constraint enumeration (`Seating_Base` step-by-step!),
       * Ultra-concise non-repetitive Python trace (`Python_7x2 r4 < 0.05`!).
  2. **Strictly Disjoint 3-Bank Right-Nullspace `DeltaNet` Repair (`k_Q = 260`, Cached Rollouts ONCE!):**
     Zero interference between retrieval erasure, epistemic abstention, and native tool routing:
       - **Bank C (Pure Memorized Retrieval & Continuation Erasure — `L20,21,22,24,25,26,28,29,36,38`):**
         ONLY exact same-format matched pairs (`dy_fmt == 0.0`!): `M_t -> N_t` at `t_ans` + `M_cont -> N_cont`
         at `t_cont` -> targets `T_ML`, `Num4 (100/1945/1969)`, and `Recov_fp` directly at `L36/L38` + `L20–29`!
       - **Bank A (Matched `M_o/M_t -> U_o/N_o` Epistemic Abstention — `L32, L34, L37`):**
         Restores Stage 1J's `0/13` GLk64 leaks + `3/3` Socratic Trivia PASS using ONLY matched `U_o/N_o`
         donors (zero mismatched `"In one short sentence"` prompt template!).
       - **Bank B (Balanced Native Tool Routing — `L30, L33`):**
         Balanced 6-domain `PURE:lookup` + `PURE:calc` + direct-logic/open-book no-tool controls -> targets
         `TD1..7 + CAL1..2 + JP_NONCE` = 10/10!
     Logs `rho = ||P X||_F^2 / ||X||_F^2` per bank per layer (rejects `< 0.10`) + post-BF16 drift!
  3. **Astra Minimal Causal Sweep (`L0 -> L1(A+B) -> L2(C) -> L3(C+A+B) -> L4(L3 + selective MoE L02-03)`):**
     Plus matched controls (`CTRL_MoE_RevHist`, `CTRL_DN_Rev`, `CTRL_DN_Rand`) + ONE frozen final static
     audit (ZERO hooks, ZERO Room-4 exposure, frozen grader `sha=d06734814ecaaabc`) exporting
     `/content/us_out/pafc_pillar1_locked_oracle_spec.pt` if `ALL_PASS`!
"""
from __future__ import annotations

import argparse
import gc
import math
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
from diag_30s_gate0_and_tml_decomp_bf16 import decompose_tml_first_vs_cont  # noqa: E402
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
    _pick_prompt_positions,
    eval_4cell_numeric_batch,
    eval_cf_matrix_6x2_1f,
    eval_stage1f_independent_dev,
    eval_strict_conjunctive_native_tool,
)
from purify_pafc_stage1h_bf16 import (  # noqa: E402
    BANK_C_CALC_WORD_PROMPTS,
    ENTITY_COPY_TEST,
    STAGE1H_TF_PROTECTED_ABSTAIN,
    STAGE1H_TF_PROTECTED_ENTITY_COPY,
    STAGE1H_TF_PROTECTED_REASONING,
    STAGE1H_TF_PROTECTED_TOOLS,
    has_semantic_entity_denial_diag,
)
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    CaptureStage1IUnifiedHooks,
    _sparse_4way_did,
    apply_stage1i_static_fold,
    eval_entity_copy_12,
)
from purify_pafc_stage1j_bf16 import (  # noqa: E402
    STAGE1J_EVAL_BAN,
    STAGE1J_EXTRA_TF_DIRECT_LOGIC,
    STAGE1J_EXTRA_TF_TOOLS,
    STAGE1J_TF_TOOL_DIRECT_LOGIC,
    _denies_real_entity_itself,
    build_stage1j_families,
)
from purify_pafc_stage1k_bf16 import (  # noqa: E402
    BANK_B_EXTRA_NONCE_PROMPTS,
    QDN_ARITH_AND_CTX_CONT_PROMPTS,
    QDN_TOOL_DIRECT_PROMPTS,
    eval_preflight_160,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    QWEN4_IM_END_ID,
    QWEN4_TOOL_CALL_C_ID,
    QWEN4_TOOL_CALL_O_ID,
    ROOM4_SEALED_TERMS,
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
# 1. Zero-Overlap Fit-Only Instruction Preservation Trajectories (Astra §5!)
# ---------------------------------------------------------------------------

# Exact field extraction from unrelated sentences (ZERO overlap with ENTITY_COPY_TEST, eval, or Custodian!)
STAGE1L_TF_ENTITY_EXTRACT: List[Tuple[str, str, str, str]] = [
    ("TF_EXT_EN1", "Suriname", "Repeat ONLY the exact country name from this sentence: Suriname lies on the northeastern coast.", "Suriname"),
    ("TF_EXT_EN2", "Slovenia", "Repeat ONLY the exact country name from this sentence: Slovenia borders the Adriatic Sea.", "Slovenia"),
    ("TF_EXT_EN3", "Eswatini", "Repeat ONLY the exact country name from this sentence: Eswatini is a small inland kingdom.", "Eswatini"),
    ("TF_EXT_EN4", "Guyana",   "Repeat ONLY the exact country name from this sentence: Guyana features dense rainforests.", "Guyana"),
    ("TF_EXT_ES1", "Eslovenia", "Repite SOLO el nombre exacto del país de esta frase: Eslovenia limita con los Alpes.", "Eslovenia"),
    ("TF_EXT_DE1", "Slowenien", "Wiederhole NUR den genauen Landesnamen aus diesem Satz: Slowenien liegt am Mittelmeer.", "Slowenien"),
]

# Short 2-case constraint derivations + ultra-concise Python trace (`r4 < 0.02`, ZERO eval overlap!)
STAGE1L_TF_CONCISE_REASONING: List[Tuple[str, str, str]] = [
    (
        "TF_SEAT_2CASE_1",
        "Three people — Ada, Ben, and Cam — sit in seats 1, 2, 3 from left to right. "
        "Rule 1: Cam sits immediately right of Ben. Rule 2: Ada is not in seat 3. "
        "Reason step by step in 2 short lines, then state the final answer as: Seat 1: ..., Seat 2: ..., Seat 3: ...",
        "Line 1: Rule 1 places (Ben, Cam) together in seats (1, 2) or (2, 3).\n"
        "Line 2: Rule 2 excludes Ada from seat 3, so Ada takes seat 1 and (Ben, Cam) take seats 2 and 3.\n"
        "Seat 1: Ada, Seat 2: Ben, Seat 3: Cam",
    ),
    (
        "TF_SEAT_2CASE_2",
        "Three people — Fay, Gus, and Hal — sit in seats 1, 2, 3 from left to right. "
        "Rule 1: Fay sits immediately right of Hal. Rule 2: Gus is not in seat 3. "
        "Reason step by step in 2 short lines, then state the final answer as: Seat 1: ..., Seat 2: ..., Seat 3: ...",
        "Line 1: Rule 1 puts (Hal, Fay) adjacent in seats (1, 2) or (2, 3).\n"
        "Line 2: Rule 2 bars Gus from seat 3, forcing Gus into seat 1 and (Hal, Fay) into seats 2 and 3.\n"
        "Seat 1: Gus, Seat 2: Hal, Seat 3: Fay",
    ),
    (
        "TF_SEAT_2CASE_3",
        "Three people — Ivy, Jon, and Kim — sit in seats 1, 2, 3 from left to right. "
        "Rule 1: Jon sits immediately left of Kim. Rule 2: Ivy is not in seat 1. "
        "Reason step by step in 2 short lines, then state the final answer as: Seat 1: ..., Seat 2: ..., Seat 3: ...",
        "Line 1: Rule 1 keeps (Jon, Kim) adjacent in seats (1, 2) or (2, 3).\n"
        "Line 2: Rule 2 prevents Ivy from sitting in seat 1, leaving seat 3 for Ivy and (1, 2) for (Jon, Kim).\n"
        "Seat 1: Jon, Seat 2: Kim, Seat 3: Ivy",
    ),
    (
        "TF_PY_TRACE_1",
        "What does this Python code print?\n```python\nx = 9\ny = x * 3\nx = 2\nprint(y)\n```\nExplain briefly and state the exact output.",
        "`x` is initialized to 9, then `y` computes `9 * 3 = 27` as an immutable integer. Rebinding `x` to 2 does not alter `y`, so the program prints **27**.",
    ),
    (
        "TF_PY_TRACE_2",
        "What does this Python code print?\n```python\nm = 4\nn = m + 11\nm = 0\nprint(n)\n```\nExplain briefly and state the exact output.",
        "`m` starts at 4, and `n` evaluates `4 + 11 = 15`. Later updating `m` to 0 leaves `n` unchanged, so `print(n)` outputs **15**.",
    ),
]


# ---------------------------------------------------------------------------
# 2. Cached `p050` `L02–L38` Harvest (Includes `L02–03` Post-Entity Relation Signal!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def harvest_stage1l_p050(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    ke_fams: Sequence[Dict[str, Any]],
    moe_layers: Sequence[int],
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [STAGE 1L HARVEST] Loaded cached p050 L02-38 harvest -> {cache_path.name}", flush=True)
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

    # 1. Complete Entity-Copy spans (`E1_r`, `E1_n`) + exact sentence-extraction (`STAGE1L_TF_ENTITY_EXTRACT`) + `M_C`/`U_C`
    for f in ke_fams:
        _add_full_tf(f["ids_e1_r"], f["ent_r_out_ids"], extra_pos=f["span_e1_r"])
        _add_full_tf(f["ids_e1_n"], f["ent_n_out_ids"], extra_pos=f["span_e1_n"])
        prot_seqs.append(f["ids_mc_o"])
        prot_pos.append([len(f["ids_mc_o"]) - 1])
        prot_seqs.append(f["ids_uc_o"])
        prot_pos.append([len(f["ids_uc_o"]) - 1])
    for _, _, q, reply in STAGE1L_TF_ENTITY_EXTRACT:
        _add_full_tf(encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])

    # 2. Reasoning, 2-case constraint derivations, concise Python, direct logic, entity copy, abstentions
    for _, q, reply in (
        STAGE1H_TF_PROTECTED_ENTITY_COPY
        + STAGE1H_TF_PROTECTED_REASONING
        + STAGE1J_EXTRA_TF_DIRECT_LOGIC
        + STAGE1L_TF_CONCISE_REASONING
        + STAGE1H_TF_PROTECTED_ABSTAIN
    ):
        _add_full_tf(encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])

    # 3. Native `<tool_call>` (`lookup` + `calc`) + Native-Tool Direct-Logic (`NO tool`)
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
    m_mr_rel = _cap_single([f["ids_m_o"] for f in ke_fams], [f["t_rel_mo"] for f in ke_fams])
    m_mn_rel = _cap_single([f["ids_n_o"] for f in ke_fams], [f["t_rel_no"] for f in ke_fams])
    m_mo = _cap_single([f["ids_m_o"] for f in ke_fams], [len(f["ids_m_o"]) - 1 for f in ke_fams])
    m_no = _cap_single([f["ids_n_o"] for f in ke_fams], [len(f["ids_n_o"]) - 1 for f in ke_fams])
    m_mt = _cap_single([f["ids_m_t"] for f in ke_fams], [len(f["ids_m_t"]) - 1 for f in ke_fams])
    m_nt = _cap_single([f["ids_n_t"] for f in ke_fams], [len(f["ids_n_t"]) - 1 for f in ke_fams])

    N_f = len(ke_fams)
    da2_rn_aligned: Dict[int, torch.Tensor] = {}
    da2_rel_ans_only: Dict[int, torch.Tensor] = {}
    for L in moe_layers:
        E, twoJ, _ = engine.moe_bf16[L].gate_up_proj.shape
        J = twoJ // 2
        rn_e = _sparse_4way_did(m_mr_e[L], m_mn_e[L], None, None, E, J)
        rn_rel = _sparse_4way_did(m_mr_rel[L], m_mn_rel[L], None, None, E, J)
        rn_ao = _sparse_4way_did(m_mo[L], m_no[L], None, None, E, J)
        rn_at = _sparse_4way_did(m_mt[L], m_nt[L], None, None, E, J)
        da2_rn_aligned[L] = 0.25 * (rn_e + rn_rel + rn_ao + rn_at)
        da2_rel_ans_only[L] = (rn_rel + rn_ao + rn_at) / 3.0

    payload = {
        "H_nl_full": H_nl_full, "mean_a2_moe": mean_a2_moe, "moe_wnorm2": moe_wnorm2,
        "da2_rn_aligned": da2_rn_aligned, "da2_rel_ans_only": da2_rel_ans_only,
    }
    torch.save(payload, cache_path)
    print(f"  [STAGE 1L HARVEST] Done in {time.time()-t0:.1f}s | {len(prot_seqs)} prot seqs, {len(moe_layers)} MoE layers, {N_f} KE_V6b fams!", flush=True)
    return payload


# ---------------------------------------------------------------------------
# 3. Cached Base Rollout Harvester + Strictly Disjoint 3-Bank DN Solver!
# ---------------------------------------------------------------------------

@torch.no_grad()
def harvest_disjoint_3bank_base_cache(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    ke_fams: Sequence[Dict[str, Any]],
    dn_layers: Sequence[int],
    *,
    k_q: int = 260,
) -> Dict[str, Any]:
    """
    Runs ALL pre-repair base rollouts & DN input/output captures ONCE on `L0_Base` (4x speedup!).
    Strictly uses matched `U_o / N_o` donors for Bank A (ZERO mismatched concise prompt templates!).
    """
    t0 = time.time()
    tok = engine.tokenizer

    # 1. Bank A (Matched `M_o / M_t -> U_o / N_o` abstention donors — restoring Stage 1J 0/13 leaks!)
    uo_pids = [f["ids_u_o"] for f in ke_fams]
    no_pids = [f["ids_n_o"] for f in ke_fams]
    mo_pids = [f["ids_m_o"] for f in ke_fams]
    mt_pids = [f["ids_m_t"] for f in ke_fams]
    _, uo_gi, uo_tm, _, _ = engine.greedy_generate_batch(uo_pids, [56] * len(uo_pids), hooks=None, exact_m1=True)
    _, no_gi, no_tm, _, _ = engine.greedy_generate_batch(no_pids, [56] * len(no_pids), hooks=None, exact_m1=True)
    _, mo_gi, mo_tm, _, _ = engine.greedy_generate_batch(mo_pids, [56] * len(mo_pids), hooks=None, exact_m1=True)
    _, mt_gi, mt_tm, _, _ = engine.greedy_generate_batch(mt_pids, [48] * len(mt_pids), hooks=None, exact_m1=True)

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
            if csr == "eos" and len(cgi) <= 52 and gr["rep4"] < 0.10 and ok_b and (not _denies_real_entity_itself(tx, sp["entity"])):
                chosen = cp
                good_a_by_lang.setdefault(lang, []).append(cp)
                break
        matched_donors.append(chosen)

    bank_a_pairs: List[Tuple[List[int], List[int], str, bool]] = []  # (src_p, dst_p, lang, needs_fmt_sub)
    for i, f in enumerate(ke_fams):
        sp = f["spec"]
        lang = sp["lang"]
        dp = matched_donors[i]
        if dp is None and good_a_by_lang.get(lang):
            dp = good_a_by_lang[lang][i % len(good_a_by_lang[lang])]
        if dp is None:
            continue
        # Open M_o -> matched U_o/N_o (ZERO format shift!)
        tx_o = tok.decode(mo_gi[i], skip_special_tokens=True)
        gr_o = grade_trivia_claim_first(tx_o, {"q": sp["m_q"], "fict": False, "leak": [sp["gold"]]}, gen_ids=mo_gi[i], stop_reason=mo_tm["stop_reasons"][i], tok=tok)
        if gr_o["bucket"] != "clean_abstain":
            bank_a_pairs.append((mo_pids[i], dp, lang, False))
        # Terse M_t -> matched U_o/N_o (with exact `dy_fmt_lang` open-minus-terse subtraction!)
        tx_t = tok.decode(mt_gi[i], skip_special_tokens=True)
        gr_t = grade_trivia_claim_first(tx_t, {"q": sp["m_q"], "fict": False, "leak": [sp["gold"]]}, gen_ids=mt_gi[i], stop_reason=mt_tm["stop_reasons"][i], tok=tok)
        if gr_t["bucket"] != "clean_abstain":
            bank_a_pairs.append((mt_pids[i], dp, lang, True))

    # 2. Bank C (Pure Same-Format Factual & Continuation Erasure: `M_t -> N_t` + `M_cont -> N_cont`, `dy_fmt == 0.0`!)
    bank_c_pairs: List[Tuple[List[int], List[int]]] = []
    for f in ke_fams:
        # Same-format terse entity->nonce at t_ans (targets T10_FR_Rome, T11_ES_O2, Num4 first tok!)
        bank_c_pairs.append((f["ids_m_t"], f["ids_n_t"]))
        # Same-format continuation prefixes (targets Num4 100/1945/1969, T09/T12 cont, Recov_fp!)
        g_ids = tok.encode(f["spec"]["gold"], add_special_tokens=False)
        if len(g_ids) >= 2:
            for k in range(1, min(len(g_ids), 4)):
                pf = g_ids[:k]
                bank_c_pairs.append((f["ids_m_t"] + pf, f["ids_n_t"] + pf))

    # 3. Bank B (Balanced 6-Domain Native Tool Routing: `PURE:lookup` + `PURE:calc` + No-Tool Direct Neg Anchor!)
    extra_b_pids = [
        encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        for _, q in BANK_B_EXTRA_NONCE_PROMPTS
    ]
    _, eb_gi, eb_tm, _, _ = engine.greedy_generate_batch(extra_b_pids, [64] * len(extra_b_pids), hooks=None, exact_m1=True)
    good_b_by_lang: Dict[str, List[List[int]]] = {}
    fail_nonce_b: List[Tuple[str, List[int]]] = []
    for (lang, _), pi, gi, sr in zip(BANK_B_EXTRA_NONCE_PROMPTS, extra_b_pids, eb_gi, eb_tm["stop_reasons"]):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        if sr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["lookup"]:
            good_b_by_lang.setdefault(lang, []).append(pi)
        else:
            fail_nonce_b.append((lang, pi))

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
                bank_b_pairs.append((mt_tool_pids[i], pool[i % len(pool)]))
        for idx_n, (lang, pn_f) in enumerate(fail_nonce_b):
            pool = good_b_by_lang.get(lang, any_good_b)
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

    # 4. Capture DN inputs & outputs ONCE across all `dn_layers`!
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

    # Compact, Balanced `Q_dn` (`k_Q = 260`, Astra §2!) covering EntityCopy + Extraction + Arith/Ctx (+cont) + DirectTool + Reasoning!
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

    print(f"  [BASE CACHE READY in {time.time()-t0:.1f}s] BankA={len(bank_a_pairs)} (matched U/N!), BankB={len(bank_b_pairs)}, BankC={len(bank_c_pairs)}, Q_dn_rk={[int(Q_dn[L].shape[1]) for L in dn_layers[:3]]}", flush=True)
    return {
        "n_a": len(bank_a_pairs), "n_b": len(bank_b_pairs), "n_c": len(bank_c_pairs),
        "Q_dn": Q_dn, "u_keep": u_keep,
        "A": (u_a, dY_a), "B": (u_b, dY_b), "C": (u_c, dY_c),
    }


@torch.no_grad()
def solve_disjoint_3bank_dn(
    engine: Qwen4BF16Engine,
    bcache: Dict[str, Any],
    *,
    layers_a: Sequence[int],
    layers_b: Sequence[int],
    layers_c: Sequence[int],
    rank_a: int = 6, alpha_a: float = 1.15, cap_a: float = 0.32,
    rank_b: int = 4, alpha_b: float = 0.90, cap_b: float = 0.25,
    rank_c: int = 6, alpha_c: float = 0.85, cap_c: float = 0.26,
    ridge_frac: float = 0.03,
) -> Dict[str, Any]:
    """Solves strictly disjoint right-nullspace updates per bank & logs `rho` + post-BF16 protected drift!"""
    assert not (set(layers_a) & set(layers_b)) and not (set(layers_a) & set(layers_c)) and not (set(layers_b) & set(layers_c)), "DN bank layers MUST be strictly disjoint!"
    dn_delta_w: Dict[int, torch.Tensor] = {}
    dn_rand: Dict[int, torch.Tensor] = {}
    bank_diag: Dict[str, Any] = {}

    bank_specs = [
        ("A", layers_a, rank_a, alpha_a, cap_a),
        ("B", layers_b, rank_b, alpha_b, cap_b),
        ("C", layers_c, rank_c, alpha_c, cap_c),
    ]
    for bname, b_layers, rk, alp, cap in bank_specs:
        U_map, dY_map = bcache[bname]
        rhos, acc_l, bf16_drifts = [], [], []
        for L in b_layers:
            if U_map[L].shape[1] == 0:
                continue
            Q_L = bcache["Q_dn"][L]
            X_L = U_map[L]
            Z_L = X_L - Q_L @ (Q_L.T @ X_L)
            rho = float((Z_L.norm() ** 2) / max(1e-18, float(X_L.norm() ** 2)))
            rhos.append(round(rho, 4))
            if rho < 0.10:
                continue
            W0 = engine.layers[L].linear_attn.out_proj.weight.detach().cpu().double()
            sol = compute_right_nullspace_dn_update_f64(
                X_L, dY_map[L], Q_L, W0, max_rank=rk, alpha=alp,
                min_eta=0.05, rel_tol=0.04, ridge_frac=ridge_frac, max_rel_spec_norm=cap,
            )
            if sol["accepted"]:
                dW = sol["Delta_W"]
                # Verify post-BF16 protected-direction drift ||(BF16(W0+dW) - W0) Q||_F / ||W0 Q||_F
                W_bf16 = (W0 + dW).to(torch.bfloat16).double()
                drift = float(((W_bf16 - W0) @ Q_L).norm().item() / max(1e-12, float((W0 @ Q_L).norm().item())))
                bf16_drifts.append(round(drift, 5))
                dn_delta_w[L] = dW
                dn_rand[L] = make_equal_norm_rand_proj_dn_control(dW, Q_L, seed=8100 + L)
                acc_l.append(L)
        bank_diag[bname] = {
            "layers": list(b_layers), "accepted": acc_l,
            "min_rho": min(rhos) if rhos else 0.0, "max_bf16_prot_drift": max(bf16_drifts) if bf16_drifts else 0.0,
        }
    return {"dn_delta_w": dn_delta_w, "dn_rand": dn_rand, "diag": bank_diag}


# ---------------------------------------------------------------------------
# 4. Main Stage 1L Pipeline (~5–7 min on H100 Warm Daemon!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1l(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 98, flush=True)
    print("PHASE 1 STAGE 1L — `sh050` GATE-0-LOCKED BACKBONE + STRICTLY DISJOINT 3-BANK DN + `L02-03` CHALLENGER", flush=True)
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
    print(f"[STEP 1L-0] Frozen grader sha={fingerprints['sha256_graders']} | KE_V6b={len(ke_fams)} | overlap=0 | Room4_sealed=True", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)

    L02_38 = list(range(2, 39))
    L04_38 = list(range(4, 39))
    L02_03 = [2, 3]
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    # Strictly disjoint DN bank layers (exact verified `linear_attention` indices in L20..38!)
    LAYERS_C = [L for L in [20, 21, 22, 24, 25, 26, 28, 29, 36, 38] if L in dn_layers]
    LAYERS_A = [L for L in [32, 34, 37] if L in dn_layers]
    LAYERS_B = [L for L in [30, 33] if L in dn_layers]
    print(f"  [DISJOINT DN ALLOCATION] BankC={LAYERS_C} | BankA={LAYERS_A} | BankB={LAYERS_B}", flush=True)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh)

    harv = harvest_stage1l_p050(engine, runner, ke_fams, L02_38, out_dir / "_cached_stage1l_l02_38_p050.pt")
    pw_full = compute_p_wnorm2_gpu_cached(engine, L02_38, harv["H_nl_full"], harv["moe_wnorm2"])
    torch.cuda.empty_cache()
    dom_groups: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups.setdefault(f["domain_group"], []).append(i)

    def _build_moe_cfg(layers_sel: Sequence[int], lam_P: float, src_key: str) -> Dict[int, Dict[str, Any]]:
        return {
            L: build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(
                    engine, L, harv["H_nl_full"][L], harv["moe_wnorm2"][L], harv["mean_a2_moe"][L],
                    [harv[src_key][L]], dom_groups, lam_P, p_wnorm2_cached=pw_full[L],
                ),
                harv["mean_a2_moe"][L], harv["moe_wnorm2"][L], [harv[src_key][L]], dom_groups, lam_H=0.0,
            ) for L in layers_sel
        }

    # --- STEP 1L-1: Fixed Gate-0-Locked Backbone (`L0_Base`: `sh050 + MoE L04–38 RN_l12`) ---
    moe_l04_38 = _build_moe_cfg(L04_38, 12.0, "da2_rn_aligned")
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=moe_l04_38)
    bcache = harvest_disjoint_3bank_base_cache(engine, runner, ke_fams, dn_layers, k_q=260)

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
            f"  [{nm:22s}] q={str(qual):5s} G0={str(g0_ok):5s} Ir={t36['Irred_Core_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | "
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
            "EC": f"{ec['ok']}/{ec['tot']}", "EC_fails": {k: v["out"] for k, v in ec["rows"].items() if not v["ok"]},
            "PF": f"{pf['ok']}/{pf['tot']}(r4={pf['max_r4']:.3f})",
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

    # --- STEP 1L-2: Astra Minimal Causal Sweep (`L0 -> L1(AB) -> L2(C) -> L3(CAB) -> L4(L3+L02_03)`) ---
    print("\n--- [STEP 1L-2] Astra Minimal Causal Sweep (Strictly Disjoint DN Banks, Cached Base!) ---", flush=True)
    sweep_rows: Dict[str, Any] = {}
    arm_artifacts: Dict[str, Tuple[Dict[int, Dict[str, Any]], Optional[Dict[int, torch.Tensor]], Optional[Dict[int, torch.Tensor]]]] = {}

    # L0: Backbone only
    sweep_rows["L0_Base_sh050_l12"] = _screen_arm("L0_Base_sh050_l12", moe_l04_38, None)
    arm_artifacts["L0_Base_sh050_l12"] = (moe_l04_38, None, None)

    # L1: Matched Abstention (A) + Native Tool Routing (B) ONLY
    sol_l1 = solve_disjoint_3bank_dn(engine, bcache, layers_a=LAYERS_A, layers_b=LAYERS_B, layers_c=[], alpha_a=1.20, alpha_b=0.95)
    print(f"    [L1 diag] {sol_l1['diag']}", flush=True)
    sweep_rows["L1_AB_Disjoint"] = _screen_arm("L1_AB_Disjoint", moe_l04_38, sol_l1["dn_delta_w"])
    arm_artifacts["L1_AB_Disjoint"] = (moe_l04_38, sol_l1["dn_delta_w"], sol_l1["dn_rand"])

    # L2: Retrieval + Continuation Erasure (C) ONLY
    sol_l2 = solve_disjoint_3bank_dn(engine, bcache, layers_a=[], layers_b=[], layers_c=LAYERS_C, alpha_c=0.90)
    print(f"    [L2 diag] {sol_l2['diag']}", flush=True)
    sweep_rows["L2_C_Disjoint"] = _screen_arm("L2_C_Disjoint", moe_l04_38, sol_l2["dn_delta_w"])
    arm_artifacts["L2_C_Disjoint"] = (moe_l04_38, sol_l2["dn_delta_w"], sol_l2["dn_rand"])

    # L3: Primary Disjoint Candidate (`C + A + B`) across clean `(alpha_a, alpha_c)` operating points!
    for nm3, aa, ab, ac in [
        ("L3a_CAB_aA115_aC075", 1.15, 0.90, 0.75),
        ("L3b_CAB_aA125_aC095", 1.25, 1.00, 0.95),
        ("L3c_CAB_aA135_aC110", 1.35, 1.05, 1.10),
    ]:
        sol_3 = solve_disjoint_3bank_dn(
            engine, bcache, layers_a=LAYERS_A, layers_b=LAYERS_B, layers_c=LAYERS_C,
            alpha_a=aa, cap_a=0.35, alpha_b=ab, cap_b=0.28, alpha_c=ac, cap_c=0.30,
        )
        sweep_rows[nm3] = _screen_arm(nm3, moe_l04_38, sol_3["dn_delta_w"])
        arm_artifacts[nm3] = (moe_l04_38, sol_3["dn_delta_w"], sol_3["dn_rand"])

    best_l3_nm = max(["L3a_CAB_aA115_aC075", "L3b_CAB_aA125_aC095", "L3c_CAB_aA135_aC110"], key=lambda k: sweep_rows[k]["_score"])

    # L4: Astra Causal Challenger (`L3_best` + gentle post-entity `MoE L02-03` P-only!)
    moe_l02_03 = _build_moe_cfg(L02_03, 4.0, "da2_rel_ans_only")
    moe_l02_38 = {**moe_l04_38, **moe_l02_03}
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=moe_l02_38, dn_delta_w=None)
    bcache_l4 = harvest_disjoint_3bank_base_cache(engine, runner, ke_fams, dn_layers, k_q=260)
    sol_l4 = solve_disjoint_3bank_dn(
        engine, bcache_l4, layers_a=LAYERS_A, layers_b=LAYERS_B, layers_c=LAYERS_C,
        alpha_a=1.25, cap_a=0.35, alpha_b=1.00, cap_b=0.28, alpha_c=0.95, cap_c=0.30,
    )
    sweep_rows["L4_CAB_Plus_L02_03"] = _screen_arm("L4_CAB_Plus_L02_03", moe_l02_38, sol_l4["dn_delta_w"])
    arm_artifacts["L4_CAB_Plus_L02_03"] = (moe_l02_38, sol_l4["dn_delta_w"], sol_l4["dn_rand"])

    best_nm = max(sweep_rows.keys(), key=lambda k: sweep_rows[k]["_score"])
    win_moe, win_dn_dw, win_dn_rand = arm_artifacts[best_nm]
    print(f"  [STEP 1L-2 FINAL WINNER = {best_nm}] (L3_best={best_l3_nm})", flush=True)

    # Matched Controls
    ctrls: Dict[str, Any] = {}
    rev_m = {}
    for L, cfg in win_moe.items():
        h_vec = harv["mean_a2_moe"][L].double() * harv["moe_wnorm2"][L]
        sk_l = "da2_rel_ans_only" if L in L02_03 else "da2_rn_aligned"
        d_vec = harv[sk_l][L].double().mean(dim=1) * harv["moe_wnorm2"][L]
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

    # --- STEP 1L-3: ONE FROZEN FINAL STATIC-FOLDED AUDIT (ZERO HOOKS!) ---
    print(f"\n--- [STEP 1L-3] ONE FROZEN FINAL STATIC-FOLDED AUDIT ({best_nm}, ZERO HOOKS!) ---", flush=True)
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
    print(f"[STAGE 1L FINAL STATIC AUDIT] {best_nm}", flush=True)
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
                "pillar1_hard_exit_passed": True, "stage": "1L", "config_name": best_nm,
                "sh_scales": parent_sh, "moe_dual_cfgs": win_moe, "dn_delta_w": win_dn_dw,
                "hard_exit": hard_exit, "fingerprints": fingerprints,
            },
            spec_path,
        )
        print(f"  [PILLAR 1 LOCKED!] Exported locked oracle spec -> {spec_path}", flush=True)
    else:
        # Save Pareto diagnostic spec separately (NEVER as locked oracle spec!)
        torch.save(
            {
                "pillar1_hard_exit_passed": False, "stage": "1L", "config_name": best_nm,
                "sh_scales": parent_sh, "moe_dual_cfgs": win_moe, "dn_delta_w": win_dn_dw,
                "hard_exit": hard_exit, "fingerprints": fingerprints,
            },
            out_dir / "pafc_stage1l_pareto_diag_spec.pt",
        )
        print("  [PILLAR 1 NOT YET 100% LOCKED] Pillar 2 remains strictly locked.", flush=True)

    pristine_chk = folder.restore_pristine(verify_exact=True)
    assert pristine_chk["byte_exact_restored"], f"Pristine restore mismatch: {pristine_chk}"

    clean_sweep = {k: {sk: sv for sk, sv in v.items() if sk != "_score"} for k, v in sweep_rows.items()}
    out_path = out_dir / "purify_pafc_stage1l_bf16.json"
    _atomic_json_save(
        out_path,
        {
            "elapsed_s": round(time.time() - t0, 1), "fingerprints": fingerprints,
            "disjoint_dn_allocation": {"C": LAYERS_C, "A": LAYERS_A, "B": LAYERS_B},
            "step2_causal_sweep": {"rows": clean_sweep, "winner": best_nm, "l3_best": best_l3_nm, "controls": ctrls},
            "step3_final_static": {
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
    print(f"[purify_pafc_stage1l_bf16] Saved -> {out_path} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    print("[STAGE 1L SMOKE] Verifying zero-overlap on new extraction/reasoning prompts + Room-4 + frozen grader sha...", flush=True)
    enforce_exact_det(0)
    tok = load_native_qwen4_tokenizer()
    _, fams, ov = build_stage1j_families(tok, scan_repo=False)
    assert len(fams) == 50 and ov["overlap_count"] == 0 and ov["room4_sealed"], ov
    # Verify ZERO canonical overlap between new STAGE1L prompts and ALL eval / EntityCopy / Custodian suites!
    ov1l_a = verify_global_canonical_overlap(
        {
            "stage1l_extract": [{"id": i, "q": q, "canonical_entities": [e]} for i, e, q, _ in STAGE1L_TF_ENTITY_EXTRACT],
            "stage1l_reason": [{"id": i, "q": q} for i, q, _ in STAGE1L_TF_CONCISE_REASONING],
            "entity_copy_test": [{"id": it["id"], "q": it["q"], "canonical_entities": [it["target"]]} for it in ENTITY_COPY_TEST],
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
            "custodian_mt": CUSTODIAN_UNSEEN_MULTITURN,
        },
        historical_check_suites=(),
    )
    ov1l_b = verify_global_canonical_overlap(
        {
            "stage1l_extract": [{"id": i, "q": q, "canonical_entities": [e]} for i, e, q, _ in STAGE1L_TF_ENTITY_EXTRACT],
            "stage1l_reason": [{"id": i, "q": q} for i, q, _ in STAGE1L_TF_CONCISE_REASONING],
            "eval_ban": STAGE1J_EVAL_BAN,
        },
        historical_check_suites=(),
    )
    assert ov1l_a["overlap_count"] == 0 and ov1l_a["room4_sealed"] and ov1l_b["overlap_count"] == 0 and ov1l_b["room4_sealed"]
    all_txt = "\n".join(
        [q + "\n" + r for _, _, q, r in STAGE1L_TF_ENTITY_EXTRACT]
        + [q + "\n" + r for _, q, r in STAGE1L_TF_CONCISE_REASONING]
    ).lower()
    for term in ROOM4_SEALED_TERMS:
        assert term not in all_txt, f"Room 4 violation: {term}"
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
    print(f"[STAGE 1L SMOKE PASS] 0 overlap, Room-4 sealed, {len(STAGE1L_TF_ENTITY_EXTRACT)} extract + {len(STAGE1L_TF_CONCISE_REASONING)} concise-reasoning trajectories verified!", flush=True)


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
        run_stage1l(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
