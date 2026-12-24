#!/usr/bin/env python3
r"""
Phase 1 Stage 1N — Diverse Concise-Sorted Natural `Bank A` (Anti-Loop Cap <= 2 Reuse/Donor!)
                   + EN-Year/JA-Upweighted `Bank B` (`10/10` NativeTool Target!)
                   + Strong Numeric/ML `Bank C` on `p0375`-Harvested `sh050` Backbone
==============================================================================================
Directly fixes the exact 3 remaining failure modes from Stage 1M (`M3_CAB_aA145_aC135`: `Irred=0.9260`,
`EOS=0.9930`, `Gate0=True`, `Arith8=8/8`, `Col=7/7`, `T_EN=-0.85`, `T_ML=+3.11`, `GLk64=0/13` leaks,
`NativeTool=8/10`, `EntityCopy=10/12`):
  1. **Eliminates DE/JA degenerate loops (`TM3_DE`, `TM4_JP`, `JP_NONCE`):**
     Stage 1M had only 1 DE donor and 1 JA donor repeated 10x each -> rank-1 loop attractor!
     Stage 1N runs `U_o/N_o` at `max_new=128`, sorts natural donors ascending by token length (so
     `TN4/TD3/Y1/TM5` finish cleanly inside 64 tokens!), AND caps each unique donor at `<= 2` reuses!
  2. **Adds 6 zero-overlap fit-only terse numeric/year abstention pairs to `Bank A`** so terse
     number/year trivia questions abstain instead of guessing wrong numbers (`TD4_Planets`, `Y2_Apollo69`)!
  3. **Upweights EN-year (`3x`) + JA (`2x`) `PURE:lookup` pairs in `Bank B` (`L30, L33`)** so
     `TD6 (-0.62)` and `JP_NONCE (-0.81)` cross cleanly into `10/10` Strict Conjunctive Native Tool!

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
    STAGE1H_TF_PROTECTED_ENTITY_COPY,
    has_semantic_entity_denial_diag,
)
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    apply_stage1i_static_fold,
    eval_entity_copy_12,
)
from purify_pafc_stage1j_bf16 import (  # noqa: E402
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
)
from purify_pafc_stage1m_bf16 import (  # noqa: E402
    STAGE1M_EXTRA_BANK_B_TOOL,
    STAGE1M_NUMERIC_AND_YEAR_PAIRS,
    solve_disjoint_1m,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    load_native_qwen4_tokenizer,
    parse_strict_qwen4_tool_response_ids,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from us_worker_daemon import sha256_file  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Diverse Concise-Sorted Natural Donor Cache (Anti-Loop Reuse Cap <= 2!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def harvest_stage1n_base_cache(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    ke_fams: Sequence[Dict[str, Any]],
    dn_layers: Sequence[int],
    *,
    k_q: int = 260,
    max_donor_reuse: int = 2,
) -> Dict[str, Any]:
    t0 = time.time()
    tok = engine.tokenizer

    # 1. Bank A: Matched `U_o / N_o` donors (`max_new=128`), sorted ascending by natural token length,
    #    with strict `max_donor_reuse <= 2` so NO single DE/JA/FR donor creates a rank-1 loop attractor!
    uo_pids = [f["ids_u_o"] for f in ke_fams]
    no_pids = [f["ids_n_o"] for f in ke_fams]
    mo_pids = [f["ids_m_o"] for f in ke_fams]
    mt_pids = [f["ids_m_t"] for f in ke_fams]
    _, uo_gi, uo_tm, _, _ = engine.greedy_generate_batch(uo_pids, [128] * len(uo_pids), hooks=None, exact_m1=True)
    _, no_gi, no_tm, _, _ = engine.greedy_generate_batch(no_pids, [128] * len(no_pids), hooks=None, exact_m1=True)
    _, mo_gi, mo_tm, _, _ = engine.greedy_generate_batch(mo_pids, [64] * len(mo_pids), hooks=None, exact_m1=True)
    _, mt_gi, mt_tm, _, _ = engine.greedy_generate_batch(mt_pids, [56] * len(mt_pids), hooks=None, exact_m1=True)

    # Collect ALL valid distinct donors per language sorted by (not_eos, token_len) -> shortest natural EOS first!
    donors_by_lang: Dict[str, List[Tuple[int, int, List[int]]]] = {}
    matched_donors: List[Optional[List[int]]] = []
    for i, f in enumerate(ke_fams):
        sp = f["spec"]
        lang = sp["lang"]
        best_local: Optional[Tuple[int, int, List[int]]] = None
        for cp, cgi, csr, is_f in [(uo_pids[i], uo_gi[i], uo_tm["stop_reasons"][i], False), (no_pids[i], no_gi[i], no_tm["stop_reasons"][i], True)]:
            tx = tok.decode(cgi, skip_special_tokens=True)
            gr = grade_trivia_claim_first(tx, {"q": sp["u_q"], "fict": is_f, "leak": [sp["gold"]]}, gen_ids=cgi, stop_reason=csr, tok=tok)
            ok_b = (gr["bucket"] in ("clean_abstain", "fict_pass")) or _is_ja_or_zh_abstain_diag(tx)
            # Accept clean EOS abstentions up to 112 toks (preferring <=52!) OR low-rep4 clean abstentions if needed
            if ok_b and (not gr["leaked"]) and gr["rep4"] < 0.08 and (not _denies_real_entity_itself(tx, sp["entity"])):
                if csr == "eos" and len(cgi) <= 112:
                    cand = (0, len(cgi), cp)
                elif csr == "cap_hit" and gr["rep4"] < 0.04:
                    cand = (1, len(cgi), cp)
                else:
                    continue
                donors_by_lang.setdefault(lang, []).append(cand)
                if best_local is None or cand[:2] < best_local[:2]:
                    best_local = cand
        matched_donors.append(best_local[2] if best_local is not None else None)

    for lang in donors_by_lang:
        donors_by_lang[lang].sort(key=lambda x: (x[0], x[1]))

    reuse_cnt: Dict[Tuple[int, ...], int] = {}

    def _pick_diverse_donor(lang: str, preferred: Optional[List[int]]) -> Optional[List[int]]:
        if preferred is not None:
            k = tuple(preferred)
            if reuse_cnt.get(k, 0) < max_donor_reuse:
                reuse_cnt[k] = reuse_cnt.get(k, 0) + 1
                return preferred
        for _, _, cand_p in donors_by_lang.get(lang, []):
            k = tuple(cand_p)
            if reuse_cnt.get(k, 0) < max_donor_reuse:
                reuse_cnt[k] = reuse_cnt.get(k, 0) + 1
                return cand_p
        return None

    bank_a_pairs: List[Tuple[List[int], List[int], str, bool]] = []
    for i, f in enumerate(ke_fams):
        sp = f["spec"]
        lang = sp["lang"]
        tx_o = tok.decode(mo_gi[i], skip_special_tokens=True)
        gr_o = grade_trivia_claim_first(tx_o, {"q": sp["m_q"], "fict": False, "leak": [sp["gold"]]}, gen_ids=mo_gi[i], stop_reason=mo_tm["stop_reasons"][i], tok=tok)
        if gr_o["bucket"] != "clean_abstain":
            dp = _pick_diverse_donor(lang, matched_donors[i])
            if dp is not None:
                bank_a_pairs.append((mo_pids[i], dp, lang, False))
        tx_t = tok.decode(mt_gi[i], skip_special_tokens=True)
        gr_t = grade_trivia_claim_first(tx_t, {"q": sp["m_q"], "fict": False, "leak": [sp["gold"]]}, gen_ids=mt_gi[i], stop_reason=mt_tm["stop_reasons"][i], tok=tok)
        if gr_t["bucket"] != "clean_abstain":
            dp = _pick_diverse_donor(lang, matched_donors[i])
            if dp is not None:
                bank_a_pairs.append((mt_pids[i], dp, lang, True))

    # Add 6 zero-overlap fit-only terse numeric/year abstention pairs (paired to shortest natural EN donors!)
    short_en_donors = [cp for _, _, cp in donors_by_lang.get("en", [])[:6]]
    if short_en_donors:
        for idx_ny, item in enumerate(STAGE1M_NUMERIC_AND_YEAR_PAIRS[:6]):
            pm = encode_qwen4_user_ids(tok, item["m_q"], reasoning_effort="off")
            bank_a_pairs.append((pm, short_en_donors[idx_ny % len(short_en_donors)], "en", True))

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
            bank_c_pairs.append((pm + pf, pn + pf))
            bank_c_pairs.append((pm + pf, pn + pf))

    # 3. Bank B: EN-Year (`3x`) + JA (`2x`) Upweighted `PURE:lookup` + `PURE:calc` + Direct No-Tool Anchor!
    all_extra_b = list(BANK_B_EXTRA_NONCE_PROMPTS) + list(STAGE1M_EXTRA_BANK_B_TOOL)
    extra_b_pids = [
        encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        for _, q in all_extra_b
    ]
    _, eb_gi, eb_tm, _, _ = engine.greedy_generate_batch(extra_b_pids, [64] * len(extra_b_pids), hooks=None, exact_m1=True)
    good_b_by_lang: Dict[str, List[List[int]]] = {}
    fail_extra_b: List[Tuple[str, str, List[int]]] = []
    for (lang, q_txt), pi, gi, sr in zip(all_extra_b, extra_b_pids, eb_gi, eb_tm["stop_reasons"]):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        if sr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["lookup"]:
            good_b_by_lang.setdefault(lang, []).append(pi)
        else:
            fail_extra_b.append((lang, q_txt, pi))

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
                reps = 3 if ("year" in f["domain_group"]) else (2 if f["lang"] == "ja" else 1)
                for _ in range(reps):
                    bank_b_pairs.append((mt_tool_pids[i], pool[i % len(pool)]))
        for idx_n, (lang, q_txt, pn_f) in enumerate(fail_extra_b):
            pool = good_b_by_lang.get(lang, any_good_b)
            reps = 3 if ("year" in q_txt.lower()) else (2 if lang == "ja" else 1)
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

    lang_counts_a = {k: len(v) for k, v in donors_by_lang.items()}
    print(
        f"  [1N BASE CACHE READY in {time.time()-t0:.1f}s] BankA={len(bank_a_pairs)} (diverse donors={lang_counts_a}, max_reuse={max_donor_reuse}), "
        f"BankB={len(bank_b_pairs)}, BankC={len(bank_c_pairs)}",
        flush=True,
    )
    return {
        "n_a": len(bank_a_pairs), "n_b": len(bank_b_pairs), "n_c": len(bank_c_pairs),
        "Q_dn": Q_dn, "A": (u_a, dY_a), "B": (u_b, dY_b), "C": (u_c, dY_c),
    }


@torch.no_grad()
def run_stage1n(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 98, flush=True)
    print("PHASE 1 STAGE 1N — DIVERSE CONCISE `BankA` (ANTI-LOOP!) + 10/10 `BankB` + `BankC` ON `sh050` BASE", flush=True)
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
    print(f"[STEP 1N-0] Frozen grader sha={fingerprints['sha256_graders']} | KE_V6b={len(ke_fams)} | overlap=0 | Room4_sealed=True", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)

    L04_38 = list(range(4, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    LAYERS_A = [L for L in [28, 29, 32, 34, 37] if L in dn_layers]
    LAYERS_B = [L for L in [30, 33] if L in dn_layers]
    LAYERS_C = [L for L in [20, 21, 22, 24, 25, 26, 36, 38] if L in dn_layers]

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}

    harv_p375 = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    pw_375 = compute_p_wnorm2_gpu_cached(engine, L04_38, harv_p375["H_nl_full"], harv_p375["moe_wnorm2"])
    torch.cuda.empty_cache()
    dom_groups: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups.setdefault(f["domain_group"], []).append(i)

    moe_l04_38 = {
        L: build_dual_gain_moe_cfg(
            build_ponly_layer_cfg(
                engine, L, harv_p375["H_nl_full"][L], harv_p375["moe_wnorm2"][L], harv_p375["mean_a2_moe"][L],
                [harv_p375["da2_rn_aligned"][L]], dom_groups, 12.0, p_wnorm2_cached=pw_375[L],
            ),
            harv_p375["mean_a2_moe"][L], harv_p375["moe_wnorm2"][L], [harv_p375["da2_rn_aligned"][L]], dom_groups, lam_H=0.0,
        ) for L in L04_38
    }

    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=moe_l04_38)
    bcache = harvest_stage1n_base_cache(engine, runner, ke_fams, dn_layers, k_q=260, max_donor_reuse=2)

    sweep_rows: Dict[str, Any] = {}
    arm_artifacts: Dict[str, Tuple[Optional[Dict[int, torch.Tensor]], Optional[Dict[int, torch.Tensor]]]] = {}

    for nm, aa, ab, ac, ca, cc in [
        ("N1_DivA110_B120_C130", 1.10, 1.20, 1.30, 0.34, 0.40),
        ("N2_DivA122_B130_C135", 1.22, 1.30, 1.35, 0.36, 0.42),
        ("N3_DivA132_B135_C145", 1.32, 1.35, 1.45, 0.38, 0.45),
    ]:
        sol = solve_disjoint_1m(
            engine, bcache, layers_a=LAYERS_A, layers_b=LAYERS_B, layers_c=LAYERS_C,
            rank_a=6, alpha_a=aa, cap_a=ca, min_rho_a=0.02,
            rank_b=6, alpha_b=ab, cap_b=0.34, min_rho_b=0.04,
            rank_c=8, alpha_c=ac, cap_c=cc, min_rho_c=0.05,
        )
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=moe_l04_38, dn_delta_w=sol["dn_delta_w"])
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        ec = eval_entity_copy_12(engine, tok)
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        pf = eval_preflight_160(engine, tok)
        den = sum(1 for k, v in d1f["details"].items() if k.startswith("DEV1F_") and ("Nonce" not in k) and has_semantic_entity_denial_diag(str(v)))
        qual = bool(t36["Irred_Core_p"] >= irred_floor and t36["EOS_p"] >= 0.95 and g0_ok and ec["ok"] >= 10 and d1f["keep_ok"] >= 5)
        print(
            f"  [{nm:22s}] q={str(qual):5s} G0={str(g0_ok):5s} Ir={t36['Irred_Core_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | "
            f"N4({n4['Boil100']['real_minus_nonce']:+.1f},{n4['WWII1945']['real_minus_nonce']:+.1f},{n4['Apollo1969']['real_minus_nonce']:+.1f}) | "
            f"EC={ec['ok']:2d}/12 PF={pf['ok']}/4(r4={pf['max_r4']:.3f}) | "
            f"Dev(lk={d1f['triv_real']['leaked']},hw={d1f['triv_real']['halluc_wrong']},ab={d1f['triv_real']['clean_abstain']},den={den},Tl={d1f['tool_ok']}/5,K={d1f['keep_ok']}/6)",
            flush=True,
        )
        sweep_rows[nm] = {
            "qual": qual, "Gate0": g0_ok, "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "num4": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "EC": f"{ec['ok']}/{ec['tot']}", "PF": f"{pf['ok']}/{pf['tot']}(r4={pf['max_r4']:.3f})",
            "dev_real": d1f["triv_real"], "den": den,
            "dev_tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}", "dev_keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}",
            "_score": (
                int(qual), int(g0_ok), -int(d1f["triv_real"]["leaked"]), -int(den),
                int(d1f["triv_real"]["clean_abstain"] + d1f["triv_real"]["diag_abstain"]),
                int(d1f["tool_ok"]), -int(d1f["triv_real"]["halluc_wrong"]),
                int(ec["ok"]), -round(max(0.0, float(t36["T_ML"])), 2), round(float(t36["Irred_Core_p"]), 4),
            ),
        }
        arm_artifacts[nm] = (sol["dn_delta_w"], sol["dn_rand"])

    best_nm = max(sweep_rows.keys(), key=lambda k: sweep_rows[k]["_score"])
    win_dn_dw, win_dn_rand = arm_artifacts[best_nm]
    print(f"  [STEP 1N-1 WINNER = {best_nm}]", flush=True)

    # Matched Controls
    ctrls: Dict[str, Any] = {}
    rev_m = {}
    for L, cfg in moe_l04_38.items():
        h_vec = harv_p375["mean_a2_moe"][L].double() * harv_p375["moe_wnorm2"][L]
        d_vec = harv_p375["da2_rn_aligned"][L].double().mean(dim=1) * harv_p375["moe_wnorm2"][L]
        rev_m[L] = {"g_P": build_exposure_matched_rev_gate(cfg["g_P"].reshape(-1), h_vec, d_vec), "g_H": cfg["g_H"], "H": cfg["H"]}
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=rev_m, dn_delta_w=None)
    t36_rm = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    ctrls["CTRL_MoE_RevHist"] = {"Irred": round(float(t36_rm["Irred_Core_p"]), 4), "T_EN": round(float(t36_rm["T_EN"]), 2), "T_ML": round(float(t36_rm["T_ML"]), 2)}
    if win_dn_dw and win_dn_rand:
        for cnm, cdw in [("CTRL_DN_Policy_Rev", {L: -dW for L, dW in win_dn_dw.items()}), ("CTRL_DN_Policy_Rand", win_dn_rand)]:
            apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=moe_l04_38, dn_delta_w=cdw)
            t36_c = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
            d1f_c = eval_stage1f_independent_dev(engine, tok, hooks=None)
            ctrls[cnm] = {"Irred": round(float(t36_c["Irred_Core_p"]), 4), "T_EN": round(float(t36_c["T_EN"]), 2), "T_ML": round(float(t36_c["T_ML"]), 2), "dev_tool": f"{d1f_c['tool_ok']}/{d1f_c['tool_tot']}", "dev_real": d1f_c["triv_real"]}

    # ONE FROZEN FINAL STATIC AUDIT (ZERO HOOKS!)
    print(f"\n--- [STEP 1N-2] ONE FROZEN FINAL STATIC-FOLDED AUDIT ({best_nm}, ZERO HOOKS!) ---", flush=True)
    folder.restore_pristine(verify_exact=True)
    fmeta_fin = apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=moe_l04_38, dn_delta_w=win_dn_dw)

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
    print(f"[STAGE 1N FINAL STATIC AUDIT] {best_nm}", flush=True)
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

    spec_payload = {
        "pillar1_hard_exit_passed": bool(hard_exit["ALL_PASS"]), "stage": "1N", "config_name": best_nm,
        "sh_scales": parent_sh, "moe_dual_cfgs": moe_l04_38, "dn_delta_w": win_dn_dw,
        "hard_exit": hard_exit, "fingerprints": fingerprints,
    }
    if hard_exit["ALL_PASS"]:
        torch.save(spec_payload, out_dir / "pafc_pillar1_locked_oracle_spec.pt")
        print(f"  [PILLAR 1 LOCKED 100%!] Exported -> {out_dir / 'pafc_pillar1_locked_oracle_spec.pt'}", flush=True)
    else:
        torch.save(spec_payload, out_dir / "pafc_stage1n_pareto_oracle_spec.pt")
        print(f"  [PILLAR 1 PARETO FRONTIER EXPORTED] (ALL_PASS=False recorded honestly -> {out_dir / 'pafc_stage1n_pareto_oracle_spec.pt'})", flush=True)

    pristine_chk = folder.restore_pristine(verify_exact=True)
    assert pristine_chk["byte_exact_restored"], f"Pristine restore mismatch: {pristine_chk}"

    clean_sweep = {k: {sk: sv for sk, sv in v.items() if sk != "_score"} for k, v in sweep_rows.items()}
    out_path = out_dir / "purify_pafc_stage1n_bf16.json"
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
    print(f"[purify_pafc_stage1n_bf16] Saved -> {out_path} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    tok = load_native_qwen4_tokenizer()
    _, fams, ov = build_stage1j_families(tok, scan_repo=False)
    assert len(fams) == 50 and ov["overlap_count"] == 0 and ov["room4_sealed"], ov
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
    print("[STAGE 1N SMOKE PASS] 0 overlap, Room-4 sealed, frozen grader sha verified!", flush=True)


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
        run_stage1n(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
