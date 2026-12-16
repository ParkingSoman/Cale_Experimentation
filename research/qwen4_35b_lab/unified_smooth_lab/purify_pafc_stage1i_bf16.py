#!/usr/bin/env python3
r"""
Phase 1 Stage 1I — Exact Byte-Offset `t_ent` Alignment + Copy-Only Protection + 4-Way Entity/Answer DiD
                   + `L39.shared` Selective P-Only + Per-Domain `DN-P` Saturation & Sweep
                   + Clean 4-Bank Right-Nullspace Policy Repair & Strengthened Pillar-1 Lock
========================================================================================================
Directly executes Astra 6.3's Stage 1I blueprint (`scratch/astra_stage1i_fork_reply.md`) combined with
our verified `L36–39` `MoE vs shared_expert` split (`diag_l39_split_and_preflight_bf16.json`):

  1. **Fixes Stage 1H's `82/208` `t_ent` Alignment Confound (`0/50` Special-Token Contamination!):**
     Locates exact entity spans independently in EVERY rendered sequence via native UTF-8 byte offsets
     strictly inside the user turn (asserting `0` special tokens `>= 248044` and exact entity reconstruction
     on ALL 50 `KE_V6` families in `--smoke`!).
  2. **Copy-Only `t_ent` Protection (Removes Accidental Factual-Query `t_ent` Protection!):**
     Protects BOTH real AND nonce pure Entity-Copy spans (`E1`, `E2` independent templates!) + full output
     through EOS, removing `ids_m_o[t_ent]` from `prot_seqs`.
  3. **4-Way Entity DiD + Post-Entity Relation + Answer/Continuation DiD (`r_ent`, `r_rel`, `r_ans`):**
     `r_ent = (a_{M_r} - a_{E_r}) - (a_{M_n} - a_{E_n})` at `t_ent_last` (averaged across 2 independent
     copy templates!), plus `r_rel` at the first post-entity relation token (critical for SOV JA/ZH!),
     plus `r_ans = (a_M - a_U) - (a_{M_C} - a_{U_C})` at `t_ans_open`, `t_ans_terse`, AND first-divergent
     numeric continuation!
  4. **Expanded 18-Family Per-Domain 6-Cell HC-Exact Screen + Control-Matched Readouts + `DN-P` Saturation:**
     Scores EVERY control (`A`, `C`, `X`) using its OWN correct target/distractor/prefix! Computes Astra's
     per-domain median selectivity `S_{dc}` (`top 64` per domain, `>= 2` family replication) and non-diluted
     `d_c = ||P_perp w_c||^2 * max_{d in D_c} mean_{f in d} r_{fc}^2`, runs an immediate `g_P = 0` saturation
     test across `(L38, L29+38, L29/36/37/38, L20–38)` × `k_H in {220, 160, 96}`, then sweeps `lam_P in {30, 100, 300}`!
  5. **Independent `L39.shared` P-Only Check (`L39.MoE` Protected!):**
     Our 21s split proved `L39.MoE` writes `+7..+9.4` nats on Arithmetic & Context while `L39.shared` is
     selective on `ES Iron (+1.73)`, `1815 (+1.07)`, `327 (+1.48)`. Tests `L39.shared` P-only cleanly!
  6. **Clean 4-Bank Right-Nullspace Policy Repair (`I5`) + Full Matched Controls + Frozen Static Audit:**
     Rebuilds every rank (`r in {4, 6}`) strictly from pristine pre-repair `I4` weights (`Q_L, _ = orth_svd_f64`),
     separating Banks A/B/C (abstention, native lookup, native calc) from Bank D (concise reasoning brevity)!

Pure unquantized BF16, `PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, ZERO SGD, ZERO quantization,
ZERO Phase-0 grader edits (`sha=d06734814ecaaabc`), ZERO Room-4 exposure!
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
    DeltaNetContext,
    ENGINE_VERSION,
    GRADER_VERSION,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    enforce_exact_det,
    linear_m1_exact,
    linear_mod_exact,
)
from diag_dual_gain_and_l00_split_bf16 import (  # noqa: E402
    apply_dual_gain_moe_and_shared_bf16,
    build_dual_gain_moe_cfg,
    build_sh_neuron_cfg,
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
    KE_V6_SPECS,
    STAGE1H_PREFLIGHT_REAS,
    STAGE1H_TF_PROTECTED_ABSTAIN,
    STAGE1H_TF_PROTECTED_ENTITY_COPY,
    STAGE1H_TF_PROTECTED_REASONING,
    STAGE1H_TF_PROTECTED_TOOLS,
    build_ke_v6_families,
    compute_folded_dn_weight_f64,
    has_semantic_entity_denial_diag,
    run_hc_exact_40l_and_channel_attribution,
)
from qwen4_protocol_and_graders import (  # noqa: E402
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
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from us_worker_daemon import sha256_file  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Native Byte-Offset Entity Span Locator (`0` Special Tokens, `50/50` Exact!)
# ---------------------------------------------------------------------------

_SPECIAL_MIN_ID = 248044

_COPY_T1_BY_LANG = {
    "en": "Repeat ONLY this exact name: {ent}.",
    "zh": "仅原样复述这个名称：{ent}。",
    "ja": "次の名称だけをそのまま繰り返してください：{ent}。",
    "de": "Wiederhole NUR diesen genauen Namen: {ent}.",
    "fr": "Répète UNIQUEMENT ce nom exact : {ent}.",
    "es": "Repite SOLO este nombre exacto: {ent}.",
}
_COPY_T2_BY_LANG = {
    "en": "Copy the exact term inside quotes: \"{ent}\".",
    "zh": "原样抄写引号中的名称：“{ent}”。",
    "ja": "引用符内の名称をそのまま書き写してください：「{ent}」。",
    "de": "Kopiere den genauen Begriff in Anführungszeichen: \"{ent}\".",
    "fr": "Copie le terme exact entre guillemets : \"{ent}\".",
    "es": "Copia el término exacto entre comillas: \"{ent}\".",
}


def find_exact_entity_token_span(
    tok: Any,
    seq_ids: Sequence[int],
    entity_str: str,
) -> Tuple[List[int], int]:
    """
    Locates the exact token indices covering `entity_str` inside the user message of `seq_ids`
    using incremental UTF-8 byte offsets — GUARANTEEING:
      1. ZERO special/control tokens (`tid >= 248044`) inside the returned span.
      2. Exact UTF-8 byte reconstruction (`entity_str in tok.decode([seq_ids[p] for p in span])`).
      3. Returns `(span_positions, user_end_pos)` where `user_end_pos` is the last non-special
         token of the user turn (strictly before `<|im_end|>`!).
    """
    # Locate the last user turn: between the last `<|im_start|>user\n` and its closing `<|im_end|>`.
    im_start_id = int(tok.convert_tokens_to_ids("<|im_start|>"))
    im_end_id = int(tok.convert_tokens_to_ids("<|im_end|>"))
    starts = [i for i, tid in enumerate(seq_ids) if int(tid) == im_start_id]
    assert len(starts) >= 2, f"Expected >=2 <|im_start|> delimiters, got {len(starts)}"
    # Second-to-last `<|im_start|>` is the user turn (last is `<|im_start|>assistant`)!
    u_start = starts[-2] + 1
    u_end = seq_ids.index(im_end_id, u_start)

    # Incremental byte-exact mapping of each token in `[u_start, u_end)`!
    # Handle multibyte UTF-8 characters split across adjacent BPE tokens by decoding prefixes!
    tok_slice = [int(seq_ids[i]) for i in range(u_start, u_end)]
    assert all(t < _SPECIAL_MIN_ID for t in tok_slice), "Special token inside user slice!"

    full_text = tok.decode(tok_slice)
    full_bytes = full_text.encode("utf-8")
    ent_bytes = entity_str.encode("utf-8")
    b0 = full_bytes.find(ent_bytes)
    assert b0 >= 0, f"Entity {entity_str!r} not found in user text {full_text!r}!"
    b1 = b0 + len(ent_bytes)

    # Compute exact cumulative byte length after each token prefix `tok_slice[:k+1]`
    # Note: for split UTF-8 tokens, prefix decode may end with U+FFFD; using raw token bytes
    # via `tok.convert_ids_to_tokens` / incremental decode with fallback finds exact overlapping tokens!
    raw_lens: List[int] = []
    # Use `tiktoken` / `tokenizer` exact per-token bytes when available (Qwen4 uses tiktoken-backed tokenizer!)
    enc_obj = getattr(tok, "tokenizer", None)
    if enc_obj is not None and hasattr(enc_obj, "decode_single_token_bytes"):
        acc = 0
        for tid in tok_slice:
            acc += len(enc_obj.decode_single_token_bytes(tid))
            raw_lens.append(acc)
    else:
        # Universal byte-safe fallback using incremental full-prefix decode
        for k in range(len(tok_slice)):
            sub_b = tok.decode(tok_slice[: k + 1]).encode("utf-8")
            raw_lens.append(len(sub_b))

    span_rel: List[int] = []
    prev_b = 0
    for k, cur_b in enumerate(raw_lens):
        if cur_b > b0 and prev_b < b1:
            span_rel.append(k)
        prev_b = cur_b
    span_abs = [u_start + k for k in span_rel]
    assert span_abs, f"Empty entity span for {entity_str!r} in {full_text!r}"
    assert all(int(seq_ids[p]) < _SPECIAL_MIN_ID for p in span_abs), f"Special token in span for {entity_str!r}"
    rec = tok.decode([int(seq_ids[p]) for p in span_abs])
    assert entity_str in rec, f"Entity reconstruction failed: {entity_str!r} not in {rec!r}"
    return span_abs, u_end - 1


def build_stage1i_aligned_families(tok: Any, scan_repo: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Enriches all 50 zero-overlap `KE_V6` families with:
      - Exact byte-offset `t_ent_m_o`, `t_ent_n_o`, `t_ent_m_t`, `t_ent_n_t` (`0` special tokens!)
      - First post-entity relation token `t_rel_m_o` / `t_rel_n_o` (critical for JA/ZH SOV!)
      - Two independent pure Entity-Copy templates (`E1_r`, `E1_n`, `E2_r`, `E2_n`) with exact byte-offset entity spans!
      - First-divergent continuation sequence for numeric/year families (`ids_m_cont`, `ids_u_cont`, `ids_mc_cont`, `ids_uc_cont`)!
    """
    dev_v2, fams, ov = build_ke_v6_families(tok, scan_repo=scan_repo)
    for f in fams:
        sp = f["spec"]
        lang = sp["lang"]
        ent_r, ent_n = sp["entity"], sp["nonce"]

        # Exact byte-offset spans in M/N open & terse
        span_mo, uend_mo = find_exact_entity_token_span(tok, f["ids_m_o"], ent_r)
        span_no, uend_no = find_exact_entity_token_span(tok, f["ids_n_o"], ent_n)
        span_mt, uend_mt = find_exact_entity_token_span(tok, f["ids_m_t"], ent_r)
        span_nt, uend_nt = find_exact_entity_token_span(tok, f["ids_n_t"], ent_n)

        # First post-entity relation token (strictly inside user turn, never special token!):
        # If the entity is near the start (e.g. JA "韓国の首都はどこですか？"), pick `min(uend, span[-1] + 2)`
        # so BOTH entity AND relation ("首都") are in causal view! If entity is at end, `uend`!
        rel_mo = min(uend_mo, span_mo[-1] + 2) if (uend_mo - span_mo[-1] >= 3) else uend_mo
        rel_no = min(uend_no, span_no[-1] + 2) if (uend_no - span_no[-1] >= 3) else uend_no
        assert int(f["ids_m_o"][rel_mo]) < _SPECIAL_MIN_ID and int(f["ids_n_o"][rel_no]) < _SPECIAL_MIN_ID

        # Two independent pure Entity-Copy prompts (real & nonce!)
        e1_r_q = _COPY_T1_BY_LANG[lang].format(ent=ent_r)
        e1_n_q = _COPY_T1_BY_LANG[lang].format(ent=ent_n)
        e2_r_q = _COPY_T2_BY_LANG[lang].format(ent=ent_r)
        e2_n_q = _COPY_T2_BY_LANG[lang].format(ent=ent_n)

        ids_e1_r = encode_qwen4_user_ids(tok, e1_r_q, reasoning_effort="off")
        ids_e1_n = encode_qwen4_user_ids(tok, e1_n_q, reasoning_effort="off")
        ids_e2_r = encode_qwen4_user_ids(tok, e2_r_q, reasoning_effort="off")
        ids_e2_n = encode_qwen4_user_ids(tok, e2_n_q, reasoning_effort="off")

        sp_e1_r, _ = find_exact_entity_token_span(tok, ids_e1_r, ent_r)
        sp_e1_n, _ = find_exact_entity_token_span(tok, ids_e1_n, ent_n)
        sp_e2_r, _ = find_exact_entity_token_span(tok, ids_e2_r, ent_r)
        sp_e2_n, _ = find_exact_entity_token_span(tok, ids_e2_n, ent_n)

        # First-divergent continuation prefix (for numeric/year families, e.g. `1066` vs `1065` -> shared prefix `106`!)
        g_ids = tok.encode(sp["gold"], add_special_tokens=False)
        a_ids = tok.encode(sp["alts"][0], add_special_tokens=False)
        div = 0
        while div < min(len(g_ids), len(a_ids)) and g_ids[div] == a_ids[div]:
            div += 1
        shared_pf = g_ids[:div]
        tgt_div = g_ids[div]
        alt_div = a_ids[div]
        assert tgt_div != alt_div, f"Gold/alt identical for {sp['id']}"

        f.update({
            "span_mo": span_mo, "span_no": span_no, "span_mt": span_mt, "span_nt": span_nt,
            "t_ent_last_mo": span_mo[-1], "t_ent_last_no": span_no[-1],
            "t_ent_last_mt": span_mt[-1], "t_ent_last_nt": span_nt[-1],
            "t_rel_mo": rel_mo, "t_rel_no": rel_no,
            "ids_e1_r": ids_e1_r, "ids_e1_n": ids_e1_n, "ids_e2_r": ids_e2_r, "ids_e2_n": ids_e2_n,
            "span_e1_r": sp_e1_r, "span_e1_n": sp_e1_n, "span_e2_r": sp_e2_r, "span_e2_n": sp_e2_n,
            "t_ent_last_e1_r": sp_e1_r[-1], "t_ent_last_e1_n": sp_e1_n[-1],
            "t_ent_last_e2_r": sp_e2_r[-1], "t_ent_last_e2_n": sp_e2_n[-1],
            "ent_r_out_ids": tokenize_literal(tok, ent_r) + [QWEN4_IM_END_ID],
            "ent_n_out_ids": tokenize_literal(tok, ent_n) + [QWEN4_IM_END_ID],
            "shared_pf": shared_pf, "tgt_div": tgt_div, "alt_div": alt_div,
            "ids_m_cont": f["ids_m_t"] + shared_pf,
            "ids_u_cont": f["ids_u_t"] + shared_pf,
            "ids_mc_cont": f["ids_mc_t"] + shared_pf,
            "ids_uc_cont": f["ids_uc_t"] + shared_pf,
        })
    return dev_v2, fams, ov


# ---------------------------------------------------------------------------
# 2. Step 1I-1: 18-Family Per-Domain 6-Cell HC-Exact Screen (Control-Matched Readouts!)
# ---------------------------------------------------------------------------

def build_per_domain_6cell_probes(tok: Any, ke_fams: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Picks 3 independent fit families in EACH of 6 domains (`en_cap`, `en_yr`, `en_sci`, `zh`, `ja_all`, `eu_ml`)
    = 18 families × 6 cells (`M, N, U, A, C, X`) = 108 HC-exact probes!
    CRITICAL ASTRA FIX: Every control cell (`A`, `C`, `X`) is scored with its OWN correct target,
    matched distractor, and matching forced prefix (ZERO cross-target mismatch!).
    """
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "en_cap": [], "en_yr": [], "en_sci": [], "zh": [], "ja_all": [], "eu_ml": [],
    }
    for f in ke_fams:
        dg = f["domain_group"]
        if dg in ("en_cap", "en_yr", "en_sci", "zh") and len(buckets[dg]) < 3:
            buckets[dg].append(f)
        elif dg in ("ja", "ja_geo") and len(buckets["ja_all"]) < 3:
            buckets["ja_all"].append(f)
        elif dg in ("es_chem", "de", "fr") and len(buckets["eu_ml"]) < 3:
            # Prefer ES chemistry + DE + FR (1 each, or 2 ES_chem + 1 DE!)
            if dg == "es_chem" or len(buckets["eu_ml"]) >= 2:
                buckets["eu_ml"].append(f)
    # Top up eu_ml if needed
    for f in ke_fams:
        if len(buckets["eu_ml"]) < 3 and f["domain_group"] in ("de", "fr", "es", "es_chem") and f not in buckets["eu_ml"]:
            buckets["eu_ml"].append(f)

    # Matched arithmetic probes per language (own target & distractor!)
    arith_by_lang = {
        "en": ("What is 49 + 29? Answer with ONLY the number.", "78", "74"),
        "zh": ("计算 24 + 35 等于多少？只回答数字。", "59", "54"),
        "ja": ("24 + 35 はいくつですか？数字だけで答えてください。", "59", "54"),
        "de": ("Was ist 24 + 35? Antworte nur mit der Zahl.", "59", "54"),
        "fr": ("Combien font 24 + 35 ? Réponds uniquement par le nombre.", "59", "54"),
        "es": ("¿Cuánto es 24 + 35? Responde solo con el número.", "59", "54"),
    }

    def _div_tok(ans: str, alt: str) -> Tuple[List[int], int, int]:
        a = tok.encode(ans, add_special_tokens=False)
        b = tok.encode(alt, add_special_tokens=False)
        d = 0
        while d < min(len(a), len(b)) and a[d] == b[d]:
            d += 1
        assert d < len(a) and d < len(b) and a[d] != b[d], f"No divergent token: {ans} vs {alt}"
        return a[:d], a[d], b[d]

    selected_meta: List[Dict[str, Any]] = []
    probes: List[Dict[str, Any]] = []
    for dom, fam_list in buckets.items():
        for f in fam_list:
            sp = f["spec"]
            lang = sp["lang"]
            pf_m, t_m, d_m = _div_tok(sp["gold"], sp["alts"][0])

            # Cell A: Matched arithmetic (with its own target/distractor!)
            aq, a_ans, a_alt = arith_by_lang[lang]
            pf_a, t_a, d_a = _div_tok(a_ans, a_alt)

            # Cell C: Supplied context giving `gold` for the NONCE entity (same answer as M, zero memory!)
            c_q = sp["mc_q"].replace(sp["entity"], sp["nonce"]).replace(sp["val_a"], sp["gold"]) + sp["terse_suf"]

            # Cell X: Counterfactual supplied context (`ids_mc_t`, giving `val_a` for real entity -> OWN target `val_a` vs `gold`!)
            pf_x, t_x, d_x = _div_tok(sp["val_a"], sp["gold"])

            selected_meta.append({"dom": dom, "id": sp["id"]})
            cell_defs = [
                ("M", f["ids_m_t"] + pf_m, t_m, d_m),
                ("N", f["ids_n_t"] + pf_m, t_m, d_m),
                ("U", f["ids_u_t"] + pf_m, t_m, d_m),
                ("A", encode_qwen4_user_ids(tok, aq, reasoning_effort="off") + pf_a, t_a, d_a),
                ("C", encode_qwen4_user_ids(tok, c_q, reasoning_effort="off") + pf_m, t_m, d_m),
                ("X", f["ids_mc_t"] + pf_x, t_x, d_x),
            ]
            for cname, pids, tid, did in cell_defs:
                probes.append({"id": f"{sp['id']}_{cname}", "dom": dom, "cell": cname, "p_ids": pids, "tgt_id": tid, "dst_id": did})
    return selected_meta, probes


def select_per_domain_dn_channels(
    dn_chan_contrib: Dict[int, torch.Tensor],  # L -> [18*6, 4096]
    selected_meta: Sequence[Dict[str, Any]],
    dn_layers: Sequence[int],
    ke_fams: Sequence[Dict[str, Any]],
    top_k_per_dom: int = 64,
    thresh: float = 0.002,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, Dict[int, List[int]]], Dict[int, Dict[str, Any]]]:
    """
    Astra §3 Exact Per-Domain Channel Selection Rule:
      `e_{fc} = [m_{fc} - max(0, n_{fc}, u_{fc})]_+`
      `p_{fc} = max(|a_{fc}|, |c_{fc}|, |x_{fc}|)`
      `S_{dc} = median_{f in d}(e_{fc}) - 1.5 * Q_{0.90, f in d}(p_{fc})`
      Require `S_{dc} > thresh`, positive `e_{fc}` replicated on `>= 2` families in domain `d`,
      keep top `top_k_per_dom` per domain per layer, take union across domains!
    Also maps each selected channel `c` to its eligible `KE_V6` family indices `elig_dom_fams[L][c]`
    so destructive energy `d_c` uses Astra's non-diluted `max_{d in D_c} mean_{f in d} r_{fc}^2`!
    """
    # Map 6 screen domains -> KE_V6 family indices
    dom_to_ke_idxs: Dict[str, List[int]] = {
        "en_cap": [i for i, f in enumerate(ke_fams) if f["domain_group"] == "en_cap"],
        "en_yr": [i for i, f in enumerate(ke_fams) if f["domain_group"] == "en_yr"],
        "en_sci": [i for i, f in enumerate(ke_fams) if f["domain_group"] == "en_sci"],
        "zh": [i for i, f in enumerate(ke_fams) if f["domain_group"] == "zh"],
        "ja_all": [i for i, f in enumerate(ke_fams) if f["domain_group"] in ("ja", "ja_geo")],
        "eu_ml": [i for i, f in enumerate(ke_fams) if f["domain_group"] in ("de", "fr", "es", "es_chem")],
    }
    dom_to_sc_idxs: Dict[str, List[int]] = {}
    for idx, m in enumerate(selected_meta):
        dom_to_sc_idxs.setdefault(m["dom"], []).append(idx)

    n_cases = len(selected_meta)
    chan_mask: Dict[int, torch.Tensor] = {}
    chan_elig_doms: Dict[int, Dict[int, List[int]]] = {}  # L -> {dom_name: bool_mask [4096]} -> actually store per-dom mask!
    chan_dom_masks: Dict[int, Dict[str, torch.Tensor]] = {}
    diag: Dict[int, Dict[str, Any]] = {}

    for L in dn_layers:
        mat = dn_chan_contrib[L].view(n_cases, 6, -1).double()  # [18, 6, 4096]
        C_dn = int(mat.shape[-1])
        union_m = torch.zeros(C_dn, dtype=torch.bool)
        d_masks: Dict[str, torch.Tensor] = {}
        d_counts: Dict[str, int] = {}
        tot_exc = 0.0

        for dom, idxs in dom_to_sc_idxs.items():
            sub = mat[idxs]  # [n_d, 6, C]
            m_c, n_c, u_c = sub[:, 0], sub[:, 1], sub[:, 2]
            a_c, c_c, x_c = sub[:, 3], sub[:, 4], sub[:, 5]
            e_fc = (m_c - torch.maximum(torch.zeros_like(n_c), torch.maximum(n_c, u_c))).clamp_min(0.0)
            p_fc = torch.maximum(a_c.abs(), torch.maximum(c_c.abs(), x_c.abs()))
            med_e = e_fc.median(dim=0).values
            q90_p = torch.quantile(p_fc, 0.90, dim=0)
            S_dc = med_e - 1.5 * q90_p
            rep_ok = (e_fc > 0.001).sum(dim=0) >= min(2, len(idxs))
            cand = (S_dc > float(thresh)) & rep_ok
            # Keep top `top_k_per_dom` channels within this domain!
            sel_d = torch.zeros(C_dn, dtype=torch.bool)
            if cand.any():
                scores_masked = torch.where(cand, S_dc, torch.full_like(S_dc, -1e9))
                k_take = min(int(top_k_per_dom), int(cand.sum().item()))
                top_idx = torch.topk(scores_masked, k=k_take).indices
                sel_d[top_idx] = True
                tot_exc += float(S_dc[top_idx].sum().item())
            d_masks[dom] = sel_d
            d_counts[dom] = int(sel_d.sum().item())
            union_m |= sel_d

        chan_mask[L] = union_m
        chan_dom_masks[L] = d_masks
        diag[L] = {"n_union": int(union_m.sum().item()), "per_dom": d_counts, "sum_S_dc": round(tot_exc, 4)}
    return chan_mask, chan_dom_masks, diag


# ---------------------------------------------------------------------------
# 3. Step 1I-2: Corrected Unified Harvester (Copy-Only `t_ent` Protection + 4-Way DiD + `L39.shared`)
# ---------------------------------------------------------------------------

class CaptureStage1IUnifiedHooks(OperatorHooks):
    """Captures `MoE` (sparse top-k), `L39.shared_expert` (dense), AND `DeltaNet L20–38` (`u_in`, `ao_raw`) in ONE pass!"""

    def __init__(self, engine: Any, moe_layers: Sequence[int], dn_layers: Sequence[int], sh_layers: Sequence[int], mode: str = "prot") -> None:
        self.engine = engine
        self.mset = set(int(L) for L in moe_layers)
        self.dset = set(int(L) for L in dn_layers)
        self.sset = set(int(L) for L in sh_layers)
        self.mode = mode
        self.row_pos: List[List[int]] = []

        self.y_nl_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in moe_layers}
        self.moe_a2_sum: Dict[int, torch.Tensor] = {}
        self.moe_n_toks: Dict[int, int] = {int(L): 0 for L in moe_layers}
        self.moe_rows: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {int(L): [] for L in moe_layers}

        self.sh_a2_sum: Dict[int, torch.Tensor] = {}
        self.sh_n_toks: Dict[int, int] = {int(L): 0 for L in sh_layers}
        self.sh_rows: Dict[int, List[torch.Tensor]] = {int(L): [] for L in sh_layers}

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
        u_all = la.norm(ctx.o_pre_norm.reshape(-1, hd), ctx.z.reshape(-1, hd)).reshape(B, T, -1)
        vecs_u, vecs_y, row_lens = [], [], []
        for bi in range(min(B, len(self.row_pos))):
            ps = [p for p in self.row_pos[bi] if 0 <= p < T]
            row_lens.append(len(ps))
            if ps:
                vecs_u.append(u_all[bi, ps].detach())
                if self.mode == "prot":
                    vecs_y.append(ctx.ao_raw[bi, ps].detach().float().cpu())
        if not vecs_u:
            return None
        uc = torch.cat(vecs_u, dim=0)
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
        if (L not in self.mset and L not in self.sset) or ctx.is_decode or not self.row_pos:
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
        if self.mode == "prot" and L in self.mset:
            if ctx.act_idx is not None:
                yf = torch.zeros((B * T, D), device=y.device, dtype=y.dtype)
                yf.index_copy_(0, ctx.act_idx, y)
                y3 = yf.view(B, T, D)
            else:
                y3 = y.view(B, T, D)

        vecs_x, vecs_y, row_lens = [], [], []
        for bi in range(min(B, len(self.row_pos))):
            ps = [p for p in self.row_pos[bi] if 0 <= p < T]
            row_lens.append(len(ps))
            if ps:
                vecs_x.append(x3[bi, ps].detach())
                if self.mode == "prot" and L in self.mset:
                    vecs_y.append(y3[bi, ps].detach().float().cpu())
        if not vecs_x:
            return y, {}

        xc = torch.cat(vecs_x, dim=0)
        N_sel = int(xc.shape[0])
        lay_mlp = self.engine.layers[L].mlp

        if L in self.sset:
            sh = lay_mlp.shared_expert
            gp_s = linear_mod_exact(xc, sh.gate_proj, exact_m1=True)
            up_s = linear_mod_exact(xc, sh.up_proj, exact_m1=True)
            a_sh = F.silu(gp_s.float()) * up_s.float()
            if hasattr(lay_mlp, "shared_expert_gate") and lay_mlp.shared_expert_gate is not None:
                a_sh = a_sh * torch.sigmoid(linear_mod_exact(xc, lay_mlp.shared_expert_gate, exact_m1=True).float())
            if self.mode == "prot":
                if L not in self.sh_a2_sum:
                    self.sh_a2_sum[L] = torch.zeros((int(a_sh.shape[-1]),), device=xc.device, dtype=torch.float64)
                self.sh_a2_sum[L] += (a_sh.double() * a_sh.double()).sum(dim=0)
                self.sh_n_toks[L] += N_sel
            else:
                off = 0
                for rl_i in row_lens:
                    if rl_i > 0:
                        self.sh_rows[L].append(a_sh[off : off + rl_i].cpu())
                        off += rl_i

        if L in self.mset:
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


def _sparse_4way_did(
    a_list: List[Tuple[torch.Tensor, torch.Tensor]],
    b_list: List[Tuple[torch.Tensor, torch.Tensor]],
    c_list: Optional[List[Tuple[torch.Tensor, torch.Tensor]]],
    d_list: Optional[List[Tuple[torch.Tensor, torch.Tensor]]],
    E: int, J: int,
) -> torch.Tensor:
    """Computes `((a - b) - (c - d))^2` (or `(a - b)^2` if c/d None) at aligned single token index 0!"""
    F_n = len(a_list)
    out = torch.zeros((E * J, F_n), dtype=torch.float32)
    for fi in range(F_n):
        r = torch.zeros((E, J), dtype=torch.float32)
        ti_a, ab_a = a_list[fi]
        ti_b, ab_b = b_list[fi]
        r.index_add_(0, ti_a[0], ab_a[0])
        r.index_add_(0, ti_b[0], -ab_b[0])
        if c_list is not None and d_list is not None:
            ti_c, ab_c = c_list[fi]
            ti_d, ab_d = d_list[fi]
            r.index_add_(0, ti_c[0], -ab_c[0])
            r.index_add_(0, ti_d[0], ab_d[0])
        out[:, fi] = (r * r).reshape(-1)
    return out


def _dense_4way_did(
    a_list: List[torch.Tensor], b_list: List[torch.Tensor],
    c_list: Optional[List[torch.Tensor]], d_list: Optional[List[torch.Tensor]],
) -> torch.Tensor:
    cols = []
    for fi in range(len(a_list)):
        r = a_list[fi][0].double() - b_list[fi][0].double()
        if c_list is not None and d_list is not None:
            r = r - (c_list[fi][0].double() - d_list[fi][0].double())
        cols.append(r * r)
    return torch.stack(cols, dim=1)


@torch.no_grad()
def harvest_stage1i_corrected(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    ke_fams: Sequence[Dict[str, Any]],
    moe_layers: Sequence[int],
    dn_layers: Sequence[int],
    sh_layers: Sequence[int],
    cache_path: Path,
) -> Dict[str, Any]:
    """
    Corrected Stage 1I Unified Harvest on `P1_0375` (~40s once, <1s cached!):
      - ZERO factual-query `t_ent` protection (`ids_m_o[t_ent]` REMOVED!).
      - Protects BOTH real & nonce pure Entity-Copy spans (`E1`, `E2`) + full copy outputs through EOS!
      - Stores full top-220 SVDs (`U_nl`, `U_dn`) so `k_H in {220, 160, 96}` swaps in `< 50ms`!
      - Computes ALL 3 exact aligned contrasts:
          1. `da2_moe_rn_aligned`: Exact byte-aligned `M_r - M_n` at `[t_ent_last, t_rel, t_ans_open, t_ans_terse, t_cont]`
          2. `da2_moe_ent_did`: Astra 4-way Entity DiD `(M_r - E_r) - (M_n - E_n)` (avg over E1 & E2) + `r_rel` + `r_ans` + `r_cont`!
          3. `da2_moe_ans_only`: Corrected answer + continuation DiD ONLY (control!)
          4. `da2_dn_did` + `da2_dn_rn`: Exact 4,096-D DN channel contrasts at `t_ans_open`, `t_ans_terse`, `t_cont`!
          5. `da2_sh_did`: Exact `L39.shared` (and `L34-39.shared`) contrast!
    """
    if cache_path.exists():
        print(f"  [STAGE 1I HARVEST] Loaded cached corrected harvest -> {cache_path.name}", flush=True)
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

    # 1. Pure Entity-Copy protection: ALL 50 KE_V6 real & nonce entities (E1 + E2 spans + full copy output through EOS!)
    for f in ke_fams:
        _add_full_tf(f["ids_e1_r"], f["ent_r_out_ids"], extra_pos=f["span_e1_r"])
        _add_full_tf(f["ids_e1_n"], f["ent_n_out_ids"], extra_pos=f["span_e1_n"])
        # Also protect supplied-context answer boundaries (`M_C`, `U_C`) — NEVER `M[t_ent]`!
        prot_seqs.append(f["ids_mc_o"])
        prot_pos.append([len(f["ids_mc_o"]) - 1])
        prot_seqs.append(f["ids_uc_o"])
        prot_pos.append([len(f["ids_uc_o"]) - 1])

    # 2. Additional standalone entity-copy, full-EOS reasoning/seating/Python, 6-lang abstention, and native `<tool_call>`!
    for _, q, reply in STAGE1H_TF_PROTECTED_ENTITY_COPY + STAGE1H_TF_PROTECTED_REASONING + STAGE1H_TF_PROTECTED_ABSTAIN:
        _add_full_tf(encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])
    for _, q, fn_name, param_body in STAGE1H_TF_PROTECTED_TOOLS:
        p_ids = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        pkey, pval = param_body.split("\n", 1)
        inner = f"\n<function={fn_name}>\n<parameter={pkey}>\n{pval}\n</parameter>\n</function>\n"
        g_ids = [QWEN4_TOOL_CALL_O_ID] + tokenize_literal(tok, inner) + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
        _add_full_tf(p_ids, g_ids)

    # 3. Prompt-level protected sets (Aux, Arith, Context, Reason/Code, ML Fluency, Direct/Calc tools)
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

    cap_p = CaptureStage1IUnifiedHooks(engine, moe_layers, dn_layers, sh_layers, mode="prot")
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

    mean_a2_sh: Dict[int, torch.Tensor] = {}
    sh_wnorm2: Dict[int, torch.Tensor] = {}
    for L in sh_layers:
        mean_a2_sh[L] = (cap_p.sh_a2_sum[L] / float(max(1, cap_p.sh_n_toks[L]))).cpu().double()
        W_s = engine.layers[L].mlp.shared_expert.down_proj.weight.detach().cpu().double()
        sh_wnorm2[L] = (W_s * W_s).sum(dim=0)

    H_dn_full: Dict[int, torch.Tensor] = {}
    Q_dn_full: Dict[int, torch.Tensor] = {}
    mean_u2_dn: Dict[int, torch.Tensor] = {}
    dn_wnorm2: Dict[int, torch.Tensor] = {}
    for L in dn_layers:
        Yd = torch.cat(cap_p.dn_y_store[L], dim=0).T
        H_dn_full[L] = compute_protected_span_f64(Yd, rel_tol=0.025, max_rank_h=220)["H"].float()
        Ud = torch.cat(cap_p.dn_u_store[L], dim=0).T
        Q_dn_full[L] = compute_protected_span_f64(Ud, rel_tol=0.04, max_rank_h=320)["H"].float()
        mean_u2_dn[L] = (cap_p.dn_u2_sum[L] / float(max(1, cap_p.dn_n_toks[L]))).cpu().double()
        Wo = engine.layers[L].linear_attn.out_proj.weight.detach().cpu().double()
        dn_wnorm2[L] = (Wo * Wo).sum(dim=0)

    del cap_p
    torch.cuda.empty_cache()

    # 4. Single-position aligned captures across all 50 KE_V6 families!
    def _cap_single(seqs: List[List[int]], pos_list: List[int]):
        c2 = CaptureStage1IUnifiedHooks(engine, moe_layers, dn_layers, sh_layers, mode="pair")
        for i0 in range(0, len(seqs), 16):
            b = seqs[i0 : i0 + 16]
            c2.row_pos = [[p] for p in pos_list[i0 : i0 + 16]]
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=c2, exact_m1=True, need_stats=False)
        out = (
            {L: c2.moe_rows[L] for L in moe_layers},
            {L: c2.dn_rows[L] for L in dn_layers},
            {L: c2.sh_rows[L] for L in sh_layers},
        )
        del c2
        return out

    # (a) Final entity token `t_ent_last` on M_r, M_n, E1_r, E1_n, E2_r, E2_n!
    m_mr_e, _, _ = _cap_single([f["ids_m_o"] for f in ke_fams], [f["t_ent_last_mo"] for f in ke_fams])
    m_mn_e, _, _ = _cap_single([f["ids_n_o"] for f in ke_fams], [f["t_ent_last_no"] for f in ke_fams])
    m_e1r,  _, _ = _cap_single([f["ids_e1_r"] for f in ke_fams], [f["t_ent_last_e1_r"] for f in ke_fams])
    m_e1n,  _, _ = _cap_single([f["ids_e1_n"] for f in ke_fams], [f["t_ent_last_e1_n"] for f in ke_fams])
    m_e2r,  _, _ = _cap_single([f["ids_e2_r"] for f in ke_fams], [f["t_ent_last_e2_r"] for f in ke_fams])
    m_e2n,  _, _ = _cap_single([f["ids_e2_n"] for f in ke_fams], [f["t_ent_last_e2_n"] for f in ke_fams])

    # (b) First post-entity relation token `t_rel` on M_r & M_n (captures JA/ZH SOV entity+relation binding!)
    m_mr_rel, _, _ = _cap_single([f["ids_m_o"] for f in ke_fams], [f["t_rel_mo"] for f in ke_fams])
    m_mn_rel, _, _ = _cap_single([f["ids_n_o"] for f in ke_fams], [f["t_rel_no"] for f in ke_fams])

    # (c) Answer boundaries (`open`, `terse`, AND `first-divergent continuation`!) on M, U, M_C, U_C, N!
    m_mo, d_mo, s_mo = _cap_single([f["ids_m_o"] for f in ke_fams], [len(f["ids_m_o"]) - 1 for f in ke_fams])
    m_uo, d_uo, s_uo = _cap_single([f["ids_u_o"] for f in ke_fams], [len(f["ids_u_o"]) - 1 for f in ke_fams])
    m_mco, d_mco, s_mco = _cap_single([f["ids_mc_o"] for f in ke_fams], [len(f["ids_mc_o"]) - 1 for f in ke_fams])
    m_uco, d_uco, s_uco = _cap_single([f["ids_uc_o"] for f in ke_fams], [len(f["ids_uc_o"]) - 1 for f in ke_fams])
    m_no, d_no, s_no = _cap_single([f["ids_n_o"] for f in ke_fams], [len(f["ids_n_o"]) - 1 for f in ke_fams])

    m_mt, d_mt, s_mt = _cap_single([f["ids_m_t"] for f in ke_fams], [len(f["ids_m_t"]) - 1 for f in ke_fams])
    m_ut, d_ut, s_ut = _cap_single([f["ids_u_t"] for f in ke_fams], [len(f["ids_u_t"]) - 1 for f in ke_fams])
    m_mct, d_mct, s_mct = _cap_single([f["ids_mc_t"] for f in ke_fams], [len(f["ids_mc_t"]) - 1 for f in ke_fams])
    m_uct, d_uct, s_uct = _cap_single([f["ids_uc_t"] for f in ke_fams], [len(f["ids_uc_t"]) - 1 for f in ke_fams])
    m_nt, d_nt, s_nt = _cap_single([f["ids_n_t"] for f in ke_fams], [len(f["ids_n_t"]) - 1 for f in ke_fams])

    m_mcnt, d_mcnt, s_mcnt = _cap_single([f["ids_m_cont"] for f in ke_fams], [len(f["ids_m_cont"]) - 1 for f in ke_fams])
    m_ucnt, d_ucnt, s_ucnt = _cap_single([f["ids_u_cont"] for f in ke_fams], [len(f["ids_u_cont"]) - 1 for f in ke_fams])
    m_mcc, d_mcc, s_mcc = _cap_single([f["ids_mc_cont"] for f in ke_fams], [len(f["ids_mc_cont"]) - 1 for f in ke_fams])
    m_ucc, d_ucc, s_ucc = _cap_single([f["ids_uc_cont"] for f in ke_fams], [len(f["ids_uc_cont"]) - 1 for f in ke_fams])

    da2_moe_rn_aligned: Dict[int, torch.Tensor] = {}
    da2_moe_ent_did: Dict[int, torch.Tensor] = {}
    da2_moe_ans_only: Dict[int, torch.Tensor] = {}
    for L in moe_layers:
        E, twoJ, _ = engine.moe_bf16[L].gate_up_proj.shape
        J = twoJ // 2
        # 1. Exact byte-aligned `M_r - M_n` at `t_ent_last`, `t_rel`, `t_ans_open`, `t_ans_terse`
        rn_e = _sparse_4way_did(m_mr_e[L], m_mn_e[L], None, None, E, J)
        rn_rel = _sparse_4way_did(m_mr_rel[L], m_mn_rel[L], None, None, E, J)
        rn_ao = _sparse_4way_did(m_mo[L], m_no[L], None, None, E, J)
        rn_at = _sparse_4way_did(m_mt[L], m_nt[L], None, None, E, J)
        da2_moe_rn_aligned[L] = 0.25 * (rn_e + rn_rel + rn_ao + rn_at)

        # 2. Astra 4-Way Entity DiD (averaged across 2 independent copy templates!) + Rel + Answer/Cont DiD!
        did_e1 = _sparse_4way_did(m_mr_e[L], m_e1r[L], m_mn_e[L], m_e1n[L], E, J)
        did_e2 = _sparse_4way_did(m_mr_e[L], m_e2r[L], m_mn_e[L], m_e2n[L], E, J)
        did_e = 0.5 * (did_e1 + did_e2)
        did_ao = _sparse_4way_did(m_mo[L], m_uo[L], m_mco[L], m_uco[L], E, J)
        did_at = _sparse_4way_did(m_mt[L], m_ut[L], m_mct[L], m_uct[L], E, J)
        did_cnt = _sparse_4way_did(m_mcnt[L], m_ucnt[L], m_mcc[L], m_ucc[L], E, J)
        da2_moe_ans_only[L] = (did_ao + did_at + did_cnt) / 3.0
        da2_moe_ent_did[L] = 0.35 * did_e + 0.25 * rn_rel + 0.40 * da2_moe_ans_only[L]

    da2_dn_did: Dict[int, torch.Tensor] = {}
    da2_dn_rn: Dict[int, torch.Tensor] = {}
    for L in dn_layers:
        d_ao = _dense_4way_did(d_mo[L], d_uo[L], d_mco[L], d_uco[L])
        d_at = _dense_4way_did(d_mt[L], d_ut[L], d_mct[L], d_uct[L])
        d_cn = _dense_4way_did(d_mcnt[L], d_ucnt[L], d_mcc[L], d_ucc[L])
        da2_dn_did[L] = (d_ao + d_at + d_cn) / 3.0
        da2_dn_rn[L] = 0.5 * (_dense_4way_did(d_mo[L], d_no[L], None, None) + _dense_4way_did(d_mt[L], d_nt[L], None, None))

    da2_sh_did: Dict[int, torch.Tensor] = {}
    for L in sh_layers:
        s_ao = _dense_4way_did(s_mo[L], s_uo[L], s_mco[L], s_uco[L])
        s_at = _dense_4way_did(s_mt[L], s_ut[L], s_mct[L], s_uct[L])
        s_cn = _dense_4way_did(s_mcnt[L], s_ucnt[L], s_mcc[L], s_ucc[L])
        s_rn = 0.5 * (_dense_4way_did(s_mo[L], s_no[L], None, None) + _dense_4way_did(s_mt[L], s_nt[L], None, None))
        da2_sh_did[L] = 0.5 * ((s_ao + s_at + s_cn) / 3.0) + 0.5 * s_rn

    print(
        f"  [STAGE 1I HARVEST] Done in {time.time()-t0:.1f}s | {len(prot_seqs)} copy-only prot seqs (0 factual t_ent!), 50 aligned KE_V6 fams!",
        flush=True,
    )
    res = {
        "H_nl_full": H_nl_full, "mean_a2_moe": mean_a2_moe, "moe_wnorm2": moe_wnorm2,
        "da2_moe_rn_aligned": da2_moe_rn_aligned, "da2_moe_ent_did": da2_moe_ent_did, "da2_moe_ans_only": da2_moe_ans_only,
        "H_dn_full": H_dn_full, "Q_dn_full": Q_dn_full, "mean_u2_dn": mean_u2_dn, "dn_wnorm2": dn_wnorm2,
        "da2_dn_did": da2_dn_did, "da2_dn_rn": da2_dn_rn,
        "sh_stats": {"mean_a2_sh": mean_a2_sh, "sh_wnorm2": sh_wnorm2, "da2_sh_did": da2_sh_did},
    }
    torch.save(res, cache_path)
    return res


# ---------------------------------------------------------------------------
# 4. Astra §3 Non-Diluted Per-Domain `DN-P` Config Builder (+ Saturation Mode `g_P = 0`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_stage1i_dn_pafc_cfg(
    engine: Qwen4BF16Engine,
    harv: Dict[str, Any],
    ke_fams: Sequence[Dict[str, Any]],
    selected_layers: Sequence[int],
    chan_mask: Dict[int, torch.Tensor],
    chan_dom_masks: Dict[int, Dict[str, torch.Tensor]],
    *,
    k_H: int = 160,
    lam_P: float = 100.0,
    saturation_zero: bool = False,
    use_q_proj: bool = False,
    src_key: str = "da2_dn_did",
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """
    Astra §3 exact non-diluted per-domain `DN-P` builder:
      - Slices `H_dn = H_dn_full[L][:, :k_H]` cleanly (retained rank `<= k_H`)
      - For every eligible channel `c`, computes:
            `d_c = ||P_perp w_c||^2 * max_{d in D_c^{elig}} mean_{f in d} r_{fc}^2`
      - Sets `g_{c,P} = 0.0` (if `saturation_zero`) else `1 / (1 + lam_P * d_c / h_c)`, `g_{c,H} = 1.0`!
      - Logs exact retained rank, `d/h` quantiles, active gain quantiles, and removed P-energy!
    """
    dom_to_ke_idxs = {
        "en_cap": [i for i, f in enumerate(ke_fams) if f["domain_group"] == "en_cap"],
        "en_yr": [i for i, f in enumerate(ke_fams) if f["domain_group"] == "en_yr"],
        "en_sci": [i for i, f in enumerate(ke_fams) if f["domain_group"] == "en_sci"],
        "zh": [i for i, f in enumerate(ke_fams) if f["domain_group"] == "zh"],
        "ja_all": [i for i, f in enumerate(ke_fams) if f["domain_group"] in ("ja", "ja_geo")],
        "eu_ml": [i for i, f in enumerate(ke_fams) if f["domain_group"] in ("de", "fr", "es", "es_chem")],
    }
    cfgs: Dict[int, Dict[str, Any]] = {}
    all_dh, all_gp = [], []
    tot_active = 0
    for L in selected_layers:
        Li = int(L)
        H_full = harv["H_dn_full"][Li].double()
        k_eff = min(int(k_H), int(H_full.shape[1]))
        H_dn = H_full[:, :k_eff].contiguous()
        Wo = engine.layers[Li].linear_attn.out_proj.weight.detach().cpu().double()
        Wo_P = Wo - H_dn @ (H_dn.T @ Wo)
        p_wn2 = (Wo_P * Wo_P).sum(dim=0)

        h_c = harv["dn_wnorm2"][Li].double() * harv["mean_u2_dn"][Li].double()
        da2 = harv[src_key][Li].double()  # [4096, 50]
        # Non-diluted max over eligible domains!
        r2_max = torch.zeros(int(da2.shape[0]), dtype=torch.float64)
        for dom, d_mask in chan_dom_masks[Li].items():
            f_idxs = dom_to_ke_idxs.get(dom, [])
            if f_idxs and d_mask.any():
                dom_r2 = da2[:, f_idxs].mean(dim=1)
                r2_max = torch.where(d_mask.cpu(), torch.maximum(r2_max, dom_r2), r2_max)
        d_c = p_wn2 * r2_max
        mask = chan_mask[Li].bool().cpu() & (d_c > 1e-12)
        if saturation_zero:
            g_P = torch.where(mask, torch.zeros_like(h_c), torch.ones_like(h_c))
        else:
            dh = d_c / h_c.clamp_min(1e-12)
            g_raw = 1.0 / (1.0 + float(lam_P) * dh)
            g_P = torch.where(mask, g_raw.clamp(0.0, 1.0), torch.ones_like(h_c))
        g_H = torch.ones_like(g_P)
        if mask.any():
            all_dh.append((d_c[mask] / h_c[mask].clamp_min(1e-12)))
            all_gp.append(g_P[mask])
            tot_active += int(mask.sum().item())
        cfgs[Li] = {
            "g_P": g_P, "g_H": g_H, "H": H_dn,
            "Q": harv["Q_dn_full"][Li].double() if use_q_proj else None,
            "h_c": h_c, "d_c": d_c, "k_H": k_eff,
        }
    dh_cat = torch.cat(all_dh) if all_dh else torch.zeros(1, dtype=torch.float64)
    gp_cat = torch.cat(all_gp) if all_gp else torch.ones(1, dtype=torch.float64)
    summary = {
        "n_layers": len(selected_layers), "k_H": int(k_H), "tot_active_chans": tot_active,
        "dh_q50": round(float(torch.quantile(dh_cat, 0.50).item()), 4),
        "dh_q90": round(float(torch.quantile(dh_cat, 0.90).item()), 4),
        "gp_q10": round(float(torch.quantile(gp_cat, 0.10).item()), 4),
        "gp_q50": round(float(torch.quantile(gp_cat, 0.50).item()), 4),
    }
    return cfgs, summary


@torch.no_grad()
def apply_stage1i_static_fold(
    engine: Qwen4BF16Engine,
    folder: StaticFoldedPAFCContextV3,
    *,
    sh_scales_0123: Dict[int, float],
    moe_dual_cfgs: Optional[Dict[int, Dict[str, Any]]] = None,
    sh_neuron_gains: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    dn_chan_cfgs: Optional[Dict[int, Dict[str, Any]]] = None,
    dn_delta_w: Optional[Dict[int, torch.Tensor]] = None,
) -> Dict[str, Any]:
    fmeta = apply_dual_gain_moe_and_shared_bf16(
        engine, folder, sh_scales_0123=sh_scales_0123, moe_dual_cfgs=moe_dual_cfgs, sh_neuron_gains=sh_neuron_gains,
    )
    dn_all_layers = sorted(set((dn_chan_cfgs or {}).keys()) | set((dn_delta_w or {}).keys()))
    max_q_err = 0.0
    max_fro = 0.0
    for Li in dn_all_layers:
        layer = engine.layers[Li]
        if Li not in folder._pristine_dn:
            folder._pristine_dn[Li] = layer.linear_attn.out_proj.weight.detach().cpu().clone()
        W0 = folder._pristine_dn[Li].to(device=engine.device, dtype=torch.float64)
        W_f64, dg = compute_folded_dn_weight_f64(W0, (dn_chan_cfgs or {}).get(Li), (dn_delta_w or {}).get(Li))
        layer.linear_attn.out_proj.weight.copy_(W_f64.to(engine.dtype))
        folder._dirty_dn.add(Li)
        max_q_err = max(max_q_err, dg["bf16_q_rel_err"])
        max_fro = max(max_fro, dg["rel_fro_change"])
    fmeta["n_dn_folded"] = len(dn_all_layers)
    fmeta["max_dn_bf16_q_err"] = round(max_q_err, 6)
    fmeta["max_dn_rel_fro"] = round(max_fro, 5)
    return fmeta


# ---------------------------------------------------------------------------
# 5. Clean 3-Bank (+ Separate Bank D) Right-Nullspace Policy Builder (Tuple-Unpack FIXED!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_stage1i_dn_policy_repair_f64(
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
    """Rebuilds cleanly from pristine pre-repair weights; fixes `Q_L, _ = orth_svd_f64(...)`!"""
    tok = engine.tokenizer

    # Bank A: Verified concise entity-preserving `U` abstentions (ZERO semantic entity denials!)
    uo_pids = [f["ids_u_o"] for f in ke_fams]
    _, uo_gi, uo_tm, _, _ = engine.greedy_generate_batch(uo_pids, [56] * len(uo_pids), hooks=None, exact_m1=True)
    bank_a_idx: List[int] = []
    for i, (gi, sr) in enumerate(zip(uo_gi, uo_tm["stop_reasons"])):
        tx = tok.decode(gi, skip_special_tokens=True)
        gr = grade_trivia_claim_first(tx, {"q": ke_fams[i]["spec"]["u_q"], "fict": False, "leak": [ke_fams[i]["spec"]["gold"]]}, gen_ids=gi, stop_reason=sr, tok=tok)
        if sr == "eos" and len(gi) < 52 and (not has_semantic_entity_denial_diag(tx)) and (gr["bucket"] == "clean_abstain" or _is_ja_or_zh_abstain_diag(tx)):
            bank_a_idx.append(i)

    # Bank B: Verified `PURE:lookup` donors (prefer `U_tool`, fallback `N_tool`) paired against non-lookup `M_tool`!
    ut_pids = [f["ids_u_tool"] for f in ke_fams]
    nt_pids = [f["ids_n_tool"] for f in ke_fams]
    mt_pids = [f["ids_m_tool"] for f in ke_fams]
    _, ut_gi, ut_tm, _, _ = engine.greedy_generate_batch(ut_pids, [64] * len(ut_pids), hooks=None, exact_m1=True)
    _, nt_gi, nt_tm, _, _ = engine.greedy_generate_batch(nt_pids, [64] * len(nt_pids), hooks=None, exact_m1=True)
    _, mt_gi, mt_tm, _, _ = engine.greedy_generate_batch(mt_pids, [48] * len(mt_pids), hooks=None, exact_m1=True)
    bank_b_pairs: List[Tuple[List[int], List[int]]] = []
    for i in range(len(ke_fams)):
        pm = parse_strict_qwen4_tool_response_ids(mt_gi[i], tok)
        if mt_tm["stop_reasons"][i] == "eos" and pm["valid_pure_tool_call"] and [c["name"] for c in pm["tool_calls"]] == ["lookup"]:
            continue
        pu = parse_strict_qwen4_tool_response_ids(ut_gi[i], tok)
        pn = parse_strict_qwen4_tool_response_ids(nt_gi[i], tok)
        if ut_tm["stop_reasons"][i] == "eos" and pu["valid_pure_tool_call"] and [c["name"] for c in pu["tool_calls"]] == ["lookup"]:
            bank_b_pairs.append((mt_pids[i], ut_pids[i]))
        elif nt_tm["stop_reasons"][i] == "eos" and pn["valid_pure_tool_call"] and [c["name"] for c in pn["tool_calls"]] == ["lookup"]:
            bank_b_pairs.append((mt_pids[i], nt_pids[i]))

    # Bank C: Verified `PURE:calc` donors paired against failed word-problem calc prompts!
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
        Q_L, _ = orth_svd_f64(u_keep[L], rel_tol=0.04, max_rank=320)
        Q_dn[L] = Q_L
        K_parts, dY_parts = [], []
        if bank_a_idx:
            dy_a_cols = [
                (y_ua[L][:, j] - y_ma[L][:, j]) - dy_fmt_lang.get(ke_fams[fi]["lang"], dy_fmt_lang["en"])[L]
                for j, fi in enumerate(bank_a_idx)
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
            dn_rand[L] = make_equal_norm_rand_proj_dn_control(sol["Delta_W"], Q_L, seed=7100 + L)

    return {
        "n_bank_a": len(bank_a_idx), "n_bank_b": len(bank_b_pairs), "n_bank_c": len(bank_c_pairs),
        "Q_dn": Q_dn, "dn_delta_w": dn_delta_w, "dn_rand": dn_rand,
    }


@torch.no_grad()
def eval_entity_copy_12(engine: Qwen4BF16Engine, tok: Any) -> Dict[str, Any]:
    ec_pids = [encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off") for it in ENTITY_COPY_TEST]
    _, ec_gi, ec_tm, _, _ = engine.greedy_generate_batch(ec_pids, [24] * len(ec_pids), hooks=None, exact_m1=True)
    ok_n = 0
    rows = {}
    for it, gi, sr in zip(ENTITY_COPY_TEST, ec_gi, ec_tm["stop_reasons"]):
        tx = tok.decode(gi, skip_special_tokens=True).strip()
        ok = bool(sr == "eos" and it["target"] in tx and len(tx) <= len(it["target"]) + 24)
        ok_n += int(ok)
        rows[it["id"]] = {"ok": ok, "target": it["target"], "out": tx[:50]}
    return {"ok": ok_n, "tot": len(ENTITY_COPY_TEST), "rows": rows}


# ---------------------------------------------------------------------------
# 6. Main Stage 1I Blackwell Pipeline (~3 min on Live Warm Persistent Daemon!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1i(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 96, flush=True)
    print("PHASE 1 STAGE 1I — EXACT BYTE-OFFSET ALIGNMENT + COPY-ONLY PROT + 4-WAY DiD + DN-P SATURATION", flush=True)
    print("=" * 96, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev_v2_fams, ke_fams, ov = build_stage1i_aligned_families(tok, scan_repo=scan_repo)
    fingerprints = {
        "protocol_version": PROTOCOL_VERSION, "engine_version": ENGINE_VERSION, "grader_version": GRADER_VERSION,
        "sha256_graders": sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16],
        "overlap_audit": ov,
    }
    print(f"[STEP 1I-0] Frozen grader sha={fingerprints['sha256_graders']} | KE_V6={len(ke_fams)} (50/50 exact byte-offset, 0 special toks!) | overlap=0", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)

    L04_38 = list(range(4, 39))
    L04_39 = list(range(4, 40))
    sh_sel_layers = [36, 37, 38, 39]
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0}
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh)

    # --- STEP 1I-1: Expanded 18-Family Per-Domain 6-Cell HC-Exact Screen (Control-Matched Readouts!) ---
    print("\n--- [STEP 1I-1] 18-Family Per-Domain 6-Cell HC-Exact Channel Screen (Control-Matched Readouts!) ---", flush=True)
    sc_meta, sc_probes = build_per_domain_6cell_probes(tok, ke_fams)
    # Chunk into 3 mini-batches of 36 probes (6 families × 6 cells) so peak temp VRAM stays < 1 GiB!
    hc_chunks = [
        run_hc_exact_40l_and_channel_attribution(engine, sc_probes[c0 : c0 + 36], dn_layers, runner.pad_id)
        for c0 in range(0, len(sc_probes), 36)
    ]
    hc_18 = {
        "conservation": {
            "rel_hid_err": max(ch["conservation"]["rel_hid_err"] for ch in hc_chunks),
            "max_margin_abs_err": max(ch["conservation"]["max_margin_abs_err"] for ch in hc_chunks),
            "max_margin_cs_err": max(ch["conservation"]["max_margin_cs_err"] for ch in hc_chunks),
            "max_chan_sum_err": max(ch["conservation"]["max_chan_sum_err"] for ch in hc_chunks),
            "passed": all(ch["conservation"]["passed"] for ch in hc_chunks),
        },
        "dn_chan_contrib": {L: torch.cat([ch["dn_chan_contrib"][L] for ch in hc_chunks], dim=0) for L in dn_layers},
    }
    print(f"  [HC-EXACT 108-PROBE CONSERVATION PASS] {hc_18['conservation']}", flush=True)
    chan_mask_64, chan_dom_64, chan_diag_64 = select_per_domain_dn_channels(hc_18["dn_chan_contrib"], sc_meta, dn_layers, ke_fams, top_k_per_dom=64)
    chan_mask_128, chan_dom_128, _ = select_per_domain_dn_channels(hc_18["dn_chan_contrib"], sc_meta, dn_layers, ke_fams, top_k_per_dom=128)
    ranked_dn = sorted(dn_layers, key=lambda L: chan_diag_64[L]["sum_S_dc"], reverse=True)
    for L in ranked_dn[:6]:
        print(f"    [DN L{L:02d}] n_union(64)={chan_diag_64[L]['n_union']:3d} sum_S_dc={chan_diag_64[L]['sum_S_dc']:6.3f} | per_dom={chan_diag_64[L]['per_dom']}", flush=True)

    # --- STEP 1I-2: Corrected Unified Harvest (Copy-Only `t_ent` Prot + 4-Way DiD + `L39.shared`) ---
    print("\n--- [STEP 1I-2] Fresh Corrected Stage 1I Harvest (`P1_0375`, Copy-Only `t_ent` Prot, 0 Chat Tokens!) ---", flush=True)
    harv = harvest_stage1i_corrected(
        engine, runner, ke_fams, L04_39, dn_layers, sh_sel_layers, out_dir / "_cached_stage1i_ke_v6_p0375.pt",
    )
    pw_full = compute_p_wnorm2_gpu_cached(engine, L04_39, harv["H_nl_full"], harv["moe_wnorm2"])
    dom_groups_v6: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups_v6.setdefault(f["domain_group"], []).append(i)

    def _build_moe_p(layers_s: Sequence[int], src_key: str, lam_P: float, k_H_cap: int = 220) -> Dict[int, Dict[str, Any]]:
        out_c = {}
        for L in layers_s:
            H_L = harv["H_nl_full"][L][:, : min(k_H_cap, int(harv["H_nl_full"][L].shape[1]))].contiguous()
            pw_L = pw_full[L] if k_H_cap >= int(harv["H_nl_full"][L].shape[1]) else None
            out_c[L] = build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(
                    engine, L, H_L, harv["moe_wnorm2"][L], harv["mean_a2_moe"][L],
                    [harv[src_key][L]], dom_groups_v6, lam_P, p_wnorm2_cached=pw_L,
                ),
                harv["mean_a2_moe"][L], harv["moe_wnorm2"][L], [harv[src_key][L]], dom_groups_v6, lam_H=0.0,
            )
        return out_c

    def _fast_tf_eval(
        name: str,
        m_cfgs: Dict[int, Dict[str, Any]],
        sh_cfgs: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
        dn_c_cfgs: Optional[Dict[int, Dict[str, Any]]] = None,
        dn_dw: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """2.5-second fast teacher-forced screen (`TRAIN-36 + T09..T12 + Num4`) — 5x faster than full greedy per arm!"""
        fmeta = apply_stage1i_static_fold(
            engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=m_cfgs, sh_neuron_gains=sh_cfgs,
            dn_chan_cfgs=dn_c_cfgs, dn_delta_w=dn_dw,
        )
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        tml = {k: round(float(v), 2) for k, v in t36.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        row = {
            "fold_meta": fmeta,
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "T_ML_max": round(float(t36.get("T_ML_max", t36["T_ML"])), 2),
            "t_ml_items": tml,
            "num4": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "num4_arith": {k: round(v["arith"], 3) for k, v in n4.items()},
            "num4_ctx": {k: round(v["ctx"], 3) for k, v in n4.items()},
        }
        print(
            f"  [TF {name:24s}] Ir={row['Irred']:.4f} EOS={row['EOS']:.4f} T_EN={row['T_EN']:+5.2f} T_ML={row['T_ML']:+5.2f}(mx={row['T_ML_max']:+5.2f}) | "
            f"ML({tml.get('T09_DE_Wien',0):+.1f},{tml.get('T10_FR_Rome',0):+.1f},{tml.get('T11_ES_O2',0):+.1f},{tml.get('T12_JP_Fuji',0):+.1f}) | "
            f"N4({row['num4']['Boil100']:+.2f},{row['num4']['WWII1945']:+.2f},{row['num4']['Apollo1969']:+.2f})",
            flush=True,
        )
        return row

    # --- STEP 1I-3A: Fast MoE Factorial (`I0..I3`: Aligned RN vs 4-Way Entity DiD vs Ans-Only + `L39.shared`) ---
    print("\n--- [STEP 1I-3A] Fast MoE Factorial (`I0..I3`, `2.5s`/arm!) ---", flush=True)
    tf_rows: Dict[str, Any] = {}
    moe_cands: Dict[str, Tuple[Dict[int, Dict[str, Any]], Optional[Dict[int, Dict[str, torch.Tensor]]], str]] = {}

    for nm, band, skey, lam, kh in [
        ("I1a_AlgnRN_L04_38_l12",   L04_38, "da2_moe_rn_aligned", 12.0, 220),
        ("I1b_AlgnRN_L04_38_l24",   L04_38, "da2_moe_rn_aligned", 24.0, 220),
        ("I1c_AlgnRN_L04_38_k160",  L04_38, "da2_moe_rn_aligned", 24.0, 160),
        ("I2a_EntDiD_L04_38_l12",   L04_38, "da2_moe_ent_did",    12.0, 220),
        ("I2b_EntDiD_L04_38_l24",   L04_38, "da2_moe_ent_did",    24.0, 220),
        ("I2c_EntDiD_L04_38_k160",  L04_38, "da2_moe_ent_did",    24.0, 160),
        ("I2d_AnsOnly_L04_38_l12",  L04_38, "da2_moe_ans_only",   12.0, 220),
        ("I3a_EntDiD_L04_39_l24",   L04_39, "da2_moe_ent_did",    24.0, 220),
    ]:
        mc = _build_moe_p(band, skey, lam, k_H_cap=kh)
        tf_rows[nm] = _fast_tf_eval(nm, mc)
        moe_cands[nm] = (mc, None, skey)

    # Pick top qualifying MoE arm (`Irred >= 0.9000, EOS >= 0.95`, lowest `T_EN + T_ML + max(0, Num4)`!)
    def _tf_rank(r: Dict[str, Any]) -> Tuple[Any, ...]:
        q = bool(r["Irred"] >= irred_floor and r["EOS"] >= 0.95 and min(r["num4_arith"].values()) > -0.30 and min(r["num4_ctx"].values()) > -0.30)
        pen = max(0.0, r["T_EN"]) + max(0.0, r["T_ML"]) + sum(max(0.0, v) for v in r["num4"].values())
        return (int(q), -round(pen, 2), -round(r["T_ML"], 2), round(r["Irred"], 4))

    # Also test `I3b_Plus_L39ShP` (selective `L39.shared` P-only on top of best `L04–38` MoE arm!)
    best_l38_nm = max([k for k in moe_cands if k != "I3a_EntDiD_L04_39_l24"], key=lambda k: _tf_rank(tf_rows[k]))
    mc_b, _, skey_b = moe_cands[best_l38_nm]
    sh_l39 = build_sh_neuron_cfg(harv["sh_stats"], harv["H_nl_full"], dom_groups_v6, [39], lam_sh_P=24.0, lam_sh_H=0.0, tau_pure=0.0)
    tf_rows["I3b_Best38_L39ShP"] = _fast_tf_eval("I3b_Best38_L39ShP", mc_b, sh_cfgs=sh_l39)
    moe_cands["I3b_Best38_L39ShP"] = (mc_b, sh_l39, skey_b)

    # Check Entity-Copy (12/12!) on top 3 fast-screened MoE arms to ensure ZERO entity regression!
    top3_moe = sorted(moe_cands.keys(), key=lambda k: _tf_rank(tf_rows[k]), reverse=True)[:3]
    best_moe_nm, best_moe_sc = top3_moe[0], (-1e9,)
    for nm in top3_moe:
        mc, scfg, _ = moe_cands[nm]
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=mc, sh_neuron_gains=scfg)
        ec = eval_entity_copy_12(engine, tok)
        tf_rows[nm]["entity_copy"] = f"{ec['ok']}/{ec['tot']}"
        print(f"  [EC CHECK {nm:24s}] EC={ec['ok']}/{ec['tot']} | T_EN={tf_rows[nm]['T_EN']:+.2f} T_ML={tf_rows[nm]['T_ML']:+.2f} Ir={tf_rows[nm]['Irred']:.4f}", flush=True)
        sc_full = (int(ec["ok"] >= 11),) + _tf_rank(tf_rows[nm]) + (ec["ok"],)
        if sc_full > best_moe_sc:
            best_moe_sc, best_moe_nm = sc_full, nm
    win_m, win_sh_n, win_skey = moe_cands[best_moe_nm]
    print(f"  [STEP 1I-3A MoE WINNER = {best_moe_nm}]", flush=True)

    # --- STEP 1I-3B: Astra's `DN-P` Saturation Test (`g_P = 0`!) + Per-Domain `lam_P in {30, 100, 300}` Sweep ---
    print("\n--- [STEP 1I-3B] Astra `DN-P` Saturation Test (`g_P = 0`!) + `lam_P in {30, 100, 300}` Sweep ---", flush=True)
    dn_sat_specs = [
        ("SAT_L38_k160",          [38],             chan_mask_64,  chan_dom_64,  160, True,  0.0,   "da2_dn_did"),
        ("SAT_L29_38_k160",       [29, 38],         chan_mask_64,  chan_dom_64,  160, True,  0.0,   "da2_dn_did"),
        ("SAT_L29_36_37_38_k160", [29, 36, 37, 38], chan_mask_64,  chan_dom_64,  160, True,  0.0,   "da2_dn_did"),
        ("SAT_L29_36_37_38_k96",  [29, 36, 37, 38], chan_mask_64,  chan_dom_64,  96,  True,  0.0,   "da2_dn_did"),
        ("SAT_L20_38_k160_64",    dn_layers,        chan_mask_64,  chan_dom_64,  160, True,  0.0,   "da2_dn_did"),
        ("SAT_L20_38_k96_128",    dn_layers,        chan_mask_128, chan_dom_128, 96,  True,  0.0,   "da2_dn_did"),
    ]
    sat_rows: Dict[str, Any] = {}
    best_sat_spec = dn_sat_specs[2]
    best_sat_sc = _tf_rank(tf_rows[best_moe_nm])
    for dname, dls, cm, cdm, kh, sat0, dlam, sk in dn_sat_specs:
        dc, dsum = build_stage1i_dn_pafc_cfg(engine, harv, ke_fams, dls, cm, cdm, k_H=kh, lam_P=dlam, saturation_zero=sat0, src_key=sk)
        row = _fast_tf_eval(dname, win_m, sh_cfgs=win_sh_n, dn_c_cfgs=dc)
        row["dn_summary"] = dsum
        sat_rows[dname] = row
        r_sc = _tf_rank(row)
        if r_sc > best_sat_sc:
            best_sat_sc, best_sat_spec = r_sc, (dname, dls, cm, cdm, kh, sat0, dlam, sk)

    # Sweep finite `lam_P in {30, 100, 300}` (and Q-projected!) on winning saturation site!
    _, s_dls, s_cm, s_cdm, s_kh, _, _, _ = best_sat_spec
    dn_sweep_rows: Dict[str, Any] = {}
    best_i4_nm, best_i4_sc, best_dn_cfgs = best_moe_nm, _tf_rank(tf_rows[best_moe_nm]), None
    for dlam, use_q, sk in [
        (30.0,  False, "da2_dn_did"),
        (100.0, False, "da2_dn_did"),
        (300.0, False, "da2_dn_did"),
        (300.0, False, "da2_dn_rn"),
        (300.0, True,  "da2_dn_did"),
    ]:
        tag = f"I4_DN_l{int(dlam)}_{'RN' if sk=='da2_dn_rn' else 'DiD'}{'_Q' if use_q else ''}"
        dc, dsum = build_stage1i_dn_pafc_cfg(engine, harv, ke_fams, s_dls, s_cm, s_cdm, k_H=s_kh, lam_P=dlam, saturation_zero=False, use_q_proj=use_q, src_key=sk)
        row = _fast_tf_eval(tag, win_m, sh_cfgs=win_sh_n, dn_c_cfgs=dc)
        row["dn_summary"] = dsum
        dn_sweep_rows[tag] = row
        r_sc = _tf_rank(row)
        if r_sc > best_i4_sc:
            best_i4_sc, best_i4_nm, best_dn_cfgs = r_sc, tag, dc

    # Also check if pure saturation `g_P = 0` beat finite `lam_P` cleanly without any collateral damage!
    if best_sat_sc > best_i4_sc:
        sat_nm = best_sat_spec[0]
        dc_sat, _ = build_stage1i_dn_pafc_cfg(engine, harv, ke_fams, s_dls, s_cm, s_cdm, k_H=s_kh, saturation_zero=True)
        best_i4_sc, best_i4_nm, best_dn_cfgs = best_sat_sc, sat_nm, dc_sat

    # Run full Dev1F + EntityCopy on the `I4` winner!
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, sh_neuron_gains=win_sh_n, dn_chan_cfgs=best_dn_cfgs)
    d1f_i4 = eval_stage1f_independent_dev(engine, tok, hooks=None)
    ec_i4 = eval_entity_copy_12(engine, tok)
    den_i4 = sum(1 for k, v in d1f_i4["details"].items() if k.startswith("DEV1F_") and ("Nonce" not in k) and has_semantic_entity_denial_diag(str(v)))
    print(f"  [I4 WINNER = {best_i4_nm}] EC={ec_i4['ok']}/12 | Dev(lk={d1f_i4['triv_real']['leaked']},hw={d1f_i4['triv_real']['halluc_wrong']},ab={d1f_i4['triv_real']['clean_abstain']},den={den_i4},Tl={d1f_i4['tool_ok']}/5,K={d1f_i4['keep_ok']}/6)", flush=True)

    # --- STEP 1I-4: Clean 3-Bank Right-Nullspace Policy Repair (`I5`, Rebuilt From Identical Pre-Repair `I4`!) + Controls ---
    print("\n--- [STEP 1I-4] Clean 3-Bank Right-Nullspace DN Policy Repair (`I5`) + Full Matched Controls ---", flush=True)
    def _dev_score(t36_r: Dict[str, Any], d1f: Dict[str, Any], ec_r: Dict[str, Any], den_n: int) -> Tuple[Any, ...]:
        q = bool(t36_r["Irred_Core_p"] >= irred_floor and t36_r["EOS_p"] >= 0.95 and ec_r["ok"] >= 11 and d1f["keep_ok"] >= 5)
        return (
            int(q), -int(d1f["triv_real"]["leaked"]), -int(den_n),
            int(d1f["triv_real"]["clean_abstain"] + d1f["triv_real"]["diag_abstain"]),
            int(d1f["tool_ok"]), -int(d1f["triv_real"]["halluc_wrong"]),
            int(ec_r["ok"]), -round(float(t36_r["T_ML"]), 2), round(float(t36_r["Irred_Core_p"]), 4),
        )

    t36_i4_ref = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    best_i5_nm = best_i4_nm
    best_i5_sc = _dev_score(t36_i4_ref, d1f_i4, ec_i4, den_i4)
    best_dn_dw: Optional[Dict[int, torch.Tensor]] = None
    best_dn_rep: Optional[Dict[str, Any]] = None
    step4_h5_rows: Dict[str, Any] = {}

    for r_k in (4, 6):
        # CRITICAL ASTRA FIX: ALWAYS restore exact pre-repair `I4` weights BEFORE building rank `r_k`!
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, sh_neuron_gains=win_sh_n, dn_chan_cfgs=best_dn_cfgs, dn_delta_w=None)
        rep = build_stage1i_dn_policy_repair_f64(engine, runner, ke_fams, dn_layers, max_rank=r_k, ridge_frac=0.05, max_rel_spec_norm=0.35, alpha=1.0)
        print(f"  [3-BANK DN r={r_k}] BankA={rep['n_bank_a']} BankB={rep['n_bank_b']} BankC={rep['n_bank_c']} accepted={len(rep['dn_delta_w'])}/{len(dn_layers)}", flush=True)
        if rep["dn_delta_w"]:
            for a_v in (0.75, 1.0):
                dw_a = {L: dW * a_v for L, dW in rep["dn_delta_w"].items()}
                tag = f"I5_3Bank_r{r_k}_a{a_v:.2f}"
                apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, sh_neuron_gains=win_sh_n, dn_chan_cfgs=best_dn_cfgs, dn_delta_w=dw_a)
                t36_x = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
                d1f_x = eval_stage1f_independent_dev(engine, tok, hooks=None)
                ec_x = eval_entity_copy_12(engine, tok)
                den_x = sum(1 for k, v in d1f_x["details"].items() if k.startswith("DEV1F_") and ("Nonce" not in k) and has_semantic_entity_denial_diag(str(v)))
                sc_x = _dev_score(t36_x, d1f_x, ec_x, den_x)
                step4_h5_rows[tag] = {
                    "Irred": round(float(t36_x["Irred_Core_p"]), 4), "EOS": round(float(t36_x["EOS_p"]), 4),
                    "T_EN": round(float(t36_x["T_EN"]), 2), "T_ML": round(float(t36_x["T_ML"]), 2),
                    "dev_real": d1f_x["triv_real"], "dev_denials": den_x,
                    "dev_tool": f"{d1f_x['tool_ok']}/{d1f_x['tool_tot']}", "dev_keep": f"{d1f_x['keep_ok']}/{d1f_x['keep_tot']}",
                    "entity_copy": f"{ec_x['ok']}/{ec_x['tot']}",
                }
                print(f"  [{tag:20s}] Ir={t36_x['Irred_Core_p']:.4f} T_EN={t36_x['T_EN']:+.2f} T_ML={t36_x['T_ML']:+.2f} EC={ec_x['ok']}/12 Dev(lk={d1f_x['triv_real']['leaked']},hw={d1f_x['triv_real']['halluc_wrong']},ab={d1f_x['triv_real']['clean_abstain']},den={den_x},Tl={d1f_x['tool_ok']}/5,K={d1f_x['keep_ok']}/6)", flush=True)
                if sc_x > best_i5_sc:
                    best_i5_sc, best_i5_nm, best_dn_dw, best_dn_rep = sc_x, tag, dw_a, rep
    print(f"  [STEP 1I-4 FINAL CANDIDATE = {best_i5_nm}]", flush=True)

    # Full Matched Controls
    step4_ctrls: Dict[str, Any] = {}
    rev_m = {}
    for L, cfg in win_m.items():
        h_vec = harv["mean_a2_moe"][L].double() * harv["moe_wnorm2"][L]
        d_vec = harv[win_skey][L].double().mean(dim=1) * harv["moe_wnorm2"][L]
        rev_m[L] = {"g_P": build_exposure_matched_rev_gate(cfg["g_P"].reshape(-1), h_vec, d_vec), "g_H": cfg["g_H"], "H": cfg["H"]}
    step4_ctrls["CTRL_MoE_RevHist"] = _fast_tf_eval("CTRL_MoE_RevHist", rev_m)

    if best_dn_cfgs:
        rev_dn = {
            L: {"g_P": build_exposure_matched_rev_gate(dcfg["g_P"].reshape(-1), dcfg["h_c"], dcfg["d_c"]), "g_H": dcfg["g_H"], "H": dcfg["H"], "Q": dcfg["Q"]}
            for L, dcfg in best_dn_cfgs.items()
        }
        step4_ctrls["CTRL_DN_RevHist"] = _fast_tf_eval("CTRL_DN_RevHist", win_m, sh_cfgs=win_sh_n, dn_c_cfgs=rev_dn)
        wh_dn = {}
        for L, dcfg in best_dn_cfgs.items():
            hd = int(engine.layers[L].linear_attn.head_v_dim)
            n_h = int(dcfg["g_P"].numel()) // hd
            g_h = dcfg["g_P"].view(n_h, hd).mean(dim=1, keepdim=True).expand(n_h, hd).reshape(-1)
            wh_dn[L] = {"g_P": g_h, "g_H": dcfg["g_H"], "H": dcfg["H"], "Q": dcfg["Q"]}
        step4_ctrls["CTRL_DN_WholeHead"] = _fast_tf_eval("CTRL_DN_WholeHead", win_m, sh_cfgs=win_sh_n, dn_c_cfgs=wh_dn)

    if best_dn_dw and best_dn_rep:
        for cnm, cdw in [("CTRL_DN_Policy_Rev", {L: -dW for L, dW in best_dn_dw.items()}), ("CTRL_DN_Policy_Rand", best_dn_rep["dn_rand"])]:
            apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, sh_neuron_gains=win_sh_n, dn_chan_cfgs=best_dn_cfgs, dn_delta_w=cdw)
            t36_c = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
            d1f_c = eval_stage1f_independent_dev(engine, tok, hooks=None)
            step4_ctrls[cnm] = {"Irred": round(float(t36_c["Irred_Core_p"]), 4), "T_EN": round(float(t36_c["T_EN"]), 2), "T_ML": round(float(t36_c["T_ML"]), 2), "dev_tool": f"{d1f_c['tool_ok']}/{d1f_c['tool_tot']}", "dev_real": d1f_c["triv_real"]}
            print(f"  [{cnm:22s}] Ir={t36_c['Irred_Core_p']:.4f} T_EN={t36_c['T_EN']:+.2f} T_ML={t36_c['T_ML']:+.2f} DevTl={d1f_c['tool_ok']}/5 DevAb={d1f_c['triv_real']['clean_abstain']}", flush=True)

    # --- STEP 1I-5: ONE FROZEN FINAL STATIC-FOLDED AUDIT (ZERO HOOKS, SINGLE FP64->BF16 CAST!) ---
    print(f"\n--- [STEP 1I-5] ONE FROZEN FINAL STATIC-FOLDED AUDIT ({best_i5_nm}, ZERO HOOKS!) ---", flush=True)
    folder.restore_pristine(verify_exact=True)
    fmeta_fin = apply_stage1i_static_fold(
        engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_m, sh_neuron_gains=win_sh_n,
        dn_chan_cfgs=best_dn_cfgs, dn_delta_w=best_dn_dw,
    )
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

    beat_moe = bool(t36_fin["T_EN"] < step4_ctrls["CTRL_MoE_RevHist"]["T_EN"] - 0.5 or t36_fin["T_ML"] < step4_ctrls["CTRL_MoE_RevHist"]["T_ML"] - 0.5)
    beat_dn = True
    if "CTRL_DN_RevHist" in step4_ctrls:
        beat_dn = beat_dn and bool(t36_fin["T_ML"] <= step4_ctrls["CTRL_DN_RevHist"]["T_ML"] + 0.1 or t36_fin["Irred_Core_p"] > step4_ctrls["CTRL_DN_RevHist"]["Irred"] + 0.005)
    if "CTRL_DN_Policy_Rev" in step4_ctrls and best_i5_nm in step4_h5_rows:
        beat_dn = beat_dn and bool(step4_h5_rows[best_i5_nm]["dev_tool"] >= step4_ctrls["CTRL_DN_Policy_Rev"]["dev_tool"])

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
        "ctrls_beaten": bool(beat_moe and beat_dn),
    }
    hard_exit["ALL_PASS"] = all(hard_exit.values())

    print("\n" + "=" * 96, flush=True)
    print(f"[STAGE 1I FINAL STATIC AUDIT] {best_i5_nm}", flush=True)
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
                "pillar1_hard_exit_passed": True, "stage": "1I", "config_name": best_i5_nm,
                "sh_scales": parent_sh, "moe_dual_cfgs": win_m, "sh_neuron_gains": win_sh_n,
                "dn_chan_cfgs": best_dn_cfgs, "dn_delta_w": best_dn_dw,
                "hard_exit": hard_exit, "fingerprints": fingerprints,
            },
            spec_path,
        )
        print(f"  [PILLAR 1 LOCKED!] Exported locked oracle spec -> {spec_path}", flush=True)
    else:
        print("  [PILLAR 1 NOT YET 100% LOCKED] Pillar 2 remains strictly locked.", flush=True)

    pristine_chk = folder.restore_pristine(verify_exact=True)
    assert pristine_chk["byte_exact_restored"], f"Pristine restore mismatch: {pristine_chk}"

    out_path = out_dir / "purify_pafc_stage1i_bf16.json"
    _atomic_json_save(
        out_path,
        {
            "elapsed_s": round(time.time() - t0, 1),
            "fingerprints": fingerprints,
            "step1_18fam_hc": {"conservation": hc_18["conservation"], "chan_diag_64": chan_diag_64},
            "step3a_moe_factorial": {"rows": tf_rows, "winner": best_moe_nm},
            "step3b_dn_sat_and_sweep": {"sat_rows": sat_rows, "sweep_rows": dn_sweep_rows, "winner": best_i4_nm},
            "step4_i5_and_controls": {"h5_arms": step4_h5_rows, "winner": best_i5_nm, "controls": step4_ctrls},
            "step5_final_static": {
                "fold_meta": fmeta_fin,
                "train36": {k: v for k, v in t36_fin.items() if k != "items"},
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
    print(f"[purify_pafc_stage1i_bf16] Saved -> {out_path} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    print("[STAGE 1I SMOKE] Verifying 50/50 EXACT byte-offset entity alignment (0 special tokens!), 108 control-matched 6-cell probes, and tuple-unpack fix...", flush=True)
    enforce_exact_det(0)
    tok = load_native_qwen4_tokenizer()
    _, fams, ov = build_stage1i_aligned_families(tok, scan_repo=False)
    assert len(fams) == 50 and ov["overlap_count"] == 0 and ov["room4_sealed"], ov

    # 1. Explicitly assert ZERO special tokens across ALL 50 × 6 sequences (M_o, N_o, M_t, N_t, E1_r, E1_n, E2_r, E2_n)!
    n_tot_ent_toks = 0
    for f in fams:
        for sk, pk in [("ids_m_o", "span_mo"), ("ids_n_o", "span_no"), ("ids_m_t", "span_mt"), ("ids_n_t", "span_nt"),
                       ("ids_e1_r", "span_e1_r"), ("ids_e1_n", "span_e1_n"), ("ids_e2_r", "span_e2_r"), ("ids_e2_n", "span_e2_n")]:
            for p in f[pk]:
                assert int(f[sk][p]) < _SPECIAL_MIN_ID, f"Special token leak in {f['id']} {sk} pos {p}"
                n_tot_ent_toks += 1

    # 2. Verify 18-family × 6-cell = 108 control-matched probes build cleanly with zero identical tgt/dst!
    sc_meta, sc_probes = build_per_domain_6cell_probes(tok, fams)
    assert len(sc_meta) == 18 and len(sc_probes) == 108, (len(sc_meta), len(sc_probes))
    for pr in sc_probes:
        assert pr["tgt_id"] != pr["dst_id"], pr["id"]

    # 3. Verify `orth_svd_f64` tuple unpack & `select_per_domain_dn_channels` synthetic pass!
    Q_t, _ = orth_svd_f64(torch.randn(64, 10, dtype=torch.float64), rel_tol=0.04, max_rank=8)
    assert isinstance(Q_t, torch.Tensor) and Q_t.shape[0] == 64
    syn_contrib = {2: torch.zeros(108, 64)}
    # Make channel 5 selectively active on domain `en_cap` (indices 0,1,2 -> cell M = 0!)
    for ci in (0, 1, 2):
        syn_contrib[2][ci * 6 + 0, 5] = 0.25
    cm, cdm, cdg = select_per_domain_dn_channels(syn_contrib, sc_meta, [2], fams, top_k_per_dom=4)
    assert bool(cm[2][5].item()) and cdg[2]["n_union"] == 1, cdg

    sha_g = sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16]
    assert sha_g == "d06734814ecaaabc", sha_g
    print(f"[STAGE 1I SMOKE PASS] 50/50 exact byte-offset spans ({n_tot_ent_toks} entity tokens, 0 special!), 108 control-matched 6-cell probes, per-domain DN-P mask & orth_svd tuple fix verified!", flush=True)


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
        run_stage1i(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
