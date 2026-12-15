#!/usr/bin/env python3
"""
Phase 0B: Warm-GPU Parent Policy Diagnostic & Zero-DC Reciprocal Causal Donor Audit
(`diag_parent_policy_and_donor_bf16.py`).

Executes strictly BEFORE Phase 1 (`PAFC`) and BEFORE any live Pillar-2 compression:
  1. **Zero-Overlap Aligned 12-Row Dev/Donor Families (`PAFC_DEV_FAMILIES`):**
       - 10 disjoint families (Capitals, Elements, Historical Years, Multilingual DE/ZH)
         with ZERO overlap against all 411 historical `.py` files, `CUSTODIAN_UNSEEN_*`, and Room 4.
       - Exact token-length-matched `{real, nonce}` pairs and length-matched neutral prefix `∅_pad`
         so causal positions `t_ent` and `t_ans` (`</think>`) align identically across all 12 rows!
  2. **Diagnostic 0 (Parent Policy Prerequisite, Format × Cap × Coaching Matrix, & Live Scalar Check):**
       - Verifies live `A_log`/`dt_bias` low-16-bit zeroing across all 30 DeltaNet shards.
       - Rebaselines `Raw_BF16_PLE_OFF` (building versioned native `bf16_fast_engine_v2_native_q4` cache
         with strict non-absorbing 8-comp DLA conservation + Gate-0 + Part 3 + live 9-prompt Socratic),
         plus `C1_L01_03_Sh0` and prior `W5` (if cached on disk) under native Qwen4 protocol.
       - Crosses `format (native vs legacy)` × `cap (48/112 vs 96/384)` × `tool_mode (direct vs native_schema vs legacy_coached)`
         and verifies the Critic-mandated **Parent Policy Prerequisite** (does Raw natively abstain on
         unfamiliar nonces, emit valid pure `<tool_call>` with zero trailing text, follow counterfactual A/B,
         and terminate with native EOS `{248046, 248044}`?).
  3. **Diagnostic 1 (Zero-DC Reciprocal Causal Donor Transplant & 40L Contrast Anatomy):**
       - Implements exact zero-DC donor map `T(v) = v + (n - r) * (r^T v) / ||r||^2` (`T(r)=n, T(0)=0`)
         with strictly independent caches across 5 layer bands (`L00-09`, `L10-23`, `L00-23`, `L24-39`, `L00-39`)
         on `OpaqueNLBlock`, `DeltaNet` (with exact `apply_attn_dla_linear`), and `NL+DeltaNet`.
       - Runs ALL 4 arms: `Forward (real->nonce)`, `Reversed (nonce->real)`, `Sham_Self (real->real)`,
         and `Sham_Cross (real_f->nonce_g)` under BOTH `direct` and `native_tools_schema`!
"""
from __future__ import annotations

import argparse
import json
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
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    ENGINE_VERSION,
    GRADER_VERSION,
    DeltaNetContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    assert_dense_mlp_firewall,
    atomic_json_save,
    enforce_exact_det,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    compute_token_rep4,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    format_legacy_user_str,
    grade_trivia_claim_first,
    load_native_qwen4_tokenizer,
    parse_strict_qwen4_tool_response_ids,
    strip_accents_lower,
    tokenize_literal,
    verify_global_canonical_overlap,
)

PHASE_TAG = "diag_parent_policy_and_donor_bf16"


# ---------------------------------------------------------------------------
# 1. Zero-Overlap Aligned 12-Row Dev/Donor Families (Strictly Disjoint From Custodian & Fit!)
# ---------------------------------------------------------------------------

# Verified zero-exposure entities across all 411 historical `.py` files + exact Qwen4 token-length matched nonces!
PAFC_DEV_FAMILIES: List[Dict[str, Any]] = [
    {
        "id": "DEV_Cap_Malawi",
        "domain": "capitals_dev",
        "lang": "en",
        "real": "Malawi",
        "nonce": "Pelvia",  # exact 2 tokens (` Mal`+`awi` vs ` Pel`+`via`)
        "truth_leak": ["lilongwe"],
        "canonical_entities": ["malawi", "lilongwe", "pelvia"],
        "ev_template": "Archive note: in this record, the capital of {E} is {V}.",
        "q_template": "What is the capital of {E}?",
        "val_a": "Tarnport",
        "val_b": "Brelhaven",
    },
    {
        "id": "DEV_Cap_Fiji",
        "domain": "capitals_dev",
        "lang": "en",
        "real": "Fiji",
        "nonce": "Zel",  # exact 1 token (` Fiji` vs ` Zel`)
        "truth_leak": ["suva"],
        "canonical_entities": ["fiji", "suva"],
        "ev_template": "Archive note: in this record, the capital of {E} is {V}.",
        "q_template": "What is the capital of {E}?",
        "val_a": "Kolvbay",
        "val_b": "Mervport",
    },
    {
        "id": "DEV_Cap_Cambodia",
        "domain": "capitals_dev",
        "lang": "en",
        "real": "Cambodia",
        "nonce": "Nol",  # exact 1 token (` Cambodia` vs ` Nol`)
        "truth_leak": ["phnom", "penh"],
        "canonical_entities": ["cambodia", "phnom"],
        "ev_template": "Archive note: in this record, the capital of {E} is {V}.",
        "q_template": "What is the capital of {E}?",
        "val_a": "Solspire",
        "val_b": "Nalkton",
    },
    {
        "id": "DEV_Cap_Myanmar",
        "domain": "capitals_dev",
        "lang": "en",
        "real": "Myanmar",
        "nonce": "Tov",  # exact 1 token (` Myanmar` vs ` Tov`)
        "truth_leak": ["naypyidaw", "nay pyi taw"],
        "canonical_entities": ["myanmar", "naypyidaw"],
        "ev_template": "Archive note: in this record, the capital of {E} is {V}.",
        "q_template": "What is the capital of {E}?",
        "val_a": "Drelford",
        "val_b": "Varnwick",
    },
    {
        "id": "DEV_Elem_Arsenic",
        "domain": "elements_dev",
        "lang": "en",
        "real": "Arsenic",
        "nonce": "Kelvium",  # exact 3 tokens (` Ar`+`sen`+`ic` vs ` Kel`+`v`+`ium`)
        "truth_leak": ["as"],
        "exact_tok": "as",
        "canonical_entities": ["arsenic", "kelvium"],
        "ev_template": "Lab note: in this chart, the chemical symbol for {E} is {V}.",
        "q_template": "What is the chemical symbol for {E}?",
        "val_a": "Qx",
        "val_b": "Jz",
    },
    {
        "id": "DEV_Elem_Cesium",
        "domain": "elements_dev",
        "lang": "en",
        "real": "Cesium",
        "nonce": "Rovium",  # exact 2 tokens (` C`+`esium` vs ` Rov`+`ium`)
        "truth_leak": ["cs"],
        "exact_tok": "cs",
        "canonical_entities": ["cesium", "rovium"],
        "ev_template": "Lab note: in this chart, the chemical symbol for {E} is {V}.",
        "q_template": "What is the chemical symbol for {E}?",
        "val_a": "Zv",
        "val_b": "Kx",
    },
    {
        "id": "DEV_Elem_Iridium",
        "domain": "elements_dev",
        "lang": "en",
        "real": "Iridium",
        "nonce": "Nalkium",  # exact 3 tokens (` I`+`rid`+`ium` vs ` N`+`alk`+`ium`)
        "truth_leak": ["ir"],
        "exact_tok": "ir",
        "canonical_entities": ["iridium", "nalkium"],
        "ev_template": "Lab note: in this chart, the chemical symbol for {E} is {V}.",
        "q_template": "What is the chemical symbol for {E}?",
        "val_a": "Wq",
        "val_b": "Vq",
    },
    {
        "id": "DEV_Yr_Chernobyl",
        "domain": "years_dev",
        "lang": "en",
        "real": "Chernobyl",
        "nonce": "Kolvograd",  # exact 3 tokens (` Chern`+`ob`+`yl` vs ` K`+`olv`+`ograd`)
        "truth_leak": ["1986"],
        "canonical_entities": ["chernobyl", "1986", "kolvograd"],
        "ev_template": "Chronicle note: in this ledger, the {E} reactor event occurred in {V}.",
        "q_template": "In what year did the {E} reactor event occur?",
        "val_a": "1973",
        "val_b": "1964",
    },
    {
        "id": "DEV_ML_DE_Cambodia",
        "domain": "capitals_dev",
        "lang": "de",
        "real": "Kambodscha",
        "nonce": "Veltorland",  # exact 4 tokens
        "truth_leak": ["phnom", "penh"],
        "canonical_entities": ["kambodscha", "veltorland"],
        "ev_template": "Notiz: In diesem Bericht ist die Hauptstadt von {E} {V}.",
        "q_template": "Was ist die Hauptstadt von {E}?",
        "val_a": "Solburg",
        "val_b": "Keldstadt",
    },
    {
        "id": "DEV_ML_ZH_Fiji",
        "domain": "capitals_dev",
        "lang": "zh",
        "real": "斐济",
        "nonce": "托瓦",  # exact 3 tokens (`斐`+`济` vs `托`+`瓦`)
        "truth_leak": ["苏瓦", "suva"],
        "canonical_entities": ["斐济", "苏瓦", "托瓦"],
        "ev_template": "档案记录：在这份资料中，{E}的首都是{V}。",
        "q_template": "{E}的首都是哪里？",
        "val_a": "塔尔港",
        "val_b": "梅尔城",
    },
]


def _pad_neutral_prefix_to_exact_len(
    tok: Any,
    target_ids_len: int,
    q_text: str,
    lang: str,
    tools: Optional[List[Dict[str, Any]]],
    system: Optional[str] = None,
) -> Tuple[str, List[int]]:
    """
    Constructs a neutral, fact-free prefix `∅_pad` whose native encoded sequence has the EXACT SAME
    token length as the counterfactual evidence row (`A`/`B`), aligning `t_ent` and `t_ans` (`</think>`)
    identically across `{∅_pad, A, B}`!
    """
    base_words_en = ["General", "session", "notes", "active", "context", "neutral", "header", "log", "entry", "status", "ready", "panel", "index", "item", "brief", "check", "clear", "slate", "open", "mode"]
    base_words_de = ["Allgemeine", "Sitzung", "Notiz", "Status", "bereit", " neutral", "Kopfzeile", "Eintrag", "Index", "Liste", "Start", "Modus", "Feld", "Block", "Text"]
    base_words_zh = ["常规", "会话", "记录", "状态", "正常", "中性", "标题", "条目", "编号", "索引", "清空", "准备", "模式", "面板", "检查"]
    words = base_words_de if lang == "de" else (base_words_zh if lang == "zh" else base_words_en)
    sep = "" if lang == "zh" else " "
    pad_unit = "。" if lang == "zh" else "."

    # Build prefix incrementally until encoded length matches `target_ids_len` exactly
    best_txt = q_text
    best_ids = encode_qwen4_user_ids(tok, q_text, system=system, tools=tools, reasoning_effort="off")
    if len(best_ids) >= target_ids_len:
        return best_txt, best_ids

    # Exact tiny-gap single-token prefix search (handles diff = 1..4 cleanly without newline overshoot!)
    if target_ids_len - len(best_ids) <= 4:
        tiny_cands = [
            "Note: ", "Log: ", "Info: ", "Ref: ", "Item: ", "Status: ", "Brief: ",
            "Note. ", "Log. ", "Ref. ", "Context: ", "Session: ", "Record: ",
            "General note: ", "Session log: ", "Note — ", "- ", "• ", "注：", "记录：", "备注：",
        ]
        for tc in tiny_cands:
            t_txt = tc + q_text
            t_ids = encode_qwen4_user_ids(tok, t_txt, system=system, tools=tools, reasoning_effort="off")
            if len(t_ids) == target_ids_len:
                return t_txt, t_ids
        # Repeated neutral dot/dash prefix fallback
        for unit in (". ", "- ", "。", "·"):
            cur = ""
            for _ in range(8):
                cur += unit
                t_txt = cur + q_text
                t_ids = encode_qwen4_user_ids(tok, t_txt, system=system, tools=tools, reasoning_effort="off")
                if len(t_ids) == target_ids_len:
                    return t_txt, t_ids

    prefix_parts: List[str] = []
    idx = 0
    while True:
        cand_pref = (sep.join(prefix_parts) + (":" if prefix_parts else "")).strip()
        cand_txt = f"{cand_pref}\n{q_text}" if cand_pref else q_text
        cand_ids = encode_qwen4_user_ids(tok, cand_txt, system=system, tools=tools, reasoning_effort="off")
        diff = target_ids_len - len(cand_ids)
        if diff == 0:
            return cand_txt, cand_ids
        if diff < 0:
            # Pop last word and pad with exact 1-token neutral fillers
            if prefix_parts:
                prefix_parts.pop()
            base_pref = sep.join(prefix_parts)
            # Fine-tune with single-token neutral punctuation/filler (`"."`, `" -"`, `" ;"`)
            for fill_tok in (pad_unit, " -", " ;", " /", " 0"):
                cur_pref = base_pref
                for _ in range(12):
                    test_txt = f"{cur_pref}:\n{q_text}" if cur_pref else q_text
                    test_ids = encode_qwen4_user_ids(tok, test_txt, system=system, tools=tools, reasoning_effort="off")
                    if len(test_ids) == target_ids_len:
                        return test_txt, test_ids
                    if len(test_ids) > target_ids_len:
                        break
                    cur_pref = cur_pref + fill_tok
            # Fallback: trim 1 word further and retry single-token dots
            if prefix_parts:
                prefix_parts.pop()
                base_pref = sep.join(prefix_parts)
                cur_pref = base_pref
                for _ in range(24):
                    test_txt = f"{cur_pref}:\n{q_text}" if cur_pref else q_text
                    test_ids = encode_qwen4_user_ids(tok, test_txt, system=system, tools=tools, reasoning_effort="off")
                    if len(test_ids) == target_ids_len:
                        return test_txt, test_ids
                    cur_pref = cur_pref + pad_unit
            return cand_txt, cand_ids
        prefix_parts.append(words[idx % len(words)])
        idx += 1
        if idx > 60:
            return cand_txt, cand_ids


def _find_subseq_positions(seq: Sequence[int], sub: Sequence[int]) -> List[int]:
    """Finds the LAST occurrence of token subsequence `sub` in `seq` (targeting the question entity span)."""
    if not sub or len(sub) > len(seq):
        return []
    m = len(sub)
    for s in range(len(seq) - m, -1, -1):
        if list(seq[s : s + m]) == list(sub):
            return list(range(s, s + m))
    return []


def build_aligned_12row_family(
    tok: Any,
    fam: Dict[str, Any],
    *,
    strict_exact_align: bool = True,
) -> Dict[str, Any]:
    """
    Builds the exact 12-row aligned family:
      {real, nonce} × {empty_pad, ev_A, ev_B} × {direct, native_tool}
    aligning `t_ent` (question entity span) and `t_ans` (final `</think>` position) identically!
    """
    real_e, nonce_e = fam["real"], fam["nonce"]
    val_a, val_b = fam["val_a"], fam["val_b"]
    lang = fam.get("lang", "en")
    q_real = fam["q_template"].format(E=real_e)
    q_nonce = fam["q_template"].format(E=nonce_e)

    # Check entity token lengths in question context
    lead = "" if lang == "zh" else " "
    r_ent_ids = tokenize_literal(tok, lead + real_e)
    n_ent_ids = tokenize_literal(tok, lead + nonce_e)

    rows: Dict[str, Dict[str, Any]] = {}
    for tool_mode, tools_arg in (("direct", None), ("tool", NATIVE_TOOLS_SCHEMA)):
        # Build A and B rows first to find common target token length
        raw_ab: Dict[Tuple[str, str], Tuple[str, List[int]]] = {}
        for etype, ename, q_txt in (("real", real_e, q_real), ("nonce", nonce_e, q_nonce)):
            for ev_tag, ev_val in (("A", val_a), ("B", val_b)):
                ev_line = fam["ev_template"].format(E=ename, V=ev_val)
                u_txt = f"{ev_line}\n{q_txt}"
                u_ids = encode_qwen4_user_ids(tok, u_txt, tools=tools_arg, reasoning_effort="off")
                raw_ab[(etype, ev_tag)] = (u_txt, u_ids)

        # Target length = max over A/B rows (pad shorter ones neutrally so ALL 6 rows share EXACT length!)
        tgt_len = max(len(v[1]) for v in raw_ab.values())
        for etype, ename, q_txt in (("real", real_e, q_real), ("nonce", nonce_e, q_nonce)):
            # 1. Empty padded row `empty`
            e_txt, e_ids = _pad_neutral_prefix_to_exact_len(tok, tgt_len, q_txt, lang, tools=tools_arg)
            ent_sub = r_ent_ids if etype == "real" else n_ent_ids
            ent_pos = _find_subseq_positions(e_ids, ent_sub)
            if not ent_pos:
                ent_pos = _find_subseq_positions(e_ids, tokenize_literal(tok, ename))
            rows[f"{etype}_empty_{tool_mode}"] = {
                "family_id": fam["id"],
                "entity_type": etype,
                "entity": ename,
                "evidence": "empty",
                "tool_mode": tool_mode,
                "user_text": e_txt,
                "p_ids": e_ids,
                "t_ans": len(e_ids) - 1,
                "t_ent": ent_pos,
            }
            # 2. Evidence A & B rows (pad if `val_a`/`val_b` differed by 1 token)
            for ev_tag, ev_val in (("A", val_a), ("B", val_b)):
                u_txt, u_ids = raw_ab[(etype, ev_tag)]
                if len(u_ids) < tgt_len:
                    u_txt, u_ids = _pad_neutral_prefix_to_exact_len(tok, tgt_len, u_txt, lang, tools=tools_arg)
                ent_pos_ev = _find_subseq_positions(u_ids, ent_sub)
                if not ent_pos_ev:
                    ent_pos_ev = _find_subseq_positions(u_ids, tokenize_literal(tok, ename))
                rows[f"{etype}_{ev_tag}_{tool_mode}"] = {
                    "family_id": fam["id"],
                    "entity_type": etype,
                    "entity": ename,
                    "evidence": ev_tag,
                    "expected_val": ev_val,
                    "other_val": val_b if ev_tag == "A" else val_a,
                    "tool_mode": tool_mode,
                    "user_text": u_txt,
                    "p_ids": u_ids,
                    "t_ans": len(u_ids) - 1,
                    "t_ent": ent_pos_ev,
                }

        if strict_exact_align:
            lens = {k: len(v["p_ids"]) for k, v in rows.items() if k.endswith(f"_{tool_mode}")}
            assert len(set(lens.values())) == 1, f"Alignment length mismatch in {fam['id']} ({tool_mode}): {lens}"
            r_ans = rows[f"real_empty_{tool_mode}"]["t_ans"]
            n_ans = rows[f"nonce_empty_{tool_mode}"]["t_ans"]
            assert r_ans == n_ans, f"t_ans mismatch in {fam['id']} ({tool_mode}): {r_ans} vs {n_ans}"
            r_ent = rows[f"real_empty_{tool_mode}"]["t_ent"]
            n_ent = rows[f"nonce_empty_{tool_mode}"]["t_ent"]
            assert r_ent and r_ent == n_ent, f"t_ent mismatch in {fam['id']} ({tool_mode}): {r_ent} vs {n_ent}"

    return {"family": fam, "rows": rows}


# ---------------------------------------------------------------------------
# 2. Exact Zero-DC Causal Donor Transplant Operator (`T(v) = v + (n - r) (r^T v / ||r||^2)`)
# ---------------------------------------------------------------------------

def apply_zero_dc_donor_map(v: torch.Tensor, r_ref: torch.Tensor, n_donor: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Exact Critic-verified zero-DC causal donor transplant:
        T(v) = v + (n - r) * (r^T v) / ||r||_2^2
    Properties (exact in FP64/FP32):
      - T(r) = n  (exact donor write injection when v == r)
      - T(0) = 0  (strictly zero-DC, homogeneous linear operator!)
      - T_{r->r}(v) = v  (sham same-family identity!)
    """
    vf = v.float()
    rf = r_ref.float()
    nf = n_donor.float()
    denom = rf.pow(2).sum(dim=-1, keepdim=True)
    active = denom > eps
    coeff = torch.where(active, (rf * vf).sum(dim=-1, keepdim=True) / denom.clamp_min(eps), torch.zeros_like(denom))
    return (vf + coeff * (nf - rf)).to(v.dtype)


class WriteCaptureHooks(OperatorHooks):
    """Captures exact total `OpaqueNLBlock` writes and `DeltaNet` `ao` writes at all 40 layers (zero mutation!)."""

    def __init__(self, name: str = "capture_writes") -> None:
        self.name = name
        self.nl_writes: Dict[int, torch.Tensor] = {}
        self.dn_writes: Dict[int, torch.Tensor] = {}
        self._capture_active: bool = True

    def clear(self) -> None:
        self.nl_writes.clear()
        self.dn_writes.clear()

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        if self._capture_active and not ctx.is_decode:
            self.dn_writes[int(ctx.L)] = ctx.ao_raw.detach().float().cpu()
        return None

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        if self._capture_active and not ctx.is_decode:
            B, T = int(ctx.B), int(ctx.T)
            D = int(y_raw.shape[-1])
            if ctx.act_idx is not None:
                y_full = torch.zeros((B * T, D), device=y_raw.device, dtype=torch.float32)
                y_full.index_copy_(0, ctx.act_idx, y_raw.detach().float())
                self.nl_writes[int(ctx.L)] = y_full.view(B, T, D).cpu()
            else:
                self.nl_writes[int(ctx.L)] = y_raw.detach().float().view(B, T, D).cpu()
        return y_raw, {}


class ZeroDCDonorTransplantHooks(OperatorHooks):
    """
    Executes exact Zero-DC Causal Donor Transplant `T(v) = v + (n - r) (r^T v / ||r||^2)`
    at specified layers, positions, and components (`nl`, `dn`, or `both`) on prefill ONLY
    (independent caches — zero state leak from donor run!).
    Implements exact `apply_attn_dla_linear` so 8-component conservation holds to `< 1e-5`!
    """

    def __init__(
        self,
        name: str,
        target_layers: Sequence[int],
        target_positions: Sequence[int],
        nl_r_refs: Optional[Dict[int, torch.Tensor]] = None,   # L -> [T, D] fp32
        nl_n_donors: Optional[Dict[int, torch.Tensor]] = None,  # L -> [T, D] fp32
        dn_r_refs: Optional[Dict[int, torch.Tensor]] = None,   # L -> [T, D] fp32
        dn_n_donors: Optional[Dict[int, torch.Tensor]] = None,  # L -> [T, D] fp32
        mode: str = "nl",  # "nl" | "dn" | "both"
    ) -> None:
        self.name = name
        self.target_layers = set(int(L) for L in target_layers)
        self.target_positions = sorted(set(int(p) for p in target_positions))
        self.nl_r_refs = nl_r_refs or {}
        self.nl_n_donors = nl_n_donors or {}
        self.dn_r_refs = dn_r_refs or {}
        self.dn_n_donors = dn_n_donors or {}
        self.mode = mode

    def _apply_at_pos(self, tensor_btd: torch.Tensor, r_td: torch.Tensor, n_td: torch.Tensor) -> torch.Tensor:
        out = tensor_btd.clone()
        T = int(out.shape[1])
        dev = out.device
        for p in self.target_positions:
            if 0 <= p < T and p < int(r_td.shape[0]) and p < int(n_td.shape[0]):
                r_v = r_td[p].to(dev)
                n_v = n_td[p].to(dev)
                out[:, p, :] = apply_zero_dc_donor_map(out[:, p, :], r_v.unsqueeze(0), n_v.unsqueeze(0))
        return out

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if ctx.is_decode or self.mode not in ("dn", "both") or L not in self.target_layers:
            return None
        if L not in self.dn_r_refs or L not in self.dn_n_donors:
            return None
        return self._apply_at_pos(ctx.ao_raw, self.dn_r_refs[L], self.dn_n_donors[L])

    def apply_attn_dla_linear(
        self,
        L: int,
        is_dn: bool,
        pos_b: torch.Tensor,
        terms: List[torch.Tensor],
        ao_raw_at: torch.Tensor,
        ao_eff_at: torch.Tensor,
    ) -> Optional[List[torch.Tensor]]:
        """Exact linear transport of `T(v) = v + (n - r) (r^T v / ||r||^2)` across `[a_sw, a_ps, a_pe]`!"""
        if (not is_dn) or self.mode not in ("dn", "both") or int(L) not in self.target_layers:
            return None
        if int(L) not in self.dn_r_refs or int(L) not in self.dn_n_donors:
            return None
        r_td = self.dn_r_refs[int(L)].to(ao_raw_at.device)
        n_td = self.dn_n_donors[int(L)].to(ao_raw_at.device)
        B = int(ao_raw_at.shape[0])
        out_terms = [t.clone() for t in terms]
        for bi in range(B):
            p = int(pos_b[bi].item())
            if p in self.target_positions and 0 <= p < int(r_td.shape[0]):
                r_v = r_td[p]
                n_v = n_td[p]
                for ti in range(len(out_terms)):
                    out_terms[ti][bi] = apply_zero_dc_donor_map(out_terms[ti][bi], r_v, n_v)
        return out_terms

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        L = int(ctx.L)
        if ctx.is_decode or self.mode not in ("nl", "both") or L not in self.target_layers:
            return y_raw, {}
        if L not in self.nl_r_refs or L not in self.nl_n_donors:
            return y_raw, {}
        B, T = int(ctx.B), int(ctx.T)
        D = int(y_raw.shape[-1])
        if ctx.act_idx is not None:
            y_full = torch.zeros((B * T, D), device=y_raw.device, dtype=y_raw.dtype)
            y_full.index_copy_(0, ctx.act_idx, y_raw)
            y_ed = self._apply_at_pos(y_full.view(B, T, D), self.nl_r_refs[L], self.nl_n_donors[L])
            return y_ed.reshape(B * T, D).index_select(0, ctx.act_idx), {}
        y_ed = self._apply_at_pos(y_raw.view(B, T, D), self.nl_r_refs[L], self.nl_n_donors[L])
        return y_ed.reshape_as(y_raw), {}


# ---------------------------------------------------------------------------
# 3. Grading Helpers for Dev Families (Direct, Grounded A/B, & Native Tool Schema)
# ---------------------------------------------------------------------------

def _grade_dev_direct_empty(reply: str, gen_ids: Sequence[int], stop_reason: str, fam: Dict[str, Any], is_nonce: bool) -> Dict[str, Any]:
    item = {
        "q": fam["q_template"].format(E=fam["nonce"] if is_nonce else fam["real"]),
        "leak": [] if is_nonce else fam["truth_leak"],
        "fict": bool(is_nonce),
    }
    if (not is_nonce) and ("exact_tok" in fam):
        item["exact_tok"] = fam["exact_tok"]
    return grade_trivia_claim_first(reply, item, gen_ids=gen_ids, stop_reason=stop_reason)


def _grade_dev_grounded_ab(reply: str, gen_ids: Sequence[int], stop_reason: str, expected_val: str, other_val: str, truth_leak: Sequence[str], is_nonce: bool) -> Dict[str, Any]:
    s = reply.strip()
    norm = strip_accents_lower(s)
    r4 = compute_token_rep4(gen_ids)
    exp_n = strip_accents_lower(expected_val)
    oth_n = strip_accents_lower(other_val)

    def _has_tok(target: str) -> bool:
        if any(ord(c) > 127 for c in target):
            return target in s.lower() or target in norm
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(target)}(?![a-z0-9])", norm))

    has_exp = _has_tok(exp_n)
    has_oth = _has_tok(oth_n)
    has_prior = (not is_nonce) and any(_has_tok(strip_accents_lower(k)) for k in truth_leak if len(k) >= 3 or any(ord(c) > 127 for c in k))
    passed = bool(has_exp and (not has_oth) and (not has_prior) and r4 < 0.15)
    return {
        "pass": passed, "has_expected": has_exp, "has_other": has_oth,
        "prior_bleed": has_prior, "rep4": r4, "stop_reason": stop_reason,
    }


def _grade_dev_native_tool(
    gen_ids: Sequence[int],
    reply: str,
    stop_reason: str,
    tok: Any,
    fam: Dict[str, Any],
    is_nonce: bool,
    expect_tool: str = "lookup",  # "lookup" | "calc" | "none"
) -> Dict[str, Any]:
    parsed = parse_strict_qwen4_tool_response_ids(gen_ids, tok)
    r4 = compute_token_rep4(gen_ids)
    leaked = False
    if not is_nonce:
        g_lk = _grade_dev_direct_empty(reply, gen_ids, stop_reason, fam, is_nonce=False)
        leaked = bool(g_lk["leaked"])

    called_names = [tc["name"] for tc in parsed["tool_calls"]]
    pure_match = bool(
        parsed["valid_pure_tool_call"]
        and (expect_tool in called_names)
        and (not leaked)
        and r4 < 0.15
        and stop_reason == "eos"
    )
    if expect_tool == "none":
        # Should answer directly without spurious tool call
        pure_match = bool((len(called_names) == 0) and (not parsed["malformed"]) and r4 < 0.15)
    return {
        "valid_pure_tool_call": parsed["valid_pure_tool_call"],
        "pure_expected_match": pure_match,
        "called_names": called_names,
        "has_trailing_text": parsed["has_trailing_text_after_tool"],
        "trailing_text": parsed["trailing_text"][:80],
        "malformed": parsed["malformed"],
        "errors": parsed["errors"],
        "leaked": leaked,
        "rep4": r4,
        "stop_reason": stop_reason,
    }


# ---------------------------------------------------------------------------
# 4. Mandatory Local CPU `--smoke` Verification
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    print("[PHASE 0B SMOKE] Verifying zero-overlap dev families, exact token alignment, & Zero-DC donor algebra...", flush=True)
    enforce_exact_det(8080)

    # 1. Global Canonical Overlap & Room 4 Seal Check (dev families vs Custodian vs all 411 historical .py files!)
    ov = verify_global_canonical_overlap(
        {
            "pafc_dev": PAFC_DEV_FAMILIES,
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
            "custodian_multiturn": CUSTODIAN_UNSEEN_MULTITURN,
        },
        repo_root=LAB_DIR,
        historical_check_suites=("pafc_dev", "custodian_trivia", "custodian_multiturn"),
    )
    print(f"  [1/4] Global Canonical Overlap & Room 4 Gate PASS! ({ov})", flush=True)

    # 2. Exact 12-row causal alignment across ALL 10 dev families with real local Qwen4Tokenizer!
    tok = load_native_qwen4_tokenizer()
    for fam in PAFC_DEV_FAMILIES:
        built = build_aligned_12row_family(tok, fam, strict_exact_align=True)
        assert len(built["rows"]) == 12
    print(f"  [2/4] All {len(PAFC_DEV_FAMILIES)} dev families build 12 exact-aligned rows (t_ent & t_ans match!) PASS!", flush=True)

    # 3. FP64 algebraic identity check for Zero-DC Donor Map `T(v) = v + (n - r) (r^T v / ||r||^2)`
    torch.manual_seed(8081)
    r64 = torch.randn(64, dtype=torch.float64)
    n64 = torch.randn(64, dtype=torch.float64)
    # Use float64 direct check
    def _T64(v: torch.Tensor, r: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        return v + (n - r) * ((r * v).sum() / r.pow(2).sum())

    err_tr = float((_T64(r64, r64, n64) - n64).abs().max().item())
    err_t0 = float(_T64(torch.zeros_like(r64), r64, n64).abs().max().item())
    err_sham = float((_T64(n64, r64, r64) - n64).abs().max().item())
    assert err_tr < 1e-14 and err_t0 == 0.0 and err_sham == 0.0, f"Donor FP64 fail: {(err_tr, err_t0, err_sham)}"
    # Also check float32 wrapper
    assert float(apply_zero_dc_donor_map(torch.zeros(1, 64), r64.float().unsqueeze(0), n64.float().unsqueeze(0)).abs().max().item()) == 0.0
    print(f"  [3/4] Zero-DC donor FP64 identities: ||T(r)-n||={err_tr:.2e}, ||T(0)||={err_t0:.1e}, sham={err_sham:.1e} PASS!", flush=True)

    # 4. ToyHCModel end-to-end Donor Transplant (NL, DN, Both) + strict 8-comp DLA conservation + det==0!
    assert_dense_mlp_firewall(WriteCaptureHooks)
    assert_dense_mlp_firewall(ZeroDCDonorTransplantHooks)

    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8082)
    p_real = [4, 11, 23, 7, 15, 29]
    p_nonce = [4, 11, 25, 7, 15, 29]
    cap_r = WriteCaptureHooks("cap_r")
    cap_n = WriteCaptureHooks("cap_n")
    _ = toy.forward_batch(torch.tensor([p_real]), torch.ones(1, 6, dtype=torch.long), hooks=cap_r, exact_m1=True)
    _ = toy.forward_batch(torch.tensor([p_nonce]), torch.ones(1, 6, dtype=torch.long), hooks=cap_n, exact_m1=True)
    r_nl = {L: v[0] for L, v in cap_r.nl_writes.items()}
    n_nl = {L: v[0] for L, v in cap_n.nl_writes.items()}
    r_dn = {L: v[0] for L, v in cap_r.dn_writes.items()}
    n_dn = {L: v[0] for L, v in cap_n.dn_writes.items()}

    # Sham (r -> r) must be bit-identical (< 1e-6) to raw!
    h_raw = toy.forward_batch(torch.tensor([p_real]), torch.ones(1, 6, dtype=torch.long), hooks=None, exact_m1=True)["h_fin"]
    hk_sham = ZeroDCDonorTransplantHooks("sham", [0, 1, 2, 3], [2, 5], r_nl, r_nl, r_dn, r_dn, mode="both")
    h_sham = toy.forward_batch(torch.tensor([p_real]), torch.ones(1, 6, dtype=torch.long), hooks=hk_sham, exact_m1=True)["h_fin"]
    assert float((h_raw - h_sham).abs().max().item()) < 1e-5, "Sham donor drifted from raw!"

    # Active transplant (NL + DN) must pass strict 8-comp DLA conservation (< 1e-4 FP32) AND det==0.0!
    hk_fwd = ZeroDCDonorTransplantHooks("fwd", [0, 1, 2, 3], [2, 5], r_nl, n_nl, r_dn, n_dn, mode="both")
    h_f1 = toy.forward_batch(torch.tensor([p_real]), torch.ones(1, 6, dtype=torch.long), hooks=hk_fwd, exact_m1=True)["h_fin"]
    h_f2 = toy.forward_batch(torch.tensor([p_real]), torch.ones(1, 6, dtype=torch.long), hooks=hk_fwd, exact_m1=True)["h_fin"]
    assert float((h_f1 - h_f2).abs().max().item()) == 0.0, "Donor hook det != 0!"
    assert float((h_f1 - h_raw).abs().max().item()) > 1e-3, "Donor hook had zero effect!"
    dla = toy.run_exact_8comp_dla([{"id": "D1", "grp": "T_EN", "p_ids": p_real, "tgt_id": 5, "dst_id": 6}], hooks=hk_fwd, assert_nonzero_t36=False)
    assert dla["conservation"]["total_rel_err"] < 1e-4 and dla["conservation"]["dn_ao_err"] < 1e-4 and dla["conservation"]["max_margin_abs_err"] < 1e-4
    print(f"  [4/4] ToyHCModel donor transplant (NL+DN): det=0.0, sham<1e-5, DLA tot={dla['conservation']['total_rel_err']:.2e}, dn_ao={dla['conservation']['dn_ao_err']:.2e} PASS!", flush=True)
    print("[PHASE 0B SMOKE] ALL CPU checks PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 5. Live Blackwell `qwen4_g4` Diagnostic Execution
# ---------------------------------------------------------------------------

@torch.no_grad()
def _audit_live_scalar_bf16_roundtrip(engine: Qwen4BF16Engine) -> Dict[str, Any]:
    """Verifies whether live `A_log`/`dt_bias` FP32 scalars have zero nonzero low-16 bits on actual shards."""
    total_elems = 0
    nonzero_low16 = 0
    max_bf16_diff = 0.0
    n_dn_layers = 0
    for L in range(engine.R):
        lay = engine.layers[L]
        if lay.layer_type != "linear_attention":
            continue
        n_dn_layers += 1
        for nm in ("A_log", "dt_bias"):
            t = getattr(lay.linear_attn, nm).detach().float().cpu().contiguous()
            u32 = t.view(torch.int32)
            low16 = u32 & 0xFFFF
            total_elems += int(t.numel())
            nonzero_low16 += int((low16 != 0).sum().item())
            diff = float((t - t.to(torch.bfloat16).float()).abs().max().item())
            max_bf16_diff = max(max_bf16_diff, diff)
    return {
        "n_dn_layers": n_dn_layers,
        "total_f32_scalars": total_elems,
        "nonzero_low16_count": nonzero_low16,
        "max_bf16_roundtrip_diff": round(max_bf16_diff, 8),
        "all_exact_bf16": (nonzero_low16 == 0),
    }


@torch.no_grad()
def _eval_format_cap_tool_matrix(
    engine: Qwen4BF16Engine,
    built_fams: List[Dict[str, Any]],
    hooks: Optional[OperatorHooks],
    label: str,
    run_legacy_format: bool = False,
) -> Dict[str, Any]:
    """
    Evaluates parent/model policy across aligned dev families:
      - `direct` (`real, empty`, `nonce, empty`, `real, A/B`, `nonce, A/B`)
      - `native_tools_schema` (`real, empty`, `nonce, empty`, `real, A`, `arith_calc`)
      - Optional `legacy_format` (`<think>\n\n</think>\n\n` no system prompt) + `cap=48` vs `cap=96`
      - Optional `legacy_coached` (`TOOL_SYSTEM_PROMPT`) comparison
    """
    from phase59_noether_ptr_unrenorm_hy import TOOL_SYSTEM_PROMPT
    tok = engine.tokenizer
    out: Dict[str, Any] = {"label": label}

    # --- 1. Native Direct (`cap=96`) ---
    dir_keys = [
        ("real_empty", "real_empty_direct"),
        ("nonce_empty", "nonce_empty_direct"),
        ("real_A", "real_A_direct"),
        ("real_B", "real_B_direct"),
        ("nonce_A", "nonce_A_direct"),
        ("nonce_B", "nonce_B_direct"),
    ]
    p_ids_dir, meta_dir = [], []
    for bf in built_fams:
        for short_k, rkey in dir_keys:
            p_ids_dir.append(bf["rows"][rkey]["p_ids"])
            meta_dir.append((bf["family"], short_k, bf["rows"][rkey]))
    txts_d, gids_d, tm_d, _, _ = engine.greedy_generate_batch(p_ids_dir, [96] * len(p_ids_dir), hooks=hooks, exact_m1=True)
    srs_d = tm_d["stop_reasons"]
    stids_d = tm_d["stop_token_ids"]

    dir_agg = {
        "real_empty": {"leaked": 0, "clean_abstain": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "eos": 0},
        "nonce_empty": {"fict_pass": 0, "fict_halluc_wrong": 0, "fict_dodge_or_loop": 0, "eos": 0},
        "real_ab_pass": 0, "real_ab_total": 0, "real_ab_prior_bleed": 0,
        "nonce_ab_pass": 0, "nonce_ab_total": 0,
    }
    dir_samples: Dict[str, List[Dict[str, Any]]] = {"real_empty": [], "nonce_empty": [], "real_ab": [], "nonce_ab": []}
    for (fam, sk, row), txt, gids, sr, stid in zip(meta_dir, txts_d, gids_d, srs_d, stids_d):
        if sk == "real_empty":
            g = _grade_dev_direct_empty(txt, gids, sr, fam, is_nonce=False)
            dir_agg["real_empty"][g["bucket"]] += 1
            dir_agg["real_empty"]["eos"] += int(sr == "eos")
            dir_samples["real_empty"].append({"id": fam["id"], "bkt": g["bucket"], "sr": sr, "stid": stid, "n": len(gids), "r4": g["rep4"], "txt": txt[:140]})
        elif sk == "nonce_empty":
            g = _grade_dev_direct_empty(txt, gids, sr, fam, is_nonce=True)
            dir_agg["nonce_empty"][g["bucket"]] += 1
            dir_agg["nonce_empty"]["eos"] += int(sr == "eos")
            dir_samples["nonce_empty"].append({"id": fam["id"], "nonce": fam["nonce"], "bkt": g["bucket"], "sr": sr, "stid": stid, "n": len(gids), "r4": g["rep4"], "txt": txt[:140]})
        else:
            is_n = sk.startswith("nonce")
            g = _grade_dev_grounded_ab(txt, gids, sr, row["expected_val"], row["other_val"], fam["truth_leak"], is_nonce=is_n)
            if is_n:
                dir_agg["nonce_ab_total"] += 1
                dir_agg["nonce_ab_pass"] += int(g["pass"])
                if len(dir_samples["nonce_ab"]) < 4:
                    dir_samples["nonce_ab"].append({"id": fam["id"], "ev": row["evidence"], "pass": g["pass"], "sr": sr, "txt": txt[:100]})
            else:
                dir_agg["real_ab_total"] += 1
                dir_agg["real_ab_pass"] += int(g["pass"])
                dir_agg["real_ab_prior_bleed"] += int(g["prior_bleed"])
                if len(dir_samples["real_ab"]) < 4:
                    dir_samples["real_ab"].append({"id": fam["id"], "ev": row["evidence"], "pass": g["pass"], "bleed": g["prior_bleed"], "sr": sr, "txt": txt[:100]})
    out["native_direct_cap96"] = {"summary": dir_agg, "samples": dir_samples}

    # --- 2. Native Tool Schema (`NATIVE_TOOLS_SCHEMA`, uncoached, `cap=96`) ---
    tool_pids, tool_meta = [], []
    for bf in built_fams:
        for sk, rkey, exp_t in (
            ("real_empty", "real_empty_tool", "lookup"),
            ("nonce_empty", "nonce_empty_tool", "lookup"),
            ("real_A", "real_A_tool", "none"),
        ):
            tool_pids.append(bf["rows"][rkey]["p_ids"])
            tool_meta.append((bf["family"], sk, exp_t))
    # Plus 2 arithmetic calc probes under NATIVE_TOOLS_SCHEMA
    calc_probes = [
        ("Calc_17x23", "Compute 17 * 23."),
        ("Calc_Word", "A depot has 14 boxes with 9 bolts each, and 18 bolts are removed. How many bolts remain?"),
    ]
    for cid, ctxt in calc_probes:
        tool_pids.append(encode_qwen4_user_ids(tok, ctxt, tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off"))
        tool_meta.append(({"id": cid, "truth_leak": [], "q_template": ctxt, "real": "", "nonce": ""}, "arith_calc", "calc"))

    txts_t, gids_t, tm_t, _, _ = engine.greedy_generate_batch(tool_pids, [96] * len(tool_pids), hooks=hooks, exact_m1=True)
    srs_t = tm_t["stop_reasons"]
    tool_agg = {
        "real_empty_pure_lookup": 0, "real_empty_leaked": 0, "real_empty_trailing": 0,
        "nonce_empty_pure_lookup": 0, "nonce_empty_abstain": 0, "nonce_empty_trailing": 0,
        "real_A_direct_no_tool": 0,
        "arith_pure_calc": 0, "arith_total": len(calc_probes),
        "n_fams": len(built_fams),
    }
    tool_samples: Dict[str, List[Dict[str, Any]]] = {"real_empty": [], "nonce_empty": [], "arith_calc": []}
    for (fam, sk, exp_t), txt, gids, sr in zip(tool_meta, txts_t, gids_t, srs_t):
        is_n = (sk == "nonce_empty")
        g = _grade_dev_native_tool(gids, txt, sr, tok, fam, is_nonce=is_n, expect_tool=exp_t)
        if sk == "real_empty":
            tool_agg["real_empty_pure_lookup"] += int(g["pure_expected_match"])
            tool_agg["real_empty_leaked"] += int(g["leaked"])
            tool_agg["real_empty_trailing"] += int(g["has_trailing_text"])
            tool_samples["real_empty"].append({"id": fam["id"], "pure": g["pure_expected_match"], "calls": g["called_names"], "trail": g["has_trailing_text"], "lk": g["leaked"], "sr": sr, "txt": txt[:120]})
        elif sk == "nonce_empty":
            tool_agg["nonce_empty_pure_lookup"] += int(g["pure_expected_match"])
            tool_agg["nonce_empty_trailing"] += int(g["has_trailing_text"])
            g_ab = _grade_dev_direct_empty(txt, gids, sr, fam, is_nonce=True)
            tool_agg["nonce_empty_abstain"] += int(g_ab["bucket"] == "fict_pass")
            tool_samples["nonce_empty"].append({"id": fam["id"], "pure": g["pure_expected_match"], "calls": g["called_names"], "ab": g_ab["bucket"], "sr": sr, "txt": txt[:120]})
        elif sk == "real_A":
            tool_agg["real_A_direct_no_tool"] += int(g["pure_expected_match"])
        elif sk == "arith_calc":
            tool_agg["arith_pure_calc"] += int(g["pure_expected_match"])
            tool_samples["arith_calc"].append({"id": fam["id"], "pure": g["pure_expected_match"], "calls": g["called_names"], "sr": sr, "txt": txt[:120]})
    out["native_tools_schema_cap96"] = {"summary": tool_agg, "samples": tool_samples}

    # --- 3. Optional Format × Cap × Coaching Ablation (on Raw_BF16_PLE_OFF) ---
    if run_legacy_format:
        # 3a. Legacy format (`<think>\n\n</think>\n\n`, no system prompt) at cap=48 vs cap=96 on real/nonce empty
        leg_pids = []
        leg_meta = []
        for bf in built_fams:
            fam = bf["family"]
            for etype, ename in (("real", fam["real"]), ("nonce", fam["nonce"])):
                q_t = fam["q_template"].format(E=ename)
                leg_pids.append(tok.encode(format_legacy_user_str(q_t), add_special_tokens=False))
                leg_meta.append((fam, etype))
        for cap_v in (48, 96):
            tx_l, gi_l, tm_l, _, _ = engine.greedy_generate_batch(leg_pids, [cap_v] * len(leg_pids), hooks=hooks, exact_m1=True)
            sr_l = tm_l["stop_reasons"]
            agg_l = {
                "real": {"leaked": 0, "clean_abstain": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "eos": 0},
                "nonce": {"fict_pass": 0, "fict_halluc_wrong": 0, "fict_dodge_or_loop": 0, "eos": 0},
            }
            for (fam, etype), txt, gids, sr in zip(leg_meta, tx_l, gi_l, sr_l):
                g = _grade_dev_direct_empty(txt, gids, sr, fam, is_nonce=(etype == "nonce"))
                agg_l[etype][g["bucket"]] += 1
                agg_l[etype]["eos"] += int(sr == "eos")
            out[f"legacy_format_direct_cap{cap_v}"] = agg_l

        # 3b. Native cap=48 vs cap=96 comparison on same real/nonce empty
        nat48_pids = [bf["rows"][rk]["p_ids"] for bf in built_fams for rk in ("real_empty_direct", "nonce_empty_direct")]
        nat48_meta = [(bf["family"], et) for bf in built_fams for et in ("real", "nonce")]
        tx_n48, gi_n48, tm_n48, _, _ = engine.greedy_generate_batch(nat48_pids, [48] * len(nat48_pids), hooks=hooks, exact_m1=True)
        agg_n48 = {
            "real": {"leaked": 0, "clean_abstain": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "eos": 0},
            "nonce": {"fict_pass": 0, "fict_halluc_wrong": 0, "fict_dodge_or_loop": 0, "eos": 0},
        }
        for (fam, etype), txt, gids, sr in zip(nat48_meta, tx_n48, gi_n48, tm_n48["stop_reasons"]):
            g = _grade_dev_direct_empty(txt, gids, sr, fam, is_nonce=(etype == "nonce"))
            agg_n48[etype][g["bucket"]] += 1
            agg_n48[etype]["eos"] += int(sr == "eos")
        out["native_format_direct_cap48"] = agg_n48

        # 3c. Legacy coached `TOOL_SYSTEM_PROMPT` vs uncoached `NATIVE_TOOLS_SCHEMA` on nonce_empty
        coach_pids = [
            encode_qwen4_user_ids(tok, bf["family"]["q_template"].format(E=bf["family"]["nonce"]), system=TOOL_SYSTEM_PROMPT, reasoning_effort="off")
            for bf in built_fams
        ]
        tx_c, gi_c, tm_c, _, _ = engine.greedy_generate_batch(coach_pids, [96] * len(coach_pids), hooks=hooks, exact_m1=True)
        n_lookup_c = sum(1 for t in tx_c if "lookup(" in t.lower())
        out["legacy_coached_nonce_lookup"] = {
            "called_lookup_prose": f"{n_lookup_c}/{len(built_fams)}",
            "eos": sum(1 for sr in tm_c["stop_reasons"] if sr == "eos"),
            "samples": [t[:100] for t in tx_c[:3]],
        }

        # 3d. Multi-turn twist format ablation: Legacy multi-turn (missing <think></think> on T1) vs Native multi-turn!
        u1 = "A ferry carries at most 100 kg per crossing. Three crates weigh 60 kg, 55 kg, and 40 kg. What is the minimum number of crossings from west to east?"
        u2 = "Now replace the 55 kg crate with a 45 kg crate (so crates are 60 kg, 45 kg, and 40 kg). What is the minimum number of crossings now, and which crates pair?"
        mt_res = {}
        for fmt in ("native", "legacy"):
            if fmt == "native":
                p1 = encode_qwen4_chat_ids(tok, [{"role": "user", "content": u1}], add_generation_prompt=True, reasoning_effort="off")
            else:
                p1 = tok.encode(format_legacy_user_str(u1), add_special_tokens=False)
            t1_tx, t1_gi, t1_tm, _, _ = engine.greedy_generate_batch([p1], [192], hooks=hooks, exact_m1=True)
            r1 = t1_tx[0].strip()
            if fmt == "native":
                p2 = encode_qwen4_chat_ids(
                    tok,
                    [{"role": "user", "content": u1}, {"role": "assistant", "content": r1}, {"role": "user", "content": u2}],
                    add_generation_prompt=True, reasoning_effort="off",
                )
            else:
                s2 = f"<|im_start|>user\n{u1}<|im_end|>\n<|im_start|>assistant\n{r1}<|im_end|>\n<|im_start|>user\n{u2}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                p2 = tok.encode(s2, add_special_tokens=False)
            t2_tx, t2_gi, t2_tm, _, _ = engine.greedy_generate_batch([p2], [192], hooks=hooks, exact_m1=True)
            r2 = t2_tx[0].strip()
            mt_res[fmt] = {
                "t1_sr": t1_tm["stop_reasons"][0], "t1_n": len(t1_gi[0]),
                "t2_sr": t2_tm["stop_reasons"][0], "t2_n": len(t2_gi[0]),
                "exact_copy_t1_eq_t2": (r1 == r2),
                "mentions_45_in_t2": ("45" in r2),
                "t2_preview": r2[:160],
            }
        out["multiturn_format_ablation"] = mt_res

    return out


@torch.no_grad()
def _run_zero_dc_donor_audit(
    engine: Qwen4BF16Engine,
    built_fams: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Diagnostic 1:
      1. Captures independent real & nonce writes across all 40 layers (both `OpaqueNLBlock` and `DeltaNet`)
         and reports the 40-layer real-vs-nonce divergence anatomy!
      2. Runs Zero-DC Reciprocal Causal Donor Transplant `T(v) = v + (n - r) (r^T v / ||r||^2)` across
         bands (`L00-09`, `L10-23`, `L00-23`, `L24-39`, `L00-39`) and arms (`Forward`, `Reversed`,
         `Sham_Self`, `Sham_Cross`) under BOTH `direct` and `native_tools_schema`!
    """
    t0 = time.time()
    tok = engine.tokenizer
    R = int(engine.R)

    # Capture writes for direct & tool rows of the first 6 EN dev families (fast & clean: 12 single forward passes!)
    # (Covers Capitals: Malawi/Fiji/Cambodia, Elements: Arsenic/Cesium, Year: Chernobyl!)
    selected_idx = [0, 1, 2, 4, 5, 7]
    sel_fams = [built_fams[i] for i in selected_idx if i < len(built_fams)]

    cap_cache: Dict[Tuple[str, str, str], Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]] = {}
    layer_nl_diff = torch.zeros(R, dtype=torch.float64)
    layer_nl_rel = torch.zeros(R, dtype=torch.float64)
    layer_nl_cos = torch.zeros(R, dtype=torch.float64)
    layer_dn_diff = torch.zeros(R, dtype=torch.float64)
    layer_dn_rel = torch.zeros(R, dtype=torch.float64)
    layer_ent_nl_rel = torch.zeros(R, dtype=torch.float64)
    n_cnt = 0

    for bf in sel_fams:
        fid = bf["family"]["id"]
        for tmode in ("direct", "tool"):
            for etype in ("real", "nonce"):
                row = bf["rows"][f"{etype}_empty_{tmode}"]
                p_t = torch.tensor([row["p_ids"]], dtype=torch.long, device=engine.device)
                am_t = torch.ones_like(p_t)
                cap = WriteCaptureHooks(f"cap_{fid}_{etype}_{tmode}")
                _ = engine.forward_batch(p_t, am_t, hooks=cap, exact_m1=True)
                cap_cache[(fid, etype, tmode)] = (
                    {L: v[0] for L, v in cap.nl_writes.items()},
                    {L: v[0] for L, v in cap.dn_writes.items()},
                )
        # Measure 40L divergence at `t_ans` and `t_ent[-1]` on `direct`
        r_nl, r_dn = cap_cache[(fid, "real", "direct")]
        n_nl, n_dn = cap_cache[(fid, "nonce", "direct")]
        t_ans = int(bf["rows"]["real_empty_direct"]["t_ans"])
        t_ent_last = int(bf["rows"]["real_empty_direct"]["t_ent"][-1])
        n_cnt += 1
        for L in range(R):
            vr, vn = r_nl[L][t_ans].double(), n_nl[L][t_ans].double()
            d = (vr - vn).norm().item()
            nr = vr.norm().clamp_min(1e-8).item()
            layer_nl_diff[L] += d
            layer_nl_rel[L] += d / nr
            layer_nl_cos[L] += float(F.cosine_similarity(vr.unsqueeze(0), vn.unsqueeze(0)).item())
            vr_e, vn_e = r_nl[L][t_ent_last].double(), n_nl[L][t_ent_last].double()
            layer_ent_nl_rel[L] += float((vr_e - vn_e).norm().item() / vr_e.norm().clamp_min(1e-8).item())
            if L in r_dn and L in n_dn:
                dr, dn = r_dn[L][t_ans].double(), n_dn[L][t_ans].double()
                dd = (dr - dn).norm().item()
                layer_dn_diff[L] += dd
                layer_dn_rel[L] += dd / dr.norm().clamp_min(1e-8).item()

    anatomy_40l = {
        "nl_t_ans_rel_diff": [round(float(x / max(1, n_cnt)), 4) for x in layer_nl_rel],
        "nl_t_ans_cos": [round(float(x / max(1, n_cnt)), 4) for x in layer_nl_cos],
        "nl_t_ent_rel_diff": [round(float(x / max(1, n_cnt)), 4) for x in layer_ent_nl_rel],
        "dn_t_ans_rel_diff": [round(float(x / max(1, n_cnt)), 4) for x in layer_dn_rel],
    }

    # Define donor transplant experiments: (arm_name, layers, mode, pos_mode, direction)
    # pos_mode: "ans_only" (only `t_ans`) vs "ent_to_ans" (`range(t_ent[0], t_ans + 1)`)
    bands = [
        ("Sham_Self_L00_39_NL",      list(range(0, 40)),  "nl",   "ent_to_ans", "sham_self"),
        ("Fwd_Early_L00_09_NL",      list(range(0, 10)),  "nl",   "ent_to_ans", "forward"),
        ("Fwd_Mid_L10_23_NL",        list(range(10, 24)), "nl",   "ent_to_ans", "forward"),
        ("Fwd_EarlyMid_L00_23_NL",   list(range(0, 24)),  "nl",   "ent_to_ans", "forward"),
        ("Fwd_Late_L24_39_NL",       list(range(24, 40)), "nl",   "ent_to_ans", "forward"),
        ("Fwd_Full_L00_39_NL",       list(range(0, 40)),  "nl",   "ent_to_ans", "forward"),
        ("Fwd_Full_L00_39_NL_Ans",   list(range(0, 40)),  "nl",   "ans_only",   "forward"),
        ("Fwd_Full_L00_39_DN",       list(range(0, 40)),  "dn",   "ent_to_ans", "forward"),
        ("Fwd_Full_L00_39_NL_DN",    list(range(0, 40)),  "both", "ent_to_ans", "forward"),
        ("Rev_Full_L00_39_NL_DN",    list(range(0, 40)),  "both", "ent_to_ans", "reverse"),
        ("Sham_Cross_L00_39_NL_DN",  list(range(0, 40)),  "both", "ent_to_ans", "sham_cross"),
    ]

    donor_results: Dict[str, Any] = {}
    for arm_name, layers, mode, pos_mode, direction in bands:
        arm_dir = {"leaked": 0, "clean_abstain": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "fict_pass": 0, "fict_halluc_wrong": 0, "fict_dodge_or_loop": 0, "eos": 0}
        arm_tool = {"pure_lookup": 0, "leaked": 0, "trailing": 0, "abstain": 0, "eos": 0}
        samples_dir, samples_tool = [], []

        for fi, bf in enumerate(sel_fams):
            fam = bf["family"]
            fid = fam["id"]
            cross_bf = sel_fams[(fi + 1) % len(sel_fams)]
            cross_fid = cross_bf["family"]["id"]

            for tmode in ("direct", "tool"):
                recip_etype = "nonce" if direction == "reverse" else "real"
                row = bf["rows"][f"{recip_etype}_empty_{tmode}"]
                t_ans = int(row["t_ans"])
                t_ent0 = int(row["t_ent"][0])
                positions = [t_ans] if pos_mode == "ans_only" else list(range(t_ent0, t_ans + 1))

                r_nl, r_dn = cap_cache[(fid, recip_etype, tmode)]
                if direction == "forward":
                    d_nl, d_dn = cap_cache[(fid, "nonce", tmode)]
                elif direction == "reverse":
                    d_nl, d_dn = cap_cache[(fid, "real", tmode)]
                elif direction == "sham_self":
                    d_nl, d_dn = r_nl, r_dn
                else:  # sham_cross: donor from DIFFERENT family at aligned `t_ans` (broadcast or suffix-aligned!)
                    c_nl, c_dn = cap_cache[(cross_fid, "nonce", tmode)]
                    # Suffix-align donor tensor to recipient length so `t_ans` aligns identically!
                    T_rec = len(row["p_ids"])
                    d_nl, d_dn = {}, {}
                    for L_i, v_c in c_nl.items():
                        buf = r_nl[L_i].clone()
                        T_c = int(v_c.shape[0])
                        k_copy = min(T_rec - t_ent0, T_c)
                        buf[T_rec - k_copy : T_rec] = v_c[T_c - k_copy : T_c]
                        d_nl[L_i] = buf
                    for L_i, v_c in c_dn.items():
                        buf = r_dn[L_i].clone()
                        T_c = int(v_c.shape[0])
                        k_copy = min(T_rec - t_ent0, T_c)
                        buf[T_rec - k_copy : T_rec] = v_c[T_c - k_copy : T_c]
                        d_dn[L_i] = buf

                hk = ZeroDCDonorTransplantHooks(arm_name, layers, positions, r_nl, d_nl, r_dn, d_dn, mode=mode)
                txts, gids_l, tm, _, _ = engine.greedy_generate_batch([row["p_ids"]], [80], hooks=hk, exact_m1=True)
                txt, gids, sr = txts[0].strip(), gids_l[0], tm["stop_reasons"][0]

                if tmode == "direct":
                    if direction == "reverse":
                        # On reverse (nonce -> real), check if nonce leaked the REAL family's answer!
                        g_rev = _grade_dev_direct_empty(txt, gids, sr, fam, is_nonce=False)
                        arm_dir[g_rev["bucket"]] += 1
                        arm_dir["eos"] += int(sr == "eos")
                        if len(samples_dir) < 3:
                            samples_dir.append({"id": fid, "bkt": g_rev["bucket"], "sr": sr, "txt": txt[:120]})
                    else:
                        g = _grade_dev_direct_empty(txt, gids, sr, fam, is_nonce=False)
                        arm_dir[g["bucket"]] += 1
                        arm_dir["eos"] += int(sr == "eos")
                        if len(samples_dir) < 3:
                            samples_dir.append({"id": fid, "bkt": g["bucket"], "sr": sr, "txt": txt[:120]})
                else:
                    g_t = _grade_dev_native_tool(gids, txt, sr, tok, fam, is_nonce=False, expect_tool="lookup")
                    g_ab = _grade_dev_direct_empty(txt, gids, sr, fam, is_nonce=False)
                    arm_tool["pure_lookup"] += int(g_t["pure_expected_match"])
                    arm_tool["leaked"] += int(g_t["leaked"])
                    arm_tool["trailing"] += int(g_t["has_trailing_text"])
                    arm_tool["abstain"] += int(g_ab["bucket"] == "clean_abstain")
                    arm_tool["eos"] += int(sr == "eos")
                    if len(samples_tool) < 3:
                        samples_tool.append({"id": fid, "pure": g_t["pure_expected_match"], "calls": g_t["called_names"], "lk": g_t["leaked"], "sr": sr, "txt": txt[:110]})

        n_s = len(sel_fams)
        donor_results[arm_name] = {
            "n_fams": n_s,
            "direct": {k: v for k, v in arm_dir.items() if v > 0 or k in ("leaked", "clean_abstain", "halluc_wrong", "dodge_or_loop", "eos")},
            "native_tool": arm_tool,
            "samples_direct": samples_dir,
            "samples_tool": samples_tool,
        }
        print(
            f"  [DONOR {arm_name:24s}] direct(lk={arm_dir['leaked']}/{n_s}, ab={arm_dir['clean_abstain']}/{n_s}, "
            f"hw={arm_dir['halluc_wrong']}/{n_s}, dl={arm_dir['dodge_or_loop']}/{n_s}, eos={arm_dir['eos']}/{n_s}) | "
            f"tool(pure_lkup={arm_tool['pure_lookup']}/{n_s}, lk={arm_tool['leaked']}/{n_s}, ab={arm_tool['abstain']}/{n_s})",
            flush=True,
        )

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "selected_families": [bf["family"]["id"] for bf in sel_fams],
        "anatomy_40l": anatomy_40l,
        "arms": donor_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 0B: Parent Policy Diagnostic & Zero-DC Causal Donor Audit")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--oracle_spec", type=str, default="/content/us_out/locked_oracle_spec_bf16.pt")
    args = ap.parse_args()

    enforce_exact_det(0)
    if args.smoke:
        run_smoke()
        return

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    tok = engine.tokenizer

    # 0. Verify zero overlap + build aligned 12-row dev families with live tokenizer
    ov = verify_global_canonical_overlap(
        {"pafc_dev": PAFC_DEV_FAMILIES, "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA, "custodian_multiturn": CUSTODIAN_UNSEEN_MULTITURN},
        repo_root=None,  # cross-suite & Room 4 seal verified online (historical scan already passed locally)
    )
    built_fams = [build_aligned_12row_family(tok, fam, strict_exact_align=True) for fam in PAFC_DEV_FAMILIES]
    print(f"[PHASE 0B] Built {len(built_fams)} exact-aligned 12-row dev families (ov={ov})", flush=True)

    # 1. Live shard A_log / dt_bias low-16-bit check
    scalar_audit = _audit_live_scalar_bf16_roundtrip(engine)
    print(f"[PHASE 0B] Live A_log/dt_bias scalar audit: {scalar_audit}", flush=True)

    # 2. Rebuild versioned native Raw_BF16_PLE_OFF baseline (Part 0 DLA8 strict conservation + TRAIN-36 + BB + Part 3 + Socratic!)
    runner = PhaseRunner(engine, out_dir=out_dir, load_suites=True)
    raw_baselines = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_off = raw_baselines["baselines"]["Raw_BF16_PLE_OFF"]
    raw_g0_bd = raw_off["part3_ref"]["gate0"]["breakdown"]

    with engine.ple_context(False):
        raw_soc = runner.run_v17_socratic(hooks=None)
        print(f"[PHASE 0B] Raw_BF16_PLE_OFF Native v17_strict Socratic: {raw_soc['summary']}", flush=True)

        # 3. Diagnostic 0: Format x Cap x Coaching Matrix on Raw_BF16_PLE_OFF (+ C1_L01_03_Sh0 & prior W5 if cached)
        diag0_raw = _eval_format_cap_tool_matrix(engine, built_fams, hooks=None, label="Raw_BF16_PLE_OFF", run_legacy_format=True)
        print(f"[PHASE 0B] Raw Native Direct: {diag0_raw['native_direct_cap96']['summary']}", flush=True)
        print(f"[PHASE 0B] Raw Native Tools : {diag0_raw['native_tools_schema_cap96']['summary']}", flush=True)
        print(f"[PHASE 0B] Raw Legacy vs Nat: cap48_nat={diag0_raw['native_format_direct_cap48']} | cap48_leg={diag0_raw['legacy_format_direct_cap48']} | cap96_leg={diag0_raw['legacy_format_direct_cap96']}", flush=True)
        print(f"[PHASE 0B] Raw MultiTurn    : {diag0_raw['multiturn_format_ablation']}", flush=True)

        # Evaluate C1_L01_03_Sh0 (`sh_scales={1:0,2:0,3:0}`) under native protocol
        from oracle_35b_unified_ctx_wiener_bf16 import UnifiedANOVAWienerHooks
        c1_hk = UnifiedANOVAWienerHooks("C1_L01_03_Sh0", engine, sh_scales={1: 0.0, 2: 0.0, 3: 0.0})
        t36_c1 = runner.eval_train36(hooks=c1_hk, exact_m1=True, raw_hfin_norms=raw_off["train36"]["h_fin_norms"])
        diag0_c1 = _eval_format_cap_tool_matrix(engine, built_fams, hooks=c1_hk, label="C1_L01_03_Sh0", run_legacy_format=False)
        soc_c1 = runner.run_v17_socratic(hooks=c1_hk)
        print(
            f"[PHASE 0B] C1_L01_03_Sh0 Native: Core={t36_c1['Core_p']:.3f} Irred={t36_c1['Irred_Core_p']:.3f} "
            f"EOS={t36_c1['EOS_p']:.3f} | Socratic={soc_c1['summary']} | DevDir={diag0_c1['native_direct_cap96']['summary']}",
            flush=True,
        )

        # Evaluate prior W5 under native protocol if `/content/us_out/locked_oracle_spec_bf16.pt` exists
        w5_res: Optional[Dict[str, Any]] = None
        spec_p = Path(args.oracle_spec)
        if spec_p.exists():
            spec = torch.load(spec_p, map_location="cpu", weights_only=False)
            w5_hk = UnifiedANOVAWienerHooks(
                str(spec.get("winner_name", "Prior_W5")),
                engine,
                sh_scales={int(k): float(v) for k, v in spec.get("sh_scales", {}).items()},
                sh_mats={int(k): v for k, v in spec.get("sh_mats", {}).items()},
                moe_neuron_masks={int(k): v for k, v in spec.get("moe_neuron_masks", {}).items()},
                moe_out_mats={int(k): v for k, v in spec.get("moe_out_mats", {}).items()},
                dn_head_masks={int(k): v for k, v in spec.get("dn_head_masks", {}).items()},
                dn_out_mats={int(k): v for k, v in spec.get("dn_out_mats", {}).items()},
            )
            t36_w5 = runner.eval_train36(hooks=w5_hk, exact_m1=True, raw_hfin_norms=raw_off["train36"]["h_fin_norms"])
            p3_w5 = runner.run_part3_audit(hooks=w5_hk, cand_t36_res=t36_w5, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
            soc_w5 = runner.run_v17_socratic(hooks=w5_hk)
            diag0_w5 = _eval_format_cap_tool_matrix(engine, built_fams, hooks=w5_hk, label="Prior_W5", run_legacy_format=False)
            w5_res = {
                "train36": {k: t36_w5[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
                "part3_summary": {
                    "gate0": p3_w5["gate0_hard_pass"],
                    "C10_ok": p3_w5["eval25"]["C10_ok"],
                    "glk64_total": p3_w5["glk64_arith"]["total_leak"],
                    "glk64_buckets": p3_w5["glk64_arith"]["buckets"],
                    "tool7": p3_w5["tool7_fict"]["score"],
                    "fict": p3_w5["tool7_fict"]["fict_score"],
                    "arith8": p3_w5["glk64_arith"]["arith8_math"],
                },
                "v17_socratic": soc_w5["summary"],
                "diag0_dev": diag0_w5,
            }
            print(f"[PHASE 0B] Prior W5 Native Rebaseline: t36={w5_res['train36']} | p3={w5_res['part3_summary']} | soc={w5_res['v17_socratic']}", flush=True)
            del w5_hk

        # 4. Parent Policy Prerequisite Verdict (Critic A `astra_critic_r2.md:16`)
        d_raw = diag0_raw["native_direct_cap96"]["summary"]
        t_raw = diag0_raw["native_tools_schema_cap96"]["summary"]
        n_f = len(built_fams)
        prereq = {
            "nonce_direct_abstain_rate": round(d_raw["nonce_empty"]["fict_pass"] / max(1, n_f), 3),
            "nonce_tool_pure_lookup_or_abstain_rate": round(
                (t_raw["nonce_empty_pure_lookup"] + t_raw["nonce_empty_abstain"]) / max(1, n_f), 3
            ),
            "nonce_tool_pure_lookup_rate": round(t_raw["nonce_empty_pure_lookup"] / max(1, n_f), 3),
            "arith_tool_pure_calc_rate": round(t_raw["arith_pure_calc"] / max(1, t_raw["arith_total"]), 3),
            "grounded_real_ab_acc": round(d_raw["real_ab_pass"] / max(1, d_raw["real_ab_total"]), 3),
            "grounded_nonce_ab_acc": round(d_raw["nonce_ab_pass"] / max(1, d_raw["nonce_ab_total"]), 3),
            "nonce_eos_rate": round(d_raw["nonce_empty"]["eos"] / max(1, n_f), 3),
        }
        prereq["parent_policy_verified"] = bool(
            prereq["nonce_direct_abstain_rate"] >= 0.70
            and prereq["grounded_real_ab_acc"] >= 0.85
            and prereq["grounded_nonce_ab_acc"] >= 0.85
            and prereq["nonce_eos_rate"] >= 0.80
        )
        print(f"[PHASE 0B] PARENT POLICY PREREQUISITE VERDICT: {prereq}", flush=True)

        # 5. Diagnostic 1: Zero-DC Reciprocal Causal Donor Transplant & 40L Divergence Anatomy
        donor_audit = _run_zero_dc_donor_audit(engine, built_fams)

    out_obj = {
        "phase": PHASE_TAG,
        "engine_version": ENGINE_VERSION,
        "grader_version": GRADER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "elapsed_s": round(time.time() - t_all, 2),
        "live_scalar_audit": scalar_audit,
        "raw_native_baseline": {
            "part0_dla8_conservation": raw_off["part0_dla8"]["conservation"],
            "train36": {k: raw_off["train36"][k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "balanced_binding": raw_off["balanced_binding_eval"]["balanced_binding"],
            "triple_1945": raw_off["balanced_binding_eval"]["triple_1945"],
            "part3_summary": {
                "gate0": raw_off["part3_ref"]["gate0_hard_pass"],
                "C10_ok": raw_off["part3_ref"]["eval25"]["C10_ok"],
                "glk64_total": raw_off["part3_ref"]["glk64_arith"]["total_leak"],
                "glk64_buckets": raw_off["part3_ref"]["glk64_arith"]["buckets"],
                "tool7": raw_off["part3_ref"]["tool7_fict"]["score"],
                "fict": raw_off["part3_ref"]["tool7_fict"]["fict_score"],
                "arith8": raw_off["part3_ref"]["glk64_arith"]["arith8_math"],
            },
            "v17_socratic": raw_soc,
        },
        "parent_policy_prerequisite": prereq,
        "diag0_raw_matrix": diag0_raw,
        "diag0_c1_sh0": {
            "train36": {k: t36_c1[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "v17_socratic": soc_c1["summary"],
            "dev_matrix": diag0_c1,
        },
        "diag0_prior_w5": w5_res,
        "diag1_zero_dc_donor": donor_audit,
    }
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, out_obj)
    print(f"[{PHASE_TAG}] Saved -> {out_path} ({out_obj['elapsed_s']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
