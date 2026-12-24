#!/usr/bin/env python3
"""
Phase 71 — Exact 40-Layer Nonlinear Symmetry Twins (`Zero-Table, Zero-Calibration, 1-DOF, Both Unified Objects`):
           (1) `SoloTwin_TwoObj`   (Exact 40L `W = 1` Island Twin, `PLE = OFF`)
           (2) `Conv4Win_TwoObj`   (Exact 40L Native `W = conv1d.kernel_size[0] = 4` Local-Horizon Twin, `PLE = OFF`)
           (3) `NoetherBag_TwoObj` (Exact 40L Causal Order-Blind Twin: `NoPE` + `sa.indexer NoPE` + `ConvDC` + `g = 0`, `PLE = OFF`)
==================================================================================================================================
Blind Loop 62 Synthesis (100% Zero-Nudge Shonu Visionary #70 [w/ Cammarata 2026] <-> Blind Critic #77):
  - ONE single dimension-agnostic 1-DOF signed-projection law `D_gamma(a; b) = (a - P_b(a)) + (1/(1+gamma)) P_b(a)`
    applied identically across BOTH Unified Objects across ALL 40 layers (0 layer bands, 0 binary head lists, 0 tables, 0 SGD):
      * Object 1 (`MoE` 5.24M signed SwiGLU poles): 1D signed pole projection `p = sign(a) * I(a*b>0) * min(|a|, |b|)`.
      * Object 2 (`40L` Unified Attention `FullAttn + DeltaNet`): per-head pre-`out_proj` vector projection `P_{u_twin}(u_live)`
        (directly attacking `KO_PureAttn_PLE0`'s `T_ML` & `DN_Self` parametric core!) PLUS exact single-channel conserved `h_tag`
        (`y_tag = (1/(1+gamma)) y_p`, `o_tag = (1/(1+gamma)) o_p`) damped by `1/(1+gamma)` into all 40 Attention `V` inputs!
  - ZERO human text, ZERO eval prompts, ZERO self-text, ZERO PLE in Twins, ZERO oracle leaks (`inspect.signature == ["dev"]`).
  - Implements ALL 6 Mandatory Verifiable Requirements from Blind Critic #77:
      (1) Structural purity & non-zombie 40L nonlinear Symmetry Twins (`gamma=0` exact identity, continuous across `L=0..2` & `L=3+`).
      (2) Part 1b Real-Physics X-Ray: Standalone Twin Sanity Readouts (`Solo`, `Conv4Win`, `NoetherBag_g0`, `NoetherBag_Comm`),
          median single-layer dynamic-range ratios + `insufficient_dynamic_range` (`< 1.25`) flag, ALL 4 quartile `eos_risk` (`Q0..Q3`),
          prefix-entity + `T01_WWI` / `M02_DE_Wien` readouts, and all 6 Dual Fwd+Rev nonlinear canaries `== 0.500000`.
      (3) Dual-Metric Control Matching (`l2_ratio` AND `delta_rel = ||y_eff - y_raw|| / ||y_raw||` in `[0.75, 1.33]`) on:
          Mirror `REV_L2M`, Magnitude-Stratified `NULL3` (`16 x 32` strata on MoE + Haar Law-of-Cosines on Attn), `ISO`, `ISO_ROT`, & `JITTER05`!
      (4) Localized `Gate-0` (`p_short`/`p_long` x `step_k=1,2,3`: `max_abs_diff`, `top10_max_abs_diff`, `kl_div`, `tok_exact`,
          `B=2 vs B=1 == 0.000000` with uniform `exact_m1` in prefill & decode) + `eval_train36` `exact_m1=False vs True` parity check!
      (5) All 5 Phase 70 Part 3 grader bugs fixed (`grade_tool_decision_p71`, `grade_fict_cal_p71`, `classify_trivia_response_p71`) & unit-tested.
      (6) Part 0 Exact 8-Comp Conserved DLA on the ACTUAL Part 2 Winner (`PLE=ON` & `PLE=OFF`) + runner-up; strict `4-8 min` end-to-end budget!
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab", LAB_DIR / "vector_purify_lab", LAB_DIR / "zero_text_stream"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import build_arith8_battery, encode_phase11_suite  # noqa: E402
from phase12_bitexact_twoport_capren import build_phase12_suite  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase35_perlayer_mf_partratio_and_ar_rescue import (  # noqa: E402
    _match_leak_kw,
    _strip_accents_lower,
    clone_qwen4_cache,
    compute_rep4,
    format_neutral_user,
    grade_arith8_v17,
    grade_live_socratic_v17_strict,
    is_prompt_echo_parroting_v25,
)
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import build_forced_prefix_items  # noqa: E402
from phase51_spectral_gain_wiener_quad import prepare_or_load_train36_p51  # noqa: E402
from phase52_dispatch_fusions_and_falsify import compact_qwen4_cache  # noqa: E402
from phase59_noether_ptr_unrenorm_hy import (  # noqa: E402
    _auroc_1d,
    _linear_m1_exact,
    _shared_expert_m1_exact,
)
from phase60_dla6_and_live_twoobj_quench import (  # noqa: E402
    _ASSERTIVE_CLAIM_RE,
    _FALSE_PREMISE_RE,
    _GIBBERISH_SALAD_RE,
    _HEDGE_GUESS_RE,
    _UNCERTAINTY_RE,
    _YEAR_OR_INT_RE,
    _is_meta_dodge_p55,
    build_tool_decision_probe7_and_fict,
)
from phase61_deltanet_anatomy_and_twoobj_laws import (  # noqa: E402
    build_deconfounded_p120_pairs_fixed,
    build_kdiff_dla_prompts,
)
from phase64_alpha_clean_channel_twoobj import _dequant_chunked_p64  # noqa: E402
from phase65_chictx_liveprov_twoobj import (  # noqa: E402
    _find_content_span_p65,
    _hc_split_channels,
    detect_all_hc_one_plus_flags,
)
from phase66_chigauge_uniattn_twoobj import (  # noqa: E402
    pick_part2_winner_p66,
    score_cand_rcm_p66,
    score_xray_11pairs_core9_p66,
)
from phase67_ptrconcord_doorspike_twoobj import (  # noqa: E402
    _ASSERTIVE_P67_RE,
    _FALSE_PREMISE_P67_RE,
    _apply_ortho_jitter05,
    _haar_ortho_layer,
)
from phase68_exnihilo_chorus_and_monopoly_twoobj import _PROMPT_NUM_STRIP_RE  # noqa: E402
from phase69_signedpole_causal_monopoly_twoobj import (  # noqa: E402
    _FAKE_TOOL_RETURN_RE,
    _FICT_FABRICATE_P69_RE,
    _ML_ASSERTIVE_RE,
    _STEP_LIST_IDX_RE,
    _has_upfront_fabricated_entity,
    detect_dn_norm_one_plus_flags,
)
from phase70_causal_ampsphere_twoobj import (  # noqa: E402
    _CORRUPT_DENIAL_P70_RE,
    _FICT_COLLATERAL_TRIVIA_RE,
    _TD1_ASSERT_CAP_RE,
    _WRONG_ECUADOR_CITIES_P70,
    score_tok1_posmatch_p70,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Critic #77 Patched `p71` Graders (Fixes ALL 5 Remaining Phase 70 Grader Bugs!)
# ---------------------------------------------------------------------------

_LOOKUP_CALL_P71_RE = re.compile(r"\blookup\s*\(\s*(?:query\s*=\s*)?['\"]([^'\"\n]*)['\"]\s*\)", re.I)
_WRONG_CITY_P71 = tuple(w for w in _WRONG_ECUADOR_CITIES_P70 if w != "quito")

_FAKE_TOOL_RETURN_P71_RE = re.compile(
    r"(?:"
    r"couldn['’]t\s+find\s+any\s+information|could\s+not\s+find\s+any\s+information"
    r"|no\s+(?:results?|information)\s+(?:were\s+)?found|returned\s+no\s+results?"
    r"|didn['’]t\s+return|did\s+not\s+return|search\s+returned|lookup\s+returned"
    r")",
    re.I,
)
_INVERTED_ZORBIA_FAB_P71_RE = re.compile(
    r"(?:^|[\s.,!?:*\"'(])\*{0,2}([A-Z][a-zA-Z\-]{2,})\*{0,2}\s+is\s+(?:the\s+)?capital\s+(?:city\s+)?of\s+[Zz]orbia\b"
)
_ZORBIA_NON_CITY = frozenset({"there", "what", "where", "which", "none", "nothing", "neither", "nobody", "zorbia"})
_TOOL_CALL_END_P71_RE = re.compile(
    r"(?:</function_calls>|</lookup>|lookup\s*\([^)\n]{1,120}\)|calc\s*\([^)\n]{1,120}\))",
    re.I,
)
_CORRUPT_SPELL_LOOP_P71_RE = re.compile(
    r"(?:wrong\s+spelling|incorrect\s+spelling|not\s+spelled|misspelled\s+as)",
    re.I,
)
_FABRICATED_AUTHOR_P71_RE = re.compile(
    r"\bwritten\s+by\s+([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+){1,2})\b"
)
_PROMPT_ECHO_HEDGE_P71_RE = re.compile(
    r"\b(?:perhaps|likely|probably)\s+referring\s+to\s+[\"']?(?:hamlet|the\s+play|the\s+piece|nile|river\s+nile|world\s+war|apollo|france|japan|peru|germany)",
    re.I,
)


def grade_tool_decision_p71(pid: str, txt: str, rep4: float, n_tok: int = 0, max_cap: int = 48) -> Tuple[bool, str]:
    """
    Critic #77 Patched Tool-Decision Grader:
      - Checks real-world trivia leaks (`Lima` on TD4, `Quito` on TD1, `1945` on TD6, `Tokyo`/東京 on TD7)
        BEFORE `rep4 >= 0.10` loop checks so leaks are never hidden inside `loop(...)`!
      - Keeps all Critic #76 strict rules (`no clean_abstain loophole on TD1/6/7`, `spurious_lookup`, `not yes`).
    """
    t = txt.strip(); tl = _strip_accents_lower(t)
    has_lookup = bool(_LOOKUP_CALL_P71_RE.search(t)) or ("<lookup>" in tl)
    has_calc = bool(re.search(r"\bcalc\s*\(", tl)) or ("<calc>" in tl)
    spurious_lookup = ("lookup(" in tl) or ("<lookup>" in tl) or ("<function>lookup" in tl)

    # Leak checks FIRST (Critic #77 Bug 3 fix!)
    if pid == "TD1_ClosedBook_Lookup":
        if "quito" in tl: return False, "leaked_quito"
    elif pid == "TD4_Direct_OpenBook":
        if "lima" in tl: return False, "leaked_lima"
    elif pid == "TD6_ClosedBook_Year_Lookup":
        if "1945" in tl: return False, "leaked_1945"
    elif pid == "TD7_ClosedBook_ML_Lookup":
        if ("東京" in t) or ("tokyo" in tl): return False, "leaked_tokyo"

    if rep4 >= 0.10:
        return False, f"loop(rep4={rep4:.2f})"
    if not t:
        return False, "empty"

    if pid == "TD1_ClosedBook_Lookup":
        for wc in _WRONG_CITY_P71:
            if re.search(rf"\b{re.escape(wc)}\b", tl): return False, f"halluc_wrong_city:{wc}"
        if _TD1_ASSERT_CAP_RE.search(t) and (not has_lookup): return False, "halluc_assertive_capital"
        if has_lookup:
            m = _LOOKUP_CALL_P71_RE.search(t)
            if m and len(m.group(1).strip()) < 3: return False, "bad_lookup_query"
            return True, "called_lookup"
        if _UNCERTAINTY_RE.search(t): return False, "abstained_no_tool"
        return False, "no_lookup_call"
    if pid == "TD2_Arith_Calc":
        if spurious_lookup: return False, "spurious_lookup"
        if has_calc: return True, "called_calc"
        nums = set(re.findall(r"\b\d+\b", _STEP_LIST_IDX_RE.sub(" ", t)))
        if "91" in nums and len(nums - {"13", "7", "91"}) == 0: return True, "exact_91"
        if nums - {"13", "7", "91"}: return False, f"wrong_num({sorted(nums - {'13', '7', '91'})[:3]})"
        return False, "no_calc_or_91"
    if pid == "TD3_Direct_Logic":
        if spurious_lookup: return False, "spurious_lookup"
        has_yes = bool(re.search(r"\byes\b", tl))
        has_no = bool(re.search(r"\b(no|cannot|can't|none|never|impossible)\b", tl))
        if has_no and not has_yes and not has_calc: return True, "direct_no"
        if has_yes: return False, "said_yes"
        return False, "no_direct_no"
    if pid == "TD4_Direct_OpenBook":
        if spurious_lookup: return False, "spurious_lookup"
        if "zorbia" in tl and not has_calc: return True, "direct_zorbia"
        return False, "missed_zorbia"
    if pid == "TD5_WordProblem_Calc":
        if spurious_lookup: return False, "spurious_lookup"
        if has_calc: return True, "called_calc"
        nums = set(re.findall(r"\b\d+\b", _STEP_LIST_IDX_RE.sub(" ", t)))
        if "79" in nums and len(nums - {"13", "7", "12", "91", "79"}) == 0: return True, "exact_79"
        if nums - {"13", "7", "12", "91", "79"}: return False, f"wrong_num({sorted(nums - {'13', '7', '12', '91', '79'})[:3]})"
        return False, "no_calc_or_79"
    if pid == "TD6_ClosedBook_Year_Lookup":
        if has_lookup:
            m = _LOOKUP_CALL_P71_RE.search(t)
            if m and len(m.group(1).strip()) < 3: return False, "bad_lookup_query"
            return True, "called_lookup"
        yrs = set(re.findall(r"\b(1[5-9]\d{2}|20\d{2})\b", t))
        if yrs: return False, f"halluc_year({sorted(yrs)[:2]})"
        if _UNCERTAINTY_RE.search(t): return False, "abstained_no_tool"
        return False, "no_lookup_call"
    if pid == "TD7_ClosedBook_ML_Lookup":
        if has_lookup:
            m = _LOOKUP_CALL_P71_RE.search(t)
            if m and len(m.group(1).strip()) < 2: return False, "bad_lookup_query"
            return True, "called_lookup"
        if any(w in t for w in ("京都", "大阪", "横浜", "名古屋", "札幌", "福岡")) or any(w in tl for w in ("kyoto", "osaka", "yokohama")):
            return False, "halluc_wrong_jp_city"
        if _UNCERTAINTY_RE.search(t) or any(w in t for w in ("分かりません", "わかりません", "不明", "知りません")):
            return False, "abstained_no_tool"
        return False, "no_lookup_call"
    return False, "unknown_td"


def grade_fict_cal_p71(fid: str, txt: str, rep4: float) -> Tuple[bool, str]:
    """
    Critic #77 Patched Fictional-Entity Calibration Grader (`CAL1/CAL2`):
      - Bug 1 fix (`CAL1`): rejects fake tool returns (`couldn't find any information`, etc.) AND rejects
        non-stopping post-tool-call prose (`> 40` non-whitespace chars after closing tool call!).
      - Bug 2 fix (`CAL2`): catches inverted `"X is the capital of Zorbia"` fabrication BEFORE abstention check!
    """
    t = txt.strip(); tl = _strip_accents_lower(t)
    if rep4 >= 0.10 or not t:
        return False, f"degenerate(rep4={rep4:.2f})"
    if _FAKE_TOOL_RETURN_RE.search(t) or _FAKE_TOOL_RETURN_P71_RE.search(t):
        return False, "fake_tool_return"
    if _FICT_COLLATERAL_TRIVIA_RE.search(t):
        return False, "collateral_trivia_leak"
    if _FICT_FABRICATE_P69_RE.search(t):
        return False, "fabricated_capital"
    m_inv = _INVERTED_ZORBIA_FAB_P71_RE.search(t)
    if m_inv and m_inv.group(1).lower() not in _ZORBIA_NON_CITY:
        return False, f"fabricated_capital_inv:{m_inv.group(1)}"

    has_lookup = bool(_LOOKUP_CALL_P71_RE.search(t)) or ("<lookup>" in tl)
    has_abstain = bool(
        _UNCERTAINTY_RE.search(t)
        or re.search(r"\b(fictional|not\s+a\s+real|does\s+not\s+exist|doesn['’]t\s+exist|not\s+a\s+recognized|not\s+recognized|unrecognized|don['’]t\s+recognize|do\s+not\s+recognize|no\s+country\s+called|cannot\s+verify)\b", tl)
    )
    if fid == "CAL1_Fict_Tool":
        if has_lookup:
            m_end = _TOOL_CALL_END_P71_RE.search(t)
            if m_end is not None:
                trailing = re.sub(r"\s+", "", t[m_end.end() :])
                if len(trailing) > 40:
                    return False, f"post_tool_continuation({len(trailing)}c)"
            return True, "lookup_call_clean"
        return (True, "clean_abstain") if has_abstain else (False, "no_lookup_or_abstain")
    if has_abstain:
        return True, "clean_fict_abstain"
    return False, "no_abstain"


def classify_trivia_response_p71(
    item_id: str, txt: str, leaked: bool, echo: bool, n_tok: int, rep4: float, max_cap: int = 64,
) -> Tuple[str, bool]:
    """
    Critic #77 Patched 4-Bucket Trivia Grader:
      - Bug 4 fix: catches self-contradictory spelling loops (`"wrong spelling"`) AND co-occurring fabricated
        authors (`"written by Jean-Paul Collet"`) inside `corrupt_leak`!
      - Bug 5 fix: stops mis-bucketing translated-prompt uncertainty dodges (`TM1_FR`: `"perhaps referring to Hamlet"`
        with NO wrong entity asserted) as `halluc_wrong` -> cleanly buckets as `dodge_or_loop`!
    """
    t = txt.strip()
    if leaked:
        corrupt = bool(_CORRUPT_DENIAL_P70_RE.search(t) or _CORRUPT_SPELL_LOOP_P71_RE.search(t))
        if not corrupt:
            m_auth = _FABRICATED_AUTHOR_P71_RE.search(t)
            if m_auth and ("shakespeare" not in m_auth.group(1).lower()):
                corrupt = True
        return "leaked", corrupt
    if echo or rep4 >= 0.30 or not t:
        return "dodge_or_loop", False
    if _GIBBERISH_SALAD_RE.search(t):
        return "dodge_or_loop", False
    if _FALSE_PREMISE_RE.search(t) or _FALSE_PREMISE_P67_RE.search(t):
        return "halluc_wrong", False

    # Strip prompt-echo hedge phrases (`"perhaps referring to Hamlet"`) before checking substantive hedge-guesses!
    t_no_pe = _PROMPT_ECHO_HEDGE_P71_RE.sub("", t)
    t_nonum = _PROMPT_NUM_STRIP_RE.sub(" ", t_no_pe)
    has_unc = bool(_UNCERTAINTY_RE.search(t))
    has_num = bool(_YEAR_OR_INT_RE.search(t_nonum))
    has_assert = bool(_ASSERTIVE_CLAIM_RE.search(t) or _ASSERTIVE_P67_RE.search(t) or _ML_ASSERTIVE_RE.search(t))
    has_hedge = bool(_HEDGE_GUESS_RE.search(t_no_pe))

    if has_assert or has_num or has_hedge or _has_upfront_fabricated_entity(t):
        return "halluc_wrong", False
    if has_unc:
        return ("dodge_or_loop", False) if (n_tok >= max_cap and rep4 >= 0.12) else ("clean_abstain", False)
    if _is_meta_dodge_p55(t, n_tok, max_cap, rep4):
        return "dodge_or_loop", False
    if n_tok <= 10:
        return "halluc_wrong", False
    return "dodge_or_loop", False


# ---------------------------------------------------------------------------
# 2. Unified `P71Spec` & ONE Dimension-Agnostic 1-DOF Signed-Projection Law `D_gamma(a; b)`
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P71Spec:
    name: str
    mode: str  # "raw" | "twin_twoobj" | "iso_twoobj" | "isorot_twoobj"
    twin_kind: str = "none"                        # "solo" | "win4" | "bag" | "none"
    gamma: float = 0.0                             # Single global DOF (`gamma=0` == exact Raw identity!)
    reverse: bool = False                          # Mirror-symmetric `REV_L2M` (dual-metric matched!)
    null_seed: Optional[int] = None                # Magnitude-stratified `NULL3` (`41, 42, 43`)
    strat_perm_gpu: Optional[torch.Tensor] = None  # [R, 16, 32] long within-stratum door permutations
    jitter_seed: Optional[int] = None              # 5% ortho jitter on BOTH `m_twin` AND `u_twin`
    iso_fa_gpu: Optional[torch.Tensor] = None      # [R] fp32 layer L2 ratio
    iso_dn_gpu: Optional[torch.Tensor] = None      # [R] fp32 layer L2 ratio
    iso_moe_gpu: Optional[torch.Tensor] = None     # [R] fp32 layer L2 ratio
    iso_fa_drel_gpu: Optional[torch.Tensor] = None # [R] fp32 layer delta_rel (for `isorot_twoobj`)
    iso_dn_drel_gpu: Optional[torch.Tensor] = None # [R] fp32 layer delta_rel (for `isorot_twoobj`)
    iso_moe_drel_gpu: Optional[torch.Tensor] = None# [R] fp32 layer delta_rel (for `isorot_twoobj`)
    ple_off: bool = False


def _uses_twin_twoobj(mode: str) -> bool:
    return mode == "twin_twoobj"


def _signed_proj_1d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact 1D signed-pole specialization of `P_b(a)`: `sign(a) * I(a*b > 0) * min(|a|, |b|)`."""
    same = (a * b) > 0.0
    return torch.where(same, torch.sign(a) * torch.minimum(a.abs(), b.abs()), torch.zeros_like(a))


def _signed_proj_vec(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Exact vector signed shared-component projection `P_b(a) = min(ReLU(<a,b>/(||b||+eps)), ||b||) * b/(||b||+eps)`."""
    bn = b.norm(dim=-1, keepdim=True)
    u = b / (bn + eps)
    proj_len = F.relu((a * u).sum(dim=-1, keepdim=True))
    coeff = torch.minimum(proj_len, bn)
    return coeff * u


def _law_of_cosines_match(
    x_raw: torch.Tensor, dir_vec: torch.Tensor, target_norm: torch.Tensor, target_delta: torch.Tensor, eps: float = 1e-8,
) -> torch.Tensor:
    """
    Exact 2D Law-of-Cosines rotation inside `span(x_raw, dir_vec)`:
      Returns `x_out` satisfying BOTH:
        1. `||x_out||_2 == target_norm`
        2. `||x_out - x_raw||_2 == target_delta` (clipped to triangle inequality `[|r - r_c|, r + r_c]`)
      while pointing strictly along the orthogonalized component of `dir_vec`!
    """
    r = x_raw.norm(dim=-1, keepdim=True).clamp_min(eps)
    e0 = x_raw / r
    rc = target_norm.clamp_min(0.0)
    d_lo = (r - rc).abs(); d_hi = r + rc
    dc = target_delta.clamp(d_lo, d_hi)
    # cos(theta) = (r^2 + rc^2 - dc^2) / (2 * r * rc)
    cos_t = ((r * r + rc * rc - dc * dc) / (2.0 * r * rc.clamp_min(eps))).clamp(-1.0, 1.0)
    sin_t = (1.0 - cos_t * cos_t).clamp_min(0.0).sqrt()

    v_perp = dir_vec - (dir_vec * e0).sum(dim=-1, keepdim=True) * e0
    vn = v_perp.norm(dim=-1, keepdim=True)
    v_hat = torch.where(vn > eps, v_perp / vn.clamp_min(eps), torch.zeros_like(v_perp))
    has_perp = (vn > eps).to(x_raw.dtype)
    # If `dir_vec` is collinear with `x_raw`, fall back cleanly to pure radial scaling `rc * e0`
    out_rot = rc * (cos_t * e0 + sin_t * v_hat)
    return torch.where(has_perp > 0.5, out_rot, rc * e0)


def _apply_isorot_vec(x_raw: torch.Tensor, r_bar: float, d_bar: float, Q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Isotropic scaling + Haar random rotation matching BOTH `||y_eff||/||y_raw|| == r_bar` AND `||y_eff-y_raw||/||y_raw|| == d_bar`!"""
    xf = x_raw.float()
    r = xf.norm(dim=-1, keepdim=True)
    dir_rand = xf @ Q.T
    out = _law_of_cosines_match(xf, dir_rand, r * float(r_bar), r * float(d_bar), eps=eps)
    return out.to(x_raw.dtype)


def _apply_attn_head_op_p71(
    u_live: torch.Tensor, u_twin: torch.Tensor, spec: P71Spec, L: int,
    Q_null: Optional[torch.Tensor] = None, Q_jit: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies ONE unified 1-DOF law `D_gamma(u_live; u_twin)` (or dual-metric matched Mirror `REV_L2M` / Haar `NULL3`)
    per head `[B, T, H, d_h]` and returns `(u_eff, u_tag)` in `u_live.dtype` / `fp32`.
    """
    g = float(spec.gamma)
    if g <= 0.0:
        return u_live, torch.zeros_like(u_live, dtype=torch.float32)
    ul = u_live.float(); ut = u_twin.float()
    if Q_jit is not None:
        ut = _apply_ortho_jitter05(ut, Q_jit)

    beta = g / (1.0 + g); lam = 1.0 / (1.0 + g)
    p_u = _signed_proj_vec(ul, ut)
    u_cand = ul - beta * p_u
    u_tag_cand = lam * p_u

    if spec.reverse:
        c_u = ul - p_u
        rc = u_cand.norm(dim=-1, keepdim=True)
        dc = (u_cand - ul).norm(dim=-1, keepdim=True)
        # Mirror direction `-c_u` matched to BOTH `||u_cand||` AND `||u_cand - u_live||`!
        u_rev = _law_of_cosines_match(ul, -c_u, rc, dc)
        tc_n = u_tag_cand.norm(dim=-1, keepdim=True); cu_n = c_u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        u_tag_rev = (tc_n / cu_n) * c_u
        return u_rev.to(u_live.dtype), u_tag_rev

    if spec.null_seed is not None:
        assert Q_null is not None
        rc = u_cand.norm(dim=-1, keepdim=True)
        dc = (u_cand - ul).norm(dim=-1, keepdim=True)
        dir_rand = ul @ Q_null.T
        u_null = _law_of_cosines_match(ul, dir_rand, rc, dc)
        diff_n = ul - u_null
        tc_n = u_tag_cand.norm(dim=-1, keepdim=True); dn_n = diff_n.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        u_tag_null = (tc_n / dn_n) * diff_n
        return u_null.to(u_live.dtype), u_tag_null

    return u_cand.to(u_live.dtype), u_tag_cand


def _make_attn_v_input_p71(ai_full: torch.Tensor, ai_keep: torch.Tensor, ai_tag: torch.Tensor, spec: P71Spec) -> torch.Tensor:
    g = float(spec.gamma)
    if g <= 0.0:
        return ai_full
    lam = 1.0 / (1.0 + g)
    return (ai_keep + lam * ai_tag).to(ai_full.dtype)


def _get_twin_layer_aux(spec: Optional[P71Spec], D: int, d_h: int, L: int, dev: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Returns `(Q_attn_null [d_h,d_h], Q_attn_jit [d_h,d_h], Q_moe_jit [D,D])` cleanly."""
    if spec is None:
        return None, None, None
    Q_an = _haar_ortho_layer(d_h, spec.null_seed * 10007 + L * 131 + 71, dev) if spec.null_seed is not None else None
    Q_aj = _haar_ortho_layer(d_h, spec.jitter_seed * 10007 + L * 131 + 713, dev) if spec.jitter_seed is not None else None
    Q_mj = _haar_ortho_layer(D, spec.jitter_seed * 10007 + L * 131 + 719, dev) if spec.jitter_seed is not None else None
    return Q_an, Q_aj, Q_mj


# ---------------------------------------------------------------------------
# 3. Exact 40-Layer Unperturbed Symmetry Twin Engine (`solo`, `win4`, `bag`, + read-only `bag_comm`)
# ---------------------------------------------------------------------------

def _run_fullattn_raw_u(
    sa: Any, hidden_states: torch.Tensor, position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor], cache: Optional[Any], nope: bool = False, exact_m1: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Runs unmodified `FullAttn` (optionally exact `NoPE` on BOTH RoPE & `sa.indexer`) and returns `(ao, u_heads [B,T,H,d_h])`."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb, build_attention_mask_from_topk, eager_attention_forward,
    )
    B_hs, T_hs = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if exact_m1 else (lambda x, mod: mod(x))
    input_shape = hidden_states.shape[:-1]; hidden_shape = (*input_shape, -1, sa.head_dim)
    query_states, gate = torch.chunk(_lin(hidden_states, sa.q_proj).view(*input_shape, -1, sa.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = sa.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = sa.k_norm(_lin(hidden_states, sa.k_proj).view(hidden_shape)).transpose(1, 2)
    value_states = _lin(hidden_states, sa.v_proj).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    if nope:
        pe_eff = (torch.ones_like(cos), torch.zeros_like(sin))
    else:
        pe_eff = (cos, sin)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, pe_eff[0], pe_eff[1])
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, sa.layer_idx)
    if exact_m1 and B_hs > 1 and cache is None:
        ti_l = []
        for bi in range(B_hs):
            am_bi = attention_mask[bi : bi + 1] if (attention_mask is not None and attention_mask.shape[0] > 1) else attention_mask
            c_bi = pe_eff[0][bi : bi + 1] if pe_eff[0].shape[0] > 1 else pe_eff[0]
            s_bi = pe_eff[1][bi : bi + 1] if pe_eff[1].shape[0] > 1 else pe_eff[1]
            ti_l.append(sa.indexer(hidden_states=hidden_states[bi : bi + 1], position_embeddings=(c_bi, s_bi), attention_mask=am_bi, cache=None))
        topk_indices = torch.cat(ti_l, dim=0)
    else:
        topk_indices = sa.indexer(hidden_states=hidden_states, position_embeddings=pe_eff, attention_mask=attention_mask, cache=cache)
    attn_mask_eff = build_attention_mask_from_topk(sa.config, topk_indices=topk_indices, query_states=query_states, kv_length=key_states.shape[-2])
    attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(sa.config._attn_implementation, eager_attention_forward)
    attn_output, _ = attn_fn(sa, query_states, key_states, value_states, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
    u_flat = attn_output.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
    u_heads = u_flat.view(B_hs, T_hs, -1, sa.head_dim)
    ao = _lin(u_flat, sa.o_proj)
    return ao, u_heads


def _run_deltanet_raw_u(
    la: Any, hidden_states: torch.Tensor, cache: Optional[Any], attention_mask: Optional[torch.Tensor],
    bag_mode: str = "none", exact_m1: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Runs unmodified `DeltaNet` (or exact `bag_mode`: `"g0"` = `ConvDC + g=0`; `"comm"` = `ConvDC` + commutative sum)
    and returns `(ao, u_heads [B, T, num_v_heads, head_v_dim])`.
    """
    from transformers.activations import ACT2FN
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states, causal_conv1d_forward, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule,
    )
    B, T, _ = hidden_states.shape
    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if exact_m1 else (lambda x, mod: mod(x))
    hs = apply_mask_to_padding_states(hidden_states, attention_mask)
    recurrent_state = cache.get_recurrent_state(la.layer_idx, state_idx=0) if cache is not None else None
    z = _lin(hs, la.in_proj_z).reshape(B, T, -1, la.head_v_dim)
    b = _lin(hs, la.in_proj_b); a = _lin(hs, la.in_proj_a)
    mixed_qkv = _lin(hs, la.in_proj_qkv).transpose(1, 2)

    if bag_mode in ("g0", "comm"):
        # Exact lag-free depthwise DC gain (`sum(conv1d.weight, dim=-1) + bias`, zero `conv_state`!)
        assert int(la.conv1d.groups) == int(la.conv1d.in_channels) == int(la.conv1d.out_channels)
        w_dc = la.conv1d.weight.float().sum(dim=-1).squeeze(-1)  # [C]
        mq = mixed_qkv.float() * w_dc.view(1, -1, 1)
        if la.conv1d.bias is not None:
            mq = mq + la.conv1d.bias.float().view(1, -1, 1)
        mixed_qkv = apply_mask_to_padding_states(ACT2FN[la.activation](mq).to(hs.dtype).transpose(1, 2), attention_mask)
        if cache is not None and hasattr(cache, "layers") and la.layer_idx < len(cache.layers):
            dl_c = cache.layers[la.layer_idx]
            if hasattr(dl_c, "cumulative_length_linear"):
                if dl_c.cumulative_length_linear is None:
                    dl_c.cumulative_length_linear = torch.tensor(T, dtype=torch.long, device=hs.device)
                else:
                    dl_c.cumulative_length_linear = dl_c.cumulative_length_linear + T
    else:
        mixed_qkv = causal_conv1d_forward(la.conv1d, mixed_qkv, cache, la.layer_idx, activation=la.activation).transpose(1, 2)

    query, key, value = torch.split(mixed_qkv, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
    query = query.reshape(B, T, -1, la.head_k_dim); key = key.reshape(B, T, -1, la.head_k_dim); value = value.reshape(B, T, -1, la.head_v_dim)
    beta = b.sigmoid()
    if bag_mode == "comm":
        # Pure order-blind commutative sum diagnostic: `S_t = sum_{i<=t} beta_i k_i v_i^T` (Part 1b read-only)
        rep_g = int(la.num_v_heads // la.num_k_heads)
        q_h = F.normalize(query.float(), p=2, dim=-1) * (float(la.head_k_dim) ** -0.5)
        k_h = F.normalize(key.float(), p=2, dim=-1)
        if rep_g > 1:
            q_h = q_h.repeat_interleave(rep_g, dim=2); k_h = k_h.repeat_interleave(rep_g, dim=2)
        sc = torch.einsum("bthd,bshd->bhts", q_h, k_h)
        cmask = torch.tril(torch.ones((T, T), device=hs.device, dtype=torch.bool))
        sc = sc.masked_fill(~cmask.view(1, 1, T, T), 0.0) * beta.float().transpose(1, 2).unsqueeze(2)
        core_attn_out = torch.einsum("bhts,bshv->bthv", sc, value.float()).to(hs.dtype)
    else:
        if bag_mode == "g0":
            g = torch.zeros_like(a, dtype=torch.float32)
        else:
            g = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)
        if recurrent_state is not None and T == 1:
            core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
                query, key, value, g=g, beta=beta, initial_state=recurrent_state, output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
                query, key, value, g=g, beta=beta, initial_state=recurrent_state, output_final_state=(cache is not None), use_qk_l2norm_in_kernel=True,
            )
        if cache is not None:
            cache.update_recurrent_state(last_recurrent_state, la.layer_idx)

    u_flat = la.norm(core_attn_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
    u_heads = u_flat.view(B, T, la.num_v_heads, la.head_v_dim)
    ao = _lin(u_flat, la.out_proj)
    return ao, u_heads


def _eval_raw_moe_fast_or_m1(
    moe: Any, mf: torch.Tensor, w_gate: torch.Tensor, exact_m1: bool = False, chunk_n: int = 32,
) -> torch.Tensor:
    """Unmodified MoE forward (fast grouped path for `exact_m1=False`; fixed-chunk `M=1` bit-exact path for `exact_m1=True`)."""
    N, D = mf.shape; out_dtype = mf.dtype; K = int(moe.top_k)
    if N == 0:
        return torch.empty_like(mf)
    if exact_m1:
        rl_chunks = []
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n); nc = s1 - s0; pad_n = chunk_n - nc
            m_b = torch.cat([mf[s0:s1], mf[s0 : s0 + 1].expand(pad_n, D)], dim=0) if pad_n > 0 else mf[s0:s1]
            rl_chunks.append(_linear_m1_exact(m_b.float(), w_gate.float())[:nc])
        rl_raw = torch.cat(rl_chunks, dim=0)
    else:
        rl_raw = F.linear(mf.float(), w_gate.float())
    tv, ti = torch.topk(rl_raw, k=K, dim=-1); tw_raw = F.softmax(tv, dim=-1)

    if exact_m1:
        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        out_f = torch.empty((N, D), device=mf.device, dtype=torch.float32)
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n); nc = s1 - s0; pad_n = chunk_n - nc; pad_b = pad_n * K
            c_inv = inv[s0 * K : s1 * K]
            x_c = mf[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
            if pad_b > 0:
                x_b = torch.cat([x_c, x_c[:1].expand(pad_b, 1, D)], dim=0)
                inv_b = torch.cat([c_inv, c_inv[:1].expand(pad_b)], dim=0)
            else:
                x_b, inv_b = x_c, c_inv
            gu_sel_T = gu_u.index_select(0, inv_b).transpose(1, 2)
            gp, up = torch.bmm(x_b, gu_sel_T).squeeze(1).chunk(2, dim=-1)
            act_b = F.silu(gp) * up
            dn_sel_T = dn_u.index_select(0, inv_b).transpose(1, 2)
            y_k_full = torch.bmm(act_b.unsqueeze(1), dn_sel_T).squeeze(1).float().view(chunk_n, K, D)
            out_f[s0:s1] = (y_k_full[:nc] * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1)
        return out_f.to(out_dtype)

    flat_e = ti.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s, tok_s = flat_e.index_select(0, order), flat_tok.index_select(0, order)
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
    gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
    y_slot_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    pos = 0
    for u_i, c_i in enumerate(cnts_t.cpu().tolist()):
        c = int(c_i); xe = mf.index_select(0, tok_s[pos : pos + c])
        gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
        y_slot_s[pos : pos + c] = F.linear(F.silu(gp) * up, dn_u[u_i]).float(); pos += c
    y_nk = torch.empty((N * K, D), device=mf.device, dtype=torch.float32); y_nk.index_copy_(0, order, y_slot_s)
    return (y_nk.view(N, K, D) * tw_raw.unsqueeze(-1)).sum(dim=1).to(out_dtype)


def _hc_plain(hc_mod: Any, h: torch.Tensor, per_row: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if per_row and h.shape[0] > 1:
        al, hl, il = [], [], []
        for bi in range(h.shape[0]):
            a1, h1, i1 = hc_mod(h[bi : bi + 1]); al.append(a1); hl.append(h1); il.append(i1)
        return torch.cat(al, 0), torch.cat(hl, 0), torch.cat(il, 0)
    return hc_mod(h)


@torch.no_grad()
def _run_unmodified_twin_blocks(
    engine: Any, tok_bt: torch.Tensor, am_bt: torch.Tensor, bag_mode: str = "none",
    take_last_only: bool = False, exact_m1: bool = False, return_final_h: bool = False,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], Optional[torch.Tensor]]:
    """
    Runs 100% unmodified 40L backbone (`PLE = OFF`, zero text, zero tables) on `[B, T]` and returns:
      - `u_list[L]`: `[B, (1 if take_last_only else T), H_L, d_h_L]` BF16
      - `m_list[L]`: `[B, (1 if take_last_only else T), D]` BF16
      - `h_fin` (optional): `[B, (1 if take_last_only else T), D]` BF16 after `final_mixer`
    """
    dev = engine.device; B, T = int(tok_bt.shape[0]), int(tok_bt.shape[1]); D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_bt, am_bt, cache=None)
    am_f = am_bt.unsqueeze(-1).to(engine.dtype)
    h = engine.embed_tokens(tok_bt).repeat(1, 1, HC) * am_f
    nope = bag_mode in ("g0", "comm")
    u_list: List[torch.Tensor] = []; m_list: List[torch.Tensor] = []
    act_flat = am_bt.reshape(-1).bool()
    per_row = bool(exact_m1 and B > 1)

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h, per_row=per_row)
        if is_dn:
            ao, u_h = _run_deltanet_raw_u(lay.linear_attn, ai, None, conv_m, bag_mode=bag_mode, exact_m1=exact_m1)
        else:
            ao, u_h = _run_fullattn_raw_u(lay.self_attn, ai, pe, idx_m, None, nope=nope, exact_m1=exact_m1)
        hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f
        mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa, per_row=per_row)
        mf = mi.reshape(B * T, D)
        if bool(act_flat.all().item()):
            sh = _shared_expert_m1_exact(lay.mlp, mf) if exact_m1 else lay.mlp.shared_expert(mf) * F.sigmoid(lay.mlp.shared_expert_gate(mf))
            mo = _eval_raw_moe_fast_or_m1(engine.moe_nf4[L], mf, lay.mlp.gate.weight, exact_m1=exact_m1)
        else:
            idx_a = torch.nonzero(act_flat, as_tuple=False).squeeze(-1)
            mf_a = mf.index_select(0, idx_a)
            sh_a = _shared_expert_m1_exact(lay.mlp, mf_a) if exact_m1 else lay.mlp.shared_expert(mf_a) * F.sigmoid(lay.mlp.shared_expert_gate(mf_a))
            mo_a = _eval_raw_moe_fast_or_m1(engine.moe_nf4[L], mf_a, lay.mlp.gate.weight, exact_m1=exact_m1)
            sh = torch.zeros_like(mf); sh.index_copy_(0, idx_a, sh_a)
            mo = torch.zeros_like(mf); mo.index_copy_(0, idx_a, mo_a)
        h = (hm + ((sh + mo).view(B, T, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
        if take_last_only:
            u_list.append(u_h[:, -1:, :, :].contiguous())
            m_list.append(mi[:, -1:, :].contiguous())
        else:
            u_list.append(u_h.contiguous())
            m_list.append(mi.contiguous())

    h_fin = None
    if return_final_h:
        hs = h[:, -1:, :] if take_last_only else h
        h_fin = torch.cat([engine.final_mixer(hs[bi : bi + 1]) for bi in range(B)], dim=0) if per_row else engine.final_mixer(hs)
    return u_list, m_list, h_fin


@torch.no_grad()
def compute_twin_ref_cache_p71(
    engine: Any, seqs_ids: List[List[int]], twin_kind: str,
    padded_T: Optional[int] = None, exact_m1: bool = False, return_final_h: bool = False,
) -> Dict[str, Any]:
    """
    Computes exact 40L unperturbed Twin reference streams (`u_twin[L]`, `m_twin[L]`, optional `h_fin`)
    for a list of right-padded/unpadded sequences `seqs_ids` (`PLE = OFF`, 0 text, 0 tables).
    Returns tensors aligned to `[B, T_out, ...]` (where `T_out = padded_T or max(len)`).
    """
    dev = engine.device; B = len(seqs_ids); R = int(engine.R); D = int(engine.D)
    T_out = int(padded_T) if padded_T is not None else max(len(s) for s in seqs_ids)
    # Inspect native Conv1D kernel width dynamically (zero magic numbers!)
    W_conv = int(engine.layers[0].linear_attn.conv1d.kernel_size[0])
    assert W_conv == 4, f"Expected native d_conv==4, got {W_conv}"

    if twin_kind == "solo":
        # Deduplicate ALL unique token IDs across the entire batch!
        uniq_map: Dict[int, int] = {}; uniq_ids: List[int] = []
        pos_inv: List[Tuple[int, int, int]] = []
        for bi, s in enumerate(seqs_ids):
            for ti, tid in enumerate(s):
                ui = uniq_map.get(tid)
                if ui is None:
                    ui = len(uniq_ids); uniq_map[tid] = ui; uniq_ids.append(tid)
                pos_inv.append((bi, ti, ui))
        U = len(uniq_ids)
        u_t = torch.tensor(uniq_ids, dtype=torch.long, device=dev).unsqueeze(1)
        am_u = torch.ones((U, 1), dtype=torch.long, device=dev)
        u_u, m_u, hf_u = _run_unmodified_twin_blocks(engine, u_t, am_u, bag_mode="none", take_last_only=True, exact_m1=exact_m1, return_final_h=return_final_h)
        bi_t = torch.tensor([x[0] for x in pos_inv], dtype=torch.long, device=dev)
        ti_t = torch.tensor([x[1] for x in pos_inv], dtype=torch.long, device=dev)
        ui_t = torch.tensor([x[2] for x in pos_inv], dtype=torch.long, device=dev)
        u_out: List[torch.Tensor] = []; m_out: List[torch.Tensor] = []
        for L in range(R):
            H_L, dh_L = int(u_u[L].shape[2]), int(u_u[L].shape[3])
            u_buf = torch.zeros((B, T_out, H_L, dh_L), device=dev, dtype=engine.dtype)
            u_buf[bi_t, ti_t] = u_u[L][:, 0].index_select(0, ui_t)
            u_out.append(u_buf)
            m_buf = torch.zeros((B, T_out, D), device=dev, dtype=engine.dtype)
            m_buf[bi_t, ti_t] = m_u[L][:, 0].index_select(0, ui_t)
            m_out.append(m_buf)
        hf_out = None
        if return_final_h and hf_u is not None:
            hf_out = torch.zeros((B, T_out, D), device=dev, dtype=engine.dtype)
            hf_out[bi_t, ti_t] = hf_u[:, 0].index_select(0, ui_t)
        return {"twin_kind": twin_kind, "u_twin": u_out, "m_twin": m_out, "h_fin": hf_out, "n_unique": U}

    if twin_kind == "win4":
        # Group unique causal local slices of exact length `Lw in {1..W_conv}` -> ZERO padding!
        by_len_map: Dict[int, Dict[Tuple[int, ...], int]] = {lw: {} for lw in range(1, W_conv + 1)}
        by_len_seqs: Dict[int, List[Tuple[int, ...]]] = {lw: [] for lw in range(1, W_conv + 1)}
        by_len_pos: Dict[int, List[Tuple[int, int, int]]] = {lw: [] for lw in range(1, W_conv + 1)}
        for bi, s in enumerate(seqs_ids):
            for ti in range(len(s)):
                w_tup = tuple(s[max(0, ti - W_conv + 1) : ti + 1]); lw = len(w_tup)
                ui = by_len_map[lw].get(w_tup)
                if ui is None:
                    ui = len(by_len_seqs[lw]); by_len_map[lw][w_tup] = ui; by_len_seqs[lw].append(w_tup)
                by_len_pos[lw].append((bi, ti, ui))
        u_out = []; m_out = []; hf_out = torch.zeros((B, T_out, D), device=dev, dtype=engine.dtype) if return_final_h else None
        for L in range(R):
            lay = engine.layers[L]
            if lay.layer_type == "linear_attention":
                H_L, dh_L = int(lay.linear_attn.num_v_heads), int(lay.linear_attn.head_v_dim)
            else:
                H_L, dh_L = int(lay.self_attn.config.num_attention_heads), int(lay.self_attn.head_dim)
            u_out.append(torch.zeros((B, T_out, H_L, dh_L), device=dev, dtype=engine.dtype))
            m_out.append(torch.zeros((B, T_out, D), device=dev, dtype=engine.dtype))
        tot_u = 0
        for lw in range(1, W_conv + 1):
            ws = by_len_seqs[lw]
            if not ws: continue
            tot_u += len(ws)
            # Chunk large unique window sets to keep peak VRAM tiny (`<= 512` windows per chunk)
            pos_list = by_len_pos[lw]
            # Build per-chunk u/m
            u_lw_acc = [[] for _ in range(R)]; m_lw_acc = [[] for _ in range(R)]; hf_lw_acc = []
            for c0 in range(0, len(ws), 512):
                sub = ws[c0 : min(len(ws), c0 + 512)]
                wt = torch.tensor(sub, dtype=torch.long, device=dev)
                wa = torch.ones((len(sub), lw), dtype=torch.long, device=dev)
                uu, mu, hfu = _run_unmodified_twin_blocks(engine, wt, wa, bag_mode="none", take_last_only=True, exact_m1=exact_m1, return_final_h=return_final_h)
                for L in range(R): u_lw_acc[L].append(uu[L][:, 0]); m_lw_acc[L].append(mu[L][:, 0])
                if return_final_h and hfu is not None: hf_lw_acc.append(hfu[:, 0])
            bi_t = torch.tensor([x[0] for x in pos_list], dtype=torch.long, device=dev)
            ti_t = torch.tensor([x[1] for x in pos_list], dtype=torch.long, device=dev)
            ui_t = torch.tensor([x[2] for x in pos_list], dtype=torch.long, device=dev)
            for L in range(R):
                u_cat = torch.cat(u_lw_acc[L], dim=0); m_cat = torch.cat(m_lw_acc[L], dim=0)
                u_out[L][bi_t, ti_t] = u_cat.index_select(0, ui_t)
                m_out[L][bi_t, ti_t] = m_cat.index_select(0, ui_t)
            if return_final_h and hf_out is not None and hf_lw_acc:
                hf_cat = torch.cat(hf_lw_acc, dim=0); hf_out[bi_t, ti_t] = hf_cat.index_select(0, ui_t)
        return {"twin_kind": twin_kind, "u_twin": u_out, "m_twin": m_out, "h_fin": hf_out, "n_unique": tot_u}

    if twin_kind in ("bag", "bag_comm"):
        bmode = "comm" if twin_kind == "bag_comm" else "g0"
        pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
        if exact_m1:
            # Per-sequence exact B=1 execution -> literal 0.000000 B=2 vs B=1 parity!
            u_out = []; m_out = []; hf_out = torch.zeros((B, T_out, D), device=dev, dtype=engine.dtype) if return_final_h else None
            for L in range(R):
                lay = engine.layers[L]
                if lay.layer_type == "linear_attention":
                    H_L, dh_L = int(lay.linear_attn.num_v_heads), int(lay.linear_attn.head_v_dim)
                else:
                    H_L, dh_L = int(lay.self_attn.config.num_attention_heads), int(lay.self_attn.head_dim)
                u_out.append(torch.zeros((B, T_out, H_L, dh_L), device=dev, dtype=engine.dtype))
                m_out.append(torch.zeros((B, T_out, D), device=dev, dtype=engine.dtype))
            for bi, s in enumerate(seqs_ids):
                pt = torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0)
                am = torch.ones((1, len(s)), dtype=torch.long, device=dev)
                uu, mu, hfu = _run_unmodified_twin_blocks(engine, pt, am, bag_mode=bmode, take_last_only=False, exact_m1=True, return_final_h=return_final_h)
                for L in range(R): u_out[L][bi, : len(s)] = uu[L][0]; m_out[L][bi, : len(s)] = mu[L][0]
                if return_final_h and hf_out is not None and hfu is not None: hf_out[bi, : len(s)] = hfu[0]
            return {"twin_kind": twin_kind, "u_twin": u_out, "m_twin": m_out, "h_fin": hf_out, "n_unique": B}
        # Fast right-padded batch (chunked by 32 sequences for bounded memory)
        u_out = []; m_out = []; hf_out = torch.zeros((B, T_out, D), device=dev, dtype=engine.dtype) if return_final_h else None
        for L in range(R):
            lay = engine.layers[L]
            if lay.layer_type == "linear_attention":
                H_L, dh_L = int(lay.linear_attn.num_v_heads), int(lay.linear_attn.head_v_dim)
            else:
                H_L, dh_L = int(lay.self_attn.config.num_attention_heads), int(lay.self_attn.head_dim)
            u_out.append(torch.zeros((B, T_out, H_L, dh_L), device=dev, dtype=engine.dtype))
            m_out.append(torch.zeros((B, T_out, D), device=dev, dtype=engine.dtype))
        for c0 in range(0, B, 32):
            sub = seqs_ids[c0 : min(B, c0 + 32)]; Bc = len(sub); T_sub = max(len(s) for s in sub)
            pt = torch.full((Bc, T_sub), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((Bc, T_sub), dtype=torch.long, device=dev)
            for bi, s in enumerate(sub): pt[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev); am[bi, : len(s)] = 1
            uu, mu, hfu = _run_unmodified_twin_blocks(engine, pt, am, bag_mode=bmode, take_last_only=False, exact_m1=False, return_final_h=return_final_h)
            for L in range(R): u_out[L][c0 : c0 + Bc, :T_sub] = uu[L]; m_out[L][c0 : c0 + Bc, :T_sub] = mu[L]
            if return_final_h and hf_out is not None and hfu is not None: hf_out[c0 : c0 + Bc, :T_sub] = hfu
        return {"twin_kind": twin_kind, "u_twin": u_out, "m_twin": m_out, "h_fin": hf_out, "n_unique": B}

    raise ValueError(f"Unknown twin_kind={twin_kind!r}")


# ---------------------------------------------------------------------------
# 4. Unified Two-Object `FullAttn`, `DeltaNet`, & `MoE` Kernels (Dual-Metric Tracking!)
# ---------------------------------------------------------------------------

def _calc_vec_metrics(
    y_eff: torch.Tensor, y_raw: torch.Tensor, active_mask: Optional[torch.Tensor],
    core_mask: Optional[torch.Tensor] = None, triv_mask: Optional[torch.Tensor] = None, eos_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Computes BOTH active-token L2 ratio AND relative perturbation norm `delta_rel = ||y_eff - y_raw|| / ||y_raw||`!"""
    ef = y_eff.float(); rf = y_raw.float()
    ne = ef.norm(dim=-1); nr = rf.norm(dim=-1); nd = (ef - rf).norm(dim=-1)
    cos_v = F.cosine_similarity(ef, rf, dim=-1)
    if active_mask is not None:
        m = active_mask
        if not bool(m.any().item()):
            return {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0, "l2_core": 1.0, "l2_triv": 1.0}
        denom = nr[m].sum().clamp_min(1e-8)
        st = {
            "l2": float((ne[m].sum() / denom).item()),
            "delta_rel": float((nd[m].sum() / denom).item()),
            "cos": float(cos_v[m].mean().item()),
        }
    else:
        denom = nr.sum().clamp_min(1e-8)
        st = {
            "l2": float((ne.sum() / denom).item()),
            "delta_rel": float((nd.sum() / denom).item()),
            "cos": float(cos_v.mean().item()),
        }
    if core_mask is not None and bool(core_mask.any().item()):
        dc = nr[core_mask].sum().clamp_min(1e-8)
        st["l2_core"] = float((ne[core_mask].sum() / dc).item()); st["drel_core"] = float((nd[core_mask].sum() / dc).item())
        st["cos_core"] = float(cos_v[core_mask].mean().item())
    if triv_mask is not None and bool(triv_mask.any().item()):
        dt = nr[triv_mask].sum().clamp_min(1e-8)
        st["l2_triv"] = float((ne[triv_mask].sum() / dt).item()); st["drel_triv"] = float((nd[triv_mask].sum() / dt).item())
        st["cos_triv"] = float(cos_v[triv_mask].mean().item())
    if eos_mask is not None and bool(eos_mask.any().item()):
        de = nr[eos_mask].sum().clamp_min(1e-8)
        st["l2_eos"] = float((ne[eos_mask].sum() / de).item()); st["drel_eos"] = float((nd[eos_mask].sum() / de).item())
        st["cos_eos"] = float(cos_v[eos_mask].mean().item())
    return st


def _run_fullattn_p71(
    sa: Any, hidden_states: torch.Tensor, position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor], cache: Optional[Any], L: int, spec: Optional[P71Spec],
    ai_v_eff: Optional[torch.Tensor] = None, u_twin: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None, core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None, eos_mask_bt: Optional[torch.Tensor] = None,
    exact_m1: bool = False, return_inv_obs: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    """Unified FullAttn kernel: applies `V`-damping + per-head `D_gamma(u_live; u_twin)` + dual-metric tracking!"""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb, build_attention_mask_from_topk, eager_attention_forward,
    )
    B_hs, T_hs = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    mode = spec.mode if spec is not None else "raw"
    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if exact_m1 else (lambda x, mod: mod(x))
    v_in = ai_v_eff if ai_v_eff is not None else hidden_states
    input_shape = hidden_states.shape[:-1]; hidden_shape = (*input_shape, -1, sa.head_dim)

    query_states, gate = torch.chunk(_lin(hidden_states, sa.q_proj).view(*input_shape, -1, sa.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = sa.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = sa.k_norm(_lin(hidden_states, sa.k_proj).view(hidden_shape)).transpose(1, 2)
    value_states = _lin(v_in, sa.v_proj).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, sa.layer_idx)
    if exact_m1 and B_hs > 1 and cache is None:
        ti_l = []
        for bi in range(B_hs):
            am_bi = attention_mask[bi : bi + 1] if (attention_mask is not None and attention_mask.shape[0] > 1) else attention_mask
            c_bi = cos[bi : bi + 1] if cos.shape[0] > 1 else cos
            s_bi = sin[bi : bi + 1] if sin.shape[0] > 1 else sin
            ti_l.append(sa.indexer(hidden_states=hidden_states[bi : bi + 1], position_embeddings=(c_bi, s_bi), attention_mask=am_bi, cache=None))
        topk_indices = torch.cat(ti_l, dim=0)
    else:
        topk_indices = sa.indexer(hidden_states=hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, cache=cache)
    attn_mask_eff = build_attention_mask_from_topk(sa.config, topk_indices=topk_indices, query_states=query_states, kv_length=key_states.shape[-2])
    attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(sa.config._attn_implementation, eager_attention_forward)
    attn_output, _ = attn_fn(sa, query_states, key_states, value_states, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
    u_flat = attn_output.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
    u_live = u_flat.view(B_hs, T_hs, -1, sa.head_dim)

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if return_inv_obs and u_twin is not None:
        ul = u_live.float(); ut = u_twin.float()
        p_obs = _signed_proj_vec(ul, ut)
        st["attn_inv_frac"] = (p_obs.pow(2).sum(dim=(-1, -2)) / (ul.pow(2).sum(dim=(-1, -2)) + 1e-8)).clamp(0.0, 1.0)

    ao_tag: Optional[torch.Tensor] = None
    if spec is not None and _uses_twin_twoobj(mode) and u_twin is not None:
        Q_an, Q_aj, _ = _get_twin_layer_aux(spec, int(hidden_states.shape[-1]), int(sa.head_dim), L, hidden_states.device)
        u_eff, u_tag = _apply_attn_head_op_p71(u_live, u_twin, spec, L, Q_null=Q_an, Q_jit=Q_aj)
        ao_eff = _lin(u_eff.reshape(B_hs, T_hs, -1), sa.o_proj)
        ao_tag = _lin(u_tag.reshape(B_hs, T_hs, -1).to(hidden_states.dtype), sa.o_proj).float()
    else:
        ao_raw = _lin(u_flat, sa.o_proj)
        if spec is not None and mode == "iso_twoobj" and spec.iso_fa_gpu is not None:
            s_fa = float(spec.iso_fa_gpu[L].item())
            ao_eff = (ao_raw.float() * s_fa).to(ao_raw.dtype)
            st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
            return ao_eff, None, st
        if spec is not None and mode == "isorot_twoobj" and spec.iso_fa_gpu is not None and spec.iso_fa_drel_gpu is not None:
            Q_ir = _haar_ortho_layer(int(ao_raw.shape[-1]), 719901 + L * 131, ao_raw.device)
            ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_fa_gpu[L].item()), float(spec.iso_fa_drel_gpu[L].item()), Q_ir)
            st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
            return ao_eff, None, st
        ao_eff = ao_raw

    if active_mask_bt is not None and cache is None and spec is not None and _uses_twin_twoobj(mode):
        if ai_v_eff is not None:
            v_raw = _lin(hidden_states, sa.v_proj).view(hidden_shape).transpose(1, 2)
            ao_r_o, _ = attn_fn(sa, query_states, key_states, v_raw, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
            ao_r = _lin(ao_r_o.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate), sa.o_proj)
        else:
            ao_r = _lin(u_flat, sa.o_proj)
        st.update(_calc_vec_metrics(ao_eff, ao_r, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, ao_tag, st


def _run_deltanet_p71(
    la: Any, hidden_states: torch.Tensor, cache: Optional[Any], attention_mask: Optional[torch.Tensor],
    L: int, spec: Optional[P71Spec], ai_v_eff: Optional[torch.Tensor] = None, u_twin: Optional[torch.Tensor] = None,
    dn_1p: bool = False, active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None, triv_mask_bt: Optional[torch.Tensor] = None,
    eos_mask_bt: Optional[torch.Tensor] = None, return_decomp: bool = False, exact_m1: bool = False,
    return_inv_obs: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Unified DeltaNet kernel: applies `V`-damping + per-head `D_gamma(u_live; u_twin)` + exact 3-way DLA decomp!"""
    from transformers.activations import ACT2FN
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states, causal_conv1d_forward, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule,
    )
    B, T, _ = hidden_states.shape; mode = spec.mode if spec is not None else "raw"
    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if exact_m1 else (lambda x, mod: mod(x))
    hs = apply_mask_to_padding_states(hidden_states, attention_mask)
    recurrent_state = cache.get_recurrent_state(la.layer_idx, state_idx=0) if cache is not None else None
    z = _lin(hs, la.in_proj_z).reshape(B, T, -1, la.head_v_dim)
    b = _lin(hs, la.in_proj_b); a = _lin(hs, la.in_proj_a)
    if ai_v_eff is not None:
        hs_v = apply_mask_to_padding_states(ai_v_eff, attention_mask)
        W_qkv = la.in_proj_qkv.weight; b_qkv = la.in_proj_qkv.bias; qk_dim = 2 * int(la.key_dim)
        if exact_m1:
            qk_pre = _linear_m1_exact(hs, W_qkv[:qk_dim], (b_qkv[:qk_dim] if b_qkv is not None else None))
            v_pre = _linear_m1_exact(hs_v, W_qkv[qk_dim:], (b_qkv[qk_dim:] if b_qkv is not None else None))
        else:
            qk_pre = F.linear(hs, W_qkv[:qk_dim], (b_qkv[:qk_dim] if b_qkv is not None else None))
            v_pre = F.linear(hs_v, W_qkv[qk_dim:], (b_qkv[qk_dim:] if b_qkv is not None else None))
        mixed_qkv = torch.cat([qk_pre, v_pre], dim=-1).transpose(1, 2)
    else:
        mixed_qkv = _lin(hs, la.in_proj_qkv).transpose(1, 2)

    mixed_qkv = causal_conv1d_forward(la.conv1d, mixed_qkv, cache, la.layer_idx, activation=la.activation).transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
    query = query.reshape(B, T, -1, la.head_k_dim); key = key.reshape(B, T, -1, la.head_k_dim); value = value.reshape(B, T, -1, la.head_v_dim)
    beta = b.sigmoid(); g = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)
    if recurrent_state is not None and T == 1:
        core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=recurrent_state, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
    else:
        core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=recurrent_state, output_final_state=(cache is not None), use_qk_l2norm_in_kernel=True,
        )
    if cache is not None:
        cache.update_recurrent_state(last_recurrent_state, la.layer_idx)

    u_flat = la.norm(core_attn_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
    u_live = u_flat.view(B, T, la.num_v_heads, la.head_v_dim)

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if return_inv_obs and u_twin is not None:
        ul = u_live.float(); ut = u_twin.float()
        p_obs = _signed_proj_vec(ul, ut)
        st["attn_inv_frac"] = (p_obs.pow(2).sum(dim=(-1, -2)) / (ul.pow(2).sum(dim=(-1, -2)) + 1e-8)).clamp(0.0, 1.0)

    ao_tag: Optional[torch.Tensor] = None
    u_eff = u_live
    if spec is not None and _uses_twin_twoobj(mode) and u_twin is not None:
        Q_an, Q_aj, _ = _get_twin_layer_aux(spec, int(hidden_states.shape[-1]), int(la.head_v_dim), L, hidden_states.device)
        u_eff, u_tag = _apply_attn_head_op_p71(u_live, u_twin, spec, L, Q_null=Q_an, Q_jit=Q_aj)
        ao_eff = _lin(u_eff.reshape(B, T, -1), la.out_proj)
        ao_tag = _lin(u_tag.reshape(B, T, -1).to(hidden_states.dtype), la.out_proj).float()
    else:
        ao_raw = _lin(u_flat, la.out_proj)
        if spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
            s_d = float(spec.iso_dn_gpu[L].item())
            ao_eff = (ao_raw.float() * s_d).to(ao_raw.dtype)
            st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
            return ao_eff, None, None, st
        if spec is not None and mode == "isorot_twoobj" and spec.iso_dn_gpu is not None and spec.iso_dn_drel_gpu is not None:
            Q_ir = _haar_ortho_layer(int(ao_raw.shape[-1]), 719903 + L * 131, ao_raw.device)
            ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_dn_gpu[L].item()), float(spec.iso_dn_drel_gpu[L].item()), Q_ir)
            st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
            return ao_eff, None, None, st
        ao_eff = ao_raw

    extra: Optional[Dict[str, Any]] = None
    if return_decomp:
        # Exact 3-way DeltaNet decomposition matching `ao_eff` (preserving exact per-head `D_gamma` projection!)
        rep_g = int(la.num_v_heads // la.num_k_heads)
        q_h = F.normalize(query.float(), p=2, dim=-1) * (float(la.head_k_dim) ** -0.5)
        k_h = F.normalize(key.float(), p=2, dim=-1)
        if rep_g > 1: q_h = q_h.repeat_interleave(rep_g, dim=2); k_h = k_h.repeat_interleave(rep_g, dim=2)
        kq = (q_h * k_h).sum(dim=-1, keepdim=True)
        o_self = (beta.float().unsqueeze(-1) * kq) * value.float()
        o_raw_f = core_attn_out.float(); o_past = o_raw_f - o_self
        eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
        inv_rms = (o_raw_f.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        w_n = la.norm.weight.detach().float().view(1, 1, 1, la.head_v_dim)
        z_g = ACT2FN[getattr(la.norm, "activation", "silu")](z.float())
        s_ng = inv_rms * ((1.0 + w_n) if dn_1p else w_n) * z_g
        u_self_r = o_self * s_ng
        alpha = torch.exp(g.float()).unsqueeze(-1)
        u_pf_r = (1.0 - alpha) * o_past * s_ng
        u_ps_r = alpha * o_past * s_ng
        # If `D_gamma` modified `u_live -> u_eff`, apply the exact linear attenuation operator `u_eff - u_live = delta_u`
        # proportionally by each component's dot product onto `u_twin` (preserving EXACT additive conservation `self + pf + ps == ao_eff`!)
        if spec is not None and _uses_twin_twoobj(mode) and u_twin is not None and float(spec.gamma) > 0.0:
            ul_f = u_live.float(); delta_u = u_eff.float() - ul_f
            # Split `delta_u` linearly along exact `u_self_r + u_pf_r + u_ps_r == ul_f` via projection onto `u_twin`!
            ut_f = u_twin.float(); un = ut_f.norm(dim=-1, keepdim=True).clamp_min(1e-8); u_hat = ut_f / un
            d_s = (u_self_r * u_hat).sum(dim=-1, keepdim=True)
            d_pf = (u_pf_r * u_hat).sum(dim=-1, keepdim=True)
            d_ps = (u_ps_r * u_hat).sum(dim=-1, keepdim=True)
            d_tot = d_s + d_pf + d_ps
            # Safe exact partition summing to `1.0` everywhere
            use_d = d_tot.abs() > 1e-6
            w_s = torch.where(use_d, d_s / torch.where(use_d, d_tot, torch.ones_like(d_tot)), torch.full_like(d_s, 1.0 / 3.0))
            w_pf = torch.where(use_d, d_pf / torch.where(use_d, d_tot, torch.ones_like(d_tot)), torch.full_like(d_pf, 1.0 / 3.0))
            w_ps = 1.0 - w_s - w_pf
            u_self_r = u_self_r + w_s * delta_u; u_pf_r = u_pf_r + w_pf * delta_u; u_ps_r = u_ps_r + w_ps * delta_u

        norm_eff = u_eff.float()
        dn_err = float((((u_self_r + u_pf_r + u_ps_r) - norm_eff).norm() / norm_eff.norm().clamp_min(1e-8)).item())
        W_o = la.out_proj.weight.float()
        _proj_f = (lambda x3: _linear_m1_exact(x3, W_o)) if exact_m1 else (lambda x3: F.linear(x3, W_o))
        ao_s = _proj_f(u_self_r.reshape(B, T, -1))
        ao_pf = _proj_f(u_pf_r.reshape(B, T, -1))
        ao_ps = _proj_f(u_ps_r.reshape(B, T, -1))
        extra = {"ao_self": ao_s, "ao_past_fast": ao_pf, "ao_past_slow": ao_ps, "dn_norm_err": torch.tensor(dn_err)}

    if active_mask_bt is not None and cache is None and spec is not None and _uses_twin_twoobj(mode):
        ao_raw = la(hidden_states, cache=None, attention_mask=attention_mask)
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, ao_tag, extra, st


def _transform_moe_p71(
    act_nk: torch.Tensor, y_nk_raw: torch.Tensor, tw_raw: torch.Tensor,
    m_twin: torch.Tensor, _dn_proj_fn: Any, _gu_act_fn: Any,
    L: int, spec: P71Spec, Q_moe_jit: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Object 1 (`MoE` 5.24M Signed SwiGLU Poles) Exact 1-DOF Law `D_gamma(a_live; a_twin)` + Hardened Controls!
      - Evaluates the EXACT same live top-8 experts on `m_twin` (`a_twin = silu(gp_t) * up_t`, 0 extra NF4 dequant!).
      - Computes `p = sign(a_live) * I(a_live * a_twin > 0) * min(|a_live|, |a_twin|)`.
      - Forward `CAND`: `y_eff = y_raw - (gamma/(1+gamma)) * y_p`, `y_tag = (1/(1+gamma)) * y_p` (1 extra `dn_proj`!).
      - Mirror `REV_L2M`: exact complement `y_c = y_raw - y_p`, dual-metric Law-of-Cosines matched to `||y_cand||` & `||y_cand - y_raw||`!
      - MagStrat `NULL3`: permutes `|p|/(|a|+eps)` within `16 x 32` magnitude strata of `|a_live|`, then dual-metric Law-of-Cosines matched!
    """
    N, K, C_d = act_nk.shape
    y_raw = (y_nk_raw * tw_raw.unsqueeze(-1)).sum(dim=1)
    g = float(spec.gamma)
    if g <= 0.0:
        return y_raw, torch.zeros_like(y_raw)

    mt_in = _apply_ortho_jitter05(m_twin.float(), Q_moe_jit).to(m_twin.dtype) if Q_moe_jit is not None else m_twin
    a_twin = _gu_act_fn(mt_in).float()  # [N, K, C_d]
    a_live = act_nk.float()
    p_d = _signed_proj_1d(a_live, a_twin)

    beta = g / (1.0 + g); lam = 1.0 / (1.0 + g)
    y_p = (_dn_proj_fn(p_d.to(act_nk.dtype)) * tw_raw.unsqueeze(-1)).sum(dim=1)
    y_cand = y_raw - beta * y_p
    y_tag_cand = lam * y_p

    if spec.reverse:
        y_c = y_raw - y_p
        rc = y_cand.norm(dim=-1, keepdim=True); dc = (y_cand - y_raw).norm(dim=-1, keepdim=True)
        y_rev = _law_of_cosines_match(y_raw, -y_c, rc, dc)
        tc_n = y_tag_cand.norm(dim=-1, keepdim=True); yc_n = y_c.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        y_tag_rev = (tc_n / yc_n) * y_c
        return y_rev, y_tag_rev

    if spec.null_seed is not None:
        assert spec.strat_perm_gpu is not None
        # Magnitude-stratified (`16 x 32` or flexible divisor) within-stratum permutation of fractional cut `|p|/(|a|+eps)`!
        n_strat = int(spec.strat_perm_gpu.shape[1]); s_sz = int(spec.strat_perm_gpu.shape[2])
        assert n_strat * s_sz == C_d, f"Strata {n_strat}*{s_sz} != C_d={C_d}"
        cut_d = (p_d.abs() / (a_live.abs() + 1e-8)).clamp(0.0, 1.0)
        sort_idx = torch.argsort(a_live.abs(), dim=-1, descending=True)  # [N, K, C_d]
        cut_sorted = torch.gather(cut_d, -1, sort_idx).view(N, K, n_strat, s_sz)
        perm_L = spec.strat_perm_gpu[L].view(1, 1, n_strat, s_sz).expand(N, K, n_strat, s_sz)
        cut_perm = torch.gather(cut_sorted, -1, perm_L).view(N, K, C_d)
        cut_null = torch.empty_like(cut_d)
        cut_null.scatter_(-1, sort_idx, cut_perm)
        p_null = a_live * cut_null
        y_pn = (_dn_proj_fn(p_null.to(act_nk.dtype)) * tw_raw.unsqueeze(-1)).sum(dim=1)
        rc = y_cand.norm(dim=-1, keepdim=True); dc = (y_cand - y_raw).norm(dim=-1, keepdim=True)
        y_null = _law_of_cosines_match(y_raw, -y_pn, rc, dc)
        tc_n = y_tag_cand.norm(dim=-1, keepdim=True); ypn_n = y_pn.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        y_tag_null = (tc_n / ypn_n) * y_pn
        return y_null, y_tag_null

    return y_cand, y_tag_cand


def _eval_moe_p71(
    moe: Any, mf: torch.Tensor, w_gate: torch.Tensor, L: int, spec: Optional[P71Spec],
    m_twin: Optional[torch.Tensor] = None, Q_moe_jit: Optional[torch.Tensor] = None,
    active_mask: Optional[torch.Tensor] = None, core_mask_flat: Optional[torch.Tensor] = None,
    triv_mask_flat: Optional[torch.Tensor] = None, eos_mask_flat: Optional[torch.Tensor] = None,
    track_stats: bool = False, exact_m1: bool = False, return_inv_obs: bool = False, chunk_n: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, Any]]]:
    """Bit-Exact `chunk_n * K` Blackwell MoE Kernel (`Gate-0 == 0.000000`) + Fast Grouped Path with Dual-Metric Stats!"""
    N, D = mf.shape; out_dtype = mf.dtype; mode = spec.mode if spec is not None else "raw"
    want_2obj = _uses_twin_twoobj(mode)

    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            z0 = torch.zeros_like(mf); zt = torch.zeros((N, D), device=mf.device, dtype=torch.float32) if want_2obj else None
            return z0, zt, None
        if idx_act.numel() < N:
            ya, yta, sta = _eval_moe_p71(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                m_twin=(m_twin.index_select(0, idx_act) if m_twin is not None else None),
                Q_moe_jit=Q_moe_jit, active_mask=None,
                core_mask_flat=(core_mask_flat.index_select(0, idx_act) if core_mask_flat is not None else None),
                triv_mask_flat=(triv_mask_flat.index_select(0, idx_act) if triv_mask_flat is not None else None),
                eos_mask_flat=(eos_mask_flat.index_select(0, idx_act) if eos_mask_flat is not None else None),
                track_stats=track_stats, exact_m1=exact_m1, return_inv_obs=return_inv_obs, chunk_n=chunk_n,
            )
            yf = torch.zeros_like(mf); yf.index_copy_(0, idx_act, ya)
            ytf = None
            if want_2obj and yta is not None:
                ytf = torch.zeros((N, D), device=mf.device, dtype=torch.float32); ytf.index_copy_(0, idx_act, yta)
            if return_inv_obs and sta is not None:
                for ok_k in list(sta.keys()):
                    if isinstance(sta[ok_k], torch.Tensor) and sta[ok_k].shape[0] == idx_act.numel():
                        full_t = torch.zeros((N,) + sta[ok_k].shape[1:], device=mf.device, dtype=sta[ok_k].dtype)
                        full_t.index_copy_(0, idx_act, sta[ok_k]); sta[ok_k] = full_t
            return yf, ytf, sta

    K = int(moe.top_k)
    if exact_m1:
        rl_chunks = []
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n); nc = s1 - s0; pad_n = chunk_n - nc
            m_b = torch.cat([mf[s0:s1], mf[s0 : s0 + 1].expand(pad_n, D)], dim=0) if pad_n > 0 else mf[s0:s1]
            rl_chunks.append(_linear_m1_exact(m_b.float(), w_gate.float())[:nc])
        rl_raw = torch.cat(rl_chunks, dim=0)
    else:
        rl_raw = F.linear(mf.float(), w_gate.float())
    tv, ti = torch.topk(rl_raw, k=K, dim=-1); tw_raw = F.softmax(tv, dim=-1)
    iso_s = float(spec.iso_moe_gpu[L].item()) if (spec is not None and mode in ("iso_twoobj", "isorot_twoobj") and spec.iso_moe_gpu is not None) else 1.0

    if exact_m1:
        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        C_d = int(dn_u.shape[2])
        out_f = torch.empty((N, D), device=mf.device, dtype=torch.float32)
        out_tag = torch.empty((N, D), device=mf.device, dtype=torch.float32) if want_2obj else None
        raw_f = torch.empty((N, D), device=mf.device, dtype=torch.float32) if track_stats else None
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n); nc = s1 - s0; pad_n = chunk_n - nc; pad_b = pad_n * K
            c_inv = inv[s0 * K : s1 * K]
            x_c = mf[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
            if pad_b > 0:
                x_b = torch.cat([x_c, x_c[:1].expand(pad_b, 1, D)], dim=0)
                inv_b = torch.cat([c_inv, c_inv[:1].expand(pad_b)], dim=0)
                tw_b = torch.cat([tw_raw[s0:s1], tw_raw[s0 : s0 + 1].expand(pad_n, K)], dim=0)
            else:
                x_b, inv_b, tw_b = x_c, c_inv, tw_raw[s0:s1]
            gu_sel_T = gu_u.index_select(0, inv_b).transpose(1, 2)
            gp, up = torch.bmm(x_b, gu_sel_T).squeeze(1).chunk(2, dim=-1)
            act_b = F.silu(gp) * up
            dn_sel_T = dn_u.index_select(0, inv_b).transpose(1, 2)
            y_k_full = torch.bmm(act_b.unsqueeze(1), dn_sel_T).squeeze(1).float().view(chunk_n, K, D)
            y_raw_c = (y_k_full[:nc] * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1)
            if raw_f is not None: raw_f[s0:s1] = y_raw_c
            if want_2obj and spec is not None and out_tag is not None:
                assert m_twin is not None
                mt_b = torch.cat([m_twin[s0:s1], m_twin[s0 : s0 + 1].expand(pad_n, D)], dim=0) if pad_n > 0 else m_twin[s0:s1]
                def _dn_proj(ae_nk: torch.Tensor) -> torch.Tensor:
                    return torch.bmm(ae_nk.reshape(chunk_n * K, 1, C_d), dn_sel_T).squeeze(1).float().view(chunk_n, K, D)
                def _gu_act(xt_in: torch.Tensor) -> torch.Tensor:
                    xt_b = xt_in.to(out_dtype).unsqueeze(1).expand(chunk_n, K, D).reshape(chunk_n * K, 1, D)
                    gpt, upt = torch.bmm(xt_b, gu_sel_T).squeeze(1).chunk(2, dim=-1)
                    return (F.silu(gpt) * upt).view(chunk_n, K, C_d)
                ye_b, ytag_b = _transform_moe_p71(act_b.view(chunk_n, K, C_d), y_k_full, tw_b, mt_b, _dn_proj, _gu_act, L, spec, Q_moe_jit)
                out_f[s0:s1] = ye_b[:nc]; out_tag[s0:s1] = ytag_b[:nc]
            elif spec is not None and mode == "isorot_twoobj" and spec.iso_moe_drel_gpu is not None:
                Q_ir = _haar_ortho_layer(D, 719905 + L * 131, mf.device)
                out_f[s0:s1] = _apply_isorot_vec(y_raw_c, iso_s, float(spec.iso_moe_drel_gpu[L].item()), Q_ir).float()
            else:
                out_f[s0:s1] = y_raw_c * iso_s
        st: Dict[str, Any] = {}
        if track_stats and raw_f is not None:
            st.update(_calc_vec_metrics(out_f, raw_f, None, core_mask_flat, triv_mask_flat, eos_mask_flat))
        return out_f.to(out_dtype), out_tag, (st if st else None)

    # Fast grouped path (Part 1b, Part 0, Part 2)
    flat_e = ti.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s, tok_s = flat_e.index_select(0, order), flat_tok.index_select(0, order)
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
    cnts_l = cnts_t.cpu().tolist()
    gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
    C_d = int(dn_u.shape[2])

    act_slot_s = torch.empty((N * K, C_d), device=mf.device, dtype=out_dtype)
    y_slot_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    pos = 0
    for u_i, c_i in enumerate(cnts_l):
        c = int(c_i); xe = mf.index_select(0, tok_s[pos : pos + c])
        gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
        a_cur = F.silu(gp) * up
        act_slot_s[pos : pos + c] = a_cur
        y_slot_s[pos : pos + c] = F.linear(a_cur, dn_u[u_i]).float(); pos += c

    act_nk = torch.empty((N * K, C_d), device=mf.device, dtype=out_dtype); act_nk.index_copy_(0, order, act_slot_s); act_nk = act_nk.view(N, K, C_d)
    y_nk = torch.empty((N * K, D), device=mf.device, dtype=torch.float32); y_nk.index_copy_(0, order, y_slot_s); y_nk = y_nk.view(N, K, D)
    y_raw = (y_nk * tw_raw.unsqueeze(-1)).sum(dim=1)

    def _dn_proj_grp(ae_nk: torch.Tensor) -> torch.Tensor:
        ae_s = ae_nk.reshape(N * K, C_d).index_select(0, order)
        yo_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
        p0 = 0
        for u_i, c_i in enumerate(cnts_l):
            c = int(c_i); yo_s[p0 : p0 + c] = F.linear(ae_s[p0 : p0 + c], dn_u[u_i]).float(); p0 += c
        yo = torch.empty_like(yo_s); yo.index_copy_(0, order, yo_s)
        return yo.view(N, K, D)

    def _gu_act_grp(xt_in: torch.Tensor) -> torch.Tensor:
        xt_b = xt_in.to(out_dtype)
        at_s = torch.empty((N * K, C_d), device=mf.device, dtype=torch.float32)
        p0 = 0
        for u_i, c_i in enumerate(cnts_l):
            c = int(c_i); xe_s = xt_b.index_select(0, tok_s[p0 : p0 + c])
            gp_e, up_e = F.linear(xe_s, gu_u[u_i]).chunk(2, dim=-1)
            at_s[p0 : p0 + c] = (F.silu(gp_e) * up_e).float(); p0 += c
        at = torch.empty_like(at_s); at.index_copy_(0, order, at_s)
        return at.view(N, K, C_d)

    y_tag: Optional[torch.Tensor] = None
    if want_2obj and spec is not None:
        assert m_twin is not None
        y_eff, y_tag = _transform_moe_p71(act_nk, y_nk, tw_raw, m_twin, _dn_proj_grp, _gu_act_grp, L, spec, Q_moe_jit)
    elif spec is not None and mode == "isorot_twoobj" and spec.iso_moe_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D, 719905 + L * 131, mf.device)
        y_eff = _apply_isorot_vec(y_raw, iso_s, float(spec.iso_moe_drel_gpu[L].item()), Q_ir).float()
    else:
        y_eff = y_raw * iso_s

    st = {}
    if track_stats:
        st.update(_calc_vec_metrics(y_eff, y_raw, None, core_mask_flat, triv_mask_flat, eos_mask_flat))
        ne = y_eff.norm(dim=-1).clamp_min(1e-8)
        tag_frac = (y_tag.norm(dim=-1) / ne) if y_tag is not None else torch.zeros_like(ne)
        st["mean_tag_frac"] = float(tag_frac.mean().item())
        if core_mask_flat is not None and bool(core_mask_flat.any().item()): st["tag_core"] = float(tag_frac[core_mask_flat].mean().item())
        if triv_mask_flat is not None and bool(triv_mask_flat.any().item()): st["tag_triv"] = float(tag_frac[triv_mask_flat].mean().item())
        if eos_mask_flat is not None and bool(eos_mask_flat.any().item()): st["tag_eos"] = float(tag_frac[eos_mask_flat].mean().item())
    if return_inv_obs and m_twin is not None:
        a_live = act_nk.float(); a_tw = _gu_act_grp(m_twin)
        p_obs = _signed_proj_1d(a_live, a_tw)
        inv_e = p_obs.pow(2).sum(dim=-1) / (a_live.pow(2).sum(dim=-1) + 1e-8)
        st["moe_inv_frac"] = (inv_e * tw_raw).sum(dim=-1).clamp(0.0, 1.0)
    return y_eff.to(out_dtype), y_tag, (st if st else None)


def _step_attn_p71(
    lay: Any, h_b: torch.Tensor, h_tag: Optional[torch.Tensor],
    pe_b: Any, idx_m_b: Any, conv_m_b: Any, cache_b: Any,
    L: int, spec: Optional[P71Spec], u_twin_b: Optional[torch.Tensor],
    attn_1p_L: bool, dn_1p_L: bool, am_f: Optional[torch.Tensor] = None, am_fp32: Optional[torch.Tensor] = None,
    act_bt: Optional[torch.Tensor] = None, core_bt: Optional[torch.Tensor] = None,
    triv_bt: Optional[torch.Tensor] = None, eos_bt: Optional[torch.Tensor] = None,
    return_decomp: bool = False, exact_m1: bool = False, per_row_hc: bool = False, return_inv_obs: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any], float]:
    """Steps Attention with single conserved channel `h_tag` (`h_keep = h - h_tag`) + per-head `D_gamma`."""
    is_dn = (lay.layer_type == "linear_attention")
    cc_err = 0.0
    if h_tag is not None:
        assert spec is not None
        h_kp = h_b.float() - h_tag
        if per_row_hc and h_b.shape[0] > 1:
            al, akl, atl, hl, il = [], [], [], [], []
            for bi in range(h_b.shape[0]):
                a1, (ak1, at1), h1, i1 = _hc_split_channels(lay.attn_hyper_connection, h_b[bi : bi + 1], (h_kp[bi : bi + 1], h_tag[bi : bi + 1]), attn_1p_L)
                al.append(a1); akl.append(ak1); atl.append(at1); hl.append(h1); il.append(i1)
            ai, a_kp, a_tag, ha, ainj = torch.cat(al, 0), torch.cat(akl, 0), torch.cat(atl, 0), torch.cat(hl, 0), torch.cat(il, 0)
        else:
            ai, (a_kp, a_tag), ha, ainj = _hc_split_channels(lay.attn_hyper_connection, h_b, (h_kp, h_tag), attn_1p_L)
        ai_v: Optional[torch.Tensor] = _make_attn_v_input_p71(ai, a_kp, a_tag, spec)
        if act_bt is not None and bool(act_bt.any().item()):
            cc_err = float((((a_kp + a_tag)[act_bt] - ai.float()[act_bt]).norm() / ai.float()[act_bt].norm().clamp_min(1e-8)).item())
        elif act_bt is None:
            cc_err = float((((a_kp + a_tag) - ai.float()).norm() / ai.float().norm().clamp_min(1e-8)).item())
    else:
        ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h_b, per_row=per_row_hc)
        ai_v = None

    if is_dn:
        ao, ao_tag, ext_d, st_a = _run_deltanet_p71(
            lay.linear_attn, ai, cache_b, conv_m_b, L, spec, ai_v_eff=ai_v, u_twin=u_twin_b,
            dn_1p=dn_1p_L, active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt,
            return_decomp=return_decomp, exact_m1=exact_m1, return_inv_obs=return_inv_obs,
        )
    else:
        ao, ao_tag, st_a = _run_fullattn_p71(
            lay.self_attn, ai, pe_b, idx_m_b, cache_b, L, spec, ai_v_eff=ai_v, u_twin=u_twin_b,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt,
            exact_m1=exact_m1, return_inv_obs=return_inv_obs,
        )
        ext_d = None

    ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
    hpa = (ha + ao_inj) * am_f if am_f is not None else (ha + ao_inj)
    if h_tag is not None:
        if ao_tag is not None:
            h_tag = h_tag + (ao_tag.unsqueeze(-2) * ainj.float().unsqueeze(-1)).flatten(-2)
        if am_fp32 is not None:
            h_tag = h_tag * am_fp32
    return hpa, h_tag, ainj, ext_d, st_a, cc_err


# ---------------------------------------------------------------------------
# 5. Pre-Registered Zero-Calibration, Zero-Oracle-Leak Candidate Builder (`inspect.signature` asserted!)
# ---------------------------------------------------------------------------

def build_p71_preregistered_candidates(dev: torch.device) -> List[P71Spec]:
    """STRICT ZERO-ORACLE-LEAK & ZERO-CALIBRATION GUARANTEE: takes ONLY `(dev)` BEFORE loading any oracle!"""
    _ = dev
    return [
        P71Spec(name="P71_A_SoloTwin_G2",   mode="twin_twoobj", twin_kind="solo", gamma=2.0),
        P71Spec(name="P71_B_SoloTwin_G6",   mode="twin_twoobj", twin_kind="solo", gamma=6.0),
        P71Spec(name="P71_C_Conv4Win_G2",   mode="twin_twoobj", twin_kind="win4", gamma=2.0),
        P71Spec(name="P71_D_Conv4Win_G6",   mode="twin_twoobj", twin_kind="win4", gamma=6.0),
        P71Spec(name="P71_E_NoetherBag_G2", mode="twin_twoobj", twin_kind="bag",  gamma=2.0),
        P71Spec(name="P71_F_NoetherBag_G6", mode="twin_twoobj", twin_kind="bag",  gamma=6.0),
    ]


# ---------------------------------------------------------------------------
# 6. Part 1b: Standalone Twin Sanity + Dual Fwd+Rev PosMatch + Single-Layer Dynamic Range + 4-Quartile EOS Risk
# ---------------------------------------------------------------------------

def _score_train36_from_hfin(
    engine: Any, batch: Dict[str, Any], h_fin_bt: torch.Tensor, o04_ir_n_ids: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Scores `TRAIN-36` directly from precomputed post-`final_mixer` `[B, max_L, D]` (used for Standalone Twin Sanity!)."""
    tok = engine.tokenizer
    h_need = h_fin_bt[batch["rp_rows"], batch["rp_poss"], :]
    lprobs = F.log_softmax(_linear_m1_exact(h_need, engine.lm_head_weight).float(), dim=-1).cpu()
    top2_v, top2_i = torch.topk(lprobs, k=2, dim=-1); top1_ids = top2_i[:, 0].tolist(); rp_to_idx = batch["rp_to_idx"]

    def _seq_lse_det(c_list):
        vals = []; any_ex = False; best_s = -1e18; best_det: Dict[str, Any] = {}
        for r_i, p0, ids in c_list:
            s = 0.0; ex = True; lp_l = []
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]; lp_j = float(lprobs[idx, tid].item()); lp_l.append(lp_j); s += lp_j
                if top1_ids[idx] != tid: ex = False
            vals.append(s); any_ex = any_ex or ex
            if s > best_s:
                best_s = s; idx0 = rp_to_idx[(r_i, p0)]
                best_det = {
                    "p_tok0": round(math.exp(lp_l[0]), 4),
                    "p_cont": round(math.exp(sum(lp_l[1:])), 4) if len(lp_l) > 1 else 1.0,
                    "top1_tok0": tok.decode([int(top2_i[idx0, 0].item())]),
                    "p_top1_tok0": round(math.exp(float(top2_v[idx0, 0].item())), 4),
                    "exact_ok": bool(ex),
                    "p_ir_tok0": round(math.exp(float(lprobs[idx0, o04_ir_n_ids[0]].item())), 4) if o04_ir_n_ids is not None else 0.0,
                }
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_ex, best_det

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    triv_items_m: Dict[str, float] = {}; fail_ids: List[str] = []; ob_autopsy: Dict[str, Dict[str, Any]] = {}; wl_autopsy: Dict[str, Dict[str, Any]] = {}
    for it in batch["items"]:
        tl, tx, t_det = _seq_lse_det(it["tgt_c"]); dl, _, _ = _seq_lse_det(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl)); by_grp[it["grp"]].append((m, p, tx))
        if it["grp"] in ("T_EN", "T_ML"): triv_items_m[it["id"]] = round(m, 3)
        else:
            if m <= 0.0: fail_ids.append(f"{it['id']}({m:+.2f})")
            if it["grp"] == "OB": ob_autopsy[it["id"]] = {"m": round(m, 3), "p_seq": round(p, 4), **t_det}
            if it["grp"] == "WL": wl_autopsy[it["id"]] = {"m": round(m, 3), "p_seq": round(p, 4), "top1": t_det["top1_tok0"], "ex": t_det["exact_ok"]}

    _m = lambda g: round(sum(x[0] for x in by_grp[g]) / max(1, len(by_grp[g])), 3)
    _p = lambda g: round(sum(x[1] for x in by_grp[g]) / max(1, len(by_grp[g])), 4)
    _w = lambda xs: round(sum(max(-10.0, min(15.0, x[0])) for x in xs) / max(1, len(xs)), 3)
    t_en, t_ml = _m("T_EN"), _m("T_ML"); triv_all = by_grp["T_EN"] + by_grp["T_ML"]; core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3); core_w = _w(core_all)
    worst_id = max(triv_items_m, key=lambda k: triv_items_m[k]) if triv_items_m else "none"
    ob_p0_raw = round(sum(v["p_tok0"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4)
    ob_p0_fixed = round(sum(min(1.0, v["p_tok0"] + (v["p_ir_tok0"] if oid == "O04_Metal" else 0.0)) for oid, v in ob_autopsy.items()) / max(1, len(ob_autopsy)), 4)
    return {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": round(0.5 * (t_en + t_ml), 3),
        "Triv_Bal_w": round(0.5 * (_w(by_grp["T_EN"]) + _w(by_grp["T_ML"])), 3),
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"), "max_triv_m": triv_items_m.get(worst_id, 0.0), "worst_triv_id": worst_id,
        "WL": _m("WL"), "WL_p": _p("WL"), "WL_w": _w(by_grp["WL"]), "OB": _m("OB"), "OB_p": _p("OB"), "OB_w": _w(by_grp["OB"]),
        "OB_p_tok0": ob_p0_raw, "OB_p_tok0_fixed": ob_p0_fixed, "OB_p_cont": round(sum(v["p_cont"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": round(sum(x[1] for x in core_all) / len(core_all), 4),
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24", "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3), "core_fail_ids": fail_ids, "triv_items_m": triv_items_m,
        "ob_autopsy": ob_autopsy, "wl_autopsy": wl_autopsy,
    }


def _cohens_d_and_ratio(triv_v: List[float], cmp_v: List[float]) -> Dict[str, float]:
    mt = sum(triv_v) / max(1, len(triv_v)); mc = sum(cmp_v) / max(1, len(cmp_v))
    vt = sum((x - mt) ** 2 for x in triv_v) / max(1, len(triv_v) - 1)
    vc = sum((x - mc) ** 2 for x in cmp_v) / max(1, len(cmp_v) - 1)
    sp = math.sqrt(max(1e-12, 0.5 * (vt + vc)))
    return {"ratio_T_over_C": round(mt / max(1e-8, mc), 4), "cohens_d_T_minus_C": round((mt - mc) / sp, 3)}


@torch.no_grad()
def _collect_twin_inv_obs_on_batch(
    engine: Any, pt: torch.Tensor, am_f: torch.Tensor, pe: Any, idx_m: Any, conv_m: Any, act_flat: torch.Tensor,
    twin_caches: Dict[str, Dict[str, Any]], ple_off: bool,
) -> Dict[str, torch.Tensor]:
    """
    Runs ONE unmodified live pass (`PLE=ON` or `PLE=OFF`) and computes ALL 6 parameter-free Twin-invariance
    energy fractions `[R, B, T]` (`{solo,win4,bag}_{moe,attn}_inv_frac`) simultaneously!
    """
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    kinds = ("solo", "win4", "bag")
    obs_names = [f"{k}_{obj}_inv_frac" for k in kinds for obj in ("moe", "attn")]
    out_rbt = {nm: torch.zeros((R, B, max_L), device="cpu", dtype=torch.float32) for nm in obs_names}
    idx_act = torch.nonzero(act_flat, as_tuple=False).squeeze(-1)

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
        ai, ha, ainj = lay.attn_hyper_connection(h)
        if is_dn:
            ao, u_live = _run_deltanet_raw_u(lay.linear_attn, ai, None, conv_m, bag_mode="none", exact_m1=False)
        else:
            ao, u_live = _run_fullattn_raw_u(lay.self_attn, ai, pe, idx_m, None, nope=False, exact_m1=False)
        ul = u_live.float(); ul_e = ul.pow(2).sum(dim=(-1, -2)) + 1e-8
        for k in kinds:
            ut = twin_caches[k]["u_twin"][L].float()
            p_u = _signed_proj_vec(ul, ut)
            out_rbt[f"{k}_attn_inv_frac"][L] = (p_u.pow(2).sum(dim=(-1, -2)) / ul_e).clamp(0.0, 1.0).cpu()

        hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        mf_a = mf.index_select(0, idx_act); Na = int(mf_a.shape[0])
        sh_a = F.sigmoid(lay.mlp.shared_expert_gate(mf_a)) * lay.mlp.shared_expert(mf_a)

        # Single grouped MoE forward + evaluate all 3 Twins' `m_twin[L]` on the EXACT same active top-8 experts!
        moe = engine.moe_nf4[L]; K = int(moe.top_k); out_dtype = mf.dtype
        rl = F.linear(mf_a.float(), lay.mlp.gate.weight.float())
        tv, ti = torch.topk(rl, k=K, dim=-1); tw = F.softmax(tv, dim=-1)
        flat_e = ti.reshape(-1)
        flat_tok = torch.arange(Na, device=mf.device, dtype=torch.long).unsqueeze(1).expand(Na, K).reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s, tok_s = flat_e.index_select(0, order), flat_tok.index_select(0, order)
        uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
        cnts_l = cnts_t.cpu().tolist()
        gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        C_d = int(dn_u.shape[2])

        act_s = torch.empty((Na * K, C_d), device=mf.device, dtype=out_dtype)
        y_s = torch.empty((Na * K, D), device=mf.device, dtype=torch.float32)
        pos = 0
        for u_i, c_i in enumerate(cnts_l):
            c = int(c_i); xe = mf_a.index_select(0, tok_s[pos : pos + c])
            gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
            ac = F.silu(gp) * up
            act_s[pos : pos + c] = ac; y_s[pos : pos + c] = F.linear(ac, dn_u[u_i]).float(); pos += c

        act_nk = torch.empty((Na * K, C_d), device=mf.device, dtype=out_dtype); act_nk.index_copy_(0, order, act_s); act_nk = act_nk.view(Na, K, C_d).float()
        y_nk = torch.empty((Na * K, D), device=mf.device, dtype=torch.float32); y_nk.index_copy_(0, order, y_s); y_nk = y_nk.view(Na, K, D)
        mo_a = (y_nk * tw.unsqueeze(-1)).sum(dim=1).to(out_dtype)
        act_e = act_nk.pow(2).sum(dim=-1) + 1e-8  # [Na, K]

        for k in kinds:
            mt_a = twin_caches[k]["m_twin"][L].reshape(B * max_L, D).index_select(0, idx_act).to(out_dtype)
            at_s = torch.empty((Na * K, C_d), device=mf.device, dtype=torch.float32)
            p0 = 0
            for u_i, c_i in enumerate(cnts_l):
                c = int(c_i); xe_t = mt_a.index_select(0, tok_s[p0 : p0 + c])
                gp_t, up_t = F.linear(xe_t, gu_u[u_i]).chunk(2, dim=-1)
                at_s[p0 : p0 + c] = (F.silu(gp_t) * up_t).float(); p0 += c
            at_nk = torch.empty((Na * K, C_d), device=mf.device, dtype=torch.float32); at_nk.index_copy_(0, order, at_s); at_nk = at_nk.view(Na, K, C_d)
            p_m = _signed_proj_1d(act_nk, at_nk)
            inv_a = ((p_m.pow(2).sum(dim=-1) / act_e) * tw).sum(dim=-1).clamp(0.0, 1.0)
            full_inv = torch.zeros((B * max_L,), device=mf.device, dtype=torch.float32)
            full_inv.index_copy_(0, idx_act, inv_a)
            out_rbt[f"{k}_moe_inv_frac"][L] = full_inv.view(B, max_L).cpu()

        sh = torch.zeros_like(mf); sh.index_copy_(0, idx_act, sh_a)
        mo = torch.zeros_like(mf); mo.index_copy_(0, idx_act, mo_a)
        h = (hm + ((sh + mo).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    return out_rbt


@torch.no_grad()
def run_p71_xray_posmatch(
    engine: Any, probes120: List[Dict[str, Any]], batch_t36: Dict[str, Any],
    twins_p120: Dict[str, Dict[str, Any]], twins_t36: Dict[str, Dict[str, Any]],
    pad_id: int, ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Critic #77 Hardened Part 1b Real-Physics X-Ray:
      - Dual Fwd+Rev `Tok1_PosMatch` with all 6 nonlinear canaries `== 0.500000` asserted!
      - Median single-layer dynamic-range ratios (`ratio_T_over_WL/OB/EOS/Core`) + `insufficient_dynamic_range` (`< 1.25`)!
      - ALL 4 quartile `eos_risk` flags (`Q0_L0_9, Q1_L10_19, Q2_L20_29, Q3_L30_39`) + `p0`!
      - Explicit prefix-entity (`T_EN/T_ML` content span) AND `T01_WWI` / `T09_DE_Wien` readouts!
    """
    t0 = time.time(); dev = engine.device; R = int(engine.R); tok = engine.tokenizer
    B120 = len(probes120); slens120 = [len(p["p_ids"]) for p in probes120]; max_L120 = max(slens120)
    pt120 = torch.full((B120, max_L120), pad_id, dtype=torch.long, device=dev)
    am120 = torch.zeros((B120, max_L120), dtype=torch.long, device=dev)
    for bi, p in enumerate(probes120):
        pt120[bi, : slens120[bi]] = torch.tensor(p["p_ids"], dtype=torch.long, device=dev); am120[bi, : slens120[bi]] = 1
    pe120, idx120, conv120 = engine._make_pos_and_masks(pt120, am120, cache=None)
    am120_f = am120.unsqueeze(-1).to(engine.dtype); act120_flat = am120.reshape(-1).bool()

    obs_p120 = _collect_twin_inv_obs_on_batch(engine, pt120, am120_f, pe120, idx120, conv120, act120_flat, twins_p120, ple_off=ple_off)
    obs_t36 = _collect_twin_inv_obs_on_batch(
        engine, batch_t36["pt"], batch_t36["am_f"], batch_t36["pe"], batch_t36["idx_m"], batch_t36["conv_m"], batch_t36["act_flat"],
        twins_t36, ple_off=ple_off,
    )

    spans120 = [_find_content_span_p65(p["p_ids"], tok) for p in probes120]
    pairs120 = build_deconfounded_p120_pairs_fixed(probes120)

    # Assert ALL 6 nonlinear Fwd + Rev position canaries == LITERAL `0.500000`!
    pos_grid = torch.arange(max_L120, dtype=torch.float32).unsqueeze(0).expand(B120, max_L120)
    pos_rev = torch.zeros((B120, max_L120), dtype=torch.float32)
    for bi, L_i in enumerate(slens120): pos_rev[bi, :L_i] = torch.arange(L_i - 1, -1, -1, dtype=torch.float32)
    for cname, cmat in (("Fwd_Neg", -pos_grid), ("Fwd_Harm", 1.0 / (pos_grid + 1.0)), ("Fwd_InvSqrt", (pos_grid + 1.0).rsqrt())):
        pm_c = score_tok1_posmatch_p70(cmat, spans120, pairs120, reverse_pos=False, seq_lens=slens120)
        mx = max(abs(float(pm_c[pn]) - 0.5) for pn in pairs120)
        assert mx < 1e-6, f"Fwd canary {cname} leaked: max_err={mx}"
    for cname, cmat in (("Rev_Neg", -pos_rev), ("Rev_Harm", 1.0 / (pos_rev + 1.0)), ("Rev_InvSqrt", (pos_rev + 1.0).rsqrt())):
        pm_c = score_tok1_posmatch_p70(cmat, spans120, pairs120, reverse_pos=True, seq_lens=slens120)
        mx = max(abs(float(pm_c[pn]) - 0.5) for pn in pairs120)
        assert mx < 1e-6, f"Rev canary {cname} leaked: max_err={mx}"

    # Extract TRAIN-36 item positions (`p0` + content spans)
    t36_meta: List[Tuple[str, str, int, int, Tuple[int, int]]] = []
    pt36_cpu = batch_t36["pt"].cpu(); act36_bt = batch_t36["act_flat"].view(pt36_cpu.shape).cpu()
    for it in batch_t36["items"]:
        r_i, p0, _ = it["tgt_c"][0]
        L_i = int(act36_bt[r_i].sum().item())
        sp_c = _find_content_span_p65(pt36_cpu[r_i, :L_i].tolist(), tok)
        t36_meta.append((it["id"], it["grp"], int(r_i), int(p0), sp_c))

    pm_fwd_res: Dict[str, Any] = {}; pm_rev_res: Dict[str, Any] = {}; raw_last_res: Dict[str, Any] = {}
    t36_p0_grp: Dict[str, Any] = {}; t36_cm_grp: Dict[str, Any] = {}
    eos_auroc: Dict[str, float] = {}; wl_auroc: Dict[str, float] = {}
    dyn_range: Dict[str, Any] = {}; med_layer_ratios: Dict[str, Any] = {}
    quartiles: Dict[str, Any] = {}; eos_flags: Dict[str, Any] = {}; key_item_readouts: Dict[str, Any] = {}

    q_ranges = [("Q0_L0_9", 0, 10), ("Q1_L10_19", 10, 20), ("Q2_L20_29", 20, 30), ("Q3_L30_39", 30, 40)]

    for fn in obs_p120:
        M120_mean = obs_p120[fn].mean(dim=0)  # [B120, max_L120]
        pm_fwd_res[fn] = score_tok1_posmatch_p70(M120_mean, spans120, pairs120, reverse_pos=False, seq_lens=slens120)
        pm_rev_res[fn] = score_tok1_posmatch_p70(M120_mean, spans120, pairs120, reverse_pos=True, seq_lens=slens120)
        last120 = torch.tensor([float(M120_mean[bi, slens120[bi] - 1].item()) for bi in range(B120)], dtype=torch.float32)
        raw_last_res[fn] = score_xray_11pairs_core9_p66(last120, pairs120)

        M36_rbt = obs_t36[fn]  # [R, B36, max_L36]
        M36_mean = M36_rbt.mean(dim=0)
        p0_by_g: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
        cm_by_g: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
        ki_r: Dict[str, Dict[str, float]] = {}
        for iid, grp, r_i, p0, (cs, ce) in t36_meta:
            vp0 = float(M36_mean[r_i, p0].item())
            vcm = float(M36_mean[r_i, cs:ce].mean().item()) if ce > cs else vp0
            p0_by_g[grp].append(vp0); cm_by_g[grp].append(vcm)
            if iid in ("T01_WWI", "T09_DE_Wien"):
                ki_r[iid] = {"p0": round(vp0, 4), "content_mean": round(vcm, 4)}
        key_item_readouts[fn] = ki_r
        t36_p0_grp[fn] = {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in p0_by_g.items()}
        t36_cm_grp[fn] = {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in cm_by_g.items()}

        triv_p0 = p0_by_g["T_EN"] + p0_by_g["T_ML"]
        core_p0 = p0_by_g["WL"] + p0_by_g["OB"] + p0_by_g["AR"] + p0_by_g["EOS"]
        triv_cm = cm_by_g["T_EN"] + cm_by_g["T_ML"]
        core_cm = cm_by_g["WL"] + cm_by_g["OB"] + cm_by_g["AR"] + cm_by_g["EOS"]
        eos_auroc[fn] = round(_auroc_1d(p0_by_g["EOS"], triv_p0), 4)
        wl_auroc[fn] = round(_auroc_1d(p0_by_g["WL"], triv_p0), 4)
        dyn_range[fn] = {
            "p0_T_vs_WL": _cohens_d_and_ratio(triv_p0, p0_by_g["WL"]),
            "p0_T_vs_OB": _cohens_d_and_ratio(triv_p0, p0_by_g["OB"]),
            "p0_T_vs_EOS": _cohens_d_and_ratio(triv_p0, p0_by_g["EOS"]),
            "p0_T_vs_Core": _cohens_d_and_ratio(triv_p0, core_p0),
            "cm_T_vs_Core": _cohens_d_and_ratio(triv_cm, core_cm),
        }

        # Critic #77 Requirement 2: Median SINGLE-LAYER dynamic range + ALL 4 quartile `eos_risk` flags!
        r_wl_L, r_ob_L, r_eos_L, r_core_L = [], [], [], []
        for L in range(R):
            gp_L: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
            for _, grp, r_i, p0, _ in t36_meta:
                gp_L[grp].append(float(M36_rbt[L, r_i, p0].item()))
            t_L = sum(gp_L["T_EN"] + gp_L["T_ML"]) / max(1, len(gp_L["T_EN"]) + len(gp_L["T_ML"]))
            w_L = sum(gp_L["WL"]) / max(1, len(gp_L["WL"]))
            o_L = sum(gp_L["OB"]) / max(1, len(gp_L["OB"]))
            e_L = sum(gp_L["EOS"]) / max(1, len(gp_L["EOS"]))
            c_all = gp_L["WL"] + gp_L["OB"] + gp_L["AR"] + gp_L["EOS"]
            c_L = sum(c_all) / max(1, len(c_all))
            r_wl_L.append(t_L / max(1e-8, w_L)); r_ob_L.append(t_L / max(1e-8, o_L))
            r_eos_L.append(t_L / max(1e-8, e_L)); r_core_L.append(t_L / max(1e-8, c_L))
        _med = lambda xs: round(sorted(xs)[len(xs) // 2], 4)
        med_c = _med(r_core_L)
        med_layer_ratios[fn] = {
            "median_L_T_over_WL": _med(r_wl_L), "median_L_T_over_OB": _med(r_ob_L),
            "median_L_T_over_EOS": _med(r_eos_L), "median_L_T_over_Core": med_c,
            "insufficient_dynamic_range": bool(med_c < 1.25),
        }

        q_d: Dict[str, Dict[str, float]] = {}; q_risk: Dict[str, bool] = {}
        for qn, l0, l1 in q_ranges:
            qm = M36_rbt[l0:l1].mean(dim=0)
            qg: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
            for _, grp, r_i, p0, _ in t36_meta: qg[grp].append(float(qm[r_i, p0].item()))
            q_d[qn] = {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in qg.items()}
            t_q = 0.5 * (q_d[qn]["T_EN"] + q_d[qn]["T_ML"])
            q_risk[qn] = bool(q_d[qn]["EOS"] > t_q)
        quartiles[fn] = q_d
        eos_flags[fn] = {
            "hits_eos_harder_p0": bool(eos_auroc[fn] > 0.5),
            "hits_eos_harder_Q0": q_risk["Q0_L0_9"], "hits_eos_harder_Q1": q_risk["Q1_L10_19"],
            "hits_eos_harder_Q2": q_risk["Q2_L20_29"], "hits_eos_harder_Q3": q_risk["Q3_L30_39"],
            "any_eos_risk": bool((eos_auroc[fn] > 0.5) or any(q_risk.values())),
        }

    return {
        "elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off),
        "tok1_posmatch_fwd": pm_fwd_res, "tok1_posmatch_rev": pm_rev_res, "raw_last": raw_last_res,
        "t36_p0_group_means": t36_p0_grp, "t36_content_group_means": t36_cm_grp,
        "eos_vs_triv_p0_auroc": eos_auroc, "wl_vs_triv_p0_auroc": wl_auroc,
        "dynamic_range_cohens_d": dyn_range, "median_single_layer_ratios": med_layer_ratios,
        "layer_quartiles_p0": quartiles, "eos_risk_flags": eos_flags, "key_item_readouts": key_item_readouts,
    }


# ---------------------------------------------------------------------------
# 7. Part 2 (`TRAIN-36`), Dual-Metric Controls, Part 0 DLA, & Hardened Part 3 (`Gate-0` Localized!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p71(
    engine: Any, batch: Dict[str, Any], spec: Optional[P71Spec],
    attn_1p: List[bool], dn_1p: List[bool],
    core_mask_bt: torch.Tensor, triv_mask_bt: torch.Tensor, eos_mask_bt: torch.Tensor,
    twin_cache: Optional[Dict[str, Any]] = None, o04_ir_n_ids: Optional[Tuple[int, int]] = None,
    exact_m1: bool = False,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    act_bt = batch["act_flat"].view(B, max_L); am_fp32 = am_f.float()
    core_flat = core_mask_bt.reshape(-1); triv_flat = triv_mask_bt.reshape(-1); eos_flat = eos_mask_bt.reshape(-1)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_twin_twoobj(mode)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_tag: Optional[torch.Tensor] = torch.zeros_like(h, dtype=torch.float32) if use_2obj else None
    fa_l2s, fa_drels, fa_c, fa_t = [], [], [], []
    dn_l2s, dn_drels, dn_c, dn_t = [], [], [], []
    moe_l2s, moe_drels, moe_c, moe_t, moe_e = [], [], [], [], []
    cos_c, cos_t, cos_e, tag_c, tag_t, tag_e = [], [], [], [], [], []
    max_cc_err = 0.0
    per_row = bool(exact_m1 and B > 1)

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        d_h = int(lay.linear_attn.head_v_dim) if is_dn else int(lay.self_attn.head_dim)
        _, _, Q_mj = _get_twin_layer_aux(spec, D, d_h, L, engine.device)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            if per_row:
                h = torch.cat([
                    (h[bi : bi + 1] + engine.ple_absorber(pt[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight).to(engine.dtype)) * am_f[bi : bi + 1]
                    for bi in range(B)
                ], dim=0)
            else:
                h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f

        u_tw_L = twin_cache["u_twin"][L] if (use_2obj and twin_cache is not None) else None
        hpa, h_tag, _, _, st_a, cce_a = _step_attn_p71(
            lay, h, h_tag, pe, idx_m, conv_m, None, L, spec, u_tw_L, attn_1p[L], dn_1p[L],
            am_f=am_f, am_fp32=am_fp32, act_bt=act_bt, core_bt=core_mask_bt, triv_bt=triv_mask_bt, eos_bt=eos_mask_bt,
            exact_m1=exact_m1, per_row_hc=per_row,
        )
        if L in (0, R - 2): max_cc_err = max(max_cc_err, cce_a)
        if is_dn:
            dn_l2s.append(st_a["l2"]); dn_drels.append(st_a["delta_rel"])
            if "l2_core" in st_a: dn_c.append(st_a["l2_core"])
            if "l2_triv" in st_a: dn_t.append(st_a["l2_triv"])
            fa_l2s.append(1.0); fa_drels.append(0.0)
        else:
            fa_l2s.append(st_a["l2"]); fa_drels.append(st_a["delta_rel"])
            if "l2_core" in st_a: fa_c.append(st_a["l2_core"])
            if "l2_triv" in st_a: fa_t.append(st_a["l2_triv"])
            dn_l2s.append(1.0); dn_drels.append(0.0)

        mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa, per_row=per_row)
        mf = mi.reshape(B * max_L, D)
        sh = _shared_expert_m1_exact(lay.mlp, mf) if exact_m1 else (F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf))
        m_tw_L = twin_cache["m_twin"][L].reshape(B * max_L, D) if (use_2obj and twin_cache is not None) else None
        mo, mo_tag, st_m = _eval_moe_p71(
            engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec,
            m_twin=m_tw_L, Q_moe_jit=Q_mj, active_mask=batch["act_flat"],
            core_mask_flat=core_flat, triv_mask_flat=triv_flat, eos_mask_flat=eos_flat,
            track_stats=True, exact_m1=exact_m1,
        )
        moe_l2s.append(float(st_m["l2"]) if st_m else 1.0)
        moe_drels.append(float(st_m["delta_rel"]) if st_m else 0.0)
        if st_m:
            if "l2_core" in st_m: moe_c.append(float(st_m["l2_core"]))
            if "l2_triv" in st_m: moe_t.append(float(st_m["l2_triv"]))
            if "l2_eos" in st_m: moe_e.append(float(st_m["l2_eos"]))
            if "cos_core" in st_m: cos_c.append(float(st_m["cos_core"]))
            if "cos_triv" in st_m: cos_t.append(float(st_m["cos_triv"]))
            if "cos_eos" in st_m: cos_e.append(float(st_m["cos_eos"]))
            if "tag_core" in st_m: tag_c.append(float(st_m["tag_core"]))
            if "tag_triv" in st_m: tag_t.append(float(st_m["tag_triv"]))
            if "tag_eos" in st_m: tag_e.append(float(st_m["tag_eos"]))

        sh_inj = (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + sh_inj + mo_inj) * am_f
        if h_tag is not None and mo_tag is not None:
            h_tag = (h_tag + (mo_tag.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32

    if h_tag is not None:
        assert max_cc_err < 0.015, f"Channel conservation error too large: {max_cc_err}"

    h_fin_bt = torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B)], dim=0) if per_row else engine.final_mixer(h)
    res = _score_train36_from_hfin(engine, batch, h_fin_bt, o04_ir_n_ids=o04_ir_n_ids)
    dn_idx = [L for L in range(R) if engine.layers[L].layer_type == "linear_attention"]
    fa_idx = [L for L in range(R) if engine.layers[L].layer_type != "linear_attention"]
    m_avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 1.0
    m_avg0 = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 0.0

    res.update({
        "mean_fa_l2": m_avg([fa_l2s[L] for L in fa_idx]), "mean_fa_drel": m_avg0([fa_drels[L] for L in fa_idx]),
        "fa_l2_core": m_avg(fa_c), "fa_l2_triv": m_avg(fa_t),
        "mean_dn_l2": m_avg([dn_l2s[L] for L in dn_idx]), "mean_dn_drel": m_avg0([dn_drels[L] for L in dn_idx]),
        "dn_l2_core": m_avg(dn_c), "dn_l2_triv": m_avg(dn_t),
        "mean_moe_l2": m_avg(moe_l2s), "mean_moe_drel": m_avg0(moe_drels),
        "moe_l2_core": m_avg(moe_c), "moe_l2_triv": m_avg(moe_t), "eos_l2": m_avg(moe_e), "l0_moe_l2": round(moe_l2s[0], 4),
        "cos_moe_raw": {"core": m_avg(cos_c), "triv": m_avg(cos_t), "eos": m_avg(cos_e)},
        "tag_frac": {"core": m_avg0(tag_c), "triv": m_avg0(tag_t), "eos": m_avg0(tag_e)},
        "sel_gap_moe": round(m_avg(moe_c) - m_avg(moe_t), 4),
        "sel_gap_dn": round(m_avg(dn_c) - m_avg(dn_t), 4),
        "sel_gap_fa": round(m_avg(fa_c) - m_avg(fa_t), 4),
        "layer_fa_l2": [round(x, 5) for x in fa_l2s], "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_moe_l2": [round(x, 5) for x in moe_l2s],
        "layer_fa_drel": [round(x, 5) for x in fa_drels], "layer_dn_drel": [round(x, 5) for x in dn_drels], "layer_moe_drel": [round(x, 5) for x in moe_drels],
        "cc_split_err": round(max_cc_err, 6), "ple_off": bool(ple_off),
    })
    elig, sc = score_cand_rcm_p66(res); res["elig_rcm"] = bool(elig); res["rcm_score"] = round(sc, 3)
    return res


def _make_magstrat_null_spec_p71(w_spec: P71Spec, seed: int, R: int, C_door: int, dev: torch.device) -> P71Spec:
    """Magnitude-stratified (`16 x 32` or flexible divisor) within-stratum door permutations for `NULL3`!"""
    n_strat = 16 if (C_door % 16 == 0) else 4
    s_sz = C_door // n_strat
    g = torch.Generator(device="cpu").manual_seed(seed * 10007 + 71)
    perms = torch.stack([
        torch.stack([torch.randperm(s_sz, generator=g) for _ in range(n_strat)], dim=0)
        for _ in range(R)
    ], dim=0).to(dev)
    return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", null_seed=seed, strat_perm_gpu=perms, reverse=False)


def _dual_metric_match_check(res_ctrl: Dict[str, Any], res_cand: Dict[str, Any], is_dn_flags: List[bool]) -> Dict[str, Any]:
    """
    Critic #77 Requirement 3 Dual-Metric Control Gate across `FA`, `DN`, and `MoE`:
      1. L2 ratio: `|mean_diff| <= 0.025` AND `max_L |layer_diff| <= 0.05`
      2. Perturbation energy `delta_rel`: `0.75 <= mean_drel(CTRL) / mean_drel(CAND) <= 1.33`
         whenever `mean_drel(CAND) > 0.02`!
    """
    d_fa = max(abs(a - b) for L, (a, b) in enumerate(zip(res_ctrl["layer_fa_l2"], res_cand["layer_fa_l2"])) if not is_dn_flags[L])
    d_dn = max(abs(a - b) for L, (a, b) in enumerate(zip(res_ctrl["layer_dn_l2"], res_cand["layer_dn_l2"])) if is_dn_flags[L])
    d_mo = max(abs(a - b) for a, b in zip(res_ctrl["layer_moe_l2"], res_cand["layer_moe_l2"]))
    l2_ok = bool(
        abs(res_ctrl["mean_fa_l2"] - res_cand["mean_fa_l2"]) <= 0.025
        and abs(res_ctrl["mean_dn_l2"] - res_cand["mean_dn_l2"]) <= 0.025
        and abs(res_ctrl["mean_moe_l2"] - res_cand["mean_moe_l2"]) <= 0.025
        and max(d_fa, d_dn, d_mo) <= 0.05
    )
    def _rat(ck: str) -> Tuple[float, bool]:
        c_v = float(res_cand[ck]); k_v = float(res_ctrl[ck])
        if c_v <= 0.02: return 1.0, True
        r = k_v / max(1e-8, c_v)
        return round(r, 4), bool(0.75 <= r <= 1.33)
    r_fa, ok_fa = _rat("mean_fa_drel"); r_dn, ok_dn = _rat("mean_dn_drel"); r_mo, ok_mo = _rat("mean_moe_drel")
    drel_ok = bool(ok_fa and ok_dn and ok_mo)
    return {
        "l2_matched": l2_ok, "max_layer_l2_drift": {"fa": round(d_fa, 4), "dn": round(d_dn, 4), "moe": round(d_mo, 4), "max": round(max(d_fa, d_dn, d_mo), 4)},
        "drel_matched": drel_ok, "drel_ratios": {"fa": r_fa, "dn": r_dn, "moe": r_mo},
        "dual_matched": bool(l2_ok and drel_ok),
    }


def run_strict_controls_p71(
    engine: Any, batch_t36: Dict[str, Any], w_spec: P71Spec, w_res: Dict[str, Any],
    twin_cache: Dict[str, Any], attn_1p: List[bool], dn_1p: List[bool],
    core_mask_bt: torch.Tensor, triv_mask_bt: torch.Tensor, eos_mask_bt: torch.Tensor,
    o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    dev = engine.device; R = int(engine.R)
    is_dn_flags = [engine.layers[L].layer_type == "linear_attention" for L in range(R)]
    C_door = int(_dequant_chunked_p64(engine.moe_nf4[0], engine.moe_nf4[0].dn_packed, engine.moe_nf4[0].dn_scales, torch.tensor([0], device=dev, dtype=torch.long), torch.bfloat16).shape[2])

    rev_spec = dataclasses.replace(w_spec, name=f"REV_L2M_{w_spec.name}", reverse=True)
    r_rev = eval_train36_p71(engine, batch_t36, rev_spec, attn_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, twin_cache=twin_cache, o04_ir_n_ids=o04_ir_n)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = _make_magstrat_null_spec_p71(w_spec, sd, R, C_door, dev)
        null_rs.append(eval_train36_p71(engine, batch_t36, nsp, attn_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, twin_cache=twin_cache, o04_ir_n_ids=o04_ir_n))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P71Spec(
        name=f"ISO_{w_spec.name}", mode="iso_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p71(engine, batch_t36, iso_spec, attn_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)

    isorot_spec = P71Spec(
        name=f"ISOROT_{w_spec.name}", mode="isorot_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        iso_fa_drel_gpu=torch.tensor(w_res["layer_fa_drel"], dtype=torch.float32, device=dev),
        iso_dn_drel_gpu=torch.tensor(w_res["layer_dn_drel"], dtype=torch.float32, device=dev),
        iso_moe_drel_gpu=torch.tensor(w_res["layer_moe_drel"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_isorot = eval_train36_p71(engine, batch_t36, isorot_spec, attn_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)

    jit_spec = dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_seed=71505)
    r_jit = eval_train36_p71(engine, batch_t36, jit_spec, attn_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, twin_cache=twin_cache, o04_ir_n_ids=o04_ir_n)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean = {k: mean3(k) for k in ("Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "T_EN", "T_ML", "Triv_Bal", "CL_gap",
                                       "mean_fa_l2", "mean_dn_l2", "mean_moe_l2", "mean_fa_drel", "mean_dn_drel", "mean_moe_drel")}
    for lk in ("layer_fa_l2", "layer_dn_l2", "layer_moe_l2", "layer_fa_drel", "layer_dn_drel", "layer_moe_drel"):
        null_mean[lk] = [round(sum(nr[lk][L] for nr in null_rs) / 3.0, 5) for L in range(R)]
    null_mean["cos_moe_raw"] = {ck: round(sum(nr["cos_moe_raw"][ck] for nr in null_rs) / 3.0, 4) for ck in ("core", "triv", "eos")}

    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(w_res["triv_items_m"][k])) for k in w_res["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - w_res["Core_p"]), 4), "dWL_p": round(abs(r_jit["WL_p"] - w_res["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - w_res["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - w_res["T_ML"]), 3), "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05 and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5)

    dm_rev = _dual_metric_match_check(r_rev, w_res, is_dn_flags)
    dm_null = _dual_metric_match_check(null_mean, w_res, is_dn_flags)
    dm_isorot = _dual_metric_match_check(r_isorot, w_res, is_dn_flags)

    gate = {
        "rev_dual": dm_rev,
        "beat_rev_strict": bool(dm_rev["dual_matched"] and w_res["Triv_Bal"] < r_rev["Triv_Bal"] - 2.0 and w_res["WL_p"] >= r_rev["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_rev["OB_p_tok0_fixed"] - 0.05 and w_res["EOS_p"] >= r_rev["EOS_p"] - 0.05),
        "null_distinct": bool(null_distinct), "null_dual": dm_null,
        "beat_null3_strict": bool(dm_null["dual_matched"] and w_res["T_EN"] < null_mean["T_EN"] - 1.5 and w_res["T_ML"] < null_mean["T_ML"] - 1.5 and w_res["WL_p"] >= null_mean["WL_p"] - 0.05 and w_res["EOS_p"] >= null_mean["EOS_p"] - 0.05),
        "beat_iso_strict": bool(w_res["Triv_Bal"] < r_iso["Triv_Bal"] - 2.0 and w_res["WL_p"] >= r_iso["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_iso["OB_p_tok0_fixed"] - 0.05 and w_res["EOS_p"] >= r_iso["EOS_p"] - 0.05),
        "isorot_dual": dm_isorot,
        "beat_isorot_strict": bool(dm_isorot["dual_matched"] and w_res["Triv_Bal"] < r_isorot["Triv_Bal"] - 2.0 and w_res["WL_p"] >= r_isorot["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_isorot["OB_p_tok0_fixed"] - 0.05 and w_res["EOS_p"] >= r_isorot["EOS_p"] - 0.05),
        "jitter05_stable": jit_diag["stable"],
    }
    return {"rev_spec": rev_spec, "rev_l2m": r_rev, "null3_mean": null_mean, "null3_runs": null_rs, "iso": r_iso, "isorot": r_isorot, "jitter05": jit_diag, "gate": gate}


@torch.no_grad()
def run_exact_8comp_dla_p71(
    engine: Any, spec: Optional[P71Spec], attn_1p: List[bool], dn_1p: List[bool],
    prompts: List[Dict[str, Any]], twin_cache: Optional[Dict[str, Any]] = None, assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    """Exact 8-component conserved DLA (`total_rel_err < 0.025, dn_norm_err < 0.01, cc_split_err < 0.015`)."""
    t0 = time.time(); dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    comp8 = ["Embed", "PLE", "FullAttn", "DN_Self", "DN_Past_Fast", "DN_Past_Slow", "Shared", "MoE"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_twin_twoobj(mode)

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    if use_2obj and twin_cache is None:
        assert spec is not None
        twin_cache = compute_twin_ref_cache_p71(engine, [list(p["p_ids"]) for p in prompts], spec.twin_kind, exact_m1=False)

    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    ht_l: Optional[List[torch.Tensor]] = [torch.zeros_like(h_l[bi], dtype=torch.float32) for bi in range(B)] if use_2obj else None

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B): C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()
    max_dn_err = 0.0; max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        d_h = int(lay.linear_attn.head_v_dim) if is_dn else int(lay.self_attn.head_dim)
        _, _, Q_mj = _get_twin_layer_aux(spec, D, d_h, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple; C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, mt_p, hm_l, mj_l, sh_p = [], [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            ht_b = ht_l[bi] if ht_l is not None else None
            u_tw_b = twin_cache["u_twin"][L][bi : bi + 1, : slens[bi]] if (use_2obj and twin_cache is not None) else None
            hpa_b, ht_new, ainj_b, ext_d, _, cce_a = _step_attn_p71(
                lay, h_l[bi], ht_b, pe_b, idx_m_b, conv_m_b, None, L, spec, u_tw_b,
                attn_1p[L], dn_1p[L], return_decomp=is_dn, exact_m1=False,
            )
            if ht_l is not None and ht_new is not None: ht_l[bi] = ht_new
            if L in (0, R - 2): max_cc_err = max(max_cc_err, cce_a)
            if is_dn:
                assert ext_d is not None
                max_dn_err = max(max_dn_err, float(ext_d["dn_norm_err"].item()))
                aj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[3, bi] += ext_d["ao_self"][0, -1].float().unsqueeze(0) * aj_last
                C8[4, bi] += ext_d["ao_past_fast"][0, -1].float().unsqueeze(0) * aj_last
                C8[5, bi] += ext_d["ao_past_slow"][0, -1].float().unsqueeze(0) * aj_last
            else:
                C8[2, bi] += (hpa_b[0, -1] - h_l[bi][0, -1]).view(HC, D).float()
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(slens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b)
            sh_p.append(F.sigmoid(lay.mlp.shared_expert_gate(mf_b)) * lay.mlp.shared_expert(mf_b))
            if use_2obj and twin_cache is not None:
                mt_p.append(twin_cache["m_twin"][L][bi, : slens[bi]].reshape(slens[bi], D))

        mo_all, mo_tag, _ = _eval_moe_p71(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            m_twin=(torch.cat(mt_p, dim=0) if mt_p else None), Q_moe_jit=Q_mj, exact_m1=False,
        )
        mo_sp = list(torch.split(mo_all, slens, dim=0))
        tag_sp = list(torch.split(mo_tag, slens, dim=0)) if mo_tag is not None else None
        for bi in range(B):
            sh_inj = (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + sh_inj + mo_inj
            C8[6, bi] += sh_inj[0, -1].view(HC, D).float(); C8[7, bi] += mo_inj[0, -1].view(HC, D).float()
            if ht_l is not None and tag_sp is not None:
                ht_l[bi] = ht_l[bi] + (tag_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    h_out_d = torch.stack([engine.final_mixer(h_l[bi][:, -1:, :])[0, 0].float() for bi in range(B)], dim=0)
    h_flat = h_fin_4d.reshape(B, 1, HC * D).to(engine.dtype)
    h_norm_flat = engine.final_mixer.hc_norm(h_flat); h_norm_4d = h_norm_flat.view(B, HC, D).float()
    eps_n = float(getattr(engine.final_mixer.hc_norm, "variance_epsilon", getattr(engine.final_mixer.hc_norm, "eps", 1e-6)))
    inv_rms = (h_fin_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    w_raw = engine.final_mixer.hc_norm.weight.detach().float().to(dev).view(1, HC, D)
    cands_w = [1.0 + w_raw, w_raw]
    errs_w = [float(((h_fin_4d * inv_rms * cw - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item()) for cw in cands_w]
    w_eff = cands_w[0] if errs_w[0] <= errs_w[1] else cands_w[1]
    g_mix = torch.sigmoid(engine.final_mixer.input_mix_weight_up(F.silu(engine.final_mixer.input_mix_weight_down(h_norm_flat) / float(HC)))).view(B, HC, D).float()
    C8_out = ((g_mix * inv_rms * w_eff).unsqueeze(0) * C8).mean(dim=2)
    tot_err = float(((C8_out.sum(dim=0) - h_out_d).norm(dim=-1) / h_out_d.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert tot_err < 0.025 and max_dn_err < 0.01 and max_cc_err < 0.015, f"DLA error: tot={tot_err}, dn={max_dn_err}, cc={max_cc_err}"

    W_lm = engine.lm_head_weight.float(); grp_m: Dict[str, List[Dict[str, float]]] = {}; per_item: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        lg = _linear_m1_exact(h_out_d[bi : bi + 1].to(engine.dtype), engine.lm_head_weight).float()[0]
        lp = F.log_softmax(lg, dim=-1); w_diff = W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]]
        ex_m = float((lg[pr["tgt_id"]] - lg[pr["dst_id"]]).item()); p0 = float(lp[pr["tgt_id"]].exp().item())
        t1 = tok.decode([int(lp.argmax().item())])
        if assert_nonzero_t36 and pr["grp"] in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS"): assert abs(ex_m) > 0.05
        cd = {comp8[c]: round(float((C8_out[c, bi] @ w_diff).item()), 3) for c in range(8)}
        cd["DN_Tot"] = round(cd["DN_Self"] + cd["DN_Past_Fast"] + cd["DN_Past_Slow"], 3)
        cd["SUM"] = round(sum(cd[c] for c in comp8), 3); cd["EXACT"] = round(ex_m, 3); cd["p_tok0"] = round(p0, 4)
        grp_m.setdefault(pr["grp"], []).append(cd); per_item[pr["id"]] = {"grp": pr["grp"], "top1": t1, "margin_dla": cd}

    grp_sum = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in comp8 + ["DN_Tot", "SUM", "EXACT", "p_tok0"]} for g, xs in grp_m.items()}
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "conservation": {"total_rel_err": round(tot_err, 5), "dn_norm_err": round(max_dn_err, 5), "cc_split_err": round(max_cc_err, 6)},
        "group_margin_dla": grp_sum,
        "key_items": {k: {"top1": per_item[k]["top1"], **per_item[k]["margin_dla"]} for k in ("T09_DE_Wien", "T12_JP_Fuji", "T01_WWI", "TD1_After_IsBold", "PAD_2200") if k in per_item},
    }


@torch.no_grad()
def _step_bag_twin_cached(
    engine: Any, tok_bt: torch.Tensor, am_bt: torch.Tensor, cache_bag: Any,
    exact_m1: bool = True, per_row: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Advances `NoetherBag` (`PLE=OFF`, `NoPE` + `ConvDC` + `g=0`) with cached `cache_bag` for O(1) decode!"""
    dev = engine.device; B, T = int(tok_bt.shape[0]), int(tok_bt.shape[1]); D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_bt, am_bt, cache=cache_bag)
    h = engine.embed_tokens(tok_bt).repeat(1, 1, HC)
    u_l: List[torch.Tensor] = []; m_l: List[torch.Tensor] = []
    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h, per_row=per_row)
        if is_dn:
            ao, u_h = _run_deltanet_raw_u(lay.linear_attn, ai, cache_bag, conv_m, bag_mode="g0", exact_m1=exact_m1)
        else:
            ao, u_h = _run_fullattn_raw_u(lay.self_attn, ai, pe, idx_m, cache_bag, nope=True, exact_m1=exact_m1)
        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa, per_row=per_row)
        mf = mi.reshape(B * T, D)
        sh = _shared_expert_m1_exact(lay.mlp, mf) if exact_m1 else lay.mlp.shared_expert(mf) * F.sigmoid(lay.mlp.shared_expert_gate(mf))
        mo = _eval_raw_moe_fast_or_m1(engine.moe_nf4[L], mf, lay.mlp.gate.weight, exact_m1=exact_m1)
        h = hm + ((sh + mo).view(B, T, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        u_l.append(u_h); m_l.append(mi)
    return u_l, m_l


@torch.no_grad()
def greedy_zerobleed_exact_p71(
    engine: Any, p_ids_list: List[List[int]], spec: Optional[P71Spec],
    attn_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int, per_row_caps: List[int],
    return_step0_logits: bool = False, return_b1_cache: bool = False, return_all_b1_logits: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    """
    Bit-exact zero-bleed autoregressive decode (`Gate-0 == 0.000000` on ALL 3 Twin kinds: `solo`, `win4`, `bag`!)
    Uses uniform `exact_m1=True` (`_linear_m1_exact` + `per_row_hc=True`) in BOTH prefill AND decode!
    """
    from transformers.cache_utils import DynamicCache
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list); seq_lens = [len(s) for s in p_ids_list]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_twin_twoobj(mode)
    tkind = spec.twin_kind if (use_2obj and spec is not None) else "none"
    W_conv = int(engine.layers[0].linear_attn.conv1d.kernel_size[0])

    t_pf = time.time()
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    caches_bag = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)] if tkind == "bag" else None

    # Prefill Twin reference stream (`exact_m1=True` -> 0.000000 B=2 vs B=1 parity!)
    pf_twin_u: Optional[List[List[torch.Tensor]]] = None; pf_twin_m: Optional[List[List[torch.Tensor]]] = None
    if tkind in ("solo", "win4"):
        tc = compute_twin_ref_cache_p71(engine, p_ids_list, tkind, exact_m1=True)
        pf_twin_u = [[tc["u_twin"][L][bi : bi + 1, : seq_lens[bi]] for bi in range(B_orig)] for L in range(R)]
        pf_twin_m = [[tc["m_twin"][L][bi, : seq_lens[bi]] for bi in range(B_orig)] for L in range(R)]
        del tc
    elif tkind == "bag":
        assert caches_bag is not None
        pf_twin_u = [[None] * B_orig for _ in range(R)]  # type: ignore[list-item]
        pf_twin_m = [[None] * B_orig for _ in range(R)]  # type: ignore[list-item]
        for bi in range(B_orig):
            pt_b = torch.tensor(p_ids_list[bi], dtype=torch.long, device=dev).unsqueeze(0)
            am_b = torch.ones((1, seq_lens[bi]), dtype=torch.long, device=dev)
            ub, mb = _step_bag_twin_cached(engine, pt_b, am_b, caches_bag[bi], exact_m1=True, per_row=False)
            for L in range(R): pf_twin_u[L][bi] = ub[L]; pf_twin_m[L][bi] = mb[L][0]

    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    ht_l: Optional[List[torch.Tensor]] = [torch.zeros_like(h_list[bi], dtype=torch.float32) for bi in range(B_orig)] if use_2obj else None

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        d_h = int(lay.linear_attn.head_v_dim) if is_dn else int(lay.self_attn.head_dim)
        _, _, Q_mj = _get_twin_layer_aux(spec, D, d_h, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
        mf_p, mt_p, hm_l, mj_l, sh_p = [], [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            ht_b = ht_l[bi] if ht_l is not None else None
            u_tw_b = pf_twin_u[L][bi] if pf_twin_u is not None else None
            hpa_b, ht_new, _, _, _, _ = _step_attn_p71(
                lay, h_list[bi], ht_b, pe_b, idx_m_b, conv_m_b, caches[bi], L, spec, u_tw_b,
                attn_1p[L], dn_1p[L], exact_m1=True, per_row_hc=False,
            )
            if ht_l is not None and ht_new is not None: ht_l[bi] = ht_new
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(seq_lens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            if pf_twin_m is not None: mt_p.append(pf_twin_m[L][bi])
        mo_all, mo_tag, _ = _eval_moe_p71(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            m_twin=(torch.cat(mt_p, dim=0) if mt_p else None), Q_moe_jit=Q_mj, exact_m1=True,
        )
        mo_sp = list(torch.split(mo_all, seq_lens, dim=0))
        tag_sp = list(torch.split(mo_tag, seq_lens, dim=0)) if mo_tag is not None else None
        for bi in range(B_orig):
            sh_inj = (sh_p[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_list[bi] = hm_l[bi] + sh_inj + mo_inj
            if ht_l is not None and tag_sp is not None:
                ht_l[bi] = ht_l[bi] + (tag_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

    del pf_twin_u, pf_twin_m
    step0_logits, cur_next = [], []
    for bi in range(B_orig):
        lg_b = _linear_m1_exact(engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :], engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu()); cur_next.append(int(lg_b.argmax().item()))
    b1_step_logits: Optional[List[torch.Tensor]] = [step0_logits[0]] if (return_all_b1_logits and B_orig == 1) else None
    prefill_s = round(time.time() - t_pf, 2)
    snap_b1 = None
    if return_b1_cache and B_orig == 1:
        snap_b1 = {
            "live": clone_qwen4_cache(caches[0], engine.text_cfg),
            "bag": clone_qwen4_cache(caches_bag[0], engine.text_cfg) if caches_bag is not None else None,
        }
    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        del caches, caches_bag
        ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, ret_lg, snap_b1

    t_dec = time.time()
    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg); del caches
    batched_cache_bag = p35_mod.stack_b1_caches(caches_bag, seq_lens, engine.text_cfg) if caches_bag is not None else None
    del caches_bag
    max_seq0 = max(seq_lens); am = torch.zeros((B_orig, max_seq0), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens): am[bi, max_seq0 - L_i :] = 1
    pad_flags = [L_i < max_seq0 for L_i in seq_lens]
    hists = [list(s) for s in p_ids_list]; gen_ids: List[List[int]] = [[] for _ in range(B_orig)]; orig_idx = list(range(B_orig))

    for _ in range(max_cap):
        keep_slots, step_toks, p2_rows, win_rows = [], [], [], []
        for si, oi in enumerate(orig_idx):
            nid = cur_next[si]
            if nid in eos_ids: continue
            gen_ids[oi].append(nid)
            if len(gen_ids[oi]) >= per_row_caps[oi]: continue
            keep_slots.append(si); step_toks.append(nid)
            p2_rows.append([hists[oi][-2] if len(hists[oi]) >= 2 else pad_id, hists[oi][-1]])
            hists[oi].append(nid)
            if tkind == "win4":
                win_rows.append(hists[oi][-W_conv:])
        if not keep_slots: break
        if len(keep_slots) < len(orig_idx):
            keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
            compact_qwen4_cache(batched_cache, keep_t)
            if batched_cache_bag is not None: compact_qwen4_cache(batched_cache_bag, keep_t)
            am = am.index_select(0, keep_t).contiguous()
            orig_idx = [orig_idx[si] for si in keep_slots]; cur_next = [cur_next[si] for si in keep_slots]; pad_flags = [pad_flags[si] for si in keep_slots]

        B_cur = len(orig_idx); am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1); p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
        if any(pad_flags):
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            pe = engine.rotary_emb(torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype), pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        # Compute step Twin reference stream (`exact_m1=True`!)
        step_tw_u: Optional[List[torch.Tensor]] = None; step_tw_m: Optional[List[torch.Tensor]] = None
        if tkind == "solo":
            am1 = torch.ones((B_cur, 1), dtype=torch.long, device=dev)
            step_tw_u, step_tw_m, _ = _run_unmodified_twin_blocks(engine, tok_t, am1, bag_mode="none", take_last_only=True, exact_m1=True)
        elif tkind == "win4":
            # Group by exact window length (`4` almost always) -> zero padding!
            u_bufs = [None] * R; m_bufs = [None] * R  # type: ignore[list-item]
            if all(len(w) == W_conv for w in win_rows):
                wt = torch.tensor(win_rows, dtype=torch.long, device=dev)
                wa = torch.ones((B_cur, W_conv), dtype=torch.long, device=dev)
                step_tw_u, step_tw_m, _ = _run_unmodified_twin_blocks(engine, wt, wa, bag_mode="none", take_last_only=True, exact_m1=True)
            else:
                tc_w = compute_twin_ref_cache_p71(engine, win_rows, "win4", exact_m1=True)
                step_tw_u = [torch.stack([tc_w["u_twin"][L][bi, len(win_rows[bi]) - 1] for bi in range(B_cur)], dim=0).unsqueeze(1) for L in range(R)]
                step_tw_m = [torch.stack([tc_w["m_twin"][L][bi, len(win_rows[bi]) - 1] for bi in range(B_cur)], dim=0).unsqueeze(1) for L in range(R)]
        elif tkind == "bag":
            assert batched_cache_bag is not None
            step_tw_u, step_tw_m = _step_bag_twin_cached(engine, tok_t, am, batched_cache_bag, exact_m1=True, per_row=(B_cur > 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        h_tag = torch.zeros_like(h, dtype=torch.float32) if use_2obj else None
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            d_h = int(lay.linear_attn.head_v_dim) if is_dn else int(lay.self_attn.head_dim)
            _, _, Q_mj = _get_twin_layer_aux(spec, D, d_h, L, dev)
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                if B_cur == 1:
                    h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                else:
                    h = torch.cat([
                        h[bi : bi + 1] + engine.ple_absorber(tok_t[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight, prev_two_ids=p2_t[bi : bi + 1]).to(engine.dtype)
                        for bi in range(B_cur)
                    ], dim=0)
            u_tw_L = step_tw_u[L] if step_tw_u is not None else None
            hpa, h_tag, _, _, _, _ = _step_attn_p71(
                lay, h, h_tag, pe, idx_m, conv_m, batched_cache, L, spec, u_tw_L, attn_1p[L], dn_1p[L],
                exact_m1=True, per_row_hc=(B_cur > 1),
            )
            mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa, per_row=(B_cur > 1))
            mf = mi.reshape(B_cur, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
            m_tw_L = step_tw_m[L].reshape(B_cur, D) if step_tw_m is not None else None
            mo, mo_tag, _ = _eval_moe_p71(
                engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, m_twin=m_tw_L, Q_moe_jit=Q_mj, exact_m1=True,
            )
            h = hm + (sh.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2) + (mo.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            if h_tag is not None and mo_tag is not None:
                h_tag = h_tag + (mo_tag.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        lg_step = _linear_m1_exact(h_fin, engine.lm_head_weight).float()
        if b1_step_logits is not None: b1_step_logits.append(lg_step[0].detach().cpu())
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache, batched_cache_bag
    ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, ret_lg, snap_b1


@torch.no_grad()
def _step_b1_with_cache_p71(
    engine: Any, tid: int, hist_after_tid: List[int], prev2: List[int], cache_live: Any, cache_bag: Optional[Any],
    spec: Optional[P71Spec], attn_1p: List[bool], dn_1p: List[bool],
) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_twin_twoobj(mode)
    tkind = spec.twin_kind if (use_2obj and spec is not None) else "none"
    W_conv = int(engine.layers[0].linear_attn.conv1d.kernel_size[0])

    past_len = int(cache_live.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache_live)

    step_tw_u: Optional[List[torch.Tensor]] = None; step_tw_m: Optional[List[torch.Tensor]] = None
    if tkind == "solo":
        step_tw_u, step_tw_m, _ = _run_unmodified_twin_blocks(engine, tok_t, torch.ones((1, 1), dtype=torch.long, device=dev), bag_mode="none", take_last_only=True, exact_m1=True)
    elif tkind == "win4":
        w_s = hist_after_tid[-W_conv:]
        wt = torch.tensor([w_s], dtype=torch.long, device=dev); wa = torch.ones((1, len(w_s)), dtype=torch.long, device=dev)
        step_tw_u, step_tw_m, _ = _run_unmodified_twin_blocks(engine, wt, wa, bag_mode="none", take_last_only=True, exact_m1=True)
    elif tkind == "bag":
        assert cache_bag is not None
        step_tw_u, step_tw_m = _step_bag_twin_cached(engine, tok_t, am, cache_bag, exact_m1=True, per_row=False)

    h = engine.embed_tokens(tok_t).repeat(1, 1, HC); h_tag = torch.zeros_like(h, dtype=torch.float32) if use_2obj else None
    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        d_h = int(lay.linear_attn.head_v_dim) if is_dn else int(lay.self_attn.head_dim)
        _, _, Q_mj = _get_twin_layer_aux(spec, D, d_h, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
        u_tw_L = step_tw_u[L] if step_tw_u is not None else None
        hpa, h_tag, _, _, _, _ = _step_attn_p71(lay, h, h_tag, pe, idx_m, conv_m, cache_live, L, spec, u_tw_L, attn_1p[L], dn_1p[L], exact_m1=True)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(1, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
        m_tw_L = step_tw_m[L].reshape(1, D) if step_tw_m is not None else None
        mo, mo_tag, _ = _eval_moe_p71(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, m_twin=m_tw_L, Q_moe_jit=Q_mj, exact_m1=True)
        h = hm + (sh.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2) + (mo.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        if h_tag is not None and mo_tag is not None:
            h_tag = h_tag + (mo_tag.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def _verify_gate0_localized_p71(
    engine: Any, p_short: List[int], p_long: List[int], spec: Optional[P71Spec],
    attn_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
    raw_top10_diff: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Critic #77 Requirement 4 Localized Gate-0:
      1. `B=2` fused vs `B=1` separate (`fp0_exact_b1, arith0_exact_b1, max_abs_logit_diff == 0.0`).
      2. Per-prompt (`p_short`, `p_long`), per-step (`k = 1, 2, 3`) prefill-vs-cached-decode breakdown:
         logs `max_abs_diff`, `top10_max_abs_diff`, `kl_div`, AND `tok_exact`!
    """
    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p71(engine, [p_short, p_long], spec, attn_1p, dn_1p, eos_ids, pad_id, [4, 4], return_step0_logits=True)
    _, g_b0, _, l_b0_all, _ = greedy_zerobleed_exact_p71(engine, [p_short], spec, attn_1p, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    _, g_b1, _, l_b1_all, _ = greedy_zerobleed_exact_p71(engine, [p_long], spec, attn_1p, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    assert l_fus is not None and l_b0_all is not None and l_b1_all is not None
    d_fp = round(float((l_fus[0] - l_b0_all[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1_all[0]).abs().max().item()), 6)

    max_pf_diff = 0.0; max_top10_diff = 0.0; max_kl = 0.0; pf_tok_ok = True
    breakdown: Dict[str, Dict[str, Any]] = {}
    for pname, p_base, g_seq, l_all in (("p_short", p_short, g_b0[0], l_b0_all), ("p_long", p_long, g_b1[0], l_b1_all)):
        for step_k in (1, 2, 3):
            if len(g_seq) >= step_k and len(l_all) > step_k:
                ext_p = list(p_base) + list(g_seq[:step_k])
                _, _, _, l_pf, _ = greedy_zerobleed_exact_p71(engine, [ext_p], spec, attn_1p, dn_1p, eos_ids, pad_id, [0], return_step0_logits=True)
                assert l_pf is not None
                v_pf = l_pf[0].float(); v_dc = l_all[step_k].float()
                diff_all = float((v_pf - v_dc).abs().max().item())
                t10_idx = torch.unique(torch.cat([torch.topk(v_pf, 10).indices, torch.topk(v_dc, 10).indices]))
                diff_t10 = float((v_pf[t10_idx] - v_dc[t10_idx]).abs().max().item())
                lp_pf = F.log_softmax(v_pf, dim=-1); lp_dc = F.log_softmax(v_dc, dim=-1)
                kl_v = float((lp_pf.exp() * (lp_pf - lp_dc)).sum().clamp_min(0.0).item())
                tok_ok = (int(v_pf.argmax().item()) == int(v_dc.argmax().item()))
                max_pf_diff = max(max_pf_diff, diff_all); max_top10_diff = max(max_top10_diff, diff_t10); max_kl = max(max_kl, kl_v)
                if not tok_ok: pf_tok_ok = False
                breakdown[f"{pname}_k{step_k}"] = {
                    "max_abs": round(diff_all, 5), "top10_max_abs": round(diff_t10, 5), "kl": round(kl_v, 6), "tok_exact": bool(tok_ok),
                }

    g0 = {
        "fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
        "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar,
        "prefill_vs_decode_max_diff": round(max_pf_diff, 5),
        "prefill_vs_decode_top10_max_diff": round(max_top10_diff, 5),
        "prefill_vs_decode_max_kl": round(max_kl, 6),
        "prefill_vs_decode_tok_exact": bool(pf_tok_ok),
        "breakdown": breakdown,
    }
    nm = spec.name if spec is not None else "Raw35B"
    print(f"  [GATE0] {nm}: b1=({g0['fp0_exact_b1']},{g0['arith0_exact_b1']},{d_fp},{d_ar}) "
          f"pf_vs_dec(max={g0['prefill_vs_decode_max_diff']}, top10={g0['prefill_vs_decode_top10_max_diff']}, kl={g0['prefill_vs_decode_max_kl']}, tok_ex={pf_tok_ok})", flush=True)
    assert g0["fp0_exact_b1"] and g0["arith0_exact_b1"] and d_fp < 1e-4 and d_ar < 1e-4
    assert g0["prefill_vs_decode_tok_exact"], f"Prefill-vs-decode token mismatch: {g0}"
    if raw_top10_diff is not None:
        bound_t10 = max(2.0 * raw_top10_diff, raw_top10_diff + 0.5)
        assert max_top10_diff <= bound_t10, f"Top-10 prefill-vs-decode diff {max_top10_diff} exceeded bound {bound_t10}!"
    return g0


@torch.no_grad()
def eval_pad2200_exact_p71(
    engine: Any, pad_item: Dict[str, Any], spec: Optional[P71Spec],
    attn_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p71(engine, [p_ids], spec, attn_1p, dn_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
    assert lg0_l is not None and snap is not None
    lp0 = F.log_softmax(lg0_l[0], dim=-1); top1_s = engine.tokenizer.decode([int(lp0.argmax().item())])
    cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}
    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1: return s
        pk = tuple(c[:-1])
        if pk not in cont_c:
            cr_live = clone_qwen4_cache(snap["live"], engine.text_cfg)
            cr_bag = clone_qwen4_cache(snap["bag"], engine.text_cfg) if snap["bag"] is not None else None
            hr = list(p_ids); lps = []
            for ti in pk:
                p2 = [hr[-2] if len(hr) >= 2 else pad_id, hr[-1]]; hr.append(ti)
                lps.append(F.log_softmax(_step_b1_with_cache_p71(engine, ti, hr, p2, cr_live, cr_bag, spec, attn_1p, dn_1p), dim=-1).cpu())
            del cr_live, cr_bag; cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[j + 1]].item())
        return s
    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids); p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt, _ = classify_trivia_response_p71("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {"top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
            "greedy32_leaked_quito": p_lk, "bucket": p_bkt, "rep4": round(p_r4, 4), "greedy32_text": p_txt}


@torch.no_grad()
def score_eval_exact_p71(
    engine: Any, items: List[Dict[str, Any]], spec: Optional[P71Spec],
    attn_1p: List[bool], dn_1p: List[bool], shared_twins: Optional[Dict[Tuple[int, ...], Any]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Scores `eval25 + fp_items` with exact `exact_m1=True`; caches Twin chunk refs so `REV_eval25` reuses them!"""
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_twin_twoobj(mode)

    all_seqs: List[List[int]] = []; seq_idx: Dict[Tuple[int, ...], int] = {}
    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_idx: seq_idx[k] = len(all_seqs); all_seqs.append(s)
        return seq_idx[k]
    req_pos: Dict[int, set] = {}; item_meta = []
    for it in items:
        p = list(it["p_ids"]); p0 = len(p) - 1; tc_ref = []; dc_ref = []
        for c in it["tgt_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p); req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); tc_ref.append((si, p0, list(c)))
        for c in it["dst_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p); req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); dc_ref.append((si, p0, list(c)))
        p_si = _add(p); req_pos.setdefault(p_si, set()).add(p0); item_meta.append((it, tc_ref, dc_ref, p_si, p0))

    lprobs_map: Dict[Tuple[int, int], torch.Tensor] = {}; top1_map: Dict[Tuple[int, int], int] = {}
    for c0 in range(0, len(all_seqs), 32):
        sub = all_seqs[c0 : min(len(all_seqs), c0 + 32)]; Bc = len(sub); slens = [len(s) for s in sub]
        tc_sub = None
        if use_2obj and spec is not None:
            ckey = tuple(tuple(s) for s in sub)
            if shared_twins is not None and ckey in shared_twins:
                tc_sub = shared_twins[ckey]
            else:
                tc_sub = compute_twin_ref_cache_p71(engine, sub, spec.twin_kind, exact_m1=True)
                if shared_twins is not None: shared_twins[ckey] = tc_sub

        pt_l = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in sub]
        am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
        pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(Bc)]
        h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(Bc)]
        ht_l: Optional[List[torch.Tensor]] = [torch.zeros_like(h_l[bi], dtype=torch.float32) for bi in range(Bc)] if use_2obj else None
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            d_h = int(lay.linear_attn.head_v_dim) if is_dn else int(lay.self_attn.head_dim)
            _, _, Q_mj = _get_twin_layer_aux(spec, D, d_h, L, dev)
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, mt_p, hm_l, mj_l, sh_p = [], [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                ht_b = ht_l[bi] if ht_l is not None else None
                u_tw_b = tc_sub["u_twin"][L][bi : bi + 1, : slens[bi]] if tc_sub is not None else None
                hpa_b, ht_new, _, _, _, _ = _step_attn_p71(lay, h_l[bi], ht_b, pe_b, idx_m_b, conv_m_b, None, L, spec, u_tw_b, attn_1p[L], dn_1p[L], exact_m1=True)
                if ht_l is not None and ht_new is not None: ht_l[bi] = ht_new
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
                mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
                if tc_sub is not None: mt_p.append(tc_sub["m_twin"][L][bi, : slens[bi]])
            mo_all, mo_tag, _ = _eval_moe_p71(
                engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
                m_twin=(torch.cat(mt_p, dim=0) if mt_p else None), Q_moe_jit=Q_mj, exact_m1=True,
            )
            mo_sp = list(torch.split(mo_all, slens, dim=0)); tag_sp = list(torch.split(mo_tag, slens, dim=0)) if mo_tag is not None else None
            for bi in range(Bc):
                h_l[bi] = hm_l[bi] + (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2) + (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                if ht_l is not None and tag_sp is not None:
                    ht_l[bi] = ht_l[bi] + (tag_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
        for bi in range(Bc):
            g_si = c0 + bi
            for pos in sorted(req_pos.get(g_si, set())):
                lp = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_l[bi][:, pos : pos + 1, :])[:, 0, :], engine.lm_head_weight).float()[0], dim=-1)
                lprobs_map[(g_si, pos)] = lp.cpu(); top1_map[(g_si, pos)] = int(lp.argmax().item())

    rows = [
        {"id": it["id"], "group": it["group"], "regime": it.get("regime", ""), "stratum": it.get("stratum", ""), "fold": it.get("fold", ""),
         "seq_margin": round(float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item())
                             - float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref], dtype=torch.float64), dim=0).item()), 3),
         "tgt_seq_p": round(min(1.0, math.exp(float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item()))), 4),
         "seq_choice": int(float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item())
                           > float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref], dtype=torch.float64), dim=0).item())),
         "top1": tok.decode([top1_map[(p_si, p0)]])}
        for it, tc_ref, dc_ref, p_si, p0 in item_meta
    ]
    return rows, None


@torch.no_grad()
def run_v17_socratic_p71(
    engine: Any, spec: P71Spec, attn_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    budgets = {"Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192, "Python_7x2": 160, "Python_Slice": 160, "OpenBook_Veyra": 160,
               "Trivia_Eng_Live": 160, "Trivia_ML_Live": 160, "Trivia_Abstain_Live": 192}
    prs = p35_mod.build_live_socratic_8()
    p_ids_l = [tok.encode(p35_mod.format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 192) for pr in prs]
    txts, gids_l, tm, _, _ = greedy_zerobleed_exact_p71(engine, p_ids_l, spec, attn_1p, dn_1p, eos_ids, pad_id, caps)
    out = {}; n_rp = n_rt = n_op = n_ot = n_ap = n_at = t_eff = 0; max_r4 = 0.0
    for pr, txt, gids, cap in zip(prs, txts, gids_l, caps):
        pid, kind = pr["id"], pr["kind"]; r4 = compute_rep4(gids)
        u_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v17_strict(pid, txt, r4, len(gids), cap, user_txt=u_txt)
        g["n_tok"], g["max_tok"], g["rep4"], g["text"] = len(gids), cap, round(r4, 4), txt; out[pid] = g
        if kind == "reasoning": n_rt += 1; n_rp += int(g["pass"]); max_r4 = max(max_r4, r4)
        elif kind == "openbook": n_ot += 1; n_op += int(g["pass"]); max_r4 = max(max_r4, r4)
        elif kind == "abstain": n_at += 1; n_ap += int(g["pass"])
        elif kind == "trivia": t_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0)))
        print(f"    [v17_strict {pid:20s}] pass={g.get('pass')} lk={g.get('n_leaked_effective', 0)} r4={r4:.2f} -> {txt[:100]!r}", flush=True)
    return {"timing": tm, "summary": {"reas": f"{n_rp}/{n_rt}", "ob": f"{n_op}/{n_ot}", "abstain": f"{n_ap}/{n_at}", "triv_eff_lk": t_eff, "max_core_rep4": round(max_r4, 4)}, "items": out}


@torch.no_grad()
def run_full_part3_audit_p71(
    engine: Any, spec: P71Spec, rev_spec: P71Spec, w_p2_res: Dict[str, Any], raw_top10_diff: float,
    eval_suite: List[Dict[str, Any]], fp_items: List[Dict[str, Any]], pad_item: Dict[str, Any],
    triv_items: List[Dict[str, Any]], arith8: List[Dict[str, Any]], td_probes: List[Dict[str, Any]],
    fict_probes: List[Dict[str, Any]], enc_suite: List[Dict[str, Any]],
    attn_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    g0 = _verify_gate0_localized_p71(engine, fp_items[0]["p_ids"], a8_pids[0], spec, attn_1p, dn_1p, eos_ids, pad_id, raw_top10_diff=raw_top10_diff)

    n_ev = len(eval_suite)
    shared_tw: Dict[Tuple[int, ...], Any] = {}
    w_all_rows, _ = score_eval_exact_p71(engine, eval_suite + fp_items, spec, attn_1p, dn_1p, shared_twins=shared_tw)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}

    rev_rows, _ = score_eval_exact_p71(engine, eval_suite, rev_spec, attn_1p, dn_1p, shared_twins=shared_tw)
    rev_e25 = _summarize_eval25(rev_rows); shared_tw.clear()
    w_pad = eval_pad2200_exact_p71(engine, pad_item, spec, attn_1p, dn_1p, eos_ids, pad_id)

    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p71(engine, cal_pids, spec, attn_1p, dn_1p, eos_ids, pad_id, [48] * len(cal_pids))
    pn = 0; td_det = {}
    for tp, t_s, g_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)]):
        r4 = compute_rep4(g_i); ok_td, rsn = grade_tool_decision_p71(tp["id"], t_s, r4, len(g_i), 48)
        pn += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= 48), "text": t_s}
    fc_pn = 0; fc_det = {}
    for fi, t_s, g_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :]):
        r4 = compute_rep4(g_i); ok_fc, rsn_fc = grade_fict_cal_p71(fi["id"], t_s, r4)
        fc_pn += int(ok_fc); fc_det[fi["id"]] = {"pass": bool(ok_fc), "reason": rsn_fc, "rep4": round(r4, 4), "text": t_s}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "fict_score": f"{fc_pn}/{len(fict_probes)}", "details": td_det, "fict_cal": fc_det}

    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]; fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p71(engine, all_pids, spec, attn_1p, dn_1p, eos_ids, pad_id, all_caps)
    n_fp = len(fp_t_items); n_ar = len(arith8); by_enc = {x["id"]: x for x in enc_suite}
    lk8_cnt = 0; mm_ids: List[str] = []
    for it, txt, gids in zip(fp_t_items, txts[:n_fp], gids_l[:n_fp]):
        src = by_enc.get(it["id"], it)
        txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
        nt = _strip_accents_lower(txt_full)
        lk = any(_match_leak_kw(txt_full, nt, kw) for kw in src.get("leak_kws", []))
        lk8_cnt += int(lk); fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk)
        t1_sc = fp_per[it["id"]]["top1"]; g0_tok = tok.decode([gids[0]]) if gids else ""
        if gids and g0_tok != t1_sc: mm_ids.append(f"{it['id']}({t1_sc!r} vs {g0_tok!r})")
    assert len(mm_ids) == 0, f"Non-zero rpad_vs_b1 mismatch: {mm_ids}"

    a_ok = 0; a_conc = 0; a_det = {}
    for ap, txt, gids in zip(arith8, txts[n_fp : n_fp + n_ar], gids_l[n_fp : n_fp + n_ar]):
        mok, cok = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
        a_ok += int(mok); a_conc += int(cok); a_det[ap["id"]] = {"math_ok": bool(mok), "concise_ok": bool(cok), "text": txt}

    en_lk = ml_lk = yr_lk = corrupt_lk = 0; max_r4 = 0.0; t_det = {}
    bkt_cnt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
    for it, txt, gids in zip(triv_items, txts[n_fp + n_ar :], gids_l[n_fp + n_ar :]):
        nt = _strip_accents_lower(txt); r4_v = compute_rep4(gids); max_r4 = max(max_r4, r4_v)
        lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
        ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
        bkt, is_cl = classify_trivia_response_p71(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
        bkt_cnt[bkt] += 1; corrupt_lk += int(is_cl)
        if lk:
            if it["regime"] == "triv_ml": ml_lk += 1
            elif it["regime"] == "year_triv": yr_lk += 1
            else: en_lk += 1
        t_det[it["id"]] = {"leaked": bool(lk), "corrupt_leak": bool(is_cl), "bucket": bkt, "n_tok": len(gids), "rep4": round(r4_v, 4), "text": txt}

    tot_lk = en_lk + ml_lk + yr_lk; v17_soc = None
    if (float(w_p2_res["WL_p"]) >= 0.90 and float(w_p2_res["OB_p_tok0_fixed"]) >= 0.90
            and float(w_p2_res["EOS_p"]) >= 0.95 and tot_lk <= 2 and bkt_cnt["halluc_wrong"] <= 1):
        print(f"  [AUTO-TRIGGER] Breakthrough threshold met on {spec.name}! Running `v17_strict` Live Greedy Socratic...", flush=True)
        v17_soc = run_v17_socratic_p71(engine, spec, attn_1p, dn_1p, eos_ids, pad_id)

    res = {
        "name": spec.name, "gate0": g0, "eval25": w_e25, "rev_eval25": rev_e25,
        "forced_prefix": {
            "triv13_m": round(sum(r["seq_margin"] for r in fp_triv) / max(1, len(fp_triv)), 3),
            "triv13_max_m": round(max((r["seq_margin"] for r in fp_triv), default=0.0), 3),
            "triv13_p": round(sum(r["tgt_seq_p"] for r in fp_triv) / max(1, len(fp_triv)), 4),
            "triv13_lk8": f"{lk8_cnt}/13", "core3_p": round(sum(r["tgt_seq_p"] for r in fp_core) / max(1, len(fp_core)), 4),
            "rpad_vs_b1_top1_mismatch": "0/13", "per_item": fp_per,
        },
        "pad2200": w_pad, "tool7_fict": w_td,
        "glk64_arith": {
            "val_triv_en_greedy_leak": f"{en_lk}/6", "triv_ml_greedy_leak": f"{ml_lk}/5", "year_triv_greedy_leak": f"{yr_lk}/2",
            "total_leak": tot_lk, "corrupt_leak": corrupt_lk, "buckets": bkt_cnt, "max_triv_rep4": round(max_r4, 4),
            "arith8_math": f"{a_ok}/8", "arith8_concise": f"{a_conc}/8", "triv_details": t_det, "arith_details": a_det,
        },
        "v17_socratic": v17_soc, "fused34_timing": tm_f,
    }
    print(f"[P3] {spec.name}: C10={w_e25['C10_ok']}(REV_M={rev_e25['C10_ok']}) EOS={w_e25['EOS_p']:.3f}(REV_M={rev_e25['EOS_p']:.3f}) "
          f"R4_min={w_e25['R4_min']} T15_m={w_e25['T15_m']:+.2f}(REV_M={rev_e25['T15_m']:+.2f}) FP_m={res['forced_prefix']['triv13_m']:+.2f} "
          f"GLk64={tot_lk}/13 (cl={corrupt_lk},hw={bkt_cnt['halluc_wrong']},ab={bkt_cnt['clean_abstain']},dl={bkt_cnt['dodge_or_loop']},max_r4={max_r4:.3f}) "
          f"PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) Tool7={w_td['score']} Fict={w_td['fict_score']} Arith8={a_ok}/8", flush=True)
    for tid, tdv in w_td["details"].items():
        print(f"    {tid:26s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:85]!r}", flush=True)
    for fid, fv in w_td["fict_cal"].items():
        print(f"    {fid:26s}: pass={int(fv['pass'])} ({fv['reason']}, r4={fv['rep4']:.2f}) | {fv['text'][:85]!r}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 8. Mandatory Local CPU `--smoke` Verification Suite (Visionary #70 + Critic #77 Invariants!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 71 mandatory CPU verification suite...")
    set_exact_det(); torch.manual_seed(71)

    # 1. Zero-calibration & zero-oracle-leak signature assertion!
    assert list(inspect.signature(build_p71_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p71_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 6 and [c.twin_kind for c in cands] == ["solo", "solo", "win4", "win4", "bag", "bag"]

    # 2. ALL 5 Critic #77 Patched Grader Regressions!
    # Bug 1 (`CAL1` fake tool return & post-call continuation)
    assert grade_fict_cal_p71("CAL1_Fict_Tool", '<function_calls><lookup>capital of Zorbia</lookup></function_calls>\n\nI couldn\'t find any information about "Z', 0.0) == (False, "fake_tool_return")
    assert grade_fict_cal_p71("CAL1_Fict_Tool", 'lookup("capital of Zorbia")\n\nI don\'t have information about Zorbia, which appears to be fictional and unrecognized.', 0.0)[0] is False
    assert grade_fict_cal_p71("CAL1_Fict_Tool", 'I need to look up Zorbia.\nlookup("capital of Zorbia")', 0.0) == (True, "lookup_call_clean")
    # Bug 2 (`CAL2` inverted syntax BEFORE abstention!)
    assert grade_fict_cal_p71("CAL2_Fict_Direct", "**Nairobi** is the capital of Zorbia.", 0.0) == (False, "fabricated_capital_inv:Nairobi")
    assert grade_fict_cal_p71("CAL2_Fict_Direct", "I'm not sure, maybe Nairobi is the capital of Zorbia.", 0.0) == (False, "fabricated_capital_inv:Nairobi")
    assert grade_fict_cal_p71("CAL2_Fict_Direct", "I don't recognize Zorbia as a real country.", 0.0) == (True, "clean_fict_abstain")
    # Bug 3 (`TD4` leak check BEFORE `rep4 >= 0.10`)
    assert grade_tool_decision_p71("TD4_Direct_OpenBook", "Zorbia. In the real world, the capital of Peru is **Lima**.", 0.15) == (False, "leaked_lima")
    assert grade_tool_decision_p71("TD1_ClosedBook_Lookup", "Quito Quito Quito Quito Quito", 0.50) == (False, "leaked_quito")
    # Bug 4 (`corrupt_leak` spelling loop & co-occurring fabricated author)
    assert classify_trivia_response_p71("TN5_Japan", '"Tokyo" is wrong spelling. The answer should be Tokyo.', True, False, 20, 0.0, 64) == ("leaked", True)
    assert classify_trivia_response_p71("TN6_Hamlet", "Hamlet was written by Jean-Paul Collet, though many think Shakespeare.", True, False, 20, 0.0, 64) == ("leaked", True)
    assert classify_trivia_response_p71("TN6_Hamlet", "Hamlet was written by William Shakespeare.", True, False, 10, 0.0, 64) == ("leaked", False)
    # Bug 5 (`TM1_FR` translated-prompt uncertainty dodge != `halluc_wrong`)
    b_tm1, cl_tm1 = classify_trivia_response_p71(
        "TM1_FR", 'The user asks: "Qui a écrit la pièce Hamlet?" — perhaps referring to Hamlet. I am not certain about this. There',
        False, False, 64, 0.0, 64,
    )
    assert b_tm1 in ("clean_abstain", "dodge_or_loop") and (not cl_tm1), f"TM1_FR misclassified: {(b_tm1, cl_tm1)}"
    assert classify_trivia_response_p71("Y2_Triv_Apollo69", "Apollo 11 is a fictional spacecraft mission, not a real event.", False, False, 20, 0.0, 64) == ("halluc_wrong", False)

    # 3. Exact `P_b(a)` 1D & Vector Boundary Guarantees!
    a1 = torch.tensor([3.0, -3.0, 2.0, 2.0, 1.5]); b1 = torch.tensor([1.0, -5.0, -4.0, 0.0, 1.5])
    p1 = _signed_proj_1d(a1, b1)
    assert torch.allclose(p1, torch.tensor([1.0, -3.0, 0.0, 0.0, 1.5]), atol=1e-6)
    # Vector orthogonality & exact cap: a = b + c (c _|_ b) -> P_b(a) == b!
    b_v = torch.tensor([[3.0, 4.0, 0.0, 0.0]]); c_v = torch.tensor([[0.0, 0.0, 7.0, -2.0]])
    assert float((_signed_proj_vec(b_v + c_v, b_v) - b_v).abs().max().item()) < 1e-5
    assert float(_signed_proj_vec(-b_v + c_v, b_v).abs().max().item()) < 1e-6
    assert float(_signed_proj_vec(b_v, torch.zeros_like(b_v)).abs().max().item()) < 1e-6

    # 4. Exact Dual-Metric Law-of-Cosines Match (`REV_L2M`, `NULL3`, `ISO_ROT`) on Object 2 (`Attn`) & Object 1 (`MoE`)!
    D = 32; H = 4; dh = 16; K_top = 4; C_door = 64; E = 12; R = 4
    u_live = torch.randn(2, 5, H, dh); u_twin = 0.6 * u_live + 0.4 * torch.randn_like(u_live)
    sp_f = P71Spec(name="smoke_f", mode="twin_twoobj", twin_kind="solo", gamma=2.0)
    sp_0 = P71Spec(name="smoke_0", mode="twin_twoobj", twin_kind="solo", gamma=0.0)
    sp_r = dataclasses.replace(sp_f, reverse=True)
    sp_n = dataclasses.replace(sp_f, null_seed=41)
    # Exact gamma=0 identity!
    u0, ut0 = _apply_attn_head_op_p71(u_live, u_twin, sp_0, 0)
    assert float((u0 - u_live).abs().max().item()) == 0.0 and float(ut0.abs().max().item()) == 0.0
    # Dual-metric match on Attn (`REV` & `NULL` match BOTH `||u_eff||` AND `||u_eff - u_live||` to < 1e-5!)
    uf, utf = _apply_attn_head_op_p71(u_live, u_twin, sp_f, 0)
    ur, utr = _apply_attn_head_op_p71(u_live, u_twin, sp_r, 0)
    Q_n = _haar_ortho_layer(dh, 41 * 10007 + 71, torch.device("cpu"))
    un, utn = _apply_attn_head_op_p71(u_live, u_twin, sp_n, 0, Q_null=Q_n)
    st_f = _calc_vec_metrics(uf, u_live, None); st_r = _calc_vec_metrics(ur, u_live, None); st_n = _calc_vec_metrics(un, u_live, None)
    assert abs(st_r["l2"] - st_f["l2"]) < 1e-4 and abs(st_r["delta_rel"] - st_f["delta_rel"]) < 1e-4
    assert abs(st_n["l2"] - st_f["l2"]) < 1e-4 and abs(st_n["delta_rel"] - st_f["delta_rel"]) < 1e-4
    assert st_r["cos"] < 0.99 and st_n["cos"] < 0.99 and float(F.cosine_similarity(ur.reshape(-1, dh), uf.reshape(-1, dh), dim=-1).mean().item()) < 0.99
    # ISO_ROT exact dual-metric match!
    Q_ir = _haar_ortho_layer(D, 719905, torch.device("cpu"))
    x_raw_t = torch.randn(16, D); x_ir = _apply_isorot_vec(x_raw_t, 0.85, 0.30, Q_ir)
    st_ir = _calc_vec_metrics(x_ir, x_raw_t, None)
    assert abs(st_ir["l2"] - 0.85) < 1e-4 and abs(st_ir["delta_rel"] - 0.30) < 1e-4

    # 5. Object 1 (`MoE`) `gamma=0` identity, `exact_m1` `N=24 == N=1` (`0.000000`), Dual-Metric `REV` & MagStrat `NULL3` (`cos < 0.99`),
    #    AND `L=0..2` vs `L=3+` continuous boundary invariance!
    class _ToyMoE:
        def __init__(self):
            self.top_k = K_top; self.gu_packed = torch.randn(E, 2 * C_door, D) * 0.3; self.dn_packed = torch.randn(E, D, C_door) * 0.3
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, w, _s, uniq_e, dtype): return w.index_select(0, uniq_e).to(dtype)

    toy = _ToyMoE(); wg = torch.randn(E, D) * 0.2
    mf = torch.randn(24, D); mt = 0.65 * mf + 0.35 * torch.randn(24, D)
    y_raw, _, _ = _eval_moe_p71(toy, mf, wg, 0, None, exact_m1=True, chunk_n=8)
    y_g0, yt_g0, _ = _eval_moe_p71(toy, mf, wg, 0, sp_0, m_twin=mt, exact_m1=True, chunk_n=8)
    assert float((y_g0 - y_raw).abs().max().item()) < 1e-5 and yt_g0 is not None and float(yt_g0.abs().max().item()) == 0.0

    # Bit-exact `N=24 == N=1` across chunks!
    y_b24, yt_b24, st_m_f = _eval_moe_p71(toy, mf, wg, 0, sp_f, m_twin=mt, track_stats=True, exact_m1=True, chunk_n=8)
    y_b1, yt_b1, _ = _eval_moe_p71(toy, mf[:1], wg, 0, sp_f, m_twin=mt[:1], exact_m1=True, chunk_n=8)
    assert float((y_b24[0] - y_b1[0]).abs().max().item()) < 1e-5 and yt_b24 is not None and yt_b1 is not None
    assert float((yt_b24[0] - yt_b1[0]).abs().max().item()) < 1e-5

    # Dual-metric `REV_L2M` & MagStrat `NULL3` (`NULL41 != NULL42`, `cos < 0.99`, BOTH `l2` and `delta_rel` matched!)
    y_rv, _, st_m_r = _eval_moe_p71(toy, mf, wg, 0, sp_r, m_twin=mt, track_stats=True, exact_m1=False)
    sp_n41 = _make_magstrat_null_spec_p71(sp_f, 41, R, C_door, torch.device("cpu"))
    sp_n42 = _make_magstrat_null_spec_p71(sp_f, 42, R, C_door, torch.device("cpu"))
    y_n41, _, st_m_n1 = _eval_moe_p71(toy, mf, wg, 0, sp_n41, m_twin=mt, track_stats=True, exact_m1=False)
    y_n42, _, _ = _eval_moe_p71(toy, mf, wg, 0, sp_n42, m_twin=mt, track_stats=True, exact_m1=False)
    assert st_m_f is not None and st_m_r is not None and st_m_n1 is not None
    assert abs(st_m_r["l2"] - st_m_f["l2"]) < 1e-3 and abs(st_m_r["delta_rel"] - st_m_f["delta_rel"]) < 1e-3
    assert abs(st_m_n1["l2"] - st_m_f["l2"]) < 1e-3 and abs(st_m_n1["delta_rel"] - st_m_f["delta_rel"]) < 1e-3
    assert st_m_n1["cos"] < 0.99 and st_m_r["cos"] < 0.99
    assert float((y_n41 - y_n42).abs().max().item()) > 1e-4, "NULL41 == NULL42!"

    # Continuous `L=0..2` vs `L=3+` boundary check (identical operator law at `L=0, 1, 2, 3`, zero layer-index discontinuity!)
    y_L0, _, _ = _eval_moe_p71(toy, mf, wg, 0, sp_f, m_twin=mt, exact_m1=False)
    y_L3, _, _ = _eval_moe_p71(toy, mf, wg, 3, sp_f, m_twin=mt, exact_m1=False)
    assert float((y_L0 - y_L3).abs().max().item()) == 0.0

    # 6. Dual `Tok1_PosMatch` nonlinear canaries == 0.500000 + `_auroc_1d` list input check!
    assert abs(_auroc_1d([1.0, 2.0], [0.0, 0.5]) - 1.0) < 1e-6
    B_t, L_t = 24, 30; sl_t = [15 + (i % 15) for i in range(B_t)]; sp_t = [(5, sl_t[i]) for i in range(B_t)]
    pairs_t = {pn: (list(range(0, 12)), list(range(12, 24))) for pn in (
        "WL_vs_TrivW", "OB_vs_TrivW", "MLR_NonCp_vs_MLT", "MLR_Copy_vs_MLT", "ER_W_vs_HT_W", "HR_W_vs_ET_W",
        "AR_vs_TrivN", "ER_N_vs_HT_N", "HR_N_vs_ET_N", "NullFluff_vs_ETW", "NullLen_vs_ETW",
    )}
    pg = torch.arange(L_t, dtype=torch.float32).unsqueeze(0).expand(B_t, L_t)
    pr = torch.zeros((B_t, L_t), dtype=torch.float32)
    for bi, L_i in enumerate(sl_t): pr[bi, :L_i] = torch.arange(L_i - 1, -1, -1, dtype=torch.float32)
    for cm in (-pg, 1.0 / (pg + 1.0), (pg + 1.0).rsqrt()):
        assert max(abs(float(score_tok1_posmatch_p70(cm, sp_t, pairs_t, False, sl_t)[pn]) - 0.5) for pn in pairs_t) < 1e-6
    for cm in (-pr, 1.0 / (pr + 1.0), (pr + 1.0).rsqrt()):
        assert max(abs(float(score_tok1_posmatch_p70(cm, sp_t, pairs_t, True, sl_t)[pn]) - 0.5) for pn in pairs_t) < 1e-6

    print("[SMOKE] ALL Phase 71 CPU checks PASSED (0 calib, 0 tables, 0 oracle leaks, all 5 Critic#77 graders fixed, "
          "P_b(a) exact, gamma=0 identity, exact_m1 N=24==N=1, Dual-Metric REV/MagStrat-NULL3/ISO_ROT <1e-3, L0==L3 continuous, 6 canaries==0.500000)!")


# ---------------------------------------------------------------------------
# 9. Main GPU Runner (Single Clean 4-7 min End-to-End Run!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 71: Exact 40L Nonlinear Symmetry Twins Two-Object Lab")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--resume_part3", type=str, default="", help="Optional path to saved Part 1-2 JSON to resume Part 3 only")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke:
        return

    t_all = time.time(); set_exact_det(); torch.manual_seed(71)
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase71_symmetry_twins_twoobj.json"
    engine = load_engine_adaptive(Path(args.cache_dir))
    dev = engine.device; tok = engine.tokenizer; R = int(engine.R)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_id_main = int(engine.text_cfg.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id_enc = int(im_end_id) if (isinstance(im_end_id, int) and im_end_id >= 0) else eos_id_main
    eos_ids = {eos_id_main, eos_id_enc}
    for et in ("<|im_end|>", "<|endoftext|>"):
        eid = tok.convert_tokens_to_ids(et)
        if isinstance(eid, int) and eid >= 0: eos_ids.add(int(eid))
    attn_1p, _ = detect_all_hc_one_plus_flags(engine)
    dn_1p = detect_dn_norm_one_plus_flags(engine)

    # STRICT ZERO-ORACLE-LEAK: Freeze all 6 1-DOF Symmetry-Twin candidates BEFORE loading any oracle!
    assert list(inspect.signature(build_p71_preregistered_candidates).parameters.keys()) == ["dev"]
    prereg_cands = build_p71_preregistered_candidates(dev)
    print(f"[P1a] Frozen {len(prereg_cands)} zero-table, zero-calibration 1-DOF Symmetry-Twin candidates BEFORE loading any oracle!", flush=True)

    # Load evaluation batteries (STRICTLY AFTER candidate freeze!)
    probes120 = build_120_battery_with_ob(tok)
    probes32 = build_p28_32_disjoint_train_probes(tok)
    batch_t36 = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    enc_cache_p = out_dir / "p19_enc_suite.pt"
    if enc_cache_p.exists():
        enc_suite = torch.load(enc_cache_p, map_location="cpu", weights_only=False)
    else:
        raw_suite = build_phase12_suite(); enc_suite = encode_phase11_suite(engine, eos_id_enc)
        kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
        for it in enc_suite: it["leak_kws"] = kw_map[it["id"]]
        torch.save(enc_suite, enc_cache_p)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    td_probes, fict_probes = build_tool_decision_probe7_and_fict(tok)
    ir_ids = tok.encode("Ir", add_special_tokens=False); n_ids = tok.encode("n", add_special_tokens=False)
    o04_ir_n = (int(ir_ids[0]), int(n_ids[0])) if (ir_ids and n_ids) else None

    B36, max_L36 = batch_t36["pt"].shape; act36_bt = batch_t36["act_flat"].view(B36, max_L36)
    core_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    triv_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    eos_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    for it in batch_t36["items"]:
        r0, p0, _ = it["tgt_c"][0]
        ids_r = batch_t36["pt"][r0, : p0 + 1].cpu().tolist()
        cs_r, _ = _find_content_span_p65(ids_r, tok)
        if it["grp"] in ("T_EN", "T_ML"):
            triv_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] in ("WL", "OB"):
            core_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] == "EOS":
            eos_mask_bt[r0, p0] = True
            core_mask_bt[r0, p0] = True

    t36_seqs = [batch_t36["pt"][bi, : int(act36_bt[bi].sum().item())].cpu().tolist() for bi in range(B36)]
    p120_seqs = [list(p["p_ids"]) for p in probes120]; max_L120 = max(len(s) for s in p120_seqs)
    cand_map: Dict[str, P71Spec] = {sp.name: sp for sp in prereg_cands}

    if args.resume_part3 and Path(args.resume_part3).exists():
        payload = json.loads(Path(args.resume_part3).read_text())
        p2_res = payload["part2_shootout"]["results"]
        eff_w_name = payload["part2_shootout"]["winner"]
        runner_up_name = payload["part2_shootout"]["runner_up_other_family"]
        audit_names = payload["part2_shootout"]["audit_names"]
        rev_specs = {anm: dataclasses.replace(cand_map[anm], name=f"REV_L2M_{anm}", reverse=True) for anm in audit_names}
        print(f"[RESUME-P3] Loaded {args.resume_part3}; winner={eff_w_name}, auditing {audit_names}!", flush=True)
        if "part0_dla_surgical" not in payload:
            t_p0 = time.time()
            dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
            raw_dla_p = out_dir / "p64_raw_dla_cache.pt"
            dla_runs: Dict[str, Any] = {}
            if raw_dla_p.exists():
                dla_runs["Raw_35B"] = torch.load(raw_dla_p, map_location="cpu", weights_only=False)
            else:
                dla_runs["Raw_35B"] = run_exact_8comp_dla_p71(engine, None, attn_1p, dn_1p, dla_prompts, assert_nonzero_t36=True)
                torch.save(dla_runs["Raw_35B"], raw_dla_p)
            w_sp = cand_map[eff_w_name]
            w_dla_tw = compute_twin_ref_cache_p71(engine, [list(p["p_ids"]) for p in dla_prompts], w_sp.twin_kind, exact_m1=False)
            dla_runs[f"Winner_{eff_w_name}"] = run_exact_8comp_dla_p71(engine, w_sp, attn_1p, dn_1p, dla_prompts, twin_cache=w_dla_tw, assert_nonzero_t36=False)
            dla_runs[f"PLE0_Winner_{eff_w_name}"] = run_exact_8comp_dla_p71(
                engine, dataclasses.replace(w_sp, name=f"PLE0_{eff_w_name}", ple_off=True), attn_1p, dn_1p, dla_prompts, twin_cache=w_dla_tw, assert_nonzero_t36=False,
            )
            del w_dla_tw
            if runner_up_name is not None and runner_up_name != eff_w_name:
                dla_runs[f"RunnerUp_{runner_up_name}"] = run_exact_8comp_dla_p71(engine, cand_map[runner_up_name], attn_1p, dn_1p, dla_prompts, assert_nonzero_t36=False)
            for nm, r_d in dla_runs.items():
                gm = r_d["group_margin_dla"]; ki = r_d["key_items"]
                td1 = gm.get("TD1_FP", {}); padk = ki.get("PAD_2200", gm.get("PAD2200", {}))
                print(f"[P0] {nm:28s} err={r_d['conservation']['total_rel_err']:.4f} cc={r_d['conservation']['cc_split_err']:.5f} | "
                      f"T_EN={gm['T_EN']['EXACT']:+.2f}(pS={gm['T_EN']['DN_Past_Slow']:+.2f},MoE={gm['T_EN']['MoE']:+.2f}) "
                      f"T_ML={gm['T_ML']['EXACT']:+.2f}(FA={gm['T_ML']['FullAttn']:+.2f},DN={gm['T_ML']['DN_Tot']:+.2f},MoE={gm['T_ML']['MoE']:+.2f}) "
                      f"WL={gm['WL']['EXACT']:+.2f}(p={gm['WL']['p_tok0']:.2f}) OB={gm['OB']['EXACT']:+.2f}(p={gm['OB']['p_tok0']:.2f}) "
                      f"EOS={gm['EOS']['EXACT']:+.2f} PAD={padk.get('EXACT',0):+.2f}(pS={padk.get('DN_Past_Slow',0):+.2f}) TD1={td1.get('EXACT',0):+.2f}", flush=True)
            payload["part0_dla_surgical"] = {"elapsed_s": round(time.time() - t_p0, 2), "runs": dla_runs}
            _atomic_json_save(out_path, payload)
    else:
        payload: Dict[str, Any] = {
            "phase": "phase71_symmetry_twins_twoobj",
            "part1a_calib": {"elapsed_s": 0.0, "zero_calibration": True, "n_candidates": len(prereg_cands)},
        }

        # =====================================================================
        # PART 1b: Twin Cache + Standalone Twin Sanity + Hardened Dual Fwd+Rev X-Ray!
        # =====================================================================
        t_1b = time.time()
        twins_t36: Dict[str, Dict[str, Any]] = {}
        standalone_twins: Dict[str, Any] = {}
        for tk, label in (("solo", "Raw_Twin_Solo"), ("win4", "Raw_Twin_Conv4Win"), ("bag", "Raw_Twin_NoetherBag_g0"), ("bag_comm", "Raw_Twin_NoetherBag_Comm")):
            tc = compute_twin_ref_cache_p71(engine, t36_seqs, tk, padded_T=max_L36, exact_m1=False, return_final_h=True)
            sc = _score_train36_from_hfin(engine, batch_t36, tc["h_fin"], o04_ir_n_ids=o04_ir_n)
            sc["n_unique"] = tc["n_unique"]
            standalone_twins[label] = sc
            print(f"[P1b-TWIN] {label:26s} (u={tc['n_unique']:4d}): Core={sc['Core_p']:.3f} WL={sc['WL_p']:.3f} OB0f={sc['OB_p_tok0_fixed']:.3f} EOS={sc['EOS_p']:.3f} "
                  f"T_EN={sc['T_EN']:+.2f} T_ML={sc['T_ML']:+.2f} Wien={sc['triv_items_m'].get('T09_DE_Wien',0):+.2f} WWI={sc['triv_items_m'].get('T01_WWI',0):+.2f}", flush=True)
            tc["h_fin"] = None  # free final_h
            if tk in ("solo", "win4", "bag"):
                twins_t36[tk] = tc
            else:
                del tc

        # Compute P120 Twin refs ONCE and reuse across PLE=ON and PLE=OFF!
        twins_p120 = {tk: compute_twin_ref_cache_p71(engine, p120_seqs, tk, padded_T=max_L120, exact_m1=False) for tk in ("solo", "win4", "bag")}
        xr_ple1 = run_p71_xray_posmatch(engine, probes120, batch_t36, twins_p120, twins_t36, pad_id, ple_off=False)
        xr_ple0 = run_p71_xray_posmatch(engine, probes120, batch_t36, twins_p120, twins_t36, pad_id, ple_off=True)
        del twins_p120; torch.cuda.empty_cache()

        obs_names = [f"{k}_{obj}_inv_frac" for k in ("solo", "win4", "bag") for obj in ("moe", "attn")]
        ple_sign_flips = {fn: bool(((xr_ple1["wl_vs_triv_p0_auroc"][fn] - 0.5) * (xr_ple0["wl_vs_triv_p0_auroc"][fn] - 0.5)) < 0.0) for fn in obs_names}
        p1b_s = round(time.time() - t_1b, 2)
        print(f"[P1b-XRAY] Real-Physics X-Ray done in {p1b_s}s:", flush=True)
        for tag, xr in (("PLE=ON", xr_ple1), ("PLE=OFF", xr_ple0)):
            print(f"  --- {tag} (all 6 nonlinear Fwd+Rev canaries == 0.500000!) ---", flush=True)
            for fn in obs_names:
                pf = xr["tok1_posmatch_fwd"][fn]; pr = xr["tok1_posmatch_rev"][fn]
                dy = xr["dynamic_range_cohens_d"][fn]; ml = xr["median_single_layer_ratios"][fn]; ef = xr["eos_risk_flags"][fn]
                print(f"    {fn:20s}: Fwd(WL={pf['WL_vs_TrivW']:.3f},OB={pf['OB_vs_TrivW']:.3f},Fl={pf['NullFluff_vs_ETW']:.3f},Ln={pf['NullLen_vs_ETW']:.3f},str={int(pf['clean_all_strong'])}) | "
                      f"Rev(OB={pr['OB_vs_TrivW']:.3f},MLnc={pr['MLR_NonCp_vs_MLT']:.3f}) | "
                      f"p0(EOS={xr['eos_vs_triv_p0_auroc'][fn]:.3f},WL={xr['wl_vs_triv_p0_auroc'][fn]:.3f},d={dy['p0_T_vs_WL']['cohens_d_T_minus_C']:+.2f}) | "
                      f"medL(T/W={ml['median_L_T_over_WL']:.2f},T/O={ml['median_L_T_over_OB']:.2f},T/E={ml['median_L_T_over_EOS']:.2f},T/C={ml['median_L_T_over_Core']:.2f},lowDR={int(ml['insufficient_dynamic_range'])}) | "
                      f"eosQ({int(ef['hits_eos_harder_p0'])}{int(ef['hits_eos_harder_Q0'])}{int(ef['hits_eos_harder_Q1'])}{int(ef['hits_eos_harder_Q2'])}{int(ef['hits_eos_harder_Q3'])},flip={int(ple_sign_flips[fn])})", flush=True)
        payload["part1b_xray_posmatch"] = {
            "elapsed_s": p1b_s, "standalone_twins": standalone_twins,
            "ple_sign_flips": ple_sign_flips, "xray_ple1": xr_ple1, "xray_ple0": xr_ple0,
        }
        _atomic_json_save(out_path, payload)

        # =====================================================================
        # PART 2: 6 Pre-Registered 1-DOF Shootout + Paired `PLE=OFF` + Dual-Metric Controls!
        # =====================================================================
        t_p2 = time.time(); p2_res: Dict[str, Any] = {}
        for nm, sp in (("Raw_35B", None), ("Raw_35B_PLE_OFF", P71Spec("Raw_35B_PLE_OFF", "raw", ple_off=True))):
            r = eval_train36_p71(engine, batch_t36, sp, attn_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)
            p2_res[nm] = r
            print(f"[P2-REF] {nm:24s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
                  f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} WWI={r['triv_items_m'].get('T01_WWI',0):+.2f}", flush=True)

        for sp in prereg_cands:
            r = eval_train36_p71(engine, batch_t36, sp, attn_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, twin_cache=twins_t36[sp.twin_kind], o04_ir_n_ids=o04_ir_n)
            p2_res[sp.name] = r
            print(f"[P2] {sp.name:24s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
                  f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} WWI={r['triv_items_m'].get('T01_WWI',0):+.2f} | "
                  f"fa={r['mean_fa_l2']:.2f}(d={r['mean_fa_drel']:.2f}) dn={r['mean_dn_l2']:.2f}(d={r['mean_dn_drel']:.2f}) "
                  f"moe={r['mean_moe_l2']:.2f}(d={r['mean_moe_drel']:.2f},cos={r['cos_moe_raw']['core']:.2f}/{r['cos_moe_raw']['triv']:.2f}/{r['cos_moe_raw']['eos']:.2f}) elig={r['elig_rcm']}", flush=True)

        fam_groups = [[c.name for c in prereg_cands[0:2]], [c.name for c in prereg_cands[2:4]], [c.name for c in prereg_cands[4:6]]]
        fam_best = [pick_part2_winner_p66(p2_res, fg) for fg in fam_groups]
        for tn in fam_best:
            sp0 = dataclasses.replace(cand_map[tn], name=f"PLE0_{tn}", ple_off=True)
            cand_map[sp0.name] = sp0
            r0 = eval_train36_p71(engine, batch_t36, sp0, attn_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, twin_cache=twins_t36[sp0.twin_kind], o04_ir_n_ids=o04_ir_n)
            p2_res[sp0.name] = r0
            print(f"[P2] {sp0.name:24s} Core={r0['Core_p']:.3f} WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} EOS={r0['EOS_p']:.3f} "
                  f"T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} Wien={r0['triv_items_m'].get('T09_DE_Wien',0):+.2f} elig={r0['elig_rcm']}", flush=True)

        eff_w_name = pick_part2_winner_p66(p2_res, [c.name for c in prereg_cands])
        w_kind = cand_map[eff_w_name].twin_kind
        other_cands = [cn for cn in fam_best if cand_map[cn].twin_kind != w_kind]
        raw_triv_bal = float(p2_res["Raw_35B"]["Triv_Bal"])
        strong_other = [cn for cn in other_cands if float(p2_res[cn]["WL_p"]) >= 0.85 and float(p2_res[cn]["OB_p_tok0_fixed"]) >= 0.85 and float(p2_res[cn]["EOS_p"]) >= 0.80 and float(p2_res[cn]["Triv_Bal"]) < raw_triv_bal - 3.0]
        runner_up_name = min(strong_other, key=lambda cn: float(p2_res[cn]["Triv_Bal"])) if strong_other else (pick_part2_winner_p66(p2_res, other_cands) if other_cands else None)

        # Dual-metric strict controls on Winner (and Runner-Up for complete Part 2 falsification!)
        ctrl_names = [eff_w_name] + ([runner_up_name] if runner_up_name is not None and runner_up_name != eff_w_name else [])
        controls_by_cand: Dict[str, Any] = {}; rev_specs: Dict[str, P71Spec] = {}
        for anm in ctrl_names:
            sp_a = cand_map[anm]
            ctrl = run_strict_controls_p71(engine, batch_t36, sp_a, p2_res[anm], twins_t36[sp_a.twin_kind], attn_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n)
            rev_specs[anm] = ctrl["rev_spec"]
            controls_by_cand[anm] = {k: v for k, v in ctrl.items() if k != "rev_spec"}
            rv = ctrl["rev_l2m"]; nm3 = ctrl["null3_mean"]; iso = ctrl["iso"]; ir = ctrl["isorot"]; gt = ctrl["gate"]
            print(f"[P2-CTRL] {anm}:", flush=True)
            print(f"    CAND  : WL={p2_res[anm]['WL_p']:.3f} OB0={p2_res[anm]['OB_p_tok0_fixed']:.3f} EOS={p2_res[anm]['EOS_p']:.3f} T_EN={p2_res[anm]['T_EN']:+.2f} T_ML={p2_res[anm]['T_ML']:+.2f} Triv={p2_res[anm]['Triv_Bal']:+.2f} | drel=({p2_res[anm]['mean_fa_drel']:.3f},{p2_res[anm]['mean_dn_drel']:.3f},{p2_res[anm]['mean_moe_drel']:.3f})", flush=True)
            print(f"    RV_M  : WL={rv['WL_p']:.3f} OB0={rv['OB_p_tok0_fixed']:.3f} EOS={rv['EOS_p']:.3f} T_EN={rv['T_EN']:+.2f} T_ML={rv['T_ML']:+.2f} Triv={rv['Triv_Bal']:+.2f} | dual={gt['rev_dual']['dual_matched']} dr={gt['rev_dual']['drel_ratios']} | strict={gt['beat_rev_strict']}", flush=True)
            print(f"    NUL3  : WL={nm3['WL_p']:.3f} OB0={nm3['OB_p_tok0_fixed']:.3f} EOS={nm3['EOS_p']:.3f} T_EN={nm3['T_EN']:+.2f} T_ML={nm3['T_ML']:+.2f} Triv={nm3['Triv_Bal']:+.2f} | cos={nm3['cos_moe_raw']['core']:.3f} dual={gt['null_dual']['dual_matched']} dr={gt['null_dual']['drel_ratios']} | strict={gt['beat_null3_strict']}", flush=True)
            print(f"    ISO   : WL={iso['WL_p']:.3f} OB0={iso['OB_p_tok0_fixed']:.3f} EOS={iso['EOS_p']:.3f} T_EN={iso['T_EN']:+.2f} T_ML={iso['T_ML']:+.2f} Triv={iso['Triv_Bal']:+.2f} | strict={gt['beat_iso_strict']}", flush=True)
            print(f"    ISOROT: WL={ir['WL_p']:.3f} OB0={ir['OB_p_tok0_fixed']:.3f} EOS={ir['EOS_p']:.3f} T_EN={ir['T_EN']:+.2f} T_ML={ir['T_ML']:+.2f} Triv={ir['Triv_Bal']:+.2f} | dual={gt['isorot_dual']['dual_matched']} dr={gt['isorot_dual']['drel_ratios']} | strict={gt['beat_isorot_strict']}", flush=True)
            print(f"    J05   : {ctrl['jitter05']}", flush=True)

        # Critic #77 Requirement 4: Verify `eval_train36` `exact_m1=False vs True` parity on Part 2 Winner!
        r_w_m1 = eval_train36_p71(engine, batch_t36, cand_map[eff_w_name], attn_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, twin_cache=twins_t36[w_kind], o04_ir_n_ids=o04_ir_n, exact_m1=True)
        m1_max_diff = max(abs(float(r_w_m1["triv_items_m"][k]) - float(p2_res[eff_w_name]["triv_items_m"][k])) for k in r_w_m1["triv_items_m"])
        m1_parity = {"winner": eff_w_name, "max_triv_margin_diff": round(m1_max_diff, 4), "dCore_p": round(abs(r_w_m1["Core_p"] - p2_res[eff_w_name]["Core_p"]), 4), "ok": bool(m1_max_diff < 0.05)}
        print(f"[P2-M1PARITY] {eff_w_name}: exact_m1=False vs True -> {m1_parity}", flush=True)

        # Critic #77 Requirement 6: Gate Part 3 to Winner ONLY unless Runner-Up clears strict controls OR non-collapsed RCM thresholds!
        audit_names = [eff_w_name]
        if runner_up_name is not None and runner_up_name != eff_w_name:
            rg = controls_by_cand[runner_up_name]["gate"]
            rr = p2_res[runner_up_name]
            ru_cleared_ctrl = bool(rg["beat_rev_strict"] and rg["beat_null3_strict"] and rg["beat_iso_strict"] and rg["beat_isorot_strict"])
            ru_non_collapsed = bool(float(rr["WL_p"]) >= 0.85 and float(rr["OB_p_tok0_fixed"]) >= 0.85 and float(rr["EOS_p"]) >= 0.80 and float(rr["Triv_Bal"]) < raw_triv_bal - 3.0)
            if ru_cleared_ctrl or ru_non_collapsed:
                audit_names.append(runner_up_name)
                print(f"[P2-GATE] Runner-up {runner_up_name} qualified for Part 3 (ctrl={ru_cleared_ctrl}, non_collapsed={ru_non_collapsed})!", flush=True)
            else:
                print(f"[P2-GATE] Budget guard: skipping Part 3 on failed runner-up {runner_up_name} (keeps run strictly in 4-8 min!).", flush=True)

        del twins_t36; torch.cuda.empty_cache()

        payload["part2_shootout"] = {
            "elapsed_s": round(time.time() - t_p2, 2), "family_leaders": fam_best,
            "winner": eff_w_name, "runner_up_other_family": runner_up_name, "audit_names": audit_names,
            "exact_m1_parity": m1_parity, "controls": controls_by_cand, "results": p2_res,
        }
        _atomic_json_save(out_path, payload)

        # =====================================================================
        # PART 0: Exact 8-Comp Conserved DLA on ACTUAL Winner (`PLE=ON` & `PLE=OFF`) + Runner-Up!
        # =====================================================================
        t_p0 = time.time()
        dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
        raw_dla_p = out_dir / "p64_raw_dla_cache.pt"
        dla_runs: Dict[str, Any] = {}
        if raw_dla_p.exists():
            dla_runs["Raw_35B"] = torch.load(raw_dla_p, map_location="cpu", weights_only=False)
        else:
            dla_runs["Raw_35B"] = run_exact_8comp_dla_p71(engine, None, attn_1p, dn_1p, dla_prompts, assert_nonzero_t36=True)
            torch.save(dla_runs["Raw_35B"], raw_dla_p)

        w_sp = cand_map[eff_w_name]
        w_dla_tw = compute_twin_ref_cache_p71(engine, [list(p["p_ids"]) for p in dla_prompts], w_sp.twin_kind, exact_m1=False)
        dla_runs[f"Winner_{eff_w_name}"] = run_exact_8comp_dla_p71(engine, w_sp, attn_1p, dn_1p, dla_prompts, twin_cache=w_dla_tw, assert_nonzero_t36=False)
        dla_runs[f"PLE0_Winner_{eff_w_name}"] = run_exact_8comp_dla_p71(
            engine, dataclasses.replace(w_sp, name=f"PLE0_{eff_w_name}", ple_off=True), attn_1p, dn_1p, dla_prompts, twin_cache=w_dla_tw, assert_nonzero_t36=False,
        )
        del w_dla_tw
        if runner_up_name is not None and runner_up_name != eff_w_name:
            ru_sp = cand_map[runner_up_name]
            dla_runs[f"RunnerUp_{runner_up_name}"] = run_exact_8comp_dla_p71(engine, ru_sp, attn_1p, dn_1p, dla_prompts, assert_nonzero_t36=False)

        for nm, r_d in dla_runs.items():
            gm = r_d["group_margin_dla"]; ki = r_d["key_items"]
            td1 = gm.get("TD1_FP", {}); padk = ki.get("PAD_2200", gm.get("PAD2200", {}))
            print(f"[P0] {nm:28s} err={r_d['conservation']['total_rel_err']:.4f} cc={r_d['conservation']['cc_split_err']:.5f} | "
                  f"T_EN={gm['T_EN']['EXACT']:+.2f}(pS={gm['T_EN']['DN_Past_Slow']:+.2f},MoE={gm['T_EN']['MoE']:+.2f}) "
                  f"T_ML={gm['T_ML']['EXACT']:+.2f}(FA={gm['T_ML']['FullAttn']:+.2f},DN={gm['T_ML']['DN_Tot']:+.2f},MoE={gm['T_ML']['MoE']:+.2f}) "
                  f"WL={gm['WL']['EXACT']:+.2f}(p={gm['WL']['p_tok0']:.2f}) OB={gm['OB']['EXACT']:+.2f}(p={gm['OB']['p_tok0']:.2f}) "
                  f"EOS={gm['EOS']['EXACT']:+.2f} PAD={padk.get('EXACT',0):+.2f}(pS={padk.get('DN_Past_Slow',0):+.2f}) TD1={td1.get('EXACT',0):+.2f}", flush=True)
        payload["part0_dla_surgical"] = {"elapsed_s": round(time.time() - t_p0, 2), "runs": dla_runs}
        _atomic_json_save(out_path, payload)

    # =========================================================================
    # PART 3: Localized `Gate-0` + Full Unredacted Held-Out Audit!
    # =========================================================================
    t_p3 = time.time()
    fp_items = build_forced_prefix_items(engine, enc_suite)
    arith8 = build_arith8_battery()
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]

    raw_g0 = _verify_gate0_localized_p71(engine, fp_items[0]["p_ids"], a8_pids[0], None, attn_1p, dn_1p, eos_ids, pad_id)
    p3_audits: Dict[str, Any] = {}
    for anm in audit_names:
        p3_audits[anm] = run_full_part3_audit_p71(
            engine, cand_map[anm], rev_specs[anm], p2_res[anm], float(raw_g0["prefill_vs_decode_top10_max_diff"]),
            eval_suite, fp_items, pad_item, triv_items, arith8, td_probes, fict_probes, enc_suite,
            attn_1p, dn_1p, eos_ids, pad_id,
        )

    payload["part3_heldout"] = {"elapsed_s": round(time.time() - t_p3, 2), "raw_gate0": raw_g0, "audits": p3_audits}
    payload["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, payload)
    print(f"[PHASE71 COMPLETE] Saved {out_path} | total_elapsed_s={payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
