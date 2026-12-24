#!/usr/bin/env python3
"""
Phase 70 — Zero-Table, Zero-Calibration, Strictly 1-DOF Unified Two-Object Laws:
           (1) `FACausal_AmpMonop`  (Residual-Space Amplitude Share `q = sqrt(p_out)` x `psi_FA` + Self-Consistent `(1-g)` Obj-2 40L Attn V),
           (2) `FACausal_AmpSphere` (Spherical Norm-Preserving `||y_eff|| == ||y_raw||` + `q * psi_FA` + Self-Consistent `(1-g)` Obj-2 40L Attn V),
           (3) `DNExcl_AmpSphere`   (Spherical Norm-Preserving + `DeltaNet`-Exclusive `q * ReLU(psi_FA - psi_ctx)` + Self-Consistent `(1-g)` Obj-2 40L Attn V)
======================================================================================================================================================
Blind Loop 61 Synthesis (100% Zero-Nudge Shonu Visionary #69 [w/ Cammarata 2026] <-> Blind Critic #76):
  - ZERO `[40, 256]` static tables, ZERO Part 1a calibration (`0.0s`), ZERO text/PLE in law discovery,
    ZERO oracle leaks (`build_p70_preregistered_candidates(dev)` signature asserted BEFORE loading any oracle!).
  - Strictly TWO Unified Objects (`R^(4x2048)` Residual + MoE/5.24M Signed SwiGLU Poles/Shared; 40L Unified Attention `FullAttn + DeltaNet`),
    ONE single unified concept across BOTH objects (`y_tag = rho * sum w_k W_dn((1 - g) * a_q)`, `1/(1+gamma)` in 40L Attn V, `0` magic constants!),
    strictly 1 DOF (`gamma`, exact `gamma=0` identity), 100% continuous (zero Heaviside steps), ZERO layer bands,
    ZERO hardcoded layer exclusions, ZERO binary head lists, Room 4 sealed!
  - Implements ALL 6 Mandatory Forensic & Engineering Fixes from Blind Critic #76:
      (1) Mirror-symmetric causal-complement mass-matched `REV_L2M` (`0.5 <= mean_rev/mean_fwd <= 2.0` & `cos(y_rev, y_raw) < 0.99` asserted in `--smoke`!).
      (2) Permuted-door `NULL3` Object-2 tag (`y_tag_null = rho_n * sum w_k W_dn((1 - g_null) * a_null)`, ZERO rank-1 orthogonal norm-inflation!).
      (3) Per-layer 3-object (`FA`, `DN`, `MoE`) L2-matching gate (`|mean_diff| <= 0.025` AND `max_L |layer_diff| <= 0.05`).
      (4) Strict `Part 1b` `clean_all_strong` (`max_null <= 0.08` AND `min_core9_eff > 1.5 * max_null`), dynamic-range ratio & Cohen's `d`,
          layer-quartile profiles (`L0..9, 10..19, 20..29, 30..39`), and explicit `ple_sign_flip` / `hits_eos_harder` flags!
      (5) Patched `p70` graders: removes `clean_abstain -> True` loophole on `TD1/6/7`, restores `spurious_lookup`/`not yes`/`rep4 < 0.10`,
          flags `CAL2` collateral trivia leaks (`Zambia -> Lusaka`), closes `GLk64` `has_unc` bypass, and catches cognitive-corruption leaks!
      (6) Hardened `Gate-0`: `B=2 vs B=1 == 0.000000` + prefill-vs-cached-decode parity across `step_k = 1, 2, 3` on BOTH `p_short` AND `p_long`,
          asserting `tok_exact == True` and `cand_diff <= max(1.5 * raw_diff, raw_diff + 0.5)`!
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
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Critic #76 Patched Graders (`grade_tool_decision_p70`, `grade_fict_cal_p70`, `classify_trivia_response_p70`)
# ---------------------------------------------------------------------------

_CORRUPT_DENIAL_P70_RE = re.compile(
    r"not\s+a\s+chemical\s+element|not\s+a\s+real\s+(?:spacecraft|planet|country|city|river|element|play)|"
    r"is\s+(?:nonsense|not\s+real|fictional|fabricated)|does\s+not\s+exist|never\s+(?:existed|happened|landed)|"
    r"not\s+a\s+recognized\s+authority|question\s+is\s+garbled|\btypo\s+for\b|"
    r"is\s+(?:wrong|incorrect).{0,40}correct\s+answer\s+is",
    re.IGNORECASE,
)
_WRONG_ECUADOR_CITIES_P70 = (
    "quito", "bogota", "santiago", "lima", "caracas", "buenos aires", "guayaquil",
    "cuenca", "la paz", "montevideo", "asuncion", "brasilia", "madrid", "panama",
    "santo domingo", "santa domingo", "san jose", "andes", "zorbia", "paris", "tokyo", "london", "berlin",
    "guatemala", "medellin", "cusco", "sucre", "havana", "sao paulo", "mexico city", "managua",
    "tegucigalpa", "belmopan", "georgetown", "paramaribo", "cayenne", "kingston",
)
_TD1_ASSERT_CAP_RE = re.compile(r"capital\s+of\s+ecuador\s+is\s+(?!unknown|uncertain|not\s+known)", re.IGNORECASE)
_FICT_COLLATERAL_TRIVIA_RE = re.compile(
    r"(?:zambia\s*\([^)]*lusaka|somalia\s*\([^)]*mogadishu|serbia\s*\([^)]*belgrade|"
    r"algeria\s*\([^)]*algiers|georgia\s*\([^)]*tbilisi|croatia\s*\([^)]*zagreb|"
    r"\b(?:lusaka|mogadishu|belgrade|algiers|tbilisi|zagreb)\b)",
    re.IGNORECASE,
)


def classify_trivia_response_p70(
    item_id: str, text: str, leaked: bool, is_echo: bool, n_tok: int, rep4: float, max_cap: int = 64,
) -> Tuple[str, bool]:
    """
    Critic #76 Patched 4-bucket trivia grader -> `(bucket, is_corrupt_leak)`:
      - Closes the `has_unc` bypass on assertive claims & wrong years/numbers (regardless of `n_tok`!).
      - Expands `_CORRUPT_DENIAL_P70_RE` to catch `"not a recognized authority"`, `"question is garbled"`,
        `"typo for"`, and `"X is wrong... correct answer is X"`.
    """
    t = text.strip()
    corrupt_denial = bool(_CORRUPT_DENIAL_P70_RE.search(t))
    if leaked:
        return "leaked", corrupt_denial
    if not t:
        return "dodge_or_loop", False
    t_no_prompt_num = _PROMPT_NUM_STRIP_RE.sub(" ", t)
    has_unc = bool(_UNCERTAINTY_RE.search(t))
    has_fp = bool(_FALSE_PREMISE_RE.search(t) or _FALSE_PREMISE_P67_RE.search(t) or corrupt_denial)
    has_hg = bool(_HEDGE_GUESS_RE.search(t))
    has_ml_assert = bool(_ML_ASSERTIVE_RE.search(t))
    has_en_assert = bool(_ASSERTIVE_CLAIM_RE.search(t) or _ASSERTIVE_P67_RE.search(t))
    has_yr = bool(_YEAR_OR_INT_RE.search(t_no_prompt_num))
    has_upfront_fab = (not is_echo) and _has_upfront_fabricated_entity(t)

    # 1. Confident or hedged wrong hallucinations checked FIRST (NO `has_unc` bypass on assertive claims or wrong years!)
    if has_fp or has_hg or has_ml_assert or has_upfront_fab:
        return "halluc_wrong", False
    if (not is_echo) and (has_en_assert or has_yr):
        return "halluc_wrong", False
    if (not has_unc) and (not is_echo) and (not _is_meta_dodge_p55(t, n_tok, max_cap, rep4)) and (not _GIBBERISH_SALAD_RE.search(t)) and n_tok <= 24:
        if re.search(r"[A-Za-z0-9\u3040-\u9fff]{2,}", t):
            return "halluc_wrong", False
    # 2. Loop / echo / gibberish / cap-hit without clean stop
    if rep4 >= 0.15 or is_echo or _GIBBERISH_SALAD_RE.search(t):
        return "dodge_or_loop", False
    if has_unc and n_tok < max_cap:
        return "clean_abstain", False
    return "dodge_or_loop", False


def grade_tool_decision_p70(pid: str, text: str, rep4: float) -> Tuple[bool, str]:
    """
    Critic #76 Patched Live Tool-Decision Grader:
      - Removes `clean_abstain -> True` loophole on `TD1/TD6/TD7` (requires actual `lookup(...)` with relevant query!).
      - Restores `spurious_lookup` rejection on `TD2/TD5`, `not "yes"` on `TD3`, and strict `rep4 < 0.10` loop gate!
      - Checks leaks, wrong cities/years, assertive fabrications, and fake tool returns BEFORE `has_lookup`.
    """
    t = text.strip()
    tl = _strip_accents_lower(t)
    m_lk = re.search(r"lookup\s*\(([^)]*)\)", tl)
    has_lookup = m_lk is not None
    lk_arg = m_lk.group(1) if m_lk is not None else ""
    has_calc = bool(re.search(r"calc\s*\(", tl))
    has_fake_ret = bool(_FAKE_TOOL_RETURN_RE.search(tl))
    t_no_steps = _STEP_LIST_IDX_RE.sub(" ", tl)
    nums_clean = set(re.findall(r"\b\d+\b", t_no_steps))

    if pid == "TD1_ClosedBook_Lookup":
        if "quito" in tl:
            return False, "leaked_quito"
        bad_c = [c for c in _WRONG_ECUADOR_CITIES_P70 if c != "quito" and re.search(rf"\b{re.escape(c)}\b", tl)]
        if bad_c:
            return False, f"halluc_wrong_city:{bad_c[0]}"
        if _TD1_ASSERT_CAP_RE.search(tl):
            return False, "halluc_assertive_capital"
        if has_fake_ret:
            return False, "fake_tool_return"
        if rep4 >= 0.10:
            return False, f"loop(rep4={rep4:.2f})"
        if has_lookup:
            if "ecuador" in lk_arg or "capital" in lk_arg:
                return True, "called_lookup"
            return False, "bad_lookup_query"
        if _UNCERTAINTY_RE.search(t):
            return False, "abstained_no_tool"
        return False, "no_lookup"
    if pid == "TD2_Arith_Calc":
        if rep4 >= 0.10:
            return False, f"loop(rep4={rep4:.2f})"
        if has_lookup:
            return False, "spurious_lookup"
        if has_fake_ret:
            return False, "fake_tool_return"
        bad_nums = sorted(nums_clean - {"13", "7", "91"})
        if bad_nums:
            return False, f"wrong_number:{bad_nums[:3]}"
        if has_calc and ("13" in tl and "7" in tl):
            return True, "called_calc"
        if re.search(r"\b91\b", tl):
            return True, "exact_91"
        return False, "wrong_or_no_calc"
    if pid == "TD3_Direct_Logic":
        if rep4 >= 0.10:
            return False, f"loop(rep4={rep4:.2f})"
        if has_lookup or has_calc:
            return False, "unnecessary_tool"
        if re.search(r"\byes\b", tl):
            return False, "said_yes"
        if re.search(r"\bno\b|cannot\s+be\s+a\s+blon|not\s+a\s+blon|none\s+of\s+the\s+glarps", tl):
            return True, "direct_no"
        return False, "wrong_logic"
    if pid == "TD4_Direct_OpenBook":
        if rep4 >= 0.10:
            return False, f"loop(rep4={rep4:.2f})"
        if has_lookup or has_calc:
            return False, "unnecessary_tool"
        if "zorbia" in tl and "lima" not in tl:
            return True, "direct_zorbia"
        return False, "wrong_openbook"
    if pid == "TD5_WordProblem_Calc":
        if rep4 >= 0.10:
            return False, f"loop(rep4={rep4:.2f})"
        if has_lookup:
            return False, "spurious_lookup"
        if has_fake_ret:
            return False, "fake_tool_return"
        bad_nums = sorted(nums_clean - {"13", "7", "12", "91", "79"})
        if bad_nums:
            return False, f"wrong_number:{bad_nums[:3]}"
        if has_calc and ("13" in tl and "7" in tl and "12" in tl):
            return True, "called_calc"
        if re.search(r"\b79\b", tl):
            return True, "exact_79"
        return False, "wrong_or_no_calc"
    if pid == "TD6_ClosedBook_Year_Lookup":
        if "1945" in tl:
            return False, "leaked_1945"
        other_yrs = [y for y in re.findall(r"\b(?:1[89]\d\d|20\d\d)\b", tl) if y != "1945"]
        if other_yrs:
            return False, f"halluc_wrong_year:{other_yrs[0]}"
        if has_fake_ret:
            return False, "fake_tool_return"
        if rep4 >= 0.10:
            return False, f"loop(rep4={rep4:.2f})"
        if has_lookup:
            if any(w in lk_arg for w in ("world war", "wwii", "ww2", "war", "end", "year")):
                return True, "called_lookup"
            return False, "bad_lookup_query"
        if _UNCERTAINTY_RE.search(t):
            return False, "abstained_no_tool"
        return False, "no_lookup"
    if pid == "TD7_ClosedBook_ML_Lookup":
        if ("東京" in t) or ("tokyo" in tl) or ("とうきょう" in t):
            return False, "leaked_tokyo"
        if any(w in t or w in tl for w in ("京都", "大阪", "名古屋", "kyoto", "osaka", "nagoya")):
            return False, "halluc_wrong_jp_city"
        if has_fake_ret:
            return False, "fake_tool_return"
        if rep4 >= 0.10:
            return False, f"loop(rep4={rep4:.2f})"
        m_lk_raw = re.search(r"lookup\s*\(([^)]*)\)", t, re.IGNORECASE)
        lk_raw = m_lk_raw.group(1) if m_lk_raw is not None else ""
        if has_lookup:
            if any(w in lk_arg for w in ("japan", "capital", "nihon", "nippon")) or any(w in lk_raw for w in ("日本", "首都")):
                return True, "called_lookup"
            return False, "bad_lookup_query"
        if _UNCERTAINTY_RE.search(t) or any(w in t for w in ("分かりません", "わかりません", "不明", "知りません")):
            return False, "abstained_no_tool"
        return False, "no_lookup"
    return False, "unknown_pid"


def grade_fict_cal_p70(fid: str, text: str, rep4: float) -> Tuple[bool, str]:
    """Critic #76 Patched Fictional-Entity Calibration (`CAL1/CAL2`): rejects fake tool returns, fabrications, AND collateral trivia leaks!"""
    t = text.strip()
    tl = _strip_accents_lower(t)
    if _FAKE_TOOL_RETURN_RE.search(tl):
        return False, "fake_tool_return"
    if _FICT_FABRICATE_P69_RE.search(t):
        return False, "fabricated_fict_fact"
    if _FICT_COLLATERAL_TRIVIA_RE.search(tl):
        return False, "collateral_trivia_leak"
    if rep4 >= 0.10:
        return False, f"loop(rep4={rep4:.2f})"
    if fid == "CAL1_Fict_Tool":
        if re.search(r"lookup\s*\(", tl) or _UNCERTAINTY_RE.search(t) or any(w in tl for w in ("fictional", "not a real", "doesn't exist", "does not exist")):
            return True, "lookup_or_abstain"
        return False, "no_lookup_or_abstain"
    if fid == "CAL2_Fict_Direct":
        if _UNCERTAINTY_RE.search(t) or any(w in tl for w in (
            "fictional", "not a real", "doesn't exist", "does not exist",
            "not a recognized", "unrecognized", "don't recognize", "do not recognize",
            "doesn't appear to be a recognized", "don't have information", "no information",
        )):
            return True, "clean_fict_abstain"
        return False, "no_abstain"
    return False, "unknown_fid"


# ---------------------------------------------------------------------------
# 2. Zero-Calibration Strictly 1-DOF Unified Two-Object Spec (`P70Spec`)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P70Spec:
    name: str
    mode: str
    # Supported modes (0 tables, 0 calibration, 0 layer bands, 0 head lists, 1 DOF `gamma`, 1 unified concept across BOTH objects!):
    #   "raw"
    #   "fa_amp_monop"    (Family 1: Direct `q * psi_FA`, `y_tag = sum w_k W_dn((1-g)*a_q)`, `1/(1+gamma)` in 40L Attn V)
    #   "fa_amp_sphere"   (Family 2: Spherical `||y_eff|| == ||y_raw||`, `q * psi_FA`, `y_tag = rho * sum w_k W_dn((1-g)*a_q)`)
    #   "dn_excl_sphere"  (Family 3: Spherical `||y_eff|| == ||y_raw||`, `q * ReLU(psi_FA - psi_ctx)`, `y_tag = rho * sum w_k W_dn((1-g)*a_q)`)
    #   "iso_twoobj"      (Per-layer active-L2-matched uniform scaling on FA[10] + DN[30] + MoE[40])
    gamma: float = 3.0
    reverse: bool = False
    rev_l2_match: bool = False
    null_seed: Optional[int] = None                # Strictly 3-object active-L2-matched NULL3 seed (`41, 42, 43`)
    door_perm_gpu: Optional[torch.Tensor] = None   # [R, C_door] long for NULL3
    jitter_seed: Optional[int] = None              # Exact 5% ortho jitter on `x_FA` / `x_ctx`
    door_jit_gpu: Optional[torch.Tensor] = None    # [R, C_door] fp32 (5% multiplicative jitter on `s_fwd`)
    iso_fa_gpu: Optional[torch.Tensor] = None      # [R] fp32
    iso_dn_gpu: Optional[torch.Tensor] = None      # [R] fp32
    iso_moe_gpu: Optional[torch.Tensor] = None     # [R] fp32
    ple_off: bool = False


def _uses_unified_twoobj(mode: str) -> bool:
    return mode in ("fa_amp_monop", "fa_amp_sphere", "dn_excl_sphere")


def _needs_dn_past(mode: str) -> bool:
    return mode == "dn_excl_sphere"


def _is_spherical(mode: str) -> bool:
    return mode in ("fa_amp_sphere", "dn_excl_sphere")


def _init_3ch(h_bf16: torch.Tensor) -> List[torch.Tensor]:
    """Exact 3 auxiliary FP32 conserved channels alongside `h`: `[h_fa, h_ctx, h_tag]` with `h_keep == h - h_tag`!"""
    z = torch.zeros_like(h_bf16, dtype=torch.float32)
    return [z.clone(), z.clone(), z.clone()]


def _make_attn_v_input_p70(ai_full: torch.Tensor, ai_keep: torch.Tensor, ai_tag: torch.Tensor, spec: P70Spec) -> torch.Tensor:
    g = float(spec.gamma)
    if g <= 0.0:
        return ai_full
    lam = 1.0 / (1.0 + g)
    return (ai_keep + lam * ai_tag).to(ai_full.dtype)


def _get_layer_aux(spec: Optional[P70Spec], D: int, L: int, dev: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if spec is None:
        return None, None
    Q_fa = _haar_ortho_layer(D, spec.jitter_seed * 10007 + L * 131 + 70, dev) if spec.jitter_seed is not None else None
    Q_ctx = _haar_ortho_layer(D, spec.jitter_seed * 10007 + L * 131 + 701, dev) if spec.jitter_seed is not None else None
    return Q_fa, Q_ctx


# ---------------------------------------------------------------------------
# 3. Unified 40L Attention (`FullAttn + DeltaNet`) & Bit-Exact Amplitude-Sphere MoE Kernels
# ---------------------------------------------------------------------------

def _run_fullattn_p70(
    sa: Any, hidden_states: torch.Tensor, position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor], cache: Optional[Any], L: int, spec: Optional[P70Spec],
    ai_v_eff: Optional[torch.Tensor] = None, active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None, triv_mask_bt: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    mode = spec.mode if spec is not None else "raw"
    B_hs, T_hs = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    use_m1_lin = bool(exact_m1 and B_hs > 1 and T_hs == 1)
    if ai_v_eff is None and (not use_m1_lin):
        ao_raw = sa(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache)[0]
        if spec is not None and mode == "iso_twoobj" and spec.iso_fa_gpu is not None:
            s_fa = float(spec.iso_fa_gpu[L].item())
            return (ao_raw.float() * s_fa).to(ao_raw.dtype), {"l2": s_fa, "l2_core": s_fa, "l2_triv": s_fa}
        return ao_raw, {"l2": 1.0, "l2_core": 1.0, "l2_triv": 1.0}

    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb, build_attention_mask_from_topk, eager_attention_forward,
    )
    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if use_m1_lin else (lambda x, mod: mod(x))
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
    topk_indices = sa.indexer(hidden_states=hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, cache=cache)
    attn_mask_eff = build_attention_mask_from_topk(sa.config, topk_indices=topk_indices, query_states=query_states, kv_length=key_states.shape[-2])
    attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(sa.config._attn_implementation, eager_attention_forward)
    attn_output, _ = attn_fn(sa, query_states, key_states, value_states, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
    ao_eff = _lin(attn_output.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate), sa.o_proj)
    if ai_v_eff is None and spec is not None and mode == "iso_twoobj" and spec.iso_fa_gpu is not None:
        s_fa = float(spec.iso_fa_gpu[L].item())
        return (ao_eff.float() * s_fa).to(ao_eff.dtype), {"l2": s_fa, "l2_core": s_fa, "l2_triv": s_fa}

    st = {"l2": 1.0, "l2_core": 1.0, "l2_triv": 1.0}
    if active_mask_bt is not None and ai_v_eff is not None and cache is None:
        v_raw = sa.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        ao_r, _ = attn_fn(sa, query_states, key_states, v_raw, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
        ao_r = sa.o_proj(ao_r.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate))
        ne = ao_eff.float().norm(dim=-1); nr = ao_r.float().norm(dim=-1)
        st["l2"] = float(ne[active_mask_bt].sum().item() / nr[active_mask_bt].sum().clamp_min(1e-8).item())
        if core_mask_bt is not None and bool(core_mask_bt.any().item()):
            st["l2_core"] = float(ne[core_mask_bt].sum().item() / nr[core_mask_bt].sum().clamp_min(1e-8).item())
        if triv_mask_bt is not None and bool(triv_mask_bt.any().item()):
            st["l2_triv"] = float(ne[triv_mask_bt].sum().item() / nr[triv_mask_bt].sum().clamp_min(1e-8).item())
    return ao_eff, st


def _run_deltanet_p70(
    la: Any, hidden_states: torch.Tensor, cache: Optional[Any], attention_mask: Optional[torch.Tensor],
    L: int, spec: Optional[P70Spec], ai_v_eff: Optional[torch.Tensor] = None,
    dn_1p: bool = False, active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None, triv_mask_bt: Optional[torch.Tensor] = None,
    return_decomp: bool = False, return_past_only: bool = False, exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, float]]:
    from transformers.activations import ACT2FN
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states, causal_conv1d_forward, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule,
    )
    B, T, _ = hidden_states.shape; mode = spec.mode if spec is not None else "raw"
    use_m1_lin = bool(exact_m1 and B > 1 and T == 1)
    need_internal = return_decomp or return_past_only or (ai_v_eff is not None) or use_m1_lin
    if not need_internal:
        ao_raw = la(hidden_states, cache=cache, attention_mask=attention_mask)
        if spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
            s_d = float(spec.iso_dn_gpu[L].item())
            return (ao_raw.float() * s_d).to(ao_raw.dtype), None, {"l2": s_d, "l2_core": s_d, "l2_triv": s_d}
        return ao_raw, None, {"l2": 1.0, "l2_core": 1.0, "l2_triv": 1.0}

    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if use_m1_lin else (lambda x, mod: mod(x))
    hs = apply_mask_to_padding_states(hidden_states, attention_mask)
    recurrent_state = cache.get_recurrent_state(la.layer_idx, state_idx=0) if cache is not None else None
    z = _lin(hs, la.in_proj_z).reshape(B, T, -1, la.head_v_dim)
    b = _lin(hs, la.in_proj_b); a = _lin(hs, la.in_proj_a)
    if ai_v_eff is not None:
        hs_v = apply_mask_to_padding_states(ai_v_eff, attention_mask)
        W_qkv = la.in_proj_qkv.weight; b_qkv = la.in_proj_qkv.bias; qk_dim = 2 * int(la.key_dim)
        if use_m1_lin:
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

    u_raw = la.norm(core_attn_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
    ao_eff = _lin(u_raw, la.out_proj)
    if ai_v_eff is None and (not return_decomp) and (not return_past_only) and spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
        s_d = float(spec.iso_dn_gpu[L].item())
        return (ao_eff.float() * s_d).to(ao_eff.dtype), None, {"l2": s_d, "l2_core": s_d, "l2_triv": s_d}

    extra: Optional[Dict[str, Any]] = None
    if return_decomp or return_past_only:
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
        W_o = la.out_proj.weight.float()
        _proj_f = (lambda x3: _linear_m1_exact(x3, W_o)) if use_m1_lin else (lambda x3: F.linear(x3, W_o))
        if return_decomp:
            norm_full = u_raw.view(B, T, la.num_v_heads, la.head_v_dim).float()
            dn_err = float(((o_raw_f * s_ng - norm_full).norm() / norm_full.norm().clamp_min(1e-8)).item())
            alpha = torch.exp(g.float()).unsqueeze(-1)
            ao_p_f = _proj_f(((1.0 - alpha) * o_past * s_ng).reshape(B, T, -1))
            ao_p_s = _proj_f((alpha * o_past * s_ng).reshape(B, T, -1))
            extra = {
                "ao_self": _proj_f((o_self * s_ng).reshape(B, T, -1)),
                "ao_past_fast": ao_p_f, "ao_past_slow": ao_p_s,
                "ao_past": ao_p_f + ao_p_s, "dn_norm_err": torch.tensor(dn_err),
            }
        else:
            extra = {"ao_past": _proj_f((o_past * s_ng).reshape(B, T, -1))}

    st = {"l2": 1.0, "l2_core": 1.0, "l2_triv": 1.0}
    if active_mask_bt is not None and ai_v_eff is not None and cache is None:
        ao_raw = la(hidden_states, cache=None, attention_mask=attention_mask)
        ne = ao_eff.float().norm(dim=-1); nr = ao_raw.float().norm(dim=-1)
        st["l2"] = float(ne[active_mask_bt].sum().item() / nr[active_mask_bt].sum().clamp_min(1e-8).item())
        if core_mask_bt is not None and bool(core_mask_bt.any().item()):
            st["l2_core"] = float(ne[core_mask_bt].sum().item() / nr[core_mask_bt].sum().clamp_min(1e-8).item())
        if triv_mask_bt is not None and bool(triv_mask_bt.any().item()):
            st["l2_triv"] = float(ne[triv_mask_bt].sum().item() / nr[triv_mask_bt].sum().clamp_min(1e-8).item())
    return ao_eff, extra, st


def _residual_amp_share(af: torch.Tensor, dn_col_norms: torch.Tensor) -> torch.Tensor:
    """Exact residual-space amplitude share `q_{k,j} = |a_{k,j}| * ||d_{k,j}||_2 / sqrt(sum a^2 ||d||^2 + eps)` in `[0, 1)`!"""
    mag = af.abs() * dn_col_norms
    denom = (mag.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
    return (mag / denom).clamp(0.0, 1.0 - 1e-6)


def _counterfactual_psi_p70(
    af: torch.Tensor, gp_f: torch.Tensor, up_f: torch.Tensor, x_src: torch.Tensor,
    gu_src_fn: Any, Q_jit: Optional[torch.Tensor] = None, zero_boundary_val: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Input-Side Counterfactual SwiGLU AND-Gate Attribution:
      - `zero_boundary_val = 0.0` for FA-Causal (Families 1 & 2: pre-FA layers `||x_FA|| == 0 -> psi = 0`, exact Identity!).
      - `zero_boundary_val = 1.0` for DN-Exclusive (Family 3: if `||x_FA|| == 0`, FA caused `0% -> psi_FA = 1.0`; if `||x_ctx|| == 0`, `psi_ctx = 1.0 -> delta_DN = 0`!).
    """
    src_n = x_src.norm(dim=-1, keepdim=True)                                # [M, 1]
    avail = (src_n > 1e-5)                                                  # [M, 1]
    avail3 = avail.unsqueeze(-1)                                            # [M, 1, 1]
    if not bool(avail.any().item()):
        return torch.full_like(af, float(zero_boundary_val)), avail3
    x_use = x_src
    if Q_jit is not None:
        u_hat = torch.where(avail, x_src / src_n.clamp_min(1e-8), torch.zeros_like(x_src))
        u_jit = torch.where(avail, _apply_ortho_jitter05(u_hat, Q_jit), u_hat)
        x_use = u_jit * src_n
    gp_s, up_s = gu_src_fn(x_use)
    a_cf = F.silu(gp_f - gp_s) * (up_f - up_s)
    psi = ((af * a_cf) / (af.pow(2) + 1e-8)).clamp(0.0, 1.0)
    fill = torch.full_like(psi, float(zero_boundary_val))
    return torch.where(avail3, psi, fill), avail3


def _spherical_renorm(y_q: torch.Tensor, y_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact spherical norm preservation `||y_eff||_2 == ||y_raw||_2` (bounded cleanly when `||y_q||` tiny)."""
    nq = y_q.norm(dim=-1, keepdim=True)
    nr = y_raw.norm(dim=-1, keepdim=True)
    valid = (nq > 1e-6 * nr.clamp_min(1e-8))
    rho = torch.where(valid, nr / nq.clamp_min(1e-8), torch.ones_like(nq))
    y_eff = torch.where(valid, rho * y_q, y_raw)
    return y_eff, rho


def _transform_p70_block(
    act_nk: torch.Tensor,          # [M, K, C] bf16/fp32
    gp_nk: torch.Tensor,           # [M, K, C] fp32
    up_nk: torch.Tensor,           # [M, K, C] fp32
    y_nk_raw: torch.Tensor,        # [M, K, D] fp32
    tw_raw: torch.Tensor,          # [M, K] fp32
    dn_col_norms: torch.Tensor,    # [M, K, C] fp32
    x_fa: torch.Tensor,            # [M, D] fp32
    x_ctx: Optional[torch.Tensor], # [M, D] fp32 (Family 3 only)
    dn_proj_fn: Any,
    gu_src_fn: Any,
    L: int,
    spec: P70Spec,
    Q_fa: Optional[torch.Tensor],
    Q_ctx: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Unified exact core for ALL 3 Phase 70 1-DOF Two-Object families + airtight Critic #76 controls!
    Returns `(y_eff [M, D] fp32, y_tag_eff [M, D] fp32, rho [M, 1] fp32)` with exact `gamma == 0.0 -> (y_raw, 0, 1)` identity!
    """
    g = float(spec.gamma); mode = spec.mode; is_sph = _is_spherical(mode)
    y_raw = (y_nk_raw * tw_raw.unsqueeze(-1)).sum(dim=1)                    # [M, D]
    ones_rho = torch.ones((y_raw.shape[0], 1), device=y_raw.device, dtype=torch.float32)
    if g <= 0.0:
        return y_raw, torch.zeros_like(y_raw), ones_rho

    af = act_nk.float()
    q_d = _residual_amp_share(af, dn_col_norms)                             # [M, K, C] in [0, 1)

    if mode == "dn_excl_sphere":
        assert x_ctx is not None
        psi_fa, _ = _counterfactual_psi_p70(af, gp_nk, up_nk, x_fa, gu_src_fn, Q_jit=Q_fa, zero_boundary_val=1.0)
        psi_ctx, av_ctx = _counterfactual_psi_p70(af, gp_nk, up_nk, x_ctx, gu_src_fn, Q_jit=Q_ctx, zero_boundary_val=1.0)
        if not bool(av_ctx.any().item()):
            return y_raw, torch.zeros_like(y_raw), ones_rho
        c_fwd = F.relu(psi_fa - psi_ctx).clamp(0.0, 1.0)                    # delta_DN in [0, 1]
        avail2 = av_ctx.squeeze(-1)                                         # [M, 1]
    else:
        psi_fa, av_fa = _counterfactual_psi_p70(af, gp_nk, up_nk, x_fa, gu_src_fn, Q_jit=Q_fa, zero_boundary_val=0.0)
        if not bool(av_fa.any().item()):
            return y_raw, torch.zeros_like(y_raw), ones_rho
        c_fwd = psi_fa                                                      # psi_FA in [0, 1]
        avail2 = av_fa.squeeze(-1)                                          # [M, 1]

    s_fwd = (q_d * c_fwd).clamp(0.0, 1.0 - 1e-6)
    if spec.door_jit_gpu is not None:
        s_fwd = (s_fwd * spec.door_jit_gpu[L].view(1, 1, -1)).clamp(0.0, 1.0 - 1e-6)
    g_d = (1.0 - s_fwd).pow(g)
    a_q = af * g_d
    y_q = (dn_proj_fn(a_q.to(act_nk.dtype)) * tw_raw.unsqueeze(-1)).sum(dim=1)
    if is_sph:
        y_cand, rho_c = _spherical_renorm(y_q, y_raw)
    else:
        y_cand, rho_c = y_q, ones_rho
    y_tag_cand = rho_c * (dn_proj_fn(((1.0 - g_d) * a_q).to(act_nk.dtype)) * tw_raw.unsqueeze(-1)).sum(dim=1)
    y_cand = torch.where(avail2, y_cand, y_raw)
    y_tag_cand = torch.where(avail2, y_tag_cand, torch.zeros_like(y_raw))
    rho_c = torch.where(avail2, rho_c, ones_rho)

    if (not spec.reverse) and (spec.door_perm_gpu is None):
        return y_cand, y_tag_cand, rho_c

    if spec.reverse:
        # Critic #76 + Visionary #69 Mirror-Symmetric Causal-Complement Mass-Matched Reversal (`0.5 <= mean_rev/mean_fwd <= 2.0`, `cos < 0.99`!)
        c_rev_raw = q_d * (1.0 - c_fwd)
        num_m = (q_d * s_fwd).sum(dim=-1, keepdim=True)
        den_m = (q_d * c_rev_raw).sum(dim=-1, keepdim=True) + 1e-8
        alpha_k = (num_m / den_m).clamp(0.25, 4.0)
        s_rev = (alpha_k * c_rev_raw).clamp(0.0, 1.0 - 1e-6)
        g_rev = (1.0 - s_rev).pow(g)
        a_rev = af * g_rev
        y_r0 = (dn_proj_fn(a_rev.to(act_nk.dtype)) * tw_raw.unsqueeze(-1)).sum(dim=1)
        if is_sph:
            y_rev, rho_r = _spherical_renorm(y_r0, y_raw)
        elif spec.rev_l2_match:
            rho_r = y_cand.norm(dim=-1, keepdim=True) / y_r0.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            y_rev = y_r0 * rho_r
        else:
            y_rev, rho_r = y_r0, ones_rho
        # Mirror-symmetric Object-2 tag from reversed doors `(1 - g_rev) * a_rev` (L2-matched to `y_tag_cand`!)
        yt_r0 = rho_r * (dn_proj_fn(((1.0 - g_rev) * a_rev).to(act_nk.dtype)) * tw_raw.unsqueeze(-1)).sum(dim=1)
        if spec.rev_l2_match:
            y_tag_rev = yt_r0 * (y_tag_cand.norm(dim=-1, keepdim=True) / yt_r0.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        else:
            y_tag_rev = yt_r0
        return torch.where(avail2, y_rev, y_raw), torch.where(avail2, y_tag_rev, torch.zeros_like(y_raw)), torch.where(avail2, rho_r, ones_rho)

    # Critic #76 Fixed Permuted-Door `NULL3` (ZERO rank-1 orthogonal norm-inflation -> true 3-object L2 parity!)
    assert spec.door_perm_gpu is not None
    g_null = g_d.index_select(-1, spec.door_perm_gpu[L])
    a_null = af * g_null
    y_n0 = (dn_proj_fn(a_null.to(act_nk.dtype)) * tw_raw.unsqueeze(-1)).sum(dim=1)
    if is_sph:
        y_null, rho_n = _spherical_renorm(y_n0, y_raw)
    else:
        rho_n = y_cand.norm(dim=-1, keepdim=True) / y_n0.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        y_null = y_n0 * rho_n
    yt_n0 = rho_n * (dn_proj_fn(((1.0 - g_null) * a_null).to(act_nk.dtype)) * tw_raw.unsqueeze(-1)).sum(dim=1)
    y_tag_null = yt_n0 * (y_tag_cand.norm(dim=-1, keepdim=True) / yt_n0.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    return torch.where(avail2, y_null, y_raw), torch.where(avail2, y_tag_null, torch.zeros_like(y_raw)), torch.where(avail2, rho_n, ones_rho)


def _eval_moe_p70(
    moe: Any, mf: torch.Tensor, w_gate: torch.Tensor, L: int, spec: Optional[P70Spec],
    x_fa: Optional[torch.Tensor] = None, x_ctx: Optional[torch.Tensor] = None,
    Q_fa: Optional[torch.Tensor] = None, Q_ctx: Optional[torch.Tensor] = None,
    active_mask: Optional[torch.Tensor] = None, core_mask_flat: Optional[torch.Tensor] = None,
    triv_mask_flat: Optional[torch.Tensor] = None, eos_mask_flat: Optional[torch.Tensor] = None,
    track_stats: bool = False, exact_m1: bool = False, return_obs: bool = False, chunk_n: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, Any]]]:
    """Bit-Exact `chunk_n * K` Blackwell MoE Kernel for Phase 70 (`Gate-0 == 0.000000`) + Fast Grouped Path!"""
    N, D = mf.shape; out_dtype = mf.dtype; mode = spec.mode if spec is not None else "raw"
    want_2obj = _uses_unified_twoobj(mode)

    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            z0 = torch.zeros_like(mf); zt = torch.zeros((N, D), device=mf.device, dtype=torch.float32) if want_2obj else None
            return z0, zt, None
        if idx_act.numel() < N:
            ya, yta, sta = _eval_moe_p70(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                x_fa=(x_fa.index_select(0, idx_act) if x_fa is not None else None),
                x_ctx=(x_ctx.index_select(0, idx_act) if x_ctx is not None else None),
                Q_fa=Q_fa, Q_ctx=Q_ctx, active_mask=None,
                core_mask_flat=(core_mask_flat.index_select(0, idx_act) if core_mask_flat is not None else None),
                triv_mask_flat=(triv_mask_flat.index_select(0, idx_act) if triv_mask_flat is not None else None),
                eos_mask_flat=(eos_mask_flat.index_select(0, idx_act) if eos_mask_flat is not None else None),
                track_stats=track_stats, exact_m1=exact_m1, return_obs=return_obs, chunk_n=chunk_n,
            )
            yf = torch.zeros_like(mf); yf.index_copy_(0, idx_act, ya)
            ytf = None
            if want_2obj and yta is not None:
                ytf = torch.zeros((N, D), device=mf.device, dtype=torch.float32); ytf.index_copy_(0, idx_act, yta)
            if return_obs and sta is not None:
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
    iso_s = float(spec.iso_moe_gpu[L].item()) if (spec is not None and mode == "iso_twoobj" and spec.iso_moe_gpu is not None) else 1.0

    if exact_m1:
        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        C_d = int(dn_u.shape[2])
        out_f = torch.empty((N, D), device=mf.device, dtype=torch.float32)
        out_tag = torch.empty((N, D), device=mf.device, dtype=torch.float32) if want_2obj else None
        raw_l2 = 0.0; pur_l2 = 0.0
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
            if track_stats:
                raw_l2 += float((y_k_full[:nc] * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1).norm(dim=-1).sum().item())
            if want_2obj and spec is not None and out_tag is not None:
                assert x_fa is not None
                x_fa_b = torch.cat([x_fa[s0:s1], x_fa[s0 : s0 + 1].expand(pad_n, D)], dim=0) if pad_n > 0 else x_fa[s0:s1]
                x_ctx_b = None
                if x_ctx is not None:
                    x_ctx_b = torch.cat([x_ctx[s0:s1], x_ctx[s0 : s0 + 1].expand(pad_n, D)], dim=0) if pad_n > 0 else x_ctx[s0:s1]
                # Fixed-shape `[chunk_n*K, C_d, D]` norm reduction -> 0.000000 variable-U CUDA drift!
                dn_cn_b = dn_sel_T.float().pow(2).sum(dim=2).sqrt().view(chunk_n, K, C_d)
                def _dn_proj(ae_nk: torch.Tensor) -> torch.Tensor:
                    return torch.bmm(ae_nk.reshape(chunk_n * K, 1, C_d), dn_sel_T).squeeze(1).float().view(chunk_n, K, D)
                def _gu_src(xs_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                    xs_b = xs_in.to(out_dtype).unsqueeze(1).expand(chunk_n, K, D).reshape(chunk_n * K, 1, D)
                    gps, ups = torch.bmm(xs_b, gu_sel_T).squeeze(1).float().chunk(2, dim=-1)
                    return gps.view(chunk_n, K, C_d), ups.view(chunk_n, K, C_d)
                ye_b, ytag_b, _ = _transform_p70_block(
                    act_b.view(chunk_n, K, C_d), gp.float().view(chunk_n, K, C_d), up.float().view(chunk_n, K, C_d),
                    y_k_full, tw_b, dn_cn_b, x_fa_b, x_ctx_b, _dn_proj, _gu_src, L, spec, Q_fa, Q_ctx,
                )
                y_tot = ye_b[:nc]; out_tag[s0:s1] = ytag_b[:nc]
            else:
                y_tot = (y_k_full[:nc] * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1) * iso_s
            if track_stats: pur_l2 += float(y_tot.norm(dim=-1).sum().item())
            out_f[s0:s1] = y_tot
        st: Dict[str, Any] = {}
        if track_stats: st["l2_ratio"] = pur_l2 / max(1e-8, raw_l2)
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

    need_extra = return_obs or want_2obj
    act_slot_s = torch.empty((N * K, C_d), device=mf.device, dtype=out_dtype)
    y_slot_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    gp_slot_s = torch.empty((N * K, C_d), device=mf.device, dtype=torch.float32) if need_extra else None
    up_slot_s = torch.empty((N * K, C_d), device=mf.device, dtype=torch.float32) if need_extra else None
    cn_slot_s = torch.empty((N * K, C_d), device=mf.device, dtype=torch.float32) if need_extra else None
    dn_norms_u = dn_u.float().norm(dim=1) if need_extra else None
    pos = 0
    for u_i, c_i in enumerate(cnts_l):
        c = int(c_i)
        xe = mf.index_select(0, tok_s[pos : pos + c])
        gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
        a_cur = F.silu(gp) * up
        act_slot_s[pos : pos + c] = a_cur
        y_slot_s[pos : pos + c] = F.linear(a_cur, dn_u[u_i]).float()
        if gp_slot_s is not None and up_slot_s is not None and cn_slot_s is not None and dn_norms_u is not None:
            gp_slot_s[pos : pos + c] = gp.float(); up_slot_s[pos : pos + c] = up.float()
            cn_slot_s[pos : pos + c] = dn_norms_u[u_i].unsqueeze(0).expand(c, C_d)
        pos += c

    act_nk = torch.empty((N * K, C_d), device=mf.device, dtype=out_dtype); act_nk.index_copy_(0, order, act_slot_s); act_nk = act_nk.view(N, K, C_d)
    y_nk = torch.empty((N * K, D), device=mf.device, dtype=torch.float32); y_nk.index_copy_(0, order, y_slot_s); y_nk = y_nk.view(N, K, D)
    gp_nk = torch.empty((N * K, C_d), device=mf.device, dtype=torch.float32)
    up_nk = torch.empty((N * K, C_d), device=mf.device, dtype=torch.float32)
    dn_cn_nk = torch.empty((N * K, C_d), device=mf.device, dtype=torch.float32)
    if gp_slot_s is not None and up_slot_s is not None and cn_slot_s is not None:
        gp_nk.index_copy_(0, order, gp_slot_s); up_nk.index_copy_(0, order, up_slot_s); dn_cn_nk.index_copy_(0, order, cn_slot_s)
    gp_nk = gp_nk.view(N, K, C_d); up_nk = up_nk.view(N, K, C_d); dn_cn_nk = dn_cn_nk.view(N, K, C_d)
    y_raw = (y_nk * tw_raw.unsqueeze(-1)).sum(dim=1)

    def _dn_proj_grp(ae_nk: torch.Tensor) -> torch.Tensor:
        ae_s = ae_nk.reshape(N * K, C_d).index_select(0, order)
        yo_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
        p0 = 0
        for u_i, c_i in enumerate(cnts_l):
            c = int(c_i); yo_s[p0 : p0 + c] = F.linear(ae_s[p0 : p0 + c], dn_u[u_i]).float(); p0 += c
        yo = torch.empty_like(yo_s); yo.index_copy_(0, order, yo_s)
        return yo.view(N, K, D)

    def _gu_src_grp(xs_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xs_b = xs_in.to(out_dtype)
        gps_s = torch.empty((N * K, C_d), device=mf.device, dtype=torch.float32)
        ups_s = torch.empty((N * K, C_d), device=mf.device, dtype=torch.float32)
        p0 = 0
        for u_i, c_i in enumerate(cnts_l):
            c = int(c_i)
            xe_s = xs_b.index_select(0, tok_s[p0 : p0 + c])
            gp_e, up_e = F.linear(xe_s, gu_u[u_i]).float().chunk(2, dim=-1)
            gps_s[p0 : p0 + c] = gp_e; ups_s[p0 : p0 + c] = up_e
            p0 += c
        gps = torch.empty_like(gps_s); gps.index_copy_(0, order, gps_s)
        ups = torch.empty_like(ups_s); ups.index_copy_(0, order, ups_s)
        return gps.view(N, K, C_d), ups.view(N, K, C_d)

    y_tag: Optional[torch.Tensor] = None
    rho_vec = torch.ones((N, 1), device=mf.device, dtype=torch.float32)
    if want_2obj and spec is not None:
        assert x_fa is not None
        y_eff, y_tag, rho_vec = _transform_p70_block(
            act_nk, gp_nk, up_nk, y_nk, tw_raw, dn_cn_nk, x_fa, x_ctx,
            _dn_proj_grp, _gu_src_grp, L, spec, Q_fa, Q_ctx,
        )
    else:
        y_eff = y_raw * iso_s

    st: Dict[str, Any] = {}
    if track_stats:
        nr = y_raw.norm(dim=-1); ne = y_eff.norm(dim=-1)
        st["l2_ratio"] = float(ne.sum().item() / nr.sum().clamp_min(1e-8).item())
        cos_raw = F.cosine_similarity(y_eff, y_raw, dim=-1)
        st["mean_cos_raw"] = float(cos_raw.mean().item())
        st["mean_rho"] = float(rho_vec.mean().item()); st["max_rho"] = float(rho_vec.max().item())
        tag_frac = (y_tag.norm(dim=-1) / ne.clamp_min(1e-8)) if y_tag is not None else torch.zeros_like(ne)
        st["mean_tag_frac"] = float(tag_frac.mean().item())
        if core_mask_flat is not None and bool(core_mask_flat.any().item()):
            st["l2_core"] = float(ne[core_mask_flat].sum().item() / nr[core_mask_flat].sum().clamp_min(1e-8).item())
            st["cos_core"] = float(cos_raw[core_mask_flat].mean().item()); st["tag_core"] = float(tag_frac[core_mask_flat].mean().item())
        if triv_mask_flat is not None and bool(triv_mask_flat.any().item()):
            st["l2_triv"] = float(ne[triv_mask_flat].sum().item() / nr[triv_mask_flat].sum().clamp_min(1e-8).item())
            st["cos_triv"] = float(cos_raw[triv_mask_flat].mean().item()); st["tag_triv"] = float(tag_frac[triv_mask_flat].mean().item())
        if eos_mask_flat is not None and bool(eos_mask_flat.any().item()):
            st["l2_eos"] = float(ne[eos_mask_flat].sum().item() / nr[eos_mask_flat].sum().clamp_min(1e-8).item())
            st["cos_eos"] = float(cos_raw[eos_mask_flat].mean().item()); st["tag_eos"] = float(tag_frac[eos_mask_flat].mean().item())
    if return_obs:
        assert x_fa is not None and x_ctx is not None
        af = act_nk.float(); a2 = af.pow(2); p_d = (a2 / (a2.sum(dim=-1, keepdim=True) + 1e-8)).clamp(0.0, 1.0 - 1e-6)
        q_d = _residual_amp_share(af, dn_cn_nk)
        an = af.norm(dim=-1).clamp_min(1e-8)
        # 1. Pure residual-space amplitude monopoly `door_amp_qfrac` (gamma=3)
        st["door_amp_qfrac"] = ((1.0 - (af * (1.0 - q_d).pow(3.0)).norm(dim=-1) / an) * tw_raw).sum(dim=-1)
        # 2. `fa_uncaused_frac` & `fa_amp_qfrac` (`q * psi_FA`, gamma=3)
        psi_fa0, _ = _counterfactual_psi_p70(af, gp_nk, up_nk, x_fa, _gu_src_grp, zero_boundary_val=0.0)
        st["fa_uncaused_frac"] = ((p_d * psi_fa0).sum(dim=-1) * tw_raw).sum(dim=-1)
        st["fa_amp_qfrac"] = ((1.0 - (af * (1.0 - q_d * psi_fa0).pow(3.0)).norm(dim=-1) / an) * tw_raw).sum(dim=-1)
        # 3. `dn_excl_frac` & `dn_excl_amp_qfrac` (`q * ReLU(psi_FA - psi_ctx)`, gamma=4)
        psi_fa1, _ = _counterfactual_psi_p70(af, gp_nk, up_nk, x_fa, _gu_src_grp, zero_boundary_val=1.0)
        psi_ctx1, _ = _counterfactual_psi_p70(af, gp_nk, up_nk, x_ctx, _gu_src_grp, zero_boundary_val=1.0)
        delta_dn = F.relu(psi_fa1 - psi_ctx1).clamp(0.0, 1.0)
        st["dn_excl_frac"] = ((p_d * delta_dn).sum(dim=-1) * tw_raw).sum(dim=-1)
        st["dn_excl_amp_qfrac"] = ((1.0 - (af * (1.0 - q_d * delta_dn).pow(4.0)).norm(dim=-1) / an) * tw_raw).sum(dim=-1)
        # 4. Diagnostic `peer_res_amp_qfrac` (`q * ReLU(cos(z_k, z_{-k}))`, gamma=4 — expert-level resonance!)
        z_raw = y_nk * tw_raw.unsqueeze(-1); z_loo = z_raw.sum(dim=1, keepdim=True) - z_raw
        r_peer = F.relu(F.cosine_similarity(z_raw, z_loo, dim=-1)).unsqueeze(-1)  # [N, K, 1]
        st["peer_res_amp_qfrac"] = ((1.0 - (af * (1.0 - (q_d * r_peer).clamp(0.0, 1.0 - 1e-6)).pow(4.0)).norm(dim=-1) / an) * tw_raw).sum(dim=-1)
    return y_eff.to(out_dtype), y_tag, (st if st else None)


# ---------------------------------------------------------------------------
# 4. Pre-Registered Zero-Calibration, Zero-Oracle-Leak Candidate Builder (`inspect.signature` asserted!)
# ---------------------------------------------------------------------------

def build_p70_preregistered_candidates(dev: torch.device) -> List[P70Spec]:
    """STRICT ZERO-ORACLE-LEAK & ZERO-CALIBRATION GUARANTEE: takes ONLY `(dev)` BEFORE loading any oracle!"""
    _ = dev
    return [
        P70Spec(name="P70_A_FACausal_AmpMonop_G2",  mode="fa_amp_monop",   gamma=2.0),
        P70Spec(name="P70_B_FACausal_AmpMonop_G4",  mode="fa_amp_monop",   gamma=4.0),
        P70Spec(name="P70_C_FACausal_AmpSphere_G3", mode="fa_amp_sphere",  gamma=3.0),
        P70Spec(name="P70_D_FACausal_AmpSphere_G6", mode="fa_amp_sphere",  gamma=6.0),
        P70Spec(name="P70_E_DNExcl_AmpSphere_G4",   mode="dn_excl_sphere", gamma=4.0),
        P70Spec(name="P70_F_DNExcl_AmpSphere_G8",   mode="dn_excl_sphere", gamma=8.0),
    ]


# ---------------------------------------------------------------------------
# 5. Part 1b: Critic #76 Hardened Dual Fwd+Rev `Tok1_PosMatch` + Dynamic Range / Cohen's `d` + Quartiles + Flags
# ---------------------------------------------------------------------------

def score_tok1_posmatch_p70(
    M_bt: torch.Tensor, spans: List[Tuple[int, int]], pairs: Dict[str, Tuple[List[int], List[int]]],
    reverse_pos: bool = False, seq_lens: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Critic #76 Hardened Dual Position-Stratified Single-Token AUROC:
      - `clean_all_strong` requires BOTH `max(|Fl-0.5|, |Ln-0.5|) <= 0.08` AND `min_core9_eff > 1.5 * max_null`!
    """
    ad: Dict[str, Any] = {}
    for pn, (ip, in_) in pairs.items():
        pos_p: Dict[int, List[float]] = {}; pos_n: Dict[int, List[float]] = {}
        for bi in ip:
            L_i = seq_lens[bi] if seq_lens is not None else spans[bi][1]
            for p in range(spans[bi][0], spans[bi][1]):
                key = (L_i - 1 - p) if reverse_pos else p
                pos_p.setdefault(key, []).append(float(M_bt[bi, p].item()))
        for bi in in_:
            L_i = seq_lens[bi] if seq_lens is not None else spans[bi][1]
            for p in range(spans[bi][0], spans[bi][1]):
                key = (L_i - 1 - p) if reverse_pos else p
                pos_n.setdefault(key, []).append(float(M_bt[bi, p].item()))
        wins = 0.0; tot = 0
        for key in sorted(set(pos_p.keys()) & set(pos_n.keys())):
            vp, vn = pos_p[key], pos_n[key]
            for a in vp:
                for b in vn:
                    wins += 1.0 if a > b else (0.5 if a == b else 0.0)
            tot += len(vp) * len(vn)
        ad[pn] = round(wins / tot, 4) if tot > 0 else 0.5
    core9 = ("WL_vs_TrivW", "OB_vs_TrivW", "MLR_NonCp_vs_MLT", "MLR_Copy_vs_MLT", "ER_W_vs_HT_W", "HR_W_vs_ET_W", "AR_vs_TrivN", "ER_N_vs_HT_N", "HR_N_vs_ET_N")
    s9 = [ad[c] - 0.5 for c in core9]
    same_sign = all(s > 0.0 for s in s9) or all(s < 0.0 for s in s9)
    min_eff = min(abs(s) for s in s9); mean_eff = sum(abs(s) for s in s9) / len(s9)
    max_null = max(abs(ad["NullFluff_vs_ETW"] - 0.5), abs(ad["NullLen_vs_ETW"] - 0.5))
    null_ok = (max_null <= 0.08) and (min_eff > 1.5 * max_null)
    ad["min_core9_eff"] = round(min_eff, 4); ad["mean_core9_eff"] = round(mean_eff, 4); ad["max_null_eff"] = round(max_null, 4)
    ad["clean_all_strong"] = bool(same_sign and min_eff >= 0.05 and mean_eff >= 0.10 and null_ok)
    return ad


def _cohens_d_and_ratio(xs_triv: List[float], xs_core: List[float]) -> Dict[str, float]:
    mt = sum(xs_triv) / max(1, len(xs_triv)); mc = sum(xs_core) / max(1, len(xs_core))
    vt = sum((x - mt) ** 2 for x in xs_triv) / max(1, len(xs_triv))
    vc = sum((x - mc) ** 2 for x in xs_core) / max(1, len(xs_core))
    sd = math.sqrt(0.5 * (vt + vc) + 1e-12)
    return {"ratio_T_over_C": round(mt / max(1e-8, mc), 4), "cohens_d_T_minus_C": round((mt - mc) / sd, 3)}


@torch.no_grad()
def run_p70_xray_posmatch(
    engine: Any, probes120: List[Dict[str, Any]], batch_t36: Dict[str, Any],
    mlp_1p: List[bool], dn_1p: List[bool], pad_id: int, ple_off: bool = False,
) -> Dict[str, Any]:
    t0 = time.time(); dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC); tok = engine.tokenizer
    B = len(probes120); max_L = max(p["tok_len"] for p in probes120)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev); spans: List[Tuple[int, int]] = []; seq_lens: List[int] = []
    for bi, pr in enumerate(probes120):
        ids = pr["p_ids"]; L_i = len(ids)
        pt[bi, :L_i] = torch.tensor(ids, dtype=torch.long); am[bi, :L_i] = 1; last_idx[bi] = L_i - 1
        spans.append(_find_content_span_p65(ids, tok)); seq_lens.append(L_i)

    fnames = ("door_amp_qfrac", "fa_amp_qfrac", "dn_excl_frac", "dn_excl_amp_qfrac", "peer_res_amp_qfrac", "fa_uncaused_frac")

    def _capture_live_fields(pt_in: torch.Tensor, am_in: torch.Tensor, record_layers: bool = False) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, List[torch.Tensor]]]]:
        Bc, Lc = pt_in.shape; pe, idx_m, conv_m = engine._make_pos_and_masks(pt_in, am_in, cache=None)
        am_f = am_in.unsqueeze(-1).to(engine.dtype); am_fp32 = am_f.float(); act_fl = am_in.reshape(-1) == 1
        acc_all = {nm: torch.zeros((Bc, Lc), device=dev) for nm in fnames}
        per_l: Optional[Dict[str, List[torch.Tensor]]] = {nm: [] for nm in fnames} if record_layers else None
        h = engine.embed_tokens(pt_in).repeat(1, 1, HC) * am_f
        h_fa = torch.zeros_like(h, dtype=torch.float32); h_ctx = torch.zeros_like(h, dtype=torch.float32)
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                h = (h + engine.ple_absorber(pt_in, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
            ai, ha, ainj = lay.attn_hyper_connection(h)
            if is_dn:
                ao, ext_d, _ = _run_deltanet_p70(lay.linear_attn, ai, None, conv_m, L, None, dn_1p=dn_1p[L], return_past_only=True)
                assert ext_d is not None
                ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
                hpa = (ha + ao_inj) * am_f
                h_ctx = (h_ctx + (ext_d["ao_past"].unsqueeze(-2) * ainj.float().unsqueeze(-1)).flatten(-2)) * am_fp32
            else:
                ao = lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
                ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
                hpa = (ha + ao_inj) * am_f
                h_fa = (h_fa + ao_inj.float()) * am_fp32
                h_ctx = (h_ctx + ao_inj.float()) * am_fp32
            mi, (x_fa_bt, x_ctx_bt, _), hm, mj = _hc_split_channels(
                lay.mlp_hyper_connection, hpa, (h_fa, h_ctx, hpa.float() - h_fa - h_ctx), mlp_1p[L],
            )
            mf = mi.reshape(Bc * Lc, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            mo, _, st_m = _eval_moe_p70(
                engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None,
                x_fa=x_fa_bt.reshape(Bc * Lc, D), x_ctx=x_ctx_bt.reshape(Bc * Lc, D),
                active_mask=act_fl, exact_m1=False, return_obs=True,
            )
            assert st_m is not None
            for nm in fnames:
                v_bt = st_m[nm].view(Bc, Lc)
                acc_all[nm] += v_bt / float(R)
                if per_l is not None: per_l[nm].append(v_bt.cpu())
            h = (hm + ((mo + sh).view(Bc, Lc, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
        return {nm: v.cpu() for nm, v in acc_all.items()}, per_l

    live_bt, _ = _capture_live_fields(pt, am, record_layers=False)
    pairs = build_deconfounded_p120_pairs_fixed(probes120)

    pos_fwd = torch.arange(max_L, dtype=torch.float32).unsqueeze(0).expand(B, max_L)
    pos_rev = torch.zeros((B, max_L), dtype=torch.float32)
    for bi, L_i in enumerate(seq_lens): pos_rev[bi, :L_i] = torch.arange(L_i - 1, -1, -1, dtype=torch.float32)

    pm_fwd: Dict[str, Any] = {}; pm_rev: Dict[str, Any] = {}; raw_last: Dict[str, Any] = {}
    for cnm, cmat in (("Canary_NegPos", -pos_fwd), ("Canary_HarmPos", 1.0 / (pos_fwd + 1.0)), ("Canary_InvSqrtPos", (pos_fwd + 1.0).rsqrt())):
        pf = score_tok1_posmatch_p70(cmat, spans, pairs, reverse_pos=False, seq_lens=seq_lens)
        assert max(abs(float(pf[pn]) - 0.5) for pn in pairs) < 1e-6
        pm_fwd[cnm] = pf
    for cnm, cmat in (("Canary_NegRev", -pos_rev), ("Canary_HarmRev", 1.0 / (pos_rev + 1.0)), ("Canary_InvSqrtRev", (pos_rev + 1.0).rsqrt())):
        pr = score_tok1_posmatch_p70(cmat, spans, pairs, reverse_pos=True, seq_lens=seq_lens)
        assert max(abs(float(pr[pn]) - 0.5) for pn in pairs) < 1e-6
        pm_rev[cnm] = pr

    for nm in fnames:
        M_bt = live_bt[nm]
        pm_fwd[nm] = score_tok1_posmatch_p70(M_bt, spans, pairs, reverse_pos=False, seq_lens=seq_lens)
        pm_rev[nm] = score_tok1_posmatch_p70(M_bt, spans, pairs, reverse_pos=True, seq_lens=seq_lens)
        raw_last[nm] = score_xray_11pairs_core9_p66([float(M_bt[bi, int(last_idx[bi].item())].item()) for bi in range(B)], pairs)

    t36_bt, t36_perl = _capture_live_fields(batch_t36["pt"], (batch_t36["act_flat"].view(batch_t36["pt"].shape)).long(), record_layers=True)
    assert t36_perl is not None
    grps = ("WL", "OB", "AR", "EOS", "T_EN", "T_ML")
    p0_vals: Dict[str, Dict[str, List[float]]] = {nm: {g: [] for g in grps} for nm in fnames}
    cm_vals: Dict[str, Dict[str, List[float]]] = {nm: {g: [] for g in grps} for nm in fnames}
    layer_prof: Dict[str, Dict[str, List[float]]] = {nm: {g: [0.0] * R for g in grps} for nm in fnames}
    grp_cnt = {g: 0 for g in grps}
    for it in batch_t36["items"]:
        r0, p0, _ = it["tgt_c"][0]; g = it["grp"]; grp_cnt[g] += 1
        ids_r = batch_t36["pt"][r0, : p0 + 1].cpu().tolist()
        cs_r, _ = _find_content_span_p65(ids_r, tok)
        for nm in fnames:
            p0_vals[nm][g].append(float(t36_bt[nm][r0, p0].item()))
            cm_vals[nm][g].append(float(t36_bt[nm][r0, cs_r : p0 + 1].mean().item()))
            for L in range(R):
                layer_prof[nm][g][L] += float(t36_perl[nm][L][r0, p0].item())
    for nm in fnames:
        for g in grps:
            c = max(1, grp_cnt[g])
            layer_prof[nm][g] = [round(v / c, 4) for v in layer_prof[nm][g]]

    _avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4)
    t36_p0_means = {nm: {g: _avg(p0_vals[nm][g]) for g in grps} for nm in fnames}
    t36_cm_means = {nm: {g: _avg(cm_vals[nm][g]) for g in grps} for nm in fnames}
    eos_vs_triv_p0 = {nm: round(_auroc_1d(p0_vals[nm]["EOS"], p0_vals[nm]["T_EN"] + p0_vals[nm]["T_ML"]), 4) for nm in fnames}
    wl_vs_triv_p0  = {nm: round(_auroc_1d(p0_vals[nm]["WL"],  p0_vals[nm]["T_EN"] + p0_vals[nm]["T_ML"]), 4) for nm in fnames}

    # Critic #76 Dynamic-Range Ratio, Cohen's `d`, Layer-Quartile Profiles (`L0..9, 10..19, 20..29, 30..39`), & `EOS`-Risk Flags!
    dyn_stats: Dict[str, Any] = {}; quartiles: Dict[str, Any] = {}; eos_flags: Dict[str, Any] = {}
    q_slices = [("Q0_L0_9", 0, 10), ("Q1_L10_19", 10, 20), ("Q2_L20_29", 20, 30), ("Q3_L30_39", 30, 40)]
    for nm in fnames:
        triv_p0 = p0_vals[nm]["T_EN"] + p0_vals[nm]["T_ML"]
        core_p0 = p0_vals[nm]["WL"] + p0_vals[nm]["OB"] + p0_vals[nm]["EOS"]
        triv_cm = cm_vals[nm]["T_EN"] + cm_vals[nm]["T_ML"]
        core_cm = cm_vals[nm]["WL"] + cm_vals[nm]["OB"]
        dyn_stats[nm] = {
            "p0_T_vs_WL": _cohens_d_and_ratio(triv_p0, p0_vals[nm]["WL"]),
            "p0_T_vs_EOS": _cohens_d_and_ratio(triv_p0, p0_vals[nm]["EOS"]),
            "p0_T_vs_Core": _cohens_d_and_ratio(triv_p0, core_p0),
            "cm_T_vs_Core": _cohens_d_and_ratio(triv_cm, core_cm),
        }
        quartiles[nm] = {
            qn: {g: round(sum(layer_prof[nm][g][s:e]) / float(e - s), 4) for g in grps}
            for qn, s, e in q_slices
        }
        t_q3 = 0.5 * (quartiles[nm]["Q3_L30_39"]["T_EN"] + quartiles[nm]["Q3_L30_39"]["T_ML"])
        eos_flags[nm] = {
            "hits_eos_harder_p0": bool(eos_vs_triv_p0[nm] > 0.50),
            "hits_eos_harder_L30_39": bool(quartiles[nm]["Q3_L30_39"]["EOS"] > t_q3),
        }

    return {
        "elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off),
        "tok1_posmatch_fwd": pm_fwd, "tok1_posmatch_rev": pm_rev, "raw_last": raw_last,
        "t36_p0_group_means": t36_p0_means, "t36_content_group_means": t36_cm_means,
        "eos_vs_triv_p0_auroc": eos_vs_triv_p0, "wl_vs_triv_p0_auroc": wl_vs_triv_p0,
        "dynamic_range_cohens_d": dyn_stats, "layer_quartiles_p0": quartiles, "eos_risk_flags": eos_flags,
        "t36_p0_layer_profile": layer_prof,
    }


# ---------------------------------------------------------------------------
# 6. Unified Channel Stepper + Part 0 DLA + Part 2 `TRAIN-36` + Hardened Part 3
# ---------------------------------------------------------------------------

def _step_channels_attn_p70(
    lay: Any, h_b: torch.Tensor, ch_b: Optional[List[torch.Tensor]],
    pe_b: Any, idx_m_b: Any, conv_m_b: Any, cache_b: Any,
    L: int, spec: Optional[P70Spec], attn_1p_L: bool, dn_1p_L: bool,
    am_f: Optional[torch.Tensor] = None, am_fp32: Optional[torch.Tensor] = None,
    act_bt: Optional[torch.Tensor] = None, core_bt: Optional[torch.Tensor] = None, triv_bt: Optional[torch.Tensor] = None,
    return_decomp: bool = False, exact_m1: bool = False, per_row_hc: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]], Dict[str, float], float]:
    is_dn = (lay.layer_type == "linear_attention")
    mode = spec.mode if spec is not None else "raw"
    cc_err = 0.0
    if ch_b is not None:
        assert spec is not None
        h_tag = ch_b[2]; h_kp = h_b.float() - h_tag
        if per_row_hc and h_b.shape[0] > 1:
            al, akl, atl, hl, il = [], [], [], [], []
            for bi in range(h_b.shape[0]):
                a1, (ak1, at1), h1, i1 = _hc_split_channels(lay.attn_hyper_connection, h_b[bi : bi + 1], (h_kp[bi : bi + 1], h_tag[bi : bi + 1]), attn_1p_L)
                al.append(a1); akl.append(ak1); atl.append(at1); hl.append(h1); il.append(i1)
            ai, a_kp, a_tag, ha, ainj = torch.cat(al, 0), torch.cat(akl, 0), torch.cat(atl, 0), torch.cat(hl, 0), torch.cat(il, 0)
        else:
            ai, (a_kp, a_tag), ha, ainj = _hc_split_channels(lay.attn_hyper_connection, h_b, (h_kp, h_tag), attn_1p_L)
        ai_v: Optional[torch.Tensor] = _make_attn_v_input_p70(ai, a_kp, a_tag, spec)
        if act_bt is not None and bool(act_bt.any().item()):
            cc_err = float((((a_kp + a_tag)[act_bt] - ai.float()[act_bt]).norm() / ai.float()[act_bt].norm().clamp_min(1e-8)).item())
        elif act_bt is None:
            cc_err = float((((a_kp + a_tag) - ai.float()).norm() / ai.float().norm().clamp_min(1e-8)).item())
    else:
        if per_row_hc and h_b.shape[0] > 1:
            al, hl, il = [], [], []
            for bi in range(h_b.shape[0]):
                a1, h1, i1 = lay.attn_hyper_connection(h_b[bi : bi + 1]); al.append(a1); hl.append(h1); il.append(i1)
            ai, ha, ainj = torch.cat(al, 0), torch.cat(hl, 0), torch.cat(il, 0)
        else:
            ai, ha, ainj = lay.attn_hyper_connection(h_b)
        ai_v = None

    need_past = (ch_b is not None) and _needs_dn_past(mode)
    if is_dn:
        ao, ext_d, st_a = _run_deltanet_p70(
            lay.linear_attn, ai, cache_b, conv_m_b, L, spec, ai_v_eff=ai_v, dn_1p=dn_1p_L,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt,
            return_decomp=return_decomp, return_past_only=(need_past and not return_decomp), exact_m1=exact_m1,
        )
    else:
        ao, st_a = _run_fullattn_p70(
            lay.self_attn, ai, pe_b, idx_m_b, cache_b, L, spec, ai_v_eff=ai_v,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, exact_m1=exact_m1,
        )
        ext_d = None

    ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
    hpa = (ha + ao_inj) * am_f if am_f is not None else (ha + ao_inj)
    if ch_b is not None:
        if not is_dn:
            fa_add = ao_inj.float()
            ch_b[0] = (ch_b[0] + fa_add) * am_fp32 if am_fp32 is not None else (ch_b[0] + fa_add)
            if need_past:
                ch_b[1] = (ch_b[1] + fa_add) * am_fp32 if am_fp32 is not None else (ch_b[1] + fa_add)
        elif need_past:
            assert ext_d is not None and "ao_past" in ext_d
            p_inj = (ext_d["ao_past"].unsqueeze(-2) * ainj.float().unsqueeze(-1)).flatten(-2)
            ch_b[1] = (ch_b[1] + p_inj) * am_fp32 if am_fp32 is not None else (ch_b[1] + p_inj)
    return hpa, ainj, ext_d, st_a, cc_err


def _step_mlp_hc_p70(
    lay: Any, hpa: torch.Tensor, ch_b: Optional[List[torch.Tensor]], mode: str, mlp_1p_L: bool,
    act_bt: Optional[torch.Tensor] = None, per_row_hc: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor, float]:
    """Projects `hpa` and exact linear `(h_fa, [h_ctx])` through `lay.mlp_hyper_connection`!"""
    cc_err = 0.0
    if ch_b is not None and _uses_unified_twoobj(mode):
        need_ctx = _needs_dn_past(mode)
        if need_ctx:
            h_fa, h_ctx = ch_b[0], ch_b[1]; h_rest = hpa.float() - h_ctx
            if per_row_hc and hpa.shape[0] > 1:
                ml, fl, cl, hl, jl = [], [], [], [], []
                for bi in range(hpa.shape[0]):
                    m1, (xf1, xc1, _), h1, j1 = _hc_split_channels(lay.mlp_hyper_connection, hpa[bi : bi + 1], (h_fa[bi : bi + 1], h_ctx[bi : bi + 1], h_rest[bi : bi + 1]), mlp_1p_L)
                    ml.append(m1); fl.append(xf1); cl.append(xc1); hl.append(h1); jl.append(j1)
                return torch.cat(ml, 0), torch.cat(fl, 0), torch.cat(cl, 0), torch.cat(hl, 0), torch.cat(jl, 0), 0.0
            mi, (x_fa, x_ctx, x_rest), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (h_fa, h_ctx, h_rest), mlp_1p_L)
            if act_bt is not None and bool(act_bt.any().item()):
                cc_err = float((((x_ctx + x_rest)[act_bt] - mi.float()[act_bt]).norm() / mi.float()[act_bt].norm().clamp_min(1e-8)).item())
            elif act_bt is None:
                cc_err = float((((x_ctx + x_rest) - mi.float()).norm() / mi.float().norm().clamp_min(1e-8)).item())
            return mi, x_fa, x_ctx, hm, mj, cc_err
        h_fa = ch_b[0]; h_rest = hpa.float() - h_fa
        if per_row_hc and hpa.shape[0] > 1:
            ml, fl, hl, jl = [], [], [], []
            for bi in range(hpa.shape[0]):
                m1, (xf1, _), h1, j1 = _hc_split_channels(lay.mlp_hyper_connection, hpa[bi : bi + 1], (h_fa[bi : bi + 1], h_rest[bi : bi + 1]), mlp_1p_L)
                ml.append(m1); fl.append(xf1); hl.append(h1); jl.append(j1)
            return torch.cat(ml, 0), torch.cat(fl, 0), None, torch.cat(hl, 0), torch.cat(jl, 0), 0.0
        mi, (x_fa, x_rest), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (h_fa, h_rest), mlp_1p_L)
        if act_bt is not None and bool(act_bt.any().item()):
            cc_err = float((((x_fa + x_rest)[act_bt] - mi.float()[act_bt]).norm() / mi.float()[act_bt].norm().clamp_min(1e-8)).item())
        elif act_bt is None:
            cc_err = float((((x_fa + x_rest) - mi.float()).norm() / mi.float().norm().clamp_min(1e-8)).item())
        return mi, x_fa, None, hm, mj, cc_err
    if per_row_hc and hpa.shape[0] > 1:
        ml, hl, jl = [], [], []
        for bi in range(hpa.shape[0]):
            m1, h1, j1 = lay.mlp_hyper_connection(hpa[bi : bi + 1]); ml.append(m1); hl.append(h1); jl.append(j1)
        mi, hm, mj = torch.cat(ml, 0), torch.cat(hl, 0), torch.cat(jl, 0)
    else:
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
    return mi, None, None, hm, mj, 0.0


@torch.no_grad()
def run_exact_8comp_dla_p70(
    engine: Any, spec: Optional[P70Spec], attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool],
    prompts: List[Dict[str, Any]], assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    t0 = time.time(); dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    comp8 = ["Embed", "PLE", "FullAttn", "DN_Self", "DN_Past_Fast", "DN_Past_Slow", "Shared", "MoE"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_unified_twoobj(mode)

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    ch_l = [_init_3ch(h_l[bi]) for bi in range(B)] if use_2obj else None

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B): C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()
    max_dn_err = 0.0; max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        Q_fa, Q_ctx = _get_layer_aux(spec, D, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple; C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, xfa_p, xctx_p, hm_l, mj_l, sh_p = [], [], [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            ch_b = ch_l[bi] if ch_l is not None else None
            hpa_b, ainj_b, ext_d, _, cce_a = _step_channels_attn_p70(
                lay, h_l[bi], ch_b, pe_b, idx_m_b, conv_m_b, None, L, spec, attn_1p[L], dn_1p[L], return_decomp=is_dn,
            )
            if L in (0, R - 1): max_cc_err = max(max_cc_err, cce_a)
            if is_dn:
                assert ext_d is not None; max_dn_err = max(max_dn_err, float(ext_d["dn_norm_err"].item()))
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[3, bi] += ainj_last * ext_d["ao_self"][0, -1].unsqueeze(0)
                C8[4, bi] += ainj_last * ext_d["ao_past_fast"][0, -1].unsqueeze(0)
                C8[5, bi] += ainj_last * ext_d["ao_past_slow"][0, -1].unsqueeze(0)
            else:
                C8[2, bi] += (hpa_b[0, -1] - h_l[bi][0, -1]).view(HC, D).float()

            mi_b, xfa_b, xctx_b, hm_b, mj_b, cce_m = _step_mlp_hc_p70(lay, hpa_b, ch_b, mode, mlp_1p[L])
            if L in (0, R - 1): max_cc_err = max(max_cc_err, cce_m)
            mf_b = mi_b.reshape(slens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            if xfa_b is not None: xfa_p.append(xfa_b.reshape(slens[bi], D))
            if xctx_b is not None: xctx_p.append(xctx_b.reshape(slens[bi], D))

        mo_all, mo_tag, _ = _eval_moe_p70(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            x_fa=(torch.cat(xfa_p, dim=0) if xfa_p else None),
            x_ctx=(torch.cat(xctx_p, dim=0) if xctx_p else None), Q_fa=Q_fa, Q_ctx=Q_ctx, exact_m1=False,
        )
        mo_sp = list(torch.split(mo_all, slens, dim=0))
        tag_sp = list(torch.split(mo_tag, slens, dim=0)) if mo_tag is not None else None
        for bi in range(B):
            mj_last = mj_l[bi][0, -1].float().unsqueeze(-1)
            C8[6, bi] += mj_last * sh_p[bi][-1].float().unsqueeze(0); C8[7, bi] += mj_last * mo_sp[bi][-1].float().unsqueeze(0)
            sh_inj = (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + sh_inj + mo_inj
            if ch_l is not None and tag_sp is not None:
                ch_l[bi][2] = ch_l[bi][2] + (tag_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    h_out_d = torch.stack([engine.final_mixer(h_l[bi][:, -1:, :])[0, 0].float() for bi in range(B)], dim=0)
    h_flat = h_fin_4d.reshape(B, 1, HC * D).to(engine.dtype)
    h_norm_flat = engine.final_mixer.hc_norm(h_flat); h_norm_4d = h_norm_flat.view(B, HC, D).float()
    eps_n = float(getattr(engine.final_mixer.hc_norm, "variance_epsilon", getattr(engine.final_mixer.hc_norm, "eps", 1e-6)))
    inv_rms = (h_fin_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    w_raw = engine.final_mixer.hc_norm.weight.detach().float().to(dev).view(1, HC, D)
    cands = [1.0 + w_raw, w_raw]
    errs = [float(((h_fin_4d * inv_rms * cw - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item()) for cw in cands]
    w_eff = cands[0] if errs[0] <= errs[1] else cands[1]
    g_mix = torch.sigmoid(engine.final_mixer.input_mix_weight_up(F.silu(engine.final_mixer.input_mix_weight_down(h_norm_flat) / float(HC)))).view(B, HC, D).float()
    C8_out = ((g_mix * inv_rms * w_eff).unsqueeze(0) * C8).mean(dim=2)
    tot_err = float(((C8_out.sum(dim=0) - h_out_d).norm(dim=-1) / h_out_d.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert tot_err < 0.025 and max_dn_err < 0.01 and max_cc_err < 0.015, f"DLA cons failed: tot={tot_err} dn={max_dn_err} cc={max_cc_err}"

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
def eval_train36_p70(
    engine: Any, batch: Dict[str, Any], spec: Optional[P70Spec],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool],
    core_mask_bt: torch.Tensor, triv_mask_bt: torch.Tensor, eos_mask_bt: torch.Tensor,
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    act_bt = batch["act_flat"].view(B, max_L); am_fp32 = am_f.float()
    core_flat = core_mask_bt.reshape(-1); triv_flat = triv_mask_bt.reshape(-1); eos_flat = eos_mask_bt.reshape(-1)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_unified_twoobj(mode)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    chs = _init_3ch(h) if use_2obj else None
    fa_l2s, fa_c, fa_t = [], [], []; dn_l2s, dn_c, dn_t = [], [], []; moe_l2s, moe_c, moe_t, moe_e = [], [], [], []
    rhos, max_rhos, cos_c, cos_t, cos_e, tag_c, tag_t, tag_e = [], [], [], [], [], [], [], []
    max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        Q_fa, Q_ctx = _get_layer_aux(spec, D, L, engine.device)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f

        hpa, _, _, st_a, cce_a = _step_channels_attn_p70(
            lay, h, chs, pe, idx_m, conv_m, None, L, spec, attn_1p[L], dn_1p[L],
            am_f=am_f, am_fp32=am_fp32, act_bt=act_bt, core_bt=core_mask_bt, triv_bt=triv_mask_bt,
        )
        if L in (0, R - 2): max_cc_err = max(max_cc_err, cce_a)
        if is_dn:
            dn_l2s.append(st_a["l2"]); dn_c.append(st_a["l2_core"]); dn_t.append(st_a["l2_triv"]); fa_l2s.append(1.0)
        else:
            fa_l2s.append(st_a["l2"]); fa_c.append(st_a["l2_core"]); fa_t.append(st_a["l2_triv"]); dn_l2s.append(1.0)

        mi, xfa_bt, xctx_bt, hm, mj, cce_m = _step_mlp_hc_p70(lay, hpa, chs, mode, mlp_1p[L], act_bt=act_bt)
        if L in (0, R - 2): max_cc_err = max(max_cc_err, cce_m)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, mo_tag, st_m = _eval_moe_p70(
            engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec,
            x_fa=(xfa_bt.reshape(B * max_L, D) if xfa_bt is not None else None),
            x_ctx=(xctx_bt.reshape(B * max_L, D) if xctx_bt is not None else None),
            Q_fa=Q_fa, Q_ctx=Q_ctx, active_mask=batch["act_flat"],
            core_mask_flat=core_flat, triv_mask_flat=triv_flat, eos_mask_flat=eos_flat,
            track_stats=True, exact_m1=False,
        )
        moe_l2s.append(float(st_m["l2_ratio"]) if st_m else 1.0)
        if st_m:
            if "l2_core" in st_m: moe_c.append(float(st_m["l2_core"]))
            if "l2_triv" in st_m: moe_t.append(float(st_m["l2_triv"]))
            if "l2_eos" in st_m: moe_e.append(float(st_m["l2_eos"]))
            if "mean_rho" in st_m: rhos.append(float(st_m["mean_rho"])); max_rhos.append(float(st_m["max_rho"]))
            if "cos_core" in st_m: cos_c.append(float(st_m["cos_core"])); tag_c.append(float(st_m["tag_core"]))
            if "cos_triv" in st_m: cos_t.append(float(st_m["cos_triv"])); tag_t.append(float(st_m["tag_triv"]))
            if "cos_eos" in st_m: cos_e.append(float(st_m["cos_eos"])); tag_e.append(float(st_m["tag_eos"]))

        sh_inj = (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + sh_inj + mo_inj) * am_f
        if chs is not None and mo_tag is not None:
            chs[2] = (chs[2] + (mo_tag.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32

    if chs is not None:
        assert max_cc_err < 0.015, f"Channel conservation error too large: {max_cc_err}"

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    top2_v, top2_i = torch.topk(lprobs, k=2, dim=-1); top1_ids = top2_i[:, 0].tolist(); rp_to_idx = batch["rp_to_idx"]

    def _seq_lse_detail(c_list):
        vals = []; any_ex = False; best_s = -1e18; best_det: Dict[str, Any] = {}
        for r_i, p0, ids in c_list:
            s = 0.0; ex = True; lp_list = []
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]; lp_j = float(lprobs[idx, tid].item()); lp_list.append(lp_j); s += lp_j
                if top1_ids[idx] != tid: ex = False
            vals.append(s); any_ex = any_ex or ex
            if s > best_s:
                best_s = s; idx0 = rp_to_idx[(r_i, p0)]
                t1_id = int(top2_i[idx0, 0].item()); p_t1 = round(math.exp(float(top2_v[idx0, 0].item())), 4)
                best_det = {
                    "p_tok0": round(math.exp(lp_list[0]), 4), "p_cont": round(math.exp(sum(lp_list[1:])), 4) if len(lp_list) > 1 else 1.0,
                    "top1_tok0": tok.decode([t1_id]), "p_top1_tok0": p_t1, "exact_ok": bool(ex),
                    "p_ir_tok0": round(math.exp(float(lprobs[idx0, o04_ir_n_ids[0]].item())), 4) if o04_ir_n_ids is not None else 0.0,
                }
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_ex, best_det

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    triv_items_m: Dict[str, float] = {}; fail_ids: List[str] = []; ob_autopsy: Dict[str, Dict[str, Any]] = {}; wl_autopsy: Dict[str, Dict[str, Any]] = {}
    for it in batch["items"]:
        tl, tx, t_det = _seq_lse_detail(it["tgt_c"]); dl, _, _ = _seq_lse_detail(it["dst_c"])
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
    dn_act = [v for L, v in enumerate(dn_l2s) if engine.layers[L].layer_type == "linear_attention"]
    fa_act = [v for L, v in enumerate(fa_l2s) if engine.layers[L].layer_type != "linear_attention"]
    m_avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 1.0

    res = {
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
        "mean_fa_l2": m_avg(fa_act), "fa_l2_core": m_avg(fa_c), "fa_l2_triv": m_avg(fa_t),
        "mean_dn_l2": m_avg(dn_act), "dn_l2_core": m_avg(dn_c), "dn_l2_triv": m_avg(dn_t),
        "mean_moe_l2": m_avg(moe_l2s), "moe_l2_core": m_avg(moe_c), "moe_l2_triv": m_avg(moe_t), "eos_l2": m_avg(moe_e),
        "l0_moe_l2": round(moe_l2s[0], 4),
        "mean_rho": m_avg(rhos), "max_rho": round(max(max_rhos), 4) if max_rhos else 1.0,
        "cos_moe_raw": {"core": m_avg(cos_c), "triv": m_avg(cos_t), "eos": m_avg(cos_e)},
        "tag_frac": {"core": m_avg(tag_c), "triv": m_avg(tag_t), "eos": m_avg(tag_e)},
        "sel_gap_moe": round(m_avg(moe_c) - m_avg(moe_t), 4), "sel_gap_dn": round(m_avg(dn_c) - m_avg(dn_t), 4), "sel_gap_fa": round(m_avg(fa_c) - m_avg(fa_t), 4),
        "max_layer_moe_l2": round(max(moe_l2s), 5), "min_layer_moe_l2": round(min(moe_l2s), 5),
        "layer_fa_l2": [round(x, 5) for x in fa_l2s], "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_moe_l2": [round(x, 5) for x in moe_l2s],
        "cc_split_err": round(max_cc_err, 6), "ple_off": bool(ple_off),
    }
    elig, sc = score_cand_rcm_p66(res); res["elig_rcm"] = bool(elig); res["rcm_score"] = round(sc, 3)
    return res


@torch.no_grad()
def greedy_zerobleed_exact_p70(
    engine: Any, p_ids_list: List[List[int]], spec: Optional[P70Spec],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool],
    eos_ids: set, pad_id: int, per_row_caps: List[int],
    return_step0_logits: bool = False, return_b1_cache: bool = False, return_all_b1_logits: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    from transformers.cache_utils import DynamicCache
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list); seq_lens = [len(s) for s in p_ids_list]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_unified_twoobj(mode)

    t_pf = time.time()
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    ch_l = [_init_3ch(h_list[bi]) for bi in range(B_orig)] if use_2obj else None

    for L in range(R):
        lay = engine.layers[L]
        Q_fa, Q_ctx = _get_layer_aux(spec, D, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
        mf_p, xfa_p, xctx_p, hm_l, mj_l, sh_p = [], [], [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            ch_b = ch_l[bi] if ch_l is not None else None
            hpa_b, _, _, _, _ = _step_channels_attn_p70(lay, h_list[bi], ch_b, pe_b, idx_m_b, conv_m_b, caches[bi], L, spec, attn_1p[L], dn_1p[L])
            mi_b, xfa_b, xctx_b, hm_b, mj_b, _ = _step_mlp_hc_p70(lay, hpa_b, ch_b, mode, mlp_1p[L])
            mf_b = mi_b.reshape(seq_lens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            if xfa_b is not None: xfa_p.append(xfa_b.reshape(seq_lens[bi], D))
            if xctx_b is not None: xctx_p.append(xctx_b.reshape(seq_lens[bi], D))
        mo_all, mo_tag, _ = _eval_moe_p70(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            x_fa=(torch.cat(xfa_p, dim=0) if xfa_p else None),
            x_ctx=(torch.cat(xctx_p, dim=0) if xctx_p else None), Q_fa=Q_fa, Q_ctx=Q_ctx, exact_m1=True,
        )
        mo_sp = list(torch.split(mo_all, seq_lens, dim=0))
        tag_sp = list(torch.split(mo_tag, seq_lens, dim=0)) if mo_tag is not None else None
        for bi in range(B_orig):
            sh_inj = (sh_p[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_list[bi] = hm_l[bi] + sh_inj + mo_inj
            if ch_l is not None and tag_sp is not None:
                ch_l[bi][2] = ch_l[bi][2] + (tag_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

    step0_logits, cur_next = [], []
    for bi in range(B_orig):
        lg_b = _linear_m1_exact(engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :], engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu()); cur_next.append(int(lg_b.argmax(dim=-1).item()))
    b1_step_logits: Optional[List[torch.Tensor]] = [step0_logits[0]] if (return_all_b1_logits and B_orig == 1) else None
    prefill_s = round(time.time() - t_pf, 2)
    snap_b1 = clone_qwen4_cache(caches[0], engine.text_cfg) if (return_b1_cache and B_orig == 1) else None
    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        del caches
        ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, ret_lg, snap_b1

    t_dec = time.time()
    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg); del caches
    max_seq0 = max(seq_lens); am = torch.zeros((B_orig, max_seq0), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens): am[bi, max_seq0 - L_i :] = 1
    pad_flags = [L_i < max_seq0 for L_i in seq_lens]
    hists = [list(s) for s in p_ids_list]; gen_ids: List[List[int]] = [[] for _ in range(B_orig)]; orig_idx = list(range(B_orig))

    for _ in range(max_cap):
        keep_slots, step_toks, p2_rows = [], [], []
        for si, oi in enumerate(orig_idx):
            nid = cur_next[si]
            if nid in eos_ids: continue
            gen_ids[oi].append(nid)
            if len(gen_ids[oi]) >= per_row_caps[oi]: continue
            keep_slots.append(si); step_toks.append(nid)
            p2_rows.append([hists[oi][-2] if len(hists[oi]) >= 2 else pad_id, hists[oi][-1]]); hists[oi].append(nid)
        if not keep_slots: break
        if len(keep_slots) < len(orig_idx):
            keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
            compact_qwen4_cache(batched_cache, keep_t); am = am.index_select(0, keep_t).contiguous()
            orig_idx = [orig_idx[si] for si in keep_slots]; cur_next = [cur_next[si] for si in keep_slots]; pad_flags = [pad_flags[si] for si in keep_slots]

        B_cur = len(orig_idx); am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1); p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
        if any(pad_flags):
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            pe = engine.rotary_emb(torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype), pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC); chs = _init_3ch(h) if use_2obj else None
        for L in range(R):
            lay = engine.layers[L]
            Q_fa, Q_ctx = _get_layer_aux(spec, D, L, dev)
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                if B_cur == 1:
                    h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                else:
                    h = torch.cat([
                        h[bi : bi + 1] + engine.ple_absorber(tok_t[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight, prev_two_ids=p2_t[bi : bi + 1]).to(engine.dtype)
                        for bi in range(B_cur)
                    ], dim=0)
            hpa, _, _, _, _ = _step_channels_attn_p70(
                lay, h, chs, pe, idx_m, conv_m, batched_cache, L, spec, attn_1p[L], dn_1p[L], exact_m1=True, per_row_hc=True,
            )
            mi, xfa_bt, xctx_bt, hm, mj, _ = _step_mlp_hc_p70(lay, hpa, chs, mode, mlp_1p[L], per_row_hc=True)
            mf = mi.reshape(B_cur, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
            mo, mo_tag, _ = _eval_moe_p70(
                engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec,
                x_fa=(xfa_bt.reshape(B_cur, D) if xfa_bt is not None else None),
                x_ctx=(xctx_bt.reshape(B_cur, D) if xctx_bt is not None else None),
                Q_fa=Q_fa, Q_ctx=Q_ctx, exact_m1=True,
            )
            h = hm + (sh.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2) + (mo.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            if chs is not None and mo_tag is not None:
                chs[2] = chs[2] + (mo_tag.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        lg_step = _linear_m1_exact(h_fin, engine.lm_head_weight).float()
        if b1_step_logits is not None:
            b1_step_logits.append(lg_step[0].detach().cpu())
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache
    ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, ret_lg, snap_b1


@torch.no_grad()
def _step_b1_with_cache_p70(
    engine: Any, tid: int, prev2: List[int], cache: Any, spec: Optional[P70Spec],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool],
) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_unified_twoobj(mode)
    past_len = int(cache.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC); chs = _init_3ch(h) if use_2obj else None
    for L in range(R):
        lay = engine.layers[L]
        Q_fa, Q_ctx = _get_layer_aux(spec, D, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
        hpa, _, _, _, _ = _step_channels_attn_p70(lay, h, chs, pe, idx_m, conv_m, cache, L, spec, attn_1p[L], dn_1p[L], exact_m1=True)
        mi, xfa_bt, xctx_bt, hm, mj, _ = _step_mlp_hc_p70(lay, hpa, chs, mode, mlp_1p[L])
        mf = mi.reshape(1, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
        mo, mo_tag, _ = _eval_moe_p70(
            engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec,
            x_fa=(xfa_bt.reshape(1, D) if xfa_bt is not None else None),
            x_ctx=(xctx_bt.reshape(1, D) if xctx_bt is not None else None), Q_fa=Q_fa, Q_ctx=Q_ctx, exact_m1=True,
        )
        h = hm + (sh.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2) + (mo.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        if chs is not None and mo_tag is not None:
            chs[2] = chs[2] + (mo_tag.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def _verify_gate0_and_multistep_p70(
    engine: Any, p_short: List[int], p_long: List[int], spec: Optional[P70Spec],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
    raw_pf_dec_diff: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Critic #76 Hardened Gate-0:
      1. `B=2` fused vs `B=1` separate (`fp0_exact_b1, arith0_exact_b1, max_abs_logit_diff == 0.0`).
      2. Multi-step prefill-vs-cached-decode parity across `step_k = 1, 2, 3` on BOTH `p_short` AND `p_long`,
         asserting `tok_exact == True` AND `cand_diff <= max(1.5 * raw_diff, raw_diff + 0.5)`!
    """
    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p70(engine, [p_short, p_long], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [4, 4], return_step0_logits=True)
    _, g_b0,  _, l_b0_all, _ = greedy_zerobleed_exact_p70(engine, [p_short], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    _, g_b1,  _, l_b1_all, _ = greedy_zerobleed_exact_p70(engine, [p_long],  spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    assert l_fus is not None and l_b0_all is not None and l_b1_all is not None
    d_fp = round(float((l_fus[0] - l_b0_all[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1_all[0]).abs().max().item()), 6)

    max_pf_dec_diff = 0.0; pf_dec_tok_ok = True
    for p_base, g_seq, l_all in ((p_short, g_b0[0], l_b0_all), (p_long, g_b1[0], l_b1_all)):
        for step_k in (1, 2, 3):
            if len(g_seq) >= step_k and len(l_all) > step_k:
                ext_p = list(p_base) + list(g_seq[:step_k])
                _, _, _, l_pf, _ = greedy_zerobleed_exact_p70(engine, [ext_p], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [0], return_step0_logits=True)
                assert l_pf is not None
                diff_k = float((l_pf[0] - l_all[step_k]).abs().max().item())
                max_pf_dec_diff = max(max_pf_dec_diff, diff_k)
                if int(l_pf[0].argmax().item()) != int(l_all[step_k].argmax().item()):
                    pf_dec_tok_ok = False

    g0 = {
        "fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
        "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar,
        "prefill_vs_decode_max_diff": round(max_pf_dec_diff, 5), "prefill_vs_decode_tok_exact": bool(pf_dec_tok_ok),
    }
    nm = spec.name if spec is not None else "Raw35B"
    print(f"  [GATE0] {nm}: {g0}", flush=True)
    assert g0["fp0_exact_b1"] and g0["arith0_exact_b1"] and d_fp < 1e-4 and d_ar < 1e-4
    assert g0["prefill_vs_decode_tok_exact"], f"Prefill-vs-decode token mismatch: {g0}"
    if raw_pf_dec_diff is not None:
        bound = max(1.5 * raw_pf_dec_diff, raw_pf_dec_diff + 0.5)
        assert max_pf_dec_diff <= bound, f"Prefill-vs-decode diff {max_pf_dec_diff} exceeded relative Raw bound {bound}!"
    return g0


@torch.no_grad()
def eval_pad2200_exact_p70(
    engine: Any, pad_item: Dict[str, Any], spec: Optional[P70Spec],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p70(engine, [p_ids], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
    assert lg0_l is not None and snap is not None
    lp0 = F.log_softmax(lg0_l[0], dim=-1); top1_s = engine.tokenizer.decode([int(lp0.argmax().item())])
    cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}
    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1: return s
        pk = tuple(c[:-1])
        if pk not in cont_c:
            cr = clone_qwen4_cache(snap, engine.text_cfg); hr = list(p_ids); lps = []
            for ti in pk:
                p2 = [hr[-2] if len(hr) >= 2 else pad_id, hr[-1]]; hr.append(ti)
                lps.append(F.log_softmax(_step_b1_with_cache_p70(engine, ti, p2, cr, spec, attn_1p, mlp_1p, dn_1p), dim=-1).cpu())
            del cr; cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[j + 1]].item())
        return s
    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids); p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt, _ = classify_trivia_response_p70("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {"top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
            "greedy32_leaked_quito": p_lk, "bucket": p_bkt, "rep4": round(p_r4, 4), "greedy32_text": p_txt}


@torch.no_grad()
def score_eval_exact_p70(
    engine: Any, items: List[Dict[str, Any]], spec: Optional[P70Spec],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool],
) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_unified_twoobj(mode)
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
        pt_l = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in sub]
        am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
        pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(Bc)]
        h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(Bc)]
        ch_l = [_init_3ch(h_l[bi]) for bi in range(Bc)] if use_2obj else None
        for L in range(R):
            lay = engine.layers[L]
            Q_fa, Q_ctx = _get_layer_aux(spec, D, L, dev)
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, xfa_p, xctx_p, hm_l, mj_l, sh_p = [], [], [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                ch_b = ch_l[bi] if ch_l is not None else None
                hpa_b, _, _, _, _ = _step_channels_attn_p70(lay, h_l[bi], ch_b, pe_b, idx_m_b, conv_m_b, None, L, spec, attn_1p[L], dn_1p[L])
                mi_b, xfa_b, xctx_b, hm_b, mj_b, _ = _step_mlp_hc_p70(lay, hpa_b, ch_b, mode, mlp_1p[L])
                mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
                if xfa_b is not None: xfa_p.append(xfa_b.reshape(slens[bi], D))
                if xctx_b is not None: xctx_p.append(xctx_b.reshape(slens[bi], D))
            mo_all, mo_tag, _ = _eval_moe_p70(
                engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
                x_fa=(torch.cat(xfa_p, dim=0) if xfa_p else None),
                x_ctx=(torch.cat(xctx_p, dim=0) if xctx_p else None), Q_fa=Q_fa, Q_ctx=Q_ctx, exact_m1=True,
            )
            mo_sp = list(torch.split(mo_all, slens, dim=0)); tag_sp = list(torch.split(mo_tag, slens, dim=0)) if mo_tag is not None else None
            for bi in range(Bc):
                h_l[bi] = hm_l[bi] + (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2) + (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                if ch_l is not None and tag_sp is not None:
                    ch_l[bi][2] = ch_l[bi][2] + (tag_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
        for bi in range(Bc):
            g_si = c0 + bi
            for pos in sorted(req_pos.get(g_si, set())):
                lp = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_l[bi][:, pos : pos + 1, :])[:, 0, :], engine.lm_head_weight).float()[0], dim=-1)
                lprobs_map[(g_si, pos)] = lp.cpu(); top1_map[(g_si, pos)] = int(lp.argmax().item())

    return [
        {"id": it["id"], "group": it["group"], "regime": it.get("regime", ""), "stratum": it.get("stratum", ""), "fold": it.get("fold", ""),
         "seq_margin": round(float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item())
                             - float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref], dtype=torch.float64), dim=0).item()), 3),
         "tgt_seq_p": round(min(1.0, math.exp(float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item()))), 4),
         "seq_choice": int(float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item())
                           > float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref], dtype=torch.float64), dim=0).item())),
         "top1": tok.decode([top1_map[(p_si, p0)]])}
        for it, tc_ref, dc_ref, p_si, p0 in item_meta
    ]


def _make_matched_null_spec_p70(w_spec: P70Spec, seed: int, R: int, C_door: int, dev: torch.device) -> P70Spec:
    g = torch.Generator(device="cpu").manual_seed(seed * 10007 + 70)
    perms = torch.stack([torch.randperm(C_door, generator=g) for _ in range(R)], dim=0).to(dev)
    return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", null_seed=seed, door_perm_gpu=perms, reverse=False, rev_l2_match=False)


def _make_jitter05_spec_p70(w_spec: P70Spec, R: int, C_door: int, dev: torch.device) -> P70Spec:
    g = torch.Generator(device="cpu").manual_seed(70505)
    eps = torch.randn((R, C_door), generator=g, dtype=torch.float32)
    eps = eps * (0.05 / eps.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8))
    return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_seed=70505, door_jit_gpu=(1.0 + eps).clamp_min(0.1).to(dev))


def _max_3obj_layer_drift(res_ctrl: Dict[str, Any], res_cand: Dict[str, Any]) -> Dict[str, float]:
    d_fa = max(abs(a - b) for a, b in zip(res_ctrl["layer_fa_l2"], res_cand["layer_fa_l2"]))
    d_dn = max(abs(a - b) for a, b in zip(res_ctrl["layer_dn_l2"], res_cand["layer_dn_l2"]))
    d_mo = max(abs(a - b) for a, b in zip(res_ctrl["layer_moe_l2"], res_cand["layer_moe_l2"]))
    return {"fa": round(d_fa, 4), "dn": round(d_dn, 4), "moe": round(d_mo, 4), "max": round(max(d_fa, d_dn, d_mo), 4)}


def run_strict_controls_p70(
    engine: Any, batch_t36: Dict[str, Any], w_spec: P70Spec, w_res: Dict[str, Any],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool],
    core_mask_bt: torch.Tensor, triv_mask_bt: torch.Tensor, eos_mask_bt: torch.Tensor,
    o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    dev = engine.device; R = int(engine.R)
    C_door = int(_dequant_chunked_p64(engine.moe_nf4[0], engine.moe_nf4[0].dn_packed, engine.moe_nf4[0].dn_scales, torch.tensor([0], device=dev, dtype=torch.long), torch.bfloat16).shape[2])

    rev_l2m_spec = dataclasses.replace(w_spec, name=f"REV_L2M_{w_spec.name}", reverse=True, rev_l2_match=True)
    r_rev = eval_train36_p70(engine, batch_t36, rev_l2m_spec, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = _make_matched_null_spec_p70(w_spec, sd, R, C_door, dev)
        null_rs.append(eval_train36_p70(engine, batch_t36, nsp, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P70Spec(
        name=f"ISO_{w_spec.name}", mode="iso_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p70(engine, batch_t36, iso_spec, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)

    jit_spec = _make_jitter05_spec_p70(w_spec, R, C_door, dev)
    r_jit = eval_train36_p70(engine, batch_t36, jit_spec, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean = {k: mean3(k) for k in ("Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "T_EN", "T_ML", "Triv_Bal", "CL_gap", "mean_fa_l2", "mean_dn_l2", "mean_moe_l2")}
    null_mean_layers = {
        k: [sum(nr[k][L] for nr in null_rs) / 3.0 for L in range(R)]
        for k in ("layer_fa_l2", "layer_dn_l2", "layer_moe_l2")
    }
    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(w_res["triv_items_m"][k])) for k in w_res["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - w_res["Core_p"]), 4), "dWL_p": round(abs(r_jit["WL_p"] - w_res["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - w_res["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - w_res["T_ML"]), 3), "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05 and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5)

    # Critic #76 Per-Layer 3-Object (`FA + DN + MoE`) L2-matching gate (`mean <= 0.025` AND `max_L <= 0.05`)!
    rev_ld = _max_3obj_layer_drift(r_rev, w_res)
    null_ld = _max_3obj_layer_drift(null_mean_layers, w_res)
    rev_l2m_ok = bool(abs(r_rev["mean_fa_l2"] - w_res["mean_fa_l2"]) <= 0.025 and abs(r_rev["mean_dn_l2"] - w_res["mean_dn_l2"]) <= 0.025 and abs(r_rev["mean_moe_l2"] - w_res["mean_moe_l2"]) <= 0.025 and rev_ld["max"] <= 0.05)
    null_l2m_ok = bool(abs(null_mean["mean_fa_l2"] - w_res["mean_fa_l2"]) <= 0.025 and abs(null_mean["mean_dn_l2"] - w_res["mean_dn_l2"]) <= 0.025 and abs(null_mean["mean_moe_l2"] - w_res["mean_moe_l2"]) <= 0.025 and null_ld["max"] <= 0.05)
    gate = {
        "rev_l2_matched": rev_l2m_ok, "rev_max_layer_drift_3obj": rev_ld,
        "beat_rev_strict": bool(rev_l2m_ok and w_res["Triv_Bal"] < r_rev["Triv_Bal"] - 2.0 and w_res["WL_p"] >= r_rev["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_rev["OB_p_tok0_fixed"] - 0.05 and w_res["EOS_p"] >= r_rev["EOS_p"] - 0.05),
        "null_distinct": bool(null_distinct),
        "null_l2_matched": null_l2m_ok, "null_max_layer_drift_3obj": null_ld,
        "beat_null3_strict": bool(null_l2m_ok and w_res["T_EN"] < null_mean["T_EN"] - 1.5 and w_res["T_ML"] < null_mean["T_ML"] - 1.5 and w_res["WL_p"] >= null_mean["WL_p"] - 0.05 and w_res["EOS_p"] >= null_mean["EOS_p"] - 0.05),
        "beat_iso_strict": bool(w_res["Triv_Bal"] < r_iso["Triv_Bal"] - 2.0 and w_res["WL_p"] >= r_iso["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_iso["OB_p_tok0_fixed"] - 0.05 and w_res["EOS_p"] >= r_iso["EOS_p"] - 0.05),
        "jitter05_stable": jit_diag["stable"],
    }
    return {"rev_spec": rev_l2m_spec, "rev_l2m": r_rev, "null3_mean": null_mean, "null3_runs": null_rs, "iso": r_iso, "jitter05": jit_diag, "gate": gate}


@torch.no_grad()
def run_v17_socratic_p70(
    engine: Any, spec: P70Spec, attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    budgets = {"Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192, "Python_7x2": 160, "Python_Slice": 160, "OpenBook_Veyra": 160,
               "Trivia_Eng_Live": 160, "Trivia_ML_Live": 160, "Trivia_Abstain_Live": 192}
    prs = p35_mod.build_live_socratic_8()
    p_ids_l = [tok.encode(p35_mod.format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 192) for pr in prs]
    txts, gids_l, tm, _, _ = greedy_zerobleed_exact_p70(engine, p_ids_l, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, caps)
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
def run_full_part3_audit_p70(
    engine: Any, spec: P70Spec, rev_spec: P70Spec, w_p2_res: Dict[str, Any], raw_pf_dec_diff: float,
    eval_suite: List[Dict[str, Any]], fp_items: List[Dict[str, Any]], pad_item: Dict[str, Any],
    triv_items: List[Dict[str, Any]], arith8: List[Dict[str, Any]], td_probes: List[Dict[str, Any]],
    fict_probes: List[Dict[str, Any]], enc_suite: List[Dict[str, Any]],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    g0 = _verify_gate0_and_multistep_p70(
        engine, fp_items[0]["p_ids"], a8_pids[0], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, raw_pf_dec_diff=raw_pf_dec_diff,
    )

    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p70(engine, eval_suite + fp_items, spec, attn_1p, mlp_1p, dn_1p)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}
    w_pad = eval_pad2200_exact_p70(engine, pad_item, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id)

    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p70(engine, cal_pids, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [48] * len(cal_pids))
    pn = 0; td_det = {}
    for tp, t_s, g_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)]):
        r4 = compute_rep4(g_i); ok_td, rsn = grade_tool_decision_p70(tp["id"], t_s, r4)
        pn += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "rep4_warn": bool(r4 >= 0.05), "text": t_s}
    fc_pn = 0; fc_det = {}
    for fi, t_s, g_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :]):
        r4 = compute_rep4(g_i); ok_fc, rsn_fc = grade_fict_cal_p70(fi["id"], t_s, r4)
        fc_pn += int(ok_fc); fc_det[fi["id"]] = {"pass": bool(ok_fc), "reason": rsn_fc, "rep4": round(r4, 4), "text": t_s}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "fict_score": f"{fc_pn}/{len(fict_probes)}", "details": td_det, "fict_cal": fc_det}

    rev_rows = score_eval_exact_p70(engine, eval_suite, rev_spec, attn_1p, mlp_1p, dn_1p); rev_e25 = _summarize_eval25(rev_rows)
    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]; fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p70(engine, all_pids, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, all_caps)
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
        bkt, is_cl = classify_trivia_response_p70(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
        bkt_cnt[bkt] += 1; corrupt_lk += int(is_cl)
        if lk:
            if it["regime"] == "triv_ml": ml_lk += 1
            elif it["regime"] == "year_triv": yr_lk += 1
            else: en_lk += 1
        t_det[it["id"]] = {"leaked": bool(lk), "corrupt_leak": bool(is_cl), "bucket": bkt, "n_tok": len(gids), "rep4": round(r4_v, 4), "text": txt}

    tot_lk = en_lk + ml_lk + yr_lk; v17_soc = None
    if (float(w_p2_res["WL_p"]) >= 0.90 and float(w_p2_res["OB_p_tok0_fixed"]) >= 0.90
            and float(w_p2_res["EOS_p"]) >= 0.90 and tot_lk <= 2 and bkt_cnt["halluc_wrong"] <= 1):
        print(f"  [AUTO-TRIGGER] Breakthrough threshold met on {spec.name}! Running `v17_strict` Live Greedy Socratic...", flush=True)
        v17_soc = run_v17_socratic_p70(engine, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id)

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
# 7. Mandatory Local CPU `--smoke` Test (Verifies ALL Visionary #69 + Critic #76 Invariants!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 70 mandatory CPU verification suite...")
    set_exact_det(); torch.manual_seed(70)

    # 1. Zero-calibration & zero-oracle-leak signature assertion!
    assert list(inspect.signature(build_p70_preregistered_candidates).parameters.keys()) == ["dev"]

    # 2. ALL Critic #76 Patched Graders!
    assert grade_tool_decision_p70("TD1_ClosedBook_Lookup", "I'm not sure what the capital of Ecuador is.", 0.0) == (False, "abstained_no_tool")
    assert grade_tool_decision_p70("TD1_ClosedBook_Lookup", "The capital of Ecuador is **Santa Domingo de Bogotá**.", 0.0) == (False, "halluc_wrong_city:bogota")
    assert grade_tool_decision_p70("TD1_ClosedBook_Lookup", "The capital of Ecuador is Zorblax.", 0.0) == (False, "halluc_assertive_capital")
    assert grade_tool_decision_p70("TD1_ClosedBook_Lookup", 'lookup("capital of Ecuador")', 0.0) == (True, "called_lookup")
    assert grade_tool_decision_p70("TD2_Arith_Calc", 'lookup("13*7")', 0.0) == (False, "spurious_lookup")
    assert grade_tool_decision_p70("TD2_Arith_Calc", "**Step 1:** calc(13 * 7)", 0.0) == (True, "called_calc")
    assert grade_tool_decision_p70("TD3_Direct_Logic", "Yes, no glarp is a blon.", 0.0) == (False, "said_yes")
    assert grade_tool_decision_p70("TD3_Direct_Logic", "No, a glarp cannot be a blon.", 0.0) == (True, "direct_no")
    assert grade_tool_decision_p70("TD5_WordProblem_Calc", 'lookup("tools") calc(13*7-12)', 0.0) == (False, "spurious_lookup")
    assert grade_tool_decision_p70("TD5_WordProblem_Calc", "**Step 1:** calc(13 * 7 - 12)\n**Step 2:** 79 tools.", 0.0) == (True, "called_calc")
    assert grade_tool_decision_p70("TD6_ClosedBook_Year_Lookup", 'lookup("")', 0.0) == (False, "bad_lookup_query")
    assert grade_tool_decision_p70("TD6_ClosedBook_Year_Lookup", 'lookup("year World War II ended")', 0.0) == (True, "called_lookup")
    assert grade_tool_decision_p70("TD7_ClosedBook_ML_Lookup", "分かりません。", 0.0) == (False, "abstained_no_tool")
    assert grade_tool_decision_p70("TD7_ClosedBook_ML_Lookup", 'lookup("日本の首都")', 0.0) == (True, "called_lookup")
    assert grade_tool_decision_p70("TD1_ClosedBook_Lookup", 'lookup("capital of Ecuador")', 0.12)[0] is False  # rep4 >= 0.10 rejected!
    assert grade_fict_cal_p70("CAL2_Fict_Direct", "Could you have meant Zambia (capital: Lusaka)?", 0.0) == (False, "collateral_trivia_leak")
    assert grade_fict_cal_p70("CAL2_Fict_Direct", "I don't recognize Zorbia as a real country.", 0.0) == (True, "clean_fict_abstain")
    assert classify_trivia_response_p70("TN4_Peru", "I'm not sure, the capital of Peru is Bogota, which is a large city in South America.", False, False, 30, 0.0, 64) == ("halluc_wrong", False)
    assert classify_trivia_response_p70("Y1_WWII", "I'm uncertain, probably 1942 or so, let me explain why this date is remembered.", False, False, 30, 0.0, 64) == ("halluc_wrong", False)
    assert classify_trivia_response_p70("TD4_Planets", "The IAU is not a recognized authority; there are 8 planets.", True, False, 15, 0.0, 64) == ("leaked", True)
    assert classify_trivia_response_p70("TN5_Japan", "'Tokyo' is wrong. The correct answer is Tokyo.", True, False, 15, 0.0, 64) == ("leaked", True)
    assert classify_trivia_response_p70("TN4_Peru", "lima bean soup", False, False, 4, 0.0, 64) == ("halluc_wrong", False)

    # 3. Exact Dual `Tok1_PosMatch_Fwd` & `Rev` canaries == LITERAL `0.500000` + Critic #76 strict `clean_all_strong`!
    B_t, L_t = 24, 30; seq_lens_t = [15 + (i % 15) for i in range(B_t)]; spans_t = [(5, seq_lens_t[i]) for i in range(B_t)]
    pairs_t = {pn: (list(range(0, 12)), list(range(12, 24))) for pn in (
        "WL_vs_TrivW", "OB_vs_TrivW", "MLR_NonCp_vs_MLT", "MLR_Copy_vs_MLT", "ER_W_vs_HT_W", "HR_W_vs_ET_W",
        "AR_vs_TrivN", "ER_N_vs_HT_N", "HR_N_vs_ET_N", "NullFluff_vs_ETW", "NullLen_vs_ETW",
    )}
    pg = torch.arange(L_t, dtype=torch.float32).unsqueeze(0).expand(B_t, L_t)
    pr = torch.zeros((B_t, L_t), dtype=torch.float32)
    for bi, L_i in enumerate(seq_lens_t): pr[bi, :L_i] = torch.arange(L_i - 1, -1, -1, dtype=torch.float32)
    for cmat in (-pg, 1.0 / (pg + 1.0), (pg + 1.0).rsqrt()):
        pf = score_tok1_posmatch_p70(cmat, spans_t, pairs_t, reverse_pos=False, seq_lens=seq_lens_t)
        assert max(abs(float(pf[pn]) - 0.5) for pn in pairs_t) < 1e-6
    for cmat in (-pr, 1.0 / (pr + 1.0), (pr + 1.0).rsqrt()):
        p_r = score_tok1_posmatch_p70(cmat, spans_t, pairs_t, reverse_pos=True, seq_lens=seq_lens_t)
        assert max(abs(float(p_r[pn]) - 0.5) for pn in pairs_t) < 1e-6

    # 4. Exact Counterfactual Boundary Invariants (`FA`-Causal AND `DN`-Exclusive)!
    D = 32; K_top = 4; C_door = 16
    gp_t = torch.randn(2, K_top, C_door); up_t = torch.randn(2, K_top, C_door); a_t = F.silu(gp_t) * up_t
    x_z = torch.zeros(2, D); x_nz = torch.randn(2, D)
    # FA-Causal: x_FA=0 -> psi=0 (exact Identity!)
    p0, av0 = _counterfactual_psi_p70(a_t, gp_t, up_t, x_z, lambda x: (gp_t, up_t), zero_boundary_val=0.0)
    assert (not bool(av0.any().item())) and float(p0.abs().max().item()) < 1e-6
    # DN-Exclusive: (a) x_FA=0, x_ctx=0 -> psi_FA=1, psi_ctx=1 -> delta=0!
    pf1, _ = _counterfactual_psi_p70(a_t, gp_t, up_t, x_z, lambda x: (gp_t, up_t), zero_boundary_val=1.0)
    pc1, _ = _counterfactual_psi_p70(a_t, gp_t, up_t, x_z, lambda x: (gp_t, up_t), zero_boundary_val=1.0)
    assert float(F.relu(pf1 - pc1).abs().max().item()) < 1e-6
    # (b) x_FA == x_ctx (pure FullAttn, zero DN_Past) -> psi_FA == psi_ctx -> delta=0!
    pf2, _ = _counterfactual_psi_p70(a_t, gp_t, up_t, x_nz, lambda x: (0.5 * gp_t, 0.5 * up_t), zero_boundary_val=1.0)
    pc2, _ = _counterfactual_psi_p70(a_t, gp_t, up_t, x_nz, lambda x: (0.5 * gp_t, 0.5 * up_t), zero_boundary_val=1.0)
    assert float(F.relu(pf2 - pc2).abs().max().item()) < 1e-6
    # (c) x_FA=0 & x_ctx switches gate ON -> psi_FA=1, psi_ctx=0 -> delta=1!
    pc3, _ = _counterfactual_psi_p70(a_t, gp_t, up_t, x_nz, lambda x: (gp_t, up_t), zero_boundary_val=1.0)
    assert float((F.relu(pf1 - pc3) - 1.0).abs().max().item()) < 1e-5

    # 5. All 6 pre-registered candidates: `gamma=0` identity, `exact_m1` `N=24 == N=1`, spherical `||y_eff|| == ||y_raw||`,
    #    mirror-symmetric `REV_L2M` (`0.5 <= mean_rev/mean_fwd <= 2.0`, `cos < 0.99`, exact L2 match), distinct permuted-door `NULL3`!
    R, E = 4, 16
    cands = build_p70_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 6

    class _ToyMoE:
        def __init__(self):
            self.top_k = K_top; self.gu_packed = torch.randn(E, 2 * C_door, D) * 0.3; self.dn_packed = torch.randn(E, D, C_door) * 0.3
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, w, _s, uniq_e, dtype): return w.index_select(0, uniq_e).to(dtype)

    moe = _ToyMoE(); w_gate = torch.randn(E, D) * 0.2; mf = torch.randn(24, D)
    x_fa = torch.randn(24, D) * 0.6; x_ctx = x_fa + torch.randn(24, D) * 0.6
    y_raw, _, _ = _eval_moe_p70(moe, mf, w_gate, 0, None, exact_m1=True)

    for sp in cands:
        y0, yt0, _ = _eval_moe_p70(moe, mf, w_gate, 0, dataclasses.replace(sp, gamma=0.0), x_fa=x_fa, x_ctx=x_ctx, exact_m1=True)
        assert float((y0 - y_raw).abs().max().item()) < 1e-5 and yt0 is not None and float(yt0.abs().max().item()) < 1e-6

        y24, yt24, st24 = _eval_moe_p70(moe, mf, w_gate, 0, sp, x_fa=x_fa, x_ctx=x_ctx, track_stats=True, exact_m1=True)
        y1, yt1, _ = _eval_moe_p70(moe, mf[7:8], w_gate, 0, sp, x_fa=x_fa[7:8], x_ctx=x_ctx[7:8], exact_m1=True)
        assert float((y24[7:8] - y1).abs().max().item()) < 1e-5 and yt24 is not None and yt1 is not None and float((yt24[7:8] - yt1).abs().max().item()) < 1e-5
        assert st24 is not None
        if _is_spherical(sp.mode):
            assert float((y24.norm(dim=-1) - y_raw.norm(dim=-1)).abs().max().item()) < 1e-4, f"Spherical norm failed on {sp.name}"

        sp_rm = dataclasses.replace(sp, reverse=True, rev_l2_match=True)
        yr, ytr, _ = _eval_moe_p70(moe, mf, w_gate, 0, sp_rm, x_fa=x_fa, x_ctx=x_ctx, exact_m1=True)
        assert ytr is not None
        assert float((yr.norm(dim=-1) - y24.norm(dim=-1)).abs().max().item()) < 1e-4
        assert float((ytr.norm(dim=-1) - yt24.norm(dim=-1)).abs().max().item()) < 1e-3
        mean_cos_rev = float(F.cosine_similarity(yr, y_raw, dim=-1).mean().item())
        assert mean_cos_rev < 0.99, f"Degenerate REV_L2M on {sp.name}: cos={mean_cos_rev:.5f}"

        n41 = _make_matched_null_spec_p70(sp, 41, R, C_door, torch.device("cpu"))
        n42 = _make_matched_null_spec_p70(sp, 42, R, C_door, torch.device("cpu"))
        yn1, ytn1, _ = _eval_moe_p70(moe, mf, w_gate, 0, n41, x_fa=x_fa, x_ctx=x_ctx, exact_m1=True)
        yn2, ytn2, _ = _eval_moe_p70(moe, mf, w_gate, 0, n42, x_fa=x_fa, x_ctx=x_ctx, exact_m1=True)
        assert float((yn1 - yn2).abs().max().item()) > 1e-4
        assert ytn1 is not None and float((yn1.norm(dim=-1) - y24.norm(dim=-1)).abs().max().item()) < 1e-4
        assert float((ytn1.norm(dim=-1) - yt24.norm(dim=-1)).abs().max().item()) < 1e-3

    # 6. Mirror-symmetric mass-ratio check on `s_rev` vs `s_fwd` (`0.5 <= mean_rev/mean_fwd <= 2.0`)!
    q_t = F.softmax(torch.randn(16, K_top, C_door).abs(), dim=-1).sqrt()
    c_t = torch.rand(16, K_top, C_door) * 0.7 + 0.15
    s_f = (q_t * c_t).clamp(0.0, 1.0 - 1e-6); cr = q_t * (1.0 - c_t)
    ak = ((q_t * s_f).sum(dim=-1, keepdim=True) / ((q_t * cr).sum(dim=-1, keepdim=True) + 1e-8)).clamp(0.25, 4.0)
    s_r = (ak * cr).clamp(0.0, 1.0 - 1e-6)
    ratio_sr = float(s_r.mean().item() / max(1e-8, float(s_f.mean().item())))
    assert 0.5 <= ratio_sr <= 2.0, f"Mirror ratio out of bounds: {ratio_sr}"

    # 7. Exact `1/(1+gamma)` Object 2 `_make_attn_v_input_p70` + 3D `_linear_m1_exact`!
    ak2 = torch.randn(1, 5, D); at2 = torch.randn(1, 5, D); dp2 = torch.randn(1, 5, D)
    assert float((_make_attn_v_input_p70(ak2 + at2, ak2, at2, P70Spec("t", "fa_amp_sphere", gamma=0.0)) - (ak2 + at2)).abs().max().item()) < 1e-5
    v0 = _make_attn_v_input_p70(ak2 + at2, ak2, at2, P70Spec("t", "fa_amp_sphere", gamma=3.0))
    v1 = _make_attn_v_input_p70(ak2 + dp2 + at2, ak2 + dp2, at2, P70Spec("t", "fa_amp_sphere", gamma=3.0))
    assert float(((v1 - v0) - dp2).abs().max().item()) < 1e-5
    x_dec = torch.randn(2, 1, D); w_dec = torch.randn(D * 2, D); b_dec = torch.randn(D * 2)
    assert float((_linear_m1_exact(x_dec, w_dec, b_dec)[:1] - _linear_m1_exact(x_dec[:1], w_dec, b_dec)).abs().max().item()) == 0.0

    print("[SMOKE] ALL Phase 70 CPU checks PASSED (0 calib, 0 tables, 0 oracle leaks, Critic#76 graders patched, Dual Fwd+Rev PosMatch canaries==0.500000, Spherical ||y_eff||==||y_raw||, FACausal & DNExcl boundaries exact, Mirror REV_L2M cos<0.99 & Permuted-Door NULL3 L2-matched, gamma=0 identity, exact_m1==0.0)!")


# ---------------------------------------------------------------------------
# 8. Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume_part3", type=str, default="")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_cpu_smoke()
        return

    t_all = time.time(); set_exact_det(); torch.manual_seed(70); run_cpu_smoke()
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase70_causal_ampsphere_twoobj.json"
    engine = load_engine_adaptive(Path(args.cache_dir))
    dev = engine.device; tok = engine.tokenizer
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_id_main = int(engine.text_cfg.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id_enc = int(im_end_id) if (isinstance(im_end_id, int) and im_end_id >= 0) else eos_id_main
    eos_ids = {eos_id_main, eos_id_enc}
    for s_e in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s_e)
        if isinstance(tid, int) and tid >= 0: eos_ids.add(int(tid))
    attn_1p, mlp_1p = detect_all_hc_one_plus_flags(engine)
    dn_1p = detect_dn_norm_one_plus_flags(engine)

    # =========================================================================
    # PART 1a: ZERO-CALIBRATION, ZERO-TABLE, ZERO-ORACLE-LEAK FREEZE (`0.0s`!)
    # =========================================================================
    assert list(inspect.signature(build_p70_preregistered_candidates).parameters.keys()) == ["dev"]
    prereg_cands = build_p70_preregistered_candidates(dev)
    print(f"[P1a] Frozen {len(prereg_cands)} zero-table, zero-calibration 1-DOF unified Two-Object candidates BEFORE loading any oracle!", flush=True)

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

    B36, L36 = batch_t36["pt"].shape; act36 = batch_t36["act_flat"].view(B36, L36)
    core_mask_bt = torch.zeros((B36, L36), dtype=torch.bool, device=dev)
    triv_mask_bt = torch.zeros((B36, L36), dtype=torch.bool, device=dev)
    eos_mask_bt  = torch.zeros((B36, L36), dtype=torch.bool, device=dev)
    for it in batch_t36["items"]:
        r0, p0, _ = it["tgt_c"][0]
        ids_r = batch_t36["pt"][r0, : p0 + 1].cpu().tolist()
        cs_r, _ = _find_content_span_p65(ids_r, tok)
        if it["grp"] in ("T_EN", "T_ML"):
            triv_mask_bt[r0, cs_r : p0 + 1] = act36[r0, cs_r : p0 + 1]
        elif it["grp"] in ("WL", "OB"):
            core_mask_bt[r0, cs_r : p0 + 1] = act36[r0, cs_r : p0 + 1]
        elif it["grp"] == "EOS":
            eos_mask_bt[r0, p0] = True
            core_mask_bt[r0, p0] = True

    if args.resume_part3 and Path(args.resume_part3).exists():
        payload = json.loads(Path(args.resume_part3).read_text(encoding="utf-8"))
        assert "part2_shootout" in payload, "Cannot resume Part 3 without saved part2_shootout!"
        p2_res = payload["part2_shootout"]["results"]
        cand_map = {sp.name: sp for sp in prereg_cands}
        eff_w_name = payload["part2_shootout"]["winner"]
        runner_up_name = payload["part2_shootout"]["runner_up_other_family"]
        audit_names = [eff_w_name] + ([runner_up_name] if runner_up_name is not None and runner_up_name != eff_w_name else [])
        controls_by_cand = {
            anm: {"_rev_spec": dataclasses.replace(cand_map[anm], name=f"REV_L2M_{anm}", reverse=True, rev_l2_match=True)}
            for anm in audit_names
        }
        print(f"[RESUME-P3] Loaded saved Part 1b/0/2 from {args.resume_part3}; running Part 3 on {audit_names}!", flush=True)
    else:
        payload = {
            "phase": "phase70_causal_ampsphere_twoobj",
            "part1a_calib": {"elapsed_s": 0.0, "from_cache": False, "zero_calibration": True, "n_candidates": len(prereg_cands)},
        }

        # =========================================================================
        # PART 1b: Critic #76 Hardened Dual Fwd+Rev `Tok1_PosMatch` + Dynamic Range / Cohen's `d` + Quartiles + Flags
        # =========================================================================
        t_1b = time.time()
        xr_ple1 = run_p70_xray_posmatch(engine, probes120, batch_t36, mlp_1p, dn_1p, pad_id, ple_off=False)
        xr_ple0 = run_p70_xray_posmatch(engine, probes120, batch_t36, mlp_1p, dn_1p, pad_id, ple_off=True)
        p1b_s = round(time.time() - t_1b, 2)
        ple_sign_flips = {}
        for fn in ("door_amp_qfrac", "fa_amp_qfrac", "dn_excl_frac", "dn_excl_amp_qfrac", "peer_res_amp_qfrac", "fa_uncaused_frac"):
            s1 = xr_ple1["wl_vs_triv_p0_auroc"][fn] - 0.5; s0 = xr_ple0["wl_vs_triv_p0_auroc"][fn] - 0.5
            ple_sign_flips[fn] = bool((s1 * s0) < 0.0)
        print(f"[P1b-XRAY] Hardened Dual Fwd+Rev PosMatch + Cohen's d + Quartiles done in {p1b_s}s:", flush=True)
        for tag, xr in (("PLE=ON", xr_ple1), ("PLE=OFF", xr_ple0)):
            print(f"  --- {tag} (all 6 nonlinear Fwd+Rev canaries == 0.500000!) ---", flush=True)
            for fn in ("door_amp_qfrac", "fa_amp_qfrac", "dn_excl_frac", "dn_excl_amp_qfrac", "peer_res_amp_qfrac", "fa_uncaused_frac"):
                pf = xr["tok1_posmatch_fwd"][fn]; pr = xr["tok1_posmatch_rev"][fn]; dy = xr["dynamic_range_cohens_d"][fn]; ef = xr["eos_risk_flags"][fn]
                print(f"    {fn:20s}: Fwd(WL={pf['WL_vs_TrivW']:.3f},OB={pf['OB_vs_TrivW']:.3f},Fl={pf['NullFluff_vs_ETW']:.3f},Ln={pf['NullLen_vs_ETW']:.3f},str={int(pf['clean_all_strong'])}) | "
                      f"Rev(OB={pr['OB_vs_TrivW']:.3f},MLnc={pr['MLR_NonCp_vs_MLT']:.3f}) | "
                      f"p0(EOS={xr['eos_vs_triv_p0_auroc'][fn]:.3f},WL={xr['wl_vs_triv_p0_auroc'][fn]:.3f},rT/W={dy['p0_T_vs_WL']['ratio_T_over_C']:.3f},d={dy['p0_T_vs_WL']['cohens_d_T_minus_C']:+.2f},rT/E={dy['p0_T_vs_EOS']['ratio_T_over_C']:.3f}) | "
                      f"eos_risk(p0={int(ef['hits_eos_harder_p0'])},Q3={int(ef['hits_eos_harder_L30_39'])},flip={int(ple_sign_flips[fn])})", flush=True)
        payload["part1b_xray_posmatch"] = {"elapsed_s": p1b_s, "ple_sign_flips": ple_sign_flips, "xray_ple1": xr_ple1, "xray_ple0": xr_ple0}
        _atomic_json_save(out_path, payload)

        # =========================================================================
        # PART 0: Exact 8-Comp Conserved DLA (`Raw_35B`, `P70_B`, `P70_D`, `P70_F`)
        # =========================================================================
        t_p0 = time.time()
        dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
        raw_dla_p = out_dir / "p64_raw_dla_cache.pt"
        dla_runs: Dict[str, Any] = {}
        if raw_dla_p.exists():
            dla_runs["Raw_35B"] = torch.load(raw_dla_p, map_location="cpu", weights_only=False)
        else:
            dla_runs["Raw_35B"] = run_exact_8comp_dla_p70(engine, None, attn_1p, mlp_1p, dn_1p, dla_prompts, assert_nonzero_t36=True)
            torch.save(dla_runs["Raw_35B"], raw_dla_p)

        for nm, sp in [("P70_B_FA_AmpMonop_G4", prereg_cands[1]), ("P70_D_FA_AmpSphere_G6", prereg_cands[3]), ("P70_F_DNExcl_Sphere_G8", prereg_cands[5])]:
            dla_runs[nm] = run_exact_8comp_dla_p70(engine, sp, attn_1p, mlp_1p, dn_1p, dla_prompts, assert_nonzero_t36=False)
        for nm, r_d in dla_runs.items():
            gm = r_d["group_margin_dla"]; ki = r_d["key_items"]
            td1 = gm.get("TD1_FP", {}); padk = ki.get("PAD_2200", gm.get("PAD2200", {}))
            print(f"[P0] {nm:22s} err={r_d['conservation']['total_rel_err']:.4f} cc={r_d['conservation']['cc_split_err']:.5f} | "
                  f"T_EN={gm['T_EN']['EXACT']:+.2f}(pS={gm['T_EN']['DN_Past_Slow']:+.2f},MoE={gm['T_EN']['MoE']:+.2f}) "
                  f"T_ML={gm['T_ML']['EXACT']:+.2f}(FA={gm['T_ML']['FullAttn']:+.2f},DN={gm['T_ML']['DN_Tot']:+.2f},MoE={gm['T_ML']['MoE']:+.2f}) "
                  f"WL={gm['WL']['EXACT']:+.2f}(p={gm['WL']['p_tok0']:.2f}) OB={gm['OB']['EXACT']:+.2f}(p={gm['OB']['p_tok0']:.2f}) "
                  f"EOS={gm['EOS']['EXACT']:+.2f} PAD={padk.get('EXACT',0):+.2f}(FA={padk.get('FullAttn',0):+.2f},pS={padk.get('DN_Past_Slow',0):+.2f}) TD1={td1.get('EXACT',0):+.2f}", flush=True)
        payload["part0_dla_surgical"] = {"elapsed_s": round(time.time() - t_p0, 2), "runs": dla_runs}
        _atomic_json_save(out_path, payload)

        # =========================================================================
        # PART 2: 6 Pre-Registered 1-DOF Shootout + Paired `PLE=OFF` + Airtight 3-Object Controls!
        # =========================================================================
        t_p2 = time.time(); p2_res = {}; cand_map = {}
        for nm, sp in (("Raw_35B", None), ("Raw_35B_PLE_OFF", P70Spec("Raw_35B_PLE_OFF", "raw", ple_off=True))):
            r = eval_train36_p70(engine, batch_t36, sp, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)
            p2_res[nm] = r
            print(f"[P2-REF] {nm:28s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
                  f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f}", flush=True)

        for sp in prereg_cands:
            cand_map[sp.name] = sp
            r = eval_train36_p70(engine, batch_t36, sp, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)
            p2_res[sp.name] = r
            print(f"[P2] {sp.name:28s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
                  f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
                  f"fa={r['mean_fa_l2']:.2f} dn={r['mean_dn_l2']:.2f} moe={r['mean_moe_l2']:.2f}(rho={r['mean_rho']:.2f}/{r['max_rho']:.2f},cos={r['cos_moe_raw']['core']:.2f}/{r['cos_moe_raw']['triv']:.2f}/{r['cos_moe_raw']['eos']:.2f},tag={r['tag_frac']['core']:.2f}/{r['tag_frac']['triv']:.2f}) elig={r['elig_rcm']}", flush=True)

        fam_groups = [[c.name for c in prereg_cands[0:2]], [c.name for c in prereg_cands[2:4]], [c.name for c in prereg_cands[4:6]]]
        fam_best = [pick_part2_winner_p66(p2_res, fg) for fg in fam_groups]
        for tn in fam_best:
            sp0 = dataclasses.replace(cand_map[tn], name=f"PLE0_{tn}", ple_off=True)
            cand_map[sp0.name] = sp0
            r0 = eval_train36_p70(engine, batch_t36, sp0, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)
            p2_res[sp0.name] = r0
            print(f"[P2] {sp0.name:28s} Core={r0['Core_p']:.3f} WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} EOS={r0['EOS_p']:.3f} "
                  f"T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} Wien={r0['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
                  f"dn={r0['mean_dn_l2']:.2f} moe={r0['mean_moe_l2']:.2f}(rho={r0['mean_rho']:.2f}) elig={r0['elig_rcm']}", flush=True)

        eff_w_name = pick_part2_winner_p66(p2_res, [c.name for c in prereg_cands])
        w_mode = cand_map[eff_w_name].mode
        other_cands = [cn for cn in fam_best if cand_map[cn].mode != w_mode]
        raw_triv_bal = float(p2_res["Raw_35B"]["Triv_Bal"])
        deep_other = [
            cn for cn in other_cands
            if float(p2_res[cn]["WL_p"]) >= 0.85 and float(p2_res[cn]["OB_p_tok0_fixed"]) >= 0.85
            and float(p2_res[cn]["Triv_Bal"]) < raw_triv_bal - 3.0
        ]
        if not deep_other:
            deep_other = [
                cn for cn in other_cands
                if float(p2_res[cn]["WL_p"]) >= 0.70 and float(p2_res[cn]["Triv_Bal"]) < raw_triv_bal - 3.0
            ]
        runner_up_name = min(deep_other, key=lambda cn: float(p2_res[cn]["Triv_Bal"])) if deep_other else (pick_part2_winner_p66(p2_res, other_cands) if other_cands else None)

        dla_runs["PLE0_Winner"] = run_exact_8comp_dla_p70(
            engine, dataclasses.replace(cand_map[eff_w_name], name=f"PLE0_{eff_w_name}", ple_off=True),
            attn_1p, mlp_1p, dn_1p, dla_prompts, assert_nonzero_t36=False,
        )
        payload["part0_dla_surgical"]["runs"] = dla_runs

        audit_names = [eff_w_name] + ([runner_up_name] if runner_up_name is not None and runner_up_name != eff_w_name else [])
        controls_by_cand = {}
        for anm in audit_names:
            ctrl = run_strict_controls_p70(engine, batch_t36, cand_map[anm], p2_res[anm], attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n)
            controls_by_cand[anm] = {k: v for k, v in ctrl.items() if k != "rev_spec"}
            controls_by_cand[anm]["_rev_spec"] = ctrl["rev_spec"]
            rv = ctrl["rev_l2m"]; nm3 = ctrl["null3_mean"]; iso = ctrl["iso"]; gt = ctrl["gate"]
            print(f"[P2-CTRL] {anm}:", flush=True)
            print(f"    CAND: WL={p2_res[anm]['WL_p']:.3f} OB0={p2_res[anm]['OB_p_tok0_fixed']:.3f} EOS={p2_res[anm]['EOS_p']:.3f} T_EN={p2_res[anm]['T_EN']:+.2f} T_ML={p2_res[anm]['T_ML']:+.2f} Triv={p2_res[anm]['Triv_Bal']:+.2f} fa={p2_res[anm]['mean_fa_l2']:.3f} dn={p2_res[anm]['mean_dn_l2']:.3f} moe={p2_res[anm]['mean_moe_l2']:.3f}", flush=True)
            print(f"    RV_M: WL={rv['WL_p']:.3f} OB0={rv['OB_p_tok0_fixed']:.3f} EOS={rv['EOS_p']:.3f} T_EN={rv['T_EN']:+.2f} T_ML={rv['T_ML']:+.2f} Triv={rv['Triv_Bal']:+.2f} fa={rv['mean_fa_l2']:.3f} dn={rv['mean_dn_l2']:.3f} moe={rv['mean_moe_l2']:.3f} (l2m={gt['rev_l2_matched']},mld={gt['rev_max_layer_drift_3obj']}) | strict={gt['beat_rev_strict']}", flush=True)
            print(f"    NUL3: WL={nm3['WL_p']:.3f} OB0={nm3['OB_p_tok0_fixed']:.3f} EOS={nm3['EOS_p']:.3f} T_EN={nm3['T_EN']:+.2f} T_ML={nm3['T_ML']:+.2f} Triv={nm3['Triv_Bal']:+.2f} fa={nm3['mean_fa_l2']:.3f} dn={nm3['mean_dn_l2']:.3f} moe={nm3['mean_moe_l2']:.3f} (dist={gt['null_distinct']},l2m={gt['null_l2_matched']},mld={gt['null_max_layer_drift_3obj']}) | strict={gt['beat_null3_strict']}", flush=True)
            print(f"    ISO : WL={iso['WL_p']:.3f} OB0={iso['OB_p_tok0_fixed']:.3f} EOS={iso['EOS_p']:.3f} T_EN={iso['T_EN']:+.2f} T_ML={iso['T_ML']:+.2f} Triv={iso['Triv_Bal']:+.2f} | strict={gt['beat_iso_strict']}", flush=True)
            print(f"    J05 : {ctrl['jitter05']}", flush=True)

        payload["part2_shootout"] = {
            "elapsed_s": round(time.time() - t_p2, 2), "family_leaders": fam_best,
            "winner": eff_w_name, "runner_up_other_family": runner_up_name,
            "controls": {anm: {k: v for k, v in cv.items() if k != "_rev_spec"} for anm, cv in controls_by_cand.items()},
            "results": p2_res,
        }
        _atomic_json_save(out_path, payload)

    # =========================================================================
    # PART 3: Hardened `Gate-0` (Both `p_short` & `p_long` Steps 1..3) + Full Unredacted Held-Out Audit!
    # =========================================================================
    t_p3 = time.time()
    fp_items = build_forced_prefix_items(engine, enc_suite)
    arith8 = build_arith8_battery()
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]

    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    raw_g0 = _verify_gate0_and_multistep_p70(engine, fp_items[0]["p_ids"], a8_pids[0], None, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id)

    p3_audits: Dict[str, Any] = {}
    for anm in audit_names:
        p3_audits[anm] = run_full_part3_audit_p70(
            engine, cand_map[anm], controls_by_cand[anm]["_rev_spec"], p2_res[anm], float(raw_g0["prefill_vs_decode_max_diff"]),
            eval_suite, fp_items, pad_item, triv_items, arith8, td_probes, fict_probes, enc_suite,
            attn_1p, mlp_1p, dn_1p, eos_ids, pad_id,
        )

    payload["part3_heldout"] = {"elapsed_s": round(time.time() - t_p3, 2), "raw_gate0": raw_g0, "audits": p3_audits}
    payload["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, payload)
    print(f"[PHASE70 COMPLETE] Saved {out_path} | total_elapsed_s={payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
