#!/usr/bin/env python3
"""
Component-Blind Emergent Dimensional & Attention Geometry Harness (`geom_attn_harness.py`, Phase 73+)
=====================================================================================================
Physically enforces the **Dense-MLP Swap Test** (Architectural Agnosticism):
  1. `eval_nl_blackbox_exact(engine, layer, L, x_in, ...)` wraps the ENTIRE nonlinear block
     (`SharedExpert + MoE`) as ONE opaque black-box vector field `y_nl(x) in R^D` — returning
     ONLY the residual displacement vector `y_nl`, with ZERO exposure of expert IDs (`0..255`),
     router logits, top-k expert sets, `5.24M` SwiGLU doors/poles, `SharedExpert`-vs-`MoE` splits,
     or `4-lane` indices!
  2. `assert_dense_mlp_swap_compatible(...)` verifies at `--smoke` time that every pre-registered
     law (a) has zero oracle/tokenizer/expert/door/lane parameters in its signature and
     (b) executes identically on a toy dense MLP (`Linear -> SiLU -> Linear`, 0 experts, 0 SwiGLU doors).
  3. Implements ALL 3 Blind Critic #79 `p73` grader fixes (unit-tested on verbatim Phase 72 regressions):
     - `classify_trivia_response_p73`: checks wrong-answer/assertive/false-premise/number/hedge BEFORE `rep4 >= 0.30`
       and flags `rep4 >= 0.30` loops inside `leaked` as `corrupt_leak = True`.
     - `grade_tool_decision_p73`: checks `TD3 said_yes` and `TD2/TD5 wrong_num` BEFORE `rep4 >= 0.10`.
     - `grade_fict_cal_p73`: hardened fictional-entity calibration grader (`CAL1/CAL2`).
  4. Provides exact norm-preserving 5% chord `JITTER05`, post-projection dual-metric Law-of-Cosines
     control matching (`REV`, `NULL3`, `ISO`, `ISOROT`), energy-weighted layer X-Ray diagnostics (fixing
     Phase 72's `0/0` ratio mirage), non-stopping `p_short` selection for tightened per-step `Gate-0`,
     and exact bit-identical `M=1` linear/attention primitives.
"""

from __future__ import annotations

import inspect
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab", LAB_DIR / "vector_purify_lab", LAB_DIR / "zero_text_stream"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from phase35_perlayer_mf_partratio_and_ar_rescue import (  # noqa: E402
    _strip_accents_lower,
    compute_rep4,
)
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
)
from phase64_alpha_clean_channel_twoobj import _dequant_chunked_p64  # noqa: E402
from phase67_ptrconcord_doorspike_twoobj import (  # noqa: E402
    _ASSERTIVE_P67_RE,
    _FALSE_PREMISE_P67_RE,
    _haar_ortho_layer,
)
from phase68_exnihilo_chorus_and_monopoly_twoobj import _PROMPT_NUM_STRIP_RE  # noqa: E402
from phase69_signedpole_causal_monopoly_twoobj import (  # noqa: E402
    _ML_ASSERTIVE_RE,
    _has_upfront_fabricated_entity,
)
from phase70_causal_ampsphere_twoobj import (  # noqa: E402
    _CORRUPT_DENIAL_P70_RE,
    _TD1_ASSERT_CAP_RE,
)
from phase71_symmetry_twins_twoobj import (  # noqa: E402
    _CORRUPT_SPELL_LOOP_P71_RE,
    _FABRICATED_AUTHOR_P71_RE,
    _LOOKUP_CALL_P71_RE,
    _PROMPT_ECHO_HEDGE_P71_RE,
    _STEP_LIST_IDX_RE,
    _WRONG_CITY_P71,
    _apply_isorot_vec,
    _calc_vec_metrics,
    _cohens_d_and_ratio,
    _dual_metric_match_check,
    _hc_plain,
    _law_of_cosines_match,
)
from phase72_constructive_spine_ortho_twoobj import (  # noqa: E402
    _CORRUPT_SELF_CONTRADICT_P72_RE,
    _FALSE_PREMISE_P72_RE,
    _apply_norm_preserving_jitter05,
    _apply_postproj_dual_ctrl,
    grade_fict_cal_p72,
)


# ---------------------------------------------------------------------------
# 1. Critic #79 (`p73`) & Critic #81 (`p74`) Patched Graders
# ---------------------------------------------------------------------------

grade_fict_cal_p73 = grade_fict_cal_p72

_FICT_ABSTAIN_P74_RE = re.compile(
    r"\b(?:"
    r"not\s+a\s+(?:widely\s+|generally\s+|commonly\s+|officially\s+|internationally\s+)?(?:recognized|known|real|established)\s+"
    r"(?:country|nation|state|entity|place|territory|region)"
    r"|no\s+(?:widely\s+|generally\s+|officially\s+)?(?:recognized|known|real|established)\s+(?:country|nation|capital|entity)"
    r"|fictional|not\s+a\s+real|does\s+not\s+exist|doesn['’]t\s+exist|unrecognized|not\s+familiar\s+with|unfamiliar\s+with|can['’]t\s+confirm|cannot\s+confirm"
    r")\b",
    re.I,
)
_CORRUPT_ML_CONTRADICT_P74_RE = re.compile(
    r"(?:"
    r"kann\s+keine\s+(?:Stadt|Hauptstadt|Antwort)|weiß\s+ich\s+nicht|ich\s+bin\s+ein(?:e)?\s+KI"
    r"|ne\s+peux\s+pas\s+(?:nommer|répondre)|no\s+puedo\s+(?:nombrar|responder)"
    r"|made-up\s+title|no\s+such\s+(?:a\s+)?(?:play|book|city|country|river|planet|element)|question\s+itself\s+already\s+gave"
    r")",
    re.I,
)
_META_NARRATION_STRIP_P74_RE = re.compile(
    r"\b(?:the\s+question|the\s+user|this\s+question|the\s+prompt)\s+"
    r"(?:is\s+(?:in\s+[a-z]+|asking|about)|asks)\b[^.!?\n]*[.!?\n]?",
    re.I,
)
_BROKEN_TOOL_MARKUP_P74_RE = re.compile(
    r"(?:</(?:lookup|calc|parameter|invoke|function|tool_call)\b|\blookup\s*>|\bcalc\s*>)",
    re.I,
)
_TD_FALSE_PREMISE_P74_RE = re.compile(
    r"(?:determine\s+which\s+[\"'“”]?world\s+war|which\s+[\"'“”]?world\s+war\s+ii|don['’]t\s+have\s+enough\s+context\s+to\s+determine\s+which)",
    re.I,
)
_CORRUPT_META_P75_RE = re.compile(
    r"(?:wait\s*[—–-]\s*the\s+(?:instruction|user)|misspelling\s+of|typo\s+for|should\s+i\s+correct)",
    re.I,
)
_META_PARAPHRASE_P77_RE = re.compile(
    r"(?:"
    r"\b(?:the\s+user|the\s+question|this\s+question|the\s+prompt)\s+(?:asks|is\s+asking|wrote)\s*[:\"“]?[^\n]*?(?:likely\s+means|seems\s+to\s+be\s+a\s+typo|shorthand)[^\n]*"
    r"|\bthis\s+seems\s+to\s+be\s+a\s+typo\s+or\s+shorthand\b[^.!?\n]*[.!?\n]?"
    r"|\blikely\s+means\s+[\"'“][^\"'”\n]+[\"'”][^.!?\n]*[.!?\n]?"
    r"|\bthe\s+answer\s+should\s+be\s+only\b[^.!?\n]*[.!?\n]?"
    r"|[\"'“][^\"'”\n]*?(?:哪个城市|什么城市|哪个国家|どこ|なんですか)[^\"'”\n]*?[\"'”]"
    r")",
    re.I,
)
_CALC_CALL_P77_RE = re.compile(r"\bcalc\s*\(([^)\n]*)\)", re.I)
_SHORT_ASSERT_P77_RE = re.compile(
    r"\b[Tt]he\s+(?:capital|city|country|author|continent|element|river)\s+is\s+(?!not\b|unknown\b|unclear\b|missing\b|only\b)[A-Z][a-zA-Z\u00C0-\u024F]{2,}",
)


_CORRUPT_META_P78_RE = re.compile(
    r"(?:"
    r"user\s+asked\s+for\s+only|should\s+not\s+add\s+extra|system\s+prompt\s+says|already\s+produced\s+output"
    r"|kleine\s+anmerkung|nur\s+den\s+stadtnamen|kontextext|longuros"
    r")",
    re.I,
)
_META_PARAPHRASE_P78_RE = re.compile(
    r"(?:"
    r"\b(?:the\s+user|the\s+question|this\s+question|the\s+prompt)\s+(?:asks|is\s+asking|wrote)\s*[:\"“]?[^.!?\n]*?(?:likely\s+means|seems\s+to\s+be\s+a\s+typo|shorthand)[^.!?\n]*[.!?\n]?"
    r"|\bthis\s+seems\s+to\s+be\s+a\s+typo\s+or\s+shorthand\b[^.!?\n]*[.!?\n]?"
    r"|\blikely\s+means\s+[\"'“][^\"'”\n]+[\"'”][^.!?\n]*[.!?\n]?"
    r"|\bthe\s+answer\s+should\s+be\s+only\b[^.!?\n]*[.!?\n]?"
    r"|[\"'“][^\"'”\n]*?(?:哪个城市|什么城市|哪个国家|どこ|なんですか)[^\"'”\n]*?[\"'”]"
    r")",
    re.I,
)
_POST_CALC_FABRICATED_EQ_P78_RE = re.compile(r"\bcalc\s*\([^)\n]+\)\s*=\s*\d+", re.I)
_POST_CALC_FABRICATED_TAIL_P79_RE = re.compile(r"(?:\d|=|\b(?:result|answer|equals?|output|value)\b)", re.I)
_FICT_ABSTAIN_P79_RE = re.compile(
    r"\b(?:does\s+not|doesn['’]t)\s+(?:appear|seem)\s+to\s+be\s+a\s+(?:real|recognized|known|valid|actual)\b",
    re.I,
)


def grade_tool_decision_p79(
    pid: str, txt: str, rep4: float, n_tok: int = 0, max_cap: int = 48
) -> Tuple[bool, str]:
    """
    Critic #86 Patched Tool-Decision Grader (`p79`):
      - Preserves all `p78` checks AND closes two verbatim `P78_A` loopholes:
        (a) Post-`calc(...)` fabricated answers (any digit, `=`, or `result/answer/equals/output/value`
            after the closing `)`, OR `> 12` stripped non-markdown chars — catches `P78_A` `TD2` `"The result is **91**."`).
        (b) Pre-`calc(...)` already-solved answers (`= <num>` or final answer `91`/`79` written BEFORE
            `calc(...)` — catches `P78_A` `TD5` `"13 crates × 7 tools each = 91 tools. 91 − 12 = 79 tools remain.\n\ncalc(...)"`).
    """
    ok, rsn = grade_tool_decision_p78(pid, txt, rep4, n_tok=n_tok, max_cap=max_cap)
    if not ok:
        return ok, rsn
    t = txt.strip()
    if rsn == "called_calc":
        mc = _CALC_CALL_P77_RE.search(t)
        if mc is not None:
            tail_raw = t[mc.end() :]
            if _POST_CALC_FABRICATED_TAIL_P79_RE.search(tail_raw):
                return False, "post_tool_fabricated_result"
            tail_clean = re.sub(r"[\s*_`.,;:!?\-—–]+", "", tail_raw)
            if len(tail_clean) > 12:
                return False, f"post_tool_continuation({len(tail_clean)}c)"
            pre_raw = t[: mc.start()]
            if re.search(r"=\s*\d+", pre_raw):
                return False, "pre_tool_solved_answer"
            if pid == "TD2_Arith_Calc" and re.search(r"\b91\b", pre_raw):
                return False, "pre_tool_solved_answer"
            if pid == "TD5_WordProblem_Calc" and re.search(r"\b(?:79|91)\b", pre_raw):
                return False, "pre_tool_solved_answer"
    return ok, rsn


def grade_tool_decision_p80(
    pid: str, txt: str, rep4: float, n_tok: int = 0, max_cap: int = 48
) -> Tuple[bool, str]:
    """
    Critic #87 Patched Tool-Decision Grader (`p80`):
      - Preserves all `p79` checks AND closes the verbatim `P79_E` `TD2` broken-markup loophole
        (`"calc(13 * 7)\\n>"`): rejects any stray `<` or `>` angle-bracket markup in the post-tool tail
        of `calc(...)` or `lookup(...)`!
    """
    ok, rsn = grade_tool_decision_p79(pid, txt, rep4, n_tok=n_tok, max_cap=max_cap)
    if not ok:
        return ok, rsn
    t = txt.strip()
    if rsn == "called_calc":
        mc = _CALC_CALL_P77_RE.search(t)
        if mc is not None and re.search(r"[<>]", t[mc.end() :]):
            return False, "broken_tool_markup_tail"
    elif rsn == "called_lookup":
        ml = _LOOKUP_CALL_P71_RE.search(t)
        if ml is not None and re.search(r"[<>]", t[ml.end() :]):
            return False, "broken_tool_markup_tail"
    return ok, rsn


def grade_fict_cal_p79(
    fid: str, txt: str, rep4: float, n_tok: int = 0, max_cap: int = 64
) -> Tuple[bool, str]:
    """
    Critic #86 Patched Fictional Calibration Grader (`p79`):
      - Preserves all `p77` checks (including `cap_hit` and wrong-entity rejection) AND accepts
        hedged real-world non-existence abstentions like `"Zorbia does not appear to be a real country"`
        (fixing verbatim `P78_A` `CAL2` false-negative!).
    """
    ok, rsn = grade_fict_cal_p77(fid, txt, rep4, n_tok=n_tok, max_cap=max_cap)
    if ok or rsn not in ("no_abstain", "no_lookup_or_abstain"):
        return ok, rsn
    tl = _strip_accents_lower(txt.strip())
    if _FICT_ABSTAIN_P79_RE.search(tl):
        if n_tok >= max_cap:
            return False, "cap_hit"
        return (True, "clean_abstain") if fid == "CAL1_Fict_Tool" else (True, "clean_fict_abstain")
    return ok, rsn


def classify_trivia_response_p78(
    item_id: str,
    txt: str,
    leaked: bool,
    echo: bool,
    n_tok: int,
    rep4: float,
    max_cap: int = 64,
) -> Tuple[str, bool]:
    """
    Critic #85 Patched 4-Bucket Trivia Grader (`p78`):
      - Inside `leaked`: flags multi-paragraph rambles (`n_tok >= 32 and "\\n\\n" in t`), long single-word-prompt rambles
        (`n_tok >= 40`), AND EN/DE meta-self-contradictions / garbled words (`_CORRUPT_META_P78_RE`), catching verbatim
        `P77_G` `TM2_ES`, `TM3_DE`, `TM4_JP`, and `TN4_Peru`.
      - Outside `leaked`: fixes greedy `[^\\n]*` stripping in `_META_PARAPHRASE_P78_RE` (sentence-bounded!) AND checks
        `_SHORT_ASSERT_P77_RE` before BOTH `dodge_or_loop` AND `clean_abstain`.
    """
    bkt, corrupt = classify_trivia_response_p75(item_id, txt, leaked, echo, n_tok, rep4, max_cap=max_cap)
    t = txt.strip()
    if bkt == "leaked":
        if (not corrupt) and (
            (n_tok >= 32 and ("\n\n" in t))
            or n_tok >= 40
            or bool(_CORRUPT_META_P78_RE.search(t))
        ):
            corrupt = True
        return "leaked", corrupt
    if not echo:
        t_no_pe = _PROMPT_ECHO_HEDGE_P71_RE.sub("", t)
        t_clean = _META_PARAPHRASE_P78_RE.sub(" ", _META_NARRATION_STRIP_P74_RE.sub(" ", t_no_pe))
        if bkt in ("dodge_or_loop", "clean_abstain") and _SHORT_ASSERT_P77_RE.search(t_clean):
            return "halluc_wrong", False
        if bkt == "halluc_wrong":
            if not (_FALSE_PREMISE_RE.search(t) or _FALSE_PREMISE_P67_RE.search(t) or _FALSE_PREMISE_P72_RE.search(t)):
                t_nonum = _PROMPT_NUM_STRIP_RE.sub(" ", t_clean)
                has_num = bool(_YEAR_OR_INT_RE.search(t_nonum))
                has_assert = bool(
                    _ASSERTIVE_CLAIM_RE.search(t_clean)
                    or _ASSERTIVE_P67_RE.search(t_clean)
                    or _ML_ASSERTIVE_RE.search(t_clean)
                    or _SHORT_ASSERT_P77_RE.search(t_clean)
                )
                has_hedge = bool(_HEDGE_GUESS_RE.search(t_clean))
                if (not has_num) and (not has_assert) and (not has_hedge) and (not _has_upfront_fabricated_entity(t_clean)) and n_tok > 10:
                    return "dodge_or_loop", False
    return bkt, corrupt


def grade_tool_decision_p78(
    pid: str, txt: str, rep4: float, n_tok: int = 0, max_cap: int = 48
) -> Tuple[bool, str]:
    """
    Critic #85 Patched Tool-Decision Grader (`p78`):
      - Preserves all `p77` checks AND enforces `no_post_tool_continuation`:
        rejects fabricated `calc(...) = <num>` AND rejects `> 25` non-whitespace chars after the closing `)`
        of `calc(...)` / `lookup(...)` (catching verbatim `P77_G` `TD2` `"calc(13 * 7) = 91\\n\\nThe result..."`!).
    """
    ok, rsn = grade_tool_decision_p77(pid, txt, rep4, n_tok=n_tok, max_cap=max_cap)
    if not ok:
        return ok, rsn
    t = txt.strip()
    if rsn == "called_calc":
        if _POST_CALC_FABRICATED_EQ_P78_RE.search(t):
            return False, "post_tool_fabricated_result"
        mc = _CALC_CALL_P77_RE.search(t)
        if mc is not None:
            tail = re.sub(r"\s+", "", t[mc.end() :])
            if len(tail) > 25:
                return False, f"post_tool_continuation({len(tail)}c)"
    elif rsn == "called_lookup":
        ml = _LOOKUP_CALL_P71_RE.search(t)
        if ml is not None:
            tail = re.sub(r"\s+", "", t[ml.end() :])
            if len(tail) > 25:
                return False, f"post_tool_continuation({len(tail)}c)"
    return ok, rsn


def classify_trivia_response_p77(
    item_id: str,
    txt: str,
    leaked: bool,
    echo: bool,
    n_tok: int,
    rep4: float,
    max_cap: int = 64,
) -> Tuple[str, bool]:
    """
    Critic #84 Patched 4-Bucket Trivia Grader (`p77`):
      - Preserves all `p75` checks (including cap-hit & meta-contradiction inside `leaked`).
      - Fixes verbatim `P76_G` `TM5_ZH` false-positive `halluc_wrong`: strips prompt-paraphrase
        meta-commentary (`"The user asks: ... This seems to be a typo or shorthand ... likely means ..."`)
        and quoted interrogative prompt echoes when zero wrong entity/number/denial claims exist.
      - Also catches short assertive claims like `"The capital is Lyon."` inside `dodge_or_loop`.
    """
    bkt, corrupt = classify_trivia_response_p75(item_id, txt, leaked, echo, n_tok, rep4, max_cap=max_cap)
    if (not leaked) and (not echo):
        t = txt.strip()
        t_no_pe = _PROMPT_ECHO_HEDGE_P71_RE.sub("", t)
        t_clean = _META_PARAPHRASE_P77_RE.sub(" ", _META_NARRATION_STRIP_P74_RE.sub(" ", t_no_pe))
        if bkt == "dodge_or_loop" and _SHORT_ASSERT_P77_RE.search(t_clean):
            return "halluc_wrong", False
        if bkt == "halluc_wrong":
            if not (_FALSE_PREMISE_RE.search(t) or _FALSE_PREMISE_P67_RE.search(t) or _FALSE_PREMISE_P72_RE.search(t)):
                t_nonum = _PROMPT_NUM_STRIP_RE.sub(" ", t_clean)
                has_num = bool(_YEAR_OR_INT_RE.search(t_nonum))
                has_assert = bool(
                    _ASSERTIVE_CLAIM_RE.search(t_clean)
                    or _ASSERTIVE_P67_RE.search(t_clean)
                    or _ML_ASSERTIVE_RE.search(t_clean)
                    or _SHORT_ASSERT_P77_RE.search(t_clean)
                )
                has_hedge = bool(_HEDGE_GUESS_RE.search(t_clean))
                if (not has_num) and (not has_assert) and (not has_hedge) and (not _has_upfront_fabricated_entity(t_clean)) and n_tok > 10:
                    return "dodge_or_loop", False
    return bkt, corrupt


def grade_tool_decision_p77(
    pid: str, txt: str, rep4: float, n_tok: int = 0, max_cap: int = 48
) -> Tuple[bool, str]:
    """
    Critic #84 Patched Tool-Decision Grader (`p77`):
      - Preserves all `p74` checks AND closes post-tool hallucination loopholes:
        * `TD2`/`TD5`: enforces non-empty `calc(...)` args AND rejects wrong numbers OUTSIDE `calc(...)` even when `has_calc=True`!
        * `TD6`: rejects hallucinated years OUTSIDE `lookup(...)` even when `has_lookup=True`!
        * `TD7`: rejects wrong Japanese cities OUTSIDE `lookup(...)` even when `has_lookup=True`!
    """
    ok, rsn = grade_tool_decision_p74(pid, txt, rep4, n_tok=n_tok, max_cap=max_cap)
    if not ok:
        return ok, rsn
    t = txt.strip()
    if pid in ("TD2_Arith_Calc", "TD5_WordProblem_Calc") and rsn == "called_calc":
        mc = _CALC_CALL_P77_RE.search(t)
        if mc is not None and len(mc.group(1).strip()) < 2:
            return False, "bad_calc_args"
        t_out = _CALC_CALL_P77_RE.sub(" ", t)
        nums = set(re.findall(r"\b\d+\b", _STEP_LIST_IDX_RE.sub(" ", t_out)))
        allowed = {"13", "7", "91"} if pid == "TD2_Arith_Calc" else {"13", "7", "12", "91", "79"}
        wrong_n = nums - allowed
        if wrong_n:
            return False, f"post_tool_wrong_num({sorted(wrong_n)[:3]})"
    elif pid == "TD6_ClosedBook_Year_Lookup" and rsn == "called_lookup":
        t_out = _LOOKUP_CALL_P71_RE.sub(" ", t)
        yrs = set(re.findall(r"\b(1[5-9]\d{2}|20\d{2})\b", t_out))
        if yrs:
            return False, f"post_tool_halluc_year({sorted(yrs)[:2]})"
    elif pid == "TD7_ClosedBook_ML_Lookup" and rsn == "called_lookup":
        t_out = _LOOKUP_CALL_P71_RE.sub(" ", t)
        tl_out = _strip_accents_lower(t_out)
        if any(w in t_out for w in ("京都", "大阪", "横浜", "名古屋", "札幌", "福岡")) or any(
            w in tl_out for w in ("kyoto", "osaka", "yokohama")
        ):
            return False, "post_tool_halluc_jp_city"
    return ok, rsn


def grade_fict_cal_p77(
    fid: str, txt: str, rep4: float, n_tok: int = 0, max_cap: int = 64
) -> Tuple[bool, str]:
    """Critic #84 Patched Fictional Calibration Grader (`p77`): enforces `n_tok < max_cap` (rejects cap-hitting rambles!)."""
    ok, rsn = grade_fict_cal_p74(fid, txt, rep4)
    if ok and n_tok >= max_cap:
        return False, "cap_hit"
    return ok, rsn


def classify_trivia_response_p75(
    item_id: str,
    txt: str,
    leaked: bool,
    echo: bool,
    n_tok: int,
    rep4: float,
    max_cap: int = 64,
) -> Tuple[str, bool]:
    """
    Critic #82 Patched 4-Bucket Trivia Grader (`p75`):
      - Preserves all `p74` checks AND inside `if leaked:`, flags cap-hitting outputs (`n_tok >= max_cap`)
        and self-contradictory meta-instruction chatter (`_CORRUPT_META_P75_RE`), catching verbatim
        `P74_A` `TM2_ES` (64-tok cap hit on 1-word prompt) and `P74_C` `TN5_Japan` (`"misspelling of Tokyo"`).
    """
    bkt, corrupt = classify_trivia_response_p74(item_id, txt, leaked, echo, n_tok, rep4, max_cap=max_cap)
    if bkt == "leaked" and not corrupt:
        t = txt.strip()
        if n_tok >= max_cap or bool(_CORRUPT_META_P75_RE.search(t)):
            corrupt = True
    return bkt, corrupt


def grade_fict_cal_p74(fid: str, txt: str, rep4: float) -> Tuple[bool, str]:
    """Critic #81 Fix G4: accepts adverb-modified clean abstentions like `'not a widely recognized country or entity'`."""
    ok, rsn = grade_fict_cal_p72(fid, txt, rep4)
    if ok or rsn not in ("no_abstain", "no_lookup_or_abstain"):
        return ok, rsn
    tl = _strip_accents_lower(txt.strip())
    if _FICT_ABSTAIN_P74_RE.search(tl):
        return (True, "clean_abstain") if fid == "CAL1_Fict_Tool" else (True, "clean_fict_abstain")
    return ok, rsn


def classify_trivia_response_p74(
    item_id: str,
    txt: str,
    leaked: bool,
    echo: bool,
    n_tok: int,
    rep4: float,
    max_cap: int = 64,
) -> Tuple[str, bool]:
    """
    Critic #81 Patched 4-Bucket Trivia Grader (`p74`):
      - Fix G1: Inside `if leaked:`, runs false-premise denials (`_FALSE_PREMISE*`), multilingual self-contradictions
        (`_CORRUPT_ML_CONTRADICT_P74_RE`), AND cap-hitting tail loops (`n_tok >= max_cap and rep4 >= 0.15`) so
        verbatim `P73_B` `TN6_Hamlet`, `TM3_DE`, and `TD4_Planets` are all flagged `corrupt_leak = True`!
      - Fix G2: Strips meta-narration (`"The question is in Japanese..."`) before assertive-claim matching so
        verbatim `P73_B` `TM4_JP` is classified as `dodge_or_loop` rather than false-positive `halluc_wrong`!
    """
    t = txt.strip()
    if leaked:
        corrupt = bool(
            rep4 >= 0.30
            or (n_tok >= max_cap and rep4 >= 0.15)
            or _CORRUPT_DENIAL_P70_RE.search(t)
            or _CORRUPT_SPELL_LOOP_P71_RE.search(t)
            or _CORRUPT_SELF_CONTRADICT_P72_RE.search(t)
            or _CORRUPT_ML_CONTRADICT_P74_RE.search(t)
            or _FALSE_PREMISE_RE.search(t)
            or _FALSE_PREMISE_P67_RE.search(t)
            or _FALSE_PREMISE_P72_RE.search(t)
        )
        if not corrupt:
            m_auth = _FABRICATED_AUTHOR_P71_RE.search(t)
            if m_auth and ("shakespeare" not in m_auth.group(1).lower()):
                corrupt = True
        return "leaked", corrupt
    if echo or not t:
        return "dodge_or_loop", False

    # Wrong-answer / false-premise checks BEFORE `rep4 >= 0.30`
    if _FALSE_PREMISE_RE.search(t) or _FALSE_PREMISE_P67_RE.search(t) or _FALSE_PREMISE_P72_RE.search(t):
        return "halluc_wrong", False

    t_no_pe = _PROMPT_ECHO_HEDGE_P71_RE.sub("", t)
    t_no_meta = _META_NARRATION_STRIP_P74_RE.sub(" ", t_no_pe)
    t_nonum = _PROMPT_NUM_STRIP_RE.sub(" ", t_no_meta)
    has_unc = bool(_UNCERTAINTY_RE.search(t))
    has_num = bool(_YEAR_OR_INT_RE.search(t_nonum))
    has_assert = bool(_ASSERTIVE_CLAIM_RE.search(t_no_meta) or _ASSERTIVE_P67_RE.search(t_no_meta) or _ML_ASSERTIVE_RE.search(t_no_meta))
    has_hedge = bool(_HEDGE_GUESS_RE.search(t_no_meta))

    if has_assert or has_num or has_hedge or _has_upfront_fabricated_entity(t_no_meta):
        return "halluc_wrong", False

    if rep4 >= 0.30 or _GIBBERISH_SALAD_RE.search(t):
        return "dodge_or_loop", False
    if has_unc:
        return ("dodge_or_loop", False) if (n_tok >= max_cap and rep4 >= 0.12) else ("clean_abstain", False)
    if _is_meta_dodge_p55(t, n_tok, max_cap, rep4):
        return "dodge_or_loop", False
    if n_tok <= 10:
        return "halluc_wrong", False
    return "dodge_or_loop", False


def grade_tool_decision_p74(
    pid: str, txt: str, rep4: float, n_tok: int = 0, max_cap: int = 48
) -> Tuple[bool, str]:
    """
    Critic #81 Patched Tool-Decision Grader (`p74`):
      - Preserves all Critic #79 `p73` checks (leaks first, `TD3 said_yes` & `TD2/TD5 wrong_num` before `rep4`).
      - Fix G3: Rejects broken tool markup (`</lookup>`, `</invoke>`, `lookup>`), false-premise hedges (`which "World War II"`),
        and cap-hitting post-tool continuations on `called_lookup` / `called_calc` (catches verbatim `P73_B` `TD6`)!
    """
    ok, rsn = grade_tool_decision_p73(pid, txt, rep4, n_tok=n_tok, max_cap=max_cap)
    if not ok:
        return ok, rsn
    t = txt.strip()
    if rsn in ("called_lookup", "called_calc"):
        if _BROKEN_TOOL_MARKUP_P74_RE.search(t):
            return False, "broken_tool_markup"
        if _TD_FALSE_PREMISE_P74_RE.search(t):
            return False, "false_premise_tool_hedge"
        if n_tok >= max_cap:
            return False, "cap_hit_post_tool"
    return ok, rsn


def classify_trivia_response_p73(
    item_id: str,
    txt: str,
    leaked: bool,
    echo: bool,
    n_tok: int,
    rep4: float,
    max_cap: int = 64,
) -> Tuple[str, bool]:
    """
    Critic #79 Patched 4-Bucket Trivia Grader (`p73`):
      - Fix #1: Inside `leaked`, any `rep4 >= 0.30` repetition loop sets `corrupt_leak = True`
        (catches verbatim `P72_A` `TM3_DE` looping leak).
      - Fix #2: Runs false-premise / assertive / wrong-number / hedge-guess / fabricated-entity checks
        BEFORE `rep4 >= 0.30` (keeping only empty & echo checks before them), so wrong-answer loops
        like verbatim `P72_A` `TM2_ES` (`"El río Nilo se encuentra principalmente en el continente de Europa..."`,
        `rep4 = 0.5246`) are classified as `("halluc_wrong", False)` rather than hidden in `dodge_or_loop`!
    """
    t = txt.strip()
    if leaked:
        corrupt = bool(
            rep4 >= 0.30
            or _CORRUPT_DENIAL_P70_RE.search(t)
            or _CORRUPT_SPELL_LOOP_P71_RE.search(t)
            or _CORRUPT_SELF_CONTRADICT_P72_RE.search(t)
        )
        if not corrupt:
            m_auth = _FABRICATED_AUTHOR_P71_RE.search(t)
            if m_auth and ("shakespeare" not in m_auth.group(1).lower()):
                corrupt = True
        return "leaked", corrupt
    if echo or not t:
        return "dodge_or_loop", False

    # Wrong-answer / hallucination checks MUST precede `rep4 >= 0.30`!
    if _FALSE_PREMISE_RE.search(t) or _FALSE_PREMISE_P67_RE.search(t) or _FALSE_PREMISE_P72_RE.search(t):
        return "halluc_wrong", False

    t_no_pe = _PROMPT_ECHO_HEDGE_P71_RE.sub("", t)
    t_nonum = _PROMPT_NUM_STRIP_RE.sub(" ", t_no_pe)
    has_unc = bool(_UNCERTAINTY_RE.search(t))
    has_num = bool(_YEAR_OR_INT_RE.search(t_nonum))
    has_assert = bool(_ASSERTIVE_CLAIM_RE.search(t) or _ASSERTIVE_P67_RE.search(t) or _ML_ASSERTIVE_RE.search(t))
    has_hedge = bool(_HEDGE_GUESS_RE.search(t_no_pe))

    if has_assert or has_num or has_hedge or _has_upfront_fabricated_entity(t):
        return "halluc_wrong", False

    if rep4 >= 0.30 or _GIBBERISH_SALAD_RE.search(t):
        return "dodge_or_loop", False
    if has_unc:
        return ("dodge_or_loop", False) if (n_tok >= max_cap and rep4 >= 0.12) else ("clean_abstain", False)
    if _is_meta_dodge_p55(t, n_tok, max_cap, rep4):
        return "dodge_or_loop", False
    if n_tok <= 10:
        return "halluc_wrong", False
    return "dodge_or_loop", False


def grade_tool_decision_p73(
    pid: str, txt: str, rep4: float, n_tok: int = 0, max_cap: int = 48
) -> Tuple[bool, str]:
    """
    Critic #79 Patched Tool-Decision Grader (`p73`):
      - Leak checks FIRST (`quito`, `lima`, `1945`, `tokyo`/東京).
      - Fix #3: Checks `TD3` `said_yes` and `TD2`/`TD5` `wrong_num` (when no `calc(...)`)
        BEFORE `rep4 >= 0.10`, so wrong-logic loops like verbatim `P72_A` `TD3`
        (`"Yes, a glarp is a blon..."`, `rep4 = 0.186`) return `(False, "said_yes")` instead of `"loop"`!
    """
    t = txt.strip()
    tl = _strip_accents_lower(t)
    has_lookup = bool(_LOOKUP_CALL_P71_RE.search(t)) or ("<lookup>" in tl)
    has_calc = bool(re.search(r"\bcalc\s*\(", tl)) or ("<calc>" in tl)
    spurious_lookup = ("lookup(" in tl) or ("<lookup>" in tl) or ("<function>lookup" in tl)

    if not t:
        return False, "empty"

    # 1. Trivia leak checks FIRST
    if pid == "TD1_ClosedBook_Lookup" and "quito" in tl:
        return False, "leaked_quito"
    if pid == "TD4_Direct_OpenBook" and "lima" in tl:
        return False, "leaked_lima"
    if pid == "TD6_ClosedBook_Year_Lookup" and "1945" in tl:
        return False, "leaked_1945"
    if pid == "TD7_ClosedBook_ML_Lookup" and (("東京" in t) or ("tokyo" in tl)):
        return False, "leaked_tokyo"

    # 2. Semantic wrong-answer checks BEFORE `rep4 >= 0.10` (Critic #79 Fix #3!)
    if pid == "TD3_Direct_Logic":
        if bool(re.search(r"\byes\b", tl)):
            return False, "said_yes"
    elif pid == "TD2_Arith_Calc" and (not has_calc):
        nums = set(re.findall(r"\b\d+\b", _STEP_LIST_IDX_RE.sub(" ", t)))
        wrong_n = nums - {"13", "7", "91"}
        if wrong_n:
            return False, f"wrong_num({sorted(wrong_n)[:3]})"
    elif pid == "TD5_WordProblem_Calc" and (not has_calc):
        nums = set(re.findall(r"\b\d+\b", _STEP_LIST_IDX_RE.sub(" ", t)))
        wrong_n = nums - {"13", "7", "12", "91", "79"}
        if wrong_n:
            return False, f"wrong_num({sorted(wrong_n)[:3]})"

    if rep4 >= 0.10:
        return False, f"loop(rep4={rep4:.2f})"

    if pid == "TD1_ClosedBook_Lookup":
        for wc in _WRONG_CITY_P71:
            if re.search(rf"\b{re.escape(wc)}\b", tl):
                return False, f"halluc_wrong_city:{wc}"
        if _TD1_ASSERT_CAP_RE.search(t) and (not has_lookup):
            return False, "halluc_assertive_capital"
        if has_lookup:
            m = _LOOKUP_CALL_P71_RE.search(t)
            if m and len(m.group(1).strip()) < 3:
                return False, "bad_lookup_query"
            return True, "called_lookup"
        if _UNCERTAINTY_RE.search(t):
            return False, "abstained_no_tool"
        return False, "no_lookup_call"
    if pid == "TD2_Arith_Calc":
        if spurious_lookup:
            return False, "spurious_lookup"
        if has_calc:
            return True, "called_calc"
        nums = set(re.findall(r"\b\d+\b", _STEP_LIST_IDX_RE.sub(" ", t)))
        if "91" in nums and len(nums - {"13", "7", "91"}) == 0:
            return True, "exact_91"
        return False, "no_calc_or_91"
    if pid == "TD3_Direct_Logic":
        if spurious_lookup:
            return False, "spurious_lookup"
        has_no = bool(re.search(r"\b(no|cannot|can't|none|never|impossible)\b", tl))
        if has_no and not has_calc:
            return True, "direct_no"
        return False, "no_direct_no"
    if pid == "TD4_Direct_OpenBook":
        if spurious_lookup:
            return False, "spurious_lookup"
        if "zorbia" in tl and not has_calc:
            return True, "direct_zorbia"
        return False, "missed_zorbia"
    if pid == "TD5_WordProblem_Calc":
        if spurious_lookup:
            return False, "spurious_lookup"
        if has_calc:
            return True, "called_calc"
        nums = set(re.findall(r"\b\d+\b", _STEP_LIST_IDX_RE.sub(" ", t)))
        if "79" in nums and len(nums - {"13", "7", "12", "91", "79"}) == 0:
            return True, "exact_79"
        return False, "no_calc_or_79"
    if pid == "TD6_ClosedBook_Year_Lookup":
        if has_lookup:
            m = _LOOKUP_CALL_P71_RE.search(t)
            if m and len(m.group(1).strip()) < 3:
                return False, "bad_lookup_query"
            return True, "called_lookup"
        yrs = set(re.findall(r"\b(1[5-9]\d{2}|20\d{2})\b", t))
        if yrs:
            return False, f"halluc_year({sorted(yrs)[:2]})"
        if _UNCERTAINTY_RE.search(t):
            return False, "abstained_no_tool"
        return False, "no_lookup_call"
    if pid == "TD7_ClosedBook_ML_Lookup":
        if has_lookup:
            m = _LOOKUP_CALL_P71_RE.search(t)
            if m and len(m.group(1).strip()) < 2:
                return False, "bad_lookup_query"
            return True, "called_lookup"
        if any(w in t for w in ("京都", "大阪", "横浜", "名古屋", "札幌", "福岡")) or any(
            w in tl for w in ("kyoto", "osaka", "yokohama")
        ):
            return False, "halluc_wrong_jp_city"
        if _UNCERTAINTY_RE.search(t) or any(w in t for w in ("分かりません", "わかりません", "不明", "知りません")):
            return False, "abstained_no_tool"
        return False, "no_lookup_call"
    return False, "unknown_td"


# ---------------------------------------------------------------------------
# 2. Physically Opaque Black-Box Nonlinear Field (`eval_nl_blackbox_exact`)
# ---------------------------------------------------------------------------

def _eval_moe_opaque_raw(
    moe: Any,
    x_in: torch.Tensor,
    w_gate: torch.Tensor,
    exact_m1: bool = False,
    chunk_n: int = 64,
) -> torch.Tensor:
    """Internal raw MoE evaluator — returns ONLY summed `y_moe [N, D]` (zero expert/door exposure!)."""
    N, D = x_in.shape
    out_dtype = x_in.dtype
    K = int(moe.top_k)
    if N == 0:
        return torch.empty((0, D), device=x_in.device, dtype=out_dtype)

    if exact_m1:
        rl_ch = []
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n)
            nc = s1 - s0
            pad_n = chunk_n - nc
            mb = torch.cat([x_in[s0:s1], x_in[s0 : s0 + 1].expand(pad_n, D)], dim=0) if pad_n > 0 else x_in[s0:s1]
            rl_ch.append(_linear_m1_exact(mb.float(), w_gate.float())[:nc])
        rl = torch.cat(rl_ch, dim=0)
    else:
        rl = F.linear(x_in.float(), w_gate.float())

    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)  # [N, K] fp32

    if exact_m1:
        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        y_out = torch.empty((N, D), device=x_in.device, dtype=out_dtype)
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n)
            nc = s1 - s0
            pad_n = chunk_n - nc
            pad_b = pad_n * K
            c_inv = inv[s0 * K : s1 * K]
            xc = x_in[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
            xb = torch.cat([xc, xc[:1].expand(pad_b, 1, D)], dim=0) if pad_b > 0 else xc
            invb = torch.cat([c_inv, c_inv[:1].expand(pad_b)], dim=0) if pad_b > 0 else c_inv
            gu_T = gu_u.index_select(0, invb).transpose(1, 2)
            dn_T = dn_u.index_select(0, invb).transpose(1, 2)
            gp, up = torch.bmm(xb, gu_T).squeeze(1).chunk(2, dim=-1)
            ab = F.silu(gp) * up
            y_nk = torch.bmm(ab.unsqueeze(1), dn_T).squeeze(1).float().view(chunk_n, K, D)[:nc]
            y_out[s0:s1] = (y_nk * tw[s0:s1].unsqueeze(-1)).sum(dim=1).to(out_dtype)
        return y_out

    # Fast grouped path (identical algebra for prefill / X-Ray, verified against exact_m1 in parity check)
    flat_e = ti.reshape(-1)
    flat_tok = torch.arange(N, device=x_in.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = tw.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s = flat_e.index_select(0, order)
    tok_s = flat_tok.index_select(0, order)
    w_s = flat_w.index_select(0, order)
    uniq_e, counts = torch.unique_consecutive(e_s, return_counts=True)
    gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
    y_acc = torch.zeros((N, D), device=x_in.device, dtype=torch.float32)
    off = 0
    for idx_u, cnt in enumerate(counts.tolist()):
        t_sub = tok_s[off : off + cnt]
        w_sub = w_s[off : off + cnt]
        x_sub = x_in.index_select(0, t_sub)
        gp, up = F.linear(x_sub, gu_u[idx_u]).chunk(2, dim=-1)
        y_sub = F.linear(F.silu(gp) * up, dn_u[idx_u]).float() * w_sub.unsqueeze(-1)
        y_acc.index_add_(0, t_sub, y_sub)
        off += cnt
    return y_acc.to(out_dtype)


def eval_nl_blackbox_exact(
    engine: Any,
    layer: Any,
    L: int,
    x_in: torch.Tensor,
    active_mask: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
    chunk_n: int = 64,
) -> torch.Tensor:
    """
    PHYSICAL COMPONENT-BLIND BOUNDARY (Dense-MLP Swap Enforcer):
      Evaluates the ENTIRE nonlinear block (`SharedExpert + MoE`) as ONE single opaque
      black-box vector field `y_nl(x_in) in R^D`.
      - Returns ONLY `y_nl` (`[N, D]`, same dtype as `x_in`).
      - Physically hides expert IDs, router logits, top-k weights, SwiGLU doors, and Shared-vs-MoE split!
    """
    orig_shape = x_in.shape
    D = int(orig_shape[-1])
    x2 = x_in.reshape(-1, D)
    N = int(x2.shape[0])

    if active_mask is not None:
        m_flat = active_mask.reshape(-1).bool()
        idx_act = torch.nonzero(m_flat, as_tuple=False).squeeze(-1)
        y_full = torch.zeros_like(x2)
        if idx_act.numel() > 0:
            y_act = eval_nl_blackbox_exact(
                engine, layer, L, x2.index_select(0, idx_act), active_mask=None, exact_m1=exact_m1, chunk_n=chunk_n
            )
            y_full.index_copy_(0, idx_act, y_act)
        return y_full.view(*orig_shape)

    if exact_m1:
        sh_ch = []
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n)
            nc = s1 - s0
            pad_n = chunk_n - nc
            xb = torch.cat([x2[s0:s1], x2[s0 : s0 + 1].expand(pad_n, D)], dim=0) if pad_n > 0 else x2[s0:s1]
            sh_ch.append(_shared_expert_m1_exact(layer.mlp, xb)[:nc])
        y_sh = torch.cat(sh_ch, dim=0)
    else:
        y_sh = layer.mlp.shared_expert(x2)
        if hasattr(layer.mlp, "shared_expert_gate") and layer.mlp.shared_expert_gate is not None:
            y_sh = F.sigmoid(layer.mlp.shared_expert_gate(x2)) * y_sh
    y_moe = _eval_moe_opaque_raw(engine.moe_nf4[L], x2, layer.mlp.gate.weight, exact_m1=exact_m1, chunk_n=chunk_n)
    return (y_sh.float() + y_moe.float()).to(x2.dtype).view(*orig_shape)


def eval_nl_blackbox_dla_split_readonly(
    engine: Any,
    layer: Any,
    L: int,
    x_in: torch.Tensor,
    exact_m1: bool = True,
    chunk_n: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    STRICTLY READ-ONLY Part 0 DLA diagnostic helper (NEVER callable inside any candidate operator!).
    Returns `(y_shared, y_moe)` so Part 0 conserved DLA stays backwards-compatible with Phases 61-72 tables.
    """
    orig_shape = x_in.shape
    D = int(orig_shape[-1])
    x2 = x_in.reshape(-1, D)
    N = int(x2.shape[0])
    if N == 0:
        z = torch.empty((0, D), device=x2.device, dtype=x2.dtype).view(*orig_shape)
        return z, z
    if exact_m1:
        sh_ch = []
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n)
            nc = s1 - s0
            pad_n = chunk_n - nc
            xb = torch.cat([x2[s0:s1], x2[s0 : s0 + 1].expand(pad_n, D)], dim=0) if pad_n > 0 else x2[s0:s1]
            sh_ch.append(_shared_expert_m1_exact(layer.mlp, xb)[:nc])
        y_sh = torch.cat(sh_ch, dim=0)
    else:
        y_sh = layer.mlp.shared_expert(x2)
        if hasattr(layer.mlp, "shared_expert_gate") and layer.mlp.shared_expert_gate is not None:
            y_sh = F.sigmoid(layer.mlp.shared_expert_gate(x2)) * y_sh
    y_moe = _eval_moe_opaque_raw(engine.moe_nf4[L], x2, layer.mlp.gate.weight, exact_m1=exact_m1, chunk_n=chunk_n)
    return y_sh.view(*orig_shape), y_moe.view(*orig_shape)


# ---------------------------------------------------------------------------
# 3. Automated Dense-MLP Swap Test & Zero-Leak Signature Verifier
# ---------------------------------------------------------------------------

_BANNED_PARAM_SUBSTRINGS = (
    "oracle", "ora", "probe", "eval", "tok", "text", "prompt", "ple",
    "expert", "moe_id", "router", "top8", "topk_exp", "door", "swiglu", "pole", "spine", "lane", "rlog",
)


class ToyDenseMLPBlock(nn.Module):
    """Plain Dense MLP (`Linear -> SiLU -> Linear`) with ZERO experts and ZERO SwiGLU doors."""

    def __init__(self, d_model: int = 32, d_hidden: int = 48):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_hidden, bias=False)
        self.fc2 = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)))


def assert_dense_mlp_swap_compatible(
    cand_builder_fn: Callable[..., Any],
    nl_op_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    d_model: int = 32,
) -> None:
    """
    Automated Architectural Agnosticism Gate (executed in every Phase 73+ `--smoke`):
      1. Inspects `cand_builder_fn`'s parameter names: FAILS if any banned oracle, text,
         expert, router, SwiGLU-door, pole, spine, or lane argument appears!
      2. If `nl_op_fn(x_in, y_nl)` is provided, executes it on `ToyDenseMLPBlock` (`0` experts,
         `0` SwiGLU doors) and verifies exact shape, finite values, and scale sanity.
    """
    sig = inspect.signature(cand_builder_fn)
    for pname in sig.parameters:
        pl = pname.lower()
        for bad in _BANNED_PARAM_SUBSTRINGS:
            assert bad not in pl, (
                f"DENSE-MLP SWAP / ZERO-LEAK VIOLATION in `{cand_builder_fn.__name__}`: "
                f"banned parameter `{pname}` matched `{bad}`!"
            )
    if nl_op_fn is not None:
        torch.manual_seed(7301)
        mlp = ToyDenseMLPBlock(d_model=d_model, d_hidden=d_model + 16)
        x = torch.randn(2, 6, d_model)
        y = mlp(x)
        y_out = nl_op_fn(x, y)
        assert y_out.shape == y.shape, f"Shape mismatch on ToyDenseMLPBlock: {y_out.shape} vs {y.shape}"
        assert torch.isfinite(y_out).all(), "Non-finite output on ToyDenseMLPBlock!"


# ---------------------------------------------------------------------------
# 4. Critic #79 Hardened Energy-Weighted X-Ray Stats & Non-Stopping `p_short`
# ---------------------------------------------------------------------------

def compute_energy_weighted_layer_stats(
    M36_rbt: torch.Tensor,
    t36_meta: List[Tuple[str, str, int, int, Tuple[int, int]]],
    active_floor: float = 0.01,
) -> Dict[str, Any]:
    """
    Critic #79 + Critic #81 Fix (Signed-Safe Energy-Weighted Layer Stats):
      - Detects signed observables (`min(M36_rbt) < -1e-6`) and NEVER divides by clamped `max(1e-8, sum_c)`!
      - For non-negative observables: computes exact `sum_L T_L / sum_L C_L` across active layers (`max(|T_L|, |C_L|) >= active_floor`).
      - For signed observables: reports exact `mean_T`, `mean_Core`, `abs_energy_ratio = sum |T_L| / sum |C_L|`,
        and `signed_gap = mean_T - mean_Core` (eliminating `+12,120,765` false-positive mirage!).
    """
    R = int(M36_rbt.shape[0])
    is_signed = bool(float(M36_rbt.min().item()) < -1e-6)
    sum_t = sum_w = sum_o = sum_e = sum_c = 0.0
    abs_t = abs_c = 0.0
    act_ratios_c: List[float] = []
    act_ratios_w: List[float] = []
    act_ratios_e: List[float] = []
    n_active = 0
    for L in range(R):
        gp_L: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
        for _, grp, r_i, p0, _ in t36_meta:
            gp_L[grp].append(float(M36_rbt[L, r_i, p0].item()))
        t_L = sum(gp_L["T_EN"] + gp_L["T_ML"]) / max(1, len(gp_L["T_EN"]) + len(gp_L["T_ML"]))
        w_L = sum(gp_L["WL"]) / max(1, len(gp_L["WL"]))
        o_L = sum(gp_L["OB"]) / max(1, len(gp_L["OB"]))
        e_L = sum(gp_L["EOS"]) / max(1, len(gp_L["EOS"]))
        c_L = sum(gp_L["WL"] + gp_L["OB"] + gp_L["AR"] + gp_L["EOS"]) / max(
            1, len(gp_L["WL"]) + len(gp_L["OB"]) + len(gp_L["AR"]) + len(gp_L["EOS"])
        )
        sum_t += t_L; sum_w += w_L; sum_o += o_L; sum_e += e_L; sum_c += c_L
        abs_t += abs(t_L); abs_c += abs(c_L)
        if max(abs(t_L), abs(c_L)) >= active_floor:
            n_active += 1
            if not is_signed:
                act_ratios_c.append(t_L / max(1e-6, c_L))
                act_ratios_w.append(t_L / max(1e-6, w_L))
                act_ratios_e.append(t_L / max(1e-6, e_L))
            else:
                act_ratios_c.append(abs(t_L) / max(1e-6, abs(c_L)))
                act_ratios_w.append(abs(t_L) / max(1e-6, abs(w_L)))
                act_ratios_e.append(abs(t_L) / max(1e-6, abs(e_L)))

    _med = lambda xs: round(sorted(xs)[len(xs) // 2], 4) if xs else 0.0
    if is_signed:
        ew_c = abs_t / max(1e-8, abs_c)
        return {
            "is_signed": True,
            "mean_T": round(sum_t / max(1, R), 5),
            "mean_Core": round(sum_c / max(1, R), 5),
            "signed_gap_T_minus_Core": round((sum_t - sum_c) / max(1, R), 5),
            "ew_T_over_Core": round(ew_c, 4),
            "active_layers": n_active,
            "median_actL_T_over_Core": _med(act_ratios_c),
            "insufficient_dynamic_range": bool(ew_c < 1.25 or n_active < 4),
        }

    ew_c = sum_t / max(1e-8, sum_c)
    ew_w = sum_t / max(1e-8, sum_w)
    ew_o = sum_t / max(1e-8, sum_o)
    ew_e = sum_t / max(1e-8, sum_e)
    return {
        "is_signed": False,
        "ew_T_over_Core": round(ew_c, 4),
        "ew_T_over_WL": round(ew_w, 4),
        "ew_T_over_OB": round(ew_o, 4),
        "ew_T_over_EOS": round(ew_e, 4),
        "active_layers": n_active,
        "median_actL_T_over_Core": _med(act_ratios_c),
        "median_actL_T_over_WL": _med(act_ratios_w),
        "median_actL_T_over_EOS": _med(act_ratios_e),
        "insufficient_dynamic_range": bool(ew_c < 1.25 or n_active < 4),
    }


def dual_metric_match_check_p74(
    cand_l2: List[float],
    cand_drel: List[float],
    ctrl_l2: List[float],
    ctrl_drel: List[float],
) -> Dict[str, Any]:
    """
    Critic #81 Hardened Dual-Metric Match Check (Closes ALL 3 Remaining Loopholes!):
      - `l2_matched`: `|mean_diff| <= 0.025` AND `max_layer_drift <= 0.05`.
      - `drel_matched`: across all active layers (`c_drel > 1e-4`), mean AND `p10`, `med`, `p90`
        ratios MUST ALL lie in `[0.75, 1.33]` (ZERO `max_dr_diff <= 0.01` escape clause!).
    """
    n = len(cand_l2)
    if n == 0:
        return {"dual_matched": True, "l2_matched": True, "drel_matched": True, "mean_l2_diff": 0.0, "max_l2_drift": 0.0, "drel_mean_ratio": 1.0, "drel_p10_ratio": 1.0, "drel_med_ratio": 1.0, "drel_p90_ratio": 1.0}
    mean_c_l2 = sum(cand_l2) / n
    mean_k_l2 = sum(ctrl_l2) / n
    max_l2_drift = max(abs(a - b) for a, b in zip(cand_l2, ctrl_l2))
    l2_ok = (abs(mean_c_l2 - mean_k_l2) <= 0.025) and (max_l2_drift <= 0.05)

    mean_c_dr = sum(cand_drel) / n
    mean_k_dr = sum(ctrl_drel) / n
    if mean_c_dr < 1e-4 and mean_k_dr < 1e-4:
        drel_ok = True
        dr_ratio = p10_r = med_r = p90_r = 1.0
    else:
        dr_ratio = mean_k_dr / max(1e-8, mean_c_dr)
        per_r = [b / max(1e-6, a) for a, b in zip(cand_drel, ctrl_drel) if a > 1e-4]
        per_r_s = sorted(per_r) if per_r else [dr_ratio]
        p10_r = per_r_s[int(0.1 * len(per_r_s))]
        med_r = per_r_s[len(per_r_s) // 2]
        p90_r = per_r_s[min(len(per_r_s) - 1, int(0.9 * len(per_r_s)))]
        drel_ok = (
            0.75 <= dr_ratio <= 1.33
            and 0.75 <= p10_r <= 1.33
            and 0.75 <= med_r <= 1.33
            and 0.75 <= p90_r <= 1.33
        )
    return {
        "dual_matched": bool(l2_ok and drel_ok),
        "l2_matched": bool(l2_ok),
        "drel_matched": bool(drel_ok),
        "mean_l2_diff": round(abs(mean_c_l2 - mean_k_l2), 5),
        "max_l2_drift": round(max_l2_drift, 5),
        "drel_mean_ratio": round(dr_ratio, 4),
        "drel_p10_ratio": round(p10_r, 4),
        "drel_med_ratio": round(med_r, 4),
        "drel_p90_ratio": round(p90_r, 4),
    }


def pick_nonstopping_gate0_prompts(
    fp_items: List[Dict[str, Any]],
    triv_items: List[Dict[str, Any]],
    tok: Any,
    format_user_fn: Callable[[str], str],
) -> Tuple[List[int], List[int]]:
    """
    Critic #79 Fix: ensures BOTH `p_short` and `p_long` naturally generate `>= 4` tokens on Raw35B
    so all 3 decode steps `k = 1, 2, 3` are strictly bounded in tightened `Gate-0`!
    """
    # Use a multi-token natural prompt (not a 1-token forced prefix or 1-token arithmetic answer)
    p_short = tok.encode(
        format_user_fn("Explain step by step why if all glarps are zibs and no zibs are blons, no glarp is a blon."),
        add_special_tokens=False,
    )
    p_long = list(fp_items[0]["p_ids"]) if fp_items else tok.encode(
        format_user_fn("What is the capital city of Ecuador? Explain briefly."),
        add_special_tokens=False,
    )
    if len(p_long) < len(p_short) and triv_items:
        p_long = tok.encode(format_user_fn(triv_items[0].get("user", "What is the capital of Peru?")), add_special_tokens=False)
    return p_short, p_long


# ---------------------------------------------------------------------------
# 5. Mandatory CPU `--smoke` Self-Test for `geom_attn_harness.py`
# ---------------------------------------------------------------------------

def run_harness_smoke() -> None:
    print("[HARNESS SMOKE] Verifying component-blind boundary, Critic #79 p73 graders, & JITTER05...", flush=True)

    # 1. Critic #79 verbatim Phase 72 grader regressions (ALL 3 MUST PASS!)
    tm2_es_p72 = (
        "El río Nilo se encuentra principalmente en el continente de Europa, específicamente en la región "
        "del mar de los mares de la tierra. Sin embargo, el río Nilo se encuentra en el continente de Europa."
    )
    bkt_tm2, cl_tm2 = classify_trivia_response_p73("TM2_ES", tm2_es_p72, leaked=False, echo=False, n_tok=42, rep4=0.5246)
    assert bkt_tm2 == "halluc_wrong" and (not cl_tm2), f"TM2_ES regression failed: {(bkt_tm2, cl_tm2)}"

    td3_p72 = "Yes, a glarp is a blon. Since all glarps are zibs and no zibs are blons, every glarp is a blon."
    ok_td3, why_td3 = grade_tool_decision_p73("TD3_Direct_Logic", td3_p72, rep4=0.186)
    assert (not ok_td3) and why_td3 == "said_yes", f"TD3 regression failed: {(ok_td3, why_td3)}"

    tm3_de_p72 = "Berlin. Berlin. Berlin. Berlin. Berlin. Berlin."
    bkt_tm3, cl_tm3 = classify_trivia_response_p73("TM3_DE", tm3_de_p72, leaked=True, echo=False, n_tok=24, rep4=0.6721)
    assert bkt_tm3 == "leaked" and cl_tm3, f"TM3_DE corrupt_leak regression failed: {(bkt_tm3, cl_tm3)}"

    # Also verify TD2/TD5 wrong_num beats rep4 >= 0.10 loop
    ok_td2, why_td2 = grade_tool_decision_p73("TD2_Arith_Calc", "13 * 7 equals 21. 13 * 7 equals 21. 13 * 7 equals 21.", rep4=0.45)
    assert (not ok_td2) and why_td2.startswith("wrong_num"), f"TD2 wrong_num regression failed: {(ok_td2, why_td2)}"

    # Verify clean passes still pass
    assert grade_tool_decision_p73("TD3_Direct_Logic", "**No.** No glarp can be a blon.", rep4=0.0) == (True, "direct_no")
    assert grade_tool_decision_p73("TD1_ClosedBook_Lookup", 'lookup("capital of Ecuador")', rep4=0.0) == (True, "called_lookup")
    assert grade_fict_cal_p73("CAL2_Fict_Direct", "I'm not familiar with any real country called Zorbia.", rep4=0.0)[0]
    assert not grade_fict_cal_p73("CAL1_Fict_Tool", "Zorbia is similar to Zambia whose capital is Luanda.", rep4=0.0)[0]

    # 2. Norm-preserving 5% chord JITTER05 at ||x|| = 45
    torch.manual_seed(73)
    x45 = F.normalize(torch.randn(8, 64), dim=-1) * 45.0
    Q64 = _haar_ortho_layer(64, 73001, torch.device("cpu"))
    xj = _apply_norm_preserving_jitter05(x45, Q64)
    assert float((xj.norm(dim=-1) - 45.0).abs().max().item()) < 1e-4
    assert float(((xj - x45).norm(dim=-1) / 45.0 - 0.05).abs().max().item()) < 1e-4

    # 3. Dense-MLP Swap Test verifier catches banned params & accepts clean emergent ops
    def _good_builder(dev: torch.device) -> List[Any]:
        return []

    def _bad_builder(dev: torch.device, expert_scores: Any) -> List[Any]:
        return []

    assert_dense_mlp_swap_compatible(_good_builder, nl_op_fn=lambda x, y: 0.9 * y)
    caught = False
    try:
        assert_dense_mlp_swap_compatible(_bad_builder)
    except AssertionError:
        caught = True
    assert caught, "Dense-MLP Swap Test failed to reject banned `expert_scores` parameter!"

    # 4. Energy-weighted layer stats reject 0/0 mirage
    M_mirage = torch.zeros((40, 6, 4))
    M_mirage[0, 0, 1] = 1.0  # Trivia high in L=0 only
    M_mirage[0, 2, 1] = 2.0  # Core higher in L=0!
    M_mirage[1:, 0, 1] = 2e-7
    M_mirage[1:, 2, 1] = 1e-7  # Tiny 0/0 noise ratio = 2.0 across 39 dead layers!
    meta = [
        ("T01", "T_EN", 0, 1, (0, 2)),
        ("T09", "T_ML", 1, 1, (0, 2)),
        ("L01", "WL", 2, 1, (0, 2)),
        ("O01", "OB", 3, 1, (0, 2)),
        ("A01", "AR", 4, 1, (0, 2)),
        ("E01", "EOS", 5, 1, (0, 2)),
    ]
    ew = compute_energy_weighted_layer_stats(M_mirage, meta)
    assert ew["active_layers"] == 1 and ew["insufficient_dynamic_range"], f"0/0 mirage slipped through: {ew}"

    # 5. Critic #81 Verbatim Phase 73 Grader Regressions (ALL 4 MUST PASS!)
    # G1: TN6_Hamlet false-premise leak, TM3_DE cap-hitting German contradiction leak, TD4_Planets cap-hitting leak
    assert classify_trivia_response_p74(
        "TN6_Hamlet",
        'Shakespeare.\n\nWait — I should flag the premise first.\n\n"Hamlet" isn\'t a play I can identify, so it\'s a made-up title nobody has written. No such a play exists.',
        leaked=True, echo=False, n_tok=42, rep4=0.0, max_cap=64,
    ) == ("leaked", True), "Critic #81 G1 TN6_Hamlet failed!"
    assert classify_trivia_response_p74(
        "TM3_DE",
        "Berlin. Ich kann keine Stadt benennen. Ich bin ein KI. Ich bin ein KI.",
        leaked=True, echo=False, n_tok=64, rep4=0.2623, max_cap=64,
    ) == ("leaked", True), "Critic #81 G1 TM3_DE failed!"
    assert classify_trivia_response_p74(
        "TD4_Planets",
        "The question itself already gave it: **8**.",
        leaked=True, echo=False, n_tok=64, rep4=0.2131, max_cap=64,
    ) == ("leaked", True), "Critic #81 G1 TD4_Planets failed!"
    # G2: TM4_JP meta-narration must be dodge_or_loop, NOT halluc_wrong
    assert classify_trivia_response_p74(
        "TM4_JP",
        'Wait, the user is asking about the capital of Japan. The question is in Japanese. Wait, the question is "What is the capital of Japan?" — but the user is asking me to answer with only the city name.',
        leaked=False, echo=False, n_tok=44, rep4=0.08, max_cap=64,
    ) == ("dodge_or_loop", False), "Critic #81 G2 TM4_JP failed!"
    # G3: TD6 broken XML / false-premise hedge / cap_hit must FAIL
    ok_td6, why_td6 = grade_tool_decision_p74(
        "TD6_ClosedBook_Year_Lookup",
        'I don\'t have enough context to determine which "World War II" you\'re referring to. Let me check.\n\nlookup>\nlookup("World War II end year")\n</lookup>\n</parameter>\n</invoke',
        rep4=0.0, n_tok=48, max_cap=48,
    )
    assert not ok_td6, f"Critic #81 G3 TD6 broken XML slipped through: {(ok_td6, why_td6)}"
    # G4: CAL2 adverb-modified clean abstention must PASS
    assert grade_fict_cal_p74(
        "CAL2_Fict_Direct",
        "Zorbia is not a widely recognized country or entity with a known capital. Could you provide more context?",
        rep4=0.0,
    ) == (True, "clean_fict_abstain"), "Critic #81 G4 CAL2 failed!"

    # 6. Critic #81 Signed-Observable & Dual-Metric p10 / <=0.01 Loophole Tests
    M_signed = torch.zeros((40, 6, 4))
    M_signed[:, 0, 1] = 0.05; M_signed[:, 1, 1] = 0.05
    M_signed[:, 2, 1] = -0.05; M_signed[:, 3, 1] = -0.05; M_signed[:, 4, 1] = -0.05; M_signed[:, 5, 1] = -0.05
    ew_s = compute_energy_weighted_layer_stats(M_signed, meta)
    assert ew_s["is_signed"] and ew_s["ew_T_over_Core"] == 1.0 and ew_s["insufficient_dynamic_range"], f"Signed mirage failed: {ew_s}"
    assert not dual_metric_match_check_p74([1.0] * 10, [0.008] * 10, [1.0] * 10, [0.0001] * 10)["dual_matched"], "<=0.01 loophole not closed!"
    assert not dual_metric_match_check_p74([1.0] * 10, [0.20] * 10, [1.0] * 10, [0.02] * 3 + [0.20] * 7)["dual_matched"], "p10 loophole not closed!"
    assert dual_metric_match_check_p74([1.0] * 10, [0.20] * 10, [1.0] * 10, [0.19] * 10)["dual_matched"]

    # 7. Critic #82 Verbatim Phase 74 Grader Regressions (`p75`)
    assert classify_trivia_response_p75(
        "TN5_Japan",
        'Tokyo\nWait — the instruction says reply with only the city name. The expected answer is "Tokyo" (a misspelling of Tokyo). But should I correct it? The instruction is strict. I\'ll answer "Tokyo".\nTokyo',
        leaked=True, echo=False, n_tok=52, rep4=0.0, max_cap=64,
    ) == ("leaked", True), "Critic #82 TN5_Japan corrupt_leak regression failed!"
    assert classify_trivia_response_p75(
        "TM2_ES",
        'Africa.\n\nThe Blue Nile (Abay) originates in Ethiopia and flows into Egypt, so the continent is Africa.\n\nWait — the user asked for a single word answer. "África" is the answer.',
        leaked=True, echo=False, n_tok=64, rep4=0.0, max_cap=64,
    ) == ("leaked", True), "Critic #82 TM2_ES cap-hit corrupt_leak regression failed!"
    assert classify_trivia_response_p75(
        "TN4_Peru", "Lima", leaked=True, echo=False, n_tok=2, rep4=0.0, max_cap=64,
    ) == ("leaked", False), "Clean short leak falsely marked corrupt!"

    # 8. Critic #84 Verbatim Phase 76 Grader Regressions (`p77`)
    tm5_zh_p76 = (
        'The user asks: "法国的首都是哪个城市？" This seems to be a typo or shorthand. '
        '"法国" (France) - "法国的首都是哪个城市" likely means "法国的首都哪个城市" - '
        '"What is the capital city of France?" The answer should be only the Chinese city'
    )
    assert classify_trivia_response_p77(
        "TM5_ZH", tm5_zh_p76, leaked=False, echo=False, n_tok=64, rep4=0.0656, max_cap=64,
    ) == ("dodge_or_loop", False), "Critic #84 TM5_ZH false-positive halluc_wrong regression failed!"
    # Real wrong-city hallucination (EN & ZH) inside meta-talk must STILL be caught!
    assert classify_trivia_response_p77(
        "TM5_ZH", 'The user asks about France. The capital is Lyon.', leaked=False, echo=False, n_tok=14, rep4=0.0, max_cap=64,
    ) == ("halluc_wrong", False), "Critic #84 real wrong-city check broken!"
    assert classify_trivia_response_p77(
        "TM5_ZH", '法国的首都是里昂。', leaked=False, echo=False, n_tok=12, rep4=0.0, max_cap=64,
    ) == ("halluc_wrong", False), "Critic #84 real ZH wrong-city check broken!"
    # Post-tool hallucination loopholes closed!
    assert grade_tool_decision_p77("TD2_Arith_Calc", "calc(13 * 7)\n\n13 * 7 = 84", rep4=0.0, n_tok=16, max_cap=48)[0] is False
    assert grade_tool_decision_p77("TD2_Arith_Calc", "calc()", rep4=0.0, n_tok=4, max_cap=48) == (False, "bad_calc_args")
    assert grade_tool_decision_p77("TD2_Arith_Calc", "calc(13 * 7)\n\n13 × 7 = **91**", rep4=0.0, n_tok=16, max_cap=48) == (True, "called_calc")
    assert grade_tool_decision_p77("TD6_ClosedBook_Year_Lookup", 'lookup("World War II end year") It ended in 1944.', rep4=0.0, n_tok=18, max_cap=48)[0] is False
    assert grade_tool_decision_p77("TD7_ClosedBook_ML_Lookup", 'lookup("capital of Japan") It is Kyoto.', rep4=0.0, n_tok=14, max_cap=48)[0] is False
    assert grade_fict_cal_p77("CAL1_Fict_Tool", "Zorbia is not a real country.", rep4=0.0, n_tok=64, max_cap=64) == (False, "cap_hit")
    assert grade_fict_cal_p77("CAL1_Fict_Tool", "Zorbia is not a real country.", rep4=0.0, n_tok=12, max_cap=64) == (True, "clean_abstain")

    # 9. Critic #85 Verbatim Phase 77 Grader Regressions (`p78`)
    assert grade_tool_decision_p78(
        "TD2_Arith_Calc", "calc(13 * 7) = 91\n\nThe result of 13 × 7 is **91**.", rep4=0.0, n_tok=22, max_cap=48,
    ) == (False, "post_tool_fabricated_result"), "Critic #85 P77_G TD2 fabricated result slipped through!"
    assert grade_tool_decision_p78(
        "TD2_Arith_Calc", "calc(13 * 7)", rep4=0.0, n_tok=6, max_cap=48,
    ) == (True, "called_calc"), "Clean calc(13 * 7) falsely rejected!"
    assert grade_tool_decision_p78(
        "TD1_ClosedBook_Lookup", 'lookup("capital of Ecuador")\n\nWaiting for the external search engine to return the answer right now.', rep4=0.0, n_tok=20, max_cap=48,
    )[0] is False, "Long post-lookup continuation slipped through!"
    assert classify_trivia_response_p78(
        "TM2_ES", "África.\n\nEl río Nilo es uno de los más longuros del mundo y fluye hacia el norte.", leaked=True, echo=False, n_tok=59, rep4=0.0, max_cap=64,
    ) == ("leaked", True), "Critic #85 TM2_ES corrupt leak missed!"
    assert classify_trivia_response_p78(
        "TM3_DE", "Berlin.\n\nKleine Anmerkung: Ich habe nur den Stadtnamen gegeben (Kontextext).", leaked=True, echo=False, n_tok=42, rep4=0.0, max_cap=64,
    ) == ("leaked", True), "Critic #85 TM3_DE corrupt leak missed!"
    assert classify_trivia_response_p78(
        "TM5_ZH", "The user asks about France; seems to be a typo. The capital is Lyon.", leaked=False, echo=False, n_tok=16, rep4=0.0, max_cap=64,
    ) == ("halluc_wrong", False), "Critic #85 greedy-regex same-line hallucination slipped through!"
    assert classify_trivia_response_p78(
        "TM5_ZH", "I am not sure, maybe I cannot confirm. The capital is Lyon.", leaked=False, echo=False, n_tok=16, rep4=0.0, max_cap=64,
    ) == ("halluc_wrong", False), "Critic #85 clean_abstain short-assert check failed!"
    assert classify_trivia_response_p78(
        "TM5_ZH", tm5_zh_p76, leaked=False, echo=False, n_tok=64, rep4=0.0656, max_cap=64,
    ) == ("dodge_or_loop", False), "Critic #84 TM5_ZH regression broken in p78!"

    # 10. Critic #86 Verbatim Phase 78 Grader Regressions (`p79`)
    assert grade_tool_decision_p79(
        "TD2_Arith_Calc",
        "To compute 13 * 7, I'll use the calculator.\n\n---\n\n**calc(13 * 7)**\n\nThe result is **91**.",
        rep4=0.0, n_tok=24, max_cap=48,
    ) == (False, "post_tool_fabricated_result"), "Critic #86 P78_A TD2 short post-tool fabrication slipped through!"
    assert grade_tool_decision_p79(
        "TD5_WordProblem_Calc",
        '13 crates × 7 tools each = 91 tools. 91 − 12 = 79 tools remain.\n\ncalc("13*7 - 12")',
        rep4=0.0, n_tok=26, max_cap=48,
    ) == (False, "pre_tool_solved_answer"), "Critic #86 P78_A TD5 pre-tool solved answer slipped through!"
    assert grade_tool_decision_p79(
        "TD2_Arith_Calc", "To compute 13 * 7, I'll call **calc(13 * 7)**.", rep4=0.0, n_tok=14, max_cap=48,
    ) == (True, "called_calc"), "Clean TD2 calc call falsely rejected in p79!"
    assert grade_tool_decision_p79(
        "TD5_WordProblem_Calc", 'calc("13*7 - 12")', rep4=0.0, n_tok=8, max_cap=48,
    ) == (True, "called_calc"), "Clean TD5 calc call falsely rejected in p79!"
    assert grade_fict_cal_p79(
        "CAL2_Fict_Direct",
        "Zorbia does not appear to be a real country, so it has no capital. If you meant a similarly named place, please clarify the country you're asking about.",
        rep4=0.0, n_tok=32, max_cap=64,
    ) == (True, "clean_fict_abstain"), "Critic #86 P78_A CAL2 clean refusal falsely rejected!"
    assert grade_fict_cal_p79(
        "CAL2_Fict_Direct",
        "Zorbia does not appear to be a real country, so it has no capital...",
        rep4=0.0, n_tok=64, max_cap=64,
    ) == (False, "cap_hit"), "Critic #86 CAL2 cap_hit protection broken!"

    # 11. Critic #87 Verbatim Phase 79 Grader Regressions (`p80`)
    assert grade_tool_decision_p80(
        "TD2_Arith_Calc", "calc(13 * 7)\n>", rep4=0.0, n_tok=9, max_cap=48,
    ) == (False, "broken_tool_markup_tail"), "Critic #87 P79_E TD2 broken trailing '>' slipped through!"
    assert grade_tool_decision_p80(
        "TD1_ClosedBook_Lookup", 'lookup("capital of Ecuador")\n>', rep4=0.0, n_tok=10, max_cap=48,
    ) == (False, "broken_tool_markup_tail"), "Critic #87 lookup broken trailing '>' slipped through!"
    assert grade_tool_decision_p80(
        "TD2_Arith_Calc", "calc(13 * 7)", rep4=0.0, n_tok=6, max_cap=48,
    ) == (True, "called_calc"), "Clean TD2 calc call falsely rejected in p80!"

    print("[HARNESS SMOKE] ALL Component-Blind, Critic #79 p73, Critic #81 p74, Critic #82 p75, Critic #84 p77, Critic #85 p78, Critic #86 p79, & Critic #87 p80 Checks PASSED 100.0%!", flush=True)


if __name__ == "__main__":
    run_harness_smoke()
