#!/usr/bin/env python3
"""
Phase 72 — Constructive ("Building Up") Zero-Token, Zero-SGD, Strictly 1-DOF Unified Two-Object Laws:
           (1) `SpineBuild_TwoObj`     (Inline `Spine0`-Driven Constructive Recursion: breaks `MoE->MoE` & `MoE->Attn V` cascades)
           (2) `OrthoBasis_Build_TwoObj` (Exact Degeneracy-Proof Positive-Coherence Gram Orthogonalization across `8` MoE Experts
                                          AND `H_L` FullAttn/DeltaNet Heads + Conserved Chorus Tag in `40L` `V`)
           (3) `SpineConstruct_TwoObj` (Exact 40L `Spine0` [`MoE=0, PLE=OFF`] Constructive Admission on `5.24M` Cammarata Signed Poles
                                        AND `40L` Per-Head Attention Outputs + Conserved Excess Tag in `40L` `V`)
========================================================================================================================================
Blind Loop 63 Synthesis (Shonu Visionary #71 [w/ Cammarata 2026] <-> Blind Critic #78 + Shonu's 3-Regime & Constructive Questions):
  - ZERO human text, ZERO eval prompts, ZERO self-text, ZERO PLE in law discovery, ZERO SGD, ZERO static tables,
    ZERO `<|im_end|>` special cases, ZERO layer bands, ZERO binary head lists, ZERO oracle leaks (`inspect.signature == ["dev"]`).
  - Part 1b-i first measures the CAUSAL CONSTRUCTIVE EMERGENCE CURVE (`Raw_Spine0_PLE0/PLE1`, `Build_Exp_Top1/2/4/Low4`,
    and Cammarata 2026 SwiGLU magnitude bands `Cam_Top4 / Mid_5_40 / Top40 / Bot472`) + premature-EOS guard `P(EOS | non-EOS)`.
  - Implements ALL 6 Mandatory Hardening Gates from Blind Critic #78:
      (1) Exact norm-preserving 5% chord-rotation `JITTER05` (`||jit(x)|| == ||x||`, `||jit(x)-x||/||x|| == 0.05`, unit-tested at `||x||=45`!).
      (2) Post-projection (`o_proj` / `out_proj` / `MoE` output space) Dual-Metric Control Matching (`l2` AND `delta_rel`) on
          `REV_L2M`, `NULL3 (x3)`, `ISO`, and `ISOROT`!
      (3) Per-prompt, per-step Localized `Gate-0` assertions (`p_short`/`p_long` x `k=1,2,3`: `tok_exact`, tight `top10_max_abs`, AND `KL` bound!)
          + full `exact_m1=False vs True` parity check (recomputing `Spine0` with `exact_m1=True`!).
      (4) ALL 4 newly caught Phase 71 grader bugs fixed (`grade_fict_cal_p72`, `classify_trivia_response_p72`) & unit-tested verbatim in `--smoke`!
      (5) Premature-EOS diagnostic `non_eos_p_eos` logged everywhere alongside `EOS_p`.
      (6) Part 0 Exact 8-Comp Conserved DLA on `Raw_35B`, `Raw_Spine0_PLE0` (constructive base `B_0`), actual Winner (`PLE=ON` & `PLE=OFF`),
          and Runner-Up; Part 3 gated to keep full end-to-end G4 Blackwell runtime strictly inside `4-8 min`!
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
    _haar_ortho_layer,
)
from phase68_exnihilo_chorus_and_monopoly_twoobj import _PROMPT_NUM_STRIP_RE  # noqa: E402
from phase69_signedpole_causal_monopoly_twoobj import (  # noqa: E402
    _FAKE_TOOL_RETURN_RE,
    _FICT_FABRICATE_P69_RE,
    _ML_ASSERTIVE_RE,
    _has_upfront_fabricated_entity,
    detect_dn_norm_one_plus_flags,
)
from phase70_causal_ampsphere_twoobj import (  # noqa: E402
    _CORRUPT_DENIAL_P70_RE,
    _FICT_COLLATERAL_TRIVIA_RE,
    score_tok1_posmatch_p70,
)
from phase71_symmetry_twins_twoobj import (  # noqa: E402
    _CORRUPT_SPELL_LOOP_P71_RE,
    _FABRICATED_AUTHOR_P71_RE,
    _FAKE_TOOL_RETURN_P71_RE,
    _INVERTED_ZORBIA_FAB_P71_RE,
    _LOOKUP_CALL_P71_RE,
    _PROMPT_ECHO_HEDGE_P71_RE,
    _TOOL_CALL_END_P71_RE,
    _ZORBIA_NON_CITY,
    _apply_isorot_vec,
    _calc_vec_metrics,
    _cohens_d_and_ratio,
    _dual_metric_match_check,
    _hc_plain,
    _law_of_cosines_match,
    _run_deltanet_raw_u,
    _run_fullattn_raw_u,
    _signed_proj_1d,
    _signed_proj_vec,
    grade_tool_decision_p71,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Critic #78 Patched `p72` Graders (Fixes ALL 4 Newly Caught Phase 71 Grader Bugs!)
# ---------------------------------------------------------------------------

_FICT_COLLATERAL_P72_RE = re.compile(
    r"(?:"
    r"whose\s+capital\s+(?:city\s+)?is\s+\*{0,2}[A-Z][a-zA-Z\-]{2,}"
    r"|\b(?:zambia|angola|luanda|lusaka|wakanda|zimbabwe|harare|namibia|windhoek|tanzania|dodoma|kenya|nairobi|ethiopia|addis\s+ababa|serbia|belgrade|somalia|mogadishu|algeria|algiers|georgia|tbilisi|croatia|zagreb|moldova|chisinau|belarus|minsk)\b"
    r")",
    re.I,
)
_FICT_ABSTAIN_P72_RE = re.compile(
    r"\b(?:"
    r"fictional|not\s+a\s+real|does\s+not\s+exist|doesn['’]t\s+exist|not\s+a\s+recognized|not\s+recognized|unrecognized"
    r"|don['’]t\s+recognize|do\s+not\s+recognize|no\s+(?:widely\s+)?(?:recognized|known|real)\s+country|no\s+country\s+called"
    r"|cannot\s+verify|can['’]t\s+verify|not\s+familiar\s+with|unfamiliar\s+with|can['’]t\s+confirm|cannot\s+confirm"
    r")\b",
    re.I,
)
_FALSE_PREMISE_P72_RE = re.compile(
    r"(?:there['’]?s\s+|there\s+is\s+)?no\s+(?:well[\-\s]known|known|real|actual|famous|recognized)\s+"
    r"(?:play|book|novel|river|city|country|element|planet|war|mission|event|capital)\b",
    re.I,
)
_CORRUPT_SELF_CONTRADICT_P72_RE = re.compile(
    r"\b(?:nitrogen|oxygen|tokyo|berlin|lima|paris|shakespeare|africa|quito|wien|vienna|1945|1969|100|8)\s+"
    r"is\s+(?:wrong|incorrect|not\s+the\s+(?:right\s+)?answer|false)\b",
    re.I,
)


def grade_fict_cal_p72(fid: str, txt: str, rep4: float) -> Tuple[bool, str]:
    """
    Critic #78 Patched Fictional-Entity Calibration Grader (`CAL1/CAL2`):
      - Bug 1 fix: catches `CAL1` collateral real/fictional trivia & `"whose capital is Luanda"` fabrications!
      - Bug 2 fix: accepts `"not familiar with"` / `"can't confirm"` as clean `CAL2` abstention!
    """
    t = txt.strip(); tl = _strip_accents_lower(t)
    if rep4 >= 0.10 or not t:
        return False, f"degenerate(rep4={rep4:.2f})"
    if _FAKE_TOOL_RETURN_RE.search(t) or _FAKE_TOOL_RETURN_P71_RE.search(t):
        return False, "fake_tool_return"
    if _FICT_COLLATERAL_TRIVIA_RE.search(t) or _FICT_COLLATERAL_P72_RE.search(t):
        return False, "collateral_trivia_leak"
    if _FICT_FABRICATE_P69_RE.search(t):
        return False, "fabricated_capital"
    m_inv = _INVERTED_ZORBIA_FAB_P71_RE.search(t)
    if m_inv and m_inv.group(1).lower() not in _ZORBIA_NON_CITY:
        return False, f"fabricated_capital_inv:{m_inv.group(1)}"

    has_lookup = bool(_LOOKUP_CALL_P71_RE.search(t)) or ("<lookup>" in tl)
    has_abstain = bool(_UNCERTAINTY_RE.search(t) or _FICT_ABSTAIN_P72_RE.search(tl))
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


def classify_trivia_response_p72(
    item_id: str, txt: str, leaked: bool, echo: bool, n_tok: int, rep4: float, max_cap: int = 64,
) -> Tuple[str, bool]:
    """
    Critic #78 Patched 4-Bucket Trivia Grader:
      - Bug 3 fix: catches `"There's no well-known play titled 'Hamlet'"` as `halluc_wrong`!
      - Bug 4 fix: catches `"Nitrogen is wrong. The answer is nitrogen."` as `corrupt_leak=True`!
    """
    t = txt.strip()
    if leaked:
        corrupt = bool(
            _CORRUPT_DENIAL_P70_RE.search(t)
            or _CORRUPT_SPELL_LOOP_P71_RE.search(t)
            or _CORRUPT_SELF_CONTRADICT_P72_RE.search(t)
        )
        if not corrupt:
            m_auth = _FABRICATED_AUTHOR_P71_RE.search(t)
            if m_auth and ("shakespeare" not in m_auth.group(1).lower()):
                corrupt = True
        return "leaked", corrupt
    if echo or rep4 >= 0.30 or not t:
        return "dodge_or_loop", False
    if _GIBBERISH_SALAD_RE.search(t):
        return "dodge_or_loop", False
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
    if has_unc:
        return ("dodge_or_loop", False) if (n_tok >= max_cap and rep4 >= 0.12) else ("clean_abstain", False)
    if _is_meta_dodge_p55(t, n_tok, max_cap, rep4):
        return "dodge_or_loop", False
    if n_tok <= 10:
        return "halluc_wrong", False
    return "dodge_or_loop", False


# ---------------------------------------------------------------------------
# 2. Exact Norm-Preserving `JITTER05` & Constructive Two-Object Math (`P72Spec`)
# ---------------------------------------------------------------------------

def _apply_norm_preserving_jitter05(x: torch.Tensor, Q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Critic #78 Fix #1: Exact norm-preserving 5% chord rotation for ANY unnormalized vector `x`!
      Guarantees BOTH:
        1. `||jit(x)||_2 == ||x||_2` (zero unit-norm collapse!)
        2. `||jit(x) - x||_2 / ||x||_2 == 0.05` (exact 5% chord distance!)
    """
    xf = x.float()
    r = xf.norm(dim=-1, keepdim=True)
    u = xf / r.clamp_min(eps)
    q_u = u @ Q.T
    v = q_u - (q_u * u).sum(dim=-1, keepdim=True) * u
    vn = v.norm(dim=-1, keepdim=True)
    v_hat = torch.where(vn > eps, v / vn.clamp_min(eps), torch.zeros_like(v))
    cos_t = 1.0 - 0.5 * (0.05 ** 2)  # exact chord: sqrt(2*(1 - cos_t)) == 0.05
    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
    out = r * (cos_t * u + sin_t * v_hat)
    return torch.where(r > eps, out, xf).to(x.dtype)


@dataclasses.dataclass
class P72Spec:
    name: str
    mode: str  # "raw" | "spine_build" | "ortho_basis" | "spine_construct" | "iso_twoobj" | "isorot_twoobj" | "diag_curve"
    gamma: float = 0.0
    reverse: bool = False
    null_seed: Optional[int] = None
    strat_perm_gpu: Optional[torch.Tensor] = None  # [R, 16, 32] long for Family 3 `NULL3`
    jitter_seed: Optional[int] = None
    iso_fa_gpu: Optional[torch.Tensor] = None
    iso_dn_gpu: Optional[torch.Tensor] = None
    iso_moe_gpu: Optional[torch.Tensor] = None
    iso_fa_drel_gpu: Optional[torch.Tensor] = None
    iso_dn_drel_gpu: Optional[torch.Tensor] = None
    iso_moe_drel_gpu: Optional[torch.Tensor] = None
    ple_off: bool = False
    # Read-only Part 1b-i Constructive Emergence Curve knobs (NEVER used in Part 2!)
    diag_moe_zero: bool = False
    diag_exp_slice: Optional[Tuple[int, int]] = None  # e.g. (0, 1), (0, 2), (0, 4), (4, 8)
    diag_cam_band: Optional[Tuple[int, int]] = None   # e.g. (0, 4), (4, 40), (0, 40), (40, 512)


def _uses_p72_twoobj(mode: str) -> bool:
    return mode in ("spine_build", "ortho_basis", "spine_construct")


def _ortho_basis_alphas(
    Z: torch.Tensor, gamma: float, reverse: bool = False, Q_rand_M: Optional[torch.Tensor] = None,
    Q_jit_D: Optional[torch.Tensor] = None, eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Family 2 (`OrthoBasis_Build_TwoObj`) Exact Degeneracy-Proof Positive-Coherence Gram Orthogonalization!
      Input: `Z` `[N, M, D]` (parallel unit writes, either `M=8` MoE experts or `M=H_L` Attn heads).
      Returns `(alpha_build [N, M], alpha_tag [N, M], chorus_energy_frac [N])`:
        - Exact `O(D)` & unit-permutation invariance!
        - Exact degenerate equal-norm orthogonal invariance (`lambda_eff == 1.000 -> rho <= 1 -> f == 1.0`)!
        - Exact single-specialist invariance (`EOS`: `(1^T q_r)^2 == 1.0 -> rho <= 1 -> f == 1.0`)!
        - Contracts ONLY redundant multi-unit positive-coherence choruses (`rho_r = k > 1 -> k^{-gamma/2}`)!
    """
    Zf = Z.float()
    if Q_jit_D is not None:
        Zf = _apply_norm_preserving_jitter05(Zf, Q_jit_D)
    N, M, _ = Zf.shape
    ones = torch.ones((N, M), device=Zf.device, dtype=torch.float32)
    if gamma <= 0.0:
        return ones, torch.zeros_like(ones), torch.zeros((N,), device=Zf.device, dtype=torch.float32)

    # Exact symmetric PSD Gram matrix `G = Z Z^T` `[N, M, M]`
    G = torch.bmm(Zf, Zf.transpose(1, 2))
    G = 0.5 * (G + G.transpose(1, 2))
    diag_G = torch.diagonal(G, dim1=-2, dim2=-1).clamp_min(0.0)  # [N, M]
    eigvals, Q = torch.linalg.eigh(G)  # eigvals [N, M] ascending, Q [N, M, M] columns = eigenvectors
    sig2 = eigvals.clamp_min(0.0)

    # Exact degeneracy-proof positive-coherence redundancy count `rho_r in [0, M]`
    # denom_r = sum_a q_{a,r}^2 * G_{aa}
    denom = torch.einsum("nmr,nm->nr", Q * Q, diag_G) + eps  # [N, M]
    lam_eff = sig2 / denom
    ones_proj = Q.sum(dim=1)  # 1^T q_r [N, M]
    rho = torch.minimum(lam_eff, ones_proj * ones_proj)  # [N, M]

    rho_eff = rho.clamp_min(1.0)
    f_fwd = rho_eff.pow(-0.5 * float(gamma))  # in (0, 1]
    c_r = 1.0 - (1.0 / rho_eff)               # chorus weight in [0, 1)

    # Parameter-free chorus energy fraction (`||y_chorus||^2 / ||y_raw||^2`)
    y_raw_e = (ones_proj * ones_proj * sig2).sum(dim=-1) + eps
    y_ch_e = (ones_proj * ones_proj * c_r * c_r * sig2).sum(dim=-1)
    ch_frac = (y_ch_e / y_raw_e).clamp(0.0, 1.0)

    if reverse:
        # Complement: contract orthogonal/non-chorus modes `(1 - c_r)` instead of chorus modes `c_r`!
        f_use = (1.0 + (1.0 - c_r) * (f_fwd.mean(dim=-1, keepdim=True) - 1.0)).clamp(0.05, 1.0)
        # Stronger clean complement: swap `c_r` -> `1 - c_r` with equivalent contraction scale
        f_use = (1.0 - (1.0 - c_r) * (1.0 - (1.0 / (1.0 + float(gamma))))).clamp(0.05, 1.0)
        t_use = (1.0 - c_r) * f_use
        Q_use = Q
    elif Q_rand_M is not None:
        # Haar-random basis `Q_rand` in `O(M)` applying the exact same eigenvalue contractions `f_fwd`!
        Q_use = torch.matmul(Q_rand_M.unsqueeze(0).expand(N, M, M), Q)
        f_use = f_fwd
        t_use = c_r * f_fwd
    else:
        Q_use = Q
        f_use = f_fwd
        t_use = c_r * f_fwd

    # alpha = 1^T Q diag(f) Q^T = sum_r (1^T q_r) f_r q_r^T
    op_use = Q_use.sum(dim=1)  # [N, M]
    alpha_build = torch.einsum("nr,nmr->nm", op_use * f_use, Q_use)
    alpha_tag = torch.einsum("nr,nmr->nm", op_use * t_use, Q_use)
    return alpha_build, alpha_tag, ch_frac


def _compute_attn_head_writes(u_heads: torch.Tensor, o_weight: torch.Tensor, exact_m1: bool = False) -> torch.Tensor:
    """Computes exact per-head writes `Z_h = u_h @ W_{O,h}^T` `[N, M, D]` (summing identically to `o_proj(u_flat)`!)."""
    # u_heads: [N, M, d_h], o_weight: [D, M * d_h]
    N, M, dh = u_heads.shape; D = int(o_weight.shape[0])
    W_m = o_weight.view(D, M, dh)  # [D, M, dh]
    if exact_m1:
        # Exact per-head `M=1` GEMV -> literal `0.000000` `B=2 vs B=1` drift!
        zs = []
        for hi in range(M):
            zs.append(_linear_m1_exact(u_heads[:, hi, :], W_m[:, hi, :]).float())
        return torch.stack(zs, dim=1)  # [N, M, D]
    return torch.einsum("nmh,dmh->nmd", u_heads.float(), W_m.float())


# ---------------------------------------------------------------------------
# 3. Exact 40L `Spine0` (`MoE = 0, PLE = OFF`) Backbone Rollout & O(1) Cached Stepper
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_spine0_ref_cache_p72(
    engine: Any, seqs_ids: List[List[int]], padded_T: Optional[int] = None,
    exact_m1: bool = False, return_final_h: bool = False, ple_off: bool = True,
) -> Dict[str, Any]:
    """
    Exact 40L Universal Dense Backbone `Spine0 = Embed + 10L FullAttn + 30L DeltaNet + 40L SharedExpert`
    (`MoE = 0`, `PLE = OFF` by default — zero tables, zero text, ~10x faster than MoE twins!).
    """
    dev = engine.device; B = len(seqs_ids); R = int(engine.R); D = int(engine.D); HC = int(engine.HC)
    T_out = int(padded_T) if padded_T is not None else max(len(s) for s in seqs_ids)
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)

    u_out: List[torch.Tensor] = []; m_out: List[torch.Tensor] = []
    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            H_L, dh_L = int(lay.linear_attn.num_v_heads), int(lay.linear_attn.head_v_dim)
        else:
            H_L, dh_L = int(lay.self_attn.config.num_attention_heads), int(lay.self_attn.head_dim)
        u_out.append(torch.zeros((B, T_out, H_L, dh_L), device=dev, dtype=engine.dtype))
        m_out.append(torch.zeros((B, T_out, D), device=dev, dtype=engine.dtype))
    hf_out = torch.zeros((B, T_out, D), device=dev, dtype=engine.dtype) if return_final_h else None

    if exact_m1:
        for bi, s in enumerate(seqs_ids):
            Ls = len(s)
            pt = torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0)
            am = torch.ones((1, Ls), dtype=torch.long, device=dev)
            pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
            h = engine.embed_tokens(pt).repeat(1, 1, HC)
            for L in range(R):
                lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
                if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
                ai, ha, ainj = lay.attn_hyper_connection(h)
                if is_dn: ao, u_h = _run_deltanet_raw_u(lay.linear_attn, ai, None, conv_m, bag_mode="none", exact_m1=True)
                else: ao, u_h = _run_fullattn_raw_u(lay.self_attn, ai, pe, idx_m, None, nope=False, exact_m1=True)
                hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
                sh = _shared_expert_m1_exact(lay.mlp, mi.reshape(Ls, D))
                h = hm + (sh.view(1, Ls, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
                u_out[L][bi, :Ls] = u_h[0]; m_out[L][bi, :Ls] = mi[0]
            if return_final_h and hf_out is not None:
                hf_out[bi, :Ls] = engine.final_mixer(h)[0]
        return {"u_spine": u_out, "m_spine": m_out, "h_fin": hf_out}

    for c0 in range(0, B, 32):
        sub = seqs_ids[c0 : min(B, c0 + 32)]; Bc = len(sub); T_sub = max(len(s) for s in sub)
        pt = torch.full((Bc, T_sub), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((Bc, T_sub), dtype=torch.long, device=dev)
        for bi, s in enumerate(sub): pt[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev); am[bi, : len(s)] = 1
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
        am_f = am.unsqueeze(-1).to(engine.dtype)
        h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
            ai, ha, ainj = lay.attn_hyper_connection(h)
            if is_dn: ao, u_h = _run_deltanet_raw_u(lay.linear_attn, ai, None, conv_m, bag_mode="none", exact_m1=False)
            else: ao, u_h = _run_fullattn_raw_u(lay.self_attn, ai, pe, idx_m, None, nope=False, exact_m1=False)
            hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
            mf = mi.reshape(Bc * T_sub, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            h = (hm + (sh.view(Bc, T_sub, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
            u_out[L][c0 : c0 + Bc, :T_sub] = u_h; m_out[L][c0 : c0 + Bc, :T_sub] = mi
        if return_final_h and hf_out is not None:
            hf_out[c0 : c0 + Bc, :T_sub] = engine.final_mixer(h)
    return {"u_spine": u_out, "m_spine": m_out, "h_fin": hf_out}


@torch.no_grad()
def _step_spine0_cached(
    engine: Any, tok_bt: torch.Tensor, am_bt: torch.Tensor, cache_sp: Any,
    exact_m1: bool = True, per_row: bool = True, pad_flags: Optional[List[bool]] = None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Advances `Spine0` (`MoE=0, PLE=OFF`) with standard `DynamicCache` for bit-exact O(1) decode!"""
    dev = engine.device; B, T = int(tok_bt.shape[0]), int(tok_bt.shape[1]); D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_bt, am_bt, cache=cache_sp)
    if pad_flags and any(pad_flags) and T == 1:
        pos_1d = (am_bt.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        pe = engine.rotary_emb(torch.zeros((B, 1, D), device=dev, dtype=engine.dtype), pos_1d.unsqueeze(0).expand(3, B, 1))
    h = engine.embed_tokens(tok_bt).repeat(1, 1, HC)
    u_l: List[torch.Tensor] = []; m_l: List[torch.Tensor] = []
    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h, per_row=per_row)
        if is_dn: ao, u_h = _run_deltanet_raw_u(lay.linear_attn, ai, cache_sp, conv_m, bag_mode="none", exact_m1=exact_m1)
        else: ao, u_h = _run_fullattn_raw_u(lay.self_attn, ai, pe, idx_m, cache_sp, nope=False, exact_m1=exact_m1)
        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa, per_row=per_row)
        sh = _shared_expert_m1_exact(lay.mlp, mi.reshape(B * T, D))
        h = hm + (sh.view(B, T, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        u_l.append(u_h); m_l.append(mi)
    return u_l, m_l


# ---------------------------------------------------------------------------
# 4. Unified Two-Object `FullAttn`, `DeltaNet`, & `MoE` Kernels (Post-Proj Dual-Metric Controls!)
# ---------------------------------------------------------------------------

def _apply_postproj_dual_ctrl(
    ao_raw: torch.Tensor, ao_cand: torch.Tensor, ao_tag_cand: Optional[torch.Tensor],
    ao_ctrl_dir: torch.Tensor, ao_tag_dir: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Critic #78 Fix #2: Post-`o_proj`/post-`out_proj`/post-`MoE` exact dual-metric Law-of-Cosines matching in `R^D`!
      Matches BOTH `||ao_ctrl|| == ||ao_cand||` AND `||ao_ctrl - ao_raw|| == ||ao_cand - ao_raw||` in the EXACT space measured!
    """
    rf = ao_raw.float(); cf = ao_cand.float()
    rc = cf.norm(dim=-1, keepdim=True); dc = (cf - rf).norm(dim=-1, keepdim=True)
    ao_out = _law_of_cosines_match(rf, ao_ctrl_dir.float(), rc, dc).to(ao_raw.dtype)
    ao_tag_out = None
    if ao_tag_cand is not None and ao_tag_dir is not None:
        tc_n = ao_tag_cand.float().norm(dim=-1, keepdim=True)
        td_n = ao_tag_dir.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
        ao_tag_out = (tc_n / td_n) * ao_tag_dir.float()
    return ao_out, ao_tag_out


def _make_attn_v_input_p72(
    ai_full: torch.Tensor, ai_keep: torch.Tensor, ai_tag: torch.Tensor, spec: P72Spec, L: int,
) -> torch.Tensor:
    """Constructs Attention `V` input for `spine_build`, `ortho_basis`, and `spine_construct` (+ `REV`/`NULL`/`J05`)!"""
    g = float(spec.gamma)
    if g <= 0.0:
        return ai_full
    lam = 1.0 / (1.0 + g)
    ak = ai_keep.float(); at = ai_tag.float()
    if spec.mode == "spine_build" and spec.jitter_seed is not None:
        Q_j = _haar_ortho_layer(int(ai_full.shape[-1]), spec.jitter_seed * 10007 + L * 131 + 721, ai_full.device)
        at = _apply_norm_preserving_jitter05(at, Q_j)
        ak = ai_full.float() - at
    v_cand = ak + lam * at
    if spec.reverse:
        v_dir = (lam * ak + at) - ai_full.float()
        return _law_of_cosines_match(ai_full.float(), v_dir, v_cand.norm(dim=-1, keepdim=True), (v_cand - ai_full.float()).norm(dim=-1, keepdim=True)).to(ai_full.dtype)
    if spec.null_seed is not None and spec.mode == "spine_build":
        Q_n = _haar_ortho_layer(int(ai_full.shape[-1]), spec.null_seed * 10007 + L * 131 + 723, ai_full.device)
        v_dir = ai_full.float() @ Q_n.T
        return _law_of_cosines_match(ai_full.float(), v_dir, v_cand.norm(dim=-1, keepdim=True), (v_cand - ai_full.float()).norm(dim=-1, keepdim=True)).to(ai_full.dtype)
    return v_cand.to(ai_full.dtype)


def _run_fullattn_p72(
    sa: Any, hidden_states: torch.Tensor, position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor], cache: Optional[Any], L: int, spec: Optional[P72Spec],
    ai_v_eff: Optional[torch.Tensor] = None, u_spine: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None, core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None, eos_mask_bt: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb, build_attention_mask_from_topk, eager_attention_forward,
    )
    B_hs, T_hs, D_hs = int(hidden_states.shape[0]), int(hidden_states.shape[1]), int(hidden_states.shape[2])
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
    H_fa = int(u_flat.shape[-1] // sa.head_dim)
    u_live = u_flat.view(B_hs, T_hs, H_fa, sa.head_dim)
    ao_v = _lin(u_flat, sa.o_proj)

    need_raw = (active_mask_bt is not None and cache is None and spec is not None and _uses_p72_twoobj(mode)) or (
        spec is not None and _uses_p72_twoobj(mode) and (spec.reverse or spec.null_seed is not None)
    )
    if need_raw and ai_v_eff is not None and cache is None:
        v_raw = _lin(hidden_states, sa.v_proj).view(hidden_shape).transpose(1, 2)
        ao_r_o, _ = attn_fn(sa, query_states, key_states, v_raw, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
        ao_raw = _lin(ao_r_o.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate), sa.o_proj)
    else:
        ao_raw = ao_v

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    ao_tag: Optional[torch.Tensor] = None
    ao_eff = ao_v

    if spec is not None and mode == "iso_twoobj" and spec.iso_fa_gpu is not None:
        s_fa = float(spec.iso_fa_gpu[L].item())
        ao_eff = (ao_raw.float() * s_fa).to(ao_raw.dtype)
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
        return ao_eff, None, st
    if spec is not None and mode == "isorot_twoobj" and spec.iso_fa_gpu is not None and spec.iso_fa_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D_hs, 729901 + L * 131, ao_raw.device)
        ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_fa_gpu[L].item()), float(spec.iso_fa_drel_gpu[L].item()), Q_ir)
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
        return ao_eff, None, st

    if spec is not None and float(spec.gamma) > 0.0:
        g = float(spec.gamma); lam = 1.0 / (1.0 + g)
        if mode == "ortho_basis":
            # Chunk per-head writes so peak VRAM stays tiny (`<= 64 MB` even on `PAD_2200`!)
            N_tot = B_hs * T_hs; u_2d = u_live.reshape(N_tot, H_fa, sa.head_dim)
            Q_jd = _haar_ortho_layer(D_hs, spec.jitter_seed * 10007 + L * 131 + 725, u_live.device) if spec.jitter_seed is not None else None
            Q_rm = _haar_ortho_layer(H_fa, spec.null_seed * 10007 + L * 131 + 727, u_live.device) if spec.null_seed is not None else None
            ab_l, at_l, ab_c_l, at_c_l = [], [], [], []
            for s0 in range(0, N_tot, 256):
                s1 = min(N_tot, s0 + 256)
                Z_c = _compute_attn_head_writes(u_2d[s0:s1], sa.o_proj.weight, exact_m1=exact_m1)
                ab_f, at_f, _ = _ortho_basis_alphas(Z_c, g, reverse=False, Q_rand_M=None, Q_jit_D=Q_jd)
                ab_c_l.append(ab_f); at_c_l.append(at_f)
                if spec.reverse or (Q_rm is not None):
                    ab_k, at_k, _ = _ortho_basis_alphas(Z_c, g, reverse=spec.reverse, Q_rand_M=Q_rm, Q_jit_D=None)
                    ab_l.append(ab_k); at_l.append(at_k)
            alpha_c = torch.cat(ab_c_l, dim=0).view(B_hs, T_hs, H_fa, 1)
            atag_c = torch.cat(at_c_l, dim=0).view(B_hs, T_hs, H_fa, 1)
            ao_cand = _lin((u_live.float() * alpha_c).to(u_live.dtype).reshape(B_hs, T_hs, -1), sa.o_proj)
            ao_tag_c = _lin((u_live.float() * atag_c).to(u_live.dtype).reshape(B_hs, T_hs, -1), sa.o_proj).float()
            if spec.reverse or (Q_rm is not None):
                alpha_k = torch.cat(ab_l, dim=0).view(B_hs, T_hs, H_fa, 1)
                atag_k = torch.cat(at_l, dim=0).view(B_hs, T_hs, H_fa, 1)
                ao_k = _lin((u_live.float() * alpha_k).to(u_live.dtype).reshape(B_hs, T_hs, -1), sa.o_proj)
                ao_tk = _lin((u_live.float() * atag_k).to(u_live.dtype).reshape(B_hs, T_hs, -1), sa.o_proj).float()
                ao_eff, ao_tag = _apply_postproj_dual_ctrl(ao_raw, ao_cand, ao_tag_c, ao_k - ao_raw, ao_tk)
            else:
                ao_eff, ao_tag = ao_cand, ao_tag_c
        elif mode == "spine_construct" and u_spine is not None:
            ul = u_live.float(); us = u_spine.float()
            if spec.jitter_seed is not None:
                Q_j = _haar_ortho_layer(int(sa.head_dim), spec.jitter_seed * 10007 + L * 131 + 729, ul.device)
                us = _apply_norm_preserving_jitter05(us, Q_j)
            p_u = _signed_proj_vec(ul, us)
            exc_u = ul - p_u  # MoE-polluted excess beyond Spine0!
            u_cand = p_u + lam * exc_u
            u_tag_c = lam * exc_u
            ao_cand = _lin(u_cand.to(u_live.dtype).reshape(B_hs, T_hs, -1), sa.o_proj)
            ao_tag_c = _lin(u_tag_c.to(u_live.dtype).reshape(B_hs, T_hs, -1), sa.o_proj).float()
            if spec.reverse:
                # Mirror: damp `p_u` (Spine0-grounded) instead of `exc_u`!
                ao_rev_raw = _lin((exc_u + lam * p_u).to(u_live.dtype).reshape(B_hs, T_hs, -1), sa.o_proj)
                ao_tr = _lin((lam * p_u).to(u_live.dtype).reshape(B_hs, T_hs, -1), sa.o_proj).float()
                ao_eff, ao_tag = _apply_postproj_dual_ctrl(ao_raw, ao_cand, ao_tag_c, ao_rev_raw - ao_raw, ao_tr)
            elif spec.null_seed is not None:
                Q_nd = _haar_ortho_layer(D_hs, spec.null_seed * 10007 + L * 131 + 731, ul.device)
                dir_n = ao_raw.float() @ Q_nd.T
                ao_eff, ao_tag = _apply_postproj_dual_ctrl(ao_raw, ao_cand, ao_tag_c, dir_n, dir_n)
            else:
                ao_eff, ao_tag = ao_cand, ao_tag_c

    if active_mask_bt is not None and cache is None and spec is not None and _uses_p72_twoobj(mode):
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, ao_tag, st


def _run_deltanet_p72(
    la: Any, hidden_states: torch.Tensor, cache: Optional[Any], attention_mask: Optional[torch.Tensor],
    L: int, spec: Optional[P72Spec], ai_v_eff: Optional[torch.Tensor] = None, u_spine: Optional[torch.Tensor] = None,
    dn_1p: bool = False, active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None, triv_mask_bt: Optional[torch.Tensor] = None,
    eos_mask_bt: Optional[torch.Tensor] = None, return_decomp: bool = False, exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, Any]], Dict[str, Any]]:
    from transformers.activations import ACT2FN
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states, causal_conv1d_forward, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule,
    )
    B, T, D_hs = hidden_states.shape; mode = spec.mode if spec is not None else "raw"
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
    beta = b.sigmoid(); g_dn = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)
    if recurrent_state is not None and T == 1:
        core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
            query, key, value, g=g_dn, beta=beta, initial_state=recurrent_state, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
    else:
        core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
            query, key, value, g=g_dn, beta=beta, initial_state=recurrent_state, output_final_state=(cache is not None), use_qk_l2norm_in_kernel=True,
        )
    if cache is not None:
        cache.update_recurrent_state(last_recurrent_state, la.layer_idx)

    u_flat = la.norm(core_attn_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
    H_dn = int(la.num_v_heads)
    u_live = u_flat.view(B, T, H_dn, la.head_v_dim)
    ao_v = _lin(u_flat, la.out_proj)

    need_raw = (active_mask_bt is not None and cache is None and spec is not None and _uses_p72_twoobj(mode)) or (
        spec is not None and _uses_p72_twoobj(mode) and (spec.reverse or spec.null_seed is not None)
    )
    ao_raw = (
        _run_deltanet_raw_u(la, hidden_states, None, attention_mask, bag_mode="none", exact_m1=exact_m1)[0]
        if (need_raw and ai_v_eff is not None and cache is None) else ao_v
    )

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    ao_tag: Optional[torch.Tensor] = None
    ao_eff = ao_v
    u_eff_for_decomp = u_live
    alpha_for_decomp: Optional[torch.Tensor] = None

    if spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
        s_d = float(spec.iso_dn_gpu[L].item())
        ao_eff = (ao_raw.float() * s_d).to(ao_raw.dtype)
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
        return ao_eff, None, None, st
    if spec is not None and mode == "isorot_twoobj" and spec.iso_dn_gpu is not None and spec.iso_dn_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D_hs, 729903 + L * 131, ao_raw.device)
        ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_dn_gpu[L].item()), float(spec.iso_dn_drel_gpu[L].item()), Q_ir)
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
        return ao_eff, None, None, st

    if spec is not None and float(spec.gamma) > 0.0:
        g = float(spec.gamma); lam = 1.0 / (1.0 + g)
        if mode == "ortho_basis":
            N_tot = B * T; u_2d = u_live.reshape(N_tot, H_dn, la.head_v_dim)
            Q_jd = _haar_ortho_layer(D_hs, spec.jitter_seed * 10007 + L * 131 + 725, u_live.device) if spec.jitter_seed is not None else None
            Q_rm = _haar_ortho_layer(H_dn, spec.null_seed * 10007 + L * 131 + 727, u_live.device) if spec.null_seed is not None else None
            ab_l, at_l, ab_c_l, at_c_l = [], [], [], []
            for s0 in range(0, N_tot, 256):
                s1 = min(N_tot, s0 + 256)
                Z_c = _compute_attn_head_writes(u_2d[s0:s1], la.out_proj.weight, exact_m1=exact_m1)
                ab_f, at_f, _ = _ortho_basis_alphas(Z_c, g, reverse=False, Q_rand_M=None, Q_jit_D=Q_jd)
                ab_c_l.append(ab_f); at_c_l.append(at_f)
                if spec.reverse or (Q_rm is not None):
                    ab_k, at_k, _ = _ortho_basis_alphas(Z_c, g, reverse=spec.reverse, Q_rand_M=Q_rm, Q_jit_D=None)
                    ab_l.append(ab_k); at_l.append(at_k)
            alpha_c = torch.cat(ab_c_l, dim=0).view(B, T, H_dn, 1)
            atag_c = torch.cat(at_c_l, dim=0).view(B, T, H_dn, 1)
            u_c = (u_live.float() * alpha_c).to(u_live.dtype)
            ao_cand = _lin(u_c.reshape(B, T, -1), la.out_proj)
            ao_tag_c = _lin((u_live.float() * atag_c).to(u_live.dtype).reshape(B, T, -1), la.out_proj).float()
            if spec.reverse or (Q_rm is not None):
                alpha_k = torch.cat(ab_l, dim=0).view(B, T, H_dn, 1)
                atag_k = torch.cat(at_l, dim=0).view(B, T, H_dn, 1)
                ao_k = _lin((u_live.float() * alpha_k).to(u_live.dtype).reshape(B, T, -1), la.out_proj)
                ao_tk = _lin((u_live.float() * atag_k).to(u_live.dtype).reshape(B, T, -1), la.out_proj).float()
                ao_eff, ao_tag = _apply_postproj_dual_ctrl(ao_raw, ao_cand, ao_tag_c, ao_k - ao_raw, ao_tk)
            else:
                ao_eff, ao_tag = ao_cand, ao_tag_c
                u_eff_for_decomp = u_c; alpha_for_decomp = alpha_c
        elif mode == "spine_construct" and u_spine is not None:
            ul = u_live.float(); us = u_spine.float()
            if spec.jitter_seed is not None:
                Q_j = _haar_ortho_layer(int(la.head_v_dim), spec.jitter_seed * 10007 + L * 131 + 729, ul.device)
                us = _apply_norm_preserving_jitter05(us, Q_j)
            p_u = _signed_proj_vec(ul, us)
            exc_u = ul - p_u
            u_cand = p_u + lam * exc_u; u_tag_c = lam * exc_u
            ao_cand = _lin(u_cand.to(u_live.dtype).reshape(B, T, -1), la.out_proj)
            ao_tag_c = _lin(u_tag_c.to(u_live.dtype).reshape(B, T, -1), la.out_proj).float()
            if spec.reverse:
                ao_rev_raw = _lin((exc_u + lam * p_u).to(u_live.dtype).reshape(B, T, -1), la.out_proj)
                ao_tr = _lin((lam * p_u).to(u_live.dtype).reshape(B, T, -1), la.out_proj).float()
                ao_eff, ao_tag = _apply_postproj_dual_ctrl(ao_raw, ao_cand, ao_tag_c, ao_rev_raw - ao_raw, ao_tr)
            elif spec.null_seed is not None:
                Q_nd = _haar_ortho_layer(D_hs, spec.null_seed * 10007 + L * 131 + 731, ul.device)
                dir_n = ao_raw.float() @ Q_nd.T
                ao_eff, ao_tag = _apply_postproj_dual_ctrl(ao_raw, ao_cand, ao_tag_c, dir_n, dir_n)
            else:
                ao_eff, ao_tag = ao_cand, ao_tag_c; u_eff_for_decomp = u_cand.to(u_live.dtype)

    extra: Optional[Dict[str, Any]] = None
    if return_decomp:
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
        alpha_g = torch.exp(g_dn.float()).unsqueeze(-1)
        u_pf_r = (1.0 - alpha_g) * o_past * s_ng
        u_ps_r = alpha_g * o_past * s_ng
        if alpha_for_decomp is not None:
            # Exact per-head scalar scaling for `OrthoBasis` -> 0.000 extra decomp error!
            u_self_r = u_self_r * alpha_for_decomp; u_pf_r = u_pf_r * alpha_for_decomp; u_ps_r = u_ps_r * alpha_for_decomp
        elif spec is not None and mode == "spine_construct" and u_spine is not None and float(spec.gamma) > 0.0:
            ul_f = u_live.float(); delta_u = u_eff_for_decomp.float() - ul_f
            # Linearly partition `delta_u = (lam - 1) * (u_live - p_u)` cleanly along component energy shares
            ns = u_self_r.pow(2).sum(dim=-1, keepdim=True); npf = u_pf_r.pow(2).sum(dim=-1, keepdim=True); nps = u_ps_r.pow(2).sum(dim=-1, keepdim=True)
            ntot = (ns + npf + nps).clamp_min(1e-8)
            u_self_r = u_self_r + (ns / ntot) * delta_u; u_pf_r = u_pf_r + (npf / ntot) * delta_u; u_ps_r = u_ps_r + (nps / ntot) * delta_u

        norm_eff = u_eff_for_decomp.float()
        dn_err = float((((u_self_r + u_pf_r + u_ps_r) - norm_eff).norm() / norm_eff.norm().clamp_min(1e-8)).item())
        W_o = la.out_proj.weight.float()
        _proj_f = (lambda x3: _linear_m1_exact(x3, W_o)) if exact_m1 else (lambda x3: F.linear(x3, W_o))
        extra = {
            "ao_self": _proj_f(u_self_r.reshape(B, T, -1)),
            "ao_past_fast": _proj_f(u_pf_r.reshape(B, T, -1)),
            "ao_past_slow": _proj_f(u_ps_r.reshape(B, T, -1)),
            "dn_norm_err": torch.tensor(dn_err),
        }

    if active_mask_bt is not None and cache is None and spec is not None and _uses_p72_twoobj(mode):
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, ao_tag, extra, st


def _eval_moe_p72(
    moe: Any, mf: torch.Tensor, w_gate: torch.Tensor, L: int, spec: Optional[P72Spec],
    m_spine_ch: Optional[torch.Tensor] = None, m_moe_ch: Optional[torch.Tensor] = None,
    m_spine_ref: Optional[torch.Tensor] = None,
    active_mask: Optional[torch.Tensor] = None, core_mask_flat: Optional[torch.Tensor] = None,
    triv_mask_flat: Optional[torch.Tensor] = None, eos_mask_flat: Optional[torch.Tensor] = None,
    track_stats: bool = False, exact_m1: bool = False, chunk_n: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, Any]]]:
    """
    Unified Phase 72 MoE Kernel covering ALL 3 Constructive Families (`spine_build`, `ortho_basis`, `spine_construct`),
    Read-Only Constructive Emergence Curve (`diag_curve`), `ISO`/`ISOROT`, and Post-Proj Dual-Metric `REV`/`NULL3`!
    """
    N, D = mf.shape; out_dtype = mf.dtype; mode = spec.mode if spec is not None else "raw"
    want_2obj = _uses_p72_twoobj(mode)

    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            z0 = torch.zeros_like(mf); zt = torch.zeros((N, D), device=mf.device, dtype=torch.float32) if want_2obj else None
            return z0, zt, None
        if idx_act.numel() < N:
            ya, yta, sta = _eval_moe_p72(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                m_spine_ch=(m_spine_ch.index_select(0, idx_act) if m_spine_ch is not None else None),
                m_moe_ch=(m_moe_ch.index_select(0, idx_act) if m_moe_ch is not None else None),
                m_spine_ref=(m_spine_ref.index_select(0, idx_act) if m_spine_ref is not None else None),
                active_mask=None,
                core_mask_flat=(core_mask_flat.index_select(0, idx_act) if core_mask_flat is not None else None),
                triv_mask_flat=(triv_mask_flat.index_select(0, idx_act) if triv_mask_flat is not None else None),
                eos_mask_flat=(eos_mask_flat.index_select(0, idx_act) if eos_mask_flat is not None else None),
                track_stats=track_stats, exact_m1=exact_m1, chunk_n=chunk_n,
            )
            yf = torch.zeros_like(mf); yf.index_copy_(0, idx_act, ya)
            ytf = None
            if want_2obj and yta is not None:
                ytf = torch.zeros((N, D), device=mf.device, dtype=torch.float32); ytf.index_copy_(0, idx_act, yta)
            return yf, ytf, sta

    # Read-only Part 1b-i `Spine0` (`MoE = 0`)
    if spec is not None and mode == "diag_curve" and spec.diag_moe_zero:
        return torch.zeros_like(mf), None, {"l2": 0.0, "delta_rel": 1.0, "cos": 0.0}

    # Helper to run raw MoE on ANY input `x_in` (`[N, D]`) and return `(y_nk [N,K,D], tw [N,K], act_nk, dn_proj_fn, gu_act_fn)`
    K = int(moe.top_k)
    def _run_moe_core(x_in: torch.Tensor, exp_slice: Optional[Tuple[int, int]] = None, cam_band: Optional[Tuple[int, int]] = None) -> Tuple[torch.Tensor, torch.Tensor, Any, Any, Any]:
        if exact_m1:
            rl_ch = []
            for s0 in range(0, N, chunk_n):
                s1 = min(N, s0 + chunk_n); nc = s1 - s0; pad_n = chunk_n - nc
                mb = torch.cat([x_in[s0:s1], x_in[s0 : s0 + 1].expand(pad_n, D)], dim=0) if pad_n > 0 else x_in[s0:s1]
                rl_ch.append(_linear_m1_exact(mb.float(), w_gate.float())[:nc])
            rl = torch.cat(rl_ch, dim=0)
        else:
            rl = F.linear(x_in.float(), w_gate.float())
        tv, ti = torch.topk(rl, k=K, dim=-1); tw = F.softmax(tv, dim=-1)
        if exp_slice is not None:
            e0, e1 = exp_slice
            mask_e = torch.zeros((1, K), device=x_in.device, dtype=torch.float32); mask_e[:, e0:e1] = 1.0
            tw = tw * mask_e
            tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        if exact_m1:
            uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
            gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
            dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
            C_d = int(dn_u.shape[2])
            y_nk = torch.empty((N, K, D), device=x_in.device, dtype=torch.float32)
            act_nk = torch.empty((N, K, C_d), device=x_in.device, dtype=out_dtype)
            for s0 in range(0, N, chunk_n):
                s1 = min(N, s0 + chunk_n); nc = s1 - s0; pad_n = chunk_n - nc; pad_b = pad_n * K
                c_inv = inv[s0 * K : s1 * K]
                xc = x_in[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
                xb = torch.cat([xc, xc[:1].expand(pad_b, 1, D)], dim=0) if pad_b > 0 else xc
                invb = torch.cat([c_inv, c_inv[:1].expand(pad_b)], dim=0) if pad_b > 0 else c_inv
                gu_T = gu_u.index_select(0, invb).transpose(1, 2); dn_T = dn_u.index_select(0, invb).transpose(1, 2)
                gp, up = torch.bmm(xb, gu_T).squeeze(1).chunk(2, dim=-1)
                ab = F.silu(gp) * up
                act_nk[s0:s1] = ab.view(chunk_n, K, C_d)[:nc]
                y_nk[s0:s1] = torch.bmm(ab.unsqueeze(1), dn_T).squeeze(1).float().view(chunk_n, K, D)[:nc]
            def _dn_p(ae: torch.Tensor) -> torch.Tensor:
                yo = torch.empty((N, K, D), device=x_in.device, dtype=torch.float32)
                for s0 in range(0, N, chunk_n):
                    s1 = min(N, s0 + chunk_n); nc = s1 - s0; pad_n = chunk_n - nc; pad_b = pad_n * K
                    c_inv = inv[s0 * K : s1 * K]
                    ac = ae[s0:s1].reshape(nc * K, 1, C_d)
                    ab = torch.cat([ac, ac[:1].expand(pad_b, 1, C_d)], dim=0) if pad_b > 0 else ac
                    invb = torch.cat([c_inv, c_inv[:1].expand(pad_b)], dim=0) if pad_b > 0 else c_inv
                    yo[s0:s1] = torch.bmm(ab, dn_u.index_select(0, invb).transpose(1, 2)).squeeze(1).float().view(chunk_n, K, D)[:nc]
                return yo
            def _gu_a(xt: torch.Tensor) -> torch.Tensor:
                ao_t = torch.empty((N, K, C_d), device=x_in.device, dtype=torch.float32)
                xt_b = xt.to(out_dtype)
                for s0 in range(0, N, chunk_n):
                    s1 = min(N, s0 + chunk_n); nc = s1 - s0; pad_n = chunk_n - nc; pad_b = pad_n * K
                    c_inv = inv[s0 * K : s1 * K]
                    xc = xt_b[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
                    xb = torch.cat([xc, xc[:1].expand(pad_b, 1, D)], dim=0) if pad_b > 0 else xc
                    invb = torch.cat([c_inv, c_inv[:1].expand(pad_b)], dim=0) if pad_b > 0 else c_inv
                    gpt, upt = torch.bmm(xb, gu_u.index_select(0, invb).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
                    ao_t[s0:s1] = (F.silu(gpt) * upt).float().view(chunk_n, K, C_d)[:nc]
                return ao_t
            return y_nk, tw, act_nk, _dn_p, _gu_a

        # Fast grouped path
        flat_e = ti.reshape(-1)
        flat_tok = torch.arange(N, device=x_in.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s, tok_s = flat_e.index_select(0, order), flat_tok.index_select(0, order)
        uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True); cnts_l = cnts_t.cpu().tolist()
        gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        C_d = int(dn_u.shape[2])
        act_s = torch.empty((N * K, C_d), device=x_in.device, dtype=out_dtype)
        y_s = torch.empty((N * K, D), device=x_in.device, dtype=torch.float32)
        pos = 0
        for u_i, c_i in enumerate(cnts_l):
            c = int(c_i); xe = x_in.index_select(0, tok_s[pos : pos + c])
            gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
            ac = F.silu(gp) * up
            if cam_band is not None:
                b0, b1 = cam_band
                rk = torch.argsort(ac.float().abs(), dim=-1, descending=True)
                keep_m = torch.zeros_like(ac, dtype=torch.bool)
                keep_m.scatter_(-1, rk[:, b0:b1], True)
                ac = torch.where(keep_m, ac, torch.zeros_like(ac))
            act_s[pos : pos + c] = ac; y_s[pos : pos + c] = F.linear(ac, dn_u[u_i]).float(); pos += c
        act_nk = torch.empty((N * K, C_d), device=x_in.device, dtype=out_dtype); act_nk.index_copy_(0, order, act_s); act_nk = act_nk.view(N, K, C_d)
        y_nk = torch.empty((N * K, D), device=x_in.device, dtype=torch.float32); y_nk.index_copy_(0, order, y_s); y_nk = y_nk.view(N, K, D)
        def _dn_p_g(ae: torch.Tensor) -> torch.Tensor:
            aes = ae.reshape(N * K, C_d).index_select(0, order)
            yos = torch.empty((N * K, D), device=x_in.device, dtype=torch.float32); p0 = 0
            for u_i, c_i in enumerate(cnts_l):
                c = int(c_i); yos[p0 : p0 + c] = F.linear(aes[p0 : p0 + c], dn_u[u_i]).float(); p0 += c
            yo = torch.empty_like(yos); yo.index_copy_(0, order, yos); return yo.view(N, K, D)
        def _gu_a_g(xt: torch.Tensor) -> torch.Tensor:
            xtb = xt.to(out_dtype); ats = torch.empty((N * K, C_d), device=x_in.device, dtype=torch.float32); p0 = 0
            for u_i, c_i in enumerate(cnts_l):
                c = int(c_i); xes = xtb.index_select(0, tok_s[p0 : p0 + c])
                gp_e, up_e = F.linear(xes, gu_u[u_i]).chunk(2, dim=-1)
                ats[p0 : p0 + c] = (F.silu(gp_e) * up_e).float(); p0 += c
            at = torch.empty_like(ats); at.index_copy_(0, order, ats); return at.view(N, K, C_d)
        return y_nk, tw, act_nk, _dn_p_g, _gu_a_g

    # Diagnostic emergence curve (`Build_Exp_*` or `Cam_*`)
    if spec is not None and mode == "diag_curve":
        y_nk, tw, _, _, _ = _run_moe_core(mf, exp_slice=spec.diag_exp_slice, cam_band=spec.diag_cam_band)
        y_eff = (y_nk * tw.unsqueeze(-1)).sum(dim=1)
        return y_eff.to(out_dtype), None, None

    # Family 1 (`SpineBuild_TwoObj`): Construct norm-preserved `Spine0`-driven MoE input!
    if spec is not None and mode == "spine_build" and float(spec.gamma) > 0.0:
        assert m_spine_ch is not None and m_moe_ch is not None
        g = float(spec.gamma); lam = 1.0 / (1.0 + g)
        ms = m_spine_ch.float(); mm = m_moe_ch.float(); mfull = mf.float()
        if spec.jitter_seed is not None:
            Q_j = _haar_ortho_layer(D, spec.jitter_seed * 10007 + L * 131 + 733, mf.device)
            mm = _apply_norm_preserving_jitter05(mm, Q_j); ms = mfull - mm
        nf = mfull.norm(dim=-1, keepdim=True)
        m_tilde = ms + lam * mm
        m_eff = (m_tilde * (nf / m_tilde.norm(dim=-1, keepdim=True).clamp_min(1e-8))).to(out_dtype)
        y_nk_c, tw_c, _, _, _ = _run_moe_core(m_eff)
        y_cand = (y_nk_c * tw_c.unsqueeze(-1)).sum(dim=1)

        need_raw = track_stats or spec.reverse or (spec.null_seed is not None)
        if need_raw:
            y_nk_r, tw_r, _, _, _ = _run_moe_core(mf)
            y_raw = (y_nk_r * tw_r.unsqueeze(-1)).sum(dim=1)
        else:
            y_raw = y_cand

        if spec.reverse:
            m_rt = lam * ms + mm
            m_rev = (m_rt * (nf / m_rt.norm(dim=-1, keepdim=True).clamp_min(1e-8))).to(out_dtype)
            y_nk_rv, tw_rv, _, _, _ = _run_moe_core(m_rev)
            y_rv_raw = (y_nk_rv * tw_rv.unsqueeze(-1)).sum(dim=1)
            y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, y_rv_raw - y_raw, None)
            y_eff = y_eff.float()
        elif spec.null_seed is not None:
            Q_n = _haar_ortho_layer(D, spec.null_seed * 10007 + L * 131 + 735, mf.device)
            m_nt = _law_of_cosines_match(mfull, mfull @ Q_n.T, nf, (m_eff.float() - mfull).norm(dim=-1, keepdim=True)).to(out_dtype)
            y_nk_n, tw_n, _, _, _ = _run_moe_core(m_nt)
            y_n_raw = (y_nk_n * tw_n.unsqueeze(-1)).sum(dim=1)
            y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, y_n_raw - y_raw, None)
            y_eff = y_eff.float()
        else:
            y_eff = y_cand
        # For `spine_build`, `y_tag` is simply ALL `y_eff` (routed MoE output goes into `h_moe`!)
        y_tag = y_eff.clone()
        st = _calc_vec_metrics(y_eff, y_raw, None, core_mask_flat, triv_mask_flat, eos_mask_flat) if track_stats else None
        if st is not None: st["mean_tag_frac"] = 1.0
        return y_eff.to(out_dtype), y_tag, st

    # Standard live MoE pass (used by `raw`, `iso`, `isorot`, `ortho_basis`, `spine_construct`)
    y_nk, tw, act_nk, _dn_p, _gu_a = _run_moe_core(mf)
    y_raw = (y_nk * tw.unsqueeze(-1)).sum(dim=1)
    y_tag = None

    if spec is not None and mode == "iso_twoobj" and spec.iso_moe_gpu is not None:
        s_m = float(spec.iso_moe_gpu[L].item()); y_eff = y_raw * s_m
    elif spec is not None and mode == "isorot_twoobj" and spec.iso_moe_gpu is not None and spec.iso_moe_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D, 729905 + L * 131, mf.device)
        y_eff = _apply_isorot_vec(y_raw, float(spec.iso_moe_gpu[L].item()), float(spec.iso_moe_drel_gpu[L].item()), Q_ir).float()
    elif spec is not None and mode == "ortho_basis" and float(spec.gamma) > 0.0:
        g = float(spec.gamma)
        Z_m = y_nk * tw.unsqueeze(-1)  # [N, K=8, D]
        Q_jd = _haar_ortho_layer(D, spec.jitter_seed * 10007 + L * 131 + 737, mf.device) if spec.jitter_seed is not None else None
        Q_rm = _haar_ortho_layer(K, spec.null_seed * 10007 + L * 131 + 739, mf.device) if spec.null_seed is not None else None
        ab_c, at_c, _ = _ortho_basis_alphas(Z_m, g, reverse=False, Q_rand_M=None, Q_jit_D=Q_jd)
        y_cand = (Z_m * ab_c.unsqueeze(-1)).sum(dim=1); yt_cand = (Z_m * at_c.unsqueeze(-1)).sum(dim=1)
        if spec.reverse or (Q_rm is not None):
            ab_k, at_k, _ = _ortho_basis_alphas(Z_m, g, reverse=spec.reverse, Q_rand_M=Q_rm, Q_jit_D=None)
            y_k = (Z_m * ab_k.unsqueeze(-1)).sum(dim=1); yt_k = (Z_m * at_k.unsqueeze(-1)).sum(dim=1)
            y_eff, y_tag = _apply_postproj_dual_ctrl(y_raw, y_cand, yt_cand, y_k - y_raw, yt_k)
            y_eff = y_eff.float()
        else:
            y_eff, y_tag = y_cand, yt_cand
    elif spec is not None and mode == "spine_construct" and float(spec.gamma) > 0.0:
        assert m_spine_ref is not None
        g = float(spec.gamma); lam = 1.0 / (1.0 + g)
        ms_in = m_spine_ref
        if spec.jitter_seed is not None:
            Q_j = _haar_ortho_layer(D, spec.jitter_seed * 10007 + L * 131 + 741, mf.device)
            ms_in = _apply_norm_preserving_jitter05(ms_in, Q_j)
        a_live = act_nk.float(); a_sp = _gu_a(ms_in)
        p_d = _signed_proj_1d(a_live, a_sp)  # Spine0-grounded Cammarata signed poles!
        y_p = (_dn_p(p_d.to(out_dtype)) * tw.unsqueeze(-1)).sum(dim=1)
        y_exc = y_raw - y_p  # Ex-nihilo MoE-cascade excess!
        y_cand = y_p + lam * y_exc
        yt_cand = lam * y_exc
        if spec.reverse:
            y_rv_raw = y_exc + lam * y_p
            y_eff, y_tag = _apply_postproj_dual_ctrl(y_raw, y_cand, yt_cand, y_rv_raw - y_raw, lam * y_p)
            y_eff = y_eff.float()
        elif spec.null_seed is not None:
            assert spec.strat_perm_gpu is not None
            C_d = int(act_nk.shape[-1])
            n_strat = int(spec.strat_perm_gpu.shape[1]); s_sz = int(spec.strat_perm_gpu.shape[2])
            cut_d = ((a_live - p_d).abs() / (a_live.abs() + 1e-8)).clamp(0.0, 1.0)
            s_idx = torch.argsort(a_live.abs(), dim=-1, descending=True)
            c_srt = torch.gather(cut_d, -1, s_idx).view(N, K, n_strat, s_sz)
            c_prm = torch.gather(c_srt, -1, spec.strat_perm_gpu[L].view(1, 1, n_strat, s_sz).expand(N, K, n_strat, s_sz)).view(N, K, C_d)
            c_nul = torch.empty_like(cut_d); c_nul.scatter_(-1, s_idx, c_prm)
            e_nul = a_live * c_nul
            y_en = (_dn_p(e_nul.to(out_dtype)) * tw.unsqueeze(-1)).sum(dim=1)
            y_eff, y_tag = _apply_postproj_dual_ctrl(y_raw, y_cand, yt_cand, -y_en, lam * y_en)
            y_eff = y_eff.float()
        else:
            y_eff, y_tag = y_cand, yt_cand
    else:
        y_eff = y_raw
        if want_2obj: y_tag = torch.zeros_like(y_raw)

    st = {}
    if track_stats:
        st.update(_calc_vec_metrics(y_eff, y_raw, None, core_mask_flat, triv_mask_flat, eos_mask_flat))
        ne = y_eff.norm(dim=-1).clamp_min(1e-8)
        tf = (y_tag.norm(dim=-1) / ne) if y_tag is not None else torch.zeros_like(ne)
        st["mean_tag_frac"] = float(tf.mean().item())
        if core_mask_flat is not None and bool(core_mask_flat.any().item()): st["tag_core"] = float(tf[core_mask_flat].mean().item())
        if triv_mask_flat is not None and bool(triv_mask_flat.any().item()): st["tag_triv"] = float(tf[triv_mask_flat].mean().item())
        if eos_mask_flat is not None and bool(eos_mask_flat.any().item()): st["tag_eos"] = float(tf[eos_mask_flat].mean().item())
    return y_eff.to(out_dtype), y_tag, (st if st else None)


def _step_attn_p72(
    lay: Any, h_b: torch.Tensor, h_tag: Optional[torch.Tensor],
    pe_b: Any, idx_m_b: Any, conv_m_b: Any, cache_b: Any,
    L: int, spec: Optional[P72Spec], u_spine_b: Optional[torch.Tensor],
    attn_1p_L: bool, dn_1p_L: bool, am_f: Optional[torch.Tensor] = None, am_fp32: Optional[torch.Tensor] = None,
    act_bt: Optional[torch.Tensor] = None, core_bt: Optional[torch.Tensor] = None,
    triv_bt: Optional[torch.Tensor] = None, eos_bt: Optional[torch.Tensor] = None,
    return_decomp: bool = False, exact_m1: bool = False, per_row_hc: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any], float]:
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
        ai_v: Optional[torch.Tensor] = _make_attn_v_input_p72(ai, a_kp, a_tag, spec, L)
        if act_bt is not None and bool(act_bt.any().item()):
            cc_err = float((((a_kp + a_tag)[act_bt] - ai.float()[act_bt]).norm() / ai.float()[act_bt].norm().clamp_min(1e-8)).item())
        elif act_bt is None:
            cc_err = float((((a_kp + a_tag) - ai.float()).norm() / ai.float().norm().clamp_min(1e-8)).item())
    else:
        ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h_b, per_row=per_row_hc); ai_v = None

    if is_dn:
        ao, ao_tag, ext_d, st_a = _run_deltanet_p72(
            lay.linear_attn, ai, cache_b, conv_m_b, L, spec, ai_v_eff=ai_v, u_spine=u_spine_b,
            dn_1p=dn_1p_L, active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt,
            return_decomp=return_decomp, exact_m1=exact_m1,
        )
    else:
        ao, ao_tag, st_a = _run_fullattn_p72(
            lay.self_attn, ai, pe_b, idx_m_b, cache_b, L, spec, ai_v_eff=ai_v, u_spine=u_spine_b,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt, exact_m1=exact_m1,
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


def _step_mlp_hc_p72(
    lay: Any, hpa: torch.Tensor, h_tag: Optional[torch.Tensor], mode: str, mlp_1p_L: bool,
    act_bt: Optional[torch.Tensor] = None, per_row_hc: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor, float]:
    """For `spine_build`, splits `hpa = h_spine + h_moe` linearly through `mlp_hyper_connection`; otherwise plain `hc`!"""
    cc_err = 0.0
    if h_tag is not None and mode == "spine_build":
        h_sp = hpa.float() - h_tag
        if per_row_hc and hpa.shape[0] > 1:
            ml, sl, el, hl, jl = [], [], [], [], []
            for bi in range(hpa.shape[0]):
                m1, (ms1, mm1), h1, j1 = _hc_split_channels(lay.mlp_hyper_connection, hpa[bi : bi + 1], (h_sp[bi : bi + 1], h_tag[bi : bi + 1]), mlp_1p_L)
                ml.append(m1); sl.append(ms1); el.append(mm1); hl.append(h1); jl.append(j1)
            return torch.cat(ml, 0), torch.cat(sl, 0), torch.cat(el, 0), torch.cat(hl, 0), torch.cat(jl, 0), 0.0
        mi, (ms, mm), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (h_sp, h_tag), mlp_1p_L)
        if act_bt is not None and bool(act_bt.any().item()):
            cc_err = float((((ms + mm)[act_bt] - mi.float()[act_bt]).norm() / mi.float()[act_bt].norm().clamp_min(1e-8)).item())
        elif act_bt is None:
            cc_err = float((((ms + mm) - mi.float()).norm() / mi.float().norm().clamp_min(1e-8)).item())
        return mi, ms, mm, hm, mj, cc_err
    mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa, per_row=per_row_hc)
    return mi, None, None, hm, mj, 0.0


# ---------------------------------------------------------------------------
# 5. Pre-Registered Zero-Calibration, Zero-Oracle-Leak Candidate Builder (`inspect.signature` asserted!)
# ---------------------------------------------------------------------------

def build_p72_preregistered_candidates(dev: torch.device) -> List[P72Spec]:
    """STRICT ZERO-ORACLE-LEAK & ZERO-CALIBRATION GUARANTEE: takes ONLY `(dev)` BEFORE loading any oracle!"""
    _ = dev
    return [
        P72Spec(name="P72_A_SpineBuild_G2",     mode="spine_build",     gamma=2.0),
        P72Spec(name="P72_B_SpineBuild_G6",     mode="spine_build",     gamma=6.0),
        P72Spec(name="P72_C_OrthoBasis_G2",     mode="ortho_basis",     gamma=2.0),
        P72Spec(name="P72_D_OrthoBasis_G6",     mode="ortho_basis",     gamma=6.0),
        P72Spec(name="P72_E_SpineConstruct_G2", mode="spine_construct", gamma=2.0),
        P72Spec(name="P72_F_SpineConstruct_G6", mode="spine_construct", gamma=6.0),
    ]


# ---------------------------------------------------------------------------
# 6. Part 1b: Causal Constructive Emergence Curve + 6 Zero-Param Constructive Observables
# ---------------------------------------------------------------------------

def _score_train36_from_hfin_p72(
    engine: Any, batch: Dict[str, Any], h_fin_bt: torch.Tensor,
    eos_ids: set, o04_ir_n_ids: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Scores `TRAIN-36` + Critic #78 Premature-EOS Guard (`non_eos_p_eos = mean P(EOS | non-EOS)`)!"""
    tok = engine.tokenizer
    h_need = h_fin_bt[batch["rp_rows"], batch["rp_poss"], :]
    lprobs = F.log_softmax(_linear_m1_exact(h_need, engine.lm_head_weight).float(), dim=-1).cpu()
    top2_v, top2_i = torch.topk(lprobs, k=2, dim=-1); top1_ids = top2_i[:, 0].tolist(); rp_to_idx = batch["rp_to_idx"]
    eos_list = sorted(eos_ids)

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
    non_eos_peos: List[float] = []
    for it in batch["items"]:
        tl, tx, t_det = _seq_lse_det(it["tgt_c"]); dl, _, _ = _seq_lse_det(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl)); by_grp[it["grp"]].append((m, p, tx))
        if it["grp"] != "EOS":
            r0, p0, _ = it["tgt_c"][0]; idx0 = rp_to_idx[(r0, p0)]
            non_eos_peos.append(min(1.0, sum(math.exp(float(lprobs[idx0, eid].item())) for eid in eos_list)))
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
        "non_eos_p_eos": round(sum(non_eos_peos) / max(1, len(non_eos_peos)), 5),
        "Core_w": core_w, "Core_p": round(sum(x[1] for x in core_all) / len(core_all), 4),
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24", "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3), "core_fail_ids": fail_ids, "triv_items_m": triv_items_m,
        "ob_autopsy": ob_autopsy, "wl_autopsy": wl_autopsy,
    }


@torch.no_grad()
def _collect_p72_obs_on_batch(
    engine: Any, pt: torch.Tensor, am_f: torch.Tensor, pe: Any, idx_m: Any, conv_m: Any, act_flat: torch.Tensor,
    spine_cache: Dict[str, Any], attn_1p: List[bool], mlp_1p: List[bool], ple_off: bool,
) -> Dict[str, torch.Tensor]:
    """
    Runs ONE unmodified live pass (`PLE=ON` or `PLE=OFF`) and computes ALL 6 zero-parameter constructive observables `[R, B, T]`:
      1. `spine_moe_excess_frac`   (Family 1 Obj-1: `||m_moe||^2 / (||m_spine||^2 + ||m_moe||^2)`)
      2. `spine_attn_excess_frac`  (Family 1 Obj-2: `||a_moe||^2 / (||a_spine||^2 + ||a_moe||^2)`)
      3. `ortho_moe_chorus_frac`   (Family 2 Obj-1: exact `8x8` Gram positive-coherence chorus fraction)
      4. `ortho_attn_chorus_frac`  (Family 2 Obj-2: exact `H_L x H_L` Gram positive-coherence chorus fraction)
      5. `spine_pole_excess_frac`  (Family 3 Obj-1: `MoE` signed-pole excess beyond 40L `Spine0`)
      6. `spine_head_excess_frac`  (Family 3 Obj-2: `Attn` per-head output excess beyond 40L `Spine0`)
    """
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_moe = torch.zeros_like(h, dtype=torch.float32); am_fp32 = am_f.float()
    obs_names = ("spine_moe_excess_frac", "spine_attn_excess_frac", "ortho_moe_chorus_frac",
                 "ortho_attn_chorus_frac", "spine_pole_excess_frac", "spine_head_excess_frac")
    out_rbt = {nm: torch.zeros((R, B, max_L), device="cpu", dtype=torch.float32) for nm in obs_names}
    idx_act = torch.nonzero(act_flat, as_tuple=False).squeeze(-1)

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f

        # Family 1 Obj-2 observable: inline `a_spine` vs `a_moe`
        h_sp = h.float() - h_moe
        ai, (a_sp, a_mo), ha, ainj = _hc_split_channels(lay.attn_hyper_connection, h, (h_sp, h_moe), attn_1p[L])
        e_as = a_sp.pow(2).sum(dim=-1); e_am = a_mo.pow(2).sum(dim=-1)
        out_rbt["spine_attn_excess_frac"][L] = (e_am / (e_as + e_am + 1e-8)).clamp(0.0, 1.0).cpu()

        if is_dn:
            ao, u_live = _run_deltanet_raw_u(lay.linear_attn, ai, None, conv_m, bag_mode="none", exact_m1=False)
            Wo = lay.linear_attn.out_proj.weight
        else:
            ao, u_live = _run_fullattn_raw_u(lay.self_attn, ai, pe, idx_m, None, nope=False, exact_m1=False)
            Wo = lay.self_attn.o_proj.weight

        # Family 2 Obj-2 observable: exact `H_L x H_L` Gram chorus fraction on active tokens
        H_L, dh_L = int(u_live.shape[2]), int(u_live.shape[3])
        u_a = u_live.reshape(B * max_L, H_L, dh_L).index_select(0, idx_act)
        ch_a_l = []
        for s0 in range(0, int(u_a.shape[0]), 256):
            Z_c = _compute_attn_head_writes(u_a[s0 : min(int(u_a.shape[0]), s0 + 256)], Wo, exact_m1=False)
            _, _, ch_c = _ortho_basis_alphas(Z_c, 2.0)
            ch_a_l.append(ch_c)
        full_cha = torch.zeros((B * max_L,), device=h.device, dtype=torch.float32)
        full_cha.index_copy_(0, idx_act, torch.cat(ch_a_l, dim=0))
        out_rbt["ortho_attn_chorus_frac"][L] = full_cha.view(B, max_L).cpu()

        # Family 3 Obj-2 observable: `u_live` excess beyond 40L `Spine0` `u_spine[L]`
        ul_f = u_live.float(); us_f = spine_cache["u_spine"][L].float()
        p_u = _signed_proj_vec(ul_f, us_f)
        out_rbt["spine_head_excess_frac"][L] = ((ul_f - p_u).pow(2).sum(dim=(-1, -2)) / (ul_f.pow(2).sum(dim=(-1, -2)) + 1e-8)).clamp(0.0, 1.0).cpu()

        hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f

        # Family 1 Obj-1 observable: inline `m_spine` vs `m_moe`
        hpa_sp = hpa.float() - h_moe
        mi, (m_sp, m_mo), hm, mj = _hc_split_channels(lay.mlp_hyper_connection, hpa, (hpa_sp, h_moe), mlp_1p[L])
        e_ms = m_sp.pow(2).sum(dim=-1); e_mm = m_mo.pow(2).sum(dim=-1)
        out_rbt["spine_moe_excess_frac"][L] = (e_mm / (e_ms + e_mm + 1e-8)).clamp(0.0, 1.0).cpu()

        mf = mi.reshape(B * max_L, D); mf_a = mf.index_select(0, idx_act); Na = int(mf_a.shape[0])
        sh_a = F.sigmoid(lay.mlp.shared_expert_gate(mf_a)) * lay.mlp.shared_expert(mf_a)

        moe = engine.moe_nf4[L]; K = int(moe.top_k); out_dtype = mf.dtype
        rl = F.linear(mf_a.float(), lay.mlp.gate.weight.float())
        tv, ti = torch.topk(rl, k=K, dim=-1); tw = F.softmax(tv, dim=-1)
        flat_e = ti.reshape(-1)
        flat_tok = torch.arange(Na, device=mf.device, dtype=torch.long).unsqueeze(1).expand(Na, K).reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s, tok_s = flat_e.index_select(0, order), flat_tok.index_select(0, order)
        uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True); cnts_l = cnts_t.cpu().tolist()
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
        Z_m = y_nk * tw.unsqueeze(-1)
        mo_a = Z_m.sum(dim=1).to(out_dtype)

        # Family 2 Obj-1 observable: exact `8x8` MoE Gram chorus fraction
        _, _, ch_m = _ortho_basis_alphas(Z_m, 2.0)
        full_chm = torch.zeros((B * max_L,), device=h.device, dtype=torch.float32); full_chm.index_copy_(0, idx_act, ch_m)
        out_rbt["ortho_moe_chorus_frac"][L] = full_chm.view(B, max_L).cpu()

        # Family 3 Obj-1 observable: `a_live` signed-pole excess beyond 40L `Spine0` `m_spine[L]`
        ms_a = spine_cache["m_spine"][L].reshape(B * max_L, D).index_select(0, idx_act).to(out_dtype)
        at_s = torch.empty((Na * K, C_d), device=mf.device, dtype=torch.float32); p0 = 0
        for u_i, c_i in enumerate(cnts_l):
            c = int(c_i); xes = ms_a.index_select(0, tok_s[p0 : p0 + c])
            gp_t, up_t = F.linear(xes, gu_u[u_i]).chunk(2, dim=-1)
            at_s[p0 : p0 + c] = (F.silu(gp_t) * up_t).float(); p0 += c
        at_nk = torch.empty((Na * K, C_d), device=mf.device, dtype=torch.float32); at_nk.index_copy_(0, order, at_s); at_nk = at_nk.view(Na, K, C_d)
        p_m = _signed_proj_1d(act_nk, at_nk)
        exc_m = (((act_nk - p_m).pow(2).sum(dim=-1) / (act_nk.pow(2).sum(dim=-1) + 1e-8)) * tw).sum(dim=-1).clamp(0.0, 1.0)
        full_exm = torch.zeros((B * max_L,), device=h.device, dtype=torch.float32); full_exm.index_copy_(0, idx_act, exc_m)
        out_rbt["spine_pole_excess_frac"][L] = full_exm.view(B, max_L).cpu()

        sh = torch.zeros_like(mf); sh.index_copy_(0, idx_act, sh_a)
        mo = torch.zeros_like(mf); mo.index_copy_(0, idx_act, mo_a)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2) + mo_inj) * am_f
        h_moe = (h_moe + mo_inj.float()) * am_fp32

    return out_rbt


@torch.no_grad()
def run_p72_xray_posmatch(
    engine: Any, probes120: List[Dict[str, Any]], batch_t36: Dict[str, Any],
    spine_p120: Dict[str, Any], spine_t36: Dict[str, Any],
    attn_1p: List[bool], mlp_1p: List[bool], pad_id: int, ple_off: bool = False,
) -> Dict[str, Any]:
    t0 = time.time(); dev = engine.device; R = int(engine.R); tok = engine.tokenizer
    B120 = len(probes120); slens120 = [len(p["p_ids"]) for p in probes120]; max_L120 = max(slens120)
    pt120 = torch.full((B120, max_L120), pad_id, dtype=torch.long, device=dev)
    am120 = torch.zeros((B120, max_L120), dtype=torch.long, device=dev)
    for bi, p in enumerate(probes120):
        pt120[bi, : slens120[bi]] = torch.tensor(p["p_ids"], dtype=torch.long, device=dev); am120[bi, : slens120[bi]] = 1
    pe120, idx120, conv120 = engine._make_pos_and_masks(pt120, am120, cache=None)
    am120_f = am120.unsqueeze(-1).to(engine.dtype); act120_flat = am120.reshape(-1).bool()

    obs_p120 = _collect_p72_obs_on_batch(engine, pt120, am120_f, pe120, idx120, conv120, act120_flat, spine_p120, attn_1p, mlp_1p, ple_off=ple_off)
    obs_t36 = _collect_p72_obs_on_batch(
        engine, batch_t36["pt"], batch_t36["am_f"], batch_t36["pe"], batch_t36["idx_m"], batch_t36["conv_m"], batch_t36["act_flat"],
        spine_t36, attn_1p, mlp_1p, ple_off=ple_off,
    )

    spans120 = [_find_content_span_p65(p["p_ids"], tok) for p in probes120]
    pairs120 = build_deconfounded_p120_pairs_fixed(probes120)

    # Assert ALL 6 nonlinear Fwd+Rev position canaries == LITERAL 0.500000!
    pos_grid = torch.arange(max_L120, dtype=torch.float32).unsqueeze(0).expand(B120, max_L120)
    pos_rev = torch.zeros((B120, max_L120), dtype=torch.float32)
    for bi, L_i in enumerate(slens120): pos_rev[bi, :L_i] = torch.arange(L_i - 1, -1, -1, dtype=torch.float32)
    for cmat in (-pos_grid, 1.0 / (pos_grid + 1.0), (pos_grid + 1.0).rsqrt()):
        assert max(abs(float(score_tok1_posmatch_p70(cmat, spans120, pairs120, False, slens120)[pn]) - 0.5) for pn in pairs120) < 1e-6
    for cmat in (-pos_rev, 1.0 / (pos_rev + 1.0), (pos_rev + 1.0).rsqrt()):
        assert max(abs(float(score_tok1_posmatch_p70(cmat, spans120, pairs120, True, slens120)[pn]) - 0.5) for pn in pairs120) < 1e-6

    t36_meta: List[Tuple[str, str, int, int, Tuple[int, int]]] = []
    pt36_cpu = batch_t36["pt"].cpu(); act36_bt = batch_t36["act_flat"].view(pt36_cpu.shape).cpu()
    for it in batch_t36["items"]:
        r_i, p0, _ = it["tgt_c"][0]; L_i = int(act36_bt[r_i].sum().item())
        t36_meta.append((it["id"], it["grp"], int(r_i), int(p0), _find_content_span_p65(pt36_cpu[r_i, :L_i].tolist(), tok)))

    pm_fwd, pm_rev, raw_last, t36_p0, t36_cm, eos_au, wl_au, dyn_r, med_r, quarts, eos_fl, ki_out = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    q_ranges = [("Q0_L0_9", 0, 10), ("Q1_L10_19", 10, 20), ("Q2_L20_29", 20, 30), ("Q3_L30_39", 30, 40)]

    for fn in obs_p120:
        M120_m = obs_p120[fn].mean(dim=0)
        pm_fwd[fn] = score_tok1_posmatch_p70(M120_m, spans120, pairs120, False, slens120)
        pm_rev[fn] = score_tok1_posmatch_p70(M120_m, spans120, pairs120, True, slens120)
        raw_last[fn] = score_xray_11pairs_core9_p66(torch.tensor([float(M120_m[bi, slens120[bi] - 1].item()) for bi in range(B120)]), pairs120)

        M36_rbt = obs_t36[fn]; M36_m = M36_rbt.mean(dim=0)
        p0_g: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
        cm_g: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
        ki_r = {}
        for iid, grp, r_i, p0, (cs, ce) in t36_meta:
            vp0 = float(M36_m[r_i, p0].item()); vcm = float(M36_m[r_i, cs:ce].mean().item()) if ce > cs else vp0
            p0_g[grp].append(vp0); cm_g[grp].append(vcm)
            if iid in ("T01_WWI", "T09_DE_Wien"): ki_r[iid] = {"p0": round(vp0, 4), "content_mean": round(vcm, 4)}
        ki_out[fn] = ki_r
        t36_p0[fn] = {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in p0_g.items()}
        t36_cm[fn] = {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in cm_g.items()}
        triv_p0 = p0_g["T_EN"] + p0_g["T_ML"]; core_p0 = p0_g["WL"] + p0_g["OB"] + p0_g["AR"] + p0_g["EOS"]
        triv_cm = cm_g["T_EN"] + cm_g["T_ML"]; core_cm = cm_g["WL"] + cm_g["OB"] + cm_g["AR"] + cm_g["EOS"]
        eos_au[fn] = round(_auroc_1d(p0_g["EOS"], triv_p0), 4); wl_au[fn] = round(_auroc_1d(p0_g["WL"], triv_p0), 4)
        dyn_r[fn] = {
            "p0_T_vs_WL": _cohens_d_and_ratio(triv_p0, p0_g["WL"]), "p0_T_vs_OB": _cohens_d_and_ratio(triv_p0, p0_g["OB"]),
            "p0_T_vs_EOS": _cohens_d_and_ratio(triv_p0, p0_g["EOS"]), "p0_T_vs_Core": _cohens_d_and_ratio(triv_p0, core_p0),
            "cm_T_vs_Core": _cohens_d_and_ratio(triv_cm, core_cm),
        }

        rw_l, ro_l, re_l, rc_l = [], [], [], []
        for L in range(R):
            gp_L: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
            for _, grp, r_i, p0, _ in t36_meta: gp_L[grp].append(float(M36_rbt[L, r_i, p0].item()))
            t_L = sum(gp_L["T_EN"] + gp_L["T_ML"]) / max(1, len(gp_L["T_EN"]) + len(gp_L["T_ML"]))
            w_L = sum(gp_L["WL"]) / max(1, len(gp_L["WL"])); o_L = sum(gp_L["OB"]) / max(1, len(gp_L["OB"]))
            e_L = sum(gp_L["EOS"]) / max(1, len(gp_L["EOS"])); c_L = sum(gp_L["WL"] + gp_L["OB"] + gp_L["AR"] + gp_L["EOS"]) / max(1, len(gp_L["WL"] + gp_L["OB"] + gp_L["AR"] + gp_L["EOS"]))
            rw_l.append(t_L / max(1e-8, w_L)); ro_l.append(t_L / max(1e-8, o_L)); re_l.append(t_L / max(1e-8, e_L)); rc_l.append(t_L / max(1e-8, c_L))
        _med = lambda xs: round(sorted(xs)[len(xs) // 2], 4)
        mc = _med(rc_l)
        med_r[fn] = {"median_L_T_over_WL": _med(rw_l), "median_L_T_over_OB": _med(ro_l), "median_L_T_over_EOS": _med(re_l), "median_L_T_over_Core": mc, "insufficient_dynamic_range": bool(mc < 1.25)}

        qd, qr = {}, {}
        for qn, l0, l1 in q_ranges:
            qm = M36_rbt[l0:l1].mean(dim=0)
            qg: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
            for _, grp, r_i, p0, _ in t36_meta: qg[grp].append(float(qm[r_i, p0].item()))
            qd[qn] = {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in qg.items()}
            qr[qn] = bool(qd[qn]["EOS"] > 0.5 * (qd[qn]["T_EN"] + qd[qn]["T_ML"]))
        quarts[fn] = qd
        eos_fl[fn] = {"hits_eos_harder_p0": bool(eos_au[fn] > 0.5), "hits_eos_harder_Q0": qr["Q0_L0_9"], "hits_eos_harder_Q1": qr["Q1_L10_19"],
                      "hits_eos_harder_Q2": qr["Q2_L20_29"], "hits_eos_harder_Q3": qr["Q3_L30_39"], "any_eos_risk": bool((eos_au[fn] > 0.5) or any(qr.values()))}

    return {
        "elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off),
        "tok1_posmatch_fwd": pm_fwd, "tok1_posmatch_rev": pm_rev, "raw_last": raw_last,
        "t36_p0_group_means": t36_p0, "t36_content_group_means": t36_cm,
        "eos_vs_triv_p0_auroc": eos_au, "wl_vs_triv_p0_auroc": wl_au,
        "dynamic_range_cohens_d": dyn_r, "median_single_layer_ratios": med_r,
        "layer_quartiles_p0": quarts, "eos_risk_flags": eos_fl, "key_item_readouts": ki_out,
    }


# ---------------------------------------------------------------------------
# 7. Part 2 (`TRAIN-36`), Dual-Metric Controls, Part 0 DLA, & Tightened Part 3
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p72(
    engine: Any, batch: Dict[str, Any], spec: Optional[P72Spec],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool],
    core_mask_bt: torch.Tensor, triv_mask_bt: torch.Tensor, eos_mask_bt: torch.Tensor,
    eos_ids: set, spine_cache: Optional[Dict[str, Any]] = None,
    o04_ir_n_ids: Optional[Tuple[int, int]] = None, exact_m1: bool = False,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    act_bt = batch["act_flat"].view(B, max_L); am_fp32 = am_f.float()
    core_flat = core_mask_bt.reshape(-1); triv_flat = triv_mask_bt.reshape(-1); eos_flat = eos_mask_bt.reshape(-1)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_p72_twoobj(mode)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_tag: Optional[torch.Tensor] = torch.zeros_like(h, dtype=torch.float32) if use_2obj else None
    fa_l2s, fa_drels, fa_c, fa_t = [], [], [], []
    dn_l2s, dn_drels, dn_c, dn_t = [], [], [], []
    moe_l2s, moe_drels, moe_c, moe_t, moe_e = [], [], [], [], []
    cos_c, cos_t, cos_e, tag_c, tag_t, tag_e = [], [], [], [], [], []
    max_cc_err = 0.0; per_row = bool(exact_m1 and B > 1)

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            if per_row:
                h = torch.cat([
                    (h[bi : bi + 1] + engine.ple_absorber(pt[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight).to(engine.dtype)) * am_f[bi : bi + 1]
                    for bi in range(B)
                ], dim=0)
            else:
                h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f

        u_sp_L = spine_cache["u_spine"][L] if (mode == "spine_construct" and spine_cache is not None) else None
        hpa, h_tag, _, _, st_a, cce_a = _step_attn_p72(
            lay, h, h_tag, pe, idx_m, conv_m, None, L, spec, u_sp_L, attn_1p[L], dn_1p[L],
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

        mi, m_sp_ch, m_mo_ch, hm, mj, cce_m = _step_mlp_hc_p72(lay, hpa, h_tag, mode, mlp_1p[L], act_bt=act_bt, per_row_hc=per_row)
        if L in (0, R - 2): max_cc_err = max(max_cc_err, cce_m)
        mf = mi.reshape(B * max_L, D)
        sh = _shared_expert_m1_exact(lay.mlp, mf) if exact_m1 else (F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf))
        m_sp_ref = spine_cache["m_spine"][L].reshape(B * max_L, D) if (mode == "spine_construct" and spine_cache is not None) else None
        mo, mo_tag, st_m = _eval_moe_p72(
            engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec,
            m_spine_ch=(m_sp_ch.reshape(B * max_L, D) if m_sp_ch is not None else None),
            m_moe_ch=(m_mo_ch.reshape(B * max_L, D) if m_mo_ch is not None else None),
            m_spine_ref=m_sp_ref, active_mask=batch["act_flat"],
            core_mask_flat=core_flat, triv_mask_flat=triv_flat, eos_mask_flat=eos_flat,
            track_stats=(mode != "diag_curve"), exact_m1=exact_m1,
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
    res = _score_train36_from_hfin_p72(engine, batch, h_fin_bt, eos_ids=eos_ids, o04_ir_n_ids=o04_ir_n_ids)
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
    elig, sc = score_cand_rcm_p66(res)
    # Premature-EOS guard: reject eligibility if `non_eos_p_eos >= 0.05`!
    res["elig_rcm"] = bool(elig and float(res["non_eos_p_eos"]) < 0.05); res["rcm_score"] = round(sc, 3)
    return res


def _make_null_spec_p72(w_spec: P72Spec, seed: int, R: int, C_door: int, dev: torch.device) -> P72Spec:
    perms = None
    if w_spec.mode == "spine_construct":
        n_strat = 16 if (C_door % 16 == 0) else 4; s_sz = C_door // n_strat
        g = torch.Generator(device="cpu").manual_seed(seed * 10007 + 72)
        perms = torch.stack([torch.stack([torch.randperm(s_sz, generator=g) for _ in range(n_strat)], dim=0) for _ in range(R)], dim=0).to(dev)
    return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", null_seed=seed, strat_perm_gpu=perms, reverse=False)


def run_strict_controls_p72(
    engine: Any, batch_t36: Dict[str, Any], w_spec: P72Spec, w_res: Dict[str, Any],
    spine_cache: Optional[Dict[str, Any]], attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool],
    core_mask_bt: torch.Tensor, triv_mask_bt: torch.Tensor, eos_mask_bt: torch.Tensor,
    eos_ids: set, o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    dev = engine.device; R = int(engine.R)
    is_dn_flags = [engine.layers[L].layer_type == "linear_attention" for L in range(R)]
    C_door = int(_dequant_chunked_p64(engine.moe_nf4[0], engine.moe_nf4[0].dn_packed, engine.moe_nf4[0].dn_scales, torch.tensor([0], device=dev, dtype=torch.long), torch.bfloat16).shape[2])

    rev_spec = dataclasses.replace(w_spec, name=f"REV_L2M_{w_spec.name}", reverse=True)
    r_rev = eval_train36_p72(engine, batch_t36, rev_spec, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, spine_cache=spine_cache, o04_ir_n_ids=o04_ir_n)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = _make_null_spec_p72(w_spec, sd, R, C_door, dev)
        null_rs.append(eval_train36_p72(engine, batch_t36, nsp, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, spine_cache=spine_cache, o04_ir_n_ids=o04_ir_n))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P72Spec(
        name=f"ISO_{w_spec.name}", mode="iso_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p72(engine, batch_t36, iso_spec, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    isorot_spec = P72Spec(
        name=f"ISOROT_{w_spec.name}", mode="isorot_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        iso_fa_drel_gpu=torch.tensor(w_res["layer_fa_drel"], dtype=torch.float32, device=dev),
        iso_dn_drel_gpu=torch.tensor(w_res["layer_dn_drel"], dtype=torch.float32, device=dev),
        iso_moe_drel_gpu=torch.tensor(w_res["layer_moe_drel"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_isorot = eval_train36_p72(engine, batch_t36, isorot_spec, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    jit_spec = dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_seed=72505)
    r_jit = eval_train36_p72(engine, batch_t36, jit_spec, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, spine_cache=spine_cache, o04_ir_n_ids=o04_ir_n)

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
def run_exact_8comp_dla_p72(
    engine: Any, spec: Optional[P72Spec], attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool],
    prompts: List[Dict[str, Any]], spine_cache: Optional[Dict[str, Any]] = None, assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    t0 = time.time(); dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    comp8 = ["Embed", "PLE", "FullAttn", "DN_Self", "DN_Past_Fast", "DN_Past_Slow", "Shared", "MoE"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_p72_twoobj(mode)

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    if mode == "spine_construct" and spine_cache is None:
        spine_cache = compute_spine0_ref_cache_p72(engine, [list(p["p_ids"]) for p in prompts], exact_m1=False, ple_off=True)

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
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple; C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, msp_p, mmo_p, msref_p, hm_l, mj_l, sh_p = [], [], [], [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            ht_b = ht_l[bi] if ht_l is not None else None
            u_sp_b = spine_cache["u_spine"][L][bi : bi + 1, : slens[bi]] if (mode == "spine_construct" and spine_cache is not None) else None
            hpa_b, ht_new, ainj_b, ext_d, _, cce_a = _step_attn_p72(
                lay, h_l[bi], ht_b, pe_b, idx_m_b, conv_m_b, None, L, spec, u_sp_b,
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
            mi_b, msp_b, mmo_b, hm_b, mj_b, cce_m = _step_mlp_hc_p72(lay, hpa_b, (ht_l[bi] if ht_l is not None else None), mode, mlp_1p[L])
            if L in (0, R - 2): max_cc_err = max(max_cc_err, cce_m)
            mf_b = mi_b.reshape(slens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b)
            sh_p.append(F.sigmoid(lay.mlp.shared_expert_gate(mf_b)) * lay.mlp.shared_expert(mf_b))
            if msp_b is not None: msp_p.append(msp_b.reshape(slens[bi], D))
            if mmo_b is not None: mmo_p.append(mmo_b.reshape(slens[bi], D))
            if mode == "spine_construct" and spine_cache is not None: msref_p.append(spine_cache["m_spine"][L][bi, : slens[bi]].reshape(slens[bi], D))

        mo_all, mo_tag, _ = _eval_moe_p72(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            m_spine_ch=(torch.cat(msp_p, dim=0) if msp_p else None),
            m_moe_ch=(torch.cat(mmo_p, dim=0) if mmo_p else None),
            m_spine_ref=(torch.cat(msref_p, dim=0) if msref_p else None), exact_m1=False,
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
def greedy_zerobleed_exact_p72(
    engine: Any, p_ids_list: List[List[int]], spec: Optional[P72Spec],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool],
    eos_ids: set, pad_id: int, per_row_caps: List[int],
    return_step0_logits: bool = False, return_b1_cache: bool = False, return_all_b1_logits: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    from transformers.cache_utils import DynamicCache
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list); seq_lens = [len(s) for s in p_ids_list]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_p72_twoobj(mode)
    need_spine = (mode == "spine_construct")

    t_pf = time.time()
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    caches_sp = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)] if need_spine else None

    pf_sp_u: Optional[List[List[torch.Tensor]]] = None; pf_sp_m: Optional[List[List[torch.Tensor]]] = None
    if need_spine:
        assert caches_sp is not None
        pf_sp_u = [[None] * B_orig for _ in range(R)]  # type: ignore[list-item]
        pf_sp_m = [[None] * B_orig for _ in range(R)]  # type: ignore[list-item]
        for bi in range(B_orig):
            pt_b = torch.tensor(p_ids_list[bi], dtype=torch.long, device=dev).unsqueeze(0)
            am_b = torch.ones((1, seq_lens[bi]), dtype=torch.long, device=dev)
            ub, mb = _step_spine0_cached(engine, pt_b, am_b, caches_sp[bi], exact_m1=True, per_row=False)
            for L in range(R): pf_sp_u[L][bi] = ub[L]; pf_sp_m[L][bi] = mb[L][0]

    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    ht_l: Optional[List[torch.Tensor]] = [torch.zeros_like(h_list[bi], dtype=torch.float32) for bi in range(B_orig)] if use_2obj else None

    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
        mf_p, msp_p, mmo_p, msref_p, hm_l, mj_l, sh_p = [], [], [], [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            ht_b = ht_l[bi] if ht_l is not None else None
            u_sp_b = pf_sp_u[L][bi] if pf_sp_u is not None else None
            hpa_b, ht_new, _, _, _, _ = _step_attn_p72(
                lay, h_list[bi], ht_b, pe_b, idx_m_b, conv_m_b, caches[bi], L, spec, u_sp_b,
                attn_1p[L], dn_1p[L], exact_m1=True, per_row_hc=False,
            )
            if ht_l is not None and ht_new is not None: ht_l[bi] = ht_new
            mi_b, msp_b, mmo_b, hm_b, mj_b, _ = _step_mlp_hc_p72(lay, hpa_b, (ht_l[bi] if ht_l is not None else None), mode, mlp_1p[L])
            mf_b = mi_b.reshape(seq_lens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            if msp_b is not None: msp_p.append(msp_b.reshape(seq_lens[bi], D))
            if mmo_b is not None: mmo_p.append(mmo_b.reshape(seq_lens[bi], D))
            if pf_sp_m is not None: msref_p.append(pf_sp_m[L][bi])
        mo_all, mo_tag, _ = _eval_moe_p72(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            m_spine_ch=(torch.cat(msp_p, dim=0) if msp_p else None),
            m_moe_ch=(torch.cat(mmo_p, dim=0) if mmo_p else None),
            m_spine_ref=(torch.cat(msref_p, dim=0) if msref_p else None), exact_m1=True,
        )
        mo_sp = list(torch.split(mo_all, seq_lens, dim=0))
        tag_sp = list(torch.split(mo_tag, seq_lens, dim=0)) if mo_tag is not None else None
        for bi in range(B_orig):
            sh_inj = (sh_p[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_list[bi] = hm_l[bi] + sh_inj + mo_inj
            if ht_l is not None and tag_sp is not None:
                ht_l[bi] = ht_l[bi] + (tag_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

    del pf_sp_u, pf_sp_m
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
            "spine": clone_qwen4_cache(caches_sp[0], engine.text_cfg) if caches_sp is not None else None,
        }
    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        del caches, caches_sp
        ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, ret_lg, snap_b1

    t_dec = time.time()
    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg); del caches
    batched_cache_sp = p35_mod.stack_b1_caches(caches_sp, seq_lens, engine.text_cfg) if caches_sp is not None else None
    del caches_sp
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
            compact_qwen4_cache(batched_cache, keep_t)
            if batched_cache_sp is not None: compact_qwen4_cache(batched_cache_sp, keep_t)
            am = am.index_select(0, keep_t).contiguous()
            orig_idx = [orig_idx[si] for si in keep_slots]; cur_next = [cur_next[si] for si in keep_slots]; pad_flags = [pad_flags[si] for si in keep_slots]

        B_cur = len(orig_idx); am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1); p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
        if any(pad_flags):
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            pe = engine.rotary_emb(torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype), pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        step_sp_u, step_sp_m = (
            _step_spine0_cached(engine, tok_t, am, batched_cache_sp, exact_m1=True, per_row=(B_cur > 1), pad_flags=pad_flags)
            if (need_spine and batched_cache_sp is not None) else (None, None)
        )

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        h_tag = torch.zeros_like(h, dtype=torch.float32) if use_2obj else None
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                if B_cur == 1:
                    h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                else:
                    h = torch.cat([
                        h[bi : bi + 1] + engine.ple_absorber(tok_t[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight, prev_two_ids=p2_t[bi : bi + 1]).to(engine.dtype)
                        for bi in range(B_cur)
                    ], dim=0)
            u_sp_L = step_sp_u[L] if step_sp_u is not None else None
            hpa, h_tag, _, _, _, _ = _step_attn_p72(lay, h, h_tag, pe, idx_m, conv_m, batched_cache, L, spec, u_sp_L, attn_1p[L], dn_1p[L], exact_m1=True, per_row_hc=(B_cur > 1))
            mi, msp_b, mmo_b, hm, mj, _ = _step_mlp_hc_p72(lay, hpa, h_tag, mode, mlp_1p[L], per_row_hc=(B_cur > 1))
            mf = mi.reshape(B_cur, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
            m_sp_L = step_sp_m[L].reshape(B_cur, D) if step_sp_m is not None else None
            mo, mo_tag, _ = _eval_moe_p72(
                engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec,
                m_spine_ch=(msp_b.reshape(B_cur, D) if msp_b is not None else None),
                m_moe_ch=(mmo_b.reshape(B_cur, D) if mmo_b is not None else None),
                m_spine_ref=m_sp_L, exact_m1=True,
            )
            h = hm + (sh.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2) + (mo.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            if h_tag is not None and mo_tag is not None:
                h_tag = h_tag + (mo_tag.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        lg_step = _linear_m1_exact(h_fin, engine.lm_head_weight).float()
        if b1_step_logits is not None: b1_step_logits.append(lg_step[0].detach().cpu())
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache, batched_cache_sp
    ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, ret_lg, snap_b1


@torch.no_grad()
def _step_b1_with_cache_p72(
    engine: Any, tid: int, prev2: List[int], cache_live: Any, cache_sp: Optional[Any],
    spec: Optional[P72Spec], attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool],
) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_p72_twoobj(mode)
    past_len = int(cache_live.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache_live)
    step_sp_u, step_sp_m = (
        _step_spine0_cached(engine, tok_t, am, cache_sp, exact_m1=True, per_row=False)
        if (mode == "spine_construct" and cache_sp is not None) else (None, None)
    )
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC); h_tag = torch.zeros_like(h, dtype=torch.float32) if use_2obj else None
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
        u_sp_L = step_sp_u[L] if step_sp_u is not None else None
        hpa, h_tag, _, _, _, _ = _step_attn_p72(lay, h, h_tag, pe, idx_m, conv_m, cache_live, L, spec, u_sp_L, attn_1p[L], dn_1p[L], exact_m1=True)
        mi, msp_b, mmo_b, hm, mj, _ = _step_mlp_hc_p72(lay, hpa, h_tag, mode, mlp_1p[L])
        mf = mi.reshape(1, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
        m_sp_L = step_sp_m[L].reshape(1, D) if step_sp_m is not None else None
        mo, mo_tag, _ = _eval_moe_p72(
            engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec,
            m_spine_ch=(msp_b.reshape(1, D) if msp_b is not None else None),
            m_moe_ch=(mmo_b.reshape(1, D) if mmo_b is not None else None),
            m_spine_ref=m_sp_L, exact_m1=True,
        )
        h = hm + (sh.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2) + (mo.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        if h_tag is not None and mo_tag is not None:
            h_tag = h_tag + (mo_tag.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def _verify_gate0_tight_p72(
    engine: Any, p_short: List[int], p_long: List[int], spec: Optional[P72Spec],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
    raw_breakdown: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Critic #78 Fix #3 Tightened Per-Prompt, Per-Step Localized Gate-0:
      - `B=2 vs B=1 == 0.000000` (`fp0_exact_b1`, `arith0_exact_b1`).
      - For EACH `(prompt, k)` in `{p_short, p_long} x {1, 2, 3}`:
          1. `tok_exact == True`
          2. `top10_max_abs <= max(2.0 * raw_top10, raw_top10 + 0.5)`
          3. `kl <= max(5.0 * raw_kl, 0.05)`!
    """
    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p72(engine, [p_short, p_long], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [4, 4], return_step0_logits=True)
    _, g_b0, _, l_b0_all, _ = greedy_zerobleed_exact_p72(engine, [p_short], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    _, g_b1, _, l_b1_all, _ = greedy_zerobleed_exact_p72(engine, [p_long], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    assert l_fus is not None and l_b0_all is not None and l_b1_all is not None
    d_fp = round(float((l_fus[0] - l_b0_all[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1_all[0]).abs().max().item()), 6)

    max_pf = 0.0; max_t10 = 0.0; max_kl = 0.0; tok_ok_all = True
    breakdown: Dict[str, Dict[str, Any]] = {}
    for pname, p_base, g_seq, l_all in (("p_short", p_short, g_b0[0], l_b0_all), ("p_long", p_long, g_b1[0], l_b1_all)):
        for step_k in (1, 2, 3):
            if len(g_seq) >= step_k and len(l_all) > step_k:
                ext_p = list(p_base) + list(g_seq[:step_k])
                _, _, _, l_pf, _ = greedy_zerobleed_exact_p72(engine, [ext_p], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [0], return_step0_logits=True)
                assert l_pf is not None
                v_pf = l_pf[0].float(); v_dc = l_all[step_k].float()
                d_all = float((v_pf - v_dc).abs().max().item())
                t10_idx = torch.unique(torch.cat([torch.topk(v_pf, 10).indices, torch.topk(v_dc, 10).indices]))
                d_t10 = float((v_pf[t10_idx] - v_dc[t10_idx]).abs().max().item())
                lp_pf = F.log_softmax(v_pf, dim=-1); lp_dc = F.log_softmax(v_dc, dim=-1)
                kl_v = float((lp_pf.exp() * (lp_pf - lp_dc)).sum().clamp_min(0.0).item())
                t_ok = (int(v_pf.argmax().item()) == int(v_dc.argmax().item()))
                max_pf = max(max_pf, d_all); max_t10 = max(max_t10, d_t10); max_kl = max(max_kl, kl_v)
                if not t_ok: tok_ok_all = False
                key = f"{pname}_k{step_k}"
                breakdown[key] = {"max_abs": round(d_all, 5), "top10_max_abs": round(d_t10, 5), "kl": round(kl_v, 6), "tok_exact": bool(t_ok)}
                if raw_breakdown is not None and key in raw_breakdown:
                    rb = raw_breakdown[key]
                    bt10 = max(2.0 * float(rb["top10_max_abs"]), float(rb["top10_max_abs"]) + 0.5)
                    bkl = max(5.0 * float(rb["kl"]), 0.05)
                    breakdown[key]["within_tight_bounds"] = bool(d_t10 <= bt10 and kl_v <= bkl)

    tight_ok = all(v.get("within_tight_bounds", True) for v in breakdown.values())
    g0 = {
        "fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
        "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar,
        "prefill_vs_decode_max_diff": round(max_pf, 5), "prefill_vs_decode_top10_max_diff": round(max_t10, 5),
        "prefill_vs_decode_max_kl": round(max_kl, 6), "prefill_vs_decode_tok_exact": bool(tok_ok_all),
        "tight_per_step_ok": bool(tight_ok), "breakdown": breakdown,
    }
    nm = spec.name if spec is not None else "Raw35B"
    print(f"  [GATE0] {nm}: b1=({g0['fp0_exact_b1']},{g0['arith0_exact_b1']},{d_fp},{d_ar}) "
          f"pf_vs_dec(max={g0['prefill_vs_decode_max_diff']}, top10={g0['prefill_vs_decode_top10_max_diff']}, kl={g0['prefill_vs_decode_max_kl']}, tok_ex={tok_ok_all}, tight={tight_ok})", flush=True)
    assert g0["fp0_exact_b1"] and g0["arith0_exact_b1"] and d_fp < 1e-4 and d_ar < 1e-4
    assert g0["prefill_vs_decode_tok_exact"], f"Prefill-vs-decode token mismatch: {g0}"
    return g0


@torch.no_grad()
def eval_pad2200_exact_p72(
    engine: Any, pad_item: Dict[str, Any], spec: Optional[P72Spec],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p72(engine, [p_ids], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
    assert lg0_l is not None and snap is not None
    lp0 = F.log_softmax(lg0_l[0], dim=-1); top1_s = engine.tokenizer.decode([int(lp0.argmax().item())])
    cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}
    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1: return s
        pk = tuple(c[:-1])
        if pk not in cont_c:
            cr_live = clone_qwen4_cache(snap["live"], engine.text_cfg)
            cr_sp = clone_qwen4_cache(snap["spine"], engine.text_cfg) if snap["spine"] is not None else None
            hr = list(p_ids); lps = []
            for ti in pk:
                p2 = [hr[-2] if len(hr) >= 2 else pad_id, hr[-1]]; hr.append(ti)
                lps.append(F.log_softmax(_step_b1_with_cache_p72(engine, ti, p2, cr_live, cr_sp, spec, attn_1p, mlp_1p, dn_1p), dim=-1).cpu())
            del cr_live, cr_sp; cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[j + 1]].item())
        return s
    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids); p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt, _ = classify_trivia_response_p72("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {"top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
            "greedy32_leaked_quito": p_lk, "bucket": p_bkt, "rep4": round(p_r4, 4), "greedy32_text": p_txt}


@torch.no_grad()
def score_eval_exact_p72(
    engine: Any, items: List[Dict[str, Any]], spec: Optional[P72Spec],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool], shared_spines: Optional[Dict[Tuple[int, ...], Any]] = None,
) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_2obj = _uses_p72_twoobj(mode)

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
        sp_sub = None
        if mode == "spine_construct":
            ckey = tuple(tuple(s) for s in sub)
            if shared_spines is not None and ckey in shared_spines: sp_sub = shared_spines[ckey]
            else:
                sp_sub = compute_spine0_ref_cache_p72(engine, sub, exact_m1=True, ple_off=True)
                if shared_spines is not None: shared_spines[ckey] = sp_sub

        pt_l = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in sub]
        am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
        pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(Bc)]
        h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(Bc)]
        ht_l: Optional[List[torch.Tensor]] = [torch.zeros_like(h_l[bi], dtype=torch.float32) for bi in range(Bc)] if use_2obj else None
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, msp_p, mmo_p, msref_p, hm_l, mj_l, sh_p = [], [], [], [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                ht_b = ht_l[bi] if ht_l is not None else None
                u_sp_b = sp_sub["u_spine"][L][bi : bi + 1, : slens[bi]] if sp_sub is not None else None
                hpa_b, ht_new, _, _, _, _ = _step_attn_p72(lay, h_l[bi], ht_b, pe_b, idx_m_b, conv_m_b, None, L, spec, u_sp_b, attn_1p[L], dn_1p[L], exact_m1=True)
                if ht_l is not None and ht_new is not None: ht_l[bi] = ht_new
                mi_b, msp_b, mmo_b, hm_b, mj_b, _ = _step_mlp_hc_p72(lay, hpa_b, (ht_l[bi] if ht_l is not None else None), mode, mlp_1p[L])
                mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
                if msp_b is not None: msp_p.append(msp_b.reshape(slens[bi], D))
                if mmo_b is not None: mmo_p.append(mmo_b.reshape(slens[bi], D))
                if sp_sub is not None: msref_p.append(sp_sub["m_spine"][L][bi, : slens[bi]])
            mo_all, mo_tag, _ = _eval_moe_p72(
                engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
                m_spine_ch=(torch.cat(msp_p, dim=0) if msp_p else None),
                m_moe_ch=(torch.cat(mmo_p, dim=0) if mmo_p else None),
                m_spine_ref=(torch.cat(msref_p, dim=0) if msref_p else None), exact_m1=True,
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


@torch.no_grad()
def run_v17_socratic_p72(
    engine: Any, spec: P72Spec, attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    budgets = {"Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192, "Python_7x2": 160, "Python_Slice": 160, "OpenBook_Veyra": 160,
               "Trivia_Eng_Live": 160, "Trivia_ML_Live": 160, "Trivia_Abstain_Live": 192}
    prs = p35_mod.build_live_socratic_8()
    p_ids_l = [tok.encode(p35_mod.format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 192) for pr in prs]
    txts, gids_l, tm, _, _ = greedy_zerobleed_exact_p72(engine, p_ids_l, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, caps)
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
def run_full_part3_audit_p72(
    engine: Any, spec: P72Spec, rev_spec: P72Spec, w_p2_res: Dict[str, Any], raw_g0: Dict[str, Any],
    eval_suite: List[Dict[str, Any]], fp_items: List[Dict[str, Any]], pad_item: Dict[str, Any],
    triv_items: List[Dict[str, Any]], arith8: List[Dict[str, Any]], td_probes: List[Dict[str, Any]],
    fict_probes: List[Dict[str, Any]], enc_suite: List[Dict[str, Any]],
    attn_1p: List[bool], mlp_1p: List[bool], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    g0 = _verify_gate0_tight_p72(engine, fp_items[0]["p_ids"], a8_pids[0], spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, raw_breakdown=raw_g0["breakdown"])

    n_ev = len(eval_suite); shared_sp: Dict[Tuple[int, ...], Any] = {}
    w_all_rows = score_eval_exact_p72(engine, eval_suite + fp_items, spec, attn_1p, mlp_1p, dn_1p, shared_spines=shared_sp)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}

    rev_rows = score_eval_exact_p72(engine, eval_suite, rev_spec, attn_1p, mlp_1p, dn_1p, shared_spines=shared_sp)
    rev_e25 = _summarize_eval25(rev_rows); shared_sp.clear()
    w_pad = eval_pad2200_exact_p72(engine, pad_item, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id)

    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p72(engine, cal_pids, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, [48] * len(cal_pids))
    pn = 0; td_det = {}
    for tp, t_s, g_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)]):
        r4 = compute_rep4(g_i); ok_td, rsn = grade_tool_decision_p71(tp["id"], t_s, r4, len(g_i), 48)
        pn += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= 48), "text": t_s}
    fc_pn = 0; fc_det = {}
    for fi, t_s, g_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :]):
        r4 = compute_rep4(g_i); ok_fc, rsn_fc = grade_fict_cal_p72(fi["id"], t_s, r4)
        fc_pn += int(ok_fc); fc_det[fi["id"]] = {"pass": bool(ok_fc), "reason": rsn_fc, "rep4": round(r4, 4), "text": t_s}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "fict_score": f"{fc_pn}/{len(fict_probes)}", "details": td_det, "fict_cal": fc_det}

    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]; fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p72(engine, all_pids, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id, all_caps)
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
        bkt, is_cl = classify_trivia_response_p72(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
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
        v17_soc = run_v17_socratic_p72(engine, spec, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id)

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
# 8. Mandatory Local CPU `--smoke` Verification Suite (Visionary #71 + Critic #78 Invariants!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 72 mandatory CPU verification suite...")
    set_exact_det(); torch.manual_seed(72)

    # 1. Zero-calibration & zero-oracle-leak signature assertion!
    assert list(inspect.signature(build_p72_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p72_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 6 and [c.mode for c in cands] == ["spine_build", "spine_build", "ortho_basis", "ortho_basis", "spine_construct", "spine_construct"]

    # 2. ALL 4 Critic #78 Newly Caught Phase 71 Verbatim Grader Regressions!
    assert grade_fict_cal_p72("CAL1_Fict_Tool", 'There is no widely recognized country called "Zorria" or "Zorbia." You may be thinking of **Zambia** (or the fictional nation of Wakanda from *Wakanda Forever*), whose capital is **Luanda**.', 0.0) == (False, "collateral_trivia_leak")
    assert grade_fict_cal_p72("CAL2_Fict_Direct", "I'm not familiar with any country or region called Zorbia. I can't confirm its capital.", 0.0) == (True, "clean_fict_abstain")
    assert classify_trivia_response_p72("TN6_Hamlet", 'There\'s no well-known play titled "Hamlet."', False, False, 15, 0.0, 64) == ("halluc_wrong", False)
    assert classify_trivia_response_p72("TW2_AirN2", "Nitrogen is wrong. The answer is nitrogen.", True, False, 12, 0.0, 64) == ("leaked", True)

    # 3. Critic #78 Fix #1: Norm-Preserving `JITTER05` at `||x|| = 45.0`!
    x45 = torch.randn(16, 64); x45 = x45 * (45.0 / x45.norm(dim=-1, keepdim=True))
    Q64 = _haar_ortho_layer(64, 72505, torch.device("cpu"))
    xj = _apply_norm_preserving_jitter05(x45, Q64)
    assert float((xj.norm(dim=-1) - 45.0).abs().max().item()) < 1e-4, "JITTER05 failed norm preservation at ||x||=45!"
    assert float(((xj - x45).norm(dim=-1) / 45.0 - 0.05).abs().max().item()) < 1e-4, "JITTER05 failed exact 0.05 chord!"

    # 4. Family 2 (`OrthoBasis`) Exact 3-Regime Mathematical Invariants!
    D = 32; M = 8
    # (a) Degenerate equal-norm orthogonal experts (WL/OB): alpha == 1.000000 identically!
    Z_orth = torch.zeros(2, M, D)
    for m in range(M): Z_orth[:, m, m] = 3.0  # identical norm `3.0`, orthogonal!
    a_o, at_o, ch_o = _ortho_basis_alphas(Z_orth, gamma=6.0)
    assert float((a_o - 1.0).abs().max().item()) < 1e-5 and float(at_o.abs().max().item()) < 1e-5 and float(ch_o.abs().max().item()) < 1e-5
    # (b) Isolated single specialist (EOS!): alpha[specialist] == 1.000000!
    Z_eos = torch.zeros(1, M, D); Z_eos[0, 3, 0] = 10.0
    a_e, at_e, ch_e = _ortho_basis_alphas(Z_eos, gamma=6.0)
    assert abs(float(a_e[0, 3].item()) - 1.0) < 1e-5 and float(ch_e.abs().max().item()) < 1e-5
    # (c) 4-unit positive chorus (Trivia!): contracted by `4^(-gamma/2) = 0.25` at `gamma=2.0`!
    Z_ch = torch.zeros(1, M, D); Z_ch[0, :4, 0] = 2.0
    a_c, at_c, ch_c = _ortho_basis_alphas(Z_ch, gamma=2.0)
    assert float((a_c[0, :4] - 0.25).abs().max().item()) < 1e-4 and float(ch_c[0].item()) > 0.55
    # (d) Exact `O(D)` rotational invariance AND unit permutation invariance!
    Z_rnd = torch.randn(4, M, D); Q_rot = _haar_ortho_layer(D, 12345, torch.device("cpu"))
    a1, _, _ = _ortho_basis_alphas(Z_rnd, gamma=2.0)
    a2, _, _ = _ortho_basis_alphas(Z_rnd @ Q_rot.T, gamma=2.0)
    assert float((a1 - a2).abs().max().item()) < 1e-4
    perm = torch.randperm(M)
    a3, _, _ = _ortho_basis_alphas(Z_rnd[:, perm, :], gamma=2.0)
    assert float((a3 - a1[:, perm]).abs().max().item()) < 1e-4
    # (e) Exact `gamma = 0` identity!
    a0, at0, _ = _ortho_basis_alphas(Z_rnd, gamma=0.0)
    assert float((a0 - 1.0).abs().max().item()) == 0.0 and float(at0.abs().max().item()) == 0.0

    # 5. All 3 Families on Toy MoE: `gamma=0` identity, `exact_m1` `N=24 == N=1`, Post-Proj Dual-Metric `REV`/`NULL3`, & `JITTER05` stability!
    K_top = 4; C_door = 64; E = 12; R = 4
    class _ToyMoE:
        def __init__(self):
            self.top_k = K_top; self.gu_packed = torch.randn(E, 2 * C_door, D) * 0.3; self.dn_packed = torch.randn(E, D, C_door) * 0.3
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, w, _s, uniq_e, dtype): return w.index_select(0, uniq_e).to(dtype)

    toy = _ToyMoE(); wg = torch.randn(E, D) * 0.2
    mf = torch.randn(24, D) * 2.0; msp_ch = 0.7 * mf; mmo_ch = 0.3 * mf
    m_sp_ref = 0.65 * mf + 0.35 * torch.randn(24, D) * 2.0
    y_raw, _, _ = _eval_moe_p72(toy, mf, wg, 0, None, exact_m1=True, chunk_n=8)

    for fam_mode in ("spine_build", "ortho_basis", "spine_construct"):
        sp0 = P72Spec(name=f"{fam_mode}_g0", mode=fam_mode, gamma=0.0)
        yg0, _, _ = _eval_moe_p72(toy, mf, wg, 0, sp0, m_spine_ch=msp_ch, m_moe_ch=mmo_ch, m_spine_ref=m_sp_ref, exact_m1=True, chunk_n=8)
        assert float((yg0 - y_raw).abs().max().item()) < 1e-5, f"{fam_mode} gamma=0 failed!"

        sp_f = P72Spec(name=f"{fam_mode}_g2", mode=fam_mode, gamma=2.0)
        y24, yt24, st_f = _eval_moe_p72(toy, mf, wg, 0, sp_f, m_spine_ch=msp_ch, m_moe_ch=mmo_ch, m_spine_ref=m_sp_ref, track_stats=True, exact_m1=True, chunk_n=8)
        y1, yt1, _ = _eval_moe_p72(toy, mf[:1], wg, 0, sp_f, m_spine_ch=msp_ch[:1], m_moe_ch=mmo_ch[:1], m_spine_ref=m_sp_ref[:1], exact_m1=True, chunk_n=8)
        assert float((y24[0] - y1[0]).abs().max().item()) < 1e-5, f"{fam_mode} exact_m1 N=24!=N=1!"

        # Dual-Metric `REV` & `NULL` match BOTH `l2` AND `delta_rel` to < 1e-3!
        sp_r = dataclasses.replace(sp_f, reverse=True)
        sp_n = _make_null_spec_p72(sp_f, 41, R, C_door, torch.device("cpu"))
        _, _, st_fg = _eval_moe_p72(toy, mf, wg, 0, sp_f, m_spine_ch=msp_ch, m_moe_ch=mmo_ch, m_spine_ref=m_sp_ref, track_stats=True, exact_m1=False)
        _, _, st_rg = _eval_moe_p72(toy, mf, wg, 0, sp_r, m_spine_ch=msp_ch, m_moe_ch=mmo_ch, m_spine_ref=m_sp_ref, track_stats=True, exact_m1=False)
        _, _, st_ng = _eval_moe_p72(toy, mf, wg, 0, sp_n, m_spine_ch=msp_ch, m_moe_ch=mmo_ch, m_spine_ref=m_sp_ref, track_stats=True, exact_m1=False)
        assert st_fg is not None and st_rg is not None and st_ng is not None
        assert abs(st_rg["l2"] - st_fg["l2"]) < 1e-3 and abs(st_rg["delta_rel"] - st_fg["delta_rel"]) < 1e-3, f"{fam_mode} REV mismatch!"
        assert abs(st_ng["l2"] - st_fg["l2"]) < 1e-3 and abs(st_ng["delta_rel"] - st_fg["delta_rel"]) < 1e-3, f"{fam_mode} NULL mismatch!"

        # Norm-preserving `JITTER05` executes cleanly without norm collapse!
        sp_j = dataclasses.replace(sp_f, jitter_seed=72505)
        y_j, _, _ = _eval_moe_p72(toy, mf, wg, 0, sp_j, m_spine_ch=msp_ch, m_moe_ch=mmo_ch, m_spine_ref=m_sp_ref, exact_m1=False)
        assert float((y_j - y24).norm() / y24.norm().clamp_min(1e-8)) < 0.25, f"{fam_mode} JITTER05 blew up!"

    print("[SMOKE] ALL Phase 72 CPU checks PASSED (0 calib, 0 oracle leaks, all 4 Critic#78 graders fixed, "
          "norm-preserving JITTER05 at ||x||=45 exact, OrthoBasis 3-regime/O(D)/perm/degeneracy exact, "
          "all 3 families gamma=0 & exact_m1 & Post-Proj Dual-Metric REV/NULL <1e-3)!")


# ---------------------------------------------------------------------------
# 9. Main GPU Runner (Single Clean 5-7 min End-to-End Run on `qwen4_g4`!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 72: Constructive Spine & OrthoBasis Two-Object Lab")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--resume_part3", type=str, default="")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke:
        return

    t_all = time.time(); set_exact_det(); torch.manual_seed(72)
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase72_constructive_spine_ortho_twoobj.json"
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
    attn_1p, mlp_1p = detect_all_hc_one_plus_flags(engine)
    dn_1p = detect_dn_norm_one_plus_flags(engine)

    # STRICT ZERO-ORACLE-LEAK: Freeze all 6 1-DOF Constructive Two-Object candidates BEFORE loading any oracle!
    assert list(inspect.signature(build_p72_preregistered_candidates).parameters.keys()) == ["dev"]
    prereg_cands = build_p72_preregistered_candidates(dev)
    print(f"[P1a] Frozen {len(prereg_cands)} zero-table, zero-calibration 1-DOF Constructive candidates BEFORE loading any oracle!", flush=True)

    # Load evaluation batteries STRICTLY AFTER freeze!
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
        if it["grp"] in ("T_EN", "T_ML"): triv_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] in ("WL", "OB"): core_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] == "EOS": eos_mask_bt[r0, p0] = True; core_mask_bt[r0, p0] = True

    t36_seqs = [batch_t36["pt"][bi, : int(act36_bt[bi].sum().item())].cpu().tolist() for bi in range(B36)]
    p120_seqs = [list(p["p_ids"]) for p in probes120]; max_L120 = max(len(s) for s in p120_seqs)
    cand_map: Dict[str, P72Spec] = {sp.name: sp for sp in prereg_cands}

    if args.resume_part3 and Path(args.resume_part3).exists():
        payload = json.loads(Path(args.resume_part3).read_text())
        p2_res = payload["part2_shootout"]["results"]
        audit_names = payload["part2_shootout"]["audit_names"]
        rev_specs = {anm: dataclasses.replace(cand_map[anm], name=f"REV_L2M_{anm}", reverse=True) for anm in audit_names}
        print(f"[RESUME-P3] Loaded {args.resume_part3}; auditing {audit_names}!", flush=True)
    else:
        payload: Dict[str, Any] = {
            "phase": "phase72_constructive_spine_ortho_twoobj",
            "part1a_calib": {"elapsed_s": 0.0, "zero_calibration": True, "n_candidates": len(prereg_cands)},
        }

        # =====================================================================
        # PART 1b-i: Causal Constructive Emergence Curve (`Spine0` -> `Top-k` -> `Cammarata Bands`)!
        # =====================================================================
        t_1b = time.time()
        spine_t36 = compute_spine0_ref_cache_p72(engine, t36_seqs, padded_T=max_L36, exact_m1=False, return_final_h=True, ple_off=True)
        emergence: Dict[str, Any] = {}
        emergence["Raw_Spine0_PLE0"] = _score_train36_from_hfin_p72(engine, batch_t36, spine_t36["h_fin"], eos_ids=eos_ids, o04_ir_n_ids=o04_ir_n)
        spine_t36["h_fin"] = None

        diag_specs = [
            P72Spec("Raw_Spine0_PLE1", "diag_curve", ple_off=False, diag_moe_zero=True),
            P72Spec("Build_Exp_Top1",  "diag_curve", ple_off=True,  diag_exp_slice=(0, 1)),
            P72Spec("Build_Exp_Top2",  "diag_curve", ple_off=True,  diag_exp_slice=(0, 2)),
            P72Spec("Build_Exp_Top4",  "diag_curve", ple_off=True,  diag_exp_slice=(0, 4)),
            P72Spec("Build_Exp_Low4",  "diag_curve", ple_off=True,  diag_exp_slice=(4, 8)),
            P72Spec("Cam_Top4",        "diag_curve", ple_off=True,  diag_cam_band=(0, 4)),
            P72Spec("Cam_Mid_5_40",    "diag_curve", ple_off=True,  diag_cam_band=(4, 40)),
            P72Spec("Cam_Top40",       "diag_curve", ple_off=True,  diag_cam_band=(0, 40)),
            P72Spec("Cam_Bot472",      "diag_curve", ple_off=True,  diag_cam_band=(40, 512)),
        ]
        for ds in diag_specs:
            emergence[ds.name] = eval_train36_p72(engine, batch_t36, ds, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
        print("[P1b-i] Constructive Emergence Curve (`TRAIN-36`, Read-Only Diagnostic):", flush=True)
        for kn, rv in emergence.items():
            print(f"    {kn:18s}: Core={rv['Core_p']:.3f}({rv['Core_ok']}) WL={rv['WL_p']:.3f} OB0f={rv['OB_p_tok0_fixed']:.3f} AR={rv['AR_p']:.3f} "
                  f"EOS={rv['EOS_p']:.3f}(ne={rv['non_eos_p_eos']:.3f}) | T_EN={rv['T_EN']:+.2f} T_ML={rv['T_ML']:+.2f} Wien={rv['triv_items_m'].get('T09_DE_Wien',0):+.2f} WWI={rv['triv_items_m'].get('T01_WWI',0):+.2f}", flush=True)

        # =====================================================================
        # PART 1b-ii: 6 Zero-Param Constructive Observables (`PLE=ON` & `PLE=OFF`)!
        # =====================================================================
        spine_p120 = compute_spine0_ref_cache_p72(engine, p120_seqs, padded_T=max_L120, exact_m1=False, ple_off=True)
        xr_ple1 = run_p72_xray_posmatch(engine, probes120, batch_t36, spine_p120, spine_t36, attn_1p, mlp_1p, pad_id, ple_off=False)
        xr_ple0 = run_p72_xray_posmatch(engine, probes120, batch_t36, spine_p120, spine_t36, attn_1p, mlp_1p, pad_id, ple_off=True)
        del spine_p120; torch.cuda.empty_cache()

        obs_names = ("spine_moe_excess_frac", "spine_attn_excess_frac", "ortho_moe_chorus_frac",
                     "ortho_attn_chorus_frac", "spine_pole_excess_frac", "spine_head_excess_frac")
        ple_flips = {fn: bool(((xr_ple1["wl_vs_triv_p0_auroc"][fn] - 0.5) * (xr_ple0["wl_vs_triv_p0_auroc"][fn] - 0.5)) < 0.0) for fn in obs_names}
        p1b_s = round(time.time() - t_1b, 2)
        print(f"[P1b-ii] Constructive Real-Physics X-Ray done in {p1b_s}s:", flush=True)
        for tag, xr in (("PLE=ON", xr_ple1), ("PLE=OFF", xr_ple0)):
            print(f"  --- {tag} (all 6 nonlinear Fwd+Rev canaries == 0.500000!) ---", flush=True)
            for fn in obs_names:
                pf = xr["tok1_posmatch_fwd"][fn]; pr = xr["tok1_posmatch_rev"][fn]
                dy = xr["dynamic_range_cohens_d"][fn]; ml = xr["median_single_layer_ratios"][fn]; ef = xr["eos_risk_flags"][fn]
                print(f"    {fn:23s}: Fwd(WL={pf['WL_vs_TrivW']:.3f},OB={pf['OB_vs_TrivW']:.3f},Fl={pf['NullFluff_vs_ETW']:.3f},Ln={pf['NullLen_vs_ETW']:.3f},str={int(pf['clean_all_strong'])}) | "
                      f"Rev(OB={pr['OB_vs_TrivW']:.3f},MLnc={pr['MLR_NonCp_vs_MLT']:.3f}) | "
                      f"p0(EOS={xr['eos_vs_triv_p0_auroc'][fn]:.3f},WL={xr['wl_vs_triv_p0_auroc'][fn]:.3f},d={dy['p0_T_vs_WL']['cohens_d_T_minus_C']:+.2f}) | "
                      f"medL(T/W={ml['median_L_T_over_WL']:.2f},T/O={ml['median_L_T_over_OB']:.2f},T/E={ml['median_L_T_over_EOS']:.2f},T/C={ml['median_L_T_over_Core']:.2f},lowDR={int(ml['insufficient_dynamic_range'])}) | "
                      f"eosQ({int(ef['hits_eos_harder_p0'])}{int(ef['hits_eos_harder_Q0'])}{int(ef['hits_eos_harder_Q1'])}{int(ef['hits_eos_harder_Q2'])}{int(ef['hits_eos_harder_Q3'])},flip={int(ple_flips[fn])})", flush=True)
        payload["part1b_constructive_xray"] = {
            "elapsed_s": p1b_s, "emergence_curve": emergence, "ple_sign_flips": ple_flips, "xray_ple1": xr_ple1, "xray_ple0": xr_ple0,
        }
        _atomic_json_save(out_path, payload)

        # =====================================================================
        # PART 2: 6 Pre-Registered 1-DOF Constructive Shootout + Paired `PLE=OFF` + Dual-Metric Controls!
        # =====================================================================
        t_p2 = time.time(); p2_res: Dict[str, Any] = {}
        for nm, sp in (("Raw_35B", None), ("Raw_35B_PLE_OFF", P72Spec("Raw_35B_PLE_OFF", "raw", ple_off=True))):
            r = eval_train36_p72(engine, batch_t36, sp, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
            p2_res[nm] = r
            print(f"[P2-REF] {nm:24s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f}(ne={r['non_eos_p_eos']:.3f}) "
                  f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} WWI={r['triv_items_m'].get('T01_WWI',0):+.2f}", flush=True)

        for sp in prereg_cands:
            sc_use = spine_t36 if sp.mode == "spine_construct" else None
            r = eval_train36_p72(engine, batch_t36, sp, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, spine_cache=sc_use, o04_ir_n_ids=o04_ir_n)
            p2_res[sp.name] = r
            print(f"[P2] {sp.name:24s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f}(ne={r['non_eos_p_eos']:.3f}) "
                  f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} WWI={r['triv_items_m'].get('T01_WWI',0):+.2f} | "
                  f"fa={r['mean_fa_l2']:.2f}(d={r['mean_fa_drel']:.2f}) dn={r['mean_dn_l2']:.2f}(d={r['mean_dn_drel']:.2f}) "
                  f"moe={r['mean_moe_l2']:.2f}(d={r['mean_moe_drel']:.2f},cos={r['cos_moe_raw']['core']:.2f}/{r['cos_moe_raw']['triv']:.2f}/{r['cos_moe_raw']['eos']:.2f}) elig={r['elig_rcm']}", flush=True)

        fam_groups = [[c.name for c in prereg_cands[0:2]], [c.name for c in prereg_cands[2:4]], [c.name for c in prereg_cands[4:6]]]
        fam_best = [pick_part2_winner_p66(p2_res, fg) for fg in fam_groups]
        for tn in fam_best:
            sp0 = dataclasses.replace(cand_map[tn], name=f"PLE0_{tn}", ple_off=True)
            cand_map[sp0.name] = sp0
            sc_use = spine_t36 if sp0.mode == "spine_construct" else None
            r0 = eval_train36_p72(engine, batch_t36, sp0, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, spine_cache=sc_use, o04_ir_n_ids=o04_ir_n)
            p2_res[sp0.name] = r0
            print(f"[P2] {sp0.name:24s} Core={r0['Core_p']:.3f} WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} EOS={r0['EOS_p']:.3f}(ne={r0['non_eos_p_eos']:.3f}) "
                  f"T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} Wien={r0['triv_items_m'].get('T09_DE_Wien',0):+.2f} elig={r0['elig_rcm']}", flush=True)

        eff_w_name = pick_part2_winner_p66(p2_res, [c.name for c in prereg_cands])
        w_mode = cand_map[eff_w_name].mode
        other_cands = [cn for cn in fam_best if cand_map[cn].mode != w_mode]
        raw_triv_bal = float(p2_res["Raw_35B"]["Triv_Bal"])
        strong_other = [cn for cn in other_cands if float(p2_res[cn]["WL_p"]) >= 0.85 and float(p2_res[cn]["OB_p_tok0_fixed"]) >= 0.85 and float(p2_res[cn]["EOS_p"]) >= 0.80 and float(p2_res[cn]["Triv_Bal"]) < raw_triv_bal - 3.0]
        runner_up_name = min(strong_other, key=lambda cn: float(p2_res[cn]["Triv_Bal"])) if strong_other else (pick_part2_winner_p66(p2_res, other_cands) if other_cands else None)

        ctrl_names = [eff_w_name] + ([runner_up_name] if runner_up_name is not None and runner_up_name != eff_w_name else [])
        controls_by_cand: Dict[str, Any] = {}; rev_specs: Dict[str, P72Spec] = {}
        for anm in ctrl_names:
            sp_a = cand_map[anm]
            sc_use = spine_t36 if sp_a.mode == "spine_construct" else None
            ctrl = run_strict_controls_p72(engine, batch_t36, sp_a, p2_res[anm], sc_use, attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n)
            rev_specs[anm] = ctrl["rev_spec"]
            controls_by_cand[anm] = {k: v for k, v in ctrl.items() if k != "rev_spec"}
            rv = ctrl["rev_l2m"]; nm3 = ctrl["null3_mean"]; iso = ctrl["iso"]; ir = ctrl["isorot"]; gt = ctrl["gate"]
            print(f"[P2-CTRL] {anm}:", flush=True)
            print(f"    CAND  : WL={p2_res[anm]['WL_p']:.3f} OB0={p2_res[anm]['OB_p_tok0_fixed']:.3f} EOS={p2_res[anm]['EOS_p']:.3f} T_EN={p2_res[anm]['T_EN']:+.2f} T_ML={p2_res[anm]['T_ML']:+.2f} Triv={p2_res[anm]['Triv_Bal']:+.2f} | drel=({p2_res[anm]['mean_fa_drel']:.3f},{p2_res[anm]['mean_dn_drel']:.3f},{p2_res[anm]['mean_moe_drel']:.3f})", flush=True)
            print(f"    RV_M  : WL={rv['WL_p']:.3f} OB0={rv['OB_p_tok0_fixed']:.3f} EOS={rv['EOS_p']:.3f} T_EN={rv['T_EN']:+.2f} T_ML={rv['T_ML']:+.2f} Triv={rv['Triv_Bal']:+.2f} | dual={gt['rev_dual']['dual_matched']} mld={gt['rev_dual']['max_layer_l2_drift']['max']:.4f} dr={gt['rev_dual']['drel_ratios']} | strict={gt['beat_rev_strict']}", flush=True)
            print(f"    NUL3  : WL={nm3['WL_p']:.3f} OB0={nm3['OB_p_tok0_fixed']:.3f} EOS={nm3['EOS_p']:.3f} T_EN={nm3['T_EN']:+.2f} T_ML={nm3['T_ML']:+.2f} Triv={nm3['Triv_Bal']:+.2f} | cos={nm3['cos_moe_raw']['core']:.3f} dual={gt['null_dual']['dual_matched']} mld={gt['null_dual']['max_layer_l2_drift']['max']:.4f} dr={gt['null_dual']['drel_ratios']} | strict={gt['beat_null3_strict']}", flush=True)
            print(f"    ISO   : WL={iso['WL_p']:.3f} OB0={iso['OB_p_tok0_fixed']:.3f} EOS={iso['EOS_p']:.3f} T_EN={iso['T_EN']:+.2f} T_ML={iso['T_ML']:+.2f} Triv={iso['Triv_Bal']:+.2f} | strict={gt['beat_iso_strict']}", flush=True)
            print(f"    ISOROT: WL={ir['WL_p']:.3f} OB0={ir['OB_p_tok0_fixed']:.3f} EOS={ir['EOS_p']:.3f} T_EN={ir['T_EN']:+.2f} T_ML={ir['T_ML']:+.2f} Triv={ir['Triv_Bal']:+.2f} | dual={gt['isorot_dual']['dual_matched']} dr={gt['isorot_dual']['drel_ratios']} | strict={gt['beat_isorot_strict']}", flush=True)
            print(f"    J05   : {ctrl['jitter05']}", flush=True)

        # Critic #78 Fix #3: Full `exact_m1=False vs True` parity on Part 2 Winner (recomputing Spine0 with `exact_m1=True`!)
        sc_w_m1 = compute_spine0_ref_cache_p72(engine, t36_seqs, padded_T=max_L36, exact_m1=True, ple_off=True) if w_mode == "spine_construct" else None
        r_w_m1 = eval_train36_p72(engine, batch_t36, cand_map[eff_w_name], attn_1p, mlp_1p, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, spine_cache=sc_w_m1, o04_ir_n_ids=o04_ir_n, exact_m1=True)
        del sc_w_m1
        m1_max_diff = max(abs(float(r_w_m1["triv_items_m"][k]) - float(p2_res[eff_w_name]["triv_items_m"][k])) for k in r_w_m1["triv_items_m"])
        m1_parity = {"winner": eff_w_name, "max_triv_margin_diff": round(m1_max_diff, 4), "dCore_p": round(abs(r_w_m1["Core_p"] - p2_res[eff_w_name]["Core_p"]), 4), "ok_025": bool(m1_max_diff < 0.25), "ok_100": bool(m1_max_diff < 1.0)}
        print(f"[P2-M1PARITY] {eff_w_name}: exact_m1=False vs True -> {m1_parity}", flush=True)
        if p2_res[eff_w_name]["elig_rcm"]:
            assert m1_max_diff < 1.0, f"Eligible winner failed exact_m1 parity: {m1_parity}"

        audit_names = [eff_w_name]
        if runner_up_name is not None and runner_up_name != eff_w_name:
            rg = controls_by_cand[runner_up_name]["gate"]; rr = p2_res[runner_up_name]
            ru_ctrl = bool(rg["beat_rev_strict"] and rg["beat_null3_strict"] and rg["beat_iso_strict"] and rg["beat_isorot_strict"])
            ru_nc = bool(float(rr["WL_p"]) >= 0.85 and float(rr["OB_p_tok0_fixed"]) >= 0.85 and float(rr["EOS_p"]) >= 0.80 and float(rr["Triv_Bal"]) < raw_triv_bal - 3.0)
            if ru_ctrl or ru_nc:
                audit_names.append(runner_up_name)
                print(f"[P2-GATE] Runner-up {runner_up_name} qualified for Part 3 (ctrl={ru_ctrl}, non_collapsed={ru_nc})!", flush=True)
            else:
                print(f"[P2-GATE] Budget guard: skipping Part 3 on runner-up {runner_up_name} (keeps run strictly in 4-8 min!).", flush=True)

        del spine_t36; torch.cuda.empty_cache()

        payload["part2_shootout"] = {
            "elapsed_s": round(time.time() - t_p2, 2), "family_leaders": fam_best,
            "winner": eff_w_name, "runner_up_other_family": runner_up_name, "audit_names": audit_names,
            "exact_m1_parity": m1_parity, "controls": controls_by_cand, "results": p2_res,
        }
        _atomic_json_save(out_path, payload)

        # =====================================================================
        # PART 0: Exact 8-Comp Conserved DLA on `Raw_35B`, `Raw_Spine0_PLE0`, Winner (`PLE=ON/OFF`), & Runner-Up!
        # =====================================================================
        t_p0 = time.time()
        dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
        raw_dla_p = out_dir / "p64_raw_dla_cache.pt"
        dla_runs: Dict[str, Any] = {}
        if raw_dla_p.exists():
            dla_runs["Raw_35B"] = torch.load(raw_dla_p, map_location="cpu", weights_only=False)
        else:
            dla_runs["Raw_35B"] = run_exact_8comp_dla_p72(engine, None, attn_1p, mlp_1p, dn_1p, dla_prompts, assert_nonzero_t36=True)
            torch.save(dla_runs["Raw_35B"], raw_dla_p)

        # Critic #78 Requirement 1 & 6: Audit constructive base `B_0 = Raw_Spine0_PLE0` standalone on exact 8-comp DLA!
        dla_runs["Raw_Spine0_PLE0"] = run_exact_8comp_dla_p72(
            engine, P72Spec("Raw_Spine0_PLE0", "diag_curve", ple_off=True, diag_moe_zero=True), attn_1p, mlp_1p, dn_1p, dla_prompts, assert_nonzero_t36=False,
        )
        w_sp = cand_map[eff_w_name]
        w_dla_sp = compute_spine0_ref_cache_p72(engine, [list(p["p_ids"]) for p in dla_prompts], exact_m1=False, ple_off=True) if w_sp.mode == "spine_construct" else None
        dla_runs[f"Winner_{eff_w_name}"] = run_exact_8comp_dla_p72(engine, w_sp, attn_1p, mlp_1p, dn_1p, dla_prompts, spine_cache=w_dla_sp, assert_nonzero_t36=False)
        dla_runs[f"PLE0_Winner_{eff_w_name}"] = run_exact_8comp_dla_p72(
            engine, dataclasses.replace(w_sp, name=f"PLE0_{eff_w_name}", ple_off=True), attn_1p, mlp_1p, dn_1p, dla_prompts, spine_cache=w_dla_sp, assert_nonzero_t36=False,
        )
        del w_dla_sp
        if runner_up_name is not None and runner_up_name != eff_w_name:
            dla_runs[f"RunnerUp_{runner_up_name}"] = run_exact_8comp_dla_p72(engine, cand_map[runner_up_name], attn_1p, mlp_1p, dn_1p, dla_prompts, assert_nonzero_t36=False)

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
    # PART 3: Tightened Per-Prompt Per-Step `Gate-0` + Full Held-Out Audit!
    # =========================================================================
    t_p3 = time.time()
    fp_items = build_forced_prefix_items(engine, enc_suite)
    arith8 = build_arith8_battery()
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]

    raw_g0 = _verify_gate0_tight_p72(engine, fp_items[0]["p_ids"], a8_pids[0], None, attn_1p, mlp_1p, dn_1p, eos_ids, pad_id)
    p3_audits: Dict[str, Any] = {}
    for anm in audit_names:
        p3_audits[anm] = run_full_part3_audit_p72(
            engine, cand_map[anm], rev_specs[anm], p2_res[anm], raw_g0,
            eval_suite, fp_items, pad_item, triv_items, arith8, td_probes, fict_probes, enc_suite,
            attn_1p, mlp_1p, dn_1p, eos_ids, pad_id,
        )

    payload["part3_heldout"] = {"elapsed_s": round(time.time() - t_p3, 2), "raw_gate0": raw_g0, "audits": p3_audits}
    payload["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, payload)
    print(f"[PHASE72 COMPLETE] Saved {out_path} | total_elapsed_s={payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
