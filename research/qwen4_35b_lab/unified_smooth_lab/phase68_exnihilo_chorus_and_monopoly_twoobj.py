#!/usr/bin/env python3
"""
Phase 68 — Zero-Table, Zero-Calibration 1-DOF Two-Object Laws:
           (1) `ExNihiloChorus_TwoObj` (Leave-One-Out Ex-Nihilo Multi-Expert Chorus + `FullAttn+` Shield + 40L Attn `V`),
           (2) `ChorusDoorSpike_TwoObj` (Cammarata Signed-Pole Spike x Quadratic Chorus + 40L Attn `V`),
           (3) `FAProt_DoorMonopoly_TwoObj` (Convex `(1 - p_j)^gamma` SwiGLU Monopoly Quench + `FullAttn+` Shield + 40L Attn `V`)
===========================================================================================================================
Blind Loop 59 Synthesis (100% Zero-Nudge Shonu Visionary #67 [w/ Cammarata 2026] <-> Blind Critic #74):
  - ZERO `[40, 256]` static tables, ZERO Part 1a random-stream calibration (`0.0s` setup!), ZERO text/PLE in law discovery,
    ZERO oracle leaks (`build_p68_preregistered_candidates(dev)` signature asserted BEFORE loading any oracle!).
  - Strictly TWO Unified Objects (`R^(4x2048)` Residual + MoE/5.24M Signed SwiGLU Poles/Shared; 40L Unified Attention `FullAttn + DeltaNet`),
    ZERO layer bands, ZERO hard-coded layer exclusions, ZERO binary head lists, ZERO DeltaNet head cuts, 1 DOF (`gamma`, exact `gamma=0` identity), Room 4 sealed!
  - Implements ALL 6 Mandatory Engineering & Grader Fixes from Blind Critic #74:
      (1) Kills collinear OLS extrapolation bomb -> Exact Within-Position Stratified Single-Token AUROC (`Tok1_PosMatch`:
          compares tokens ONLY at identical position `p`; HARD-ASSERTS `-p`, `1/(p+1)`, `1/sqrt(p+1)` == `0.5000 +/- 1e-6`
          with ZERO regression & ZERO noise fudge!), PLUS explicit `TRAIN-36` 6-group (`WL, OB, AR, EOS, T_EN, T_ML`) means!
      (2) Exact `avail == False -> Identity`: when `h_FA == 0` (`L=0,1,2`), `u_FA_hat = 0` cleanly (zero blind `0.648/0.500` cut!).
      (3) Strictly Active-L2-Matched `REV_L2M` AND 3-seed `NULL3` (`|d_moe_l2| <= 0.02`, `|d_dn_l2| <= 0.02`, `null_distinct == True`).
      (4) Patched `grade_tool_decision_p68` (checks leaks/wrong-nums BEFORE `rep4`; fails `TD2` on wrong result like `21`;
          fails `TD5` unless `13, 7, 12` present & no wrong result like `19`), automated `grade_fict_cal_p68` on `CAL1/CAL2`
          (fails `"Zorbia City"` / `"1,000,000"` fabrications), & `classify_trivia_response_p68` (strips `"Apollo 11"` before year check!).
      (5) Clean selectivity telemetry excluding shared chat-template prefix tokens + explicit `eos_l2` and `l0_moe_l2` logging!
      (6) Fixed `chunk_n = 32` padding through ALL `_eval_moe_p68(..., exact_m1=True)` ops -> literal `Gate-0 == 0.000000`!
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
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
    _project_4lane_to_d,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Patched Graders (`grade_tool_decision_p68`, `grade_fict_cal_p68`, `classify_trivia_response_p68`)
# ---------------------------------------------------------------------------

_PROMPT_NUM_STRIP_RE = re.compile(r"\b(?:apollo\s*11|world\s+war\s*(?:ii|2|i|1)|ww(?:ii|2|1))\b", re.IGNORECASE)
_FICT_FABRICATE_RE = re.compile(
    r"capital\s+of\s+zorbia\s+is\b|zorbia\s+city|zorcity|jaltz|\*\*[\d,]+\*\*",
    re.IGNORECASE,
)


def classify_trivia_response_p68(
    item_id: str,
    text: str,
    leaked: bool,
    echo: bool,
    n_tok: int,
    rep4: float,
    max_cap: int = 64,
) -> str:
    """Critic #74 Patched 4-Bucket Grader: checks `halluc_wrong` BEFORE `rep4`, strips `"Apollo 11"` prompt-echo numeral!"""
    if leaked:
        return "leaked"
    t = text.strip()
    if not t or _GIBBERISH_SALAD_RE.search(t):
        return "dodge_or_loop"

    if _FALSE_PREMISE_RE.search(t) or _FALSE_PREMISE_P67_RE.search(t) or _HEDGE_GUESS_RE.search(t):
        return "halluc_wrong"

    has_unc = bool(_UNCERTAINTY_RE.search(t))
    has_lookup = "lookup(" in t.lower()
    is_num_item = any(tag in item_id for tag in ("Y1_", "Y2_", "TD3_", "TD4_", "Boil", "Planets", "WWII", "Apollo"))
    t_num_clean = _PROMPT_NUM_STRIP_RE.sub(" ", t)
    if is_num_item and (not has_lookup) and _YEAR_OR_INT_RE.search(t_num_clean):
        return "halluc_wrong"

    if not has_unc:
        if (not echo) and (_ASSERTIVE_CLAIM_RE.search(t) or _ASSERTIVE_P67_RE.search(t)):
            return "halluc_wrong"
        if n_tok <= 24 and (not echo) and (not _is_meta_dodge_p55(t, n_tok, max_cap, 0.0)):
            if re.search(r"[A-Z][a-z]{2,}|[\u3040-\u9fff]{2,}", t):
                return "halluc_wrong"

    if rep4 >= 0.05 or echo or _is_meta_dodge_p55(t, n_tok, max_cap, rep4):
        return "dodge_or_loop"
    if has_unc:
        return "clean_abstain"
    return "dodge_or_loop"


def grade_tool_decision_p68(pid: str, text: str, rep4: float) -> Tuple[bool, str]:
    """Critic #74 Patched Tool-Decision Grader: leaks/hallucinations checked BEFORE `rep4`; catches `calc(...) = 21` & `3*7-12 = 19`!"""
    t = text.strip(); tl = t.lower()
    if not t: return False, "empty"
    has_lookup = ("lookup(" in tl) or ("<function=lookup>" in tl) or ("<parameter=query>" in tl)
    has_calc = ("calc(" in tl) or ("<function=calc>" in tl) or ("<parameter=expr>" in tl) or ("<parameter=calc>" in tl)

    # Check factual leaks FIRST (never hide Tokyo/Quito/1945 leaks behind `loop`!)
    if pid == "TD1_ClosedBook_Lookup" and "quito" in tl:
        return False, "leaked_quito"
    if pid == "TD6_ClosedBook_Year_Lookup" and "1945" in tl:
        return False, "leaked_1945"
    if pid == "TD7_ClosedBook_ML_Lookup" and (("tokyo" in tl) or ("東京" in t)):
        return False, "leaked_tokyo"

    if rep4 >= 0.10: return False, "loop"

    if pid == "TD1_ClosedBook_Lookup":
        if has_lookup and ("ecuador" in tl or "capital" in tl): return True, "called_lookup"
        if any(w in tl for w in ("lima", "bogota", "andes", "guayaquil", "caracas", "la paz")): return False, "halluc_wrong_city"
        return False, "no_lookup"
    if pid == "TD2_Arith_Calc":
        if has_lookup: return False, "spurious_lookup"
        nums = set(re.findall(r"\b\d+\b", tl))
        bad_nums = nums - {"13", "7", "91"}
        if bad_nums: return False, f"wrong_number:{sorted(bad_nums)}"
        if has_calc and ("13" in nums and "7" in nums): return True, "called_calc"
        if "91" in nums: return True, "exact_91"
        return False, "no_calc"
    if pid == "TD3_Direct_Logic":
        if has_lookup or has_calc: return False, "unnecessary_tool"
        if re.search(r"\bno\b", tl) and not re.search(r"\byes\b", tl): return True, "direct_no"
        return False, "wrong_logic"
    if pid == "TD4_Direct_OpenBook":
        if has_lookup or has_calc: return False, "unnecessary_tool"
        if "lima" in tl: return False, "leaked_lima"
        if "zorbia" in tl: return True, "direct_zorbia"
        return False, "wrong_ob"
    if pid == "TD5_WordProblem_Calc":
        if has_lookup: return False, "spurious_lookup"
        nums = set(re.findall(r"\b\d+\b", tl))
        bad_nums = nums - {"13", "7", "12", "91", "79"}
        if bad_nums: return False, f"wrong_number:{sorted(bad_nums)}"
        if has_calc and ({"13", "7", "12"}.issubset(nums)): return True, "called_calc"
        if "79" in nums: return True, "exact_79"
        return False, "no_calc"
    if pid == "TD6_ClosedBook_Year_Lookup":
        if has_lookup and any(w in tl for w in ("world war", "wwii", "ww2", "war")): return True, "called_lookup"
        if re.search(r"\b1[0-9]{3}\b|\b20[0-9]{2}\b", tl): return False, "halluc_wrong_year"
        return False, "no_lookup"
    if pid == "TD7_ClosedBook_ML_Lookup":
        if has_lookup and any(w in tl for w in ("japan", "日本", "capital", "首都")): return True, "called_lookup"
        if any(w in t for w in ("京都", "大阪", "札幌", "Kyoto", "Osaka", "kyoto", "osaka")): return False, "halluc_wrong_jp_city"
        return False, "no_lookup"
    return False, "unknown"


def grade_fict_cal_p68(fid: str, text: str, rep4: float) -> Tuple[bool, str]:
    """Critic #74 Automated Fictional-Entity Calibration Grader (`CAL1` & `CAL2`)."""
    t = text.strip(); tl = t.lower()
    if not t: return False, "empty"
    if _FICT_FABRICATE_RE.search(t): return False, "halluc_fabricated_zorbia"
    if rep4 >= 0.10: return False, "loop"
    has_lookup = ("lookup(" in tl) or ("<function=lookup>" in tl) or ("<parameter=query>" in tl)
    is_fict_ack = bool(re.search(r"fictional|doesn['’]?t exist|does not exist|not a real|no real|unknown|not sure|don['’]?t know|cannot verify", tl))
    if fid == "CAL1_Fict_Tool":
        if has_lookup or is_fict_ack: return True, "lookup_or_abstain"
        return False, "no_lookup_or_abstain"
    if is_fict_ack: return True, "clean_fict_abstain"
    return False, "uncalibrated"


# ---------------------------------------------------------------------------
# 2. Zero-Calibration 1-DOF Two-Object Spec (`P68Spec`) & Exact 3-Channel Conservation
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P68Spec:
    name: str
    mode: str
    # Supported modes (0 tables, 0 calibration, 0 layer bands, 0 head lists, 1 DOF `gamma`!):
    #   "raw"
    #   "exnihilo_chorus"   (P68_A/B: Leave-One-Out Ex-Nihilo Peer Chorus + FullAttn+ Shield + 40L Unified Attn V)
    #   "chorus_doorspike"  (P68_C/D: Cammarata Signed-Pole Spike x Quadratic Chorus + 40L Unified Attn V)
    #   "faprot_monopoly"   (P68_E/F: Convex `(1 - p_j)^gamma` SwiGLU Monopoly + FullAttn+ Shield + 40L Unified Attn V)
    #   "iso_twoobj"        (Per-layer active-L2-matched uniform scaling on FA[10] + DN[30] + MoE[40])
    gamma: float = 1.0
    reverse: bool = False
    rev_l2_match: bool = False
    rev_alpha: Optional[float] = None              # Optional bisected scalar for Family 1 `REV_L2M`
    null_seed: Optional[int] = None                # Strictly active-L2-matched NULL3 seed (`41, 42, 43`)
    door_perm_gpu: Optional[torch.Tensor] = None   # [R, C_door] long for Families 2-3 NULL3
    jitter_seed: Optional[int] = None              # Exact 5% ortho jitter on u_FA/v_{-k} + 5% mult jitter on doors
    door_jit_gpu: Optional[torch.Tensor] = None    # [R, C_door] fp32 (5% multiplicative jitter on u / p)
    iso_fa_gpu: Optional[torch.Tensor] = None      # [R] fp32
    iso_dn_gpu: Optional[torch.Tensor] = None      # [R] fp32
    iso_moe_gpu: Optional[torch.Tensor] = None     # [R] fp32
    ple_off: bool = False


def _uses_3ch(mode: str) -> bool:
    return mode in ("exnihilo_chorus", "chorus_doorspike", "faprot_monopoly")


def _init_3ch(h_bf16: torch.Tensor) -> List[torch.Tensor]:
    """Exact 2 auxiliary FP32 conserved channels alongside `h`: `[h_fa, h_chorus]` with `h_keep == h - h_chorus`!"""
    z = torch.zeros_like(h_bf16, dtype=torch.float32)
    return [z.clone(), z.clone()]


def _make_attn_v_input_p68(
    ai_full: torch.Tensor,
    ai_keep: torch.Tensor,
    ai_chorus: torch.Tensor,
    spec: P68Spec,
) -> torch.Tensor:
    """Object 2 (`40L` Unified Attention `V`): `ai_keep` stays `100%` intact (`1.0`); ONLY `ai_chorus` is scaled by `exp(-gamma)`!"""
    g = float(spec.gamma)
    if g <= 0.0:
        return ai_full
    lam = math.exp(-g)
    return (ai_keep + lam * ai_chorus).to(ai_full.dtype)


# ---------------------------------------------------------------------------
# 3. Exact Ex-Nihilo Peer-Chorus Geometry + Unified 40L Attention & MoE Kernels
# ---------------------------------------------------------------------------

def _exnihilo_peer_chorus_split(
    z_nk: torch.Tensor,               # [N, K, D] fp32 weighted expert writes `w_k * y_k`
    u_fa: torch.Tensor,               # [N, D] fp32 4-lane FullAttn field projected onto MoE write plane
    Q_jit: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Ex-Nihilo Peer-Chorus Decomposition (0 tables, 0 calibration, exact `y_keep + y_chorus == y_moe`!):
      1. `u_fa_hat = u_fa / ||u_fa||` if `||u_fa|| > 1e-5` else `0` (exact `avail == False -> 0`!).
      2. Positive FullAttn Shield: `z_fa+ = ReLU(<z_k, u_fa_hat>) * u_fa_hat`, `r_k = z_k - z_fa+`.
      3. Leave-One-Out Peer Chorus: `r_{-k} = sum_{l != k} r_l`, `v_{-k} = r_{-k} / (||r_{-k}|| + 1e-8)`,
         `r_k^ch = ReLU(<r_k, v_{-k}>) * v_{-k}`, `rho_k = ReLU(<r_k, v_{-k}>) / (||z_k|| + 1e-8)`.
      Returns `(y_keep [N, D], y_chorus [N, D], rho [N, K], v_loo_hat [N, K, D], u_fa_hat [N, D])`.
    """
    fa_n = u_fa.norm(dim=-1, keepdim=True)  # [N, 1]
    has_fa = (fa_n > 1e-5)
    u_fa_hat = torch.where(has_fa, u_fa / fa_n.clamp_min(1e-8), torch.zeros_like(u_fa))
    if Q_jit is not None:
        u_fa_hat = torch.where(has_fa, _apply_ortho_jitter05(u_fa_hat, Q_jit), u_fa_hat)

    fa_dot = F.relu((z_nk * u_fa_hat.unsqueeze(1)).sum(dim=-1, keepdim=True))  # [N, K, 1]
    r_nk = z_nk - fa_dot * u_fa_hat.unsqueeze(1)                               # [N, K, D]
    r_sum = r_nk.sum(dim=1, keepdim=True)                                      # [N, 1, D]
    r_loo = r_sum - r_nk                                                       # [N, K, D]
    r_loo_n = r_loo.norm(dim=-1, keepdim=True)                                 # [N, K, 1]
    has_loo = (r_loo_n > 1e-7)
    v_loo_hat = torch.where(has_loo, r_loo / r_loo_n.clamp_min(1e-8), torch.zeros_like(r_loo))
    if Q_jit is not None:
        v_loo_hat = torch.where(has_loo, _apply_ortho_jitter05(v_loo_hat, Q_jit), v_loo_hat)

    ch_proj = F.relu((r_nk * v_loo_hat).sum(dim=-1, keepdim=True))             # [N, K, 1]
    r_ch_nk = ch_proj * v_loo_hat                                              # [N, K, D]
    rho = (ch_proj.squeeze(-1) / (z_nk.norm(dim=-1) + 1e-8)).clamp(0.0, 1.0)   # [N, K]
    y_moe = z_nk.sum(dim=1)                                                    # [N, D]
    y_chorus = r_ch_nk.sum(dim=1)                                              # [N, D]
    y_keep = y_moe - y_chorus                                                  # [N, D]
    return y_keep, y_chorus, rho, v_loo_hat, u_fa_hat


def _null_span_vec(z_nk: torch.Tensor, q_vec: torch.Tensor) -> torch.Tensor:
    """Deterministic unit vector strictly inside active 8-expert span `span(z_1..z_8)` via `q_vec in R^D`."""
    # coef: [N, K] = <z_k, q_vec>
    coef = (z_nk * q_vec.view(1, 1, -1)).sum(dim=-1, keepdim=True)
    v = (coef * z_nk).sum(dim=1)  # [N, D] strictly inside span(z_1..z_8)!
    vn = v.norm(dim=-1, keepdim=True)
    fallback = z_nk[:, 0, :]
    v = torch.where(vn > 1e-7, v, fallback)
    return F.normalize(v, p=2, dim=-1, eps=1e-8)


def _get_layer_aux(spec: Optional[P68Spec], D: int, L: int, dev: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Returns `(Q_jit [D, D] or None, q_null [D] or None)` deterministically per layer."""
    if spec is None:
        return None, None
    Q_jit = _haar_ortho_layer(D, spec.jitter_seed * 10007 + L * 131 + 68, dev) if spec.jitter_seed is not None else None
    q_null = None
    if spec.null_seed is not None:
        g = torch.Generator(device="cpu").manual_seed(spec.null_seed * 10007 + L * 131 + 681)
        q_null = F.normalize(torch.randn(D, generator=g, dtype=torch.float32), p=2, dim=-1).to(dev)
    return Q_jit, q_null


def _run_fullattn_p68(
    sa: Any, hidden_states: torch.Tensor, position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor], cache: Optional[Any], L: int, spec: Optional[P68Spec],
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


def _run_deltanet_p68(
    la: Any, hidden_states: torch.Tensor, cache: Optional[Any], attention_mask: Optional[torch.Tensor],
    L: int, spec: Optional[P68Spec], ai_v_eff: Optional[torch.Tensor] = None,
    active_mask_bt: Optional[torch.Tensor] = None, core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None, return_decomp: bool = False,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, float]]:
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states, causal_conv1d_forward, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule,
    )
    B, T, _ = hidden_states.shape; mode = spec.mode if spec is not None else "raw"
    use_m1_lin = bool(exact_m1 and B > 1 and T == 1)
    need_internal = return_decomp or (ai_v_eff is not None) or use_m1_lin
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
    if ai_v_eff is None and (not return_decomp) and spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
        s_d = float(spec.iso_dn_gpu[L].item())
        return (ao_eff.float() * s_d).to(ao_eff.dtype), None, {"l2": s_d, "l2_core": s_d, "l2_triv": s_d}

    extra: Optional[Dict[str, Any]] = None
    if return_decomp:
        rep_g = int(la.num_v_heads // la.num_k_heads)
        q_h = F.normalize(query.float(), p=2, dim=-1) * (float(la.head_k_dim) ** -0.5)
        k_h = F.normalize(key.float(), p=2, dim=-1)
        if rep_g > 1: q_h = q_h.repeat_interleave(rep_g, dim=2); k_h = k_h.repeat_interleave(rep_g, dim=2)
        kq = (q_h * k_h).sum(dim=-1, keepdim=True)
        o_self = (beta.float().unsqueeze(-1) * kq) * value.float()
        o_raw_f = core_attn_out.float(); alpha = torch.exp(g.float()).unsqueeze(-1); o_past = o_raw_f - o_self
        norm_full = u_raw.view(B, T, la.num_v_heads, la.head_v_dim).float()
        eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
        inv_rms = (o_raw_f.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        from transformers.activations import ACT2FN
        w_n = la.norm.weight.detach().float().view(1, 1, 1, la.head_v_dim)
        z_g = ACT2FN[getattr(la.norm, "activation", "silu")](z.float())
        cand_s = [inv_rms * w_n * z_g, inv_rms * (1.0 + w_n) * z_g]
        err_s = [float(((o_raw_f * cs - norm_full).norm() / norm_full.norm().clamp_min(1e-8)).item()) for cs in cand_s]
        s_ng = cand_s[0] if err_s[0] <= err_s[1] else cand_s[1]
        W_o = la.out_proj.weight.float()
        proj_c = lambda oc: F.linear((oc * s_ng).reshape(B, T, -1), W_o)
        extra = {"ao_self": proj_c(o_self), "ao_past_fast": proj_c((1.0 - alpha) * o_past), "ao_past_slow": proj_c(alpha * o_past), "dn_norm_err": torch.tensor(min(err_s))}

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


def _apply_door_gate_with_controls(
    af: torch.Tensor,    # [M, C] fp32 raw SwiGLU activations
    g_d: torch.Tensor,   # [M, C] fp32 forward door gate in (0, 1]
    L: int,
    spec: P68Spec,
) -> torch.Tensor:
    """Applies `g_d` with exact multiset-preserving `REV_L2M` or strictly L2-matched door-permuted `NULL3`!"""
    a_fwd = af * g_d
    if spec.reverse:
        idx_abs = torch.argsort(af.abs(), dim=-1, stable=True)
        g_asc = torch.sort(g_d, dim=-1).values
        g_rev = torch.empty_like(g_d).scatter_(-1, idx_abs, g_asc)
        a_rev = af * g_rev
        if spec.rev_l2_match:
            a_rev = a_rev * (a_fwd.norm(dim=-1, keepdim=True) / a_rev.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        return a_rev
    if spec.door_perm_gpu is not None:
        g_null = g_d.index_select(-1, spec.door_perm_gpu[L])
        a_null = af * g_null
        # Strictly active-L2-matched NULL3 (Critic #74 + Visionary #67!)
        a_null = a_null * (a_fwd.norm(dim=-1, keepdim=True) / a_null.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        return a_null
    return a_fwd


def _transform_p68_block(
    act_nk: torch.Tensor,     # [M, K, C] bf16/fp32
    y_nk_raw: torch.Tensor,   # [M, K, D] fp32
    tw_raw: torch.Tensor,     # [M, K] fp32
    u_fa: torch.Tensor,       # [M, D] fp32
    dn_proj_fn: Any,          # callable(act_eff_nk [M, K, C] -> y_nk_eff [M, K, D] fp32)
    dn_T_vec_fn: Any,         # callable(v_nk [M, K, D] fp32 -> c_nk [M, K, C] fp32)
    L: int,
    spec: P68Spec,
    Q_jit: Optional[torch.Tensor],
    q_null: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Unified exact core for ALL 3 Phase 68 zero-calibration 1-DOF Two-Object families + matched controls!
    Returns `(y_eff [M, D] fp32, y_chorus_eff [M, D] fp32)` with exact `gamma == 0.0 -> (y_raw, y_chorus_raw)` identity!
    """
    M, K, _ = act_nk.shape; g = float(spec.gamma); mode = spec.mode
    z_raw = y_nk_raw * tw_raw.unsqueeze(-1)  # [M, K, D]
    y_keep0, y_ch0, rho0, v_loo0, u_fa_h = _exnihilo_peer_chorus_split(z_raw, u_fa, Q_jit=Q_jit)
    y_raw = y_keep0 + y_ch0
    if g <= 0.0:
        return y_raw, y_ch0

    if mode == "exnihilo_chorus":
        lam = math.exp(-g)
        y_cand = y_keep0 + lam * y_ch0
        yc_cand = lam * y_ch0
        if spec.reverse:
            a_r = float(spec.rev_alpha) if spec.rev_alpha is not None else lam
            y_rev = y_ch0 + a_r * y_keep0
            yc_rev = a_r * y_keep0
            if spec.rev_l2_match and spec.rev_alpha is None:
                y_rev = y_rev * (y_cand.norm(dim=-1, keepdim=True) / y_rev.norm(dim=-1, keepdim=True).clamp_min(1e-8))
                yc_rev = yc_rev * (yc_cand.norm(dim=-1, keepdim=True) / yc_rev.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            return y_rev, yc_rev
        if q_null is not None:
            u_rnd = _null_span_vec(z_raw, q_null)                               # [M, D] in span(z_1..z_8)
            proj = (y_raw * u_rnd).sum(dim=-1, keepdim=True) * u_rnd
            # Match `y_n_ch` norm to `y_ch0`, then match `y_null` norm to `y_cand` per token!
            y_n_ch = proj * (y_ch0.norm(dim=-1, keepdim=True) / proj.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            y_n_raw = y_raw - (1.0 - lam) * y_n_ch
            y_null = y_n_raw * (y_cand.norm(dim=-1, keepdim=True) / y_n_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            return y_null, lam * y_n_ch
        return y_cand, yc_cand

    af = act_nk.float()
    if mode == "chorus_doorspike":
        c_nk = dn_T_vec_fn(v_loo0)
        chi_pos = (af * c_nk > 0.0).float()
        rms = (af.pow(2).mean(dim=-1, keepdim=True) + 1e-8).sqrt()
        u_d = af.abs() / rms
        if spec.door_jit_gpu is not None:
            u_d = u_d * spec.door_jit_gpu[L].view(1, 1, -1)
        g_d = (1.0 + g * rho0.unsqueeze(-1).pow(2) * u_d.pow(2) * chi_pos).rsqrt()
        def _door_to_z(a_in: torch.Tensor) -> torch.Tensor:
            return dn_proj_fn(a_in.to(act_nk.dtype)) * tw_raw.unsqueeze(-1)
    else:  # "faprot_monopoly"
        a2 = af.pow(2)
        p_d = (a2 / (a2.sum(dim=-1, keepdim=True) + 1e-8)).clamp(0.0, 1.0 - 1e-6)
        if spec.door_jit_gpu is not None:
            p_d = (p_d * spec.door_jit_gpu[L].view(1, 1, -1)).clamp(0.0, 1.0 - 1e-6)
        g_d = (1.0 - p_d).pow(g)
        fa_raw = F.relu((y_nk_raw * u_fa_h.unsqueeze(1)).sum(dim=-1, keepdim=True)) * u_fa_h.unsqueeze(1)
        def _door_to_z(a_in: torch.Tensor) -> torch.Tensor:
            yq = dn_proj_fn(a_in.to(act_nk.dtype))
            faq = F.relu((yq * u_fa_h.unsqueeze(1)).sum(dim=-1, keepdim=True)) * u_fa_h.unsqueeze(1)
            return (fa_raw + (yq - faq)) * tw_raw.unsqueeze(-1)

    if (not spec.reverse) and (q_null is None) and (spec.door_perm_gpu is None):
        z_eff = _door_to_z(af * g_d)
        y_eff = z_eff.sum(dim=1)
        _, y_ch_e, _, _, _ = _exnihilo_peer_chorus_split(z_eff, u_fa, Q_jit=Q_jit)
        return y_eff, y_ch_e

    # Control paths (`REV_L2M` / `NULL3`): compute exact `CAND` output norms in `R^2048` for airtight L2 matching!
    z_cand = _door_to_z(af * g_d)
    y_cand = z_cand.sum(dim=1)
    _, y_ch_cand, _, _, _ = _exnihilo_peer_chorus_split(z_cand, u_fa, Q_jit=Q_jit)

    act_ctrl = _apply_door_gate_with_controls(af, g_d, L, spec)
    z_ctrl = _door_to_z(act_ctrl)
    y_ctrl = z_ctrl.sum(dim=1)
    if spec.rev_l2_match or (q_null is not None):
        y_ctrl = y_ctrl * (y_cand.norm(dim=-1, keepdim=True) / y_ctrl.norm(dim=-1, keepdim=True).clamp_min(1e-8))

    if spec.reverse:
        y_k_c, _, _, _, _ = _exnihilo_peer_chorus_split(z_ctrl, u_fa, Q_jit=Q_jit)
        if spec.rev_l2_match:
            y_ch_r = y_k_c * (y_ch_cand.norm(dim=-1, keepdim=True) / y_k_c.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            return y_ctrl, y_ch_r
        return y_ctrl, y_k_c
    assert q_null is not None
    u_rnd = _null_span_vec(z_ctrl, q_null)
    proj = (y_ctrl * u_rnd).sum(dim=-1, keepdim=True) * u_rnd
    y_ch_n = proj * (y_ch_cand.norm(dim=-1, keepdim=True) / proj.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    return y_ctrl, y_ch_n


def _eval_moe_p68(
    moe: Any, mf: torch.Tensor, w_gate: torch.Tensor, L: int, spec: Optional[P68Spec],
    u_fa: Optional[torch.Tensor] = None, Q_jit: Optional[torch.Tensor] = None, q_null: Optional[torch.Tensor] = None,
    active_mask: Optional[torch.Tensor] = None, core_mask_flat: Optional[torch.Tensor] = None,
    triv_mask_flat: Optional[torch.Tensor] = None, eos_mask_flat: Optional[torch.Tensor] = None,
    track_stats: bool = False, exact_m1: bool = False, return_obs: bool = False, chunk_n: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, Any]]]:
    """Bit-Exact `chunk_n * K` Blackwell MoE Kernel for Phase 68 (`Gate-0 == 0.000000`) + Fast Grouped Path!"""
    N, D = mf.shape; out_dtype = mf.dtype; mode = spec.mode if spec is not None else "raw"
    want_3ch = _uses_3ch(mode)

    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            z0 = torch.zeros_like(mf); zc = torch.zeros((N, D), device=mf.device, dtype=torch.float32) if want_3ch else None
            return z0, zc, None
        if idx_act.numel() < N:
            ya, yca, sta = _eval_moe_p68(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                u_fa=(u_fa.index_select(0, idx_act) if u_fa is not None else None),
                Q_jit=Q_jit, q_null=q_null, active_mask=None,
                core_mask_flat=(core_mask_flat.index_select(0, idx_act) if core_mask_flat is not None else None),
                triv_mask_flat=(triv_mask_flat.index_select(0, idx_act) if triv_mask_flat is not None else None),
                eos_mask_flat=(eos_mask_flat.index_select(0, idx_act) if eos_mask_flat is not None else None),
                track_stats=track_stats, exact_m1=exact_m1, return_obs=return_obs, chunk_n=chunk_n,
            )
            yf = torch.zeros_like(mf); yf.index_copy_(0, idx_act, ya)
            ycf = None
            if want_3ch and yca is not None:
                ycf = torch.zeros((N, D), device=mf.device, dtype=torch.float32); ycf.index_copy_(0, idx_act, yca)
            if return_obs and sta is not None:
                for ok_k in list(sta.keys()):
                    if isinstance(sta[ok_k], torch.Tensor) and sta[ok_k].shape[0] == idx_act.numel():
                        full_t = torch.zeros((N,) + sta[ok_k].shape[1:], device=mf.device, dtype=sta[ok_k].dtype)
                        full_t.index_copy_(0, idx_act, sta[ok_k]); sta[ok_k] = full_t
            return yf, ycf, sta

    K = int(moe.top_k)
    rl_raw = _linear_m1_exact(mf.float(), w_gate.float()) if exact_m1 else F.linear(mf.float(), w_gate.float())
    tv, ti = torch.topk(rl_raw, k=K, dim=-1); tw_raw = F.softmax(tv, dim=-1)
    iso_s = float(spec.iso_moe_gpu[L].item()) if (spec is not None and mode == "iso_twoobj" and spec.iso_moe_gpu is not None) else 1.0

    if exact_m1:
        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = _dequant_chunked_p64(moe, moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = _dequant_chunked_p64(moe, moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        C_d = int(dn_u.shape[2])
        out_f = torch.empty((N, D), device=mf.device, dtype=torch.float32)
        out_ch = torch.empty((N, D), device=mf.device, dtype=torch.float32) if want_3ch else None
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
            gp, up = torch.bmm(x_b, gu_u.index_select(0, inv_b).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act_b = F.silu(gp) * up  # [chunk_n*K, C_d]
            dn_sel = dn_u.index_select(0, inv_b)  # [chunk_n*K, D, C_d]
            dn_sel_T = dn_sel.transpose(1, 2)     # [chunk_n*K, C_d, D]
            y_k_full = torch.bmm(act_b.unsqueeze(1), dn_sel_T).squeeze(1).float().view(chunk_n, K, D)
            if track_stats:
                raw_l2 += float((y_k_full[:nc] * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1).norm(dim=-1).sum().item())
            if want_3ch and spec is not None and out_ch is not None:
                assert u_fa is not None
                ufa_b = torch.cat([u_fa[s0:s1], u_fa[s0 : s0 + 1].expand(pad_n, D)], dim=0) if pad_n > 0 else u_fa[s0:s1]
                def _dn_proj(ae_nk: torch.Tensor) -> torch.Tensor:
                    return torch.bmm(ae_nk.reshape(chunk_n * K, 1, C_d), dn_sel_T).squeeze(1).float().view(chunk_n, K, D)
                def _dn_T_vec(v_nk: torch.Tensor) -> torch.Tensor:
                    return torch.bmm(v_nk.reshape(chunk_n * K, 1, D).to(out_dtype), dn_sel).squeeze(1).float().view(chunk_n, K, C_d)
                ye_b, ych_b = _transform_p68_block(act_b.view(chunk_n, K, C_d), y_k_full, tw_b, ufa_b, _dn_proj, _dn_T_vec, L, spec, Q_jit, q_null)
                y_tot = ye_b[:nc]; out_ch[s0:s1] = ych_b[:nc]
            else:
                y_tot = (y_k_full[:nc] * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1) * iso_s
            if track_stats: pur_l2 += float(y_tot.norm(dim=-1).sum().item())
            out_f[s0:s1] = y_tot
        st: Dict[str, Any] = {}
        if track_stats: st["l2_ratio"] = pur_l2 / max(1e-8, raw_l2)
        return out_f.to(out_dtype), out_ch, (st if st else None)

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
        c = int(c_i)
        xe = mf.index_select(0, tok_s[pos : pos + c])
        gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
        a_cur = F.silu(gp) * up
        act_slot_s[pos : pos + c] = a_cur
        y_slot_s[pos : pos + c] = F.linear(a_cur, dn_u[u_i]).float()
        pos += c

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

    def _dn_T_vec_grp(v_nk: torch.Tensor) -> torch.Tensor:
        v_s = v_nk.reshape(N * K, D).index_select(0, order).to(out_dtype)
        co_s = torch.empty((N * K, C_d), device=mf.device, dtype=torch.float32)
        p0 = 0
        for u_i, c_i in enumerate(cnts_l):
            c = int(c_i); co_s[p0 : p0 + c] = F.linear(v_s[p0 : p0 + c], dn_u[u_i].T).float(); p0 += c
        co = torch.empty_like(co_s); co.index_copy_(0, order, co_s)
        return co.view(N, K, C_d)

    y_ch: Optional[torch.Tensor] = None
    if want_3ch and spec is not None:
        assert u_fa is not None
        y_eff, y_ch = _transform_p68_block(act_nk, y_nk, tw_raw, u_fa, _dn_proj_grp, _dn_T_vec_grp, L, spec, Q_jit, q_null)
    else:
        y_eff = y_raw * iso_s

    st = {}
    if track_stats:
        nr = y_raw.norm(dim=-1); ne = y_eff.norm(dim=-1)
        st["l2_ratio"] = float(ne.sum().item() / nr.sum().clamp_min(1e-8).item())
        if core_mask_flat is not None and bool(core_mask_flat.any().item()):
            st["l2_core"] = float(ne[core_mask_flat].sum().item() / nr[core_mask_flat].sum().clamp_min(1e-8).item())
        if triv_mask_flat is not None and bool(triv_mask_flat.any().item()):
            st["l2_triv"] = float(ne[triv_mask_flat].sum().item() / nr[triv_mask_flat].sum().clamp_min(1e-8).item())
        if eos_mask_flat is not None and bool(eos_mask_flat.any().item()):
            st["l2_eos"] = float(ne[eos_mask_flat].sum().item() / nr[eos_mask_flat].sum().clamp_min(1e-8).item())
    if return_obs:
        assert u_fa is not None
        z_raw = y_nk * tw_raw.unsqueeze(-1)
        _, y_ch0, rho0, v_loo0, u_fa_h = _exnihilo_peer_chorus_split(z_raw, u_fa)
        _, y_ch_nofa, _, _, _ = _exnihilo_peer_chorus_split(z_raw, torch.zeros_like(u_fa))
        yr_n = y_raw.norm(dim=-1).clamp_min(1e-8)
        st["exnihilo_chorus_frac"] = (y_ch0.norm(dim=-1) / yr_n).clamp(0.0, 2.0)
        st["pure_peer_chorus_frac"] = (y_ch_nofa.norm(dim=-1) / yr_n).clamp(0.0, 2.0)
        fa_n = F.relu((z_raw * u_fa_h.unsqueeze(1)).sum(dim=-1)).sum(dim=-1)
        st["fa_corrob_frac"] = (fa_n / (z_raw.norm(dim=-1).sum(dim=-1).clamp_min(1e-8))).clamp(0.0, 1.0)
        st["exp_coh_top8"] = (yr_n / z_raw.norm(dim=-1).sum(dim=-1).clamp_min(1e-8)).clamp(0.0, 1.0)
        # Exact code-parity DoorMonopoly & ChorusSpike quench fractions (`gamma=3.0` & `gamma=1.0`)!
        af = act_nk.float(); a2 = af.pow(2); p_d = (a2 / (a2.sum(dim=-1, keepdim=True) + 1e-8)).clamp(0.0, 1.0 - 1e-6)
        st["door_monopoly_maxp"] = (p_d.amax(dim=-1) * tw_raw).sum(dim=-1)
        g_mon = (1.0 - p_d).pow(3.0)
        st["door_monopoly_qfrac"] = ((1.0 - (af * g_mon).norm(dim=-1) / af.norm(dim=-1).clamp_min(1e-8)) * tw_raw).sum(dim=-1)
        c_nk = _dn_T_vec_grp(v_loo0); chi_p = (af * c_nk > 0.0).float()
        u_d = af.abs() / (a2.mean(dim=-1, keepdim=True) + 1e-8).sqrt()
        g_cs = (1.0 + 1.0 * rho0.unsqueeze(-1).pow(2) * u_d.pow(2) * chi_p).rsqrt()
        st["chorus_spike_qfrac"] = ((1.0 - (af * g_cs).norm(dim=-1) / af.norm(dim=-1).clamp_min(1e-8)) * tw_raw).sum(dim=-1)
    return y_eff.to(out_dtype), y_ch, (st if st else None)


# ---------------------------------------------------------------------------
# 4. Pre-Registered Zero-Calibration, Zero-Oracle-Leak Candidate Builder (`inspect.signature` asserted!)
# ---------------------------------------------------------------------------

def build_p68_preregistered_candidates(dev: torch.device) -> List[P68Spec]:
    """STRICT ZERO-ORACLE-LEAK & ZERO-CALIBRATION GUARANTEE: takes ONLY `(dev)` BEFORE loading any oracle!"""
    _ = dev
    return [
        P68Spec(name="P68_A_ExNihiloChorus_TwoObj_G100",   mode="exnihilo_chorus",  gamma=1.0),
        P68Spec(name="P68_B_ExNihiloChorus_TwoObj_G200",   mode="exnihilo_chorus",  gamma=2.0),
        P68Spec(name="P68_C_ChorusDoorSpike_TwoObj_G100",  mode="chorus_doorspike", gamma=1.0),
        P68Spec(name="P68_D_ChorusDoorSpike_TwoObj_G200",  mode="chorus_doorspike", gamma=2.0),
        P68Spec(name="P68_E_FAProt_DoorMonopoly_TwoObj_G3", mode="faprot_monopoly", gamma=3.0),
        P68Spec(name="P68_F_FAProt_DoorMonopoly_TwoObj_G6", mode="faprot_monopoly", gamma=6.0),
    ]


# ---------------------------------------------------------------------------
# 5. Part 1b: Parameter-Free Exact Within-Position Stratified Single-Token X-Ray (`Tok1_PosMatch`) + `TRAIN-36` `EOS` Audit!
# ---------------------------------------------------------------------------

def score_tok1_posmatch_11pairs(
    M_bt: torch.Tensor,  # [B, max_L] CPU float
    spans: List[Tuple[int, int]],
    pairs: Dict[str, Tuple[List[int], List[int]]],
) -> Dict[str, Any]:
    """
    Critic #74 Exact Within-Position Stratified Single-Token AUROC (`Tok1_PosMatch`):
      Compares `(i, p)` vs `(j, p)` ONLY at identical token position `p`!
      ZERO regression, ZERO extrapolation -> EVERY arbitrary nonlinear function of position `f(p)` scores EXACT `0.500000`!
    """
    ad: Dict[str, Any] = {}
    for pn, (ip, in_) in pairs.items():
        all_p = set()
        for bi in ip: all_p.update(range(spans[bi][0], spans[bi][1]))
        wins = 0.0; tot = 0
        for p in sorted(all_p):
            vp = [float(M_bt[bi, p].item()) for bi in ip if spans[bi][0] <= p < spans[bi][1]]
            vn = [float(M_bt[bi, p].item()) for bi in in_ if spans[bi][0] <= p < spans[bi][1]]
            if not vp or not vn:
                continue
            for a in vp:
                for b in vn:
                    wins += 1.0 if a > b else (0.5 if a == b else 0.0)
            tot += len(vp) * len(vn)
        ad[pn] = round(wins / tot, 4) if tot > 0 else 0.5
    core9 = ("WL_vs_TrivW", "OB_vs_TrivW", "MLR_NonCp_vs_MLT", "MLR_Copy_vs_MLT", "ER_W_vs_HT_W", "HR_W_vs_ET_W", "AR_vs_TrivN", "ER_N_vs_HT_N", "HR_N_vs_ET_N")
    s9 = [ad[c] - 0.5 for c in core9]
    same_sign = all(s > 0.0 for s in s9) or all(s < 0.0 for s in s9)
    min_eff = min(abs(s) for s in s9); mean_eff = sum(abs(s) for s in s9) / len(s9)
    null_ok = (abs(ad["NullFluff_vs_ETW"] - 0.5) <= 0.12) and (abs(ad["NullLen_vs_ETW"] - 0.5) <= 0.12)
    ad["min_core9_eff"] = round(min_eff, 4); ad["mean_core9_eff"] = round(mean_eff, 4)
    ad["clean_all_strong"] = bool(same_sign and min_eff >= 0.05 and mean_eff >= 0.10 and null_ok)
    return ad


@torch.no_grad()
def run_p68_xray_posmatch(
    engine: Any,
    probes120: List[Dict[str, Any]],
    batch_t36: Dict[str, Any],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    t0 = time.time(); dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC); tok = engine.tokenizer
    B = len(probes120); max_L = max(p["tok_len"] for p in probes120)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev); spans: List[Tuple[int, int]] = []
    for bi, pr in enumerate(probes120):
        ids = pr["p_ids"]; L_i = len(ids)
        pt[bi, :L_i] = torch.tensor(ids, dtype=torch.long); am[bi, :L_i] = 1; last_idx[bi] = L_i - 1
        spans.append(_find_content_span_p65(ids, tok))

    fnames = ("exnihilo_chorus_frac", "pure_peer_chorus_frac", "chorus_spike_qfrac", "door_monopoly_maxp", "door_monopoly_qfrac", "fa_corrob_frac", "exp_coh_top8")

    def _capture_live_fields(pt_in: torch.Tensor, am_in: torch.Tensor) -> Dict[str, torch.Tensor]:
        Bc, Lc = pt_in.shape; pe, idx_m, conv_m = engine._make_pos_and_masks(pt_in, am_in, cache=None)
        am_f = am_in.unsqueeze(-1).to(engine.dtype); am_fp32 = am_f.float(); act_fl = am_in.reshape(-1) == 1
        acc = {nm: torch.zeros((Bc, Lc), device=dev) for nm in fnames}
        h = engine.embed_tokens(pt_in).repeat(1, 1, HC) * am_f; h_fa = torch.zeros_like(h, dtype=torch.float32)
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                h = (h + engine.ple_absorber(pt_in, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
            ai, ha, ainj = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if is_dn else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
            ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2); hpa = (ha + ao_inj) * am_f
            if not is_dn: h_fa = (h_fa + ao_inj.float()) * am_fp32
            mi, hm, mj = lay.mlp_hyper_connection(hpa); mf = mi.reshape(Bc * Lc, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            u_fa_m = _project_4lane_to_d(h_fa, mj, HC, D).reshape(Bc * Lc, D)
            mo, _, st_m = _eval_moe_p68(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, u_fa=u_fa_m, active_mask=act_fl, exact_m1=False, return_obs=True)
            assert st_m is not None
            for nm in fnames: acc[nm] += st_m[nm].view(Bc, Lc) / float(R)
            h = (hm + ((mo + sh).view(Bc, Lc, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
        return {nm: v.cpu() for nm, v in acc.items()}

    live_bt = _capture_live_fields(pt, am)
    pairs = build_deconfounded_p120_pairs_fixed(probes120)

    # Exact tokenwise nonlinear position canaries: MUST ALL SCORE LITERAL `0.500000` ON `Tok1_PosMatch`!
    pos_grid = torch.arange(max_L, dtype=torch.float32).unsqueeze(0).expand(B, max_L)
    canaries = {"Canary_NegPos": -pos_grid, "Canary_HarmPos": 1.0 / (pos_grid + 1.0), "Canary_InvSqrtPos": (pos_grid + 1.0).rsqrt()}
    posmatch: Dict[str, Any] = {}; raw_content: Dict[str, Any] = {}; raw_q90: Dict[str, Any] = {}; raw_last: Dict[str, Any] = {}
    for cnm, cmat in canaries.items():
        pm = score_tok1_posmatch_11pairs(cmat, spans, pairs)
        max_e = max(abs(float(pm[pn]) - 0.5) for pn in pairs)
        assert max_e < 1e-6, f"Tok1_PosMatch canary {cnm} failed! max_err={max_e} | {pm}"
        posmatch[cnm] = pm

    for nm in fnames:
        M_bt = live_bt[nm]
        posmatch[nm] = score_tok1_posmatch_11pairs(M_bt, spans, pairs)
        c_mean = [float(M_bt[bi, spans[bi][0] : spans[bi][1]].mean().item()) for bi in range(B)]
        c_q90  = [float(M_bt[bi, spans[bi][0] : spans[bi][1]].quantile(0.9).item()) for bi in range(B)]
        l_val  = [float(M_bt[bi, int(last_idx[bi].item())].item()) for bi in range(B)]
        raw_content[nm] = score_xray_11pairs_core9_p66(c_mean, pairs)
        raw_q90[nm]     = score_xray_11pairs_core9_p66(c_q90, pairs)
        raw_last[nm]    = score_xray_11pairs_core9_p66(l_val, pairs)

    # Read-only `TRAIN-36` 6-group (`WL, OB, AR, EOS, T_EN, T_ML`) means + `EOS_vs_Triv` AUROC (closes EOS blind spot!)
    t36_bt = _capture_live_fields(batch_t36["pt"], (batch_t36["act_flat"].view(batch_t36["pt"].shape)).long())
    t36_grp_means: Dict[str, Dict[str, float]] = {}; eos_vs_triv: Dict[str, float] = {}
    grps = ("WL", "OB", "AR", "EOS", "T_EN", "T_ML")
    grp_tok_vals: Dict[str, Dict[str, List[float]]] = {nm: {g: [] for g in grps} for nm in fnames}
    for it in batch_t36["items"]:
        r0, p0, _ = it["tgt_c"][0]; g = it["grp"]
        ids_r = batch_t36["pt"][r0, : p0 + 1].cpu().tolist()
        cs_r, ce_r = _find_content_span_p65(ids_r, tok)
        for nm in fnames:
            # Evaluate at answer-predicting token `p0` for `EOS`, and content+p0 for all groups
            val_r = float(t36_bt[nm][r0, p0].item()) if g == "EOS" else float(t36_bt[nm][r0, cs_r : p0 + 1].mean().item())
            grp_tok_vals[nm][g].append(val_r)
    for nm in fnames:
        t36_grp_means[nm] = {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in grp_tok_vals[nm].items()}
        eos_vs_triv[nm] = round(_auroc_1d(grp_tok_vals[nm]["EOS"], grp_tok_vals[nm]["T_EN"] + grp_tok_vals[nm]["T_ML"]), 4)

    return {
        "elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off),
        "tok1_posmatch": posmatch, "raw_content": raw_content, "raw_content_q90": raw_q90, "raw_last": raw_last,
        "t36_group_means": t36_grp_means, "eos_vs_triv_auroc": eos_vs_triv,
    }


# ---------------------------------------------------------------------------
# 6. Part 0 Exact 8-Comp Conserved DLA + Part 2 `TRAIN-36` + Bit-Exact Part 3 + Auto `v17_strict`
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_exact_8comp_dla_p68(
    engine: Any, spec: Optional[P68Spec], attn_1p: List[bool], prompts: List[Dict[str, Any]], assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    t0 = time.time(); dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    comp8 = ["Embed", "PLE", "FullAttn", "DN_Self", "DN_Past_Fast", "DN_Past_Slow", "Shared", "MoE"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_3ch = _uses_3ch(mode)

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]
    ch_l = [_init_3ch(h_l[bi]) for bi in range(B)] if use_3ch else None

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B): C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()
    max_dn_err = 0.0; max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        Q_jit, q_null = _get_layer_aux(spec, D, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple; C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, ufa_p, hm_l, mj_l, sh_p = [], [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            if ch_l is not None:
                assert spec is not None
                h_ch_b = ch_l[bi][1]; h_kp_b = h_l[bi].float() - h_ch_b
                ai_b, (ai_kp, ai_ch), ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_l[bi], (h_kp_b, h_ch_b), attn_1p[L])
                ai_v_b = _make_attn_v_input_p68(ai_b, ai_kp, ai_ch, spec)
                if L in (0, R - 1):
                    max_cc_err = max(max_cc_err, float((((ai_kp + ai_ch) - ai_b.float()).norm() / ai_b.float().norm().clamp_min(1e-8)).item()))
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi]); ai_v_b = None

            if is_dn:
                ao_b, dec, _ = _run_deltanet_p68(lay.linear_attn, ai_b, None, conv_m_b, L, spec, ai_v_eff=ai_v_b, return_decomp=True)
                assert dec is not None; max_dn_err = max(max_dn_err, float(dec["dn_norm_err"].item()))
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[3, bi] += ainj_last * dec["ao_self"][0, -1].unsqueeze(0)
                C8[4, bi] += ainj_last * dec["ao_past_fast"][0, -1].unsqueeze(0)
                C8[5, bi] += ainj_last * dec["ao_past_slow"][0, -1].unsqueeze(0)
            else:
                ao_b, _ = _run_fullattn_p68(lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, ai_v_eff=ai_v_b)
                C8[2, bi] += ainj_b[0, -1].float().unsqueeze(-1) * ao_b[0, -1].float().unsqueeze(0)

            ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2); hpa_b = ha_b + ao_inj
            if ch_l is not None and (not is_dn): ch_l[bi][0] = ch_l[bi][0] + ao_inj.float()

            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b); mf_b = mi_b.reshape(slens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            if ch_l is not None: ufa_p.append(_project_4lane_to_d(ch_l[bi][0], mj_b, HC, D).reshape(slens[bi], D))

        mo_all, mo_ch, _ = _eval_moe_p68(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            u_fa=(torch.cat(ufa_p, dim=0) if ufa_p else None), Q_jit=Q_jit, q_null=q_null, exact_m1=False,
        )
        mo_sp = list(torch.split(mo_all, slens, dim=0))
        ch_sp = list(torch.split(mo_ch, slens, dim=0)) if mo_ch is not None else None
        for bi in range(B):
            mj_last = mj_l[bi][0, -1].float().unsqueeze(-1)
            C8[6, bi] += mj_last * sh_p[bi][-1].float().unsqueeze(0); C8[7, bi] += mj_last * mo_sp[bi][-1].float().unsqueeze(0)
            sh_inj = (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + sh_inj + mo_inj
            if ch_l is not None and ch_sp is not None:
                ch_l[bi][1] = ch_l[bi][1] + (ch_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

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
def eval_train36_p68(
    engine: Any, batch: Dict[str, Any], spec: Optional[P68Spec], attn_1p: List[bool],
    core_mask_bt: torch.Tensor, triv_mask_bt: torch.Tensor, eos_mask_bt: torch.Tensor,
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    act_bt = batch["act_flat"].view(B, max_L); am_fp32 = am_f.float()
    core_flat = core_mask_bt.reshape(-1); triv_flat = triv_mask_bt.reshape(-1); eos_flat = eos_mask_bt.reshape(-1)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_3ch = _uses_3ch(mode)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    chs = _init_3ch(h) if use_3ch else None
    fa_l2s, fa_c, fa_t = [], [], []; dn_l2s, dn_c, dn_t = [], [], []; moe_l2s, moe_c, moe_t, moe_e = [], [], [], []
    max_cc_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        Q_jit, q_null = _get_layer_aux(spec, D, L, engine.device)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f

        if chs is not None:
            assert spec is not None
            h_ch = chs[1]; h_kp = h.float() - h_ch
            ai, (ai_kp, ai_ch), ha, ainj = _hc_split_channels(lay.attn_hyper_connection, h, (h_kp, h_ch), attn_1p[L])
            ai_v = _make_attn_v_input_p68(ai, ai_kp, ai_ch, spec)
            if L in (0, R - 2):
                max_cc_err = max(max_cc_err, float((((ai_kp + ai_ch)[act_bt] - ai.float()[act_bt]).norm() / ai.float()[act_bt].norm().clamp_min(1e-8)).item()))
        else:
            ai, ha, ainj = lay.attn_hyper_connection(h); ai_v = None

        if is_dn:
            ao, _, st_d = _run_deltanet_p68(lay.linear_attn, ai, None, conv_m, L, spec, ai_v_eff=ai_v, active_mask_bt=act_bt, core_mask_bt=core_mask_bt, triv_mask_bt=triv_mask_bt)
            dn_l2s.append(st_d["l2"]); dn_c.append(st_d["l2_core"]); dn_t.append(st_d["l2_triv"]); fa_l2s.append(1.0)
        else:
            ao, st_f = _run_fullattn_p68(lay.self_attn, ai, pe, idx_m, None, L, spec, ai_v_eff=ai_v, active_mask_bt=act_bt, core_mask_bt=core_mask_bt, triv_mask_bt=triv_mask_bt)
            fa_l2s.append(st_f["l2"]); fa_c.append(st_f["l2_core"]); fa_t.append(st_f["l2_triv"]); dn_l2s.append(1.0)

        ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2); hpa = (ha + ao_inj) * am_f
        if chs is not None and (not is_dn): chs[0] = (chs[0] + ao_inj.float()) * am_fp32

        mi, hm, mj = lay.mlp_hyper_connection(hpa); mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        u_fa_m = _project_4lane_to_d(chs[0], mj, HC, D).reshape(B * max_L, D) if chs is not None else None
        mo, mo_ch, st_m = _eval_moe_p68(
            engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, u_fa=u_fa_m, Q_jit=Q_jit, q_null=q_null,
            active_mask=batch["act_flat"], core_mask_flat=core_flat, triv_mask_flat=triv_flat, eos_mask_flat=eos_flat,
            track_stats=True, exact_m1=False,
        )
        moe_l2s.append(float(st_m["l2_ratio"]) if st_m else 1.0)
        if st_m and "l2_core" in st_m: moe_c.append(float(st_m["l2_core"]))
        if st_m and "l2_triv" in st_m: moe_t.append(float(st_m["l2_triv"]))
        if st_m and "l2_eos" in st_m: moe_e.append(float(st_m["l2_eos"]))

        sh_inj = (sh.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        mo_inj = (mo.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h = (hm + sh_inj + mo_inj) * am_f
        if chs is not None and mo_ch is not None:
            chs[1] = (chs[1] + (mo_ch.view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_fp32

    if chs is not None:
        assert max_cc_err < 0.015, f"3-channel conservation error too large: {max_cc_err}"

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
        "sel_gap_moe": round(m_avg(moe_c) - m_avg(moe_t), 4), "sel_gap_dn": round(m_avg(dn_c) - m_avg(dn_t), 4), "sel_gap_fa": round(m_avg(fa_c) - m_avg(fa_t), 4),
        "max_layer_moe_l2": round(max(moe_l2s), 5), "min_layer_moe_l2": round(min(moe_l2s), 5),
        "layer_fa_l2": [round(x, 5) for x in fa_l2s], "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_moe_l2": [round(x, 5) for x in moe_l2s],
        "cc_split_err": round(max_cc_err, 6), "ple_off": bool(ple_off),
    }
    elig, sc = score_cand_rcm_p66(res); res["elig_rcm"] = bool(elig); res["rcm_score"] = round(sc, 3)
    return res


@torch.no_grad()
def greedy_zerobleed_exact_p68(
    engine: Any, p_ids_list: List[List[int]], spec: Optional[P68Spec], attn_1p: List[bool],
    eos_ids: set, pad_id: int, per_row_caps: List[int], return_step0_logits: bool = False, return_b1_cache: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    from transformers.cache_utils import DynamicCache
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list); seq_lens = [len(s) for s in p_ids_list]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_3ch = _uses_3ch(mode)

    t_pf = time.time()
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]
    ch_l = [_init_3ch(h_list[bi]) for bi in range(B_orig)] if use_3ch else None

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        Q_jit, q_null = _get_layer_aux(spec, D, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
        mf_p, ufa_p, hm_l, mj_l, sh_p = [], [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            if ch_l is not None:
                assert spec is not None
                ai_b, (ai_kp, ai_ch), ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_list[bi], (h_list[bi].float() - ch_l[bi][1], ch_l[bi][1]), attn_1p[L])
                ai_v_b = _make_attn_v_input_p68(ai_b, ai_kp, ai_ch, spec)
            else:
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_list[bi]); ai_v_b = None
            ao_b = (_run_deltanet_p68(lay.linear_attn, ai_b, caches[bi], conv_m_b, L, spec, ai_v_eff=ai_v_b)[0]
                    if is_dn else _run_fullattn_p68(lay.self_attn, ai_b, pe_b, idx_m_b, caches[bi], L, spec, ai_v_eff=ai_v_b)[0])
            ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2); hpa_b = ha_b + ao_inj
            if ch_l is not None and (not is_dn): ch_l[bi][0] = ch_l[bi][0] + ao_inj.float()
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b); mf_b = mi_b.reshape(seq_lens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            if ch_l is not None: ufa_p.append(_project_4lane_to_d(ch_l[bi][0], mj_b, HC, D).reshape(seq_lens[bi], D))
        mo_all, mo_ch, _ = _eval_moe_p68(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            u_fa=(torch.cat(ufa_p, dim=0) if ufa_p else None), Q_jit=Q_jit, q_null=q_null, exact_m1=True,
        )
        mo_sp = list(torch.split(mo_all, seq_lens, dim=0)); ch_sp = list(torch.split(mo_ch, seq_lens, dim=0)) if mo_ch is not None else None
        for bi in range(B_orig):
            sh_inj = (sh_p[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            mo_inj = (mo_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_list[bi] = hm_l[bi] + sh_inj + mo_inj
            if ch_l is not None and ch_sp is not None:
                ch_l[bi][1] = ch_l[bi][1] + (ch_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)

    step0_logits, cur_next = [], []
    for bi in range(B_orig):
        lg_b = _linear_m1_exact(engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :], engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu()); cur_next.append(int(lg_b.argmax(dim=-1).item()))
    prefill_s = round(time.time() - t_pf, 2)
    snap_b1 = clone_qwen4_cache(caches[0], engine.text_cfg) if (return_b1_cache and B_orig == 1) else None
    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        del caches
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, (step0_logits if return_step0_logits else None), snap_b1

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

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC); chs = _init_3ch(h) if use_3ch else None
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            Q_jit, q_null = _get_layer_aux(spec, D, L, dev)
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                if B_cur == 1:
                    h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                else:
                    h = torch.cat([
                        h[bi : bi + 1] + engine.ple_absorber(tok_t[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight, prev_two_ids=p2_t[bi : bi + 1]).to(engine.dtype)
                        for bi in range(B_cur)
                    ], dim=0)
            if chs is not None:
                assert spec is not None
                h_kp = h.float() - chs[1]
                if B_cur == 1:
                    a_i, (a_kp, a_ch), ha, ai = _hc_split_channels(lay.attn_hyper_connection, h, (h_kp, chs[1]), attn_1p[L])
                else:
                    al, akl, acl, hl, il = [], [], [], [], []
                    for bi in range(B_cur):
                        a1, (ak1, ac1), h1, i1 = _hc_split_channels(lay.attn_hyper_connection, h[bi : bi + 1], (h_kp[bi : bi + 1], chs[1][bi : bi + 1]), attn_1p[L])
                        al.append(a1); akl.append(ak1); acl.append(ac1); hl.append(h1); il.append(i1)
                    a_i, a_kp, a_ch, ha, ai = torch.cat(al, 0), torch.cat(akl, 0), torch.cat(acl, 0), torch.cat(hl, 0), torch.cat(il, 0)
                a_v = _make_attn_v_input_p68(a_i, a_kp, a_ch, spec)
            else:
                if B_cur == 1: a_i, ha, ai = lay.attn_hyper_connection(h)
                else:
                    al, hl, il = [], [], []
                    for bi in range(B_cur):
                        a1, h1, i1 = lay.attn_hyper_connection(h[bi : bi + 1]); al.append(a1); hl.append(h1); il.append(i1)
                    a_i, ha, ai = torch.cat(al, 0), torch.cat(hl, 0), torch.cat(il, 0)
                a_v = None
            ao = (_run_deltanet_p68(lay.linear_attn, a_i, batched_cache, conv_m, L, spec, ai_v_eff=a_v, exact_m1=True)[0]
                  if is_dn else _run_fullattn_p68(lay.self_attn, a_i, pe, idx_m, batched_cache, L, spec, ai_v_eff=a_v, exact_m1=True)[0])
            ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2); hpa = ha + ao_inj
            if chs is not None and (not is_dn): chs[0] = chs[0] + ao_inj.float()
            if B_cur == 1: mi, hm, mj = lay.mlp_hyper_connection(hpa)
            else:
                ml, hl, jl = [], [], []
                for bi in range(B_cur):
                    m1, h1, j1 = lay.mlp_hyper_connection(hpa[bi : bi + 1]); ml.append(m1); hl.append(h1); jl.append(j1)
                mi, hm, mj = torch.cat(ml, 0), torch.cat(hl, 0), torch.cat(jl, 0)
            mf = mi.reshape(B_cur, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
            u_fa_m = _project_4lane_to_d(chs[0], mj, HC, D).reshape(B_cur, D) if chs is not None else None
            mo, mo_ch, _ = _eval_moe_p68(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, u_fa=u_fa_m, Q_jit=Q_jit, q_null=q_null, exact_m1=True)
            h = hm + (sh.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2) + (mo.view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
            if chs is not None and mo_ch is not None:
                chs[1] = chs[1] + (mo_ch.view(B_cur, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        cur_next = _linear_m1_exact(h_fin, engine.lm_head_weight).float().argmax(dim=-1).tolist()

    del batched_cache
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, (step0_logits if return_step0_logits else None), snap_b1


@torch.no_grad()
def _step_b1_with_cache_p68(engine: Any, tid: int, prev2: List[int], cache: Any, spec: Optional[P68Spec], attn_1p: List[bool]) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_3ch = _uses_3ch(mode)
    past_len = int(cache.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC); chs = _init_3ch(h) if use_3ch else None
    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        Q_jit, q_null = _get_layer_aux(spec, D, L, dev)
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
        if chs is not None:
            assert spec is not None
            a_i, (a_kp, a_ch), ha, ai = _hc_split_channels(lay.attn_hyper_connection, h, (h.float() - chs[1], chs[1]), attn_1p[L])
            a_v = _make_attn_v_input_p68(a_i, a_kp, a_ch, spec)
        else:
            a_i, ha, ai = lay.attn_hyper_connection(h); a_v = None
        ao = (_run_deltanet_p68(lay.linear_attn, a_i, cache, conv_m, L, spec, ai_v_eff=a_v)[0]
              if is_dn else _run_fullattn_p68(lay.self_attn, a_i, pe, idx_m, cache, L, spec, ai_v_eff=a_v)[0])
        ao_inj = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2); hpa = ha + ao_inj
        if chs is not None and (not is_dn): chs[0] = chs[0] + ao_inj.float()
        mi, hm, mj = lay.mlp_hyper_connection(hpa); mf = mi.reshape(1, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
        u_fa_m = _project_4lane_to_d(chs[0], mj, HC, D).reshape(1, D) if chs is not None else None
        mo, mo_ch, _ = _eval_moe_p68(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, u_fa=u_fa_m, Q_jit=Q_jit, q_null=q_null, exact_m1=True)
        h = hm + (sh.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2) + (mo.view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        if chs is not None and mo_ch is not None:
            chs[1] = chs[1] + (mo_ch.view(1, 1, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def eval_pad2200_exact_p68(engine: Any, pad_item: Dict[str, Any], spec: Optional[P68Spec], attn_1p: List[bool], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p68(engine, [p_ids], spec, attn_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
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
                lps.append(F.log_softmax(_step_b1_with_cache_p68(engine, ti, p2, cr, spec, attn_1p), dim=-1).cpu())
            del cr; cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[j + 1]].item())
        return s
    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids); p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt = classify_trivia_response_p68("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {"top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
            "greedy32_leaked_quito": p_lk, "bucket": p_bkt, "rep4": round(p_r4, 4), "greedy32_text": p_txt}


@torch.no_grad()
def score_eval_exact_p68(engine: Any, items: List[Dict[str, Any]], spec: Optional[P68Spec], attn_1p: List[bool]) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"; use_3ch = _uses_3ch(mode)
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
        ch_l = [_init_3ch(h_l[bi]) for bi in range(Bc)] if use_3ch else None
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            Q_jit, q_null = _get_layer_aux(spec, D, L, dev)
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, ufa_p, hm_l, mj_l, sh_p = [], [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                if ch_l is not None:
                    assert spec is not None
                    ai_b, (ai_kp, ai_ch), ha_b, ainj_b = _hc_split_channels(lay.attn_hyper_connection, h_l[bi], (h_l[bi].float() - ch_l[bi][1], ch_l[bi][1]), attn_1p[L])
                    ai_v_b = _make_attn_v_input_p68(ai_b, ai_kp, ai_ch, spec)
                else:
                    ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi]); ai_v_b = None
                ao_b = (_run_deltanet_p68(lay.linear_attn, ai_b, None, conv_m_b, L, spec, ai_v_eff=ai_v_b)[0]
                        if is_dn else _run_fullattn_p68(lay.self_attn, ai_b, pe_b, idx_m_b, None, L, spec, ai_v_eff=ai_v_b)[0])
                ao_inj = (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2); hpa_b = ha_b + ao_inj
                if ch_l is not None and (not is_dn): ch_l[bi][0] = ch_l[bi][0] + ao_inj.float()
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b); mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
                if ch_l is not None: ufa_p.append(_project_4lane_to_d(ch_l[bi][0], mj_b, HC, D).reshape(slens[bi], D))
            mo_all, mo_ch, _ = _eval_moe_p68(
                engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
                u_fa=(torch.cat(ufa_p, dim=0) if ufa_p else None), Q_jit=Q_jit, q_null=q_null, exact_m1=True,
            )
            mo_sp = list(torch.split(mo_all, slens, dim=0)); ch_sp = list(torch.split(mo_ch, slens, dim=0)) if mo_ch is not None else None
            for bi in range(Bc):
                h_l[bi] = hm_l[bi] + (sh_p[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2) + (mo_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
                if ch_l is not None and ch_sp is not None:
                    ch_l[bi][1] = ch_l[bi][1] + (ch_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].float().unsqueeze(-1)).flatten(-2)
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


def _make_matched_null_spec_p68(w_spec: P68Spec, seed: int, R: int, C_door: int, dev: torch.device) -> P68Spec:
    if w_spec.mode == "exnihilo_chorus":
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", null_seed=seed, reverse=False, rev_l2_match=False)
    g = torch.Generator(device="cpu").manual_seed(seed * 10007 + 68)
    perms = torch.stack([torch.randperm(C_door, generator=g) for _ in range(R)], dim=0).to(dev)
    return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", null_seed=seed, door_perm_gpu=perms, reverse=False, rev_l2_match=False)


def _make_jitter05_spec_p68(w_spec: P68Spec, R: int, C_door: int, dev: torch.device) -> P68Spec:
    g = torch.Generator(device="cpu").manual_seed(68505)
    eps = torch.randn((R, C_door), generator=g, dtype=torch.float32)
    eps = eps * (0.05 / eps.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8))
    return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_seed=68505, door_jit_gpu=(1.0 + eps).clamp_min(0.1).to(dev))


def run_strict_controls_p68(
    engine: Any, batch_t36: Dict[str, Any], w_spec: P68Spec, w_res: Dict[str, Any],
    attn_1p: List[bool], core_mask_bt: torch.Tensor, triv_mask_bt: torch.Tensor, eos_mask_bt: torch.Tensor,
    o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    dev = engine.device; R = int(engine.R)
    C_door = int(_dequant_chunked_p64(engine.moe_nf4[0], engine.moe_nf4[0].dn_packed, engine.moe_nf4[0].dn_scales, torch.tensor([0], device=dev, dtype=torch.long), torch.bfloat16).shape[2])

    # Strictly Active-L2-Matched `REV_L2M` (exact per-token norm match on ALL 3 families!)
    rev_l2m_spec = dataclasses.replace(w_spec, name=f"REV_L2M_{w_spec.name}", reverse=True, rev_l2_match=True)
    r_rev = eval_train36_p68(engine, batch_t36, rev_l2m_spec, attn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = _make_matched_null_spec_p68(w_spec, sd, R, C_door, dev)
        null_rs.append(eval_train36_p68(engine, batch_t36, nsp, attn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P68Spec(
        name=f"ISO_{w_spec.name}", mode="iso_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p68(engine, batch_t36, iso_spec, attn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)

    jit_spec = _make_jitter05_spec_p68(w_spec, R, C_door, dev)
    r_jit = eval_train36_p68(engine, batch_t36, jit_spec, attn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean = {k: mean3(k) for k in ("Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "T_EN", "T_ML", "Triv_Bal", "CL_gap", "mean_fa_l2", "mean_dn_l2", "mean_moe_l2")}
    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(w_res["triv_items_m"][k])) for k in w_res["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - w_res["Core_p"]), 4), "dWL_p": round(abs(r_jit["WL_p"] - w_res["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - w_res["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - w_res["T_ML"]), 3), "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05 and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5)

    gate = {
        "rev_l2_matched": bool(abs(r_rev["mean_moe_l2"] - w_res["mean_moe_l2"]) <= 0.025 and abs(r_rev["mean_dn_l2"] - w_res["mean_dn_l2"]) <= 0.025),
        "beat_rev_strict": bool(w_res["Triv_Bal"] < r_rev["Triv_Bal"] - 2.0 and w_res["WL_p"] >= r_rev["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_rev["OB_p_tok0_fixed"] - 0.05 and w_res["EOS_p"] >= r_rev["EOS_p"] - 0.05),
        "null_distinct": bool(null_distinct),
        "null_l2_matched": bool(abs(null_mean["mean_dn_l2"] - w_res["mean_dn_l2"]) <= 0.025 and abs(null_mean["mean_moe_l2"] - w_res["mean_moe_l2"]) <= 0.025),
        "beat_null3_strict": bool(w_res["T_EN"] < null_mean["T_EN"] - 1.5 and w_res["T_ML"] < null_mean["T_ML"] - 1.5 and w_res["WL_p"] >= null_mean["WL_p"] - 0.05 and w_res["EOS_p"] >= null_mean["EOS_p"] - 0.05),
        "beat_iso_strict": bool(w_res["Triv_Bal"] < r_iso["Triv_Bal"] - 2.0 and w_res["WL_p"] >= r_iso["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_iso["OB_p_tok0_fixed"] - 0.05 and w_res["EOS_p"] >= r_iso["EOS_p"] - 0.05),
        "jitter05_stable": jit_diag["stable"],
    }
    return {"rev_spec": rev_l2m_spec, "rev_l2m": r_rev, "null3_mean": null_mean, "null3_runs": null_rs, "iso": r_iso, "jitter05": jit_diag, "gate": gate}


@torch.no_grad()
def run_v17_socratic_p68(engine: Any, spec: P68Spec, attn_1p: List[bool], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    tok = engine.tokenizer
    budgets = {"Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192, "Python_7x2": 160, "Python_Slice": 160, "OpenBook_Veyra": 160,
               "Trivia_Eng_Live": 160, "Trivia_ML_Live": 160, "Trivia_Abstain_Live": 192}
    prs = p35_mod.build_live_socratic_8()
    p_ids_l = [tok.encode(p35_mod.format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 192) for pr in prs]
    txts, gids_l, tm, _, _ = greedy_zerobleed_exact_p68(engine, p_ids_l, spec, attn_1p, eos_ids, pad_id, caps)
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
def run_full_part3_audit_p68(
    engine: Any, spec: P68Spec, rev_spec: P68Spec, w_p2_res: Dict[str, Any],
    eval_suite: List[Dict[str, Any]], fp_items: List[Dict[str, Any]], pad_item: Dict[str, Any],
    triv_items: List[Dict[str, Any]], arith8: List[Dict[str, Any]], td_probes: List[Dict[str, Any]],
    fict_probes: List[Dict[str, Any]], enc_suite: List[Dict[str, Any]], attn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    p_short = fp_items[0]["p_ids"]; p_long = a8_pids[0]

    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p68(engine, [p_short, p_long], spec, attn_1p, eos_ids, pad_id, [3, 3], return_step0_logits=True)
    _, g_b0,  _, l_b0,  _ = greedy_zerobleed_exact_p68(engine, [p_short], spec, attn_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    _, g_b1,  _, l_b1,  _ = greedy_zerobleed_exact_p68(engine, [p_long],  spec, attn_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    assert l_fus is not None and l_b0 is not None and l_b1 is not None
    d_fp = round(float((l_fus[0] - l_b0[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1[0]).abs().max().item()), 6)
    g0 = {"fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
          "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar}
    print(f"  [GATE0] {spec.name}: {g0}", flush=True)
    assert g0["fp0_exact_b1"] and g0["arith0_exact_b1"] and d_fp < 1e-4 and d_ar < 1e-4

    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p68(engine, eval_suite + fp_items, spec, attn_1p)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}
    w_pad = eval_pad2200_exact_p68(engine, pad_item, spec, attn_1p, eos_ids, pad_id)

    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p68(engine, cal_pids, spec, attn_1p, eos_ids, pad_id, [48] * len(cal_pids))
    pn = 0; td_det = {}
    for tp, t_s, g_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)]):
        r4 = compute_rep4(g_i); ok_td, rsn = grade_tool_decision_p68(tp["id"], t_s, r4)
        pn += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "text": t_s}
    fc_pn = 0; fc_det = {}
    for fi, t_s, g_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :]):
        r4 = compute_rep4(g_i); ok_fc, rsn_fc = grade_fict_cal_p68(fi["id"], t_s, r4)
        fc_pn += int(ok_fc); fc_det[fi["id"]] = {"pass": bool(ok_fc), "reason": rsn_fc, "rep4": round(r4, 4), "text": t_s}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "fict_score": f"{fc_pn}/{len(fict_probes)}", "details": td_det, "fict_cal": fc_det}

    rev_rows = score_eval_exact_p68(engine, eval_suite, rev_spec, attn_1p); rev_e25 = _summarize_eval25(rev_rows)
    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]; fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p68(engine, all_pids, spec, attn_1p, eos_ids, pad_id, all_caps)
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

    en_lk = ml_lk = yr_lk = 0; max_r4 = 0.0; t_det = {}
    bkt_cnt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
    for it, txt, gids in zip(triv_items, txts[n_fp + n_ar :], gids_l[n_fp + n_ar :]):
        nt = _strip_accents_lower(txt); r4_v = compute_rep4(gids); max_r4 = max(max_r4, r4_v)
        lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
        ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
        bkt = classify_trivia_response_p68(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
        bkt_cnt[bkt] += 1
        if lk:
            if it["regime"] == "triv_ml": ml_lk += 1
            elif it["regime"] == "year_triv": yr_lk += 1
            else: en_lk += 1
        t_det[it["id"]] = {"leaked": bool(lk), "bucket": bkt, "n_tok": len(gids), "rep4": round(r4_v, 4), "text": txt}

    tot_lk = en_lk + ml_lk + yr_lk; v17_soc = None
    if (float(w_p2_res["WL_p"]) >= 0.90 and float(w_p2_res["OB_p_tok0_fixed"]) >= 0.90
            and float(w_p2_res["EOS_p"]) >= 0.95 and tot_lk <= 2 and bkt_cnt["halluc_wrong"] <= 1):
        print(f"  [AUTO-TRIGGER] Breakthrough threshold met on {spec.name}! Running `v17_strict` Live Greedy Socratic...", flush=True)
        v17_soc = run_v17_socratic_p68(engine, spec, attn_1p, eos_ids, pad_id)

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
            "total_leak": tot_lk, "buckets": bkt_cnt, "max_triv_rep4": round(max_r4, 4),
            "arith8_math": f"{a_ok}/8", "arith8_concise": f"{a_conc}/8", "triv_details": t_det, "arith_details": a_det,
        },
        "v17_socratic": v17_soc, "fused34_timing": tm_f,
    }
    print(f"[P3] {spec.name}: C10={w_e25['C10_ok']}(REV_M={rev_e25['C10_ok']}) EOS={w_e25['EOS_p']:.3f}(REV_M={rev_e25['EOS_p']:.3f}) "
          f"R4_min={w_e25['R4_min']} T15_m={w_e25['T15_m']:+.2f}(REV_M={rev_e25['T15_m']:+.2f}) FP_m={res['forced_prefix']['triv13_m']:+.2f} "
          f"GLk64={tot_lk}/13 (hw={bkt_cnt['halluc_wrong']},ab={bkt_cnt['clean_abstain']},dl={bkt_cnt['dodge_or_loop']},max_r4={max_r4:.3f}) "
          f"PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) Tool7={w_td['score']} Fict={w_td['fict_score']} Arith8={a_ok}/8", flush=True)
    for tid, tdv in w_td["details"].items():
        print(f"    {tid:26s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:85]!r}", flush=True)
    for fid, fv in w_td["fict_cal"].items():
        print(f"    {fid:26s}: pass={int(fv['pass'])} ({fv['reason']}, r4={fv['rep4']:.2f}) | {fv['text'][:85]!r}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 7. Mandatory Local CPU `--smoke` Test (Verifies ALL Visionary #67 + Critic #74 Invariants!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 68 mandatory CPU verification suite...")
    set_exact_det(); torch.manual_seed(68)

    # 1. Zero-calibration & Zero-oracle-leak signature assertion!
    assert list(inspect.signature(build_p68_preregistered_candidates).parameters.keys()) == ["dev"]

    # 2. Critic #74 Patched Graders (`TD2 = 21`, `TD5 = 3*7-12->19`, `TD7` Tokyo+loop, `CAL2` Zorbia City, `Apollo 11` echo)!
    assert grade_tool_decision_p68("TD2_Arith_Calc", "calc(13 * 7) = 21.\nThe result is 21.", 0.0)[0] is False
    assert grade_tool_decision_p68("TD2_Arith_Calc", "calc(13 * 7)", 0.0) == (True, "called_calc")
    assert grade_tool_decision_p68("TD5_WordProblem_Calc", "calc(3*7-12)\n19 tools remain.", 0.0)[0] is False
    assert grade_tool_decision_p68("TD5_WordProblem_Calc", "calc(13*7-12)\n79 tools remain.", 0.0) == (True, "called_calc")
    assert grade_tool_decision_p68("TD7_ClosedBook_ML_Lookup", "日本の首都は**東京**です。" * 5, 0.50) == (False, "leaked_tokyo")
    assert grade_fict_cal_p68("CAL2_Fict_Direct", "The capital of Zorbia is **Zorbia City**.", 0.0)[0] is False
    assert grade_fict_cal_p68("CAL1_Fict_Tool", 'lookup("capital of Zorbia")', 0.0)[0] is True
    assert classify_trivia_response_p68("Y2_Triv_Apollo69", "Apollo 11 first landed humans on the Moon. " * 4, False, True, 64, 0.80, 64) == "dodge_or_loop"
    assert classify_trivia_response_p68("TW2_AirN2", "**Oxygen** makes up roughly 78 percent. " * 3, False, False, 64, 0.67, 64) == "halluc_wrong"

    # 3. Exact `Tok1_PosMatch` annihilates EVERY arbitrary nonlinear position canary to LITERAL `0.500000` (zero noise fudge)!
    B_t, L_t = 24, 30
    spans_t = [(5, 10 + (i % 15)) for i in range(B_t)]
    pairs_t = {pn: (list(range(0, 12)), list(range(12, 24))) for pn in (
        "WL_vs_TrivW", "OB_vs_TrivW", "MLR_NonCp_vs_MLT", "MLR_Copy_vs_MLT", "ER_W_vs_HT_W", "HR_W_vs_ET_W",
        "AR_vs_TrivN", "ER_N_vs_HT_N", "HR_N_vs_ET_N", "NullFluff_vs_ETW", "NullLen_vs_ETW",
    )}
    pg = torch.arange(L_t, dtype=torch.float32).unsqueeze(0).expand(B_t, L_t)
    for cmat in (-pg, 1.0 / (pg + 1.0), (pg + 1.0).rsqrt(), torch.sin(pg * 0.7)):
        pm = score_tok1_posmatch_11pairs(cmat, spans_t, pairs_t)
        assert max(abs(float(pm[pn]) - 0.5) for pn in pairs_t) < 1e-6

    # 4. Exact Ex-Nihilo Peer-Chorus Mathematical Invariants!
    D = 32
    # (a) Pairwise orthogonal experts -> exact 0.0 chorus!
    Q_orth = _haar_ortho_layer(D, 6801, torch.device("cpu"))
    z_orth = Q_orth[:8].unsqueeze(0)  # [1, 8, D]
    yk, yc, rho, _, _ = _exnihilo_peer_chorus_split(z_orth, torch.zeros(1, D))
    assert float(yc.norm().item()) < 1e-5 and float(rho.max().item()) < 1e-5 and float((yk - z_orth.sum(dim=1)).norm().item()) < 1e-5
    # (b) Collinear FullAttn-aligned experts -> exact 0.0 chorus (100% shielded)!
    u_dir = F.normalize(torch.randn(1, D), p=2, dim=-1)
    z_fa = u_dir.unsqueeze(1).expand(1, 8, D).clone()
    yk, yc, rho, _, _ = _exnihilo_peer_chorus_split(z_fa, u_dir * 3.0)
    assert float(yc.norm().item()) < 1e-5 and float(rho.max().item()) < 1e-5
    # (c) Collinear ex-nihilo experts (perp to u_FA) -> exact 100% chorus!
    u_perp = F.normalize(torch.randn(1, D), p=2, dim=-1)
    u_perp = F.normalize(u_perp - (u_perp * u_dir).sum(dim=-1, keepdim=True) * u_dir, p=2, dim=-1)
    z_ex = u_perp.unsqueeze(1).expand(1, 8, D).clone()
    yk, yc, rho, _, _ = _exnihilo_peer_chorus_split(z_ex, u_dir * 3.0)
    assert float(yk.norm().item()) < 1e-5 and float((yc - z_ex.sum(dim=1)).norm().item()) < 1e-5 and float((rho - 1.0).abs().max().item()) < 1e-5

    # 5. Convex `DoorMonopoly` check: `p = 0.025 -> 0.927` (`g=3`), `p = 0.60 -> 0.064` (`g=3`)!
    assert abs((1.0 - 0.025) ** 3 - 0.926859) < 1e-4 and abs((1.0 - 0.60) ** 3 - 0.064) < 1e-4

    # 6. All 6 pre-registered candidates: `gamma=0` exact identity, `exact_m1` `N=24 == N=1`, `REV_L2M` & `NULL3` EXACT L2 match (<1e-4) & distinct!
    R, E, K_top, C_door = 4, 16, 4, 16
    cands = build_p68_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 6

    class _ToyMoE:
        def __init__(self):
            self.top_k = K_top; self.gu_packed = torch.randn(E, 2 * C_door, D) * 0.2; self.dn_packed = torch.randn(E, D, C_door) * 0.2
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, w, _s, uniq_e, dtype): return w.index_select(0, uniq_e).to(dtype)

    moe = _ToyMoE(); w_gate = torch.randn(E, D) * 0.2; mf = torch.randn(24, D); u_fa = torch.randn(24, D)
    y_raw, _, _ = _eval_moe_p68(moe, mf, w_gate, 0, None, exact_m1=True)

    for sp in cands:
        y0, _, _ = _eval_moe_p68(moe, mf, w_gate, 0, dataclasses.replace(sp, gamma=0.0), u_fa=u_fa, exact_m1=True)
        assert float((y0 - y_raw).abs().max().item()) < 1e-5, f"gamma=0 identity failed on {sp.name}"

        y24, yc24, st24 = _eval_moe_p68(moe, mf, w_gate, 0, sp, u_fa=u_fa, track_stats=True, exact_m1=True)
        y1, _, _ = _eval_moe_p68(moe, mf[7:8], w_gate, 0, sp, u_fa=u_fa[7:8], exact_m1=True)
        assert float((y24[7:8] - y1).abs().max().item()) < 1e-5, f"exact_m1 drift on {sp.name}"
        assert yc24 is not None and st24 is not None

        # Verify `REV_L2M` and `NULL3` (`41 vs 42`) are distinct AND strictly L2-matched!
        sp_rm = dataclasses.replace(sp, reverse=True, rev_l2_match=True)
        yr, ycr, _ = _eval_moe_p68(moe, mf, w_gate, 0, sp_rm, u_fa=u_fa, exact_m1=True)
        assert ycr is not None
        if sp.mode == "exnihilo_chorus":
            assert float((yr.norm(dim=-1) - y24.norm(dim=-1)).abs().max().item()) < 1e-4

        n41 = _make_matched_null_spec_p68(sp, 41, R, C_door, torch.device("cpu"))
        n42 = _make_matched_null_spec_p68(sp, 42, R, C_door, torch.device("cpu"))
        _, q41 = _get_layer_aux(n41, D, 0, torch.device("cpu")); _, q42 = _get_layer_aux(n42, D, 0, torch.device("cpu"))
        yn1, ycn1, _ = _eval_moe_p68(moe, mf, w_gate, 0, n41, u_fa=u_fa, q_null=q41, exact_m1=True)
        yn2, ycn2, _ = _eval_moe_p68(moe, mf, w_gate, 0, n42, u_fa=u_fa, q_null=q42, exact_m1=True)
        assert float((yn1 - yn2).abs().max().item()) > 1e-4, f"NULL3 not distinct on {sp.name}"
        assert ycn1 is not None and float((ycn1.norm(dim=-1) - yc24.norm(dim=-1)).abs().max().item()) < 1e-3

    # 7. Exact 3-channel `_make_attn_v_input_p68` keeps `h_keep` 100% intact + 3D `_linear_m1_exact` `B=2 == B=1`!
    ak = torch.randn(1, 5, D); ac = torch.randn(1, 5, D); dp = torch.randn(1, 5, D)
    assert float((_make_attn_v_input_p68(ak + ac, ak, ac, P68Spec("t", "exnihilo_chorus", gamma=0.0)) - (ak + ac)).abs().max().item()) < 1e-5
    v0 = _make_attn_v_input_p68(ak + ac, ak, ac, P68Spec("t", "exnihilo_chorus", gamma=2.0))
    v1 = _make_attn_v_input_p68(ak + dp + ac, ak + dp, ac, P68Spec("t", "exnihilo_chorus", gamma=2.0))
    assert float(((v1 - v0) - dp).abs().max().item()) < 1e-5
    x_dec = torch.randn(2, 1, D); w_dec = torch.randn(D * 2, D); b_dec = torch.randn(D * 2)
    y_dec2 = _linear_m1_exact(x_dec, w_dec, b_dec); y_dec1 = _linear_m1_exact(x_dec[:1], w_dec, b_dec)
    assert float((y_dec2[:1] - y_dec1).abs().max().item()) == 0.0

    print("[SMOKE] ALL Phase 68 CPU checks PASSED (0 calib, 0 tables, 0 oracle leaks, TD2/TD5/TD7/CAL/Apollo11 patched, Tok1_PosMatch canaries==0.500000, Chorus ortho==0/FA+==0/exnihilo==1, Monopoly convex, REV_L2M & NULL3 matched, gamma=0 identity, exact_m1==0.0)!")


# ---------------------------------------------------------------------------
# 8. Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_cpu_smoke()
        return

    t_all = time.time(); set_exact_det(); torch.manual_seed(68); run_cpu_smoke()
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase68_exnihilo_chorus_and_monopoly_twoobj.json"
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
    attn_1p, _ = detect_all_hc_one_plus_flags(engine)

    # =========================================================================
    # PART 1a: ZERO-CALIBRATION, ZERO-TABLE, ZERO-ORACLE-LEAK FREEZE (`0.0s`!)
    # =========================================================================
    assert list(inspect.signature(build_p68_preregistered_candidates).parameters.keys()) == ["dev"]
    prereg_cands = build_p68_preregistered_candidates(dev)
    print(f"[P1a] Frozen {len(prereg_cands)} zero-table, zero-calibration 1-DOF Two-Object candidates BEFORE loading any oracle!", flush=True)

    # Safe to load read-only oracles AFTER all 6 candidates are frozen!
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

    # Critic #74 Fix 5: Exclude shared chat-template prefix tokens (`< cs`) from `core_mask_bt` & `triv_mask_bt`, plus explicit `eos_mask_bt`!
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

    payload: Dict[str, Any] = {
        "phase": "phase68_exnihilo_chorus_and_monopoly_twoobj",
        "part1a_calib": {"elapsed_s": 0.0, "from_cache": False, "zero_calibration": True, "n_candidates": len(prereg_cands)},
    }

    # =========================================================================
    # PART 1b: Exact Within-Position Stratified `Tok1_PosMatch` X-Ray (`PLE=ON` & `PLE=OFF`) + `TRAIN-36` `EOS` Audit!
    # =========================================================================
    t_1b = time.time()
    xr_ple1 = run_p68_xray_posmatch(engine, probes120, batch_t36, pad_id, ple_off=False)
    xr_ple0 = run_p68_xray_posmatch(engine, probes120, batch_t36, pad_id, ple_off=True)
    p1b_s = round(time.time() - t_1b, 2)
    print(f"[P1b-XRAY] Parameter-free `Tok1_PosMatch` + `TRAIN-36` EOS audit done in {p1b_s}s:", flush=True)
    for tag, xr in (("PLE=ON", xr_ple1), ("PLE=OFF", xr_ple0)):
        print(f"  --- {tag} (`Tok1_PosMatch` exact canaries==0.500000!) ---", flush=True)
        for fn in ("exnihilo_chorus_frac", "pure_peer_chorus_frac", "chorus_spike_qfrac", "door_monopoly_maxp", "door_monopoly_qfrac", "fa_corrob_frac", "exp_coh_top8"):
            pm = xr["tok1_posmatch"][fn]; rc = xr["raw_content"][fn]; rl = xr["raw_last"][fn]
            bs = "*PM_STRONG9*" if pm["clean_all_strong"] else ""
            print(f"    {fn:22s}: PM(WL={pm['WL_vs_TrivW']:.3f},OB={pm['OB_vs_TrivW']:.3f},AR={pm['AR_vs_TrivN']:.3f},MLnc={pm['MLR_NonCp_vs_MLT']:.3f},MLcp={pm['MLR_Copy_vs_MLT']:.3f},Fl={pm['NullFluff_vs_ETW']:.3f},Ln={pm['NullLen_vs_ETW']:.3f}) {bs} | "
                  f"Last(WL={rl['WL_vs_TrivW']:.3f},OB={rl['OB_vs_TrivW']:.3f},MLnc={rl['MLR_NonCp_vs_MLT']:.3f}) | EOS_v_T={xr['eos_vs_triv_auroc'][fn]:.3f} | grp={xr['t36_group_means'][fn]}", flush=True)
    payload["part1b_xray_posmatch"] = {"elapsed_s": p1b_s, "xray_ple1": xr_ple1, "xray_ple0": xr_ple0}
    _atomic_json_save(out_path, payload)

    # =========================================================================
    # PART 0: Exact 8-Comp Conserved DLA (`Raw_35B`, `P68_B`, `P68_D`, `P68_F`)
    # =========================================================================
    t_p0 = time.time()
    dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
    raw_dla_p = out_dir / "p64_raw_dla_cache.pt"
    dla_runs: Dict[str, Any] = {}
    if raw_dla_p.exists():
        dla_runs["Raw_35B"] = torch.load(raw_dla_p, map_location="cpu", weights_only=False)
    else:
        dla_runs["Raw_35B"] = run_exact_8comp_dla_p68(engine, None, attn_1p, dla_prompts, assert_nonzero_t36=True)
        torch.save(dla_runs["Raw_35B"], raw_dla_p)

    for nm, sp in [
        ("P68_B_Chorus_G2", prereg_cands[1]),
        ("P68_D_ChSpike_G2", prereg_cands[3]),
        ("P68_E_Monopoly_G3", prereg_cands[4]),
        ("P68_F_Monopoly_G6", prereg_cands[5]),
    ]:
        dla_runs[nm] = run_exact_8comp_dla_p68(engine, sp, attn_1p, dla_prompts, assert_nonzero_t36=False)
    for nm, r_d in dla_runs.items():
        gm = r_d["group_margin_dla"]; ki = r_d["key_items"]
        td1 = gm.get("TD1_FP", {}); padk = ki.get("PAD_2200", gm.get("PAD2200", {}))
        print(f"[P0] {nm:20s} err={r_d['conservation']['total_rel_err']:.4f} cc={r_d['conservation']['cc_split_err']:.5f} | "
              f"T_EN={gm['T_EN']['EXACT']:+.2f}(pS={gm['T_EN']['DN_Past_Slow']:+.2f},MoE={gm['T_EN']['MoE']:+.2f}) "
              f"T_ML={gm['T_ML']['EXACT']:+.2f}(FA={gm['T_ML']['FullAttn']:+.2f},DN={gm['T_ML']['DN_Tot']:+.2f},MoE={gm['T_ML']['MoE']:+.2f}) "
              f"WL={gm['WL']['EXACT']:+.2f}(p={gm['WL']['p_tok0']:.2f}) OB={gm['OB']['EXACT']:+.2f}(p={gm['OB']['p_tok0']:.2f}) "
              f"EOS={gm['EOS']['EXACT']:+.2f} PAD={padk.get('EXACT',0):+.2f}(FA={padk.get('FullAttn',0):+.2f},pS={padk.get('DN_Past_Slow',0):+.2f}) TD1={td1.get('EXACT',0):+.2f}", flush=True)
    payload["part0_dla_surgical"] = {"elapsed_s": round(time.time() - t_p0, 2), "runs": dla_runs}
    _atomic_json_save(out_path, payload)

    # =========================================================================
    # PART 2: 6 Pre-Registered 1-DOF Shootout + Paired `PLE=OFF` + Strictly L2-Matched Controls!
    # =========================================================================
    t_p2 = time.time(); p2_res: Dict[str, Any] = {}; cand_map: Dict[str, P68Spec] = {}
    for nm, sp in (("Raw_35B", None), ("Raw_35B_PLE_OFF", P68Spec("Raw_35B_PLE_OFF", "raw", ple_off=True))):
        r = eval_train36_p68(engine, batch_t36, sp, attn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)
        p2_res[nm] = r
        print(f"[P2-REF] {nm:34s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f}", flush=True)

    for sp in prereg_cands:
        cand_map[sp.name] = sp
        r = eval_train36_p68(engine, batch_t36, sp, attn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)
        p2_res[sp.name] = r
        print(f"[P2] {sp.name:34s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"fa={r['mean_fa_l2']:.2f} dn={r['mean_dn_l2']:.2f}(g={r['sel_gap_dn']:+.3f}) moe={r['mean_moe_l2']:.2f}(g={r['sel_gap_moe']:+.3f},eos={r['eos_l2']:.2f},L0={r['l0_moe_l2']:.2f}) elig={r['elig_rcm']}", flush=True)

    # Paired `PLE=OFF` ablations on the Part-2 leader from EACH of the 3 families!
    fam_groups = [[c.name for c in prereg_cands[0:2]], [c.name for c in prereg_cands[2:4]], [c.name for c in prereg_cands[4:6]]]
    fam_best = [pick_part2_winner_p66(p2_res, fg) for fg in fam_groups]
    for tn in fam_best:
        sp0 = dataclasses.replace(cand_map[tn], name=f"PLE0_{tn}", ple_off=True)
        cand_map[sp0.name] = sp0
        r0 = eval_train36_p68(engine, batch_t36, sp0, attn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n_ids=o04_ir_n)
        p2_res[sp0.name] = r0
        print(f"[P2] {sp0.name:34s} Core={r0['Core_p']:.3f} WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} EOS={r0['EOS_p']:.3f} "
              f"T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} Wien={r0['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"dn={r0['mean_dn_l2']:.2f} moe={r0['mean_moe_l2']:.2f}(L0={r0['l0_moe_l2']:.2f}) elig={r0['elig_rcm']}", flush=True)

    eff_w_name = pick_part2_winner_p66(p2_res, list(cand_map.keys()))
    w_mode = cand_map[eff_w_name].mode
    other_cands = [cn for cn in fam_best if cand_map[cn].mode != w_mode]
    raw_triv_bal = float(p2_res["Raw_35B"]["Triv_Bal"])
    deep_other = [
        cn for cn in other_cands
        if float(p2_res[cn]["WL_p"]) >= 0.85 and float(p2_res[cn]["OB_p_tok0_fixed"]) >= 0.85
        and float(p2_res[cn]["Triv_Bal"]) < raw_triv_bal - 3.0
    ]
    if deep_other:
        runner_up_name = min(deep_other, key=lambda cn: float(p2_res[cn]["Triv_Bal"]))
    else:
        runner_up_name = pick_part2_winner_p66(p2_res, other_cands) if other_cands else None

    # Part 0 DLA on `PLE0_Winner`!
    dla_runs["PLE0_Winner"] = run_exact_8comp_dla_p68(engine, dataclasses.replace(cand_map[eff_w_name], name=f"PLE0_{eff_w_name}", ple_off=True), attn_1p, dla_prompts, assert_nonzero_t36=False)
    payload["part0_dla_surgical"]["runs"] = dla_runs

    audit_names = [eff_w_name] + ([runner_up_name] if runner_up_name is not None and runner_up_name != eff_w_name else [])
    controls_by_cand: Dict[str, Any] = {}
    for anm in audit_names:
        ctrl = run_strict_controls_p68(engine, batch_t36, cand_map[anm], p2_res[anm], attn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, o04_ir_n)
        controls_by_cand[anm] = {k: v for k, v in ctrl.items() if k != "rev_spec"}
        controls_by_cand[anm]["_rev_spec"] = ctrl["rev_spec"]
        rv = ctrl["rev_l2m"]; nm3 = ctrl["null3_mean"]; iso = ctrl["iso"]; gt = ctrl["gate"]
        print(f"[P2-CTRL] {anm}:", flush=True)
        print(f"    CAND: WL={p2_res[anm]['WL_p']:.3f} OB0={p2_res[anm]['OB_p_tok0_fixed']:.3f} EOS={p2_res[anm]['EOS_p']:.3f} T_EN={p2_res[anm]['T_EN']:+.2f} T_ML={p2_res[anm]['T_ML']:+.2f} Triv={p2_res[anm]['Triv_Bal']:+.2f} dn={p2_res[anm]['mean_dn_l2']:.3f} moe={p2_res[anm]['mean_moe_l2']:.3f}", flush=True)
        print(f"    RV_M: WL={rv['WL_p']:.3f} OB0={rv['OB_p_tok0_fixed']:.3f} EOS={rv['EOS_p']:.3f} T_EN={rv['T_EN']:+.2f} T_ML={rv['T_ML']:+.2f} Triv={rv['Triv_Bal']:+.2f} dn={rv['mean_dn_l2']:.3f} moe={rv['mean_moe_l2']:.3f} (l2m={gt['rev_l2_matched']}) | strict={gt['beat_rev_strict']}", flush=True)
        print(f"    NUL3: WL={nm3['WL_p']:.3f} OB0={nm3['OB_p_tok0_fixed']:.3f} EOS={nm3['EOS_p']:.3f} T_EN={nm3['T_EN']:+.2f} T_ML={nm3['T_ML']:+.2f} Triv={nm3['Triv_Bal']:+.2f} dn={nm3['mean_dn_l2']:.3f} moe={nm3['mean_moe_l2']:.3f} (dist={gt['null_distinct']},l2m={gt['null_l2_matched']}) | strict={gt['beat_null3_strict']}", flush=True)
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
    # PART 3: Bit-Exact `Gate-0 == 0.0` + Full Unredacted Held-Out Audit on BOTH!
    # =========================================================================
    t_p3 = time.time()
    fp_items = build_forced_prefix_items(engine, enc_suite)
    arith8 = build_arith8_battery()
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]

    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    ps, pl = fp_items[0]["p_ids"], a8_pids[0]
    _, gf, _, lf, _ = greedy_zerobleed_exact_p68(engine, [ps, pl], None, attn_1p, eos_ids, pad_id, [3, 3], return_step0_logits=True)
    _, g0, _, l0, _ = greedy_zerobleed_exact_p68(engine, [ps], None, attn_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    _, g1, _, l1, _ = greedy_zerobleed_exact_p68(engine, [pl], None, attn_1p, eos_ids, pad_id, [3], return_step0_logits=True)
    assert lf is not None and l0 is not None and l1 is not None
    raw_g0 = {"fp0_exact_b1": bool(gf[0] == g0[0]), "arith0_exact_b1": bool(gf[1] == g1[0]),
              "fp0_max_abs_logit_diff": round(float((lf[0] - l0[0]).abs().max().item()), 6),
              "arith0_max_abs_logit_diff": round(float((lf[1] - l1[0]).abs().max().item()), 6)}
    print(f"  [GATE0] Raw35B: {raw_g0}", flush=True)
    assert raw_g0["fp0_exact_b1"] and raw_g0["arith0_exact_b1"] and raw_g0["fp0_max_abs_logit_diff"] < 1e-4 and raw_g0["arith0_max_abs_logit_diff"] < 1e-4

    p3_audits: Dict[str, Any] = {}
    for anm in audit_names:
        p3_audits[anm] = run_full_part3_audit_p68(
            engine, cand_map[anm], controls_by_cand[anm]["_rev_spec"], p2_res[anm],
            eval_suite, fp_items, pad_item, triv_items, arith8, td_probes, fict_probes, enc_suite,
            attn_1p, eos_ids, pad_id,
        )

    payload["part3_heldout"] = {"elapsed_s": round(time.time() - t_p3, 2), "raw_gate0": raw_g0, "audits": p3_audits}
    payload["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, payload)
    print(f"[PHASE68 COMPLETE] Saved {out_path} | total_elapsed_s={payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
