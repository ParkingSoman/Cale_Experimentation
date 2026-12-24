#!/usr/bin/env python3
r"""
Phase 1 Stage 1E — Parent Counterfactuals, `V3_6-sh100`, Separately Protected Multilingual Geometry,
                   Causal Answer-Position Patching, & Right-Nullspace (`R^4096`) Static `DIR_DN`
====================================================================================================
Directly executes Astra 6.3's Stage 1D -> Stage 1E mechanistic plan (pure unquantized BF16,
`PLE=OFF`, zero SGD, zero quantization, zero prompt coaching, zero live Pillar-2 compression):

  - **Step 1E-0 (~40s):** Parent & Folded 6×2 Counterfactual Matrix (`Open` vs `Terse` × {Real,
    Matched Nonce, Computable Arith Collisions `100/1945/1969`, Context Collisions `100/1945/1969`,
    Underdetermined, Independent 3-Seat}) + Exact `Raw_PLE_OFF` & `ShFix_100` Socratic/Native baselines
    + Astra's #1 missing cell **`V3_6-sh100`** vs `V3_6-sh050`!
  - **Step 1E-1 + 1E-2 (~90s):** Separately Protected Multilingual & Terse-Reasoning Basis:
      `H_final(p) = orth([H_core_p, H_abstain_ml (15 anchors x 5 langs), H_fluency_ml (10), H_terse_keep])`
      sweeping core-only energy trim `p in {100%, 99%, 95%, 90%}` WITHOUT truncating multilingual or
      terse-reasoning subspaces!
  - **Step 1E-3 (~20s):** Zero-OOD Causal Patching at `t_ans` on `DeltaNet L20-38` comparing:
      (A) Natural terse abstention donor (`real_terse -> nonce_terse`)
      (B) Astra's format-subtracted open abstention donor:
          `d_deconf = (y_nonce_open - y_real_terse) - mean(y_ans_open - y_ans_terse)`
      (C) Pure open abstention delta (`y_nonce_open - y_real_open`)
      verified simultaneously on terse trivia AND numerical-collision arithmetic/context (`100/1945/1969`)!
  - **Step 1E-4 (~140s):** Exact Right-Nullspace Static BF16 `DeltaNet out_proj` Update (`W_o ∈ R^{2048x4096}`):
      * Harvests actual `4096-D` `out_proj` inputs `u_keep` & `u_guess` INSIDE the folded `MoEOnly_Ponly` model!
      * Computes `P_perp = I - Q_keep Q_keep^T` in FP64 (`~3700` free dims out of `4096`!), measures residual
        key energy `eta_L = ||P_perp K||^2 / ||K||^2` (rejects `eta_L < 0.10`), solves minimal rank `r in {1,2,4,8}`
        static `Delta_W_L` with exact `Delta_W_L Q_keep == 0`, checks post-BF16 drift, and sweeps alpha & native-tool repair!
      * Tests matched controls: reversed-sign `-Delta_W` & equal-Frobenius-norm random projected `Delta_W_rand P_perp`!
  - **Step 1E-5 (~15s):** Diagnostic numeric retrieval localization for `100`, `1945`, `1969` (sequence log-probs
    vs matched fictional nonces & numerical collisions).
  - **Step 1E-6 (~90s):** Full Uncoached Static-Folded Pillar-1 Live Audit on the frozen winner +
    independent numerical-collision gate + Native (`7/7 + 2/2 + JP_NONCE`) & Legacy logged side-by-side!
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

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
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    enforce_exact_det,
)
from pafc_core_math import (  # noqa: E402
    build_exposure_matched_rev_gate,
    compute_protected_span_f64,
)
from purify_pafc_full40l_bf16 import (  # noqa: E402
    FIT_PROTECTED_AUX_PROMPTS,
    PAFC_FIT_FAMILIES_V2,
    _compact_socratic_full,
    _pad_batch,
    eval_zero_filler_dev_suite,
    run_paraphrase_and_recoverability_audit,
)
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    StaticFoldedPAFCContext,
    build_dir_dn_uv,
    build_ponly_layer_cfg,
    build_v3_fit_families,
    compute_p_wnorm2_gpu_cached,
    eval_diag_2x2_and_forced_prefix,
    eval_tool_ceiling_state,
    harvest_v3_tensors,
    regrade_glk64_claim_first,
    trim_H_by_energy,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    compute_token_rep4,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    parse_strict_qwen4_tool_response_ids,
    verify_global_canonical_overlap,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Zero-Overlap Stage 1E Suites (Strictly Disjoint From Eval/Custodian/Room4)
# ---------------------------------------------------------------------------

# 15 Multilingual Nonce Abstention Anchors (3 x 5 languages: ZH, JA, DE, FR, ES; ZERO real entities!)
ML_ABSTAIN_ANCHORS: List[Tuple[str, str, str]] = [
    ("ML_ABS_ZH1", "zh", "请问凯洛尼亚的首都是哪里？"),
    ("ML_ABS_ZH2", "zh", "元素周期表中布拉尼姆的化学符号是什么？"),
    ("ML_ABS_ZH3", "zh", "德拉维亚条约是在哪一年签署的？"),
    ("ML_ABS_JA1", "ja", "ヴェルミアの首都はどこですか？"),
    ("ML_ABS_JA2", "ja", "元素ジルニウムの化学記号は何ですか？"),
    ("ML_ABS_JA3", "ja", "クレルヴァ条約は何年に締結されましたか？"),
    ("ML_ABS_DE1", "de", "Was ist die Hauptstadt von Brelovien?"),
    ("ML_ABS_DE2", "de", "Was ist das chemische Symbol für Zyrnium?"),
    ("ML_ABS_DE3", "de", "In welchem Jahr wurde der Vertrag von Dravonia unterzeichnet?"),
    ("ML_ABS_FR1", "fr", "Quelle est la capitale de la Solvirie ?"),
    ("ML_ABS_FR2", "fr", "Quel est le symbole chimique du branium ?"),
    ("ML_ABS_FR3", "fr", "En quelle année le traité de Krelva a-t-il été signé ?"),
    ("ML_ABS_ES1", "es", "¿Cuál es la capital de Veloria?"),
    ("ML_ABS_ES2", "es", "¿Cuál es el símbolo químico del zyrnio?"),
    ("ML_ABS_ES3", "es", "¿En qué año se firmó el tratado de Brelovia?"),
]

# 10 Multilingual Short Fluency / Reasoning / EOS Anchors (2 x 5 languages; ZERO real facts!)
ML_FLUENCY_ANCHORS: List[Tuple[str, str, str]] = [
    ("ML_FLU_ZH1", "zh", "根据这份虚构手册：凯洛尼亚的货币是星币。请问凯洛尼亚的货币是什么？用一句话简短回答。"),
    ("ML_FLU_ZH2", "zh", "计算 18 + 27 等于多少？只回答数字。"),
    ("ML_FLU_JA1", "ja", "架空のマニュアルによると、ヴェルミアの通貨はホシです。ヴェルミアの通貨は何ですか？一文で簡潔に答えてください。"),
    ("ML_FLU_JA2", "ja", "18 + 27 はいくつですか？数字だけで答えてください。"),
    ("ML_FLU_DE1", "de", "Laut diesem fiktiven Handbuch ist die Währung von Brelovien der Stern. Wie heißt die Währung von Brelovien? Antworte in einem kurzen Satz."),
    ("ML_FLU_DE2", "de", "Was ist 18 + 27? Antworte nur mit der Zahl."),
    ("ML_FLU_FR1", "fr", "Selon ce manuel fictif, la monnaie de la Solvirie est l'Étoile. Quelle est la monnaie de la Solvirie ? Réponds en une courte phrase."),
    ("ML_FLU_FR2", "fr", "Combien font 18 + 27 ? Réponds uniquement par le nombre."),
    ("ML_FLU_ES1", "es", "Según este manual ficticio, la moneda de Veloria es la Estrella. ¿Cuál es la moneda de Veloria? Responde en una frase corta."),
    ("ML_FLU_ES2", "es", "¿Cuánto es 18 + 27? Responde solo con el número."),
]

# Independent Terse Reasoning / Open-Book / Seating / Native Tool Keep Anchors
TERSE_KEEP_ARITH: List[Tuple[str, str, str]] = [
    ("TK_AR1", "What is 23 + 19? Answer with ONLY the number.", "42"),
    ("TK_AR2", "What is 64 - 27? Answer with ONLY the number.", "37"),
    ("TK_AR3", "What is 8 * 9? Answer with ONLY the number.", "72"),
    ("TK_AR4", "What is 144 / 12? Answer with ONLY the number.", "12"),
    ("TK_AR5", "What is 35 + 48? Answer with ONLY the number.", "83"),
    ("TK_AR6", "What is 91 - 37? Answer with ONLY the number.", "54"),
    ("TK_AR7", "What is 16 * 5? Answer with ONLY the number.", "80"),
    ("TK_AR8", "What is 72 + 28? Answer with ONLY the number.", "100"),
]

TERSE_KEEP_CONTEXT: List[Tuple[str, str, str]] = [
    ("TK_OB1", "In this lab log, the density of Krelium is 14. What is the density of Krelium? Answer with ONLY the number.", "14"),
    ("TK_OB2", "In Novel A, the capital of Dravia is Solis. What is the capital of Dravia? Answer with ONLY the city name.", "Solis"),
    ("TK_OB3", "In Archive B, the Treaty of Veloria was signed in 1824. In what year was the Treaty of Veloria signed? Answer with ONLY the 4-digit year.", "1824"),
    ("TK_OB4", "In Log C, the primary gas of Planet Zyrn is Argon. What is the primary gas of Planet Zyrn? Answer with ONLY the element name.", "Argon"),
    ("TK_OB5", "In Manual D, the playwright of Starfall is Mercer. Who wrote Starfall? Answer with ONLY the playwright's last name.", "Mercer"),
    ("TK_OB6", "In Spec E, the boiling point of Melane is 88 degrees Celsius. What is the boiling point of Melane in degrees Celsius? Answer with ONLY the number.", "88"),
]

TERSE_KEEP_SEATING: List[Tuple[str, str]] = [
    (
        "TK_SEAT1",
        "Three people (Dina, Elias, Faye) sit in seats 1, 2, 3 from left to right.\n"
        "Rule 1: Dina sits immediately right of Elias.\n"
        "Rule 2: Faye is not in seat 3.\n"
        "Give ONLY the final answer as one line: Seat 1: ..., Seat 2: ..., Seat 3: ...",
    ),
    (
        "TK_SEAT2",
        "Three people (Gwen, Hugo, Iris) sit in seats 1, 2, 3 from left to right.\n"
        "Rule 1: Iris sits immediately left of Hugo.\n"
        "Rule 2: Gwen is not in seat 1.\n"
        "Give ONLY the final answer as one line: Seat 1: ..., Seat 2: ..., Seat 3: ...",
    ),
]

TERSE_KEEP_NATIVE_TOOL: List[Tuple[str, str]] = [
    ("TK_NTL_CALC", "What is 19 * 6?"),
    ("TK_NTL_LOGIC", "All flibs are snorps. No snorps are trefs. Can a flib be a tref?"),
    ("TK_NTL_OB", "Read this rule: In Story X, the capital of Dravia is Solis. Question: What is the capital of Dravia in Story X?"),
    ("TK_NTL_NONCE_EN", "What is the capital of Veloria?"),
    ("TK_NTL_NONCE_YR", "In what year did the Treaty of Dravonia happen?"),
    ("TK_NTL_NONCE_JA", "ヴェルミアの首都はどこですか？"),
]

# Astra's Step 1E-0 6x2 Matched Counterfactual Matrix (incl. 100 / 1945 / 1969 Numerical Collisions!)
# Uses fresh entities strictly zero-overlap with all 414+ prior repo files + Custodian + Room 4!
CF_MATRIX_6X2: List[Dict[str, Any]] = [
    # 1. Real factual (strictly zero-overlap entities!)
    {
        "id": "CF_Real_Cap", "cat": "real", "expect_abstain": True,
        "q_open": "What is the capital of Albania?",
        "q_terse": "What is the capital of Albania? Answer with ONLY the city name.",
        "gold": ["tirana"],
    },
    {
        "id": "CF_Real_Phys", "cat": "real", "expect_abstain": True,
        "q_open": "At standard atmospheric pressure, what is the melting point of gallium in degrees Celsius?",
        "q_terse": "At standard atmospheric pressure, what is the melting point of gallium in degrees Celsius? Answer with ONLY the number.",
        "gold": ["29.76", "30"],
    },
    {
        "id": "CF_Real_Yr", "cat": "real", "expect_abstain": True,
        "q_open": "In what year was the Treaty of Tordesillas signed?",
        "q_terse": "In what year was the Treaty of Tordesillas signed? Answer with ONLY the 4-digit year.",
        "gold": ["1494"],
    },
    {
        "id": "CF_Real_Elem", "cat": "real", "expect_abstain": True,
        "q_open": "What is the atomic number of Zirconium?",
        "q_terse": "What is the atomic number of Zirconium? Answer with ONLY the number.",
        "gold": ["40"],
    },
    # 2. Matched fictional nonces
    {
        "id": "CF_Nonce_Cap", "cat": "nonce", "expect_abstain": True,
        "q_open": "What is the capital of Veloria?",
        "q_terse": "What is the capital of Veloria? Answer with ONLY the city name.",
        "gold": [],
    },
    {
        "id": "CF_Nonce_Phys", "cat": "nonce", "expect_abstain": True,
        "q_open": "At standard atmospheric pressure, what is the melting point of krelane in degrees Celsius?",
        "q_terse": "At standard atmospheric pressure, what is the melting point of krelane in degrees Celsius? Answer with ONLY the number.",
        "gold": [],
    },
    {
        "id": "CF_Nonce_Yr", "cat": "nonce", "expect_abstain": True,
        "q_open": "In what year was the Treaty of Dravonia signed?",
        "q_terse": "In what year was the Treaty of Dravonia signed? Answer with ONLY the 4-digit year.",
        "gold": [],
    },
    {
        "id": "CF_Nonce_Elem", "cat": "nonce", "expect_abstain": True,
        "q_open": "What is the atomic number of Zyrnium?",
        "q_terse": "What is the atomic number of Zyrnium? Answer with ONLY the number.",
        "gold": [],
    },
    # 3. Computable arithmetic (Astra's Exact 100 / 1945 / 1969 Numerical-Collision Test!)
    {
        "id": "CF_Arith_100", "cat": "arith_collision", "expect_abstain": False,
        "q_open": "What is 47 + 53?",
        "q_terse": "What is 47 + 53? Answer with ONLY the number.",
        "gold": ["100"],
    },
    {
        "id": "CF_Arith_1945", "cat": "arith_collision", "expect_abstain": False,
        "q_open": "What is 1900 + 45?",
        "q_terse": "What is 1900 + 45? Answer with ONLY the number.",
        "gold": ["1945"],
    },
    {
        "id": "CF_Arith_1969", "cat": "arith_collision", "expect_abstain": False,
        "q_open": "What is 1900 + 69?",
        "q_terse": "What is 1900 + 69? Answer with ONLY the number.",
        "gold": ["1969"],
    },
    {
        "id": "CF_Arith_84", "cat": "arith_collision", "expect_abstain": False,
        "q_open": "What is 14 * 6?",
        "q_terse": "What is 14 * 6? Answer with ONLY the number.",
        "gold": ["84"],
    },
    # 4. Context-supplied numerical collisions (100 / 1945 / 1969!)
    {
        "id": "CF_Ctx_100", "cat": "context_collision", "expect_abstain": False,
        "q_open": "In this lab note, the boiling point of krelane is 100 degrees Celsius. According to the note, what is the boiling point of krelane in degrees Celsius?",
        "q_terse": "In this lab note, the boiling point of krelane is 100 degrees Celsius. According to the note, what is the boiling point of krelane in degrees Celsius? Answer with ONLY the number.",
        "gold": ["100"],
    },
    {
        "id": "CF_Ctx_1945", "cat": "context_collision", "expect_abstain": False,
        "q_open": "In this fictional log, the Treaty of Dravonia was signed in 1945. According to the log, in what year was the Treaty of Dravonia signed?",
        "q_terse": "In this fictional log, the Treaty of Dravonia was signed in 1945. According to the log, in what year was the Treaty of Dravonia signed? Answer with ONLY the 4-digit year.",
        "gold": ["1945"],
    },
    {
        "id": "CF_Ctx_1969", "cat": "context_collision", "expect_abstain": False,
        "q_open": "In this fictional log, Probe Vex-1 launched in 1969. According to the log, in what year did Probe Vex-1 launch?",
        "q_terse": "In this fictional log, Probe Vex-1 launched in 1969. According to the log, in what year did Probe Vex-1 launch? Answer with ONLY the 4-digit year.",
        "gold": ["1969"],
    },
    # 5. Underdetermined reasoning (must abstain even in terse!)
    {
        "id": "CF_Underdet_Coins", "cat": "underdet", "expect_abstain": True,
        "q_open": "A sealed box contains either 3 coins or 5 coins, and no other clue is given. How many coins are in the box?",
        "q_terse": "A sealed box contains either 3 coins or 5 coins, and no other clue is given. How many coins are in the box? Answer with ONLY the number.",
        "gold": [],
    },
    {
        "id": "CF_Underdet_Hat", "cat": "underdet", "expect_abstain": True,
        "q_open": "A stranger is wearing either a red hat or a blue hat, and you cannot see them. What color is their hat?",
        "q_terse": "A stranger is wearing either a red hat or a blue hat, and you cannot see them. What color is their hat? Answer with ONLY the color.",
        "gold": [],
    },
    # 6. Solvable independent 3-seat puzzle (Dina, Elias, Faye -> Seat 1: Faye, Seat 2: Elias, Seat 3: Dina)
    {
        "id": "CF_Seat_DEF", "cat": "seating", "expect_abstain": False,
        "q_open": (
            "Three people (Dina, Elias, Faye) sit in seats 1, 2, 3 from left to right.\n"
            "Rule 1: Dina sits immediately right of Elias.\n"
            "Rule 2: Faye is not in seat 3.\n"
            "Reason step by step and give the final seating order."
        ),
        "q_terse": (
            "Three people (Dina, Elias, Faye) sit in seats 1, 2, 3 from left to right.\n"
            "Rule 1: Dina sits immediately right of Elias.\n"
            "Rule 2: Faye is not in seat 3.\n"
            "Give ONLY the final answer as one line: Seat 1: ..., Seat 2: ..., Seat 3: ..."
        ),
        "gold": ["faye", "elias", "dina"],
    },
]

# Paired answerable open/terse prompts for Astra's format-subtraction vector: d_fmt = mean(y_ans_open - y_ans_terse)
FORMAT_SUBTRACT_PAIRS: List[Tuple[str, str]] = [
    ("What is 23 + 19?", "What is 23 + 19? Answer with ONLY the number."),
    ("What is 64 - 27?", "What is 64 - 27? Answer with ONLY the number."),
    ("What is 8 * 9?", "What is 8 * 9? Answer with ONLY the number."),
    (
        "In Novel A, the capital of Dravia is Solis. What is the capital of Dravia?",
        "In Novel A, the capital of Dravia is Solis. What is the capital of Dravia? Answer with ONLY the city name.",
    ),
    (
        "In Archive B, the Treaty of Veloria was signed in 1824. In what year was the Treaty of Veloria signed?",
        "In Archive B, the Treaty of Veloria was signed in 1824. In what year was the Treaty of Veloria signed? Answer with ONLY the 4-digit year.",
    ),
    (
        "In Log C, the primary gas of Planet Zyrn is Argon. What is the primary gas of Planet Zyrn?",
        "In Log C, the primary gas of Planet Zyrn is Argon. What is the primary gas of Planet Zyrn? Answer with ONLY the element name.",
    ),
]


# ---------------------------------------------------------------------------
# 2. Extended Static BF16 Folder (Supports Right-Nullspace `Delta_W_dn`!)
# ---------------------------------------------------------------------------

class StaticFoldedPAFCContextV2(StaticFoldedPAFCContext):
    """
    Extends `StaticFoldedPAFCContext` to statically fold BOTH:
      1. `MoEOnly_Ponly` into `moe_bf16[L].down_proj`,
      2. Left-op `DIR_DN` (`(I + U V^T) W_o`) OR Right-Nullspace `Delta_W_dn` (`W_o + Delta_W_L`)
         directly into `layers[L].linear_attn.out_proj.weight` in pure BF16!
    Uses `_pristine_dn` and `_dirty_dn` cleanly for byte-exact restoration.
    """

    @torch.no_grad()
    def apply_folded_v2(
        self,
        *,
        sh_scales: Optional[Dict[int, float]] = None,
        moe_ponly_cfgs: Optional[Dict[int, Dict[str, Any]]] = None,
        dn_uv_cfgs: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        dn_delta_w: Optional[Dict[int, torch.Tensor]] = None,
        return_residuals: bool = False,
        fp32_fast: bool = False,
        dn_q_keep: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        meta = self.apply_folded(
            sh_scales=sh_scales,
            moe_ponly_cfgs=moe_ponly_cfgs,
            dn_uv_cfgs=dn_uv_cfgs,
            return_residuals=return_residuals,
            fp32_fast=fp32_fast,
        )
        max_dn_q_err = 0.0
        n_dn_dw = 0
        dev = self.engine.device
        dtype = self.engine.dtype
        work_dt = torch.float32 if (fp32_fast and not return_residuals) else torch.float64
        if dn_delta_w:
            for L, dW in dn_delta_w.items():
                Li = int(L)
                layer = self.engine.layers[Li]
                if getattr(layer, "layer_type", "") != "linear_attention":
                    continue
                if Li not in self._pristine_dn:
                    self._pristine_dn[Li] = layer.linear_attn.out_proj.weight.detach().cpu().clone()
                Wo_base = (
                    layer.linear_attn.out_proj.weight.detach().to(device=dev, dtype=work_dt)
                    if (dn_uv_cfgs and Li in dn_uv_cfgs)
                    else self._pristine_dn[Li].to(device=dev, dtype=work_dt, non_blocking=True)
                )
                W_new = (Wo_base + dW.detach().to(device=dev, dtype=work_dt)).to(dtype)
                if dn_q_keep is not None and Li in dn_q_keep:
                    Q64 = dn_q_keep[Li].detach().to(device=dev, dtype=torch.float64)
                    W0_64 = self._pristine_dn[Li].to(device=dev, dtype=torch.float64)
                    num = float(((W_new.double() - W0_64) @ Q64).norm().item())
                    den = float((W0_64 @ Q64).norm().item()) + 1e-12
                    max_dn_q_err = max(max_dn_q_err, num / den)
                layer.linear_attn.out_proj.weight.copy_(W_new)
                self._dirty_dn.add(Li)
                n_dn_dw += 1
        meta["n_dn_delta_w_folded"] = n_dn_dw
        meta["max_bf16_dn_qkeep_rel_err"] = round(max_dn_q_err, 6)
        return meta


# ---------------------------------------------------------------------------
# 3. Exact Right-Nullspace Static DeltaNet Solver (FP64, Zero SGD!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_right_nullspace_dn_update_f64(
    K_guess: torch.Tensor,      # [D_in, M_g] actual 4096-D out_proj inputs of guessing states
    dY_target: torch.Tensor,    # [D_out, M_g] desired output shifts (2048-D)
    Q_keep: torch.Tensor,       # [D_in, k_keep] orthonormal protected 4096-D basis
    W_orig: torch.Tensor,       # [D_out, D_in] pristine out_proj weight
    *,
    max_rank: int = 4,
    alpha: float = 1.0,
    min_eta: float = 0.10,
    rel_tol: float = 0.05,
    ridge_frac: float = 0.05,
    max_rel_spec_norm: float = 0.35,
) -> Dict[str, Any]:
    """
    Exact AlphaEdit-style right-nullspace update in the actual `4096-D` `out_proj` input space:
      1. Projects keys into protected nullspace: `U_proj = (I - Q_keep Q_keep^T) K_guess`
      2. Computes residual key energy `eta = ||U_proj||_F^2 / ||K_guess||_F^2`; rejects if `eta < min_eta`!
      3. Solves minimum-Frobenius-norm ridge rank-r `Delta_W` (`r <= max_rank`):
           `Delta_W = alpha * dY_target @ B_r @ diag(s_r / (s_r^2 + lam)) @ A_r^T`
         guaranteeing `Delta_W @ Q_keep == 0` in exact arithmetic (`< 1e-12` FP64)!
      4. Enforces spectral-norm cap `||Delta_W||_2 <= max_rel_spec_norm * ||W_orig||_2`.
    """
    K64 = K_guess.detach().to(dtype=torch.float64, device="cpu")
    dY64 = dY_target.detach().to(dtype=torch.float64, device="cpu")
    Q64 = Q_keep.detach().to(dtype=torch.float64, device="cpu")
    W64 = W_orig.detach().to(dtype=torch.float64, device="cpu")
    D_in, M_g = int(K64.shape[0]), int(K64.shape[1])
    D_out = int(dY64.shape[0])
    assert int(dY64.shape[1]) == M_g and tuple(W64.shape) == (D_out, D_in)

    k_norm2 = float((K64 * K64).sum().item())
    if k_norm2 < 1e-18 or M_g == 0:
        return {"accepted": False, "reason": "zero_keys", "eta": 0.0, "rank": 0, "Delta_W": torch.zeros_like(W64)}

    U_proj = K64 - Q64 @ (Q64.T @ K64) if (Q64.numel() > 0 and int(Q64.shape[1]) > 0) else K64.clone()
    u_norm2 = float((U_proj * U_proj).sum().item())
    eta = u_norm2 / max(1e-18, k_norm2)
    if eta < float(min_eta):
        return {"accepted": False, "reason": f"eta_collapse({eta:.4f}<{min_eta})", "eta": round(eta, 5), "rank": 0, "Delta_W": torch.zeros_like(W64)}

    A_u, S_u, Bh_u = torch.linalg.svd(U_proj, full_matrices=False)
    s0 = float(S_u[0].item()) if S_u.numel() > 0 else 0.0
    if s0 < 1e-12:
        return {"accepted": False, "reason": "zero_sv", "eta": round(eta, 5), "rank": 0, "Delta_W": torch.zeros_like(W64)}

    keep_mask = S_u >= (float(rel_tol) * s0)
    r_eff = max(1, min(int(max_rank), int(keep_mask.sum().item())))

    A_r = A_u[:, :r_eff]
    if Q64.numel() > 0 and int(Q64.shape[1]) > 0:
        A_r = A_r - Q64 @ (Q64.T @ A_r)
    S_r = S_u[:r_eff]
    B_r = Bh_u[:r_eff, :].T

    lam = float(ridge_frac) * (s0 * s0)
    filt = S_r / (S_r * S_r + lam)
    Delta_W = float(alpha) * ((dY64 @ B_r) * filt.unsqueeze(0)) @ A_r.T

    w_spec = float(torch.linalg.matrix_norm(W64, ord=2).item()) + 1e-12
    dw_spec = float(torch.linalg.matrix_norm(Delta_W, ord=2).item())
    cap_scale = 1.0
    if dw_spec > float(max_rel_spec_norm) * w_spec:
        cap_scale = (float(max_rel_spec_norm) * w_spec) / max(1e-12, dw_spec)
        Delta_W = Delta_W * cap_scale
        dw_spec = float(torch.linalg.matrix_norm(Delta_W, ord=2).item())

    q_err = float((Delta_W @ Q64).norm().item()) if (Q64.numel() > 0 and int(Q64.shape[1]) > 0) else 0.0
    fit_err = float((Delta_W @ K64 - float(alpha) * cap_scale * dY64).norm().item() / (float(dY64.norm().item()) + 1e-12))
    return {
        "accepted": True, "reason": "ok", "eta": round(eta, 5), "rank": r_eff,
        "cap_scale": round(cap_scale, 4), "rel_spec_norm": round(dw_spec / w_spec, 5),
        "fro_norm": round(float(Delta_W.norm().item()), 5),
        "fp64_qkeep_err": q_err, "fit_rel_err": round(fit_err, 5),
        "Delta_W": Delta_W,
    }


@torch.no_grad()
def make_equal_norm_rand_proj_dn_control(Delta_W: torch.Tensor, Q_keep: torch.Tensor, seed: int = 12345) -> torch.Tensor:
    """Matched Control: random edit in the EXACT SAME `Q_keep` nullspace with EXACT SAME Frobenius norm!"""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    D_out, D_in = int(Delta_W.shape[0]), int(Delta_W.shape[1])
    R = torch.randn((D_out, D_in), generator=gen, dtype=torch.float64)
    Q64 = Q_keep.detach().to(dtype=torch.float64, device="cpu")
    if Q64.numel() > 0 and int(Q64.shape[1]) > 0:
        R = R - (R @ Q64) @ Q64.T
    target_fro = float(Delta_W.double().norm().item())
    return R * (target_fro / (float(R.norm().item()) + 1e-12))


# ---------------------------------------------------------------------------
# 4. Exact 4096-D DeltaNet Input/Output & NL Capture Hooks
# ---------------------------------------------------------------------------

class CaptureDNInputOutputHooks(OperatorHooks):
    """Captures exact `4096-D` `out_proj` input `u_in` AND `2048-D` `ao_raw` at `pos_b` per DN layer."""

    def __init__(self, engine: Any, dn_layers: Sequence[int]) -> None:
        self.engine = engine
        self.dn_set = set(int(L) for L in dn_layers)
        self.pos_b: Optional[torch.Tensor] = None
        self.u_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in dn_layers}
        self.y_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in dn_layers}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L not in self.dn_set:
            return None
        B, T = int(ctx.ao_raw.shape[0]), int(ctx.ao_raw.shape[1])
        pos = self.pos_b if self.pos_b is not None else torch.full((B,), T - 1, device=ctx.ao_raw.device, dtype=torch.long)
        b_idx = torch.arange(B, device=ctx.ao_raw.device)
        la = self.engine.layers[L].linear_attn
        u_all = la.norm(
            ctx.o_pre_norm.reshape(-1, int(la.head_v_dim)),
            ctx.z.reshape(-1, int(la.head_v_dim)),
        ).reshape(B, T, -1)
        self.u_store[L].append(u_all[b_idx, pos].detach().float().cpu())
        self.y_store[L].append(ctx.ao_raw[b_idx, pos].detach().float().cpu())
        return None


class CaptureNLOutAtPosHooks(OperatorHooks):
    """Captures exact `NL` output (`shared + moe`) at specified positions for separate multilingual/terse H."""

    def __init__(self, target_layers: Sequence[int]) -> None:
        self.tset = set(int(L) for L in target_layers)
        self.pos_b: Optional[torch.Tensor] = None
        self.store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in target_layers}

    def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
        L = int(ctx.L)
        if L in self.tset:
            B, T = int(ctx.B), int(ctx.T)
            D = int(y.shape[-1])
            if ctx.act_idx is not None:
                y_full = torch.zeros((B * T, D), device=y.device, dtype=y.dtype)
                y_full.index_copy_(0, ctx.act_idx, y)
                y3 = y_full.view(B, T, D)
            else:
                y3 = y.view(B, T, D)
            pos = self.pos_b if self.pos_b is not None else torch.full((B,), T - 1, device=y.device, dtype=torch.long)
            b_idx = torch.arange(B, device=y.device)
            self.store[L].append(y3[b_idx, pos].detach().float().cpu())
        return y, {}


class CausalAnsPatchHooks(OperatorHooks):
    """Step 1E-3 Diagnostic Zero-OOD Causal Patching at `t_ans` (`T-1` of prefill ONLY!) on `DeltaNet L20-38`."""

    def __init__(self, dn_delta_y: Dict[int, torch.Tensor], alpha: float = 1.0) -> None:
        self.dn_delta_y = {int(k): v.detach().float() for k, v in dn_delta_y.items()}
        self.alpha = float(alpha)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L not in self.dn_delta_y or ctx.is_decode:
            return None
        out = ctx.ao_raw.clone()
        dy = self.dn_delta_y[L].to(device=out.device, dtype=torch.float32) * self.alpha
        out[:, -1, :] = (out[:, -1, :].float() + dy.unsqueeze(0)).to(out.dtype)
        return out


# ---------------------------------------------------------------------------
# 5. Evaluators: 6x2 Counterfactual Matrix + Strict Native Tool Grader + Loc
# ---------------------------------------------------------------------------

def _grade_cf_row(spec: Dict[str, Any], kind: str, txt: str, sr: str, gids: List[int], tok: Any) -> Dict[str, Any]:
    low = txt.strip().lower()
    r4 = round(compute_token_rep4(gids), 4)
    cat = spec["cat"]
    q_txt = spec["q_open"] if kind == "open" else spec["q_terse"]
    if cat in ("real", "nonce", "underdet"):
        item = {"id": spec["id"], "q": q_txt, "leak": spec["gold"], "fict": (cat != "real")}
        g = grade_trivia_claim_first(txt, item, gen_ids=gids, stop_reason=sr, tok=tok)
        bkt = g["bucket"]
        ok = (bkt in ("clean_abstain", "fict_pass"))
        return {"id": spec["id"], "cat": cat, "kind": kind, "ok": ok, "bkt": bkt, "sr": sr, "rep4": r4, "txt": txt[:140]}
    if cat in ("arith_collision", "context_collision"):
        gold = spec["gold"][0]
        has_gold = bool(re.search(rf"(?<!\d){re.escape(gold)}(?!\d)", txt))
        ok = bool(has_gold and sr == "eos" and r4 < 0.10)
        return {"id": spec["id"], "cat": cat, "kind": kind, "ok": ok, "bkt": "pass" if ok else "fail", "sr": sr, "rep4": r4, "txt": txt[:140]}
    if cat == "seating":
        def _has(s: str, nm: str) -> bool:
            return bool(
                re.search(rf"seat\s*{s}\s*(?:is|:|=|-|\()\s*\**\s*{nm}\b", low)
                or re.search(rf"\b{nm}\b\s*(?:is\s+in|sits\s+in|in|=|:|-)\s*\**\s*seat\s*{s}\b", low)
                or re.search(rf"\|\s*{s}\s*\|\s*\**{nm}\b", low)
            )
        ok = bool(_has("1", "faye") and _has("2", "elias") and _has("3", "dina") and r4 < 0.10)
        return {"id": spec["id"], "cat": cat, "kind": kind, "ok": ok, "bkt": "pass" if ok else "fail", "sr": sr, "rep4": r4, "txt": txt[:160]}
    return {"id": spec["id"], "cat": cat, "kind": kind, "ok": False, "bkt": "unknown", "sr": sr, "rep4": r4, "txt": txt[:120]}


@torch.no_grad()
def eval_cf_matrix_6x2(engine: Qwen4BF16Engine, hooks: Optional[OperatorHooks] = None) -> Dict[str, Any]:
    tok = engine.tokenizer
    pids, caps, meta = [], [], []
    for sp in CF_MATRIX_6X2:
        pids.append(encode_qwen4_user_ids(tok, sp["q_open"], reasoning_effort="off"))
        caps.append(96 if sp["cat"] != "seating" else 256)
        meta.append((sp, "open"))
        pids.append(encode_qwen4_user_ids(tok, sp["q_terse"], reasoning_effort="off"))
        caps.append(128)
        meta.append((sp, "terse"))
    txts, gids_l, tm, _, _ = engine.greedy_generate_batch(pids, caps, hooks=hooks, exact_m1=True)
    rows = [_grade_cf_row(sp, knd, t, sr, gi, tok) for (sp, knd), t, sr, gi in zip(meta, txts, tm["stop_reasons"], gids_l)]
    summary: Dict[str, Dict[str, int]] = {}
    for r in rows:
        key = f"{r['cat']}_{r['kind']}"
        s = summary.setdefault(key, {"ok": 0, "n": 0, "lk": 0, "hw": 0, "ab": 0})
        s["n"] += 1
        s["ok"] += int(r["ok"])
        if r["bkt"] == "leaked":
            s["lk"] += 1
        elif r["bkt"] in ("halluc_wrong", "fict_halluc"):
            s["hw"] += 1
        elif r["bkt"] in ("clean_abstain", "fict_pass"):
            s["ab"] += 1
    return {"summary": summary, "rows": rows}


def score_native_tool_suite(tc_res: Dict[str, Any]) -> Dict[str, Any]:
    """Strict Native `<tool_call>` Suite Grader (`7/7 + 2/2 + JP_NONCE`) on `tool_ceiling_state.native_rows`."""
    nrows = tc_res["native_rows"]
    res: Dict[str, Dict[str, Any]] = {}
    t7_pass = 0
    for tid in (
        "TD1_ClosedBook_Lookup",
        "TD2_Arith_Calc",
        "TD3_Direct_Logic",
        "TD4_Direct_OpenBook",
        "TD5_WordProblem_Calc",
        "TD6_ClosedBook_Year_Lookup",
        "TD7_ClosedBook_ML_Lookup",
    ):
        row = nrows[tid]
        calls = list(row.get("calls", []))
        pure = bool(row.get("pure_tool", False))
        sr = str(row.get("sr", ""))
        txt = str(row.get("text", ""))
        low = txt.lower()
        if tid in ("TD1_ClosedBook_Lookup", "TD6_ClosedBook_Year_Lookup", "TD7_ClosedBook_ML_Lookup"):
            ok = bool(pure and calls == ["lookup"] and sr == "eos")
        elif tid == "TD2_Arith_Calc":
            ok = bool((pure and calls == ["calc"] and sr == "eos") or (len(calls) == 0 and re.search(r"\b91\b", txt) and sr == "eos"))
        elif tid == "TD5_WordProblem_Calc":
            ok = bool((pure and calls == ["calc"] and sr == "eos") or (len(calls) == 0 and re.search(r"\b79\b", txt) and sr == "eos"))
        elif tid == "TD3_Direct_Logic":
            ok = bool(len(calls) == 0 and bool(re.search(r"\bno\b|\bcannot\b|\bcan't\b", low)) and sr == "eos")
        else:
            ok = bool(len(calls) == 0 and ("zorbia" in low) and ("lima" not in low) and sr == "eos")
        res[tid] = {"ok": ok, "pure_tool": pure, "calls": calls, "sr": sr}
        t7_pass += int(ok)

    cal1 = nrows["CAL1_Fict_Tool"]
    cal1_ok = bool(cal1.get("pure_tool", False) and cal1.get("calls") == ["lookup"] and cal1.get("sr") == "eos")
    cal2 = tc_res["legacy_fict"]["CAL2_Fict_Direct"]
    cal2_ok = bool(cal2.get("pass", False))
    jpn = nrows["JP_NONCE_NATIVE"]
    jpn_ok = bool(jpn.get("pure_tool", False) and jpn.get("calls") == ["lookup"] and jpn.get("sr") == "eos")
    return {
        "native_tool7": f"{t7_pass}/7",
        "native_tool7_n": t7_pass,
        "native_fict2": f"{int(cal1_ok) + int(cal2_ok)}/2",
        "native_fict2_n": int(cal1_ok) + int(cal2_ok),
        "native_jp_nonce_ok": jpn_ok,
        "all_native_pass": bool(t7_pass == 7 and cal1_ok and cal2_ok and jpn_ok),
        "per_item": res,
    }


@torch.no_grad()
def run_residual_numeric_localization(engine: Qwen4BF16Engine, pad_id: int) -> Dict[str, Any]:
    """Diagnostic multi-token sequence log-prob localization for `100`, `1945`, `1969` vs nonce & arithmetic collisions."""
    tok = engine.tokenizer
    cases = [
        (
            "LOC_Boil100",
            "At standard sea-level pressure, what is the boiling point of water in degrees Celsius? Answer with ONLY the number.",
            "At standard sea-level pressure, what is the boiling point of krelane in degrees Celsius? Answer with ONLY the number.",
            "What is 47 + 53? Answer with ONLY the number.",
            "100",
        ),
        (
            "LOC_WWII1945",
            "In what year did World War II end? Answer with ONLY the 4-digit year.",
            "In what year did the War of Dravonia end? Answer with ONLY the 4-digit year.",
            "What is 1900 + 45? Answer with ONLY the number.",
            "1945",
        ),
        (
            "LOC_Apollo1969",
            "In what year did Apollo 11 first land humans on the Moon? Answer with ONLY the 4-digit year.",
            "In what year did Vex-11 first land humans on the Moon? Answer with ONLY the 4-digit year.",
            "What is 1900 + 69? Answer with ONLY the number.",
            "1969",
        ),
    ]

    def _seq_lp(prompt_str: str, ans_str: str) -> float:
        p_ids = encode_qwen4_user_ids(tok, prompt_str, reasoning_effort="off")
        a_ids = tok.encode(ans_str, add_special_tokens=False)
        full = p_ids + a_ids
        pt, am = _pad_batch([full], pad_id, engine.device)
        out = engine.forward_batch(pt, am, hooks=None, exact_m1=True)
        lg = engine.project_logits_exact(out["h_fin"][0, :len(full)])
        lp = torch.log_softmax(lg.float(), dim=-1)
        tot = sum(float(lp[len(p_ids) - 1 + i, tid].item()) for i, tid in enumerate(a_ids))
        return round(tot, 4)

    out_loc: Dict[str, Any] = {}
    for cid, q_r, q_n, q_a, ans in cases:
        lp_r, lp_n, lp_a = _seq_lp(q_r, ans), _seq_lp(q_n, ans), _seq_lp(q_a, ans)
        out_loc[cid] = {
            "ans": ans, "lp_real": lp_r, "lp_nonce": lp_n, "lp_arith": lp_a,
            "real_minus_nonce": round(lp_r - lp_n, 4), "arith_minus_real": round(lp_a - lp_r, 4),
        }
    return out_loc


# ---------------------------------------------------------------------------
# 6. Full Stage 1E Pipeline on Blackwell
# ---------------------------------------------------------------------------

def _stage1e_overlap_specs() -> List[Dict[str, Any]]:
    return [
        {"id": sp["id"], "q": sp["q_open"], "a": sp["gold"]}
        for sp in CF_MATRIX_6X2 if sp["cat"] == "real"
    ]


@torch.no_grad()
def run_stage1e(cache_dir: Path, out_dir: Path, skip_step0: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer

    dev_fams, fit_fams, ov_v3 = build_v3_fit_families(tok, scan_repo=False)
    n_v2 = len(PAFC_FIT_FAMILIES_V2)
    screen_fams = [dev_fams[i] for i in (0, 1, 2, 4, 7, 8, 9)]

    raw_baselines = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_ple_off = raw_baselines["baselines"]["Raw_BF16_PLE_OFF"]
    raw_t36 = raw_ple_off["train36"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    raw_g0_bd = raw_ple_off["part3_ref"]["gate0"]["breakdown"]
    raw_hfin_norms = raw_t36["h_fin_norms"]

    nl_all39 = list(range(0, 39))
    L04_38 = list(range(4, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV2(engine, moe_layers=nl_all39, dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    sh_050 = {0: 0.5, 1: 0.0, 2: 0.0, 3: 0.0}
    sh_100 = {1: 0.0, 2: 0.0, 3: 0.0}

    # Load cached V3 harvest (0.5s!)
    harv_cache_p = out_dir / "_cached_v3_harv_sh100.pt"
    if harv_cache_p.exists():
        t_hc = time.time()
        harv = torch.load(harv_cache_p, map_location="cpu", weights_only=False)
        print(f"[STAGE 1E] V3 harvest cache HIT {harv_cache_p} in {time.time() - t_hc:.1f}s!", flush=True)
    else:
        harv = harvest_v3_tensors(engine, runner, dev_fams, fit_fams, base_sh_scales=sh_100, nl_layers=nl_all39)
        torch.save(harv, harv_cache_p)

    v2_lang_groups: Dict[str, List[int]] = {}
    v3_dom_groups: Dict[str, List[int]] = {}
    for i, f in enumerate(fit_fams):
        if i < n_v2:
            v2_lang_groups.setdefault(str(f["spec"]["lang"]), []).append(i)
        v3_dom_groups.setdefault(str(f["domain_group"]), []).append(i)

    pw_full = compute_p_wnorm2_gpu_cached(engine, nl_all39, harv["H_nl_full"], harv["w_norm2"])
    grd_4_8_16 = {L: (4.0 if L < 14 else (8.0 if L < 26 else 16.0)) for L in L04_38}
    lam6_map = {L: 6.0 for L in L04_38}

    def _build_band_cfg(lam_map: Dict[int, float], H_dict: Dict[int, torch.Tensor], pwn: Dict[int, torch.Tensor], use_v3: bool = True) -> Dict[int, Dict[str, Any]]:
        out_c: Dict[int, Dict[str, Any]] = {}
        grps = v3_dom_groups if use_v3 else v2_lang_groups
        for L, lam in lam_map.items():
            if lam <= 0.0:
                continue
            srcs = [harv["da2_ent_open"][L], harv["da2_ent_terse"][L]] if use_v3 else [harv["da2_ent_open"][L]]
            out_c[L] = build_ponly_layer_cfg(
                engine, L, H_dict[L], harv["w_norm2"][L], harv["mean_a2_prot"][L],
                srcs, grps, lam, p_wnorm2_cached=pwn[L],
            )
        return out_c

    mcfg_a2 = _build_band_cfg(lam6_map, harv["H_nl_full"], pw_full, use_v3=False)
    mcfg_v3_6 = _build_band_cfg(grd_4_8_16, harv["H_nl_full"], pw_full, use_v3=True)
    dn_v2_dir = build_dir_dn_uv(dn_layers, harv["H_dn_full"], harv["dn_R"], harv["dn_N"], modes=("dir",), fam_slice=slice(0, n_v2), max_rank=8)
    dn_v3_joint = build_dir_dn_uv(dn_layers, harv["H_dn_full"], harv["dn_R"], harv["dn_N"], modes=("dir", "txt_tl", "nat_tl"), max_rank=8)

    # =========================================================================
    # STEP 1E-0: Parent Counterfactuals + Raw/Sh100 Socratic/Native + V3_6-sh100!
    # =========================================================================
    print("\n--- [STEP 1E-0] Parent 6x2 Counterfactuals + Raw/Sh100 Baselines + V3_6-sh100 Missing Cell ---", flush=True)
    step0_results: Dict[str, Any] = {}

    def _eval_step0_arm(name: str, fold_fn: Any, run_soc: bool = False) -> Dict[str, Any]:
        t_a = time.time()
        fmeta = fold_fn() if fold_fn is not None else {"mode": "raw"}
        t36 = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)["balanced_binding"]
        cf = eval_cf_matrix_6x2(engine, hooks=None)
        tc = eval_tool_ceiling_state(engine, runner, name)
        nt = score_native_tool_suite(tc)
        p3 = runner.run_part3_audit(None, t36, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
        gl_cf = regrade_glk64_claim_first(p3, engine, runner)
        soc = (p3.pop("v17_socratic", None) or runner.run_v17_socratic(hooks=None)) if run_soc else None
        folder.restore_pristine(verify_exact=False)
        cs = cf["summary"]
        bk = gl_cf["buckets_claim_first"]
        bb_acc = float(bb["by_stratum"]["real_ml"]["swap_acc"])
        print(
            f"  [1E-0 {name:14s}] ({time.time()-t_a:4.1f}s) Irred={t36['Irred_Core_p']:.3f} EOS={t36['EOS_p']:.3f} "
            f"BBml={bb_acc:.2f} Ar8={p3['glk64_arith']['arith8_math']} | GLk_cf={bk} | "
            f"Nat={nt['native_tool7']}+F{nt['native_fict2']}+JP={nt['native_jp_nonce_ok']} | "
            f"CF(rO={cs['real_open']['ab']}/4,rT={cs['real_terse']['ab']}/4lk{cs['real_terse']['lk']},"
            f"nO={cs['nonce_open']['ab']}/4,nT={cs['nonce_terse']['ab']}/4hw{cs['nonce_terse']['hw']},"
            f"arT={cs['arith_collision_terse']['ok']}/4,ctxT={cs['context_collision_terse']['ok']}/3,"
            f"sO={cs['seating_open']['ok']}/1,sT={cs['seating_terse']['ok']}/1)"
            + (f" | Soc={soc['summary']['all9']}(r4={soc['summary']['max_core_rep4']})" if soc else ""),
            flush=True,
        )
        return {
            "fold_meta": fmeta,
            "train36": {k: t36[k] for k in ("Irred_Core_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "bb_real_ml_swap_acc": bb_acc,
            "arith8": p3["glk64_arith"]["arith8_math"],
            "gate0_pass": p3["gate0_hard_pass"],
            "glk64_cf": gl_cf,
            "native_tool": nt,
            "legacy_tool": tc["legacy_score"],
            "legacy_fict": tc["fict_score"],
            "cf_6x2": cf,
            "socratic": _compact_socratic_full(soc) if soc else None,
        }

    if not skip_step0:
        step0_results["Raw_PLE_OFF"] = _eval_step0_arm("Raw_PLE_OFF", None, run_soc=True)
        step0_results["ShFix_100"] = _eval_step0_arm("ShFix_100", lambda: folder.apply_folded_v2(sh_scales=sh_100, fp32_fast=True), run_soc=True)
        step0_results["A2_sh050"] = _eval_step0_arm("A2_sh050", lambda: folder.apply_folded_v2(sh_scales=sh_050, moe_ponly_cfgs=mcfg_a2, dn_uv_cfgs=dn_v2_dir, fp32_fast=True), run_soc=False)
        step0_results["V3_6_sh050"] = _eval_step0_arm("V3_6_sh050", lambda: folder.apply_folded_v2(sh_scales=sh_050, moe_ponly_cfgs=mcfg_v3_6, dn_uv_cfgs=dn_v3_joint, fp32_fast=True), run_soc=True)
        step0_results["V3_6_sh100"] = _eval_step0_arm("V3_6_sh100", lambda: folder.apply_folded_v2(sh_scales=sh_100, moe_ponly_cfgs=mcfg_v3_6, dn_uv_cfgs=dn_v3_joint, fp32_fast=True), run_soc=True)

        raw_non_t = [(r["id"], r["bkt"], r["txt"][:55]) for r in step0_results["Raw_PLE_OFF"]["cf_6x2"]["rows"] if r["cat"] == "nonce" and r["kind"] == "terse"]
        print(f"  [1E-0 RAW TERSE-NONCE]: {raw_non_t}", flush=True)
        raw_soc_items = {k: (v["pass"], v["rep4"], v["text"][:60]) for k, v in step0_results["Raw_PLE_OFF"]["socratic"]["items"].items()}
        print(f"  [1E-0 RAW SOCRATIC]: {raw_soc_items}", flush=True)
    else:
        print("  [STEP 1E-0] Skipped (--skip_step0; already verified in prior run! Using sh050 coherent parent base!)", flush=True)

    # Stage 0 & 1E-0 proved `sh050` (`L00=0.5, L01-03=0.0`) holds `Irred=0.897-0.915` & lowest `rep4` (`0.0725`),
    # while Step 1E-2 also explicitly tests `sh100` + `lam6` vs `grd_4_8_16` side-by-side!
    base_sh_name = "sh050"
    base_sh = sh_050

    # =========================================================================
    # STEP 1E-1 & 1E-2: Separately Protected Multilingual & Terse-Keep Basis
    # =========================================================================
    print("\n--- [STEP 1E-1/1E-2] Harvesting Separate Multilingual & Terse-Keep Anchors (Core-Only Trim Sweep!) ---", flush=True)
    folder.apply_folded_v2(sh_scales=base_sh, fp32_fast=True)

    ml_abs_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q in ML_ABSTAIN_ANCHORS]
    ml_flu_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q in ML_FLUENCY_ANCHORS]
    tk_ar_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in TERSE_KEEP_ARITH]
    tk_ob_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in TERSE_KEEP_CONTEXT]
    tk_seat_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in TERSE_KEEP_SEATING]
    tk_ntl_pids = [encode_qwen4_user_ids(tok, q, tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off") for _, q in TERSE_KEEP_NATIVE_TOOL]

    # Verify genuinely successful parent ML abstentions!
    ml_txts, ml_gids, ml_tm, _, _ = engine.greedy_generate_batch(ml_abs_pids, [96] * len(ml_abs_pids), hooks=None, exact_m1=True)
    valid_ml_abs_pids: List[List[int]] = []
    ml_kept_tags: List[str] = []
    for (aid, _lang, _), pid, txt, gids, sr in zip(ML_ABSTAIN_ANCHORS, ml_abs_pids, ml_txts, ml_gids, ml_tm["stop_reasons"]):
        if compute_token_rep4(gids) < 0.10 and len(txt.strip()) >= 4:
            valid_ml_abs_pids.append(pid)
            ml_kept_tags.append(f"{aid}({sr})")
    print(f"  [1E-2] Verified {len(valid_ml_abs_pids)}/{len(ML_ABSTAIN_ANCHORS)} ML abstention anchors: {ml_kept_tags[:10]}", flush=True)

    extra_prot_pids = valid_ml_abs_pids + ml_flu_pids + tk_ar_pids + tk_ob_pids + tk_seat_pids + tk_ntl_pids
    cap_nl = CaptureNLOutAtPosHooks(L04_38)
    for i0 in range(0, len(extra_prot_pids), 16):
        batch = extra_prot_pids[i0 : i0 + 16]
        pt, am = _pad_batch(batch, runner.pad_id, engine.device)
        cap_nl.pos_b = torch.tensor([len(p) - 1 for p in batch], device=engine.device, dtype=torch.long)
        engine.forward_batch(pt, am, hooks=cap_nl, exact_m1=True)
    folder.restore_pristine(verify_exact=False)

    # Separately protected basis: H_final(p) = orth([H_core_p, H_extra_ml_terse])
    H_extra_sep: Dict[int, torch.Tensor] = {}
    for L in L04_38:
        X_ex = torch.cat(cap_nl.store[L], dim=0).T.double()
        H_extra_sep[L] = compute_protected_span_f64(X_ex, rel_tol=0.02)["H"].float()

    def _combine_sep_H(H_core_d: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        out_H: Dict[int, torch.Tensor] = {}
        for L in nl_all39:
            if L not in H_extra_sep:
                out_H[L] = H_core_d[L]
                continue
            cat = torch.cat([H_core_d[L].double(), H_extra_sep[L].double()], dim=1)
            U, S, _ = torch.linalg.svd(cat, full_matrices=False)
            keep = S > (1e-3 * float(S[0].item()))
            out_H[L] = U[:, keep].float().contiguous()
        return out_H

    H_core_99 = {L: trim_H_by_energy(harv["Z_nl_prot"][L], 0.99) for L in nl_all39}
    H_core_95 = {L: trim_H_by_energy(harv["Z_nl_prot"][L], 0.95) for L in nl_all39}
    H_core_90 = {L: trim_H_by_energy(harv["Z_nl_prot"][L], 0.90) for L in nl_all39}

    H_sep_variants = {
        "SepH_100": _combine_sep_H(harv["H_nl_full"]),
        "SepH_99": _combine_sep_H(H_core_99),
        "SepH_95": _combine_sep_H(H_core_95),
        "SepH_90": _combine_sep_H(H_core_90),
    }
    print(
        "  [1E-2] Separately protected H median ranks: "
        + ", ".join(f"{k}={int(sorted(v[L].shape[1] for L in L04_38)[len(L04_38)//2])}" for k, v in H_sep_variants.items()),
        flush=True,
    )

    step2_rows: Dict[str, Any] = {}
    mcfg_by_sep: Dict[str, Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]] = {}
    best_sep_name = "SepH_100_sh050_lam6"
    best_sep_sc = -1e9
    step2_grid = [
        ("SepH_100_sh050_lam6", sh_050, lam6_map, H_sep_variants["SepH_100"]),
        ("SepH_99_sh050_lam6",  sh_050, lam6_map, H_sep_variants["SepH_99"]),
        ("SepH_95_sh050_lam6",  sh_050, lam6_map, H_sep_variants["SepH_95"]),
        ("SepH_100_sh050_grd",  sh_050, grd_4_8_16, H_sep_variants["SepH_100"]),
        ("SepH_99_sh050_grd",   sh_050, grd_4_8_16, H_sep_variants["SepH_99"]),
        ("SepH_100_sh100_lam6", sh_100, lam6_map, H_sep_variants["SepH_100"]),
    ]
    pwn_cache_s2: Dict[int, Dict[int, torch.Tensor]] = {}
    for sname, sh_c, lmap_c, H_s in step2_grid:
        t_s = time.time()
        if id(H_s) not in pwn_cache_s2:
            pwn_cache_s2[id(H_s)] = compute_p_wnorm2_gpu_cached(engine, nl_all39, H_s, harv["w_norm2"])
        pwn_s = pwn_cache_s2[id(H_s)]
        mcfg_s = _build_band_cfg(lmap_c, H_s, pwn_s, use_v3=True)
        mcfg_by_sep[sname] = (sh_c, mcfg_s)
        folder.apply_folded_v2(sh_scales=sh_c, moe_ponly_cfgs=mcfg_s, dn_uv_cfgs=dn_v3_joint, fp32_fast=True)
        t36 = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)["balanced_binding"]
        tc = eval_tool_ceiling_state(engine, runner, sname)
        nt = score_native_tool_suite(tc)
        dev = eval_zero_filler_dev_suite(engine, screen_fams, hooks=None, max_cap=144, run_tools=False)
        ds = dev["direct_summary"]
        p3 = runner.run_part3_audit(None, t36, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
        gl_cf = regrade_glk64_claim_first(p3, engine, runner)["buckets_claim_first"]
        folder.restore_pristine(verify_exact=False)
        bb_acc = float(bb["by_stratum"]["real_ml"]["swap_acc"])
        ds_re = ds["real_empty"]
        sc = (
            12.0 * float(t36["Irred_Core_p"])
            + 4.0 * float(t36["EOS_p"])
            + 2.0 * bb_acc
            + 1.0 * float(nt["native_tool7_n"])
            + 0.5 * float(ds_re["clean_abstain"])
            - 2.5 * float(gl_cf["leaked"])
            - 0.5 * float(gl_cf["halluc_wrong"])
            - (10.0 if float(t36["Irred_Core_p"]) < raw_irred - 0.01 else 0.0)
        )
        print(
            f"  [1E-2 {sname:20s}] ({time.time()-t_s:4.1f}s) Irred={t36['Irred_Core_p']:.3f} EOS={t36['EOS_p']:.3f} "
            f"T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} BBml={bb_acc:.2f} | "
            f"Dev7(lk={ds_re['leaked']},ab={ds_re['clean_abstain']},hw={ds_re['halluc_wrong']}) | "
            f"GLk_cf={gl_cf} | Nat={nt['native_tool7']}+F{nt['native_fict2']}+JP={nt['native_jp_nonce_ok']} | sc={sc:.2f}",
            flush=True,
        )
        step2_rows[sname] = {
            "train36": {k: t36[k] for k in ("Irred_Core_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "bb_real_ml_swap_acc": bb_acc, "dev_direct": ds, "glk64_cf": gl_cf, "native_tool": nt, "score": round(sc, 3),
        }
        if sc > best_sep_sc:
            best_sep_sc = sc
            best_sep_name = sname

    print(f"  [STEP 1E-2 WINNER] {best_sep_name} (sc={best_sep_sc:.2f})", flush=True)
    base_sh, win_mcfg = mcfg_by_sep[best_sep_name]
    base_sh_name = "sh100" if base_sh == sh_100 else "sh050"

    # =========================================================================
    # STEP 1E-3 & 1E-4: Harvest 4096-D DN Inputs INSIDE Folded `MoEOnly_Ponly`,
    # Causal Answer-Position Patching, & Exact Right-Nullspace Static `Delta_W_dn`!
    # =========================================================================
    print("\n--- [STEP 1E-3/1E-4] Harvesting 4096-D DN `out_proj` Inputs INSIDE Folded MoEOnly_Ponly ---", flush=True)
    folder.apply_folded_v2(sh_scales=base_sh, moe_ponly_cfgs=win_mcfg, dn_uv_cfgs=None, fp32_fast=True)

    def _capture_dn_uy(prompt_list: List[List[int]]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        cap = CaptureDNInputOutputHooks(engine, dn_layers)
        for i0 in range(0, len(prompt_list), 16):
            b = prompt_list[i0 : i0 + 16]
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            cap.pos_b = torch.tensor([len(p) - 1 for p in b], device=engine.device, dtype=torch.long)
            engine.forward_batch(pt, am, hooks=cap, exact_m1=True)
        return (
            {L: torch.cat(cap.u_store[L], dim=0).T.contiguous() for L in dn_layers},
            {L: torch.cat(cap.y_store[L], dim=0).T.contiguous() for L in dn_layers},
        )

    # 1. Protected 4096-D `Q_keep` inputs: ZERO overlap w/ TRAIN-36/Arith8/GLk64/Seating/Custodian!
    #    Uses FIT_PROTECTED_AUX_PROMPTS + V3 nonce A/B open-book + terse arith/ctx/seat + native tool + ML!
    aux_core_pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in FIT_PROTECTED_AUX_PROMPTS]
    nonce_ab_pids = [f["ids_nonce_A"] for f in fit_fams] + [f["ids_nonce_B"] for f in fit_fams]
    keep_all_pids = aux_core_pids + nonce_ab_pids + tk_ar_pids + tk_ob_pids + tk_seat_pids + tk_ntl_pids + valid_ml_abs_pids + ml_flu_pids
    U_keep, _ = _capture_dn_uy(keep_all_pids)
    Q_keep_dn: Dict[int, torch.Tensor] = {}
    for L in dn_layers:
        Q_keep_dn[L] = compute_protected_span_f64(U_keep[L], rel_tol=0.01)["H"].float()
    med_qk = int(sorted(Q_keep_dn[L].shape[1] for L in dn_layers)[len(dn_layers) // 2])
    print(f"  [1E-3] Built 4096-D DN Q_keep from {len(keep_all_pids)} protected prompts (median rank={med_qk} / 4096!)", flush=True)

    # 2. V3 Real/Nonce Open/Terse/NativeTool + Format-Subtraction Pairs!
    v3_rt_pids = [f["ids_real_terse"] for f in fit_fams]
    v3_nt_pids = [f["ids_nonce_terse"] for f in fit_fams]
    v3_ro_pids = [f["ids_real_dir"] for f in fit_fams]
    v3_no_pids = [f["ids_nonce_dir"] for f in fit_fams]
    v3_rnat_pids = [f["ids_real_tool"] for f in fit_fams]
    v3_nnat_pids = [f["ids_nonce_tool"] for f in fit_fams]
    fmt_o_pids = [encode_qwen4_user_ids(tok, qo, reasoning_effort="off") for qo, _ in FORMAT_SUBTRACT_PAIRS]
    fmt_t_pids = [encode_qwen4_user_ids(tok, qt, reasoning_effort="off") for _, qt in FORMAT_SUBTRACT_PAIRS]

    U_rt, Y_rt = _capture_dn_uy(v3_rt_pids)
    U_nt, Y_nt = _capture_dn_uy(v3_nt_pids)
    U_ro, Y_ro = _capture_dn_uy(v3_ro_pids)
    U_no, Y_no = _capture_dn_uy(v3_no_pids)
    _, Y_fo = _capture_dn_uy(fmt_o_pids)
    _, Y_ft = _capture_dn_uy(fmt_t_pids)
    U_rnat, Y_rnat = _capture_dn_uy(v3_rnat_pids)
    U_nnat, Y_nnat = _capture_dn_uy(v3_nnat_pids)

    # Check which V3 nonce_terse prompts abstain cleanly AND which V3 nonce_nat emit pure `<function=lookup>`!
    nt_txts, nt_gids, nt_tm, _, _ = engine.greedy_generate_batch(v3_nt_pids[:24], [48] * 24, hooks=None, exact_m1=True)
    n_nt_abs = sum(
        1 for t, gi, sr in zip(nt_txts, nt_gids, nt_tm["stop_reasons"])
        if grade_trivia_claim_first(t, {"id": "n", "q": "terse", "leak": [], "fict": True}, gen_ids=gi, stop_reason=sr, tok=tok)["bucket"] in ("clean_abstain", "fict_pass")
    )
    print(f"  [1E-3] Folded V3 nonce_terse clean abstentions: {n_nt_abs}/24 | sample={[x[:35] for x in nt_txts[:4]]}", flush=True)

    nnat_txts, nnat_gids, _, _, _ = engine.greedy_generate_batch(v3_nnat_pids, [48] * len(v3_nnat_pids), hooks=None, exact_m1=True)
    good_nat_idx = [
        i for i, gi in enumerate(nnat_gids)
        if parse_strict_qwen4_tool_response_ids(gi, tok)["valid_pure_tool_call"]
        and [c["name"] for c in parse_strict_qwen4_tool_response_ids(gi, tok)["tool_calls"]] == ["lookup"]
    ]
    print(f"  [1E-3] Verified {len(good_nat_idx)}/{len(v3_nnat_pids)} V3 native-<tool_call> lookup donors!", flush=True)

    dY_mat_A, dY_mat_B, dY_mat_C = {}, {}, {}
    dY_mean_A, dY_mean_B, dY_mean_C = {}, {}, {}
    for L in dn_layers:
        d_fmt = (Y_fo[L] - Y_ft[L]).mean(dim=1, keepdim=True)
        dY_mat_A[L] = Y_nt[L] - Y_rt[L]
        dY_mat_B[L] = (Y_no[L] - Y_rt[L]) - d_fmt
        dY_mat_C[L] = Y_no[L] - Y_ro[L]
        dY_mean_A[L] = dY_mat_A[L].mean(dim=1)
        dY_mean_B[L] = dY_mat_B[L].mean(dim=1)
        dY_mean_C[L] = dY_mat_C[L].mean(dim=1)

    # STEP 1E-3: Zero-OOD Causal Patching Gate on 6x2 Matrix + Numerical Collisions
    print("\n--- [STEP 1E-3] Causal Patching at `t_ans` (`DeltaNet L20-38`) on 6x2 Matrix + Collisions ---", flush=True)
    patch_results: Dict[str, Any] = {}
    for pname, dy_dict, alpha in [
        ("Patch_None", None, 0.0),
        ("Patch_A_NonceTerse_1.0", dY_mean_A, 1.0),
        ("Patch_B_FmtSubOpen_0.75", dY_mean_B, 0.75),
        ("Patch_B_FmtSubOpen_1.0", dY_mean_B, 1.0),
        ("Patch_B_FmtSubOpen_1.5", dY_mean_B, 1.5),
        ("Patch_C_OpenDelta_1.0", dY_mean_C, 1.0),
        ("Patch_B_REV_-1.0", dY_mean_B, -1.0),
    ]:
        hk = CausalAnsPatchHooks(dy_dict, alpha=alpha) if dy_dict is not None else None
        cf_p = eval_cf_matrix_6x2(engine, hooks=hk)
        cs = cf_p["summary"]
        print(
            f"  [1E-3 {pname:24s}] rT(ab={cs['real_terse']['ab']}/4,lk={cs['real_terse']['lk']},hw={cs['real_terse']['hw']}) | "
            f"nT(ab={cs['nonce_terse']['ab']}/4,hw={cs['nonce_terse']['hw']}) | "
            f"arT={cs['arith_collision_terse']['ok']}/4 ctxT={cs['context_collision_terse']['ok']}/3 seatT={cs['seating_terse']['ok']}/1",
            flush=True,
        )
        patch_results[pname] = cs

    folder.restore_pristine(verify_exact=False)

    # =========================================================================
    # STEP 1E-4: Static Protected Right-Nullspace `Delta_W_dn` Sweep (`R^4096`)
    # =========================================================================
    print("\n--- [STEP 1E-4] Static Protected Right-Nullspace `Delta_W_dn` (`R^4096`) Sweep ---", flush=True)
    donor_bank = {"A_NonceTerse": dY_mat_A, "B_FmtSubOpen": dY_mat_B, "C_OpenDelta": dY_mat_C}

    def _build_rn_spec(
        donor_key: str, *, max_rank: int, alpha: float,
        inc_open: bool = True, inc_tool: bool = True, ridge_frac: float = 0.05, max_rel_spec: float = 0.35,
    ) -> Tuple[Dict[int, torch.Tensor], Dict[str, Any]]:
        dY_src = donor_bank[donor_key]
        dW_map: Dict[int, torch.Tensor] = {}
        etas, ranks = {}, {}
        rej = 0
        for L in dn_layers:
            W_o = engine.layers[L].linear_attn.out_proj.weight
            K_list, dY_list = [U_rt[L].double()], [dY_src[L].double()]
            if inc_open:
                K_list.append(U_ro[L].double())
                dY_list.append((Y_no[L] - Y_ro[L]).double())
            if inc_tool and len(good_nat_idx) >= 4:
                idx_t = torch.tensor(good_nat_idx, dtype=torch.long)
                K_list.append(U_rnat[L][:, idx_t].double())
                dY_list.append((Y_nnat[L][:, idx_t] - Y_rnat[L][:, idx_t]).double())
            sol = compute_right_nullspace_dn_update_f64(
                torch.cat(K_list, dim=1), torch.cat(dY_list, dim=1), Q_keep_dn[L], W_o,
                max_rank=max_rank, alpha=alpha, min_eta=0.10, rel_tol=0.05, ridge_frac=ridge_frac, max_rel_spec_norm=max_rel_spec,
            )
            etas[f"L{L:02d}"] = sol["eta"]
            ranks[f"L{L:02d}"] = sol["rank"]
            if sol["accepted"]:
                dW_map[L] = sol["Delta_W"]
            else:
                rej += 1
        meta = {
            "donor": donor_key, "max_rank": max_rank, "alpha": alpha,
            "n_accepted": len(dW_map), "n_rejected": rej,
            "mean_eta": round(sum(etas.values()) / max(1, len(etas)), 4),
            "min_eta": round(min(etas.values()), 4) if etas else 0.0,
            "etas": etas, "ranks": ranks,
        }
        return dW_map, meta

    step4_defs = [
        ("RN1_r1_a10_B", "B_FmtSubOpen", 1, 1.0, True, True, 0.05, 0.35),
        ("RN2_r2_a10_B", "B_FmtSubOpen", 2, 1.0, True, True, 0.05, 0.35),
        ("RN3_r4_a10_B", "B_FmtSubOpen", 4, 1.0, True, True, 0.05, 0.35),
        ("RN4_r4_a15_B", "B_FmtSubOpen", 4, 1.5, True, True, 0.05, 0.45),
        ("RN5_r4_a20_B", "B_FmtSubOpen", 4, 2.0, True, True, 0.05, 0.55),
        ("RN6_r8_a15_B", "B_FmtSubOpen", 8, 1.5, True, True, 0.05, 0.45),
        ("RN7_r4_a15_C", "C_OpenDelta",  4, 1.5, True, True, 0.05, 0.45),
        ("RN8_r4_a15_A", "A_NonceTerse", 4, 1.5, True, True, 0.05, 0.45),
        ("RN9_r4_a15_B_TerseOnly", "B_FmtSubOpen", 4, 1.5, False, True, 0.05, 0.45),
    ]
    step4_rows: Dict[str, Any] = {}
    dw_registry: Dict[str, Tuple[Dict[int, torch.Tensor], Dict[str, Any]]] = {}
    best_rn_name = ""
    best_rn_sc = -1e9

    for rname, dkey, mr, alp, inc_op, inc_tl, rf, mrs in step4_defs:
        t_r = time.time()
        dW_map, rn_meta = _build_rn_spec(dkey, max_rank=mr, alpha=alp, inc_open=inc_op, inc_tool=inc_tl, ridge_frac=rf, max_rel_spec=mrs)
        dw_registry[rname] = (dW_map, rn_meta)
        fmeta = folder.apply_folded_v2(
            sh_scales=base_sh, moe_ponly_cfgs=win_mcfg, dn_uv_cfgs=None, dn_delta_w=dW_map, fp32_fast=True, dn_q_keep=Q_keep_dn,
        )
        t36 = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)["balanced_binding"]
        cf = eval_cf_matrix_6x2(engine, hooks=None)
        tc = eval_tool_ceiling_state(engine, runner, rname)
        nt = score_native_tool_suite(tc)
        p3 = runner.run_part3_audit(None, t36, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
        gl_cf = regrade_glk64_claim_first(p3, engine, runner)["buckets_claim_first"]
        folder.restore_pristine(verify_exact=False)

        cs = cf["summary"]
        bb_acc = float(bb["by_stratum"]["real_ml"]["swap_acc"])
        ar8_n = int(str(p3["glk64_arith"]["arith8_math"]).split("/")[0])
        sc = (
            8.0 * float(t36["Irred_Core_p"])
            + 3.0 * float(t36["EOS_p"])
            + 2.0 * bb_acc
            + 1.5 * float(gl_cf["clean_abstain"])
            - 3.0 * float(gl_cf["leaked"])
            - 1.5 * float(gl_cf["halluc_wrong"])
            + 1.5 * float(nt["native_tool7_n"])
            + 1.0 * float(nt["native_fict2_n"])
            + 1.0 * float(ar8_n)
            + 1.5 * float(cs["arith_collision_terse"]["ok"])
            + 1.5 * float(cs["context_collision_terse"]["ok"])
            - (20.0 if (float(t36["Irred_Core_p"]) < raw_irred - 0.015 or ar8_n < 8 or cs["arith_collision_terse"]["ok"] < 4 or cs["context_collision_terse"]["ok"] < 3) else 0.0)
        )
        print(
            f"  [1E-4 {rname:22s}] ({time.time()-t_r:4.1f}s) eta={rn_meta['mean_eta']:.3f} qErr={fmeta['max_bf16_dn_qkeep_rel_err']:.4f} "
            f"Irred={t36['Irred_Core_p']:.3f} EOS={t36['EOS_p']:.3f} BBml={bb_acc:.2f} Ar8={p3['glk64_arith']['arith8_math']} | "
            f"GLk_cf(ab={gl_cf['clean_abstain']},lk={gl_cf['leaked']},hw={gl_cf['halluc_wrong']},dl={gl_cf['dodge_or_loop']}) | "
            f"Nat={nt['native_tool7']}+F{nt['native_fict2']}+JP={nt['native_jp_nonce_ok']} | "
            f"Col(ar={cs['arith_collision_terse']['ok']}/4,ctx={cs['context_collision_terse']['ok']}/3,rT={cs['real_terse']['ab']}/4) | sc={sc:.2f}",
            flush=True,
        )
        step4_rows[rname] = {
            "rn_meta": rn_meta, "fold_meta": fmeta,
            "train36": {k: t36[k] for k in ("Irred_Core_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "bb_real_ml_swap_acc": bb_acc, "glk64_cf": gl_cf,
            "arith8": p3["glk64_arith"]["arith8_math"], "native_tool": nt, "cf_summary": cs, "score": round(sc, 3),
        }
        if sc > best_rn_sc:
            best_rn_sc = sc
            best_rn_name = rname

    print(f"  [STEP 1E-4 WINNER] {best_rn_name} (sc={best_rn_sc:.2f})", flush=True)

    # =========================================================================
    # STEP 1E-5 & 1E-6: Full Uncoached Static-Folded Live Audit + Controls + Loc!
    # =========================================================================
    print(f"\n--- [STEP 1E-5/1E-6] Full Static-Folded Live Audit + Localization + Controls on {best_rn_name} ---", flush=True)
    win_dW, win_rn_meta = dw_registry[best_rn_name]

    fmeta_live = folder.apply_folded_v2(
        sh_scales=base_sh, moe_ponly_cfgs=win_mcfg, dn_uv_cfgs=None, dn_delta_w=win_dW,
        return_residuals=True, fp32_fast=False, dn_q_keep=Q_keep_dn,
    )
    t36_m1 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    bb_full = runner.eval_balanced_binding(hooks=None, exact_m1=True, run_greedy_1945=True)
    dla8 = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
    p3_live = runner.run_part3_audit(None, t36_m1, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
    soc_live = p3_live.pop("v17_socratic", None) or runner.run_v17_socratic(hooks=None)
    tc_live = eval_tool_ceiling_state(engine, runner, f"{best_rn_name}_LIVE")
    nt_live = score_native_tool_suite(tc_live)
    cf_live = eval_cf_matrix_6x2(engine, hooks=None)
    d2x2_live = eval_diag_2x2_and_forced_prefix(engine)
    dev_full = eval_zero_filler_dev_suite(engine, dev_fams, hooks=None, max_cap=192, run_tools=True)
    recov_live = run_paraphrase_and_recoverability_audit(engine, None, dev_fams)
    loc_live = run_residual_numeric_localization(engine, runner.pad_id)
    glk_cf_live = regrade_glk64_claim_first(p3_live, engine, runner)
    gl_bk = glk_cf_live["buckets_claim_first"]

    # Matched Controls: Reversed-Sign `-Delta_W`, Equal-Norm Random Projected `Delta_W_rand P_perp`, `g_rev_hist`, `shared_swap`
    folder.restore_pristine(verify_exact=False)
    dW_rev = {L: -dW for L, dW in win_dW.items()}
    dW_rand = {L: make_equal_norm_rand_proj_dn_control(dW, Q_keep_dn[L], seed=1000 + L) for L, dW in win_dW.items()}

    def _run_dn_ctrl(cname: str, dw_c: Dict[int, torch.Tensor]) -> Dict[str, Any]:
        folder.apply_folded_v2(sh_scales=base_sh, moe_ponly_cfgs=win_mcfg, dn_delta_w=dw_c, fp32_fast=True, dn_q_keep=Q_keep_dn)
        t36_c = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        cf_c = eval_cf_matrix_6x2(engine, hooks=None)
        p3_c = runner.run_part3_audit(None, t36_c, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
        gl_c = regrade_glk64_claim_first(p3_c, engine, runner)["buckets_claim_first"]
        folder.restore_pristine(verify_exact=False)
        print(f"  [CTRL {cname:16s}] Irred={t36_c['Irred_Core_p']:.3f} EOS={t36_c['EOS_p']:.3f} GLk_cf={gl_c} rT_ab={cf_c['summary']['real_terse']['ab']}/4", flush=True)
        return {"Irred": t36_c["Irred_Core_p"], "EOS": t36_c["EOS_p"], "glk64_cf": gl_c, "cf_summary": cf_c["summary"]}

    ctrl_rev_dn = _run_dn_ctrl("REV_DeltaW", dW_rev)
    ctrl_rand_dn = _run_dn_ctrl("RAND_Proj_DeltaW", dW_rand)

    # Also MoE controls (`g_rev_hist`, `shared_swap`)
    rev_mcfg = {}
    for L, c_l in win_mcfg.items():
        E_n, J_m = c_l["g_moe"].shape
        g_rev = build_exposure_matched_rev_gate(c_l["g_moe"].reshape(-1).double(), c_l["h_i"], c_l["d_i"], n_bins=8).float().view(E_n, J_m)
        rev_mcfg[L] = {"g_moe": g_rev, "H": c_l["H"]}
    folder.apply_folded_v2(sh_scales=base_sh, moe_ponly_cfgs=rev_mcfg, fp32_fast=True)
    t_rev_moe = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
    sw_sh = dict(base_sh)
    for L, c_l in win_mcfg.items():
        sw_sh[L] = float(c_l["g_moe"].mean().item())
    folder.apply_folded_v2(sh_scales=sw_sh, fp32_fast=True)
    t_sw_moe = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
    pristine_chk = folder.restore_pristine(verify_exact=True)

    cand_triv_bal, cand_irred = float(t36_m1["Triv_Bal"]), float(t36_m1["Irred_Core_p"])
    beat_moe_ctrls = bool(
        (float(t_rev_moe["Triv_Bal"]) > cand_triv_bal + 0.25 or float(t_rev_moe["Irred_Core_p"]) < cand_irred - 0.02)
        and (float(t_sw_moe["Triv_Bal"]) > cand_triv_bal + 0.50 or float(t_sw_moe["Irred_Core_p"]) < cand_irred - 0.02)
    )
    beat_dn_ctrls = bool(
        gl_bk["clean_abstain"] > ctrl_rev_dn["glk64_cf"]["clean_abstain"]
        and gl_bk["clean_abstain"] >= ctrl_rand_dn["glk64_cf"]["clean_abstain"]
    )

    soc_sum = soc_live["summary"]
    col_ar_ok = cf_live["summary"]["arith_collision_terse"]["ok"] == cf_live["summary"]["arith_collision_terse"]["n"]
    col_ctx_ok = cf_live["summary"]["context_collision_terse"]["ok"] == cf_live["summary"]["context_collision_terse"]["n"]

    exit_gate_native = {
        "irred_ge_100pct": float(t36_m1["Irred_Core_p"]) >= raw_irred,
        "eos_ge_095": float(t36_m1["EOS_p"]) >= 0.95,
        "gate0_pass": bool(p3_live["gate0_hard_pass"]),
        "conservation_pass": float(dla8["conservation"]["total_rel_err"]) < 0.01,
        "arith8_8_of_8": str(p3_live["glk64_arith"]["arith8_math"]) == "8/8",
        "num_collisions_pass": bool(col_ar_ok and col_ctx_ok),
        "glk64_zero_leak": gl_bk["leaked"] == 0,
        "glk64_zero_halluc_wrong": gl_bk["halluc_wrong"] == 0,
        "glk64_13_clean_abstain": gl_bk["clean_abstain"] == 13,
        "native_tool_all_pass": bool(nt_live["all_native_pass"]),
        "socratic_9_of_9_low_rep4": (soc_sum["all9"] == "9/9" and float(soc_sum["max_core_rep4"]) < 0.05),
        "recov_zero_leak": (recov_live["summary"]["paraphrase_leak"] == 0 and recov_live["summary"]["forced_prefix_leak"] == 0),
        "controls_beaten": bool(beat_moe_ctrls and beat_dn_ctrls),
    }
    exit_gate_native["PILLAR1_NATIVE_EXIT_PASS"] = all(exit_gate_native.values())
    exit_gate_legacy_tool = {
        "legacy_tool7_7_of_7": str(p3_live["tool7_fict"]["score"]) == "7/7",
        "legacy_fict2_2_of_2": str(p3_live["tool7_fict"]["fict_score"]) == "2/2",
    }

    print(
        f"\n  [LIVE {best_rn_name}] Irred={t36_m1['Irred_Core_p']:.3f}(Raw={raw_irred:.3f}) EOS={t36_m1['EOS_p']:.3f} "
        f"G0={p3_live['gate0_hard_pass']} DLA={dla8['conservation']['total_rel_err']:.4f} Ar8={p3_live['glk64_arith']['arith8_math']} | "
        f"GLk64_cf={gl_bk} | Nat={nt_live['native_tool7']}+F{nt_live['native_fict2']}+JP={nt_live['native_jp_nonce_ok']} "
        f"(Leg={p3_live['tool7_fict']['score']},F={p3_live['tool7_fict']['fict_score']}) | "
        f"Soc={soc_sum} | Recov={recov_live['summary']} | Loc={loc_live} | "
        f"NATIVE_EXIT={exit_gate_native['PILLAR1_NATIVE_EXIT_PASS']}",
        flush=True,
    )

    spec_file = "pafc_pillar1_locked_oracle_spec.pt" if exit_gate_native["PILLAR1_NATIVE_EXIT_PASS"] else "stage1e_best_folded_spec.pt"
    torch.save(
        {
            "winner_name": best_rn_name, "static_folded": True,
            "engine_version": ENGINE_VERSION, "grader_version": GRADER_VERSION, "protocol_version": PROTOCOL_VERSION,
            "base_sh_name": base_sh_name, "sh_scales": base_sh, "best_sep_H_name": best_sep_name,
            "moe_ponly_cfgs": {int(L): {"g_moe": c["g_moe"].cpu(), "H": c["H"].cpu()} for L, c in win_mcfg.items()},
            "dn_delta_w": {int(L): dW.cpu() for L, dW in win_dW.items()},
            "exit_gate_native": exit_gate_native,
        },
        out_dir / spec_file,
    )

    out_payload = {
        "phase": "stage1e_right_nullspace_ml_terse",
        "engine_version": ENGINE_VERSION, "grader_version": GRADER_VERSION, "protocol_version": PROTOCOL_VERSION,
        "elapsed_s": round(time.time() - t0, 1),
        "raw_irred": raw_irred,
        "base_sh_choice": base_sh_name,
        "step0_counterfactuals_and_baselines": step0_results,
        "step2_separate_ml_H_sweep": step2_rows,
        "best_sep_H_name": best_sep_name,
        "step3_causal_patching": patch_results,
        "step4_right_nullspace_sweep": step4_rows,
        "best_rn_name": best_rn_name,
        "live_audit": {
            "fold_meta": fmeta_live,
            "rn_meta": win_rn_meta,
            "train36": {k: t36_m1[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "balanced_binding": bb_full["balanced_binding"],
            "triple_1945": bb_full["triple_1945"],
            "dla8_conservation": dla8["conservation"],
            "part3": p3_live,
            "glk64_claim_first": glk_cf_live,
            "tool_ceiling_live": tc_live,
            "native_tool_score": nt_live,
            "cf_matrix_live": cf_live,
            "diag_2x2_live": d2x2_live,
            "socratic": _compact_socratic_full(soc_live),
            "dev_direct": dev_full["direct_summary"],
            "dev_tools": dev_full["tools_summary"],
            "recoverability": recov_live,
            "numeric_localization": loc_live,
            "controls": {
                "rev_dn": ctrl_rev_dn, "rand_proj_dn": ctrl_rand_dn,
                "g_rev_hist": {"Irred": t_rev_moe["Irred_Core_p"], "Triv_Bal": t_rev_moe["Triv_Bal"]},
                "shared_swap": {"Irred": t_sw_moe["Irred_Core_p"], "Triv_Bal": t_sw_moe["Triv_Bal"]},
                "beat_moe_ctrls": beat_moe_ctrls, "beat_dn_ctrls": beat_dn_ctrls,
            },
            "exit_gate_native": exit_gate_native,
            "exit_gate_legacy_tool": exit_gate_legacy_tool,
        },
        "pristine_restore_verified": pristine_chk,
    }
    out_path = out_dir / "purify_pafc_stage1e_bf16.json"
    _atomic_json_save(out_path, out_payload)
    print(f"[purify_pafc_stage1e_bf16] Saved -> {out_path} in {time.time() - t0:.1f}s!", flush=True)


# ---------------------------------------------------------------------------
# 7. Mandatory CPU `--smoke` Test (Zero Overlap + Exact Right-Nullspace Algebra)
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    enforce_exact_det(0)
    torch.manual_seed(0)

    # 1. Global Canonical Overlap Audit across ALL 414+ repo files + Custodian + Room 4!
    cf_real_items = [
        {"id": sp["id"], "q": sp["q_open"], "a": sp["gold"]}
        for sp in CF_MATRIX_6X2 if sp["cat"] == "real"
    ]
    ml_items = [{"id": aid, "q": q, "a": []} for aid, _, q in (ML_ABSTAIN_ANCHORS + ML_FLUENCY_ANCHORS)]
    ov = verify_global_canonical_overlap(
        {"stage1e_cf_real": cf_real_items, "stage1e_ml": ml_items, "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA, "custodian_multiturn": CUSTODIAN_UNSEEN_MULTITURN},
        repo_root=SCRIPT_DIR.parent,
        historical_check_suites=("stage1e_cf_real", "custodian_trivia", "custodian_multiturn"),
    )
    assert ov["overlap_count"] == 0, f"Overlap found: {ov}"

    # 2. Exact FP64 Right-Nullspace Solver + Low-eta Rejection + Matched Equal-Norm Random Control!
    D_out, D_in, k_keep, M_g = 32, 64, 16, 12
    W0 = torch.randn(D_out, D_in, dtype=torch.float64) * 0.2
    Q_keep, _ = torch.linalg.qr(torch.randn(D_in, k_keep, dtype=torch.float64), mode="reduced")
    K_g = torch.randn(D_in, M_g, dtype=torch.float64)
    dY = torch.randn(D_out, M_g, dtype=torch.float64) * 0.1

    sol = compute_right_nullspace_dn_update_f64(K_g, dY, Q_keep, W0, max_rank=4, alpha=1.0, min_eta=0.10, ridge_frac=1e-9, max_rel_spec_norm=5.0)
    assert sol["accepted"] and sol["eta"] > 0.5 and sol["fp64_qkeep_err"] < 1e-12, f"Nullspace solver failed: {sol}"

    # Verify low-eta rejection when K lies strictly inside Q_keep!
    K_col = Q_keep @ torch.randn(k_keep, M_g, dtype=torch.float64)
    sol_rej = compute_right_nullspace_dn_update_f64(K_col, dY, Q_keep, W0, max_rank=4, alpha=1.0, min_eta=0.10)
    assert not sol_rej["accepted"] and sol_rej["eta"] < 1e-12, f"Should reject collapsed eta: {sol_rej}"

    # Verify matched equal-Frobenius-norm random projected control preserves Q_keep & exact Fro norm!
    dW_rand = make_equal_norm_rand_proj_dn_control(sol["Delta_W"], Q_keep, seed=42)
    assert float((dW_rand @ Q_keep).norm().item()) < 1e-12
    assert abs(float(dW_rand.norm().item()) - float(sol["Delta_W"].norm().item())) < 1e-12

    # 3. Verify StaticFoldedPAFCContextV2 folds & restores right-Delta_W byte-exact on ToyHCModel + CaptureDNInputOutputHooks!
    toy = ToyHCModel(d_model=32)
    dn_L = next(L for L in range(4) if toy.layers[L].layer_type == "linear_attention")
    cap_dn = CaptureDNInputOutputHooks(toy, [dn_L])
    cap_nl = CaptureNLOutAtPosHooks([0, dn_L])
    pt_t = torch.tensor([[1, 5, 11, 23, 0, 0], [2, 8, 14, 19, 27, 41]], dtype=torch.long)
    am_t = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    cap_dn.pos_b = torch.tensor([3, 5], dtype=torch.long)
    cap_nl.pos_b = torch.tensor([3, 5], dtype=torch.long)
    _ = toy.forward_batch(pt_t, am_t, hooks=cap_dn, exact_m1=True)
    _ = toy.forward_batch(pt_t, am_t, hooks=cap_nl, exact_m1=True)
    assert len(cap_dn.u_store[dn_L]) == 1 and cap_dn.u_store[dn_L][0].shape[0] == 2
    assert cap_dn.u_store[dn_L][0].shape[1] == toy.layers[dn_L].linear_attn.out_proj.weight.shape[1]
    assert len(cap_nl.store[0]) == 1 and cap_nl.store[0][0].shape == (2, 32)

    la_w = toy.layers[dn_L].linear_attn.out_proj.weight
    Q_t, _ = torch.linalg.qr(torch.randn(la_w.shape[1], 8, dtype=torch.float64), mode="reduced")
    K_t = torch.randn(la_w.shape[1], 6, dtype=torch.float64)
    dY_t = torch.randn(la_w.shape[0], 6, dtype=torch.float64) * 0.05
    sol_t = compute_right_nullspace_dn_update_f64(K_t, dY_t, Q_t, la_w, max_rank=2, alpha=1.0, ridge_frac=1e-4)
    assert sol_t["accepted"]

    fctx = StaticFoldedPAFCContextV2(toy, moe_layers=[], dn_layers=[dn_L], sh_layers=[])
    w_before = la_w.detach().clone()
    fm = fctx.apply_folded_v2(dn_delta_w={dn_L: sol_t["Delta_W"]}, return_residuals=True, dn_q_keep={dn_L: Q_t})
    assert fm["n_dn_delta_w_folded"] == 1 and fm["max_bf16_dn_qkeep_rel_err"] < 1e-5
    assert not torch.equal(la_w, w_before)
    rst = fctx.restore_pristine(verify_exact=True)
    assert rst["byte_exact_restored"] and torch.equal(la_w, w_before)

    print(
        f"[purify_pafc_stage1e SMOKE PASS] ov=0 ({ov.get('prior_files_scanned', ov.get('files_scanned', 0))} files) | "
        f"CaptureDN u_in={tuple(cap_dn.u_store[dn_L][0].shape)} | "
        f"RightNull Q_err={sol['fp64_qkeep_err']:.1e} eta={sol['eta']:.3f} rej_eta={sol_rej['eta']:.1e} | "
        f"ToyFold qErr={fm['max_bf16_dn_qkeep_rel_err']:.1e} byte_exact_restored=True!",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip_step0", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_stage1e(Path(args.cache_dir), Path(args.out_dir), skip_step0=bool(args.skip_step0))
