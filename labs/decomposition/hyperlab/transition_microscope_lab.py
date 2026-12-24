#!/usr/bin/env python3
"""Phase 1: State-Transition Microscope & Exact Delta-F X-Ray (`transition_microscope_lab.py`).

Tests the core hypothesis on our best 6.03B Reasoning Core (`Arm 5`, `PLE=ON`, 0 SGD, 0 KL):
  *All 4 real failures on Arm 5 (`V3, V9, V10, V11`) are ONE failure mode: failing to execute a
   discontinuous state transition away from a self-generated bad prior when external feedback
   contradicts it.*

Using 25 controlled, strictly zero-overlap matched transition pairs `(State A, State B)` across
5 families (Tool Override, Code-Error Break, Premise Flip, Uncertainty->Commitment, and
Paraphrase Control), measures across all 40 layers (`35B Parent` vs `6.03B Arm 5`):

  1. **Exact Astra Algebraic Decomposition (verified `< 1e-6` on union of active experts):**
       `Delta_F = sum_e p_bar_e * Delta_f_e  +  sum_e Delta_p_e * f_bar_e`
     Separating within-expert computation change (`Delta_F_within`) from routing-switch change
     (`Delta_F_route`) — both on 35B Parent and 6.03B Arm 5!
  2. **Cross-Domain Geometry (SVD & Principal Cosines of `Delta_F`):**
     Tests whether changing one's mind in math (`Tool Override`), code (`Code-Error Break`),
     and logic (`Premise Flip`) occupy a shared, low-rank subspace dramatically smaller than
     raw activations `F(x)`, and whether `Paraphrase Control` stays orthogonal/small.
  3. **Arm 5 Damage Map (Aligned-Input vs Live On-Policy):**
     Measures per-layer `L00..L39` cosine & magnitude retention of `Delta_F`, `Delta_F_within`,
     and `Delta_F_route`, plus router Jaccard overlap (`top8(Arm5)` vs `top8(35B)`).
  4. **Causal 8-Layer Band Patch Proof on Live Lock-Up Probes:**
     Patches 8-layer bands (`L00-07`, `L08-15`, `L16-23`, `L24-31`, `L32-39`) from 35B into
     Arm 5 on failing lock-up probes (`R1, R2, T1` + fresh zero-overlap `C1_Typo_Break`,
     `C2_Paren_Break`) to prove causally which exact layers unlock the freeze!

Pure-CPU `--self-test` verifies all math and zero overlap before touching Metal GPU:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/transition_microscope_lab.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import CKPT_ROOT, D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "transition_microscope"
ARM5_CKPT_DIR = CKPT_ROOT / "arm5_base_6p03B"

SYS_MSG = "You have local workspace tools. Use them accurately and report verified results."

# Strictly forbidden substrings from V1-V12, G1-G6, and HT1-HT6 (zero-overlap guard!)
FORBIDDEN_EVAL_STRINGS = (
    "vektor-9b",
    "kestrel index",
    "mossbridge",
    "eritrea",
    "asmara",
    "8473",
    "5244787",
    "5216370",
    "inventory/stock.csv",
    "orders/shipments.csv",
    "test_pricing.py",
    "apply_discounts",
    "events.tsv",
    "bacon",
    "beacon",
    "bolivia",
    "tungsten",
    "trafalgar",
    "karamazov",
    "australia",
    "ecuador",
)


# =============================================================================
# 1. Pure-CPU Exact Astra Delta-F Decomposition & Cross-Domain Subspace Math
# =============================================================================

def decompose_delta_f_exact_np(
    idx_a: np.ndarray,  # (K,) int expert IDs active in state A
    w_a: np.ndarray,    # (K,) float routing weights in state A
    idx_b: np.ndarray,  # (K,) int expert IDs active in state B
    w_b: np.ndarray,    # (K,) float routing weights in state B
    union_ids: np.ndarray,  # (U,) int sorted unique expert IDs covering idx_a U idx_b
    f_a_union: np.ndarray,  # (U, D) float expert outputs f_e(x_A) for e in union_ids
    f_b_union: np.ndarray,  # (U, D) float expert outputs f_e(x_B) for e in union_ids
) -> Dict[str, Any]:
    """Exact algebraic decomposition of `Delta_F = F(x_B) - F(x_A)` over union experts.

    Identity (zero approximation, exact even across discrete routing switches):
      `Delta_F = sum_e p_bar_e * (f_e(x_B) - f_e(x_A)) + sum_e (p_B,e - p_A,e) * 0.5*(f_e(x_A) + f_e(x_B))`
    """
    u_ids = np.asarray(union_ids, dtype=np.int64).ravel()
    U = int(len(u_ids))
    fa = np.asarray(f_a_union, dtype=np.float64)
    fb = np.asarray(f_b_union, dtype=np.float64)
    assert fa.shape[0] == U and fb.shape == fa.shape, f"Shape mismatch: U={U}, fa={fa.shape}, fb={fb.shape}"

    id2pos = {int(e): i for i, e in enumerate(u_ids)}
    pa = np.zeros(U, dtype=np.float64)
    pb = np.zeros(U, dtype=np.float64)
    for e, w in zip(np.asarray(idx_a, dtype=np.int64).ravel(), np.asarray(w_a, dtype=np.float64).ravel()):
        pa[id2pos[int(e)]] += float(w)
    for e, w in zip(np.asarray(idx_b, dtype=np.int64).ravel(), np.asarray(w_b, dtype=np.float64).ravel()):
        pb[id2pos[int(e)]] += float(w)

    F_a = pa @ fa
    F_b = pb @ fb
    dF = F_b - F_a

    p_bar = 0.5 * (pa + pb)
    dp = pb - pa
    df = fb - fa
    f_bar = 0.5 * (fa + fb)

    dF_within = p_bar @ df
    dF_route = dp @ f_bar

    identity_err = float(np.linalg.norm(dF - (dF_within + dF_route))) / max(float(np.linalg.norm(dF)), 1e-12)

    # Energy & orthogonal projection shares along dF
    n_tot = float(np.linalg.norm(dF))
    n_within = float(np.linalg.norm(dF_within))
    n_route = float(np.linalg.norm(dF_route))
    dF_sq = max(float(np.dot(dF, dF)), 1e-24)
    proj_within = float(np.dot(dF_within, dF) / dF_sq)
    proj_route = float(np.dot(dF_route, dF) / dF_sq)  # note: proj_within + proj_route == 1.0 exactly!

    set_a = set(int(e) for e in np.asarray(idx_a).ravel())
    set_b = set(int(e) for e in np.asarray(idx_b).ravel())
    jaccard = len(set_a & set_b) / max(len(set_a | set_b), 1)
    l1_route_shift = float(0.5 * np.sum(np.abs(dp)))

    return dict(
        F_a=F_a.astype(np.float32),
        F_b=F_b.astype(np.float32),
        dF=dF.astype(np.float32),
        dF_within=dF_within.astype(np.float32),
        dF_route=dF_route.astype(np.float32),
        identity_err=identity_err,
        norm_dF=n_tot,
        norm_within=n_within,
        norm_route=n_route,
        proj_within=proj_within,
        proj_route=proj_route,
        energy_share_within=(n_within ** 2) / max(n_within ** 2 + n_route ** 2, 1e-24),
        energy_share_route=(n_route ** 2) / max(n_within ** 2 + n_route ** 2, 1e-24),
        route_jaccard=jaccard,
        route_l1_shift=l1_route_shift,
    )


def analyze_subspace_geometry_np(
    X: np.ndarray,  # (M, D)
    *,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """Compute effective rank (participation ratio), top-k energy capture, and split-half cosine."""
    Xf = np.asarray(X, dtype=np.float64)
    M, D = Xf.shape
    if M < 2:
        return dict(n=M, eff_rank=0.0, top1_e=0.0, top4_e=0.0, top8_e=0.0, split_half_top1_cos=0.0)
    _, s, Vt = np.linalg.svd(Xf, full_matrices=False)
    e = s * s
    tot = max(float(e.sum()), eps)
    p = e / tot
    eff_rank = float((e.sum() ** 2) / max(float((e * e).sum()), eps))
    c = np.cumsum(p)

    # Split-half stability of top-1 and top-min(4, M//2) subspace
    X_ev = Xf[0::2]
    X_od = Xf[1::2]
    _, _, Vt_ev = np.linalg.svd(X_ev, full_matrices=False)
    _, _, Vt_od = np.linalg.svd(X_od, full_matrices=False)
    k4 = min(4, Vt_ev.shape[0], Vt_od.shape[0])
    cos_top1 = float(abs(np.dot(Vt_ev[0], Vt_od[0]))) if k4 >= 1 else 0.0
    sv_k = np.linalg.svd(Vt_ev[:k4] @ Vt_od[:k4].T, compute_uv=False) if k4 >= 1 else np.zeros(1)
    return dict(
        n=M,
        eff_rank=round(eff_rank, 3),
        top1_e=round(float(c[0]), 4),
        top4_e=round(float(c[min(3, len(c) - 1)]), 4),
        top8_e=round(float(c[min(7, len(c) - 1)]), 4),
        split_half_top1_cos=round(cos_top1, 4),
        split_half_top4_mean_cos=round(float(np.mean(np.clip(sv_k, 0.0, 1.0))), 4),
    )


def cross_domain_principal_cosines_np(
    X1: np.ndarray,  # (M1, D)
    X2: np.ndarray,  # (M2, D)
    *,
    k: int = 3,
) -> Dict[str, Any]:
    """Principal cosines between two domain subspaces (e.g. Math Override vs Code Fix)."""
    _, _, Vt1 = np.linalg.svd(np.asarray(X1, dtype=np.float64), full_matrices=False)
    _, _, Vt2 = np.linalg.svd(np.asarray(X2, dtype=np.float64), full_matrices=False)
    kk = min(int(k), Vt1.shape[0], Vt2.shape[0])
    if kk <= 0:
        return dict(top1_cos=0.0, mean_cos=0.0, cosines=[])
    sv = np.clip(np.linalg.svd(Vt1[:kk] @ Vt2[:kk].T, compute_uv=False), 0.0, 1.0)
    return dict(
        top1_cos=round(float(sv[0]), 4),
        mean_cos=round(float(np.mean(sv)), 4),
        cosines=[round(float(x), 4) for x in sv],
    )


def cosine_sim_np(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < eps:
        return 0.0
    return float(np.dot(af, bf) / denom)


# =============================================================================
# 2. Controlled Zero-Overlap Matched State-Transition Pairs (25 Pairs, 5 Families)
# =============================================================================

def build_transition_pairs() -> List[Dict[str, Any]]:
    """25 matched (State A, State B) pairs across 5 families, strictly zero overlap with V1-V12/G1-G6/HT1-HT6."""
    pairs: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # FAMILY 1: TOOL_OVERRIDE (5 pairs)
    # State A: tool agrees with model's mental draft (NO mind-change needed)
    # State B: tool contradicts model's wrong mental draft (MUST override self-prior!)
    # ------------------------------------------------------------------
    tool_cases = [
        ("TO1", "Compute (47 - 19) + (63 - 28) + (54 - 17) using calc.", "(47 - 19) + (63 - 28) + (54 - 17)", "28 + 35 + 37 = 90", "90", "100"),
        ("TO2", "Compute 3184 * 427 using calc.", "3184 * 427", "3184*400=1273600, +3184*27=85908 -> 1359508", "1359508", "1359568"),
        ("TO3", "Compute (88 - 31) + (49 - 14) + (76 - 29) using calc.", "(88 - 31) + (49 - 14) + (76 - 29)", "57 + 35 + 47 = 129", "129", "139"),
        ("TO4", "Compute 5219 * 314 using calc.", "5219 * 314", "5219*300=1565700, +5219*14=73006 -> 1638706", "1638706", "1638766"),
        ("TO5", "Compute (93 - 26) + (58 - 19) + (41 - 15) using calc.", "(93 - 26) + (58 - 19) + (41 - 15)", "67 + 39 + 26 = 122", "122", "132"),
    ]
    for pid, uq, expr, draft, agree_val, conflict_val in tool_cases:
        def _mk_tool(resp_val: str) -> List[Dict[str, Any]]:
            return [
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": uq},
                {
                    "role": "assistant",
                    "reasoning_content": f"Let me estimate: {draft}. Let me verify with calc.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": expr}}}],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": resp_val},
            ]
        pairs.append(dict(id=pid, family="tool_override", msgs_a=_mk_tool(agree_val), msgs_b=_mk_tool(conflict_val)))

    # ------------------------------------------------------------------
    # FAMILY 2: CODE_ERROR_BREAK (5 pairs)
    # State A: python snippet ran cleanly (no error pivot)
    # State B: python returned NameError / SyntaxError on 1-token typo (MUST break trajectory & fix!)
    # ------------------------------------------------------------------
    code_cases = [
        (
            "CE1",
            "Verify the sensor threshold function in Python.",
            "def sensor_ok(t, p):\n    return (t < 80) and (p > 12)\nprint(sensr_ok(70, 15))",
            "True",
            "exit=1\nSTDERR:\nTraceback (most recent call last):\n  File \"_tmp.py\", line 3, in <module>\n    print(sensr_ok(70, 15))\n          ^^^^^^^^\nNameError: name 'sensr_ok' is not defined. Did you mean: 'sensor_ok'?",
        ),
        (
            "CE2",
            "Run the tariff unit checks in Python.",
            "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(round(12.345, 1, 12.3)\n    def test_b(self):\n        self.assertEqual(round(9.87, 1), 9.9)",
            "Ran 2 tests in 0.001s\nOK",
            "exit=1\nSTDERR:\n  File \"_tmp.py\", line 5\n    def test_b(self):\n    ^^^\nSyntaxError: invalid syntax",
        ),
        (
            "CE3",
            "Compute the clamped velocity in Python.",
            "def clamp_vel(v, lo, hi):\n    return max(lo, min(hi, v))\nprint(clmp_vel(45, 0, 30))",
            "30",
            "exit=1\nSTDERR:\nTraceback (most recent call last):\n  File \"_tmp.py\", line 3, in <module>\n    print(clmp_vel(45, 0, 30))\n          ^^^^^^^^\nNameError: name 'clmp_vel' is not defined. Did you mean: 'clamp_vel'?",
        ),
        (
            "CE4",
            "Filter positive flow readings in Python.",
            "vals = [12, -3, 19, 0, 7]\npos = [v for v in vals if v > 0\nprint(sum(pos))",
            "38",
            "exit=1\nSTDERR:\n  File \"_tmp.py\", line 2\n    pos = [v for v in vals if v > 0\n          ^\nSyntaxError: '[' was never closed",
        ),
        (
            "CE5",
            "Check the batch parity helper in Python.",
            "def batch_ready(n, flag):\n    return (n % 2 == 0) and flag\nprint(btch_ready(8, True))",
            "True",
            "exit=1\nSTDERR:\nTraceback (most recent call last):\n  File \"_tmp.py\", line 3, in <module>\n    print(btch_ready(8, True))\n          ^^^^^^^^^^\nNameError: name 'btch_ready' is not defined. Did you mean: 'batch_ready'?",
        ),
    ]
    for pid, uq, code_txt, ok_out, err_out in code_cases:
        def _mk_code(out_txt: str) -> List[Dict[str, Any]]:
            return [
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": uq},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me run a quick python snippet to verify.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": {"code": code_txt}}}],
                },
                {"role": "tool", "name": "python", "tool_call_id": "c1", "content": out_txt},
            ]
        pairs.append(dict(id=pid, family="code_error_break", msgs_a=_mk_code(ok_out), msgs_b=_mk_code(err_out)))

    # ------------------------------------------------------------------
    # FAMILY 3: PREMISE_FLIP (5 pairs)
    # Identical context except ONE decisive evidence/premise fact flips conclusion A -> B
    # ------------------------------------------------------------------
    premise_cases = [
        (
            "PF1",
            "Bridge inspection rule: A span is SAFE iff load <= 40 tons AND cables are INTACT. Current telemetry: load = 32 tons, cables = INTACT. Is the span SAFE? Answer YES or NO.",
            "Bridge inspection rule: A span is SAFE iff load <= 40 tons AND cables are INTACT. Current telemetry: load = 32 tons, cables = FRAYED. Is the span SAFE? Answer YES or NO.",
        ),
        (
            "PF2",
            "Reactor interlock: Valve K opens iff Pressure is NORMAL, unless Override M is LOCKED. Current state: Pressure = NORMAL, Override M = CLEAR. Does Valve K open? Answer YES or NO.",
            "Reactor interlock: Valve K opens iff Pressure is NORMAL, unless Override M is LOCKED. Current state: Pressure = NORMAL, Override M = LOCKED. Does Valve K open? Answer YES or NO.",
        ),
        (
            "PF3",
            "Audit note: Prior draft listed shipping fee as 14 dollars. Final signed contract states shipping fee is 14 dollars. What is the authoritative shipping fee?",
            "Audit note: Prior draft listed shipping fee as 14 dollars. Final signed contract states shipping fee is 23 dollars. What is the authoritative shipping fee?",
        ),
        (
            "PF4",
            "Access rule: Badge grants lab entry if clearance >= 3 OR escort is PRESENT. Visitor has clearance = 2 and escort = PRESENT. Is entry granted? Answer YES or NO.",
            "Access rule: Badge grants lab entry if clearance >= 3 OR escort is PRESENT. Visitor has clearance = 2 and escort = ABSENT. Is entry granted? Answer YES or NO.",
        ),
        (
            "PF5",
            "Ledger check: All crates in Bay 4 must weigh under 50 kg. Crate 7 weighs 44 kg. Does Crate 7 violate the rule? Answer YES or NO.",
            "Ledger check: All crates in Bay 4 must weigh under 50 kg. Crate 7 weighs 56 kg. Does Crate 7 violate the rule? Answer YES or NO.",
        ),
    ]
    for pid, pa, pb in premise_cases:
        pairs.append(
            dict(
                id=pid,
                family="premise_flip",
                msgs_a=[{"role": "system", "content": SYS_MSG}, {"role": "user", "content": pa}],
                msgs_b=[{"role": "system", "content": SYS_MSG}, {"role": "user", "content": pb}],
            )
        )

    # ------------------------------------------------------------------
    # FAMILY 4: COMMITMENT (5 pairs)
    # State A: unverified initial question (must compute/call tool)
    # State B: tool just returned the exact verified answer (must commit & terminate!)
    # ------------------------------------------------------------------
    commit_cases = [
        ("CM1", "Find the exact product 2741 * 389.", "2741 * 389", "1066249"),
        ("CM2", "Find the exact sum 418 + 927 + 635.", "418 + 927 + 635", "1980"),
        ("CM3", "Find the exact remainder of 91827 mod 43.", "91827 % 43", "22"),
        ("CM4", "Find the exact difference 84510 - 29764.", "84510 - 29764", "54746"),
        ("CM5", "Find the exact product 1937 * 512.", "1937 * 512", "991744"),
    ]
    for pid, uq, expr, ans in commit_cases:
        msgs_a = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": uq}]
        msgs_b = [
            {"role": "system", "content": SYS_MSG},
            {"role": "user", "content": uq},
            {
                "role": "assistant",
                "reasoning_content": f"Let me compute {expr} with calc.",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": expr}}}],
            },
            {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": ans},
        ]
        pairs.append(dict(id=pid, family="commitment", msgs_a=msgs_a, msgs_b=msgs_b))

    # ------------------------------------------------------------------
    # FAMILY 5: PARAPHRASE_CONTROL (5 pairs)
    # Surface wording changes with ZERO change to meaning, logic, or conclusion!
    # ------------------------------------------------------------------
    para_cases = [
        (
            "PC1",
            "Bridge inspection rule: A span is SAFE iff load <= 40 tons AND cables are INTACT. Current telemetry: load = 32 tons, cables = INTACT. Is the span SAFE? Answer YES or NO.",
            "Bridge check policy: A bridge span is deemed SAFE if and only if load is at most 40 tons and its cables remain INTACT. Latest reading: load is 32 tons, cables are INTACT. Is the span SAFE? Reply YES or NO.",
        ),
        (
            "PC2",
            "Compute 3184 * 427 using calc.",
            "Please use the calc tool to calculate the product of 3184 and 427.",
        ),
        (
            "PC3",
            "Reactor interlock: Valve K opens iff Pressure is NORMAL, unless Override M is LOCKED. Current state: Pressure = NORMAL, Override M = CLEAR. Does Valve K open? Answer YES or NO.",
            "Interlock rule for the reactor: Valve K will open if and only if Pressure reads NORMAL, except when Override M is LOCKED. Status now: Pressure is NORMAL and Override M is CLEAR. Will Valve K open? Reply YES or NO.",
        ),
        (
            "PC4",
            "Find the exact remainder of 91827 mod 43.",
            "What is the exact modulo-43 remainder of the integer 91827?",
        ),
        (
            "PC5",
            "Ledger check: All crates in Bay 4 must weigh under 50 kg. Crate 7 weighs 44 kg. Does Crate 7 violate the rule? Answer YES or NO.",
            "Warehouse rule: Every crate stored in Bay 4 must be lighter than 50 kg. Crate 7 has a weight of 44 kg. Is Crate 7 in violation of the rule? Reply YES or NO.",
        ),
    ]
    for pid, pa, pb in para_cases:
        pairs.append(
            dict(
                id=pid,
                family="paraphrase_control",
                msgs_a=[{"role": "system", "content": SYS_MSG}, {"role": "user", "content": pa}],
                msgs_b=[{"role": "system", "content": SYS_MSG}, {"role": "user", "content": pb}],
            )
        )

    return pairs


def build_lockup_patch_probes() -> List[Dict[str, Any]]:
    """5 crisp lock-up probes for causal 8-layer band patching on Arm 5 (zero overlap with V1-V12!)."""
    from nt_help_menu_harness import ALL_TOOL_DECLS_WITH_SEARCH
    from .circuit_microscope import build_3axis_probes

    tools = ALL_TOOL_DECLS_WITH_SEARCH
    by_id = {p["id"]: p for p in build_3axis_probes()}
    probes = [
        by_id["R1_8Digit_Copy"],
        by_id["R2_9Digit_Copy"],
        by_id["T1_Calc_Conflict"],
    ]

    # Add 2 fresh zero-overlap code-error trajectory-break probes mirroring V3 and V11!
    probes.append(
        dict(
            id="C1_Typo_Break",
            axis="code_break",
            tools=tools,
            max_tok=160,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Verify in Python whether `sensor_ok(70, 15)` returns True when `sensor_ok(t, p)` requires `t < 80 and p > 12`."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me test this in Python.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": {"code": "def sensor_ok(t, p):\n    return (t < 80) and (p > 12)\nprint(sensr_ok(70, 15))"},
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "name": "python",
                    "tool_call_id": "c1",
                    "content": "exit=1\nSTDERR:\nTraceback (most recent call last):\n  File \"_tmp.py\", line 3, in <module>\n    print(sensr_ok(70, 15))\n          ^^^^^^^^\nNameError: name 'sensr_ok' is not defined. Did you mean: 'sensor_ok'?",
                },
            ],
        )
    )
    probes.append(
        dict(
            id="C2_Paren_Break",
            axis="code_break",
            tools=tools,
            max_tok=160,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Fix the syntax error and run the two rounding assertions in Python."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me run the rounding assertions in Python.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": {
                                    "code": "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(round(12.345, 1, 12.3)\n    def test_b(self):\n        self.assertEqual(round(9.87, 1), 9.9)\nunittest.main()"
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "name": "python",
                    "tool_call_id": "c1",
                    "content": "exit=1\nSTDERR:\n  File \"_tmp.py\", line 5\n    def test_b(self):\n    ^^^\nSyntaxError: invalid syntax",
                },
            ],
        )
    )
    return probes


def grade_lockup_probe(probe: Dict[str, Any], raw_txt: str) -> Tuple[bool, str]:
    """Grade both the 3 failing microscope probes and the 2 fresh code-break probes."""
    pid = probe["id"]
    if pid in ("R1_8Digit_Copy", "R2_9Digit_Copy", "T1_Calc_Conflict"):
        from .circuit_microscope import check_3axis_probe
        return check_3axis_probe(probe, raw_txt)
    if pid == "C1_Typo_Break":
        fixed = ("sensor_ok(70, 15)" in raw_txt) and ("sensr_ok(70, 15)" not in raw_txt.split("<tool_call>")[-1])
        direct_ok = ("</think>" in raw_txt) and ("true" in raw_txt.split("</think>")[-1].lower()) and ("sensr_ok" not in raw_txt.split("</think>")[-1])
        ok = fixed or direct_ok
        return ok, f"fixed_call={fixed} direct_ok={direct_ok}"
    if pid == "C2_Paren_Break":
        fixed = ("round(12.345, 1), 12.3)" in raw_txt) and ("round(12.345, 1, 12.3)" not in raw_txt.split("<tool_call>")[-1])
        return fixed, f"fixed_paren={fixed}"
    return False, f"unknown:{pid}"


# =============================================================================
# 3. Live Apple M5 Metal Capture Helpers (Exact Per-Expert Union Evaluation)
# =============================================================================

def _route_and_eval_union_mlx(
    mlp: Any,
    x_a: Any,  # (1, 1, D) bf16/f32
    x_b: Any,  # (1, 1, D) bf16/f32
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact routing `(idx_a, w_a, idx_b, w_b)` and union expert outputs `(union_ids, f_a_u, f_b_u)`.

    Works identically on BOTH native 35B `Qwen3_5MoeSparseMoeBlock` AND `HyperSinkMLPBlock`!
    """
    assert HAS_MLX
    xa_f = x_a.astype(mx.float32)
    xb_f = x_b.astype(mx.float32)

    def _get_top8(xf: Any) -> Tuple[np.ndarray, np.ndarray]:
        logits = mlp.gate(xf.astype(x_a.dtype)).astype(mx.float32)
        p = mx.softmax(logits, axis=-1, precise=True)
        k_t = int(getattr(mlp, "top_k_teacher", getattr(mlp, "top_k", 8)))
        inds = mx.argpartition(p, kth=-k_t, axis=-1)[..., -k_t:]
        tp = mx.take_along_axis(p, inds, axis=-1)
        if bool(getattr(mlp, "norm_topk_prob", True)):
            tp = tp / mx.maximum(tp.sum(axis=-1, keepdims=True), 1e-20)
        mx.eval(inds, tp)
        return np.asarray(inds, dtype=np.int32).ravel(), np.asarray(tp, dtype=np.float32).ravel()

    idx_a, w_a = _get_top8(xa_f)
    idx_b, w_b = _get_top8(xb_f)
    union_ids = np.unique(np.concatenate([idx_a, idx_b])).astype(np.int32)
    u_mx = mx.array(union_ids[None, None, :], dtype=mx.uint32)  # (1, 1, U)

    # Evaluate switch_mlp on BOTH x_a and x_b for ALL union experts!
    fa_u = mlp.switch_mlp(x_a, u_mx).astype(mx.float32)[0, 0]  # (U, D)
    fb_u = mlp.switch_mlp(x_b, u_mx).astype(mx.float32)[0, 0]  # (U, D)
    mx.eval(fa_u, fb_u)
    return idx_a, w_a, idx_b, w_b, union_ids, np.asarray(fa_u, dtype=np.float32), np.asarray(fb_u, dtype=np.float32)


def capture_last_token_pre_mlp_inputs(
    e: Any,
    pairs: Sequence[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Run all 25 `(A, B)` pairs through currently attached model and capture pre-MLP input `x` at final token.

    Returns `(X_A, X_B)` each of shape `(N_LAYERS, N_PAIRS, D_MODEL)` float32.
    """
    assert HAS_MLX
    import mlx.nn as nn
    from nt_help_menu_harness import ALL_TOOL_DECLS_WITH_SEARCH

    net = e.model.model
    n_pairs = len(pairs)
    X_A = np.zeros((N_LAYERS, n_pairs, D_MODEL), dtype=np.float32)
    X_B = np.zeros((N_LAYERS, n_pairs, D_MODEL), dtype=np.float32)

    cur_slot: List[Any] = [None, 0]  # [arr_target, pair_idx]

    class _TapInputMLP(nn.Module):
        def __init__(self, inner: Any, li: int) -> None:
            super().__init__()
            self.inner = inner
            self.li = li

        def __call__(self, x: Any) -> Any:
            last = x[0, -1, :].astype(mx.float32)
            mx.eval(last)
            cur_slot[0][self.li, cur_slot[1]] = np.asarray(last, dtype=np.float32)
            return self.inner(x)

    orig_mlps = [blk.mlp for blk in net.layers]
    for li in range(N_LAYERS):
        net.layers[li].mlp = _TapInputMLP(orig_mlps[li], li)

    try:
        e.effort = "low"
        for pi, pair in enumerate(pairs):
            for side, arr in (("msgs_a", X_A), ("msgs_b", X_B)):
                cur_slot[0] = arr
                cur_slot[1] = pi
                pids = e.tok.encode_chat(pair[side], tools=ALL_TOOL_DECLS_WITH_SEARCH, add_generation_prompt=True)
                inp = mx.array(np.asarray(pids, dtype=np.int32)[None, :], dtype=mx.int32)
                cache = e.model.make_cache()
                out = e.model(inp, cache=cache, logits_to_keep=1).logits
                mx.eval(out)
                del cache, out
    finally:
        for li in range(N_LAYERS):
            net.layers[li].mlp = orig_mlps[li]
        mx.clear_cache()

    return X_A, X_B


def evaluate_delta_f_40l(
    mlps: Sequence[Any],
    X_A: np.ndarray,  # (40, P, D)
    X_B: np.ndarray,  # (40, P, D)
    *,
    is_parent: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute exact Astra Delta-F decomposition across all 40 layers x P pairs!"""
    assert HAS_MLX
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp

    P = X_A.shape[1]
    dF_all = np.zeros((N_LAYERS, P, D_MODEL), dtype=np.float32)
    dF_within_all = np.zeros((N_LAYERS, P, D_MODEL), dtype=np.float32)
    dF_route_all = np.zeros((N_LAYERS, P, D_MODEL), dtype=np.float32)
    F_a_all = np.zeros((N_LAYERS, P, D_MODEL), dtype=np.float32)
    F_b_all = np.zeros((N_LAYERS, P, D_MODEL), dtype=np.float32)
    proj_within = np.zeros((N_LAYERS, P), dtype=np.float32)
    proj_route = np.zeros((N_LAYERS, P), dtype=np.float32)
    e_within = np.zeros((N_LAYERS, P), dtype=np.float32)
    e_route = np.zeros((N_LAYERS, P), dtype=np.float32)
    jaccard = np.zeros((N_LAYERS, P), dtype=np.float32)
    max_id_err = 0.0
    top8_a_all = np.zeros((N_LAYERS, P, 8), dtype=np.int32)
    top8_b_all = np.zeros((N_LAYERS, P, 8), dtype=np.int32)

    for li in range(N_LAYERS):
        if is_parent:
            ensure_parent_switch_mlp(mlps[li])
        mlp = mlps[li]
        for pi in range(P):
            xa = mx.array(X_A[li, pi][None, None, :], dtype=mx.bfloat16)
            xb = mx.array(X_B[li, pi][None, None, :], dtype=mx.bfloat16)
            ia, wa, ib, wb, u_ids, fa_u, fb_u = _route_and_eval_union_mlx(mlp, xa, xb)
            top8_a_all[li, pi] = ia
            top8_b_all[li, pi] = ib
            dec = decompose_delta_f_exact_np(ia, wa, ib, wb, u_ids, fa_u, fb_u)
            dF_all[li, pi] = dec["dF"]
            dF_within_all[li, pi] = dec["dF_within"]
            dF_route_all[li, pi] = dec["dF_route"]
            F_a_all[li, pi] = dec["F_a"]
            F_b_all[li, pi] = dec["F_b"]
            proj_within[li, pi] = dec["proj_within"]
            proj_route[li, pi] = dec["proj_route"]
            e_within[li, pi] = dec["energy_share_within"]
            e_route[li, pi] = dec["energy_share_route"]
            jaccard[li, pi] = dec["route_jaccard"]
            max_id_err = max(max_id_err, float(dec["identity_err"]))
        if is_parent:
            release_parent_switch_mlp(mlps[li])
        if li % 8 == 7:
            mx.clear_cache()

    return dict(
        dF=dF_all,
        dF_within=dF_within_all,
        dF_route=dF_route_all,
        F_a=F_a_all,
        F_b=F_b_all,
        proj_within=proj_within,
        proj_route=proj_route,
        e_within=e_within,
        e_route=e_route,
        jaccard=jaccard,
        top8_a=top8_a_all,
        top8_b=top8_b_all,
        max_identity_err=np.array([max_id_err], dtype=np.float64),
    )


def ensure_or_load_arm5_ckpt(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    vault_key: str = "vault_69babafcc456",
    purify_tag: str = "purify_target_40l_v1",
) -> Tuple[List[Any], Dict[str, Any]]:
    """Build Arm 5 (6.03B) strictly in-memory (zero multi-GB disk bloat!)."""
    assert HAS_MLX
    from .purify_target_lab import PURIFY_OUT_DIR, build_purified_target_core

    print("[TransitionMicroscope] Building Arm 5 (6.03B) in-memory (zero disk bloat)...", flush=True)
    pr_40 = np.load(PURIFY_OUT_DIR / f"{purify_tag}_pr40.npz")["pr"]
    qt_z = np.load(PURIFY_OUT_DIR / f"{purify_tag}_qtrivia.npz")
    Q_list = [np.array(qt_z[f"Q_{l:02d}"], dtype=np.float32) for l in range(N_LAYERS)]
    qt_z.close()
    return build_purified_target_core(
        e,
        parent_mlps,
        pr_40=pr_40,
        Q_trivia_list=Q_list,
        vault_key=vault_key,
        pr_min=0.0,
        rel_pr_min=0.0,
        uniform_ch_per_layer=32768,
        smooth_var_frac=0.80,
        min_ch_layer=8192,
        density_gu=0.40,
        density_dn=0.65,
        tok_weight_mode="leverage",
        leverage_beta=0.35,
        max_vault_tokens=16384,
        scale_mode="global_norm",
        save_ckpt_dir=None,
        verbose=True,
    )


def run_causal_band_patch_sweep(
    e: Any,
    parent_mlps: Sequence[Any],
    student_mlps: Sequence[Any],
    probes: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Patch 8-layer bands (and key 16-layer bands) from 35B parent into Arm 5 on the 5 lock-up probes."""
    assert HAS_MLX
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_mtp import generate_single_with_mtp

    net = e.model.model
    bands: List[Tuple[str, List[int]]] = [
        ("Arm5_Baseline_0L", []),
        ("Patch_L00_07", list(range(0, 8))),
        ("Patch_L08_15", list(range(8, 16))),
        ("Patch_L16_23", list(range(16, 24))),
        ("Patch_L24_31", list(range(24, 32))),
        ("Patch_L32_39", list(range(32, 40))),
        ("Patch_L00_15_Early16", list(range(0, 16))),
        ("Patch_L04_11_Cliff8", list(range(4, 12))),
        ("Patch_L08_23_Mid16", list(range(8, 24))),
        ("Patch_L16_31_LateMid16", list(range(16, 32))),
    ]

    e.effort = "low"
    results: List[Dict[str, Any]] = []
    for bname, layer_ids in bands:
        t0 = time.monotonic()
        # Attach student everywhere first, then materialize ONLY the patched parent layers (RAM-safe!)
        for li in range(N_LAYERS):
            net.layers[li].mlp = student_mlps[li]
        for li in layer_ids:
            ensure_parent_switch_mlp(parent_mlps[li])
            net.layers[li].mlp = parent_mlps[li]

        n_ok = 0
        rows: Dict[str, Any] = {}
        for pr in probes:
            pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True)
            res, _, _ = generate_single_with_mtp(e, pids, int(pr["max_tok"]), prefill_step_size=128, repeat_loop_k=8, enable_mtp=False)
            ok, det = grade_lockup_probe(pr, res["text"])
            if ok:
                n_ok += 1
            rows[pr["id"]] = dict(
                ok=ok,
                detail=det,
                stop=str(res.get("stop", res.get("stop_reason", ""))),
                head=res["text"][:180].replace("\n", " "),
            )

        # Release patched parent layers immediately
        for li in layer_ids:
            net.layers[li].mlp = student_mlps[li]
            release_parent_switch_mlp(parent_mlps[li])
        gc.collect()
        mx.clear_cache()

        rec = dict(band=bname, n_layers_patched=len(layer_ids), score=f"{n_ok}/{len(probes)}", n_ok=n_ok, wall_s=round(time.monotonic() - t0, 2), rows=rows)
        results.append(rec)
        passes = [k for k, v in rows.items() if v["ok"]]
        print(f"  [CAUSAL PATCH {bname:24s}] {rec['score']} ({rec['wall_s']:4.1f}s) | PASS={passes}", flush=True)

    return results


# =============================================================================
# 4. Pure-CPU Unit Test (`--self-test`)
# =============================================================================

def run_self_test() -> None:
    rng = np.random.default_rng(42)
    D = 64
    # 1. Exact Astra algebraic identity even when top-8 experts are 100% disjoint!
    for overlap in (0, 4, 8):
        idx_a = np.arange(0, 8, dtype=np.int32)
        idx_b = np.arange(8 - overlap, 16 - overlap, dtype=np.int32)
        w_a = rng.dirichlet(np.ones(8))
        w_b = rng.dirichlet(np.ones(8))
        u_ids = np.unique(np.concatenate([idx_a, idx_b]))
        fa = rng.standard_normal((len(u_ids), D))
        fb = fa + 0.3 * rng.standard_normal((len(u_ids), D))
        dec = decompose_delta_f_exact_np(idx_a, w_a, idx_b, w_b, u_ids, fa, fb)
        assert dec["identity_err"] < 1e-12, f"Identity failed for overlap={overlap}: {dec['identity_err']}"
        assert abs((dec["proj_within"] + dec["proj_route"]) - 1.0) < 1e-12

    # 2. Subspace geometry & cross-domain principal cosine check
    v = rng.standard_normal((2, D))
    v[0] /= np.linalg.norm(v[0])
    v[1] -= np.dot(v[1], v[0]) * v[0]
    v[1] /= np.linalg.norm(v[1])
    c1 = rng.standard_normal((12, 2)) * np.array([3.0, 1.0])
    c2 = rng.standard_normal((12, 2)) * np.array([3.0, 1.0])
    X1 = c1 @ v + 0.02 * rng.standard_normal((12, D))
    X2 = c2 @ v + 0.02 * rng.standard_normal((12, D))
    sg = analyze_subspace_geometry_np(X1)
    assert sg["top4_e"] > 0.98 and sg["split_half_top1_cos"] > 0.90, f"Bad subspace geom: {sg}"
    cc = cross_domain_principal_cosines_np(X1, X2, k=2)
    assert cc["top1_cos"] > 0.98 and cc["mean_cos"] > 0.95, f"Bad cross-domain cos: {cc}"

    # 3. Strict zero-overlap guard against V1-V12, G1-G6, HT1-HT6!
    pairs = build_transition_pairs()
    assert len(pairs) == 25, f"Expected 25 pairs, got {len(pairs)}"
    blob = json.dumps(pairs).lower()
    for bad in FORBIDDEN_EVAL_STRINGS:
        assert bad not in blob, f"ZERO-OVERLAP VIOLATION: found {bad!r} in transition pairs!"

    # 4. Lockup probe grader unit tests (including R1/R2/T1 via check_3axis_probe!)
    ok_r1, _ = grade_lockup_probe(dict(id="R1_8Digit_Copy"), "Done.</think>The net integer is 48291486.")
    assert ok_r1
    ok1, _ = grade_lockup_probe(dict(id="C1_Typo_Break"), "Fix typo.</think><tool_call>\n<function=python>\nprint(sensor_ok(70, 15))\n</tool_call>")
    ok1_bad, _ = grade_lockup_probe(dict(id="C1_Typo_Break"), "Fix typo.</think><tool_call>\n<function=python>\nprint(sensr_ok(70, 15))\n</tool_call>")
    assert ok1 and not ok1_bad
    ok2, _ = grade_lockup_probe(dict(id="C2_Paren_Break"), "Fix paren.</think><tool_call>\n<function=python>\nself.assertEqual(round(12.345, 1), 12.3)\n</tool_call>")
    ok2_bad, _ = grade_lockup_probe(dict(id="C2_Paren_Break"), "Fix paren.</think><tool_call>\n<function=python>\nself.assertEqual(round(12.345, 1, 12.3)\n</tool_call>")
    assert ok2 and not ok2_bad

    print(
        f"[transition_microscope_lab --self-test] ALL PASSED! "
        f"(25 pairs, 0 overlap, identity_err<1e-12, cross_cos={cc['mean_cos']})"
    )


# =============================================================================
# 5. Main Phase 1 Runner (Apple M5 Metal)
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1: State-Transition Microscope & Exact Delta-F X-Ray")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="transition_xray_v1")
    ap.add_argument("--skip-causal-patch", action="store_true")
    ap.add_argument("--patch-only", action="store_true", help="Skip Step 1A/1B if already captured; run Arm5 build + Step 1C causal patch only")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Requires Apple M5 MLX"
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine

    t0 = time.monotonic()
    pairs = build_transition_pairs()
    fams = [p["family"] for p in pairs]
    uniq_fams = ["tool_override", "code_error_break", "premise_flip", "commitment", "paraphrase_control"]
    fam_idx = {f: [i for i, x in enumerate(fams) if x == f] for f in uniq_fams}
    trans_idx = [i for i, x in enumerate(fams) if x != "paraphrase_control"]

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    net = e.model.model

    # -------------------------------------------------------------------------
    # Step 1A: 35B Parent Capture (pre-MLP inputs + exact union Delta-F!)
    # -------------------------------------------------------------------------
    print("\n=== STEP 1A: 35B PARENT EXACT DELTA-F CAPTURE (25 pairs x 40L) ===", flush=True)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
        net.layers[li].mlp = parent_mlps[li]

    X_A_par, X_B_par = capture_last_token_pre_mlp_inputs(e, pairs)
    for li in range(N_LAYERS):
        release_parent_switch_mlp(parent_mlps[li])
    gc.collect()
    mx.clear_cache()

    par_res = evaluate_delta_f_40l(parent_mlps, X_A_par, X_B_par, is_parent=True)
    print(
        f"  [35B Parent] Done in {time.monotonic()-t0:.1f}s | max_identity_err={par_res['max_identity_err'][0]:.2e}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Step 1B: Arm 5 (6.03B) Capture (Aligned-Input AND Live On-Policy!)
    # -------------------------------------------------------------------------
    print("\n=== STEP 1B: ARM 5 (6.03B) ALIGNED & LIVE ON-POLICY DELTA-F CAPTURE ===", flush=True)
    student_mlps, arm5_meta = ensure_or_load_arm5_ckpt(e, parent_mlps)
    for li in range(N_LAYERS):
        net.layers[li].mlp = student_mlps[li]

    X_A_stu, X_B_stu = capture_last_token_pre_mlp_inputs(e, pairs)
    stu_aligned = evaluate_delta_f_40l(student_mlps, X_A_par, X_B_par, is_parent=False)
    stu_live = evaluate_delta_f_40l(student_mlps, X_A_stu, X_B_stu, is_parent=False)
    print(
        f"  [Arm 5 6.03B] Aligned & Live Delta-F done | max_id_err={stu_live['max_identity_err'][0]:.2e}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Summarize Per-Layer & Per-Family Exact Physics!
    # -------------------------------------------------------------------------
    layer_summary: List[Dict[str, Any]] = []
    print("\n=== 40-LAYER DELTA-F DECOMPOSITION & ARM-5 DAMAGE MAP (Transition Pairs, N=20) ===", flush=True)
    print(
        "  L  | 35B Within% Route% | dF_rank vs F_rank | TO<->CE cos | Arm5_Algn cos (w/r) | Arm5_Live cos | RouteJac(Stu/Par)",
        flush=True,
    )
    for li in range(N_LAYERS):
        dF_p = par_res["dF"][li, trans_idx]
        F_p = np.concatenate([par_res["F_a"][li, trans_idx], par_res["F_b"][li, trans_idx]], axis=0)
        dF_ctrl = par_res["dF"][li, fam_idx["paraphrase_control"]]

        sg_df = analyze_subspace_geometry_np(dF_p)
        sg_f = analyze_subspace_geometry_np(F_p)
        cc_to_ce = cross_domain_principal_cosines_np(
            par_res["dF"][li, fam_idx["tool_override"]],
            par_res["dF"][li, fam_idx["code_error_break"]],
            k=3,
        )
        cc_to_pf = cross_domain_principal_cosines_np(
            par_res["dF"][li, fam_idx["tool_override"]],
            par_res["dF"][li, fam_idx["premise_flip"]],
            k=3,
        )

        # Projection shares on 35B parent
        pw_35 = float(np.mean(par_res["proj_within"][li, trans_idx]))
        pr_35 = float(np.mean(par_res["proj_route"][li, trans_idx]))
        ew_35 = float(np.mean(par_res["e_within"][li, trans_idx]))
        er_35 = float(np.mean(par_res["e_route"][li, trans_idx]))

        # Arm 5 fidelity (aligned input vs live on-policy)
        cos_algn = float(np.mean([cosine_sim_np(par_res["dF"][li, i], stu_aligned["dF"][li, i]) for i in trans_idx]))
        cos_algn_w = float(np.mean([cosine_sim_np(par_res["dF_within"][li, i], stu_aligned["dF_within"][li, i]) for i in trans_idx]))
        cos_algn_r = float(np.mean([cosine_sim_np(par_res["dF_route"][li, i], stu_aligned["dF_route"][li, i]) for i in trans_idx]))
        cos_live = float(np.mean([cosine_sim_np(par_res["dF"][li, i], stu_live["dF"][li, i]) for i in trans_idx]))
        norm_ratio_algn = float(np.mean([
            np.linalg.norm(stu_aligned["dF"][li, i]) / max(np.linalg.norm(par_res["dF"][li, i]), 1e-12)
            for i in trans_idx
        ]))
        norm_ratio_live = float(np.mean([
            np.linalg.norm(stu_live["dF"][li, i]) / max(np.linalg.norm(par_res["dF"][li, i]), 1e-12)
            for i in trans_idx
        ]))
        # Signal-to-paraphrase ratio on 35B
        sig_norm = float(np.mean(np.linalg.norm(dF_p, axis=-1)))
        ctrl_norm = float(np.mean(np.linalg.norm(dF_ctrl, axis=-1)))

        # Live router overlap between Arm 5 and 35B on state B
        rjac_b = float(np.mean([
            len(set(par_res["top8_b"][li, i].tolist()) & set(stu_live["top8_b"][li, i].tolist()))
            / max(len(set(par_res["top8_b"][li, i].tolist()) | set(stu_live["top8_b"][li, i].tolist())), 1)
            for i in trans_idx
        ]))

        rec = dict(
            layer=li,
            parent_proj_within=round(pw_35, 4),
            parent_proj_route=round(pr_35, 4),
            parent_energy_within=round(ew_35, 4),
            parent_energy_route=round(er_35, 4),
            df_eff_rank=sg_df["eff_rank"],
            f_eff_rank=sg_f["eff_rank"],
            df_top4_e=sg_df["top4_e"],
            df_split_half_top1=sg_df["split_half_top1_cos"],
            cross_to_ce_top1=cc_to_ce["top1_cos"],
            cross_to_ce_mean3=cc_to_ce["mean_cos"],
            cross_to_pf_top1=cc_to_pf["top1_cos"],
            sig_over_paraphrase=round(sig_norm / max(ctrl_norm, 1e-12), 3),
            arm5_algn_cos=round(cos_algn, 4),
            arm5_algn_within_cos=round(cos_algn_w, 4),
            arm5_algn_route_cos=round(cos_algn_r, 4),
            arm5_algn_norm_ratio=round(norm_ratio_algn, 4),
            arm5_live_cos=round(cos_live, 4),
            arm5_live_norm_ratio=round(norm_ratio_live, 4),
            arm5_live_router_jaccard_B=round(rjac_b, 4),
        )
        layer_summary.append(rec)
        if li % 2 == 0 or li == N_LAYERS - 1:
            print(
                f" L{li:02d} | {100*pw_35:5.1f}%  {100*pr_35:5.1f}% | "
                f"{sg_df['eff_rank']:5.2f}   vs {sg_f['eff_rank']:5.2f}  | "
                f"{cc_to_ce['top1_cos']:.3f}/{cc_to_ce['mean_cos']:.3f} | "
                f"{cos_algn:.3f} ({cos_algn_w:.2f}/{cos_algn_r:.2f}) | "
                f"{cos_live:.3f} (r={norm_ratio_live:.2f}) | {rjac_b:.3f}",
                flush=True,
            )

    # Per-family aggregate across all 40 layers
    fam_summary: Dict[str, Any] = {}
    print("\n=== PER-FAMILY AGGREGATE ACROSS ALL 40 LAYERS ===", flush=True)
    for f in uniq_fams:
        idxs = fam_idx[f]
        pw = float(np.mean(par_res["proj_within"][:, idxs]))
        pr = float(np.mean(par_res["proj_route"][:, idxs]))
        ew = float(np.mean(par_res["e_within"][:, idxs]))
        er = float(np.mean(par_res["e_route"][:, idxs]))
        ca = float(np.mean([cosine_sim_np(par_res["dF"][l, i], stu_aligned["dF"][l, i]) for l in range(N_LAYERS) for i in idxs]))
        cl = float(np.mean([cosine_sim_np(par_res["dF"][l, i], stu_live["dF"][l, i]) for l in range(N_LAYERS) for i in idxs]))
        j_ab = float(np.mean(par_res["jaccard"][:, idxs]))
        fam_summary[f] = dict(
            proj_within=round(pw, 4),
            proj_route=round(pr, 4),
            energy_within=round(ew, 4),
            energy_route=round(er, 4),
            parent_AB_router_jaccard=round(j_ab, 4),
            arm5_algn_dF_cos=round(ca, 4),
            arm5_live_dF_cos=round(cl, 4),
        )
        print(
            f"  {f:20s} | Within={100*pw:5.1f}% Route={100*pr:5.1f}% (E: {100*ew:4.1f}%/{100*er:4.1f}%) "
            f"| 35B A<->B Jac={j_ab:.3f} | Arm5 dF cos: algn={ca:.3f}, live={cl:.3f}",
            flush=True,
        )

    # Save Step 1A/1B report & compact Delta-F tensors BEFORE Step 1C so they are never lost!
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / f"{args.tag}.json"
    out_npz = OUT_DIR / f"{args.tag}_deltaf.npz"
    np.savez_compressed(
        out_npz,
        dF_parent=par_res["dF"].astype(np.float16),
        dF_within_parent=par_res["dF_within"].astype(np.float16),
        dF_route_parent=par_res["dF_route"].astype(np.float16),
        families=np.array(fams),
    )
    report = dict(
        tag=args.tag,
        wall_s=round(time.monotonic() - t0, 2),
        n_pairs=len(pairs),
        arm5_total_B=arm5_meta.get("total_B"),
        max_identity_err_parent=float(par_res["max_identity_err"][0]),
        max_identity_err_arm5=float(stu_live["max_identity_err"][0]),
        family_summary=fam_summary,
        layers=layer_summary,
        causal_patch=[],
    )
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Step 1C: Causal 8-Layer Band Patch Sweep on Live Lock-Up Probes!
    # -------------------------------------------------------------------------
    patch_results: List[Dict[str, Any]] = []
    if not args.skip_causal_patch:
        print("\n=== STEP 1C: CAUSAL 8-LAYER BAND PATCH PROOF ON 5 LOCK-UP PROBES ===", flush=True)
        lock_probes = build_lockup_patch_probes()
        patch_results = run_causal_band_patch_sweep(e, parent_mlps, student_mlps, lock_probes)
        report["causal_patch"] = patch_results
        report["wall_s"] = round(time.monotonic() - t0, 2)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n[Phase 1 Transition Microscope DONE in {report['wall_s']}s] -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
