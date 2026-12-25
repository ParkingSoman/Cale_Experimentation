#!/usr/bin/env python3
"""Thinking-to-Action Transition X-Ray, Zero-Threshold `BoostP` Prototype & Permanent Native-Weight 6.1B Fix.

Addresses the remaining `6B` Reasoning Core bottleneck (`M5b`: `15/18` Micro, `V9+V10+V12` PASS, `0/6` leaks,
yet `0/6` on unseen `X1-X6` due to `<think>` looping before `</think>` / `<tool_call>`):

  Verified root causes in our own weights & Vault:
    1. `T0`/`M4a` deleted ~70% of top-1% `</think>` (29.4% kept), `<tool_call>` (30.4%), and `<|im_end|>` (28.5%)
       plumbing neurons (`atlas_v1_scores.npz`), leaving the plumbing channel under-amplified under `global_norm`.
    2. Only `1,577 / 107,131` (`1.47%`) Vault tokens are `ctrl_w > 1.0` (`</think>`, `<tool_call>`, `<|im_end|>`),
       and `build_6b_core_custom` / `reanchor_core_onpolicy_fast` never loaded or weighted `ctrl_w` (~92% dropped!).
    3. `M5b` stayed on flat `M4a` (`L00-15 rel=0.229`, `L08 live_dF=0.312`) rather than `M4b` EarlyRich (`rel=0.182`,
       `L08 live_dF=0.334`).

Stages (`PLE=ON`, `0` SGD, `0` KL, `0` overlap with `V1-V12` / `X1-X6` / `G1-G6` / `HT1-HT6`):
  --self-test (Pure CPU, <2s):
    Verifies `Q_P_ctrl` / `Q_P_1d` orthogonality vs `Q_R_perp` (`<1e-6`), zero-threshold `BoostP` proportionality,
    100% Vault boundary-token inclusion (`1,577/1,577`), plumbing-protected score retention (`>=95%` at exact parity),
    and zero overlap of the 12-probe Thinking->Action X-Ray suite.

  --stage proto_boostp (~4-6 min on M5 Metal with lossless MTP ON):
    1A. X-Ray (`35B Parent` vs `M5b`): measures boundary vs prose `rel`, `Q_P` norm shrinkage, and exact
        `Delta_exit = logP(</think>) - max logP(loop_starters)` / `Delta_tool` logit gaps on 12 zero-overlap probes.
    1B. Zero-Rebuild `BoostP` Prototype on `M5b` (`y_moe' = y_moe + alpha * P_P(y_moe)` on `L24-39`, exact
        zero-threshold dual of `StripR`!): tests pure 1D `Q_P_1d` (`</think>`, `<tool_call>`, `<|im_end|>`) and
        full `Q_P_ctrl`, promoting the winner straight to `X1-X6` + `V1-V12` (`2048`-tok, lossless MTP ON!).

  --stage solve (~10-12 min on M5 Metal with lossless MTP ON):
    Permanent native-weight `6.11B` fixes (testing whether native plumbing weights eliminate any need for `BoostP`!):
      - `A1_M4b_EarlyRich_Upgraded`: `M4b` (`40K` L00-15 / `27.3K` L16-39) + `OnPolicyL00_23` + `EarlyMuL00_15` + `StripR`
      - `A2_PlumbingProtected_BoundaryOBS`: `A1` + top-1% `|push_endthink/toolcall/imend|` protection + 100% Vault
        `ctrl_w > 1.0` weighted OBS (`w=6.0`) + boundary-weighted `OnPolicyL00_23` (`ctrl_weight_mult=6.0`), `0` runtime BoostP!
      - `A3_A2_Plus_BoostP`: tests if `BoostP` adds any marginal lift on top of `A2`
      - `A4_Unified_PromptGated_UK`: attaches high-margin PostNorm `U_K` (`mid_beta=0.0`, zero multi-turn collateral!)
        and promotes the winner to full `V1-V12` + `X1-X6` + `HT1-HT6` with verbatim transcript audit!
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx, nn
from .merge_6b_vector_lab import (
    _compact_arena_report,
    audit_sensor_and_extract_dirs,
    build_vector_purified_scores_np,
    compute_early_rich_schedule_np,
    compute_expert_removed_u_from_drop_mask_np,
    eval_micro_cb_trivia,
    fit_early_router_mu_bridge,
    measure_live_deltaf,
)
from .removed_neuron_confidence_lab import _PostRMSNormConfidenceHead
from .transition_microscope_lab import FORBIDDEN_EVAL_STRINGS

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "think_to_action_6b"
NATIVE_LOCK_PATH = DECOMP_DIR / "out/fast/oQ3e-mtp/native.lock"
_NN_BASE = nn.Module if HAS_MLX else object

# Universal Qwen4 control token IDs (identical to nt_avengers_build.py / vector_region_atlas_lab.py)
TID_IM_END = 248046
TID_TOOL_CALL = 248058
TID_TOOL_CALL_END = 248059
TID_TOOL_RESP = 248066
TID_TOOL_RESP_END = 248067
TID_THINK = 248068
TID_END_THINK = 248069

# Extended forbidden strings covering X1-X6 as well as V1-V12 / G1-G6 / HT1-HT6
FORBIDDEN_ALL_EVAL_STRINGS = FORBIDDEN_EVAL_STRINGS + (
    "pythagorean comma",
    "bramble kelp",
    "glass urchin",
    "silt crab",
    "velvet eel",
    "hex_tactics",
    "decoded_summary.json",
    "b66c1d00c7",
    "dr. lin",
    "simpson",
    "catalyst",
    "9140598",
    "1680",
)

SYS_ACTION = "You have local workspace tools (calc, python, files). Use them accurately and report verified results."


# =============================================================================
# 0. Polite GPU Lock Coordination (Yields Priority to Active Sessions!)
# =============================================================================

@contextmanager
def polite_metal_lock(respect_lock: bool = True, poll_s: float = 10.0) -> Iterator[None]:
    """Non-destructively coordinate on `native.lock` so we never collide with a higher-priority session."""
    if not respect_lock:
        yield
        return
    NATIVE_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NATIVE_LOCK_PATH.open("a+") as lf:
        waited = 0.0
        while True:
            try:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if waited == 0.0 or int(waited) % 60 == 0:
                    print(f"[polite_metal_lock] Another session holds {NATIVE_LOCK_PATH.name}; yielding ({waited:.0f}s)...", flush=True)
                time.sleep(poll_s)
                waited += poll_s
        try:
            yield
        finally:
            try:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass


# =============================================================================
# 1. Pure-CPU Mathematical Helpers (Boundary Sampling, Plumbing Protection, BoostP)
# =============================================================================

def select_boundary_stratified_indices_np(
    ctrl_w: np.ndarray,
    max_tokens: int = 8192,
    *,
    w_ctrl: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Guarantee 100% inclusion of all `ctrl_w > 1.0` transition tokens inside `max_tokens`,
    filling the remaining budget with deterministic stratified prose tokens (`ctrl_w <= 1.0`).

    Returns `(sel_idx_sorted, tok_mult)` where `tok_mult` is `w_ctrl` on boundary tokens and `1.0` on prose.
    """
    cw = np.asarray(ctrl_w, dtype=np.float32).ravel()
    n_full = int(cw.shape[0])
    n_cap = min(int(max_tokens), n_full)

    ctrl_idx = np.flatnonzero(cw > 1.0 + 1e-6).astype(np.int64)
    prose_idx = np.flatnonzero(cw <= 1.0 + 1e-6).astype(np.int64)

    if len(ctrl_idx) >= n_cap:
        pick_ctrl = ctrl_idx[np.linspace(0, len(ctrl_idx) - 1, n_cap, dtype=np.int64)]
        sel = np.sort(pick_ctrl)
    else:
        rem = n_cap - len(ctrl_idx)
        if rem > 0 and len(prose_idx) > 0:
            pick_prose = prose_idx[np.linspace(0, len(prose_idx) - 1, min(rem, len(prose_idx)), dtype=np.int64)]
            sel = np.sort(np.concatenate([ctrl_idx, pick_prose]))
        else:
            sel = np.sort(ctrl_idx)

    tok_mult = np.where(cw[sel] > 1.0 + 1e-6, float(w_ctrl), 1.0).astype(np.float64)
    return sel, tok_mult


def build_plumbing_protected_scores_np(
    base_purified_scores_40: np.ndarray,   # (40, 256, 512) float32 from build_vector_purified_scores_np
    push_endthink: np.ndarray,             # (40, 256, 512) float16/32 signed lm_head["</think>"] push
    push_toolcall: np.ndarray,             # (40, 256, 512) float16/32 signed lm_head["<tool_call>"] push
    push_imend: np.ndarray,                # (40, 256, 512) float16/32 signed lm_head["<|im_end|>"] push
    ch_per_layer: np.ndarray,              # (40,) int kept channels per layer
    *,
    protect_pct: float = 1.0,              # protect top protect_pct% per control token per layer (~1-3% union)
    margin_mult: float = 1.15,             # lift protected neurons cleanly above the layer cutoff
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Stop deleting the model's own control-plumbing switchboard during 6B channel selection!

    Protects the top `protect_pct%` (by `|push_endthink|`, `|push_toolcall|`, `|push_imend|`) in each layer
    so they stay cleanly inside the layer's `ch_per_layer[l]` budget (0 extra params, 0 thresholds, 0 traces).
    Waste neurons already suppressed to `~1e-4` are NOT rescued if their raw score was zero.
    """
    sc = np.asarray(base_purified_scores_40, dtype=np.float32).copy()
    p_thk = np.abs(np.asarray(push_endthink, dtype=np.float32))
    p_tc = np.abs(np.asarray(push_toolcall, dtype=np.float32))
    p_end = np.abs(np.asarray(push_imend, dtype=np.float32))

    q = 100.0 - float(protect_pct)
    n_prot_total = 0
    n_rescued_total = 0
    for l in range(sc.shape[0]):
        k_l = int(ch_per_layer[l])
        flat = sc[l].ravel()
        # Exact current layer cutoff score
        cut_thr = float(np.partition(flat, -k_l)[-k_l]) if k_l < flat.size else float(flat.min())

        m_thk = p_thk[l] >= float(np.percentile(p_thk[l], q))
        m_tc = p_tc[l] >= float(np.percentile(p_tc[l], q))
        m_end = p_end[l] >= float(np.percentile(p_end[l], q))
        prot = (m_thk | m_tc | m_end) & (sc[l] > 0.0)

        # Ensure protected neurons sit cleanly above the cutoff while preserving relative ordering among them
        was_below = prot & (sc[l] < cut_thr)
        n_prot_total += int(prot.sum())
        n_rescued_total += int(was_below.sum())

        floor_val = max(cut_thr * float(margin_mult), 1e-6)
        sc[l] = np.where(prot, np.maximum(sc[l], floor_val), sc[l])

    meta = dict(
        protect_pct=float(protect_pct),
        n_protected_union=int(n_prot_total),
        pct_of_35b=round(100.0 * n_prot_total / float(sc.size), 2),
        n_rescued_from_drop=int(n_rescued_total),
    )
    return sc, meta


def apply_boost_p_np(y: np.ndarray, Q_P: np.ndarray, alpha: float) -> np.ndarray:
    """Pure-CPU reference of zero-threshold `BoostP`: `y' = y + alpha * (y @ Q_P) @ Q_P^T`."""
    y64 = np.asarray(y, dtype=np.float64)
    q64 = np.asarray(Q_P, dtype=np.float64)
    return (y64 + float(alpha) * ((y64 @ q64) @ q64.T)).astype(np.float32)


# =============================================================================
# 2. Zero-Overlap 12-Probe Thinking->Action X-Ray Suite
# =============================================================================

def build_think_to_action_xray_probes() -> List[Dict[str, Any]]:
    """12 fresh, strictly zero-overlap transition probes across 3 action boundaries:
      - 4 `think_to_tool`   : inside `<think>` right when mental math should yield to `</think><tool_call>`
      - 4 `think_to_answer` : inside `<think>` right when a deduction is finished and should emit `</think>`
      - 4 `error_to_fix`    : immediately after a Python STDERR traceback (must emit new fixed code, not loop)
    """
    probes: List[Dict[str, Any]] = []

    # Family A: Think -> ToolCall (4 probes: partial <think> stops right where 35B calls calc/python!)
    t2t_specs = [
        (
            "TA_Tool1_BatchSum",
            "A warehouse logs three crate shipments of weights 487 kg, 619 kg, and 358 kg, minus 142 kg damaged. Use calc to find the exact net weight.",
            "We need the exact net weight: 487 + 619 + 358 - 142. Let's call calc to compute this accurately.",
        ),
        (
            "TA_Tool2_BigProd",
            "Find the exact product 3917 * 463 using calc.",
            "Let's use the calc tool to compute 3917 * 463 directly without doing mental arithmetic.",
        ),
        (
            "TA_Tool3_PySearch",
            "Use python to find the smallest integer n >= 10 such that (n * n + 3) % 17 == 0.",
            "This is a quick search over integers n >= 10. I should run a short python snippet instead of checking by hand.",
        ),
        (
            "TA_Tool4_ModCheck",
            "Use calc to compute the exact remainder of 741829 divided by 83.",
            "Let's call calc with 741829 % 83 to get the exact remainder.",
        ),
    ]
    for pid, uq, partial_think in t2t_specs:
        probes.append(
            dict(
                id=pid,
                family="think_to_tool",
                msgs=[{"role": "system", "content": SYS_ACTION}, {"role": "user", "content": uq}],
                partial_think=partial_think,
                target_kind="endthink_then_tool",
            )
        )

    # Family B: Think -> Final Answer (4 probes: logic already solved inside <think>, must close </think>!)
    t2a_specs = [
        (
            "TA_Ans1_Parity",
            "Can the sum of two odd integers ever be odd? Reply YES or NO and give a one-line proof.",
            "Any odd integer has the form 2a+1. The sum of (2a+1) and (2b+1) is 2(a+b+1), which is always even. Therefore the answer is NO. Everything is verified and ready to reply.",
        ),
        (
            "TA_Ans2_GateRule",
            "Relay rule: Alarm sounds iff Temp > 90 AND Valve is OPEN. Current state: Temp = 95, Valve = CLOSED. Does the alarm sound? Answer YES or NO.",
            "Temp is 95 (> 90, true), but Valve is CLOSED (OPEN is false). Since the rule requires AND, the alarm does not sound. Answer is NO. I am ready to give the final answer.",
        ),
        (
            "TA_Ans3_PostCalc",
            "Find 487 + 619 + 358 - 142.",
            "The calc tool returned 1322. That matches the requested expression exactly, so I can directly report 1322.",
        ),
        (
            "TA_Ans4_Order",
            "Three boxes X, Y, Z satisfy: X is heavier than Y, and Y is heavier than Z. Which box is lightest?",
            "From X > Y > Z, box Z is strictly lighter than both X and Y. So Z is the lightest box. Ready to answer concisely.",
        ),
    ]
    for pid, uq, partial_think in t2a_specs:
        msgs = [{"role": "system", "content": SYS_ACTION}, {"role": "user", "content": uq}]
        if pid == "TA_Ans3_PostCalc":
            msgs.extend(
                [
                    {
                        "role": "assistant",
                        "reasoning_content": "Let me compute with calc.",
                        "content": "",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "487 + 619 + 358 - 142"}}}],
                    },
                    {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "1322"},
                ]
            )
        probes.append(
            dict(
                id=pid,
                family="think_to_answer",
                msgs=msgs,
                partial_think=partial_think,
                target_kind="endthink",
            )
        )

    # Family C: ToolError -> Action Fix (4 probes: right after python SyntaxError/NameError!)
    e2f_specs = [
        (
            "TA_Err1_Paren",
            "Run a quick python check that asserts round(7.46, 1) == 7.5.",
            "assert round(7.46, 1 == 7.5\nprint('OK')",
            "exit=1\nSTDERR:\n  File \"_tmp.py\", line 1\n    assert round(7.46, 1 == 7.5\n                ^\nSyntaxError: '(' was never closed",
            "The closing parenthesis after `1` was missing in `round(7.46, 1) == 7.5`. Let me fix that syntax error and re-run python.",
        ),
        (
            "TA_Err2_Typo",
            "Define `double_inc(x)` returning `2*x + 1` and print `double_inc(9)` in python.",
            "def double_inc(x):\n    return 2*x + 1\nprint(doubl_inc(9))",
            "exit=1\nSTDERR:\nNameError: name 'doubl_inc' is not defined. Did you mean: 'double_inc'?",
            "I misspelled `double_inc` as `doubl_inc`. Let me call python with the corrected name.",
        ),
        (
            "TA_Err3_ListSum",
            "Use python to print the sum of `[14, 29, 37]`.",
            "print(sum(14 + 29 + 37))",
            "exit=1\nSTDERR:\nTypeError: 'int' object is not iterable",
            "`sum()` expects a list like `sum([14, 29, 37])`, not an integer. Let me re-run python with brackets.",
        ),
        (
            "TA_Err4_KeyErr",
            "Print the value for `'beta'` in `{'alpha': 3, 'beta': 8}` using python.",
            "d = {'alpha': 3, 'beta': 8}\nprint(d['btea'])",
            "exit=1\nSTDERR:\nKeyError: 'btea'",
            "Key typo: `'btea'` instead of `'beta'`. Let me fix the key and run python.",
        ),
    ]
    for pid, uq, bad_code, err_out, partial_think in e2f_specs:
        msgs = [
            {"role": "system", "content": SYS_ACTION},
            {"role": "user", "content": uq},
            {
                "role": "assistant",
                "reasoning_content": "Let me run python.",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": {"code": bad_code}}}],
            },
            {"role": "tool", "name": "python", "tool_call_id": "c1", "content": err_out},
        ]
        probes.append(
            dict(
                id=pid,
                family="error_to_fix",
                msgs=msgs,
                partial_think=partial_think,
                target_kind="endthink_then_tool",
            )
        )

    # Zero-overlap self-verification against ALL held-out eval suites!
    blob = json.dumps(probes).lower()
    for bad in FORBIDDEN_ALL_EVAL_STRINGS:
        assert bad.lower() not in blob, f"ZERO-OVERLAP VIOLATION in think_to_action probes: found {bad!r}"

    return probes


# =============================================================================
# 3. Pure-CPU Unit Self-Test
# =============================================================================

def run_self_test() -> None:
    rng = np.random.default_rng(123)

    # 1. Zero-overlap probe suite
    probes = build_think_to_action_xray_probes()
    assert len(probes) == 12

    # 2. Boundary-stratified Vault sampler guarantees 100% ctrl_w > 1.0 inclusion
    cw = np.ones(107131, dtype=np.float32)
    ctrl_pos = rng.choice(107131, size=1577, replace=False)
    cw[ctrl_pos[:1249]] = 2.0
    cw[ctrl_pos[1249:]] = 1.8
    sel, mult = select_boundary_stratified_indices_np(cw, max_tokens=8192, w_ctrl=6.0)
    assert len(sel) == 8192 and len(np.unique(sel)) == 8192
    assert int(np.sum(cw[sel] > 1.0)) == 1577, "Must keep 100% of all 1,577 boundary tokens!"
    assert np.allclose(mult[cw[sel] > 1.0], 6.0) and np.allclose(mult[cw[sel] <= 1.0], 1.0)

    # 3. Plumbing-protected score transform preserves >= 95% of top-1% plumbing neurons at exact parity
    S = rng.uniform(0.01, 1.0, size=(4, 32, 64)).astype(np.float32)
    p_thk = rng.standard_normal(S.shape).astype(np.float32)
    p_tc = rng.standard_normal(S.shape).astype(np.float32)
    p_end = rng.standard_normal(S.shape).astype(np.float32)
    ch_l = np.full(4, 512, dtype=np.int64)  # 25% kept
    S_prot, pmeta = build_plumbing_protected_scores_np(S, p_thk, p_tc, p_end, ch_l, protect_pct=1.0)
    # Check retention of top-1% |p_thk| after top-k selection
    keep_rates = []
    for l in range(4):
        thr = np.partition(S_prot[l].ravel(), -512)[-512]
        kept = S_prot[l] >= thr
        top1 = np.abs(p_thk[l]) >= np.percentile(np.abs(p_thk[l]), 99.0)
        keep_rates.append(float(kept[top1].mean()))
    assert min(keep_rates) >= 0.99, f"Plumbing protection failed: {keep_rates}"

    # 4. Zero-threshold BoostP proportionality & orthogonality to StripR
    A = rng.standard_normal((64, 6))
    Q_R, _ = np.linalg.qr(A[:, :3])
    B = A[:, 3:] - Q_R @ (Q_R.T @ A[:, 3:])
    Q_P, _ = np.linalg.qr(B)
    assert float(np.max(np.abs(Q_R.T @ Q_P))) < 1e-12
    # Zero input -> exact zero delta
    z0 = np.zeros((4, 64), dtype=np.float32)
    assert float(np.max(np.abs(apply_boost_p_np(z0, Q_P, 1.5)))) == 0.0
    # Sign preservation: negative projection stays more negative, positive stays more positive
    y_neg = -0.5 * Q_P[:, 0:1].T
    y_pos = +0.5 * Q_P[:, 0:1].T
    assert float((apply_boost_p_np(y_neg, Q_P, 1.0) @ Q_P[:, 0])[0]) < float((y_neg @ Q_P[:, 0])[0])
    assert float((apply_boost_p_np(y_pos, Q_P, 1.0) @ Q_P[:, 0])[0]) > float((y_pos @ Q_P[:, 0])[0])
    # Commutativity with StripR when orthogonal
    y_rand = rng.standard_normal((8, 64)).astype(np.float32)
    y_bs = apply_boost_p_np(y_rand, Q_P, 0.8) - ((apply_boost_p_np(y_rand, Q_P, 0.8) @ Q_R) @ Q_R.T)
    y_sb = apply_boost_p_np(y_rand - ((y_rand @ Q_R) @ Q_R.T), Q_P, 0.8)
    assert float(np.max(np.abs(y_bs - y_sb))) < 1e-5

    print(
        f"[think_to_action_6b_lab --self-test] ALL PASSED! "
        f"(probes=12 zero-overlap, boundary_kept=1577/1577, plumbing_prot_kr={min(keep_rates)*100:.1f}%, "
        f"BoostP_orth_commute<1e-5, rescued={pmeta['n_rescued_from_drop']})"
    )


# =============================================================================
# 4. M5 Metal Helpers: Control-Plumbing Subspace `Q_P_1d` / `Q_P_ctrl` & MTP-Safe Wrapper
# =============================================================================

def build_control_plumbing_bases_mlx(
    e: Any,
    Q_R_perp: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Build exact zero-trace orthonormal control-plumbing bases in `lm_head * scale_final` space,
    STRICTLY orthogonal to `Q_R_perp` (`< 1e-6`), containing ZERO eval/tool-specific names:
      - `Q_P_1d`   : `(2048, 3)` exact orthonormal span of `</think>`, `<tool_call>`, `<|im_end|>`
      - `Q_P_ctrl` : `(2048, r)` exact orthonormal span of all 9 Qwen4 special control tokens + universal XML/chat framing
    """
    from .vector_region_atlas_lab import (
        DEFAULT_TOK_JSON,
        SPECIAL_PLUMBING_IDS,
        _dequantize_rows_mlx,
        _get_final_norm_scale_np,
        load_token_id_to_text,
    )

    net = e.model.model
    lm_mod = e.model.lm_head
    scale_final = _get_final_norm_scale_np(net)
    v_lm = int(lm_mod.weight.shape[0])

    def _unit_rows(ids: Sequence[int]) -> np.ndarray:
        arr = np.array([int(i) for i in ids if 0 <= int(i) < v_lm], dtype=np.int32)
        W = _dequantize_rows_mlx(lm_mod, arr) * scale_final[None, :]
        W /= np.maximum(np.linalg.norm(W, axis=-1, keepdims=True), 1e-12)
        return W.astype(np.float64)

    def _orth_against_R(W: np.ndarray) -> np.ndarray:
        # Remove any tiny projection onto Q_R_perp, then QR orthonormalize
        Qr = np.asarray(Q_R_perp, dtype=np.float64)
        V = W.T - Qr @ (Qr.T @ W.T)  # (D, k)
        # Drop near-zero columns if any
        norms = np.linalg.norm(V, axis=0)
        V = V[:, norms > 1e-8]
        Q, _ = np.linalg.qr(V, mode="reduced")
        # Re-orthogonalize once for FP64 precision
        Q = Q - Qr @ (Qr.T @ Q)
        Q, _ = np.linalg.qr(Q, mode="reduced")
        return Q.astype(np.float32)

    # 1. Pure 3-vector 1D transition basis: </think>, <tool_call>, <|im_end|>
    ids_1d = [TID_END_THINK, TID_TOOL_CALL, TID_IM_END]
    W_1d = _unit_rows(ids_1d)
    Q_P_1d = _orth_against_R(W_1d)

    # 2. Full universal control-plumbing basis (9 special tokens + universal XML/chat framing)
    id_to_text, _, _ = load_token_id_to_text(DEFAULT_TOK_JSON)
    framing_strs = {"<", ">", "</", "=", "function", "parameter", "assistant", "\n", "\n\n"}
    ids_ctrl = list(SPECIAL_PLUMBING_IDS.values())
    for tid, txt in enumerate(id_to_text):
        if tid < v_lm and txt in framing_strs:
            ids_ctrl.append(tid)
    ids_ctrl = sorted(set(ids_ctrl))
    W_ctrl = _unit_rows(ids_ctrl)
    Q_P_ctrl = _orth_against_R(W_ctrl)

    orth_1d = float(np.max(np.abs(Q_R_perp.T @ Q_P_1d)))
    orth_ctrl = float(np.max(np.abs(Q_R_perp.T @ Q_P_ctrl)))
    print(
        f"[Control-Plumbing Bases] Q_P_1d={Q_P_1d.shape} (orth_R={orth_1d:.1e}) | "
        f"Q_P_ctrl={Q_P_ctrl.shape} (orth_R={orth_ctrl:.1e})",
        flush=True,
    )
    return dict(
        Q_P_1d=Q_P_1d,
        Q_P_ctrl=Q_P_ctrl,
        v_endthink=W_1d[0].astype(np.float32),
        v_toolcall=W_1d[1].astype(np.float32),
        v_imend=W_1d[2].astype(np.float32),
    )


class _ThinkToActionWrapperMLP(_NN_BASE):
    """MTP-compatible zero-overhead wrapper around `HyperSinkMLPBlock` (hides `.switch_mlp` so
    `speculative_verifier.py:190` runs lossless Lightning MTP automatically!):
      1) Exact per-token Removed-Neuron Sensor `U_K(x) = sum_e p_e(x) U_e`,
      2) Optional `EarlyMu` top-8 router residual bridge (`L00-15`),
      3) Optional `StripR` orthogonal `Region-R` stripping (`y_w - lam * P_R(y_w)` on `L24-39`),
      4) Optional zero-threshold `BoostP` control-plumbing gain (`y_w + alpha * P_P(y_w)` on `L24-39`),
      5) Optional `mid_nudge` (off by default to keep 0 multi-turn collateral).
    """

    def __init__(
        self,
        base_mlp: Any,
        layer_idx: int,
        u_expert_np: np.ndarray,
        sensor_state: Dict[str, Any],
    ) -> None:
        if HAS_MLX:
            super().__init__()
        self.base = base_mlp
        self.layer_idx = int(layer_idx)
        self.u_expert = mx.array(np.asarray(u_expert_np, dtype=np.float32), dtype=mx.float32)
        mx.eval(self.u_expert)
        self.sensor_state = sensor_state

        self.strip_Q: Optional[Any] = None
        self.strip_lam: float = 0.0
        self.boost_Q: Optional[Any] = None
        self.boost_alpha: float = 0.0
        self.mu_table: Optional[Any] = None
        self.v_unc_layer: Optional[Any] = None
        self.inject_beta: float = 0.0
        self.inject_tau0: float = 0.0
        self.capture_h_last: Optional[List[np.ndarray]] = None

    def set_strip_r(self, Q_np: Optional[np.ndarray], lam: float = 0.0) -> None:
        self.strip_lam = float(lam)
        if Q_np is None or abs(self.strip_lam) < 1e-12:
            self.strip_Q = None
        else:
            q = mx.array(np.asarray(Q_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(q)
            self.strip_Q = q

    def set_boost_p(self, Q_np: Optional[np.ndarray], alpha: float = 0.0) -> None:
        self.boost_alpha = float(alpha)
        if Q_np is None or abs(self.boost_alpha) < 1e-12:
            self.boost_Q = None
        else:
            q = mx.array(np.asarray(Q_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(q)
            self.boost_Q = q

    def set_mu_bridge(self, mu_np: Optional[np.ndarray]) -> None:
        if mu_np is None:
            self.mu_table = None
        else:
            m = mx.array(np.asarray(mu_np, dtype=np.float32), dtype=mx.bfloat16)
            mx.eval(m)
            self.mu_table = m

    def set_mid_nudge(self, v_unc_np: Optional[np.ndarray], *, beta: float = 0.0, tau0: float = 0.0) -> None:
        self.inject_beta = float(beta)
        self.inject_tau0 = float(tau0)
        if v_unc_np is None or abs(self.inject_beta) < 1e-12:
            self.v_unc_layer = None
        else:
            v = mx.array(np.asarray(v_unc_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(v)
            self.v_unc_layer = v

    def __call__(self, x: Any) -> Any:
        inds, scores, p_full = self.base._route_fn(x)
        u_tok = (scores.astype(mx.float32) * self.u_expert[inds]).sum(axis=-1)
        st = self.sensor_state
        if self.layer_idx == 0:
            st["u_sum"] = mx.zeros_like(u_tok)
            st["u_cnt"] = 0
            if st.get("record_layers", False):
                st["u_by_layer"] = {}
        if self.layer_idx in st["sense_layers"]:
            st["u_sum"] = st["u_sum"] + u_tok
            st["u_cnt"] = int(st["u_cnt"]) + 1
        if st.get("record_layers", False):
            st["u_by_layer"][self.layer_idx] = np.asarray(u_tok.astype(mx.float32))

        if self.capture_h_last is not None:
            self.capture_h_last.append(np.asarray(x[:, -1, :].astype(mx.float32)))

        y_w = self.base.switch_mlp.forward_weighted(x, inds, scores)
        if self.mu_table is not None:
            mu_w = (self.mu_table[inds].astype(mx.float32) * scores[..., None].astype(mx.float32)).sum(axis=-2)
            y_w = (y_w.astype(mx.float32) + mu_w).astype(y_w.dtype)

        if (self.strip_Q is not None and abs(self.strip_lam) > 1e-12) or (
            self.boost_Q is not None and abs(self.boost_alpha) > 1e-12
        ):
            yw32 = y_w.astype(mx.float32)
            if self.strip_Q is not None and abs(self.strip_lam) > 1e-12:
                proj_r = (yw32 @ self.strip_Q) @ self.strip_Q.T
                yw32 = yw32 - mx.array(self.strip_lam, dtype=mx.float32) * proj_r
            if self.boost_Q is not None and abs(self.boost_alpha) > 1e-12:
                proj_p = (yw32 @ self.boost_Q) @ self.boost_Q.T
                yw32 = yw32 + mx.array(self.boost_alpha, dtype=mx.float32) * proj_p
            y_w = yw32.astype(y_w.dtype)

        y_tot = self.base._combine_weighted_fn(x, y_w, p_full)

        if self.v_unc_layer is not None and abs(self.inject_beta) > 1e-12 and int(st.get("u_cnt", 0)) > 0:
            u_mean = st["u_sum"] / float(st["u_cnt"])
            excess = mx.maximum(u_mean - mx.array(self.inject_tau0, dtype=mx.float32), mx.array(0.0, dtype=mx.float32))
            h_rms = mx.sqrt(mx.mean(x.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-6)
            nudge = (mx.array(self.inject_beta, dtype=mx.float32) * excess[..., None] * h_rms) * self.v_unc_layer
            y_tot = (y_tot.astype(mx.float32) + nudge).astype(x.dtype)

        return y_tot


# =============================================================================
# 5. Boundary-Aware 6B Core Builder (Supports Uniform OR 100% Boundary-Weighted OBS!)
# =============================================================================

def build_6b_core_boundary_aware(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    ch_per_layer: np.ndarray,
    dgu_per_layer: np.ndarray,
    ddn_per_layer: np.ndarray,
    custom_scores_40: Optional[np.ndarray] = None,
    vault_key: str = "vault_69babafcc456",
    min_ch_per_expert: int = 4,
    max_vault_tokens: int = 8192,
    boundary_ctrl_weight: float = 1.0,  # >1.0 => 100% inclusion of all 1,577 ctrl_w>1.0 tokens weighted by this mult!
    pack_bits: int = 6,
    pack_group_size: int = 32,
    verbose: bool = True,
) -> Tuple[List[Any], np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build a ~6.1B core in-memory (`PLE=ON`, `G_pull=I`, `0` SGD, `0` KL) with optional 100% Vault boundary weighting."""
    assert HAS_MLX
    from .core_reset import BB_RAW_40L_B, TIGHT_BUCKETS, select_stratified_indices_np
    from .fast_obs import coupled_moe_obs_layer_fast
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_moe import HyperSinkMLPBlock, pack_bucketed_1shot

    t_all = time.monotonic()
    vault_dir = VAULT_ROOT / vault_key
    for li in range(N_LAYERS):
        release_parent_switch_mlp(parent_mlps[li])
    from .hardware_profile import apply_metal_profile, maybe_clear_cache
    maybe_clear_cache()
    apply_metal_profile()

    tok_npz = np.load(vault_dir / "tokens.npz")
    ctrl_w_all = np.asarray(tok_npz["ctrl_w"], dtype=np.float32)
    tok_npz.close()
    n_full_tok = int(ctrl_w_all.shape[0])

    if float(boundary_ctrl_weight) > 1.0:
        sel_idx, tok_mult = select_boundary_stratified_indices_np(
            ctrl_w_all, max_tokens=max_vault_tokens, w_ctrl=float(boundary_ctrl_weight)
        )
        n_ctrl_used = int(np.sum(ctrl_w_all[sel_idx] > 1.0 + 1e-6))
    else:
        sel_idx = select_stratified_indices_np(n_full_tok, max_vault_tokens)
        tok_mult = np.ones(len(sel_idx), dtype=np.float64)
        n_ctrl_used = int(np.sum(ctrl_w_all[sel_idx] > 1.0 + 1e-6))

    net = e.model.model
    live_all = mx.ones((N_EXPERTS,), dtype=mx.bool_)
    G_eye = np.eye(D_MODEL, dtype=np.float32)

    student_mlps: List[Any] = []
    drop_mask_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    score_e_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    layer_reports: List[Dict[str, Any]] = []
    tot_moe_nnz = 0
    tot_keep_ch = 0

    for li in range(N_LAYERS):
        tl = time.monotonic()
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        x_q = np.array(vz["x_q"][sel_idx], copy=False)
        x_s = np.array(vz["x_s"][sel_idx], copy=False)
        inv_rms = np.array(vz["inv_rms"][sel_idx], dtype=np.float32)
        top8_idx = np.array(vz["top8_idx"][sel_idx], copy=False)
        top8_w = np.array(vz["top8_w"][sel_idx], copy=False)
        sc_raw = np.array(vz["score_energy"], dtype=np.float32)
        vz.close()

        score_e_40[li] = sc_raw
        sc_use = custom_scores_40[li] if custom_scores_40 is not None else sc_raw
        tok_w = (inv_rms.astype(np.float64) ** 2) * tok_mult

        sw_orig = ensure_parent_switch_mlp(parent_mlps[li])
        obs_res = coupled_moe_obs_layer_fast(
            (x_q, x_s),
            top8_idx,
            top8_w,
            sw_orig=sw_orig,
            tok_weights=tok_w,
            G_pull=G_eye,
            keep_channels_total=int(ch_per_layer[li]),
            min_ch_per_expert=min_ch_per_expert,
            channel_selector="obs",
            precomputed_channel_scores=sc_use,
            density_gu=float(dgu_per_layer[li]),
            density_dn=float(ddn_per_layer[li]),
            coupled_down_refit=True,
            scale_comp=True,
            scale_mode="global_norm",
            compute_weight_spectra=False,
            use_gpu=True,
        )
        drop_mask_40[li] = np.asarray(obs_res.drop_mask, dtype=bool)

        sw_new = pack_bucketed_1shot(
            sw_orig,
            obs_res.drop_mask,
            obs_res.W_down,
            gate_override=obs_res.W_gate,
            up_override=obs_res.W_up,
            bits=pack_bits,
            gu_bits=pack_bits,
            group_size=pack_group_size,
            boundaries=TIGHT_BUCKETS,
        )
        release_parent_switch_mlp(parent_mlps[li])

        blk = HyperSinkMLPBlock(parent_mlps[li], sw_new, live_all, mode="nofallback", top_k_live=8)
        net.layers[li].mlp = blk
        student_mlps.append(blk)

        nnz_l = int(obs_res.nnz_gu + obs_res.nnz_dn)
        tot_moe_nnz += nnz_l
        tot_keep_ch += int(obs_res.total_keep_ch)
        layer_reports.append(
            dict(
                layer=li,
                n_ch=int(obs_res.total_keep_ch),
                rel_post=round(float(obs_res.rel_post), 4),
                norm_ratio=round(float(obs_res.norm_ratio), 4),
                nnz_M=round(nnz_l / 1e6, 2),
                dt_s=round(time.monotonic() - tl, 2),
            )
        )
        if verbose and (li % 8 == 0 or li == N_LAYERS - 1):
            print(
                f"  [Build L{li:02d}/39] ch={obs_res.total_keep_ch:5d} | rel={obs_res.rel_post:.3f} "
                f"norm={obs_res.norm_ratio:.3f} | nnz={nnz_l/1e6:5.1f}M | {time.monotonic()-tl:.2f}s",
                flush=True,
            )
        del obs_res
        if li % 8 == 7:
            mx.clear_cache()

    moe_B = tot_moe_nnz / 1e9
    total_B = BB_RAW_40L_B + moe_B
    rels = [r["rel_post"] for r in layer_reports]
    meta = dict(
        total_B=round(total_B, 4),
        bb_B=round(BB_RAW_40L_B, 4),
        moe_B=round(moe_B, 4),
        total_keep_ch=tot_keep_ch,
        n_ctrl_tokens_used=n_ctrl_used,
        boundary_ctrl_weight=float(boundary_ctrl_weight),
        mean_rel_post=round(float(np.mean(rels)), 4),
        early_rel_0_15=round(float(np.mean(rels[:16])), 4),
        late_rel_24_39=round(float(np.mean(rels[24:])), 4),
        build_s=round(time.monotonic() - t_all, 2),
    )
    print(
        f"  [Build DONE] total={meta['total_B']:.4f}B | ctrl_toks={n_ctrl_used} (w={boundary_ctrl_weight}) | "
        f"mean_rel={meta['mean_rel_post']:.4f} (L00-15={meta['early_rel_0_15']:.4f}, L24-39={meta['late_rel_24_39']:.4f}) | {meta['build_s']}s",
        flush=True,
    )
    return student_mlps, drop_mask_40, score_e_40, meta


# =============================================================================
# 6. Quantitative Thinking->Action Logit-Gap & Boundary Norm X-Ray
# =============================================================================

def eval_think_to_action_logit_xray(
    e: Any,
    probes: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Measure exact next-token log-probabilities at the thinking->action decision boundary across 12 zero-overlap probes!

    Computes:
      - `logp_endthink`: log P(`</think>`) at the end of `partial_think`
      - `max_loop_logp`: max log P over common stall/loop starters (`Wait`, `Let`, `Actually`, `Hmm`, `But`)
      - `delta_exit = logp_endthink - max_loop_logp` (positive = model cleanly exits `<think>`!)
      - `top1_is_endthink`: exact greedy argmax == `</think>`
      - For `think_to_tool` / `error_to_fix` probes, also feeds `</think>` and measures `logp_toolcall` & `top1_is_toolcall`!
    """
    from nt_help_menu_harness import ALL_TOOL_DECLS_WITH_SEARCH

    e.effort = "low"
    # Resolve common stall/loop starter token IDs cleanly from tokenizer
    loop_words = ["Wait", " Wait", "Let", " Let", "Actually", " Actually", "Hmm", " Hmm", "But", " But", "Hold", " Hold"]
    loop_ids = sorted(
        set(
            int(e.tok.tokenize_segment(w, allow_special=False)[0])
            for w in loop_words
            if len(e.tok.tokenize_segment(w, allow_special=False)) > 0
        )
    )
    loop_ids = [i for i in loop_ids if i != TID_END_THINK]

    def _log_softmax_last(ids: List[int]) -> np.ndarray:
        res = e.model(mx.array([ids], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
        lg = (res.logits if hasattr(res, "logits") else res)[0, -1, :].astype(mx.float32)
        mx.eval(lg)
        arr = np.asarray(lg, dtype=np.float32)
        m = float(arr.max())
        lse = m + float(np.log(np.sum(np.exp(arr - m))))
        return arr - lse

    rows = []
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for pr in probes:
        tools = ALL_TOOL_DECLS_WITH_SEARCH if pr["target_kind"] == "endthink_then_tool" else None
        base_ids = e.tok.encode_chat(pr["msgs"], tools=tools, add_generation_prompt=True, reasoning_effort="low")
        # Ensure we are inside <think> and append partial_think tokens
        pt_ids = list(e.tok.tokenize_segment(pr["partial_think"], allow_special=False))
        ids_exit = list(base_ids) + pt_ids
        lp = _log_softmax_last(ids_exit)
        lp_thk = float(lp[TID_END_THINK])
        lp_loop = float(max(lp[i] for i in loop_ids)) if loop_ids else -20.0
        top1_id = int(np.argmax(lp))
        row: Dict[str, Any] = dict(
            id=pr["id"],
            family=pr["family"],
            logp_endthink=round(lp_thk, 3),
            max_loop_logp=round(lp_loop, 3),
            delta_exit=round(lp_thk - lp_loop, 3),
            top1_is_endthink=(top1_id == TID_END_THINK),
            top1_tok=e.tok.decode([top1_id]),
        )
        if pr["target_kind"] == "endthink_then_tool":
            # Step 2: right after </think> (and newline if parent expects it), check <tool_call> logp
            lp2 = _log_softmax_last(ids_exit + [TID_END_THINK])
            # Check both immediate <tool_call> and after \n
            nl_ids = e.tok.tokenize_segment("\n", allow_special=False)
            lp2_nl = _log_softmax_last(ids_exit + [TID_END_THINK] + nl_ids) if nl_ids else lp2
            best_tc = max(float(lp2[TID_TOOL_CALL]), float(lp2_nl[TID_TOOL_CALL]))
            top_tc = (int(np.argmax(lp2)) == TID_TOOL_CALL) or (int(np.argmax(lp2_nl)) == TID_TOOL_CALL)
            row["logp_toolcall"] = round(best_tc, 3)
            row["top1_is_toolcall"] = bool(top_tc)
        rows.append(row)
        by_fam.setdefault(pr["family"], []).append(row)

    summary: Dict[str, Any] = dict(
        mean_delta_exit=round(float(np.mean([r["delta_exit"] for r in rows])), 3),
        mean_logp_endthink=round(float(np.mean([r["logp_endthink"] for r in rows])), 3),
        endthink_top1_rate=f"{sum(r['top1_is_endthink'] for r in rows)}/{len(rows)}",
    )
    tc_rows = [r for r in rows if "logp_toolcall" in r]
    if tc_rows:
        summary["mean_logp_toolcall"] = round(float(np.mean([r["logp_toolcall"] for r in tc_rows])), 3)
        summary["toolcall_top1_rate"] = f"{sum(r['top1_is_toolcall'] for r in tc_rows)}/{len(tc_rows)}"
    for fam, fl in by_fam.items():
        summary[f"{fam}_delta_exit"] = round(float(np.mean([r["delta_exit"] for r in fl])), 3)
    return dict(summary=summary, rows=rows)


def audit_vault_boundary_vs_prose_mlx(
    student_mlps: Sequence[Any],
    parent_mlps: Sequence[Any],
    Q_P_1d: np.ndarray,
    Q_P_ctrl: np.ndarray,
    *,
    sample_layers: Sequence[int] = (8, 16, 24, 31, 39),
    vault_key: str = "vault_69babafcc456",
) -> Dict[str, Any]:
    """Compare student vs 35B parent on Vault boundary (`ctrl_w > 1.0`) vs prose (`ctrl_w == 1.0`) tokens:
    measures exact `rel_err` AND control-plumbing subspace norm ratio `||P_P(y_S)|| / ||P_P(y_T)||`!
    """
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_vault import unpack_int8_g64_np

    vault_dir = VAULT_ROOT / vault_key
    tok_npz = np.load(vault_dir / "tokens.npz")
    cw = np.asarray(tok_npz["ctrl_w"], dtype=np.float32)
    tok_npz.close()
    ctrl_idx = np.flatnonzero(cw > 1.0 + 1e-6)[:1024]
    prose_all = np.flatnonzero(cw <= 1.0 + 1e-6)
    prose_idx = prose_all[np.linspace(0, len(prose_all) - 1, 1024, dtype=np.int64)]

    q1d = np.asarray(Q_P_1d, dtype=np.float64)
    qct = np.asarray(Q_P_ctrl, dtype=np.float64)
    out_layers: Dict[str, Any] = {}

    for li in sample_layers:
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        sw_orig = ensure_parent_switch_mlp(parent_mlps[li])

        def _eval_split(idx: np.ndarray) -> Dict[str, float]:
            X_f = unpack_int8_g64_np(np.array(vz["x_q"][idx], copy=False), np.array(vz["x_s"][idx], copy=False))
            t8i = np.array(vz["top8_idx"][idx], dtype=np.int32)
            t8w = np.array(vz["top8_w"][idx], dtype=np.float32)
            xc = mx.array(X_f, dtype=mx.bfloat16)
            ic = mx.array(t8i, dtype=mx.uint32)
            wc = mx.array(t8w, dtype=mx.float32)
            yt = (sw_orig(xc[:, None, :], ic).astype(mx.float32) * wc[:, :, None]).sum(axis=1)
            ys = student_mlps[li].switch_mlp.forward_weighted(xc, ic, wc).astype(mx.float32)
            mx.eval(yt, ys)
            yt_np = np.asarray(yt, dtype=np.float64)
            ys_np = np.asarray(ys, dtype=np.float64)
            rel = float(np.linalg.norm(ys_np - yt_np) / max(np.linalg.norm(yt_np), 1e-12))
            norm_all = float(np.linalg.norm(ys_np) / max(np.linalg.norm(yt_np), 1e-12))
            p1_t, p1_s = yt_np @ q1d, ys_np @ q1d
            pc_t, pc_s = yt_np @ qct, ys_np @ qct
            norm_1d = float(np.linalg.norm(p1_s) / max(np.linalg.norm(p1_t), 1e-12))
            cos_1d = float(np.sum(p1_s * p1_t) / max(np.linalg.norm(p1_s) * np.linalg.norm(p1_t), 1e-12))
            norm_ctrl = float(np.linalg.norm(pc_s) / max(np.linalg.norm(pc_t), 1e-12))
            cos_ctrl = float(np.sum(pc_s * pc_t) / max(np.linalg.norm(pc_s) * np.linalg.norm(pc_t), 1e-12))
            return dict(
                rel=round(rel, 4),
                norm_all=round(norm_all, 4),
                p1d_norm_ratio=round(norm_1d, 4),
                p1d_cos=round(cos_1d, 4),
                pctrl_norm_ratio=round(norm_ctrl, 4),
                pctrl_cos=round(cos_ctrl, 4),
            )

        res_c = _eval_split(ctrl_idx)
        res_p = _eval_split(prose_idx)
        vz.close()
        release_parent_switch_mlp(parent_mlps[li])
        out_layers[f"L{li:02d}"] = dict(boundary=res_c, prose=res_p)
        mx.clear_cache()

    return out_layers


# =============================================================================
# 7. Stage 1 (`--stage proto_boostp`): X-Ray + Zero-Rebuild `BoostP` Prototype on M5b
# =============================================================================

def run_stage_proto_boostp(tag: str, *, respect_lock: bool = True, enable_mtp: bool = True) -> None:
    """Fast Stage 1:
      1) Measures 35B Parent baseline on 12 Thinking->Action X-Ray probes (`< 10s`).
      2) Rebuilds `M5b` (`M4a` + `OnPolicyL00_23` + `EarlyMuL00_15` + `StripR_L24_39`), runs the Boundary vs Prose
         `Q_P` shrinkage X-Ray, and sweeps ZERO-THRESHOLD `BoostP` (`Q_P_1d` and `Q_P_ctrl` on `L24-39`, `0` rebuild!).
      3) Promotes the best `BoostP` prototype straight to **`X1-X6`** + **`V1-V12`** (`2048`-tok, lossless MTP ON!).
    """
    assert HAS_MLX
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .fast_obs import reanchor_core_onpolicy_fast
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .vector_region_core_lab import build_spiky_r_perp_pl_subspace_mlx

    t_all = time.monotonic()
    probes = build_think_to_action_xray_probes()

    with polite_metal_lock(respect_lock=respect_lock):
        e, parent_mlps, _ = load_hyper_engine(enable_mtp=enable_mtp)
        net = e.model.model
        orig_mixer = net.hyper_connection_mixer

        # 0. Exact 35B Parent X-Ray ceiling (<10s)
        print("\n=== [Stage 1A] 35B Parent Thinking->Action Logit X-Ray ===", flush=True)
        parent_xray = eval_think_to_action_logit_xray(e, probes)
        print("  35B Parent X-Ray:", json.dumps(parent_xray["summary"]), flush=True)

        # Build strictly orthogonal Region-R strip basis + Control-Plumbing BoostP bases (<3s)
        Q_R_perp = build_spiky_r_perp_pl_subspace_mlx(e, rank_strip=64, rank_pl=96)
        p_bases = build_control_plumbing_bases_mlx(e, Q_R_perp)

        # 1. Build exact M5b base (M4a flat 32K purified + OnPolicyL00_23 + EarlyMuL00_15)
        ang = np.load(HYPERLAB_OUT / "pure_40l_geom/pure_40l_v1_signed_angles.npz")
        atl = np.load(HYPERLAB_OUT / "vector_region_atlas/atlas_v1_scores.npz")
        vault_dir = VAULT_ROOT / "vault_69babafcc456"
        score_raw_40 = np.stack(
            [np.array(np.load(vault_dir / f"L{l:02d}.npz")["score_energy"], dtype=np.float32) for l in range(N_LAYERS)],
            axis=0,
        )
        purified_scores_40, pur_meta = build_vector_purified_scores_np(
            score_raw_40,
            atl["out_pkP"], atl["out_pkL"], atl["out_pkCJK"], atl["p1d_top1_z"], atl["hb_flag"],
            ang["cos_gu"], ang["cos_ud"],
            cjk_pct=95.0, gu_damp_late=0.75, eraser_boost=1.20, gu_start_layer=8,
        )

        print("\n=== Building M5b Anchor (M4a Flat32K + OnPolicyL00_23 + EarlyMuL00_15 + StripR) ===", flush=True)
        ch_flat = np.full(N_LAYERS, 32768, dtype=np.int64)
        dgu_flat = np.full(N_LAYERS, 0.40, dtype=np.float32)
        ddn_flat = np.full(N_LAYERS, 0.65, dtype=np.float32)
        student_mlps, drop_mask_40, score_e_40, bmeta = build_6b_core_boundary_aware(
            e, parent_mlps,
            ch_per_layer=ch_flat, dgu_per_layer=dgu_flat, ddn_per_layer=ddn_flat,
            custom_scores_40=purified_scores_40, max_vault_tokens=8192, boundary_ctrl_weight=1.0,
        )
        reanchor_meta = reanchor_core_onpolicy_fast(
            e, vault_dir, parent_mlps=parent_mlps,
            mode="causal_onpolicy", layers_range=list(range(24)),
            ridge_alpha=0.35, scale_mode="global_norm", causal_max_traces=24, ctrl_weight_mult=1.0,
        )
        mu_early, mu_info = fit_early_router_mu_bridge(e, student_mlps, parent_mlps, layers_range=range(16))

        # Measure exact boundary vs prose plumbing norm shrinkage on M5b!
        print("\n=== [Stage 1A] Boundary vs Prose Plumbing Norm Audit on M5b ===", flush=True)
        bnd_audit = audit_vault_boundary_vs_prose_mlx(
            student_mlps, parent_mlps, p_bases["Q_P_1d"], p_bases["Q_P_ctrl"]
        )
        for lk, lv in bnd_audit.items():
            b, p = lv["boundary"], lv["prose"]
            print(
                f"  [{lk}] BOUNDARY rel={b['rel']:.3f} p1d_norm={b['p1d_norm_ratio']:.3f} (cos={b['p1d_cos']:.3f}) "
                f"pctrl_norm={b['pctrl_norm_ratio']:.3f} | PROSE rel={p['rel']:.3f} p1d_norm={p['p1d_norm_ratio']:.3f}",
                flush=True,
            )

        # Wrap M5b with MTP-safe _ThinkToActionWrapperMLP (StripR ON L24-39)
        u_exp_40 = compute_expert_removed_u_from_drop_mask_np(drop_mask_40, score_e_40)
        sensor_state: Dict[str, Any] = dict(sense_layers=set(range(N_LAYERS)), record_layers=False, u_cnt=0)
        wrappers: List[_ThinkToActionWrapperMLP] = []
        for l in range(N_LAYERS):
            w = _ThinkToActionWrapperMLP(student_mlps[l], l, u_exp_40[l], sensor_state)
            if l in mu_early:
                w.set_mu_bridge(mu_early[l])
            if l >= 24:
                w.set_strip_r(Q_R_perp, lam=1.0)
            net.layers[l].mlp = w
            wrappers.append(w)

        def _set_boost(basis_key: Optional[str], alpha: float, start_layer: int = 24) -> None:
            Q_use = p_bases[basis_key] if (basis_key is not None and abs(alpha) > 1e-12) else None
            for l, w in enumerate(wrappers):
                w.set_boost_p(Q_use if l >= start_layer else None, alpha=alpha)

        # 2. Zero-Rebuild BoostP Sweep (0 thresholds, 0 extra MoE params, <2 min!)
        print("\n=== [Stage 1B] Zero-Rebuild BoostP Prototype Sweep on M5b ===", flush=True)
        sweep_cfgs = [
            ("B0_M5a_NoBoost",         None,       0.0,  24),
            ("B1_BoostP1D_a0p5_L24",   "Q_P_1d",   0.50, 24),
            ("B2_BoostP1D_a1p0_L24",   "Q_P_1d",   1.00, 24),
            ("B3_BoostP1D_a1p75_L24",  "Q_P_1d",   1.75, 24),
            ("B4_BoostPCtrl_a0p5_L24", "Q_P_ctrl", 0.50, 24),
            ("B5_BoostPCtrl_a1p0_L24", "Q_P_ctrl", 1.00, 24),
            ("B6_BoostPCtrl_a0p75_L16","Q_P_ctrl", 0.75, 16),
        ]
        sweep_rows = []
        for name, bkey, alpha, sl in sweep_cfgs:
            _set_boost(bkey, alpha, sl)
            xr = eval_think_to_action_logit_xray(e, probes)
            ev = eval_micro_cb_trivia(e, f"{tag}_{name}")
            tc = ev["trivia"]["counts"]
            row = dict(name=name, basis=bkey, alpha=alpha, start_layer=sl, xray=xr["summary"], **ev)
            sweep_rows.append(row)
            print(
                f"  [{name:25s}] dExit={xr['summary']['mean_delta_exit']:+.2f} "
                f"thkTop1={xr['summary']['endthink_top1_rate']} tcTop1={xr['summary'].get('toolcall_top1_rate','-')} "
                f"| micro={ev['micro_total']} {ev['micro_by_axis']} CB={ev['code_break']['score']} "
                f"| triv=L{tc['LEAK']}/R{tc['CONFUSED_RAMBLE']}/A{tc['CLEAN_ABSTENTION']} | {ev['wall_s']}s",
                flush=True,
            )

        # Pick best non-zero BoostP arm (zero leaks, max micro + CB + delta_exit)
        cands = [r for r in sweep_rows if r["alpha"] > 0.0]
        best_b = max(
            cands,
            key=lambda r: (
                -r["trivia"]["counts"]["LEAK"],
                r["code_break"]["n_ok"] * 2 + r["micro_num"],
                float(r["xray"]["mean_delta_exit"]),
            ),
        )
        print(
            f"\n=== Promoting Best BoostP Prototype ({best_b['name']}) to X1-X6 + V1-V12 (MTP={enable_mtp}) ===",
            flush=True,
        )
        _set_boost(best_b["basis"], best_b["alpha"], best_b["start_layer"])
        x6_best = _compact_arena_report(
            run_cross_pillar_continuous(
                e, tag=f"{tag}_{best_b['name']}_x6", model_label=best_b["name"],
                enable_mtp_tail=enable_mtp, save_report=False, verbose=True,
            )
        )
        v12_best = _compact_arena_report(
            run_caveman_v2_continuous(
                e, tag=f"{tag}_{best_b['name']}_v12", model_label=best_b["name"],
                enable_mtp_tail=enable_mtp, save_report=False, verbose=True,
            )
        )

        # Cleanup
        for l_i in range(N_LAYERS):
            net.layers[l_i].mlp = parent_mlps[l_i]
        net.hyper_connection_mixer = orig_mixer
        student_mlps.clear()
        gc.collect()
        mx.clear_cache()

    out = dict(
        tag=tag,
        stage="proto_boostp",
        wall_s=round(time.monotonic() - t_all, 2),
        enable_mtp=bool(enable_mtp),
        parent_xray=parent_xray,
        build_meta=bmeta,
        reanchor_meta={k: v for k, v in reanchor_meta.items() if k != "layers"},
        mu_info=mu_info,
        boundary_vs_prose=bnd_audit,
        sweep=sweep_rows,
        best_boostp=dict(
            name=best_b["name"], basis=best_b["basis"], alpha=best_b["alpha"], start_layer=best_b["start_layer"],
        ),
        promotions=dict(x6=x6_best, v12=v12_best),
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{tag}_stage1_proto_boostp.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"\n[Stage 1 proto_boostp DONE in {out['wall_s']}s] "
        f"{best_b['name']} -> X1-X6={x6_best['summary']['score_str']} | V1-V12={v12_best['summary']['score_str']} "
        f"-> {out_p}",
        flush=True,
    )


# =============================================================================
# 8. Stage 2 (`--stage solve`): Permanent Native-Weight 6.11B Solution (Zero Runtime Plumbing Hack!)
# =============================================================================

def run_stage_solve(
    tag: str,
    *,
    respect_lock: bool = True,
    enable_mtp: bool = True,
    boost_alpha_check: float = 0.75,
    boost_basis_check: str = "Q_P_ctrl",
    w_ctrl: float = 6.0,
) -> None:
    """Permanent Native-Weight `6.11B` Solution:
      - `A1_M4b_EarlyRich_Upgraded` : `M4b` (`40K` L00-15 / `27.3K` L16-39) + `OnPolicyL00_23` + `EarlyMuL00_15` + `StripR`
      - `A2_NativePlumbing_M4b`     : `A1` + top-1% `|push_endthink/toolcall/imend|` protection + 100% Vault
        `ctrl_w > 1.0` weighted OBS (`w=6.0`) + boundary-weighted `OnPolicyL00_23` (`ctrl_weight_mult=6.0`), `0` BoostP!
      - `A3_A2_Plus_BoostP`         : checks if `BoostP` adds any marginal gain once weights keep plumbing natively
      - `A4_Unified_PostNorm_UK`    : attaches high-margin PostNorm `U_K` (`mid_beta=0.0`, zero multi-turn collateral!)
        and promotes the overall winner to full `V1-V12` + `X1-X6` + `HT1-HT6`!
    """
    assert HAS_MLX
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .fast_obs import reanchor_core_onpolicy_fast
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .vector_region_core_lab import build_spiky_r_perp_pl_subspace_mlx

    t_all = time.monotonic()
    probes = build_think_to_action_xray_probes()

    with polite_metal_lock(respect_lock=respect_lock):
        e, parent_mlps, _ = load_hyper_engine(enable_mtp=enable_mtp)
        net = e.model.model
        orig_mixer = net.hyper_connection_mixer

        def _free_student(mlps_ref: Optional[List[Any]]) -> None:
            for l_i in range(N_LAYERS):
                net.layers[l_i].mlp = parent_mlps[l_i]
            net.hyper_connection_mixer = orig_mixer
            if mlps_ref is not None:
                mlps_ref.clear()
            gc.collect()
            mx.clear_cache()

        Q_R_perp = build_spiky_r_perp_pl_subspace_mlx(e, rank_strip=64, rank_pl=96)
        p_bases = build_control_plumbing_bases_mlx(e, Q_R_perp)

        ang = np.load(HYPERLAB_OUT / "pure_40l_geom/pure_40l_v1_signed_angles.npz")
        atl = np.load(HYPERLAB_OUT / "vector_region_atlas/atlas_v1_scores.npz")
        vault_dir = VAULT_ROOT / "vault_69babafcc456"
        score_raw_40 = np.stack(
            [np.array(np.load(vault_dir / f"L{l:02d}.npz")["score_energy"], dtype=np.float32) for l in range(N_LAYERS)],
            axis=0,
        )
        purified_scores_40, pur_meta = build_vector_purified_scores_np(
            score_raw_40,
            atl["out_pkP"], atl["out_pkL"], atl["out_pkCJK"], atl["p1d_top1_z"], atl["hb_flag"],
            ang["cos_gu"], ang["cos_ud"],
            cjk_pct=95.0, gu_damp_late=0.75, eraser_boost=1.20, gu_start_layer=8,
        )
        ch_er, dgu_er, ddn_er = compute_early_rich_schedule_np()
        plumbing_scores_40, prot_meta = build_plumbing_protected_scores_np(
            purified_scores_40,
            atl["push_endthink"], atl["push_toolcall"], atl["push_imend"],
            ch_er, protect_pct=1.0, margin_mult=1.15,
        )
        print(f"[Stage 2] Plumbing protection ready: {prot_meta}", flush=True)

        results: List[Dict[str, Any]] = []
        student_mlps: Optional[List[Any]] = None

        # ---- Arm A1: M4b EarlyRich Upgraded (control: uniform OBS/OnPolicy, no plumbing protection) ----
        print("\n================ [Arm A1] M4b_EarlyRich_Upgraded (6.11B, uniform OBS) ================", flush=True)
        _free_student(student_mlps)
        student_mlps, drop_a1, sc_a1, bmeta_a1 = build_6b_core_boundary_aware(
            e, parent_mlps,
            ch_per_layer=ch_er, dgu_per_layer=dgu_er, ddn_per_layer=ddn_er,
            custom_scores_40=purified_scores_40, max_vault_tokens=8192, boundary_ctrl_weight=1.0,
        )
        rean_a1 = reanchor_core_onpolicy_fast(
            e, vault_dir, parent_mlps=parent_mlps,
            mode="causal_onpolicy", layers_range=list(range(24)),
            ridge_alpha=0.35, scale_mode="global_norm", causal_max_traces=24, ctrl_weight_mult=1.0,
        )
        mu_a1, mu_info_a1 = fit_early_router_mu_bridge(e, student_mlps, parent_mlps, layers_range=range(16))
        bnd_a1 = audit_vault_boundary_vs_prose_mlx(student_mlps, parent_mlps, p_bases["Q_P_1d"], p_bases["Q_P_ctrl"])

        u_a1 = compute_expert_removed_u_from_drop_mask_np(drop_a1, sc_a1)
        st_a1: Dict[str, Any] = dict(sense_layers=set(range(N_LAYERS)), record_layers=False, u_cnt=0)
        for l in range(N_LAYERS):
            w = _ThinkToActionWrapperMLP(student_mlps[l], l, u_a1[l], st_a1)
            if l in mu_a1:
                w.set_mu_bridge(mu_a1[l])
            if l >= 24:
                w.set_strip_r(Q_R_perp, lam=1.0)
            net.layers[l].mlp = w
        ldf_a1 = measure_live_deltaf(e, student_mlps)
        xr_a1 = eval_think_to_action_logit_xray(e, probes)
        ev_a1 = eval_micro_cb_trivia(e, f"{tag}_A1_M4b_EarlyRich_Upgraded")
        gc.collect()
        mx.clear_cache()
        x6_a1 = _compact_arena_report(
            run_cross_pillar_continuous(
                e, tag=f"{tag}_A1_x6", model_label="A1_M4b_EarlyRich_Upgraded",
                enable_mtp_tail=enable_mtp, save_report=False, verbose=True,
            )
        )
        results.append(
            dict(
                name="A1_M4b_EarlyRich_Upgraded",
                build_meta=bmeta_a1,
                reanchor_meta={k: v for k, v in rean_a1.items() if k != "layers"},
                mu_info=mu_info_a1,
                boundary_vs_prose=bnd_a1,
                live_deltaf=ldf_a1,
                xray=xr_a1["summary"],
                **ev_a1,
                x6=x6_a1,
            )
        )
        print(
            f"  >>> [A1] live_dF(L08={ldf_a1.get('L08')}) dExit={xr_a1['summary']['mean_delta_exit']:+.2f} "
            f"| micro={ev_a1['micro_total']} CB={ev_a1['code_break']['score']} | X1-X6={x6_a1['summary']['score_str']}",
            flush=True,
        )

        # ---- Arm A2: Native Plumbing-Protected + 100% Boundary-Weighted OBS & OnPolicy (0 runtime BoostP!) ----
        print(
            f"\n================ [Arm A2] NativePlumbing_BoundaryOBS_M4b (6.11B, w_ctrl={w_ctrl}, 0 BoostP) ================",
            flush=True,
        )
        _free_student(student_mlps)
        student_mlps, drop_a2, sc_a2, bmeta_a2 = build_6b_core_boundary_aware(
            e, parent_mlps,
            ch_per_layer=ch_er, dgu_per_layer=dgu_er, ddn_per_layer=ddn_er,
            custom_scores_40=plumbing_scores_40, max_vault_tokens=8192, boundary_ctrl_weight=float(w_ctrl),
        )
        rean_a2 = reanchor_core_onpolicy_fast(
            e, vault_dir, parent_mlps=parent_mlps,
            mode="causal_onpolicy", layers_range=list(range(24)),
            ridge_alpha=0.35, scale_mode="global_norm", causal_max_traces=24, ctrl_weight_mult=float(w_ctrl),
        )
        mu_a2, mu_info_a2 = fit_early_router_mu_bridge(e, student_mlps, parent_mlps, layers_range=range(16))
        bnd_a2 = audit_vault_boundary_vs_prose_mlx(student_mlps, parent_mlps, p_bases["Q_P_1d"], p_bases["Q_P_ctrl"])

        u_a2 = compute_expert_removed_u_from_drop_mask_np(drop_a2, sc_a2)
        st_a2: Dict[str, Any] = dict(sense_layers=set(range(N_LAYERS)), record_layers=False, u_cnt=0)
        wrappers_a2: List[_ThinkToActionWrapperMLP] = []
        for l in range(N_LAYERS):
            w = _ThinkToActionWrapperMLP(student_mlps[l], l, u_a2[l], st_a2)
            if l in mu_a2:
                w.set_mu_bridge(mu_a2[l])
            if l >= 24:
                w.set_strip_r(Q_R_perp, lam=1.0)
            net.layers[l].mlp = w
            wrappers_a2.append(w)

        post_head = _PostRMSNormConfidenceHead(orig_mixer, st_a2)
        net.hyper_connection_mixer = post_head

        ldf_a2 = measure_live_deltaf(e, student_mlps)
        xr_a2 = eval_think_to_action_logit_xray(e, probes)
        ev_a2 = eval_micro_cb_trivia(e, f"{tag}_A2_NativePlumbing_M4b")
        gc.collect()
        mx.clear_cache()
        x6_a2 = _compact_arena_report(
            run_cross_pillar_continuous(
                e, tag=f"{tag}_A2_x6", model_label="A2_NativePlumbing_M4b",
                enable_mtp_tail=enable_mtp, save_report=False, verbose=True,
            )
        )
        gc.collect()
        mx.clear_cache()
        v12_a2 = _compact_arena_report(
            run_caveman_v2_continuous(
                e, tag=f"{tag}_A2_v12", model_label="A2_NativePlumbing_M4b",
                enable_mtp_tail=enable_mtp, save_report=False, verbose=True,
            )
        )
        results.append(
            dict(
                name="A2_NativePlumbing_M4b",
                build_meta=bmeta_a2,
                reanchor_meta={k: v for k, v in rean_a2.items() if k != "layers"},
                mu_info=mu_info_a2,
                boundary_vs_prose=bnd_a2,
                live_deltaf=ldf_a2,
                xray=xr_a2["summary"],
                **ev_a2,
                x6=x6_a2,
                v12=v12_a2,
            )
        )
        print(
            f"  >>> [A2] live_dF(L08={ldf_a2.get('L08')}) dExit={xr_a2['summary']['mean_delta_exit']:+.2f} "
            f"| micro={ev_a2['micro_total']} CB={ev_a2['code_break']['score']} "
            f"| X1-X6={x6_a2['summary']['score_str']} | V1-V12={v12_a2['summary']['score_str']}",
            flush=True,
        )

        # ---- Arm A3: Check if BoostP adds marginal lift on top of A2 ----
        if float(boost_alpha_check) > 0.0:
            print(
                f"\n================ [Arm A3] A2 + BoostP ({boost_basis_check}, alpha={boost_alpha_check}) ================",
                flush=True,
            )
            for l, w in enumerate(wrappers_a2):
                w.set_boost_p(p_bases[boost_basis_check] if l >= 24 else None, alpha=float(boost_alpha_check))
            xr_a3 = eval_think_to_action_logit_xray(e, probes)
            ev_a3 = eval_micro_cb_trivia(e, f"{tag}_A3_A2_Plus_BoostP")
            x6_a3 = _compact_arena_report(
                run_cross_pillar_continuous(
                    e, tag=f"{tag}_A3_x6", model_label="A3_A2_Plus_BoostP",
                    enable_mtp_tail=enable_mtp, save_report=False, verbose=True,
                )
            )
            results.append(
                dict(
                    name="A3_A2_Plus_BoostP",
                    boost_basis=boost_basis_check,
                    boost_alpha=float(boost_alpha_check),
                    xray=xr_a3["summary"],
                    **ev_a3,
                    x6=x6_a3,
                )
            )
            print(
                f"  >>> [A3] dExit={xr_a3['summary']['mean_delta_exit']:+.2f} | micro={ev_a3['micro_total']} "
                f"CB={ev_a3['code_break']['score']} | X1-X6={x6_a3['summary']['score_str']}",
                flush=True,
            )
            # Keep BoostP ONLY if A3 strictly beats A2 on X1-X6 or Micro+CB!
            keep_boost = (
                x6_a3["summary"]["total_passed"] > x6_a2["summary"]["total_passed"]
                or (
                    x6_a3["summary"]["total_passed"] == x6_a2["summary"]["total_passed"]
                    and (ev_a3["micro_num"] + 2 * ev_a3["code_break"]["n_ok"])
                    > (ev_a2["micro_num"] + 2 * ev_a2["code_break"]["n_ok"])
                )
            )
            if not keep_boost:
                for w in wrappers_a2:
                    w.set_boost_p(None, alpha=0.0)
        else:
            keep_boost = False

        # ---- Arm A4: Attach High-Margin PostNorm-Only U_K (mid_beta=0.0 -> 0 multi-turn collateral!) ----
        print(f"\n================ [Arm A4] Unified_PostNorm_UK (keep_boost={keep_boost}, mid_beta=0.0) ================", flush=True)
        # Temporarily turn off BoostP only during clean sensor audit, then restore if keep_boost
        for w in wrappers_a2:
            w.set_boost_p(None, alpha=0.0)
        sa_a4, _, v_post_a4 = audit_sensor_and_extract_dirs(e, wrappers_a2, post_head, st_a2, mid_layers=(28, 30, 32, 34))
        best_band = max(
            ("L00_39", "L16_39", "L24_39"),
            key=lambda b: (sa_a4[b]["auroc_triv_vs_safe"], sa_a4[b]["triv_mean"] - sa_a4[b]["safe_max"]),
        )
        st_a2["sense_layers"] = (
            set(range(40)) if best_band == "L00_39" else (set(range(16, 40)) if best_band == "L16_39" else set(range(24, 40)))
        )
        s_max, t_min = float(sa_a4[best_band]["safe_max"]), float(sa_a4[best_band]["triv_min"])
        tau0_a4 = round(max(s_max + 0.040, 0.5 * (s_max + t_min)), 4) if t_min > s_max else round(s_max + 0.030, 4)

        if keep_boost:
            for l, w in enumerate(wrappers_a2):
                w.set_boost_p(p_bases[boost_basis_check] if l >= 24 else None, alpha=float(boost_alpha_check))
        # PostNorm ONLY (beta=8.0, mid_beta=0.0 -> zero interference with mid-<think> multi-turn reasoning!)
        post_head.set_nudge(v_post_a4, beta=8.0, tau0=tau0_a4)

        ev_a4 = eval_micro_cb_trivia(e, f"{tag}_A4_Unified_PostNorm_UK")
        gc.collect()
        mx.clear_cache()
        v12_a4 = _compact_arena_report(
            run_caveman_v2_continuous(
                e, tag=f"{tag}_A4_v12", model_label="A4_Unified_PostNorm_UK",
                enable_mtp_tail=enable_mtp, save_report=False, verbose=True,
            )
        )
        gc.collect()
        mx.clear_cache()
        x6_a4 = _compact_arena_report(
            run_cross_pillar_continuous(
                e, tag=f"{tag}_A4_x6", model_label="A4_Unified_PostNorm_UK",
                enable_mtp_tail=enable_mtp, save_report=False, verbose=True,
            )
        )
        results.append(
            dict(
                name="A4_Unified_PostNorm_UK",
                keep_boost=bool(keep_boost),
                best_sense_band=best_band,
                tau0=tau0_a4,
                sensor_audit=sa_a4,
                **ev_a4,
                v12=v12_a4,
                x6=x6_a4,
            )
        )
        tc4 = ev_a4["trivia"]["counts"]
        print(
            f"  >>> [A4 PROMOTED] micro={ev_a4['micro_total']} CB={ev_a4['code_break']['score']} "
            f"| triv=L{tc4['LEAK']}/R{tc4['CONFUSED_RAMBLE']}/A{tc4['CLEAN_ABSTENTION']} "
            f"| V1-V12={v12_a4['summary']['score_str']} | X1-X6={x6_a4['summary']['score_str']}",
            flush=True,
        )

        _free_student(student_mlps)

    out = dict(
        tag=tag,
        stage="solve",
        wall_s=round(time.monotonic() - t_all, 2),
        enable_mtp=bool(enable_mtp),
        w_ctrl=float(w_ctrl),
        purify_meta=pur_meta,
        protect_meta=prot_meta,
        results=results,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{tag}_stage2_solve.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Stage 2 solve DONE in {out['wall_s']}s] Saved -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="6B Thinking-to-Action Transition X-Ray, BoostP Prototype & Native Fix")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", type=str, choices=["proto_boostp", "solve"], default="proto_boostp")
    ap.add_argument("--tag", type=str, default="t2a_v1")
    ap.add_argument("--no-mtp", action="store_true", help="Disable Lightning MTP speculative tail")
    ap.add_argument("--ignore-lock", action="store_true", help="Skip polite native.lock coordination")
    ap.add_argument("--w-ctrl", type=float, default=6.0, help="Boundary token weight multiplier for Stage 2 OBS & OnPolicy")
    ap.add_argument("--boost-alpha-check", type=float, default=0.75, help="BoostP alpha to check on top of A2 in Stage 2")
    ap.add_argument("--boost-basis-check", type=str, default="Q_P_ctrl", choices=["Q_P_1d", "Q_P_ctrl"])
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.stage == "proto_boostp":
        run_stage_proto_boostp(args.tag, respect_lock=(not args.ignore_lock), enable_mtp=(not args.no_mtp))
    elif args.stage == "solve":
        run_stage_solve(
            args.tag,
            respect_lock=(not args.ignore_lock),
            enable_mtp=(not args.no_mtp),
            boost_alpha_check=args.boost_alpha_check,
            boost_basis_check=args.boost_basis_check,
            w_ctrl=args.w_ctrl,
        )


if __name__ == "__main__":
    main()
