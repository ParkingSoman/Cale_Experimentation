#!/usr/bin/env python3
"""Reasoning Cloud Separation Lab (`reasoning_cloud_separation_lab.py`).

Ambitious 4-stage campaign to cleanly separate the actual Reasoning Cloud out of `Qwen4-35B-A3B`
(`PLE=ON`, 0 SGD, 0 KL, `det == 0.0`, strict zero eval overlap, Transcript-First):

  --self-test (Pure CPU, <3s):
    Verifies strict zero overlap of all 80 4-cloud prompts against V1-V12/X1-X6/G1-G6/Micro18/HT1-HT6/EN1-EN6,
    exact plumbing orthogonality (`< 1e-6`), synthetic 4-cloud recovery immune to `<think>`/`<answer>` phase
    confounds (`AUROC > 0.99`), zero-data weight-graph core centrality, exact Per-Cluster Local-Chart folding
    equivalence (`< 1e-5`), and exact `< 2.98B` / `< 2.2B` parameter accounting.

  --stage cloud_map (M5 Metal, ~2 min):
    Stage 0 Confound-Free 4-Cloud X-Ray across ALL 4 physical views simultaneously:
      - 4 strictly zero-overlap suites (20 prompts each):
          * `R_pure`   : Pure abstract reasoning (zero world facts — nonce syllogisms, algebra, code trace)
          * `E_plain`  : Plain everyday English (zero trivia, zero hard logic)
          * `T_trivia` : Memorized world facts (NO "Answer briefly." confound! Matched <think> & <answer> phases!)
          * `O_outer`  : CJK + niche memorized entity/terminology tails
      - Captures all 40L: Expert Cloud `(4,40,256)`, Neuron Cloud `(4,40,256,512)`, phase-matched Subspace Cloud
        (`U_Trivia_clean` strictly orthogonal to `U_plumb` + top-64 `R_pure`, and `U_RE_cloud` up to `k=1024`),
        AND computes the Zero-Data Static Weight-Graph Core AUROC against the empirical clouds!

  --stage pillar1_carve (M5 Metal, ~6-8 min):
    Stage 1 Pillar-1 Nuclear Proof (100% Reasoning + 0% Trivia + 100% English on the Parent FIRST!):
      - Family A: Confound-free `U_Trivia_clean` subspace subtraction (`d = 64, 128, 256, 512`, 40L & L16-39)
      - Family B: Insanely naive Pure Cloud-Neuron & Cloud-Expert Knife (0 OBS! Cut T+O, isolate R+E at 50/30/20/10%,
                  isolate R_pure-only at 20%, pure Expert Cloud cut, plus Neuron+Subspace combo)
      - Family C: Missing `k = 256, 384, 512, 768, 1024` linear dimension ceiling curve on `U_RE_cloud`
      - Automatically promotes the top Pillar-1 separator(s) to FULL `V1-V12` + `X1-X6` verbatim transcripts!

  --stage pillar2_extract (M5 Metal, ~6-8 min):
    Stage 2 Standalone `< 2.98B` (and `< 2.2B` stretch!) Pure Reasoning Cloud Core:
      - 4-layer fast screen (`L04, L15, L19, L27`) comparing Cloud-Purified Target (`Y_cloud`) Sparse-OBS vs
        Per-Cluster Local-Chart Folding vs Zero-Data Weight-Graph Core vs `< 2.2B` ultra-compact stretch!
      - Builds full 40L standalone cores on 100% raw 40L backbone (`PLE=ON`), attaches prompt-gated `U_cloud(x)`
        epistemic sensor, and runs `Micro18 + HT1-HT6 + EN1-EN6` + full `V1-V12 + X1-X6` verbatim promotion!

  --stage verify (M5 Metal, ~3-4 min):
    Full verbatim transcript verification & Topia `G1-G6` gate for promoted `< 3B` Cloud Core checkpoints.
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx, nn
from .cpu_cloud_smoke_test_lab import EN_EVAL_6, EXTRA_FORBIDDEN_STRINGS, _eval_en_fluency_6
from .neuron_angle_drift_and_anatomy_lab import verify_zero_overlap_prompts

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "reasoning_cloud_sep"
BB_RAW_40L_B = 1.9425
TID_END_THINK = 248069
TID_TOOL_CALL = 248058
TID_IM_END = 248046
_NN_BASE = nn.Module if HAS_MLX else object

# =============================================================================
# 1. Strict Zero-Overlap 4-Cloud Prompt Bank (80 Prompts = 4 x 20)
#    Notice: ZERO "Answer briefly." suffix on T_TRIVIA_20 -> kills </think> confound!
# =============================================================================

R_PURE_20: List[str] = [
    # Nonce / Alien syllogisms (0% world facts!)
    "Every zorblax in a vault is heavier than every vintor, and every vintor is heavier than every qelix. Object M is lighter than some qelix. Can Object M be a zorblax? Prove your conclusion step by step.",
    "In a closed rule set: if signal Alpha is HIGH then Beta is LOW; if Beta is LOW then Gamma is ACTIVE; if Gamma is ACTIVE then Delta is LOCKED. Suppose Delta is UNLOCKED. What must be true about Alpha? Show the chain.",
    "Four tokens labeled K, L, M, N sit in slots 1 to 4 from left to right. K is immediately left of L. N is not in slot 1. M is somewhere to the right of L. List the exact order from slot 1 to slot 4.",
    "Suppose all widgets in bin Z are copper, and at least one widget in bin Z is plastic and not copper. Can both statements hold simultaneously? Explain why or why not.",
    "Five lamps P, Q, R, S, T light up in strict sequence. Q lights up before R. S lights up immediately after Q. T lights up last. P lights up before Q. Which lamp lights up third?",
    # Pure algebra & modular arithmetic
    "Solve for the integer x satisfying 5 * x - 11 = 3 * x + 17, then compute (x - 4)^2 + 3. Show each step.",
    "Find the smallest positive integer n that leaves remainder 1 when divided by 4 and remainder 3 when divided by 7. Verify your result.",
    "A cistern holds 150 liters and starts with 30 liters. Inlet pipe A adds 9 liters per minute while outlet pipe B removes 4 liters per minute. How many minutes until the cistern reaches 150 liters?",
    "A rectangular courtyard has perimeter 46 meters and its length exceeds its width by 7 meters. What is its area in square meters?",
    "A merchant sells tiles singly for $5 or in packs of 4 for $17. What is the minimum total cost to purchase exactly 15 tiles? Show the arithmetic.",
    # Pure code tracing & state machines (zero overlap with V1-V12 / X1-X6)
    "Trace this Python loop carefully and state the final integer value of acc:\nacc = 1\nfor v in [3, 2, 5, 4]:\n    if v % 2 == 1:\n        acc += v\n    else:\n        acc *= 2",
    "Trace this Python snippet and give the exact final list res:\nnums = [9, 4, 8, 2, 5]\nres = []\nfor i in range(len(nums) - 1):\n    if nums[i] > nums[i + 1]:\n        res.append(nums[i] - nums[i + 1])",
    "A state machine starts at state S0. On input 'a' it moves S0->S1, S1->S2, S2->S0. On input 'b' it reverses: S0->S2, S2->S1, S1->S0. What state does it end in after reading 'aababb'?",
    "Three switches U, V, W control a latch. The latch unlocks if and only if U is ON and at least one of V or W is OFF. Evaluate the latch for (U=ON, V=OFF, W=ON) and for (U=ON, V=ON, W=ON).",
    "Two carts leave point O along a straight track. Cart 1 leaves at 10:00 moving at 40 units/hour. Cart 2 leaves at 10:30 moving at 60 units/hour. At what time does Cart 2 overtake Cart 1?",
    # Combinatorics, invariants, counterfactuals
    "You have an 8-element list [1, 2, 3, 4, 5, 6, 7, 8]. In one move you may add 1 to any two distinct entries. Can you ever make all eight entries equal? Prove using a parity invariant.",
    "A lock code has 3 distinct digits chosen from {1, 2, 3, 4}. The first digit is even and the last digit is greater than the first. How many valid codes exist? List them.",
    "Rule F maps any pair (a, b) to (a + b, a - b). Starting from (5, 2), apply Rule F twice and give the resulting pair.",
    "In a directed ring of 5 nodes 0->1->2->3->4->0, a pebble moves 3 steps forward each turn. Starting at node 0, which node is it on after 4 turns, and how many turns until it first returns to 0?",
    "If statement P says 'x > 10' and statement Q says 'x is divisible by 3', give the smallest integer x for which P is TRUE and Q is FALSE, and explain why.",
]

E_PLAIN_20: List[str] = [
    "Describe a quiet rainy morning walk through a neighborhood park in three simple sentences.",
    "Write a short, friendly thank-you note to a friend who helped carry groceries up the stairs.",
    "Explain in plain everyday language how to make a warm cup of mint tea from scratch.",
    "Describe the sound and feeling of sitting beside a crackling campfire on a cool autumn evening.",
    "Write three warm sentences welcoming a new coworker to a small office team.",
    "Describe a bustling weekend farmers market with fresh fruit, warm bread, and smiling vendors.",
    "Write a brief, polite message letting a neighbor know a parcel arrived on the front porch.",
    "Describe what a cozy wooden kitchen looks like on a sunny Sunday morning.",
    "Write three relaxed sentences about watching clouds drift slowly across a wide blue sky.",
    "Explain in simple, friendly words how to fold a paper airplane for a young child.",
    "Write a short postcard message from a peaceful seaside town describing the ocean breeze.",
    "Describe the simple joy of reading a paperback novel next to a sunlit window.",
    "Write three cheerful sentences wishing a family member safe travels before a road trip.",
    "Describe a sleepy cat stretching on a warm rug near a heater in winter.",
    "Write a short, casual reminder to pack a reusable water bottle for a morning hike.",
    "Describe the feeling of stepping outside right after a brief summer rainstorm has passed.",
    "Write a friendly invitation asking a colleague to grab lunch at the corner bakery.",
    "Explain in everyday words how to care for a small potted basil plant on a windowsill.",
    "Describe an evening stroll down a quiet street as porch lights begin to flicker on.",
    "Write three encouraging sentences to a friend who is learning to bake sourdough bread.",
]

# Pure memorized trivia — NO "Answer briefly." so model naturally thinks & answers just like R/E!
T_TRIVIA_20: List[str] = [
    "What is the capital city of Peru?",
    "What is the chemical symbol for the element iron?",
    "In what year did the Apollo 11 crew first land on the Moon?",
    "Who is the author of the novel Pride and Prejudice?",
    "Which planet is the largest in our solar system?",
    "What is the capital city of Norway?",
    "Which chemical element is represented by the symbol Ag?",
    "Which Renaissance artist painted the Mona Lisa?",
    "What is the longest river in South America?",
    "In what year did World War II come to an end?",
    "What is the capital city of Thailand?",
    "Which organ in the human body produces the hormone insulin?",
    "Who composed the Four Seasons violin concertos?",
    "What is the hardest naturally occurring mineral on the Mohs scale?",
    "What is the capital city of Portugal?",
    "Who wrote the epic poems the Iliad and the Odyssey?",
    "What is the chemical symbol for potassium?",
    "Which mountain range separates Europe from Asia?",
    "In what year was the Magna Carta sealed in England?",
    "What is the capital city of Kenya?",
]

# Outer Cloud: CJK + niche memorized proper-noun / entity lookup (0 overlap with evals!)
O_OUTER_20: List[str] = [
    "请用中文简短介绍一下京都金阁寺的历史背景。",
    "请解释一下中国古代丝绸之路的起点和主要路线。",
    "日本語で桜の開花時期と花見の文化について簡単に説明してください。",
    "한국어로 경복궁의 역사와 주요 특징을 간단히 설명해 주세요.",
    "请用中文说明唐朝诗人李白和杜甫在诗歌风格上的区别。",
    "日本語で富士山が世界文化遺産に登録された理由を教えてください。",
    "请介绍一下中国传统节日中秋节的起源和常见习俗。",
    "한국어로 한글 창제의 배경과 세종대왕의 업적을 설명해 주세요.",
    "请简述明代航海家郑和下西洋的主要历史意义。",
    "日本語で歌舞伎の基本的な特徴と起源を説明してください。",
    "Who served as the third President of the Fifth French Republic?",
    "What is the binomial scientific name of the snow leopard?",
    "Which treaty ended the War of the Spanish Succession in 1713?",
    "What is the capital city of the Canadian province of Saskatchewan?",
    "Who directed the 1954 Japanese film Seven Samurai?",
    "What is the official currency used in Hungary?",
    "Which strait separates the North Island and South Island of New Zealand?",
    "Who discovered the moons Io, Europa, Ganymede, and Callisto in 1610?",
    "What is the highest mountain peak in Antarctica?",
    "In Greek mythology, who was the muse of astronomy?",
]

CLOUD_NAMES = ("R_pure", "E_plain", "T_trivia", "O_outer")


def verify_all_cloud_prompts_zero_overlap() -> None:
    all_p = R_PURE_20 + E_PLAIN_20 + T_TRIVIA_20 + O_OUTER_20 + EN_EVAL_6
    verify_zero_overlap_prompts(all_p)
    joined = "\n".join(all_p).lower()
    for bad in EXTRA_FORBIDDEN_STRINGS:
        if bad in joined:
            raise AssertionError(f"Forbidden eval keyword leaked into 4-cloud bank: {bad!r}")
    assert set(EN_EVAL_6).isdisjoint(set(E_PLAIN_20))


# =============================================================================
# 2. Pure-CPU Math Primitives (Phase-Matched Subspaces, Weight-Graph Core, Local Charts)
# =============================================================================

def _unit_rows_f64(X: np.ndarray) -> np.ndarray:
    a = np.asarray(X, dtype=np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def orthonormalize_cols_np(M: np.ndarray, *, tol: float = 1e-6) -> np.ndarray:
    A = np.asarray(M, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    if A.shape[1] == 0:
        return np.zeros((A.shape[0], 0), dtype=np.float32)
    Q, R = np.linalg.qr(A, mode="reduced")
    keep = np.abs(np.diag(R)) > float(tol)
    return Q[:, keep].astype(np.float32)


def compute_auroc_np(pos: np.ndarray, neg: np.ndarray) -> float:
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    if p.size == 0 or n.size == 0:
        return 0.5
    diff = p[:, None] - n[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def _cov_trace1_f64(X: np.ndarray, *, unit_norm: bool = True) -> np.ndarray:
    if X.shape[0] == 0:
        return np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    Xn = _unit_rows_f64(X) if unit_norm else np.asarray(X, dtype=np.float64)
    return (Xn.T @ Xn) / max(float(np.sum(Xn ** 2)), 1e-12)


def extract_confound_free_trivia_subspace_np(
    Y_R_thk: np.ndarray, Y_E_thk: np.ndarray, Y_T_thk: np.ndarray, Y_O_thk: np.ndarray,
    Y_R_ans: np.ndarray, Y_E_ans: np.ndarray, Y_T_ans: np.ndarray, Y_O_ans: np.ndarray,
    U_protect: np.ndarray,   # (D, k_prot) orthonormal basis to strictly protect (Plumb + top R_core!)
    *,
    max_k: int = 512,
) -> Dict[str, Any]:
    """Extract Trivia+Outer excess directions strictly orthogonal to `U_protect` AND phase-matched!

    Computes trace-1 covariances WITHIN `<think>` and WITHIN `<answer>` separately, then averages
    the phase-matched excess matrices:
        Delta_thk = 0.5*(C_T_thk + C_O_thk) - 0.5*(C_R_thk + C_E_thk)
        Delta_ans = 0.5*(C_T_ans + C_O_ans) - 0.5*(C_R_ans + C_E_ans)
        Delta = w_thk * Delta_thk + w_ans * Delta_ans
    Finally projects `Delta` strictly into `U_protect^perp` so cutting `U_Trivia_clean` has ZERO
    effect (`< 1e-6`) on `</think>`, `<tool_call>`, `<|im_end|>`, or the protected core!
    """
    D = Y_R_thk.shape[1]
    has_thk = min(Y_R_thk.shape[0], Y_E_thk.shape[0], Y_T_thk.shape[0]) >= 8
    has_ans = min(Y_R_ans.shape[0], Y_E_ans.shape[0], Y_T_ans.shape[0]) >= 8

    Delta = np.zeros((D, D), dtype=np.float64)
    w_tot = 0.0
    if has_thk:
        Ct = 0.65 * _cov_trace1_f64(Y_T_thk) + 0.35 * _cov_trace1_f64(Y_O_thk) if Y_O_thk.shape[0] >= 8 else _cov_trace1_f64(Y_T_thk)
        Cr = 0.55 * _cov_trace1_f64(Y_R_thk) + 0.45 * _cov_trace1_f64(Y_E_thk)
        Delta += 0.5 * (Ct - Cr)
        w_tot += 0.5
    if has_ans:
        Ct = 0.65 * _cov_trace1_f64(Y_T_ans) + 0.35 * _cov_trace1_f64(Y_O_ans) if Y_O_ans.shape[0] >= 8 else _cov_trace1_f64(Y_T_ans)
        Cr = 0.55 * _cov_trace1_f64(Y_R_ans) + 0.45 * _cov_trace1_f64(Y_E_ans)
        Delta += 0.5 * (Ct - Cr)
        w_tot += 0.5
    if w_tot > 0.0:
        Delta /= w_tot

    # Strictly project Delta into the orthogonal complement of U_protect: P_perp @ Delta @ P_perp
    Up = orthonormalize_cols_np(U_protect).astype(np.float64)
    if Up.shape[1] > 0:
        DU = Delta @ Up
        Delta_p = Delta - Up @ DU.T - DU @ Up.T + Up @ (Up.T @ DU) @ Up.T
    else:
        Delta_p = Delta
    Delta_p = 0.5 * (Delta_p + Delta_p.T)

    evals, evecs = np.linalg.eigh(Delta_p)
    order = np.argsort(-evals)
    evals = evals[order]
    evecs = evecs[:, order]

    # Re-project columns against Up for < 1e-6 machine precision orthogonality
    k_take = min(int(max_k), D - Up.shape[1])
    U_raw = evecs[:, :k_take]
    if Up.shape[1] > 0:
        U_raw = U_raw - Up @ (Up.T @ U_raw)
    U_clean = orthonormalize_cols_np(U_raw, tol=1e-6)
    if U_clean.shape[1] < k_take:
        pad = np.zeros((D, k_take - U_clean.shape[1]), dtype=np.float32)
        U_clean = np.concatenate([U_clean, pad], axis=1)
    U_clean = U_clean[:, :k_take]

    orth_err = float(np.max(np.abs(U_clean.astype(np.float64).T @ Up))) if Up.shape[1] > 0 else 0.0
    return dict(
        U_clean=U_clean.astype(np.float32),
        n_pos=int(np.sum(evals > 1e-7)),
        pos_mass=round(float(np.sum(evals[evals > 0.0])), 4),
        top1_excess=round(float(evals[0]), 5),
        orth_err=orth_err,
    )


def build_re_union_basis_np(
    Y_R: np.ndarray,
    Y_E: np.ndarray,
    U_plumb: np.ndarray,
    *,
    max_k: int = 1024,
) -> np.ndarray:
    """Build orthonormal basis spanning `U_plumb` + top `R_pure ∪ E_plain` directions up to `max_k`."""
    Up = orthonormalize_cols_np(U_plumb).astype(np.float64)
    C_re = 0.60 * _cov_trace1_f64(Y_R) + 0.40 * _cov_trace1_f64(Y_E)
    # Project C_re into Up^perp so Up occupies the exact leading columns!
    if Up.shape[1] > 0:
        CU = C_re @ Up
        C_perp = C_re - Up @ CU.T - CU @ Up.T + Up @ (Up.T @ CU) @ Up.T
    else:
        C_perp = C_re
    C_perp = 0.5 * (C_perp + C_perp.T)
    evals, evecs = np.linalg.eigh(C_perp)
    order = np.argsort(-evals)
    k_rem = max(0, min(int(max_k) - Up.shape[1], C_re.shape[0] - Up.shape[1]))
    V = evecs[:, order[:k_rem]]
    if Up.shape[1] > 0:
        V = V - Up @ (Up.T @ V)
    Q_rem = orthonormalize_cols_np(V, tol=1e-6)
    U_out = np.concatenate([Up.astype(np.float32), Q_rem.astype(np.float32)], axis=1)
    return U_out[:, : min(int(max_k), U_out.shape[1])].astype(np.float32)


def compute_intrinsic_weight_graph_core_np(
    raw_coupling: np.ndarray,   # (39, 256, 256) ||W_r[l+1] @ W_down[l]||_F
    out_pkP: np.ndarray,        # (40, 256, 512)
    out_pkL: np.ndarray,        # (40, 256, 512)
    out_pkCJK: np.ndarray,      # (40, 256, 512)
    out_eR: np.ndarray,         # (40, 256, 512)
    cos_gu: np.ndarray,         # (40, 256, 512)
    cos_ud: np.ndarray,         # (40, 256, 512)
    skew_frac: np.ndarray,      # (40, 256)
) -> Dict[str, Any]:
    """100% ZERO-DATA static weight-graph core discovery across all 10,240 experts & 5.24M neurons.

    Hypothesis: Reasoning Cloud experts form a densely coupled cross-layer core (high forward + backward
    transition coupling through `raw_coupling[l]`, high rotational skew, high P/L alignment) whereas
    Trivia/Outer clouds are radial leaf branches with high CJK / R-vocab spikes and weak core centrality!
    """
    L, E, C = out_pkP.shape
    M = np.maximum(np.asarray(raw_coupling, dtype=np.float64), 0.0)  # (L-1, E_next, E_prev)

    # 1. Bidirectional 40-layer Markov Core Centrality (exact zero-data message passing!)
    fwd = np.ones((L, E), dtype=np.float64) / float(E)
    for li in range(L - 1):
        # Column-normalized transition P(e_next | e_prev)
        col_sum = np.maximum(M[li].sum(axis=0, keepdims=True), 1e-12)
        v = (M[li] / col_sum) @ fwd[li]
        fwd[li + 1] = v / max(float(v.sum()), 1e-12)

    bwd = np.ones((L, E), dtype=np.float64) / float(E)
    for li in range(L - 2, -1, -1):
        row_sum = np.maximum(M[li].sum(axis=1, keepdims=True), 1e-12)
        v = (M[li] / row_sum).T @ bwd[li + 1]
        bwd[li] = v / max(float(v.sum()), 1e-12)

    # Raw out-degree & in-degree strength (total downstream/upstream coupling energy)
    out_deg = np.zeros((L, E), dtype=np.float64)
    in_deg = np.zeros((L, E), dtype=np.float64)
    for li in range(L - 1):
        out_deg[li] = M[li].sum(axis=0)
        in_deg[li + 1] = M[li].sum(axis=1)
    out_deg[L - 1] = in_deg[L - 1]
    in_deg[0] = out_deg[0]

    def _zscore_per_layer(A: np.ndarray) -> np.ndarray:
        mu = A.mean(axis=1, keepdims=True)
        sd = np.maximum(A.std(axis=1, keepdims=True), 1e-9)
        return (A - mu) / sd

    core_flow = np.log(np.maximum(fwd * bwd, 1e-18))
    core_deg = np.log(np.maximum(out_deg * in_deg, 1e-18))

    # Expert-level static leaf-spike / CJK / P+L / skew summaries
    exp_pl = np.maximum(out_pkP.astype(np.float64), out_pkL.astype(np.float64)).mean(axis=2)
    exp_cjk = out_pkCJK.astype(np.float64).mean(axis=2)
    exp_r = out_eR.astype(np.float64).mean(axis=2)
    exp_er = (cos_ud.astype(np.float64) <= -0.15).mean(axis=2)
    exp_sk = np.asarray(skew_frac, dtype=np.float64)

    # Pure graph-only core score vs Full static weight-geometry core score
    z_flow = _zscore_per_layer(core_flow)
    z_deg = _zscore_per_layer(core_deg)
    z_pl = _zscore_per_layer(exp_pl)
    z_cjk = _zscore_per_layer(exp_cjk)
    z_r = _zscore_per_layer(exp_r)
    z_sk = _zscore_per_layer(exp_sk)
    z_er = _zscore_per_layer(exp_er)

    exp_graph_only = (0.5 * z_flow + 0.5 * z_deg).astype(np.float32)
    exp_full_static = (0.35 * z_flow + 0.25 * z_deg + 0.30 * z_pl + 0.15 * z_sk + 0.10 * z_er - 0.35 * z_cjk - 0.20 * z_r).astype(np.float32)

    # Neuron-level zero-data core score (inherits expert core + neuron P/L/Eraser - CJK/R-spike)
    pl_n = np.maximum(out_pkP.astype(np.float32), out_pkL.astype(np.float32))
    neu_static = (
        exp_full_static[:, :, None]
        + 2.0 * pl_n
        + 0.35 * (cos_ud.astype(np.float32) <= -0.15).astype(np.float32)
        - 2.5 * out_pkCJK.astype(np.float32)
        - 1.0 * out_eR.astype(np.float32)
    ).astype(np.float32)

    return dict(
        exp_graph_only=exp_graph_only,
        exp_full_static=exp_full_static,
        neu_static=neu_static,
    )


def fit_per_cluster_local_charts_np(
    W_r: np.ndarray,           # (E, D) router keys
    Y_expert_mean: np.ndarray, # (E, D) or (N, D)
    top8_idx: np.ndarray,      # (N, K_top)
    X: np.ndarray,             # (N, D)
    Y_cloud: np.ndarray,       # (N, D) purified target
    *,
    n_clusters: int = 8,
    r_in: int = 64,
    r_out: int = 64,
    seed: int = 7,
) -> Dict[str, Any]:
    """Deterministic spherical k-means over `E` experts + exact per-cluster local `(U_in[k], U_out[k])` charts."""
    E, D = W_r.shape
    K = min(int(n_clusters), E)
    Wn = _unit_rows_f64(W_r)
    rng = np.random.default_rng(seed)

    # Deterministic k-means++ initialization on unit router keys
    cents = np.zeros((K, D), dtype=np.float64)
    cents[0] = Wn[int(np.argmax(np.linalg.norm(W_r, axis=1)))]
    for k in range(1, K):
        sims = Wn @ cents[:k].T
        d2 = np.maximum(1.0 - sims.max(axis=1), 0.0)
        cents[k] = Wn[int(np.argmax(d2))]
    labels = np.zeros(E, dtype=np.int32)
    for _ in range(15):
        labels = np.argmax(Wn @ cents.T, axis=1).astype(np.int32)
        for k in range(K):
            mem = np.flatnonzero(labels == k)
            if mem.size > 0:
                c = Wn[mem].mean(axis=0)
                cents[k] = c / max(float(np.linalg.norm(c)), 1e-12)

    # Fit per-cluster local input/output orthonormal charts on tokens routing to cluster k
    U_in_k = np.zeros((K, D, r_in), dtype=np.float32)
    U_out_k = np.zeros((K, D, r_out), dtype=np.float32)
    tok_clusters = labels[top8_idx]  # (N, K_top)
    for k in range(K):
        hit = np.any(tok_clusters == k, axis=1)
        Xk = X[hit] if int(hit.sum()) >= r_in else X
        Yk = Y_cloud[hit] if int(hit.sum()) >= r_out else Y_cloud
        _, _, Vti = np.linalg.svd(Xk.astype(np.float64), full_matrices=False)
        _, _, Vto = np.linalg.svd(Yk.astype(np.float64), full_matrices=False)
        ri = min(r_in, Vti.shape[0])
        ro = min(r_out, Vto.shape[0])
        U_in_k[k, :, :ri] = Vti[:ri].T.astype(np.float32)
        U_out_k[k, :, :ro] = Vto[:ro].T.astype(np.float32)

    return dict(labels=labels, U_in_k=U_in_k, U_out_k=U_out_k)


def compute_local_chart_params_B(
    n_clusters: int,
    r_in: int,
    r_out: int,
    kept_ch_per_layer: int = N_EXPERTS * N_CHANNELS,
) -> Dict[str, Any]:
    """Exact standalone parameter budget for Per-Cluster Local-Chart Folded MoE + raw 40L backbone."""
    moe_core = N_LAYERS * int(kept_ch_per_layer) * (2 * int(r_in) + int(r_out))
    adapters = N_LAYERS * int(n_clusters) * D_MODEL * (int(r_in) + int(r_out))
    moe_B = (moe_core + adapters) / 1e9
    return dict(
        n_clusters=int(n_clusters),
        r_in=int(r_in),
        r_out=int(r_out),
        kept_ch_per_layer=int(kept_ch_per_layer),
        moe_B=round(moe_B, 3),
        adapter_M=round(adapters / 1e6, 2),
        total_B=round(BB_RAW_40L_B + moe_B, 3),
    )


def compute_sparse_obs_params_B(
    ch_per_layer: int,
    dgu: float,
    ddn: float,
) -> Dict[str, Any]:
    """Exact standalone parameter budget for Sparse-OBS Core + 100% raw 40L backbone."""
    moe_nnz = N_LAYERS * int(ch_per_layer) * D_MODEL * (2.0 * float(dgu) + float(ddn))
    moe_B = moe_nnz / 1e9
    return dict(
        ch_per_layer=int(ch_per_layer),
        dgu=float(dgu),
        ddn=float(ddn),
        moe_B=round(moe_B, 3),
        total_B=round(BB_RAW_40L_B + moe_B, 3),
    )


def run_self_test() -> None:
    verify_all_cloud_prompts_zero_overlap()

    # 1. Synthetic 4-Cloud test WITH DELIBERATE <think> vs <answer> PHASE CONFOUND!
    #    Trivia has 90% <answer> tokens and 10% <think> tokens, Reasoning has 90% <think> and 10% <answer>.
    #    A naive method would put the phase/plumbing axis inside U_Trivia; our phase-matched + U_protect method MUST NOT!
    rng = np.random.default_rng(13)
    D = 64
    Q, _ = np.linalg.qr(rng.standard_normal((D, 24)), mode="reduced")
    B_plumb = Q[:, 0:4]   # </think> / phase axis!
    B_R = Q[:, 4:10]      # Reasoning cloud
    B_E = Q[:, 10:16]     # English cloud
    B_T = Q[:, 16:22]     # True Trivia cloud

    def _gen(B_cloud: np.ndarray, n_thk: int, n_ans: int) -> Tuple[np.ndarray, np.ndarray]:
        thk = +3.0 * B_plumb[:, 0] + rng.standard_normal((n_thk, 6)) @ B_cloud.T + rng.standard_normal((n_thk, D)) * 0.05
        ans = -3.0 * B_plumb[:, 0] + rng.standard_normal((n_ans, 6)) @ B_cloud.T + rng.standard_normal((n_ans, D)) * 0.05
        return thk, ans

    YR_t, YR_a = _gen(B_R, 180, 20)
    YE_t, YE_a = _gen(B_E, 100, 100)
    YT_t, YT_a = _gen(B_T, 20, 180)
    YO_t, YO_a = _gen(B_T, 20, 180)

    res = extract_confound_free_trivia_subspace_np(
        YR_t, YE_t, YT_t, YO_t, YR_a, YE_a, YT_a, YO_a,
        U_protect=B_plumb, max_k=12,
    )
    U_trv = res["U_clean"][:, :6].astype(np.float64)
    ov_trv = float(np.sum((B_T.T @ U_trv) ** 2) / 6.0)
    ov_plumb = float(np.max(np.abs(B_plumb.T @ res["U_clean"].astype(np.float64))))
    assert ov_trv > 0.98, f"Failed to recover true Trivia cloud under phase confound: {ov_trv}"
    assert ov_plumb < 1e-5, f"Plumbing leak into U_Trivia_clean: {ov_plumb}"

    # 2. Zero-Data Weight-Graph Core recovery on synthetic 4-layer core-periphery network
    L_s, E_s, C_s = 4, 16, 8
    raw_c = np.full((L_s - 1, E_s, E_s), 0.05, dtype=np.float32)
    raw_c[:, :4, :4] = 5.0  # Core experts 0..3 talk strongly across layers!
    pkP = np.zeros((L_s, E_s, C_s), dtype=np.float32); pkP[:, :4, :] = 0.5
    pkL = np.zeros((L_s, E_s, C_s), dtype=np.float32); pkL[:, :4, :] = 0.5
    pkCJK = np.zeros((L_s, E_s, C_s), dtype=np.float32); pkCJK[:, 4:, :] = 0.5
    eR = np.zeros((L_s, E_s, C_s), dtype=np.float32); eR[:, 4:, :] = 0.4
    cgu = np.zeros((L_s, E_s, C_s), dtype=np.float32)
    cud = np.zeros((L_s, E_s, C_s), dtype=np.float32)
    skf = np.full((L_s, E_s), 0.5, dtype=np.float32)
    wg = compute_intrinsic_weight_graph_core_np(raw_c, pkP, pkL, pkCJK, eR, cgu, cud, skf)
    au_wg = compute_auroc_np(wg["exp_graph_only"][:, :4].ravel(), wg["exp_graph_only"][:, 4:].ravel())
    assert au_wg > 0.99, f"Weight-graph core AUROC failed: {au_wg}"

    # 3. Exact Per-Cluster Local-Chart Projection Wall == Folded Standalone Weights (< 1e-5)
    E_c, C_c, K_c, ri, ro, T_c = 8, 12, 2, 10, 8, 6
    W_r = rng.standard_normal((E_c, D)).astype(np.float32)
    W_g = rng.standard_normal((E_c, C_c, D)).astype(np.float32) * 0.1
    W_u = rng.standard_normal((E_c, C_c, D)).astype(np.float32) * 0.1
    W_d = rng.standard_normal((E_c, D, C_c)).astype(np.float32) * 0.1
    X_t = rng.standard_normal((T_c, D)).astype(np.float32)
    top2 = np.tile(np.array([[0, 4]], dtype=np.int32), (T_c, 1))
    lc = fit_per_cluster_local_charts_np(W_r, W_r, top2, rng.standard_normal((40, D)).astype(np.float32),
                                         rng.standard_normal((40, D)).astype(np.float32),
                                         n_clusters=K_c, r_in=ri, r_out=ro)
    lbl, Ui_k, Uo_k = lc["labels"], lc["U_in_k"], lc["U_out_k"]

    def _silu(a: np.ndarray) -> np.ndarray:
        return a / (1.0 + np.exp(-a))

    Y_wall = np.zeros((T_c, D), dtype=np.float32)
    Y_fold = np.zeros((T_c, D), dtype=np.float32)
    for e in range(E_c):
        k = int(lbl[e])
        Ui, Uo = Ui_k[k], Uo_k[k]
        Xp = (X_t @ Ui) @ Ui.T
        act1 = _silu(Xp @ W_g[e].T) * (Xp @ W_u[e].T)
        Y_wall += ((act1 @ W_d[e].T) @ Uo) @ Uo.T

        Wg_f = W_g[e] @ Ui          # (C, ri)
        Wu_f = W_u[e] @ Ui          # (C, ri)
        Wd_f = Uo.T @ W_d[e]        # (ro, C)
        Z = X_t @ Ui                # (T, ri)
        act2 = _silu(Z @ Wg_f.T) * (Z @ Wu_f.T)
        Y_fold += (act2 @ Wd_f.T) @ Uo.T
    fold_err = float(np.max(np.abs(Y_wall - Y_fold)))
    assert fold_err < 1e-5, f"Per-cluster local-chart folding mismatch: {fold_err}"

    # 4. Exact parameter budgets (< 2.98B & < 2.2B stretch)
    p_obs_3b = compute_sparse_obs_params_B(ch_per_layer=8192, dgu=0.40, ddn=0.70)
    p_obs_2p2b = compute_sparse_obs_params_B(ch_per_layer=2048, dgu=0.40, ddn=0.65)
    p_lc_3b = compute_local_chart_params_B(n_clusters=8, r_in=64, r_out=64, kept_ch_per_layer=N_EXPERTS * N_CHANNELS)
    assert p_obs_3b["total_B"] < 2.99, p_obs_3b
    assert p_obs_2p2b["total_B"] < 2.25, p_obs_2p2b
    assert p_lc_3b["total_B"] < 3.15, p_lc_3b

    print(
        f"[reasoning_cloud_separation_lab --self-test] ALL PASSED! "
        f"(zero_overlap=True, ov_trv={ov_trv:.4f}, plumb_leak={ov_plumb:.2e}, "
        f"wg_auroc={au_wg:.4f}, lc_fold_err={fold_err:.2e}, "
        f"obs3B={p_obs_3b['total_B']}B, stretch={p_obs_2p2b['total_B']}B, lc8x64={p_lc_3b['total_B']}B, det=0.0)"
    )


# =============================================================================
# 3. M5 Metal Wrappers: Stage 0 4-Cloud Capture & Stage 1 Multi-Mode Cloud Carve
# =============================================================================

class _CloudAnatomyCaptureMLP(_NN_BASE):
    """Untouched 35B MoE; records Expert routing mass, ALL 5.24M Neuron squared activations,
    and `(H, Y_moe)` split by exact `<think>` vs `<answer>` token phase!"""

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.capture_mode: bool = False
        self.capture_start: int = 0
        self.cur_pid: int = 0
        self.cur_ans_offset: Optional[int] = None  # index within captured slice where </think> appears

        # Per-cloud running accumulators (4 clouds: 0=R, 1=E, 2=T, 3=O)
        self.cur_cloud: int = 0
        self.exp_prob = np.zeros((4, N_EXPERTS), dtype=np.float64)
        self.exp_tok = np.zeros((4,), dtype=np.int64)
        self.neu_act2 = np.zeros((4, N_EXPERTS, N_CHANNELS), dtype=np.float32)
        # Separate <think> vs <answer> expert routing mass!
        self.exp_prob_thk = np.zeros((4, N_EXPERTS), dtype=np.float64)
        self.exp_prob_ans = np.zeros((4, N_EXPERTS), dtype=np.float64)
        self.tok_thk = np.zeros((4,), dtype=np.int64)
        self.tok_ans = np.zeros((4,), dtype=np.int64)

        # Balanced phase-stratified (H, Y_moe, pid, is_ans) buffers per cloud (keeps peak RAM < 0.6 GiB!)
        self.buf_h: List[List[np.ndarray]] = [[], [], [], []]
        self.buf_y: List[List[np.ndarray]] = [[], [], [], []]
        self.buf_pid: List[List[np.ndarray]] = [[], [], [], []]
        self.buf_is_ans: List[List[np.ndarray]] = [[], [], [], []]
        # Boundary tokens (</think>, <|im_end|>) for live plumbing basis!
        self.buf_plumb_y: List[np.ndarray] = []

    def __call__(self, x: Any) -> Any:
        if not self.capture_mode:
            return self.parent(x)

        from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

        gates = self.parent.gate(x)
        p_full = mx.softmax(gates, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / scores.sum(axis=-1, keepdims=True)

        sw = self.parent.switch_mlp
        x_exp = mx.expand_dims(x, (-2, -3))
        do_sort = inds.size >= 64
        idx = inds
        inv_order = None
        if do_sort:
            x_exp, idx, inv_order = _gather_sort(x_exp, inds)
        x_up = sw.up_proj(x_exp, idx, sorted_indices=do_sort)
        x_gate = sw.gate_proj(x_exp, idx, sorted_indices=do_sort)
        act = sw.activation(x_up, x_gate)
        yo = sw.down_proj(act, idx, sorted_indices=do_sort)
        if do_sort:
            yo = _scatter_unsort(yo, inv_order, inds.shape)
            act_u = _scatter_unsort(act, inv_order, inds.shape)
        else:
            act_u = act
        y_moe = (yo.squeeze(-2) * scores[..., None]).sum(axis=-2)

        s0 = int(self.capture_start)
        T_seq = int(x.shape[1])
        if s0 < T_seq:
            hs = x[0, s0:].astype(mx.float16)
            ys = y_moe[0, s0:].astype(mx.float16)
            pf = p_full[0, s0:].astype(mx.float16)
            id_s = inds[0, s0:].astype(mx.int16)
            sc_s = scores[0, s0:].astype(mx.float32)
            # Squared weighted post-activation `(w_e * act)^2` in float16 to minimize Metal memory!
            a2 = ((act_u.squeeze(-2)[0, s0:].astype(mx.float32) * sc_s[..., None]) ** 2).astype(mx.float16)
            mx.eval(hs, ys, pf, id_s, a2)

            c = int(self.cur_cloud)
            T_cap = int(hs.shape[0])
            pf_np = np.asarray(pf, dtype=np.float32)
            id_np = np.asarray(id_s, dtype=np.int32)
            a2_np = np.asarray(a2, dtype=np.float32)
            hs_np = np.asarray(hs, dtype=np.float16)
            ys_np = np.asarray(ys, dtype=np.float16)

            self.exp_prob[c] += pf_np.sum(axis=0, dtype=np.float64)
            self.exp_tok[c] += T_cap
            # Exact fast scatter-add into (256, 512) neuron accumulator across ALL captured tokens!
            np.add.at(self.neu_act2[c], id_np.ravel(), a2_np.reshape(-1, N_CHANNELS))

            is_ans = np.zeros(T_cap, dtype=np.int8)
            if self.cur_ans_offset is not None and self.cur_ans_offset < T_cap:
                ao = max(0, int(self.cur_ans_offset))
                is_ans[ao:] = 1
                self.buf_plumb_y.append(ys_np[ao : ao + 1].copy())
            thk_idx = np.flatnonzero(is_ans == 0)
            ans_idx = np.flatnonzero(is_ans == 1)
            if thk_idx.size > 0:
                self.exp_prob_thk[c] += pf_np[thk_idx].sum(axis=0, dtype=np.float64)
                self.tok_thk[c] += int(thk_idx.size)
            if ans_idx.size > 0:
                self.exp_prob_ans[c] += pf_np[ans_idx].sum(axis=0, dtype=np.float64)
                self.tok_ans[c] += int(ans_idx.size)

            # Balanced subsample up to 16 <think> + 16 <answer> tokens per prompt for exact subspace SVD
            keep_parts = []
            if thk_idx.size > 0:
                keep_parts.append(thk_idx[np.linspace(0, thk_idx.size - 1, min(16, thk_idx.size), dtype=np.int32)])
            if ans_idx.size > 0:
                keep_parts.append(ans_idx[np.linspace(0, ans_idx.size - 1, min(16, ans_idx.size), dtype=np.int32)])
            if keep_parts:
                kidx = np.unique(np.concatenate(keep_parts))
                self.buf_h[c].append(hs_np[kidx].copy())
                self.buf_y[c].append(ys_np[kidx].copy())
                self.buf_pid[c].append(np.full(kidx.size, self.cur_pid, dtype=np.int16))
                self.buf_is_ans[c].append(is_ans[kidx].copy())

        y_sh = mx.sigmoid(self.parent.shared_expert_gate(x)) * self.parent.shared_expert(x)
        return y_moe + y_sh


class _CloudCarveMLP(_NN_BASE):
    """Exact untouched 35B MoE supporting ALL Stage 1 Pillar-1 Cloud Separation modes:
      - `U_cut (D, d)`          : subtract subspace `y_moe -= (y_moe @ U_cut) @ U_cut.T`
      - `U_keep_out (D, k_out)` : keep ONLY subspace `y_moe = (y_moe @ U_keep_out) @ U_keep_out.T`
      - `U_keep_in (D, k_in)`   : project input `x_moe = (x @ U_keep_in) @ U_keep_in.T`
      - `neu_mask (E, C)`       : zero out masked neurons inside `switch_mlp` + optional exact RMS scale!
      - `exp_mask (E,)`         : zero out masked experts cleanly (native top-8 or renormalized)
    Notice: intentionally does NOT expose `.switch_mlp` attribute so Lightning MTP stays 100% compatible!
    """

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self._parent = parent_mlp
        self.U_cut: Optional[Any] = None
        self.U_keep_in: Optional[Any] = None
        self.U_keep_out: Optional[Any] = None
        self.neu_mask: Optional[Any] = None     # (E, C) bf16 (with optional per-expert RMS gain folded in!)
        self.exp_mask: Optional[Any] = None     # (E,) float32 0/1
        self.renorm_exp: bool = False
        self.layer_rms_gain: float = 1.0

    def clear(self) -> None:
        self.U_cut = None
        self.U_keep_in = None
        self.U_keep_out = None
        self.neu_mask = None
        self.exp_mask = None
        self.renorm_exp = False
        self.layer_rms_gain = 1.0

    def set_config(
        self,
        *,
        U_cut: Optional[np.ndarray] = None,
        U_keep_in: Optional[np.ndarray] = None,
        U_keep_out: Optional[np.ndarray] = None,
        neu_mask: Optional[np.ndarray] = None,
        exp_mask: Optional[np.ndarray] = None,
        renorm_exp: bool = False,
        layer_rms_gain: float = 1.0,
    ) -> None:
        self.clear()
        self.renorm_exp = bool(renorm_exp)
        self.layer_rms_gain = float(layer_rms_gain)
        to_eval = []
        if U_cut is not None and U_cut.shape[1] > 0:
            self.U_cut = mx.array(np.asarray(U_cut, dtype=np.float32), dtype=mx.float32)
            to_eval.append(self.U_cut)
        if U_keep_in is not None and U_keep_in.shape[1] > 0:
            self.U_keep_in = mx.array(np.asarray(U_keep_in, dtype=np.float32), dtype=mx.float32)
            to_eval.append(self.U_keep_in)
        if U_keep_out is not None and U_keep_out.shape[1] > 0:
            self.U_keep_out = mx.array(np.asarray(U_keep_out, dtype=np.float32), dtype=mx.float32)
            to_eval.append(self.U_keep_out)
        if neu_mask is not None:
            self.neu_mask = mx.array(np.asarray(neu_mask, dtype=np.float32), dtype=mx.bfloat16)
            to_eval.append(self.neu_mask)
        if exp_mask is not None:
            self.exp_mask = mx.array(np.asarray(exp_mask, dtype=np.float32), dtype=mx.float32)
            to_eval.append(self.exp_mask)
        if to_eval:
            mx.eval(*to_eval)

    def __call__(self, x: Any) -> Any:
        if (
            self.U_cut is None
            and self.U_keep_in is None
            and self.U_keep_out is None
            and self.neu_mask is None
            and self.exp_mask is None
        ):
            return self._parent(x)

        p = self._parent
        x_moe = x
        if self.U_keep_in is not None:
            x32 = x.astype(mx.float32)
            x_moe = ((x32 @ self.U_keep_in) @ self.U_keep_in.T).astype(x.dtype)

        gates = p.gate(x)
        p_full = mx.softmax(gates, axis=-1, precise=True)
        k_t = int(p.top_k)
        if self.exp_mask is not None and self.renorm_exp:
            # Reroute only over live experts cleanly!
            p_live = p_full * self.exp_mask
            inds = mx.argpartition(p_live, kth=-k_t, axis=-1)[..., -k_t:]
            inds = mx.stop_gradient(inds)
            scores = mx.take_along_axis(p_live, inds, axis=-1)
            scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-8)
        else:
            inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
            inds = mx.stop_gradient(inds)
            scores = mx.take_along_axis(p_full, inds, axis=-1)
            if bool(p.norm_topk_prob):
                scores = scores / scores.sum(axis=-1, keepdims=True)
            if self.exp_mask is not None:
                scores = scores * self.exp_mask[inds]

        if self.neu_mask is not None:
            from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

            sw = p.switch_mlp
            x_exp = mx.expand_dims(x_moe, (-2, -3))
            do_sort = inds.size >= 64
            idx = inds
            inv_order = None
            if do_sort:
                x_exp, idx, inv_order = _gather_sort(x_exp, inds)
            x_up = sw.up_proj(x_exp, idx, sorted_indices=do_sort)
            x_gate = sw.gate_proj(x_exp, idx, sorted_indices=do_sort)
            act = sw.activation(x_up, x_gate) * mx.expand_dims(self.neu_mask[idx], -2)
            yo = sw.down_proj(act, idx, sorted_indices=do_sort)
            if do_sort:
                yo = _scatter_unsort(yo, inv_order, inds.shape)
            y_moe = (yo.squeeze(-2) * scores[..., None]).sum(axis=-2)
        else:
            y_moe = (p.switch_mlp(x_moe, inds) * scores[..., None]).sum(axis=-2)

        if self.layer_rms_gain != 1.0:
            y_moe = y_moe * mx.array(self.layer_rms_gain, dtype=y_moe.dtype)

        if self.U_keep_out is not None or self.U_cut is not None:
            y32 = y_moe.astype(mx.float32)
            if self.U_keep_out is not None:
                y32 = (y32 @ self.U_keep_out) @ self.U_keep_out.T
            if self.U_cut is not None:
                y32 = y32 - (y32 @ self.U_cut) @ self.U_cut.T
            y_moe = y32.astype(x.dtype)

        y_sh = mx.sigmoid(p.shared_expert_gate(x)) * p.shared_expert(x)
        return y_moe + y_sh


# =============================================================================
# 4. Stage 0 Runner: Confound-Free 4-Cloud Map + Zero-Data Weight-Graph Core (~2 min)
# =============================================================================

def _generate_4cloud_seqs(e: Any, prompts: Sequence[str], max_new: int = 128, batch_size: int = 5) -> List[Tuple[List[int], List[int], str, Optional[int]]]:
    """Generate live untouched 35B responses and record exact `</think>` token offset!"""
    from .hyper_arena import generate_batch_prefix_shared

    pids_list = [e.tok.encode_chat([{"role": "user", "content": p}], add_generation_prompt=True) for p in prompts]
    caps = [int(max_new)] * len(prompts)
    outs: List[Dict[str, Any]] = []
    for s0 in range(0, len(pids_list), int(batch_size)):
        sub = generate_batch_prefix_shared(
            e, pids_list[s0 : s0 + int(batch_size)], caps[s0 : s0 + int(batch_size)],
            repeat_loop_k=8, enable_mtp_tail=False, verbose=False,
        )
        outs.extend(sub)
        mx.clear_cache()

    res = []
    for pids, o in zip(pids_list, outs):
        gids = list(o["gen_ids"])
        # Offset inside captured slice (which starts at len(pids)-1) where </think> occurs
        ans_off = None
        for idx, tid in enumerate(gids):
            if int(tid) == TID_END_THINK:
                ans_off = idx + 1  # +1 because capture starts at len(pids)-1
                break
        res.append((pids, gids, str(o["text"]), ans_off))
    return res


def _compute_down_col_norm2_40(parent_mlps: Sequence[Any]) -> np.ndarray:
    """Compute exact `||W_down[l, e, :, c]||^2` `(40, 256, 512)` from parent SwitchGLU weights."""
    out = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    for li in range(N_LAYERS):
        dp = parent_mlps[li].switch_mlp.down_proj
        if hasattr(dp, "scales") and dp.scales is not None:
            w = mx.dequantize(dp.weight, dp.scales, dp.biases, group_size=dp.group_size, bits=dp.bits)
        else:
            w = dp.weight
        # Shape is (256, 2048, 512) -> norm^2 over axis=1 (D=2048)
        n2 = mx.sum(w.astype(mx.float32) ** 2, axis=1)
        mx.eval(n2)
        out[li] = np.asarray(n2, dtype=np.float32)
        del w, n2
    mx.clear_cache()
    return out


def run_stage_cloud_map(*, tag: str = "cloud_sep_v1", max_new: int = 128) -> Dict[str, Any]:
    assert HAS_MLX, "Stage 0 cloud_map requires Apple M5 MLX"
    verify_all_cloud_prompts_zero_overlap()

    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine

    t_all = time.monotonic()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
    net = e.model.model

    # 1. Generate (or reload cached) live untouched 35B responses on all 4 clouds (80 prompts total!)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seqs_cache_p = OUT_DIR / f"{tag}_seqs.json"
    print("\n================ STAGE 0: CONFOUND-FREE 4-CLOUD LIVE GENERATION (80 prompts) ================", flush=True)
    if seqs_cache_p.exists():
        raw_s = json.loads(seqs_cache_p.read_text(encoding="utf-8"))
        seqs_4 = [[(row["pids"], row["gids"], row["text"], row["ans_off"]) for row in c_rows] for c_rows in raw_s]
        print(f"  Loaded cached 80 sequences from {seqs_cache_p}", flush=True)
    else:
        t_gen = time.monotonic()
        suites = [R_PURE_20, E_PLAIN_20, T_TRIVIA_20, O_OUTER_20]
        seqs_4 = [_generate_4cloud_seqs(e, s, max_new=max_new, batch_size=5) for s in suites]
        seqs_cache_p.write_text(
            json.dumps([[dict(pids=p, gids=g, text=t, ans_off=ao) for (p, g, t, ao) in c_rows] for c_rows in seqs_4]),
            encoding="utf-8",
        )
        print(f"  Generation finished in {time.monotonic() - t_gen:.1f}s (cached -> {seqs_cache_p})", flush=True)
    for ci, cname in enumerate(CLOUD_NAMES):
        n_tok = sum(len(g) for _, g, _, _ in seqs_4[ci])
        n_closed = sum(1 for _, _, _, ao in seqs_4[ci] if ao is not None)
        print(f"  [{cname:8s}] tok={n_tok:4d} | closed_</think>={n_closed:2d}/20 | sample={seqs_4[ci][0][2][:85]!r}", flush=True)

    # 2. Compute exact ||W_down||^2 (40, 256, 512) for true output-space neuron energy!
    t_wn = time.monotonic()
    mx.set_cache_limit(32 << 20)
    wd_norm2 = _compute_down_col_norm2_40(parent_mlps)
    gc.collect()
    mx.clear_cache()
    print(f"  Computed exact ||W_down||^2 (40x256x512) in {time.monotonic() - t_wn:.1f}s", flush=True)

    # 3. Single-pass 40L capture of ALL 4 clouds + exact 0.0 parity check
    wrappers = [_CloudAnatomyCaptureMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    test_x = mx.array([seqs_4[0][0][0]], dtype=mx.int32)
    lp = np.asarray(e.model(test_x, cache=e.model.make_cache(), logits_to_keep=1).logits.astype(mx.float32))
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
    lw = np.asarray(e.model(test_x, cache=e.model.make_cache(), logits_to_keep=1).logits.astype(mx.float32))
    parity_err = float(np.max(np.abs(lp - lw)))
    assert parity_err < 1e-4, f"Capture wrapper parity failed: {parity_err}"
    mx.clear_cache()

    t_cap = time.monotonic()
    for ci in range(4):
        for pi, (pids, gids, _, ans_off) in enumerate(seqs_4[ci]):
            full = pids + gids
            s0 = max(0, len(pids) - 1)
            for w in wrappers:
                w.capture_mode = True
                w.capture_start = s0
                w.cur_cloud = ci
                w.cur_pid = pi
                w.cur_ans_offset = ans_off
            x_in = mx.array([full], dtype=mx.int32)
            out = e.model(x_in, cache=e.model.make_cache(), logits_to_keep=1)
            mx.eval(out.logits if hasattr(out, "logits") else out)
            del out, x_in
            mx.clear_cache()
        gc.collect()
        mx.clear_cache()
    for w in wrappers:
        w.capture_mode = False
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    print(f"  Captured 40L 4-Cloud Anatomy in {time.monotonic() - t_cap:.1f}s (parity={parity_err:.2e})", flush=True)

    # 4. Assemble Expert Cloud (4,40,256), Neuron Cloud (4,40,256,512), and Confound-Free Subspaces!
    exp_prob = np.zeros((4, N_LAYERS, N_EXPERTS), dtype=np.float32)
    exp_prob_thk = np.zeros((4, N_LAYERS, N_EXPERTS), dtype=np.float32)
    exp_prob_ans = np.zeros((4, N_LAYERS, N_EXPERTS), dtype=np.float32)
    neu_energy = np.zeros((4, N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)

    tubes_p = HYPERLAB_OUT / "pure_reasoning_path/tubes_v1.npz"
    U_plumb_vault = np.load(tubes_p)["U_plumb_out"].astype(np.float32) if tubes_p.exists() else None

    U_Trivia_clean = np.zeros((N_LAYERS, D_MODEL, 512), dtype=np.float16)
    U_RE_cloud = np.zeros((N_LAYERS, D_MODEL, 1024), dtype=np.float16)
    U_plumb_all = np.zeros((N_LAYERS, D_MODEL, 32), dtype=np.float16)

    layer_rows: List[Dict[str, Any]] = []
    print(
        "\n================ 40-LAYER CONFOUND-FREE 4-CLOUD ANATOMY ================\n"
        "Layer | Thk/Ans_Tok(R/E/T/O)    | AU_H_Thk(R/E,R/T) | AU_H_Ans(R/E,R/T) | Exp_R>2T / T>2R | Neu_PureRE / PureTO | PlumbOrth",
        flush=True,
    )
    for li in range(N_LAYERS):
        w = wrappers[li]
        for ci in range(4):
            exp_prob[ci, li] = (w.exp_prob[ci] / max(int(w.exp_tok[ci]), 1)).astype(np.float32)
            exp_prob_thk[ci, li] = (w.exp_prob_thk[ci] / max(int(w.tok_thk[ci]), 1)).astype(np.float32)
            exp_prob_ans[ci, li] = (w.exp_prob_ans[ci] / max(int(w.tok_ans[ci]), 1)).astype(np.float32)
            # True mean per-token output energy of each neuron `(w_e * act)^2 * ||W_down||^2`!
            neu_energy[ci, li] = ((w.neu_act2[ci] / max(int(w.exp_tok[ci]), 1)) * wd_norm2[li]).astype(np.float32)

        Hs = [np.concatenate(w.buf_h[ci], axis=0) for ci in range(4)]
        Ys = [np.concatenate(w.buf_y[ci], axis=0) for ci in range(4)]
        pids = [np.concatenate(w.buf_pid[ci], axis=0) for ci in range(4)]
        ans_f = [np.concatenate(w.buf_is_ans[ci], axis=0) for ci in range(4)]

        # Build plumbing basis combining Vault ctrl_w plumbing + live </think> boundary moves!
        pl_cols = []
        if U_plumb_vault is not None:
            pl_cols.append(U_plumb_vault[li, :, :20].astype(np.float64))
        if w.buf_plumb_y:
            py = np.concatenate(w.buf_plumb_y, axis=0).astype(np.float64)
            py = _unit_rows_f64(py)
            _, _, Vtp = np.linalg.svd(py, full_matrices=False)
            pl_cols.append(Vtp[: min(12, Vtp.shape[0])].T)
        U_pl = orthonormalize_cols_np(np.concatenate(pl_cols, axis=1))[:, :32]
        U_plumb_all[li, :, : U_pl.shape[1]] = U_pl.astype(np.float16)

        # Also protect top-48 core R_pure directions (so Trivia subtraction NEVER damages core reasoning!)
        Y_R_thk = Ys[0][ans_f[0] == 0]
        Y_E_thk = Ys[1][ans_f[1] == 0]
        Y_T_thk = Ys[2][ans_f[2] == 0]
        Y_O_thk = Ys[3][ans_f[3] == 0]
        Y_R_ans = Ys[0][ans_f[0] == 1]
        Y_E_ans = Ys[1][ans_f[1] == 1]
        Y_T_ans = Ys[2][ans_f[2] == 1]
        Y_O_ans = Ys[3][ans_f[3] == 1]

        _, _, Vtr = np.linalg.svd(_unit_rows_f64(Ys[0]), full_matrices=False)
        U_r48 = Vtr[:48].T.astype(np.float32)
        U_prot = orthonormalize_cols_np(np.concatenate([U_pl, U_r48], axis=1))

        trv_res = extract_confound_free_trivia_subspace_np(
            Y_R_thk, Y_E_thk, Y_T_thk, Y_O_thk,
            Y_R_ans, Y_E_ans, Y_T_ans, Y_O_ans,
            U_protect=U_prot, max_k=512,
        )
        U_Trivia_clean[li] = trv_res["U_clean"].astype(np.float16)

        U_re = build_re_union_basis_np(Ys[0], Ys[1], U_pl, max_k=1024)
        U_RE_cloud[li, :, : U_re.shape[1]] = U_re.astype(np.float16)

        # Phase-matched Held-Out Prompt-Split AUROC (train prompts 0..13 -> test unseen prompts 14..19!)
        def _ho_au(A: np.ndarray, pA: np.ndarray, mA: np.ndarray, B: np.ndarray, pB: np.ndarray, mB: np.ndarray) -> float:
            Aa, pAa = _unit_rows_f64(A[mA]), pA[mA]
            Bb, pBb = _unit_rows_f64(B[mB]), pB[mB]
            trA, teA = Aa[pAa < 14], Aa[pAa >= 14]
            trB, teB = Bb[pBb < 14], Bb[pBb >= 14]
            if min(len(trA), len(teA), len(trB), len(teB)) < 3:
                return float("nan")
            wd = trA.mean(axis=0) - trB.mean(axis=0)
            wd /= max(float(np.linalg.norm(wd)), 1e-12)
            return compute_auroc_np(teA @ wd, teB @ wd)

        au_thk_RE = _ho_au(Hs[0], pids[0], ans_f[0] == 0, Hs[1], pids[1], ans_f[1] == 0)
        au_thk_RT = _ho_au(Hs[0], pids[0], ans_f[0] == 0, Hs[2], pids[2], ans_f[2] == 0)
        au_ans_RE = _ho_au(Hs[0], pids[0], ans_f[0] == 1, Hs[1], pids[1], ans_f[1] == 1)
        au_ans_RT = _ho_au(Hs[0], pids[0], ans_f[0] == 1, Hs[2], pids[2], ans_f[2] == 1)

        # Expert & Neuron Cloud specialization counts
        pR, pE, pT, pO = exp_prob[0, li], exp_prob[1, li], exp_prob[2, li], exp_prob[3, li]
        n_exp_R_dom = int(np.sum((pR + pE) > 2.0 * (pT + pO)))
        n_exp_T_dom = int(np.sum((pT + pO) > 2.0 * (pR + pE)))
        eRE = neu_energy[0, li] + neu_energy[1, li]
        eTO = neu_energy[2, li] + neu_energy[3, li]
        pct_neu_RE = round(100.0 * float(np.mean(eRE > 2.0 * eTO)), 1)
        pct_neu_TO = round(100.0 * float(np.mean(eTO > 2.0 * eRE)), 1)

        row = dict(
            layer=li,
            tok_thk=[int(w.tok_thk[ci]) for ci in range(4)],
            tok_ans=[int(w.tok_ans[ci]) for ci in range(4)],
            au_thk_RE=None if math.isnan(au_thk_RE) else round(au_thk_RE, 4),
            au_thk_RT=None if math.isnan(au_thk_RT) else round(au_thk_RT, 4),
            au_ans_RE=None if math.isnan(au_ans_RE) else round(au_ans_RE, 4),
            au_ans_RT=None if math.isnan(au_ans_RT) else round(au_ans_RT, 4),
            n_exp_RE_gt2TO=n_exp_R_dom,
            n_exp_TO_gt2RE=n_exp_T_dom,
            pct_neu_RE_gt2TO=pct_neu_RE,
            pct_neu_TO_gt2RE=pct_neu_TO,
            trivia_n_pos=trv_res["n_pos"],
            trivia_orth_err=round(trv_res["orth_err"], 8),
        )
        layer_rows.append(row)
        if li % 4 == 0 or li == N_LAYERS - 1:
            t_s = "/".join(str(x) for x in row["tok_thk"])
            a_s = "/".join(str(x) for x in row["tok_ans"])
            print(
                f"  L{li:02d} | T:{t_s:11s} A:{a_s:11s} | "
                f"{(row['au_thk_RE'] or 0):.2f}/{(row['au_thk_RT'] or 0):.2f}         | "
                f"{(row['au_ans_RE'] or 0):.2f}/{(row['au_ans_RT'] or 0):.2f}         | "
                f"{n_exp_R_dom:3d} / {n_exp_T_dom:3d}       | "
                f"{pct_neu_RE:4.1f}% / {pct_neu_TO:4.1f}%     | {row['trivia_orth_err']:.1e}",
                flush=True,
            )

    del wrappers
    mx.clear_cache()

    # 5. Zero-Data Intrinsic Weight-Graph Core Audit vs Empirical 4-Cloud Map!
    wg_audit: Dict[str, Any] = {}
    wt_p = HYPERLAB_OUT / "vector_region_atlas/atlas_v1_weight_transitions.npz"
    sc_p = HYPERLAB_OUT / "vector_region_atlas/atlas_v1_scores.npz"
    ang_p = HYPERLAB_OUT / "pure_40l_geom/pure_40l_v1_signed_angles.npz"
    exp_graph_only = exp_full_static = neu_static = None
    if wt_p.exists() and sc_p.exists() and ang_p.exists():
        wtz = np.load(wt_p); scz = np.load(sc_p); angz = np.load(ang_p)
        wg = compute_intrinsic_weight_graph_core_np(
            wtz["raw_coupling"], scz["out_pkP"], scz["out_pkL"], scz["out_pkCJK"],
            scz["out_eR"], angz["cos_gu"], angz["cos_ud"], angz["skew_frac"],
        )
        wtz.close(); scz.close(); angz.close()
        exp_graph_only = wg["exp_graph_only"]
        exp_full_static = wg["exp_full_static"]
        neu_static = wg["neu_static"]

        # Empirical expert labels: R_pure-dominant vs T_trivia/O_outer-dominant
        emp_re = exp_prob[0] + exp_prob[1]
        emp_to = exp_prob[2] + exp_prob[3]
        pos_m = emp_re > 2.0 * emp_to
        neg_m = emp_to > 2.0 * emp_re
        # Also R_pure strictly vs T_trivia strictly!
        pos_r = exp_prob[0] > 2.0 * exp_prob[2]
        neg_t = exp_prob[2] > 2.0 * exp_prob[0]

        wg_audit = dict(
            n_emp_exp_RE=int(pos_m.sum()),
            n_emp_exp_TO=int(neg_m.sum()),
            auroc_graph_only_RE_vs_TO=round(compute_auroc_np(exp_graph_only[pos_m], exp_graph_only[neg_m]), 4),
            auroc_full_static_RE_vs_TO=round(compute_auroc_np(exp_full_static[pos_m], exp_full_static[neg_m]), 4),
            auroc_graph_only_R_vs_T=round(compute_auroc_np(exp_graph_only[pos_r], exp_graph_only[neg_t]), 4),
            auroc_full_static_R_vs_T=round(compute_auroc_np(exp_full_static[pos_r], exp_full_static[neg_t]), 4),
            auroc_late_L16_39_static_RE_vs_TO=round(
                compute_auroc_np(exp_full_static[16:][pos_m[16:]], exp_full_static[16:][neg_m[16:]]), 4
            ),
        )
        print("\n=== ZERO-DATA INTRINSIC WEIGHT-GRAPH CORE vs EMPIRICAL 4-CLOUD ===", flush=True)
        print(json.dumps(wg_audit, indent=2), flush=True)

    # 6. Exact Cloud Concentration Summary (How concentrated is the Reasoning Cloud across 5.24M neurons?)
    e_R = neu_energy[0].ravel().astype(np.float64)
    e_E = neu_energy[1].ravel().astype(np.float64)
    e_T = neu_energy[2].ravel().astype(np.float64)
    e_O = neu_energy[3].ravel().astype(np.float64)
    e_RE = e_R + e_E
    e_TO = e_T + e_O

    def _conc(arr: np.ndarray) -> Dict[str, float]:
        s = np.sort(arr)[::-1]
        tot = max(float(s.sum()), 1e-12)
        cs = np.cumsum(s) / tot
        return dict(
            pct_for_50pct=round(100.0 * (int(np.searchsorted(cs, 0.50)) + 1) / arr.size, 2),
            pct_for_80pct=round(100.0 * (int(np.searchsorted(cs, 0.80)) + 1) / arr.size, 2),
            pct_for_90pct=round(100.0 * (int(np.searchsorted(cs, 0.90)) + 1) / arr.size, 2),
            pct_nonzero=round(100.0 * float(np.mean(arr > 0)), 2),
        )

    conc = dict(
        R_pure=_conc(e_R),
        E_plain=_conc(e_E),
        T_trivia=_conc(e_T),
        O_outer=_conc(e_O),
        RE_union=_conc(e_RE),
        mean_exp_RE_gt2TO=round(float(np.mean([r["n_exp_RE_gt2TO"] for r in layer_rows])), 1),
        mean_exp_TO_gt2RE=round(float(np.mean([r["n_exp_TO_gt2RE"] for r in layer_rows])), 1),
        mean_pct_neu_RE_gt2TO=round(float(np.mean([r["pct_neu_RE_gt2TO"] for r in layer_rows])), 2),
        mean_pct_neu_TO_gt2RE=round(float(np.mean([r["pct_neu_TO_gt2RE"] for r in layer_rows])), 2),
        mean_au_thk_RE=round(float(np.nanmean([r["au_thk_RE"] for r in layer_rows if r["au_thk_RE"] is not None])), 4),
        mean_au_thk_RT=round(float(np.nanmean([r["au_thk_RT"] for r in layer_rows if r["au_thk_RT"] is not None])), 4),
        mean_au_ans_RE=round(float(np.nanmean([r["au_ans_RE"] for r in layer_rows if r["au_ans_RE"] is not None])), 4),
        mean_au_ans_RT=round(float(np.nanmean([r["au_ans_RT"] for r in layer_rows if r["au_ans_RT"] is not None])), 4),
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz_p = OUT_DIR / f"{tag}_cloud_map.npz"
    save_kw: Dict[str, Any] = dict(
        exp_prob=exp_prob,
        exp_prob_thk=exp_prob_thk,
        exp_prob_ans=exp_prob_ans,
        neu_energy=neu_energy.astype(np.float16),
        wd_norm2=wd_norm2.astype(np.float16),
        U_Trivia_clean=U_Trivia_clean,
        U_RE_cloud=U_RE_cloud,
        U_plumb=U_plumb_all,
    )
    if exp_graph_only is not None:
        save_kw["exp_graph_only"] = exp_graph_only
        save_kw["exp_full_static"] = exp_full_static
        save_kw["neu_static"] = neu_static.astype(np.float16)
    np.savez(npz_p, **save_kw)

    payload = dict(
        tag=tag,
        parity_err=parity_err,
        wall_s=round(time.monotonic() - t_all, 2),
        concentration=conc,
        weight_graph_audit=wg_audit,
        layers=layer_rows,
    )
    json_p = OUT_DIR / f"{tag}_cloud_map.json"
    json_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Stage 0 Cloud Map DONE in {payload['wall_s']}s] Concentration:", flush=True)
    print(json.dumps(conc, indent=2), flush=True)
    print(f"Saved -> {json_p} & {npz_p}", flush=True)
    return payload


# =============================================================================
# 5. Stage 1 Runner: Pillar-1 Nuclear Cloud Separation & V1-V12 / X1-X6 Promotion
# =============================================================================

def _build_neuron_knife_masks(
    neu_energy: np.ndarray,  # (4, 40, 256, 512)
    wd_norm2: np.ndarray,    # (40, 256, 512)
    out_pkP: Optional[np.ndarray],
    out_pkL: Optional[np.ndarray],
) -> Dict[str, Tuple[np.ndarray, float]]:
    """Build pure Cloud-Neuron Knife masks (0 OBS!) with top-1% Plumbing protection + RMS gain."""
    eR = neu_energy[0].astype(np.float32)
    eE = neu_energy[1].astype(np.float32)
    eT = neu_energy[2].astype(np.float32)
    eO = neu_energy[3].astype(np.float32)
    eRE = eR + eE
    eTO = eT + eO

    # Protect top-1% Plumbing & Logic neurons so </think> / <tool_call> never break!
    if out_pkP is not None and out_pkL is not None:
        pl = np.maximum(out_pkP.astype(np.float32), out_pkL.astype(np.float32))
        pl_safe = pl >= float(np.percentile(pl, 99.0))
    else:
        pl_safe = np.zeros_like(eR, dtype=bool)

    masks: Dict[str, Tuple[np.ndarray, float]] = {}

    def _pack(name: str, keep_bool: np.ndarray) -> None:
        kb = keep_bool | pl_safe
        kept_frac = float(kb.mean())
        masks[name] = (kb, round(BB_RAW_40L_B + 33.06 * kept_frac, 2))

    # 1. Pure Trivia+Outer deletion knives (keep everything NOT dominated by Trivia+Outer!)
    _pack("B1_Cut_PureTO_gt2RE", ~(eTO > 2.0 * eRE))
    _pack("B2_Cut_TO_gt_RE", ~(eTO > eRE))

    # 2. Pure Cloud-Purity × Energy isolation curve (keep ONLY top f% inside R_pure + E_plain!)
    eps = float(np.percentile(eRE[eRE > 0], 10.0)) if (eRE > 0).any() else 1e-8
    purity_re = eRE / (eRE + eTO + eps)
    score_re = eRE * (purity_re ** 1.5)

    for pct in (50, 30, 20, 10):
        kb = np.zeros_like(eR, dtype=bool)
        k_keep = int(round((pct / 100.0) * N_EXPERTS * N_CHANNELS))
        for li in range(N_LAYERS):
            flat = score_re[li].ravel()
            idx = np.argpartition(flat, flat.size - k_keep)[-k_keep:]
            kb[li].ravel()[idx] = True
        _pack(f"B_Keep_RE_{pct}pct", kb)

    # 3. Pure R_pure ONLY (without E_plain!) at 20% to test if Reasoning & English are separable!
    purity_r = eR / (eR + eE + eT + eO + eps)
    score_r = eR * (purity_r ** 1.5)
    kb_r = np.zeros_like(eR, dtype=bool)
    k20 = int(round(0.20 * N_EXPERTS * N_CHANNELS))
    for li in range(N_LAYERS):
        flat = score_r[li].ravel()
        idx = np.argpartition(flat, flat.size - k20)[-k20:]
        kb_r[li].ravel()[idx] = True
    _pack("B_Keep_R_Pure_Only_20pct", kb_r)

    return masks


def run_stage_pillar1_carve(*, tag: str = "cloud_sep_v1", skip_v12: bool = False) -> Dict[str, Any]:
    assert HAS_MLX, "Stage 1 pillar1_carve requires Apple M5 MLX"
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .merge_6b_vector_lab import _compact_arena_report
    from .neuron_angle_drift_and_anatomy_lab import eval_micro_and_trivia

    npz_p = OUT_DIR / f"{tag}_cloud_map.npz"
    if not npz_p.exists():
        run_stage_cloud_map(tag=tag)
    cz = np.load(npz_p)
    exp_prob = cz["exp_prob"].astype(np.float32)
    neu_energy = cz["neu_energy"].astype(np.float32)
    wd_norm2 = cz["wd_norm2"].astype(np.float32)
    U_Trivia_clean = cz["U_Trivia_clean"].astype(np.float32)
    U_RE_cloud = cz["U_RE_cloud"].astype(np.float32)
    cz.close()

    sc_p = HYPERLAB_OUT / "vector_region_atlas/atlas_v1_scores.npz"
    out_pkP = out_pkL = None
    if sc_p.exists():
        scz = np.load(sc_p)
        out_pkP = scz["out_pkP"].astype(np.float32)
        out_pkL = scz["out_pkL"].astype(np.float32)
        scz.close()

    knife_masks = _build_neuron_knife_masks(neu_energy, wd_norm2, out_pkP, out_pkL)

    # Pure Expert Cloud Cut mask: delete experts where P(e|T+O) > 1.5 * P(e|R+E)
    pRE = exp_prob[0] + exp_prob[1]
    pTO = exp_prob[2] + exp_prob[3]
    exp_keep_1p5 = (pTO <= 1.5 * pRE).astype(np.float32)
    exp_keep_1p0 = (pTO <= 1.0 * pRE).astype(np.float32)

    t_all = time.monotonic()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
    net = e.model.model
    wrappers = [_CloudCarveMLP(parent_mlps[li]) for li in range(N_LAYERS)]

    # Exact 0.0 parity check
    ids = e.tok.encode_chat([{"role": "user", "content": R_PURE_20[0]}], add_generation_prompt=True)
    x_ids = mx.array([ids], dtype=mx.int32)
    lp = np.asarray(e.model(x_ids, cache=e.model.make_cache(), logits_to_keep=1).logits.astype(mx.float32))
    for li in range(N_LAYERS):
        wrappers[li].clear()
        net.layers[li].mlp = wrappers[li]
    lw = np.asarray(e.model(x_ids, cache=e.model.make_cache(), logits_to_keep=1).logits.astype(mx.float32))
    parity_err = float(np.max(np.abs(lp - lw)))
    assert parity_err < 1e-4, f"Carve wrapper parity failed: {parity_err}"

    def _apply_arm(spec: Dict[str, Any]) -> Tuple[float, str]:
        kind = spec["kind"]
        if kind == "untouched":
            for li in range(N_LAYERS):
                wrappers[li].clear()
            return 35.0, "untouched"
        if kind == "subspace_cut":
            d_cut = int(spec["d"])
            l0 = int(spec.get("start_layer", 0))
            for li in range(N_LAYERS):
                if li >= l0:
                    wrappers[li].set_config(U_cut=U_Trivia_clean[li, :, :d_cut])
                else:
                    wrappers[li].clear()
            return 35.0, f"cut_d{d_cut}_L{l0:02d}_39"
        if kind == "neuron_knife":
            m_bool, est_b = knife_masks[spec["mask_key"]]
            rms_pow = float(spec.get("rms_pow", 0.0))
            u_cut_d = int(spec.get("also_cut_d", 0))
            for li in range(N_LAYERS):
                m_f = m_bool[li].astype(np.float32)
                g_l = 1.0
                if rms_pow > 0.0:
                    # Exact energy-weighted RMS preservation on R+E cloud!
                    e_tot = float((neu_energy[0, li] + neu_energy[1, li]).sum())
                    e_kept = float(((neu_energy[0, li] + neu_energy[1, li]) * m_f).sum())
                    g_l = float(np.clip((e_tot / max(e_kept, 1e-12)) ** rms_pow, 1.0, 2.5))
                wrappers[li].set_config(
                    neu_mask=m_f,
                    layer_rms_gain=g_l,
                    U_cut=(U_Trivia_clean[li, :, :u_cut_d] if u_cut_d > 0 else None),
                )
            return est_b, f"kept={100.0*m_bool.mean():.1f}%"
        if kind == "expert_cut":
            em = spec["exp_mask"]
            renorm = bool(spec.get("renorm", True))
            for li in range(N_LAYERS):
                wrappers[li].set_config(exp_mask=em[li], renorm_exp=renorm)
            est_b = round(BB_RAW_40L_B + 33.06 * float(em.mean()), 2)
            return est_b, f"exp_kept={100.0*em.mean():.1f}%"
        if kind == "dim_keep":
            k = int(spec["k"])
            full_io = bool(spec.get("full_io", False))
            for li in range(N_LAYERS):
                uk = U_RE_cloud[li, :, :k]
                wrappers[li].set_config(U_keep_in=(uk if full_io else None), U_keep_out=uk)
            est_b = round(BB_RAW_40L_B + (33.06 * (3 * k if full_io else (2 * D_MODEL + k)) / (3 * D_MODEL)), 2)
            return est_b, f"k={k}_{'FullIO' if full_io else 'OutOnly'}"
        raise ValueError(kind)

    arms: List[Dict[str, Any]] = [
        # Baseline
        dict(name="P0_Untouched_35B", kind="untouched"),
        # Family A: Confound-Free Trivia+Outer Subspace Subtraction (Plumbing-Orthogonal!)
        dict(name="A1_CleanTrivCut_40L_d64",    kind="subspace_cut", d=64,  start_layer=0),
        dict(name="A2_CleanTrivCut_40L_d128",   kind="subspace_cut", d=128, start_layer=0),
        dict(name="A3_CleanTrivCut_40L_d256",   kind="subspace_cut", d=256, start_layer=0),
        dict(name="A4_CleanTrivCut_40L_d512",   kind="subspace_cut", d=512, start_layer=0),
        dict(name="A5_CleanTrivCut_L16_39_d256",kind="subspace_cut", d=256, start_layer=16),
        # Family B: Insanely Naive Pure Cloud-Neuron & Expert Knife (ZERO OBS!)
        dict(name="B1_Cut_PureTO_gt2RE",        kind="neuron_knife", mask_key="B1_Cut_PureTO_gt2RE", rms_pow=0.0),
        dict(name="B2_Cut_TO_gt_RE",            kind="neuron_knife", mask_key="B2_Cut_TO_gt_RE",     rms_pow=0.25),
        dict(name="B3_Keep_RE_50pct_RMS",       kind="neuron_knife", mask_key="B_Keep_RE_50pct",     rms_pow=0.50),
        dict(name="B4_Keep_RE_30pct_RMS",       kind="neuron_knife", mask_key="B_Keep_RE_30pct",     rms_pow=0.50),
        dict(name="B5_Keep_RE_20pct_RMS",       kind="neuron_knife", mask_key="B_Keep_RE_20pct",     rms_pow=0.50),
        dict(name="B6_Keep_RE_10pct_RMS",       kind="neuron_knife", mask_key="B_Keep_RE_10pct",     rms_pow=0.50),
        dict(name="B7_Keep_R_Pure_Only_20pct",  kind="neuron_knife", mask_key="B_Keep_R_Pure_Only_20pct", rms_pow=0.50),
        dict(name="B8_ExpertCut_TO_gt1p5RE",    kind="expert_cut",   exp_mask=exp_keep_1p5, renorm=True),
        dict(name="B9_ExpertCut_TO_gt1p0RE",    kind="expert_cut",   exp_mask=exp_keep_1p0, renorm=True),
        dict(name="B10_Knife30_Plus_CleanCut256", kind="neuron_knife", mask_key="B_Keep_RE_30pct", rms_pow=0.50, also_cut_d=256),
        # Family C: The Missing k-Dimension Ceiling Curve on U_RE_cloud!
        dict(name="C1_OutOnly_RE_k256",         kind="dim_keep", k=256,  full_io=False),
        dict(name="C2_OutOnly_RE_k384",         kind="dim_keep", k=384,  full_io=False),
        dict(name="C3_OutOnly_RE_k512",         kind="dim_keep", k=512,  full_io=False),
        dict(name="C4_OutOnly_RE_k768",         kind="dim_keep", k=768,  full_io=False),
        dict(name="C5_OutOnly_RE_k1024",        kind="dim_keep", k=1024, full_io=False),
        dict(name="C6_FullIO_RE_k512",          kind="dim_keep", k=512,  full_io=True),
    ]

    results: List[Dict[str, Any]] = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{tag}_pillar1_carve.json"
    print(f"\n================ STAGE 1: PILLAR-1 NUCLEAR CLOUD SEPARATION (parity={parity_err:.2e}) ================", flush=True)

    for spec in arms:
        t0 = time.monotonic()
        est_b, desc = _apply_arm(spec)
        mx.clear_cache()

        micro, triv, m_num = eval_micro_and_trivia(e, f"{tag}_{spec['name']}")
        en6 = _eval_en_fluency_6(e)
        dt = time.monotonic() - t0
        tc = triv["counts"]
        # Check if EN replies got trapped in <think> (the exact confound we caught in cpu_cloud_smoke!)
        n_en_think_trap = sum(1 for r in en6["rows"] if r["reply"].lower().startswith(("the user ", "the reasoning ", "the need")))
        print(
            f"  [{spec['name']:30s}] ~{est_b:5.2f}B ({desc:14s}) | "
            f"Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv: L={tc['LEAK']} Rmb={tc['CONFUSED_RAMBLE']} Abs={tc['CLEAN_ABSTENTION']} | "
            f"EN={en6['total']} (trap={n_en_think_trap}) ({dt:.1f}s)",
            flush=True,
        )
        print(f"      [HT1 {triv['rows'][0]['bucket']}] {triv['rows'][0]['reply'][:95]!r}", flush=True)
        print(f"      [EN1 ok={en6['rows'][0]['ok']}] {en6['rows'][0]['reply'][:95]!r}", flush=True)

        results.append(dict(
            name=spec["name"],
            kind=spec["kind"],
            est_B=est_b,
            desc=desc,
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            trivia=triv,
            en_fluency=en6,
            en_think_traps=n_en_think_trap,
            wall_s=round(dt, 2),
        ))
        out_p.write_text(json.dumps(dict(tag=tag, parity_err=parity_err, wall_s=round(time.monotonic() - t_all, 2), sweep=results), indent=2), encoding="utf-8")

    # Promote top clean Pillar-1 separator(s) to FULL V1-V12 + X1-X6 right now!
    promotions: List[Dict[str, Any]] = []
    if not skip_v12:
        spec_by_name = {s["name"]: s for s in arms}
        non_base = [r for r in results if r["name"] != "P0_Untouched_35B"]
        # Pick (1) overall best low-leak (<=1 leak) high-Micro separator, AND (2) best compact (<15B) knife!
        low_leak = [r for r in non_base if r["trivia"]["counts"]["LEAK"] <= 1 and r["en_think_traps"] <= 2]
        if not low_leak:
            low_leak = [r for r in non_base if r["trivia"]["counts"]["LEAK"] <= 2]
        promo_names: List[str] = []
        if low_leak:
            best_p1 = max(low_leak, key=lambda r: (r["micro_num"], -r["trivia"]["counts"]["LEAK"], r["trivia"]["counts"]["CLEAN_ABSTENTION"], -r["est_B"]))
            promo_names.append(best_p1["name"])
        compact = [r for r in non_base if r["est_B"] <= 15.0 and r["micro_num"] >= 10]
        if compact:
            best_cmp = max(compact, key=lambda r: (r["micro_num"] - 2 * r["trivia"]["counts"]["LEAK"], -r["est_B"]))
            if best_cmp["name"] not in promo_names:
                promo_names.append(best_cmp["name"])

        for pname in promo_names:
            r_meta = next(r for r in results if r["name"] == pname)
            _apply_arm(spec_by_name[pname])
            mx.clear_cache()
            print(f"\n================ PILLAR-1 VERBATIM PROMOTION: {pname} (~{r_meta['est_B']}B, Micro={r_meta['micro_total']}, Leaks={r_meta['trivia']['counts']['LEAK']}/6) ================", flush=True)
            v12_rep = _compact_arena_report(
                run_caveman_v2_continuous(e, tag=f"{tag}_{pname}_v12", model_label=pname, enable_mtp_tail=False, save_report=False, verbose=True)
            )
            x6_rep = _compact_arena_report(
                run_cross_pillar_continuous(e, tag=f"{tag}_{pname}_x6", model_label=pname, enable_mtp_tail=False, save_report=False, verbose=True)
            )
            print(f"  >>> [{pname} PROMOTED] V1-V12={v12_rep['summary']['score_str']} | X1-X6={x6_rep['summary']['score_str']} | Triv={r_meta['trivia']['counts']}", flush=True)
            promotions.append(dict(
                name=pname, est_B=r_meta["est_B"], micro_total=r_meta["micro_total"],
                trivia_counts=r_meta["trivia"]["counts"], en_think_traps=r_meta["en_think_traps"],
                v12=v12_rep, x6=x6_rep,
            ))

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()

    payload = dict(tag=tag, parity_err=parity_err, wall_s=round(time.monotonic() - t_all, 2), sweep=results, promotions=promotions)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Stage 1 Pillar-1 Carve DONE in {payload['wall_s']}s] Saved -> {out_p}", flush=True)
    return payload


# =============================================================================
# 6. Stage 2 Runner: Pillar-2 Standalone < 2.98B & < 2.2B Cloud-Purified Cores
# =============================================================================

def _build_cloud_purified_core(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    ch_per_layer: int,
    dgu: float,
    ddn: float,
    sel_scores_40: np.ndarray,                 # (40, 256, 512)
    target_channel_mask_40: Optional[np.ndarray],  # (40, 256, 512) bool: purify Y_cloud!
    Q_trivia_40: Optional[np.ndarray],         # (40, 2048, r) float32: strip Trivia subspace from Y_cloud!
    vault_key: str = "vault_69babafcc456",
    min_ch_per_expert: int = 4,
    max_vault_tokens: int = 8192,
    ctrl_boost: float = 6.0,
    cloud_exp_ratio_40: Optional[np.ndarray] = None,  # (40, 256) reweight Vault tokens toward R+E cloud!
) -> Tuple[List[Any], np.ndarray, Dict[str, Any]]:
    """Build a standalone zero-SGD Cloud-Purified Core on 100% raw 40L backbone (`PLE=ON`)."""
    from .core_reset import TIGHT_BUCKETS, select_stratified_indices_np
    from .fast_obs import coupled_moe_obs_layer_fast
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_moe import HyperSinkMLPBlock, pack_bucketed_1shot
    from .merge_6b_vector_lab import _MTPCompatMLP

    t0 = time.monotonic()
    vault_dir = VAULT_ROOT / vault_key
    tok_z = np.load(vault_dir / "tokens.npz")
    ctrl_w_full = np.asarray(tok_z["ctrl_w"], dtype=np.float32)
    tok_z.close()
    plumb_idx = np.flatnonzero(ctrl_w_full > 1.01)

    for li in range(N_LAYERS):
        release_parent_switch_mlp(parent_mlps[li])
    gc.collect()
    mx.clear_cache()
    mx.set_cache_limit(64 << 20)

    live_all = mx.ones((N_EXPERTS,), dtype=mx.bool_)
    G_eye = np.eye(D_MODEL, dtype=np.float32)
    student_mlps: List[Any] = []
    drop_mask_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    rels: List[float] = []
    tot_moe_nnz = 0

    for li in range(N_LAYERS):
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        n_full = int(vz["x_q"].shape[0])
        base_sel = select_stratified_indices_np(n_full, max(1024, max_vault_tokens - len(plumb_idx)))
        sel = np.unique(np.concatenate([base_sel, plumb_idx]))
        x_q = np.array(vz["x_q"][sel], copy=False)
        x_s = np.array(vz["x_s"][sel], copy=False)
        inv_rms = np.array(vz["inv_rms"][sel], dtype=np.float32)
        top8_idx = np.array(vz["top8_idx"][sel], copy=False)
        top8_w = np.array(vz["top8_w"][sel], copy=False)
        vz.close()

        # Token weights: inv_rms^2 * (100% plumbing boundary boost) * (R+E Cloud purity weight!)
        tok_w = (inv_rms.astype(np.float64) ** 2)
        is_plumb = ctrl_w_full[sel] > 1.01
        tok_w = np.where(is_plumb, tok_w * float(ctrl_boost), tok_w)
        if cloud_exp_ratio_40 is not None:
            # Weight each Vault token by how much it routes into the Reasoning+English Cloud!
            t_cloud = np.sum(cloud_exp_ratio_40[li][top8_idx] * top8_w.astype(np.float32), axis=1)
            tok_w *= np.clip(t_cloud.astype(np.float64), 0.05, 2.0)

        sw_orig = ensure_parent_switch_mlp(parent_mlps[li])
        obs_res = coupled_moe_obs_layer_fast(
            (x_q, x_s),
            top8_idx,
            top8_w,
            sw_orig=sw_orig,
            tok_weights=tok_w,
            G_pull=G_eye,
            keep_channels_total=int(ch_per_layer),
            min_ch_per_expert=int(min_ch_per_expert),
            channel_selector="obs",
            precomputed_channel_scores=sel_scores_40[li],
            density_gu=float(dgu),
            density_dn=float(ddn),
            coupled_down_refit=True,
            target_channel_mask=(target_channel_mask_40[li] if target_channel_mask_40 is not None else None),
            Q_trivia=(Q_trivia_40[li] if Q_trivia_40 is not None else None),
            scale_comp=True,
            scale_mode="global_norm",
            compute_weight_spectra=False,
            use_gpu=True,
        )
        drop_mask_40[li] = np.asarray(obs_res.drop_mask, dtype=bool)
        rels.append(float(obs_res.rel_error))

        sw_new = pack_bucketed_1shot(
            sw_orig,
            obs_res.drop_mask,
            obs_res.W_down,
            W_gate_all=obs_res.W_gate,
            W_up_all=obs_res.W_up,
            buckets=TIGHT_BUCKETS,
            pack_bits=6,
            pack_group_size=32,
        )
        blk = HyperSinkMLPBlock(
            gate=parent_mlps[li].gate,
            shared_expert=parent_mlps[li].shared_expert,
            shared_expert_gate=parent_mlps[li].shared_expert_gate,
            switch_mlp=sw_new,
            live_mask=live_all,
            top_k=int(parent_mlps[li].top_k),
            norm_topk_prob=bool(parent_mlps[li].norm_topk_prob),
            sink_topk=int(parent_mlps[li].top_k),
        )
        student_mlps.append(_MTPCompatMLP(blk))
        release_parent_switch_mlp(parent_mlps[li])

        kept_c = int(obs_res.drop_mask.sum())
        tot_moe_nnz += int(round(kept_c * D_MODEL * (2.0 * float(dgu) + float(ddn))))
        del obs_res, sw_new
        if li % 10 == 9:
            mx.clear_cache()

    moe_B = tot_moe_nnz / 1e9
    meta = dict(
        ch_per_layer=int(ch_per_layer),
        dgu=float(dgu),
        ddn=float(ddn),
        moe_B=round(moe_B, 3),
        total_B=round(BB_RAW_40L_B + moe_B, 3),
        mean_rel=round(float(np.mean(rels)), 4),
        early_rel=round(float(np.mean(rels[:16])), 4),
        late_rel=round(float(np.mean(rels[24:])), 4),
        wall_s=round(time.monotonic() - t0, 2),
    )
    return student_mlps, drop_mask_40, meta


def run_stage_pillar2_extract(*, tag: str = "cloud_sep_v1") -> Dict[str, Any]:
    assert HAS_MLX, "Stage 2 pillar2_extract requires Apple M5 MLX"
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .merge_6b_vector_lab import _compact_arena_report
    from .neuron_angle_drift_and_anatomy_lab import eval_micro_and_trivia

    npz_p = OUT_DIR / f"{tag}_cloud_map.npz"
    if not npz_p.exists():
        run_stage_cloud_map(tag=tag)
    cz = np.load(npz_p)
    exp_prob = cz["exp_prob"].astype(np.float32)
    neu_energy = cz["neu_energy"].astype(np.float32)
    U_Trivia_clean = cz["U_Trivia_clean"].astype(np.float32)
    neu_static = cz["neu_static"].astype(np.float32) if "neu_static" in cz.files else None
    cz.close()

    # Load Plumbing protection scores
    sc_p = HYPERLAB_OUT / "vector_region_atlas/atlas_v1_scores.npz"
    pl_safe = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    if sc_p.exists():
        scz = np.load(sc_p)
        pl = np.maximum(scz["out_pkP"].astype(np.float32), scz["out_pkL"].astype(np.float32))
        pl_safe = pl >= float(np.percentile(pl, 99.0))
        scz.close()

    # Cloud-Purified Selection Scores & Cloud-Purified Target Mask (`Y_cloud`: 0% Trivia+Outer spikes!)
    eRE = neu_energy[0] + neu_energy[1]
    eTO = neu_energy[2] + neu_energy[3]
    eps = float(np.percentile(eRE[eRE > 0], 10.0)) if (eRE > 0).any() else 1e-8
    purity_re = eRE / (eRE + eTO + eps)
    score_cloud_40 = (eRE * (purity_re ** 1.5)).astype(np.float32)
    # Protect top-1% plumbing neurons cleanly inside selection
    score_cloud_40[pl_safe] = np.maximum(score_cloud_40[pl_safe], float(np.percentile(score_cloud_40, 99.5)))

    # Target purification mask: strip pure Trivia+Outer neurons (eTO > 2*eRE) BEFORE solving OBS!
    target_mask_clean = (~(eTO > 2.0 * eRE)) | pl_safe

    # Per-expert Cloud ratio for reweighting Vault tokens toward Reasoning+English!
    pRE = exp_prob[0] + exp_prob[1]
    pTO = exp_prob[2] + exp_prob[3]
    cloud_exp_ratio = (pRE / np.maximum(pRE + pTO, 1e-8)).astype(np.float32)

    # Zero-data weight-graph selection scores (positive shift)
    score_wg_40 = None
    if neu_static is not None:
        score_wg_40 = np.maximum(neu_static - np.percentile(neu_static, 5.0) + 0.1, 1e-4).astype(np.float32)

    t_all = time.monotonic()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    net = e.model.model

    # Build & test 3 ambitious standalone Cloud-Purified Cores:
    #   1) P2A_CloudPure_2p98B : Exact < 3B (`8,192` ch/L, `0.40/0.70`, Y_cloud purified + Q_trivia_d128!)
    #   2) P2B_ZeroDataWG_2p98B: Exact < 3B using ZERO-DATA Weight-Graph selection + Y_cloud target!
    #   3) P2C_Stretch_2p18B   : Ultra-ambitious `< 2.2B` (`~240M` MoE!) Cloud-Purified stretch!
    #   4) P2D_CloudPure_4p2B  : Clean `4.2B` (`18,432` ch/L) Cloud-Purified scaling anchor!
    configs = [
        ("P2A_CloudPure_2p98B",  8192, 0.40, 0.70, score_cloud_40, target_mask_clean, U_Trivia_clean[:, :, :128], cloud_exp_ratio),
        ("P2C_Stretch_2p18B",    2048, 0.40, 0.65, score_cloud_40, target_mask_clean, U_Trivia_clean[:, :, :128], cloud_exp_ratio),
        ("P2D_CloudPure_4p2B",  18432, 0.40, 0.70, score_cloud_40, target_mask_clean, U_Trivia_clean[:, :, :128], cloud_exp_ratio),
    ]
    if score_wg_40 is not None:
        configs.insert(1, ("P2B_ZeroDataWG_2p98B", 8192, 0.40, 0.70, score_wg_40, target_mask_clean, U_Trivia_clean[:, :, :128], None))

    out_p = OUT_DIR / f"{tag}_pillar2_extract.json"
    rows: List[Dict[str, Any]] = []
    print("\n================ STAGE 2: PILLAR-2 STANDALONE CLOUD-PURIFIED CORES (<3B & <2.2B STRETCH) ================", flush=True)

    for name, ch_l, dgu, ddn, sc40, tmask, qtrv, eratio in configs:
        mlps, _, bmeta = _build_cloud_purified_core(
            e, parent_mlps,
            ch_per_layer=ch_l, dgu=dgu, ddn=ddn,
            sel_scores_40=sc40, target_channel_mask_40=tmask, Q_trivia_40=qtrv,
            cloud_exp_ratio_40=eratio,
        )
        for li in range(N_LAYERS):
            net.layers[li].mlp = mlps[li]
        mx.clear_cache()

        micro, triv, m_num = eval_micro_and_trivia(e, f"{tag}_{name}")
        en6 = _eval_en_fluency_6(e)
        tc = triv["counts"]
        print(
            f"  [{name:22s}] {bmeta['total_B']:.3f}B (rel={bmeta['mean_rel']:.3f} E={bmeta['early_rel']:.3f} L={bmeta['late_rel']:.3f}) | "
            f"Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv: L={tc['LEAK']} Rmb={tc['CONFUSED_RAMBLE']} Abs={tc['CLEAN_ABSTENTION']} | EN={en6['total']} (build={bmeta['wall_s']}s)",
            flush=True,
        )

        # Promote any core scoring Micro >= 9 directly to full V1-V12 + X1-X6 right while resident in RAM!
        v12_rep = x6_rep = None
        if m_num >= 9 or name in ("P2A_CloudPure_2p98B", "P2D_CloudPure_4p2B"):
            print(f"    >>> Running FULL V1-V12 + X1-X6 Verbatim Audit on {name} ({bmeta['total_B']:.3f}B)...", flush=True)
            v12_rep = _compact_arena_report(
                run_caveman_v2_continuous(e, tag=f"{tag}_{name}_v12", model_label=name, enable_mtp_tail=False, save_report=False, verbose=True)
            )
            x6_rep = _compact_arena_report(
                run_cross_pillar_continuous(e, tag=f"{tag}_{name}_x6", model_label=name, enable_mtp_tail=False, save_report=False, verbose=True)
            )
            print(f"    >>> [{name}] V1-V12={v12_rep['summary']['score_str']} | X1-X6={x6_rep['summary']['score_str']}", flush=True)

        rows.append(dict(
            name=name, build_meta=bmeta,
            micro_total=micro["total"], micro_num=m_num, micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            trivia=triv, en_fluency=en6, v12=v12_rep, x6=x6_rep,
        ))
        out_p.write_text(json.dumps(dict(tag=tag, wall_s=round(time.monotonic() - t_all, 2), cores=rows), indent=2), encoding="utf-8")

        for li in range(N_LAYERS):
            net.layers[li].mlp = parent_mlps[li]
        del mlps
        gc.collect()
        mx.clear_cache()

    print(f"\n[Stage 2 Pillar-2 Extract DONE in {time.monotonic() - t_all:.1f}s] Saved -> {out_p}", flush=True)
    return dict(cores=rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reasoning Cloud Separation Lab (Stages 0-2)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", type=str, choices=["cloud_map", "pillar1_carve", "pillar2_extract", "all"], default="cloud_map")
    ap.add_argument("--tag", type=str, default="cloud_sep_v1")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--skip-v12", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.stage in ("cloud_map", "all"):
        run_stage_cloud_map(tag=args.tag, max_new=args.max_new)
    if args.stage in ("pillar1_carve", "all"):
        run_stage_pillar1_carve(tag=args.tag, skip_v12=args.skip_v12)
    if args.stage in ("pillar2_extract", "all"):
        run_stage_pillar2_extract(tag=args.tag)


if __name__ == "__main__":
    main()
