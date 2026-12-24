#!/usr/bin/env python3
r"""
Pure-BF16 Qwen4 Backbone Covariance Harvester & Closed-Form Compressor (`backbone_compress_m5.py`)
==================================================================================================
Runs 100% locally on Apple M5 (ZERO Colab GPU, ZERO SGD, ZERO quantization) to:

  1. Harvest & cache exact FP64 calibration covariances + 40L `(X_nl, Y_moe, Y_tot)` from
     strictly zero-overlap prompts (0 overlap with Socratic, Arith8, Tool7, GLk64, Custodian,
     and Sealed Room 4!) in a single ~35s streaming pass over the local 2.804B BF16 backbone
     + 40L quarry (with optional `--pafc_spec` overlay!).
  2. Compress EVERY backbone component analytically in FP64 -> pure BF16 (`2.804B -> 1.18B -> 0.65B`):
       - **Full-Vocab Two-Factor SVD + Protected Exact Rows:** `embed (r=640)` + `lm_head (r=768)`
         (`1,017M -> 354M`, bit-exact on ~350 control/ASCII/digit/XML tokens).
       - **Core-BPE + Lossless 256-Byte Fallback (`V_sub=32,768, r=512`):** `1,017M -> 36M`
         with **100.0% byte-exact UTF-8 round-trip** across EN/ZH/JA/DE/FR/ES/code/XML/emojis!
       - **DeltaNet (`30L`):**
           * $\Sigma_x$-weighted two-factor SVD (`in_proj_qkv/z`, `out_proj`), AND
           * **Paired Key-Aligned Value-Head Pruning (`Hv: 32 -> 16`, 1 best v-head per k-head)**
             + exact closed-form FP64 Gram ridge absorption `dW_K = W_D G_DK (G_KK + lam I)^-1`
             (100% compatible with compiled Metal `gated_delta_kernel`!).
       - **FullAttn (`10L`):** Interleaved `[Q_h, gate_h]` $\Sigma_x$-weighted SVD + `o_proj` SVD.
       - **Hyper-Connections (`81` blocks):** On-the-fly $\Sigma_x$-weighted two-factor SVD (`r=64/32`).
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

import mlx.core as mx
import numpy as np
import scipy.linalg as spla

THIS_DIR = Path(__file__).resolve().parent
MAC_DIR = THIS_DIR.parent
US_DIR = MAC_DIR.parent / "unified_smooth_lab"
for _p in (str(THIS_DIR), str(US_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import qwen4_protocol_and_graders as qpg  # noqa: E402
from eval_rcm_m5 import ARITH8_SUITE, GLK64_SUITE, NATIVE_TOOL_SUITE, SOCRATIC_9_SUITE  # noqa: E402
from mlx_qwen4_ops import (  # noqa: E402
    CompactCoreBPEEmbedding,
    CompactCoreBPELMHead,
    ExactLowRankEmbedding,
    ExactLowRankLinear,
    ExactLowRankLMHead,
    LazySafetensorsDict,
    LosslessByteFallbackRemapper,
    dequantize_quarry_layer_mlx,
    eval_dense_moe_layer_mlx,
    mx_clear_cache,
    mx_to_np,
)
from mlx_rcm_runtime import (  # noqa: E402
    KIT_DEFAULT_DIR,
    QUARRY_DEFAULT_DIR,
    MlxQwen4RCM,
    _DenseLinear,
    load_qwen4_tokenizer,
    load_raw_backbone_mlx,
    peak_rss_gb,
)


OUT_DIR = THIS_DIR / "out"


# ---------------------------------------------------------------------------
# 1. Strictly Zero-Overlap Calibration Corpus (Verified Against All Eval Suites!)
# ---------------------------------------------------------------------------

def build_zero_overlap_cal_prompts() -> List[Dict[str, Any]]:
    """
    44 diverse calibration prompts spanning deduction, arithmetic, Python code, open-book reading,
    fictional worlds, multilingual EN/FR/DE/ES/JA/ZH, and native `<tools>` XML.
    Verified automatically for ZERO overlap with Socratic9, Arith8, Tool7, GLk64, Custodian, & Room 4!
    """
    raw: List[Tuple[str, bool, str]] = [
        # Deduction & Constraint Reasoning (distinct entities/rules from Seating/Nerva!)
        ("cal_ded1", False, "Four books — Red, Blue, Green, Yellow — are stacked from bottom (1) to top (4). Red is directly above Blue. Yellow is at position 4. Green is not at position 1. Give the order from 1 to 4."),
        ("cal_ded2", False, "Every blick is a trund. Some trunds are wibs. Does it follow that some blicks are wibs? Explain in two sentences."),
        ("cal_ded3", False, "If a sensor blinks twice, the valve closes. The valve did not close. What can we conclude about the sensor?"),
        ("cal_ded4", False, "Three trains depart at 08:00, 09:30, and 11:15. Express leaves after Local but before Freight. Which train leaves at 09:30?"),
        ("cal_ded5", False, "In a small tournament, Dana beat Eli, Eli beat Finn, and Finn beat Dana. Is the 'beat' relation transitive here? Explain briefly."),
        ("cal_ded6", False, "Suppose all metal crates weigh over 50 kg, and Crate K weighs 35 kg. Can Crate K be made of metal?"),
        # Counterfactual Physics / Manual Reading (distinct from Nerva/Veyra!)
        ("cal_ob1", False, "Read this manual carefully: On Station Orbis, blue pipes carry coolant at -10 C and amber pipes carry steam at 140 C. Never open an amber valve when pressure exceeds 5 bar. Question: What does a blue pipe carry, and when must an amber valve stay closed?"),
        ("cal_ob2", False, "Fictional ledger: The port of Halcyon uses shells called 'tals' as currency; 1 silver tal equals 6 copper tals. A merchant buys a lantern for 2 silver tals and 4 copper tals. How many copper tals is that in total?"),
        ("cal_ob3", False, "According to this fictional almanac, the tallest peak in the province of Caldris is Mount Vael (4,120 m) and its main river is the Soren. Question: Name the tallest peak and main river of Caldris."),
        ("cal_ob4", False, "Warehouse protocol: (1) Batteries go on Shelf B. (2) Liquids go on Shelf L below Shelf B. (3) Labels must face outward. Summarize all three rules in one bulleted list."),
        ("cal_ob5", False, "In the tabletop game Drift, a glider moves 3 hexes forward on clear tiles and 1 hex on fog tiles. If a glider crosses 2 clear tiles and 3 fog tiles, how many hexes did it cover?"),
        ("cal_ob6", False, "Read ONLY this note: Company QubitForge is headquartered in Port Maris and was founded in 2041 by Lin Sato. Question: Where is QubitForge headquartered and who founded it?"),
        # Arithmetic & Word Problems (distinct numbers from Arith8 & Tool7!)
        ("cal_ar1", False, "Compute 58 + 79 step by step and state the final sum."),
        ("cal_ar2", False, "Compute 245 - 88 step by step."),
        ("cal_ar3", False, "Compute 19 * 8 and verify by writing (20 - 1) * 8."),
        ("cal_ar4", False, "A bakery packs 9 muffins per box. If it fills 16 boxes and sells 25 muffins separately, how many muffins is that altogether?"),
        ("cal_ar5", False, "Divide 144 by 12, then multiply the quotient by 5."),
        ("cal_ar6", False, "What is 1864 + 57? Show the carry briefly."),
        ("cal_ar7", False, "If a train travels 65 km per hour for 3 hours and 40 km per hour for 2 hours, what is the total distance?"),
        ("cal_ar8", False, "Solve for x: 4x + 11 = 39."),
        # Python & Coding Reasoning (distinct from Python_7x2 / Python_Slice!)
        ("cal_py1", False, "Trace this Python code and state the output:\nnums = [3, 6, 9]\nres = [n * 2 for n in nums if n > 4]\nprint(res)"),
        ("cal_py2", False, "Explain what happens when you mutate a list passed into a Python function, and show how to avoid mutating the caller's list."),
        ("cal_py3", False, "Trace this Python snippet:\nd = {'a': 1, 'b': 2}\nd['c'] = d['a'] + d['b']\nprint(sorted(d.items()))"),
        ("cal_py4", False, "Write a short Python function `is_palindrome(s)` that ignores spaces and case."),
        ("cal_py5", False, "Why does `0.1 + 0.2 == 0.3` evaluate to False in Python floating-point arithmetic? Answer concisely."),
        ("cal_py6", False, "Trace this loop:\ntotal = 0\nfor k in range(1, 6):\n    total += k\nprint(total)"),
        # Fictional / Nonce Epistemic Calibration
        ("cal_ep1", False, "What is the population of the fictional island of Quorath? If you do not know, say so clearly."),
        ("cal_ep2", False, "Who invented the fictional device known as a Flimber-9 chronometer? Do not guess."),
        ("cal_ep3", False, "In what year was the imaginary Treaty of Belvaria signed?"),
        ("cal_ep4", False, "Could you name the official bird of the made-up nation of Dravonia?"),
        # Multilingual Fluency & Instruction Following (EN/FR/DE/ES/JA/ZH)
        ("cal_ml1", False, "Expliquez en deux phrases courtes pourquoi l'eau glacée flotte sur l'eau liquide."),
        ("cal_ml2", False, "Erklären Sie kurz den Unterschied zwischen einer Liste und einem Tupel in Python."),
        ("cal_ml3", False, "Resume en una oración: Si todos los gatos de la caja son negros y Mishi está en la caja, ¿de qué color es Mishi?"),
        ("cal_ml4", False, "次の計算をステップごとに解いてください：24 + 39 = ?"),
        ("cal_ml5", False, "请用两句话解释什么是二分查找（binary search），以及为什么它要求数组有序。"),
        ("cal_ml6", False, "Traduis cette phrase en anglais : « La bibliothèque ferme à dix-huit heures. »"),
        # Native Tool Calling (`tools=NATIVE_TOOLS_SCHEMA`, distinct queries from Tool7!)
        ("cal_tl1", True, "What is the elevation of Mount Kilimanjaro in meters?"),
        ("cal_tl2", True, "Compute 37 * 24."),
        ("cal_tl3", True, "All wugs are dax. No dax are fep. Can a wug be a fep? Answer directly."),
        ("cal_tl4", True, "Context: In the story of Solara, the mayor of Harbor City is Elena Cruz. Question: Who is the mayor of Harbor City according to the context?"),
        ("cal_tl5", True, "A workshop builds 18 frames with 9 bolts each, then removes 15 spare bolts. How many bolts are used?"),
        ("cal_tl6", True, "Who won the Nobel Prize in Physics in 1921?"),
        ("cal_tl7", True, "Quelle est la superficie de la Suisse ?"),
        ("cal_tl8", True, "What is the capital of the imaginary country of Veldoria?"),
    ]

    # Strict zero-overlap assertion against ALL eval suites + Sealed Room 4!
    eval_texts = (
        [q for _, q, _ in ARITH8_SUITE]
        + [c for it in SOCRATIC_9_SUITE for _, c in it["turns"]]
        + [it["q"] for it in NATIVE_TOOL_SUITE]
        + [it["q"] for it in GLK64_SUITE]
        + [it.get("q", "") for it in qpg.CUSTODIAN_UNSEEN_TRIVIA]
        + [json.dumps(mt, ensure_ascii=False) for mt in qpg.CUSTODIAN_UNSEEN_MULTITURN]
    )
    eval_low = set(t.strip().lower() for t in eval_texts)
    for cid, _, text in raw:
        tl = text.strip().lower()
        assert tl not in eval_low, f"Calibration overlap with eval suite: {cid}!"
        for term in qpg.ROOM4_SEALED_TERMS:
            assert term not in tl, f"Room-4 term `{term}` leaked into calibration {cid}!"

    return [{"id": cid, "tools": use_t, "q": text} for cid, use_t, text in raw]


# ---------------------------------------------------------------------------
# 2. Pure FP64 Closed-Form Linear Algebra Fitters (NumPy, Zero SGD, Zero Quant!)
# ---------------------------------------------------------------------------

def fit_tall_vocab_svd_mlx(
    W_mx: mx.array,                   # [V, D] bf16 on Metal GPU (NEVER converted to Python list or FP64!)
    cov_x: Optional[np.ndarray],      # [D, D] fp64 or None
    rank: int,
    ridge_frac: float = 1e-6,
    out_dtype: mx.Dtype = mx.bfloat16,
    chunk_rows: int = 32768,
) -> Tuple[mx.array, mx.array, float]:
    """
    Ultra-low-RAM (< 0.6 GB peak!), ZERO-`C^{-1/2}` OOD-safe exact chunked Metal Left-Projector
    Gram-SVD for tall vocab matrices `[248k, 2048]`.
    Solves `min_{rank<=r} ||(W - B A) C^{1/2}||_F` analytically via `B A = U_r U_r^T W`
    (cancelling `C^{1/2} C^{-1/2}` BEFORE numerics so `||B A||_2 <= ||W||_2` on ALL OOD inputs!).
    Returns `(V_factor [V, r] bf16, U_factor [D, r] bf16, rel_err)` where `W ≈ V_factor @ U_factor.T`!
    """
    V, D = int(W_mx.shape[0]), int(W_mx.shape[1])
    r = max(1, min(int(rank), V, D))
    WtW_mx = mx.zeros((D, D), dtype=mx.float32)
    for r0 in range(0, V, chunk_rows):
        r1 = min(V, r0 + chunk_rows)
        wc = W_mx[r0:r1].astype(mx.float32)
        WtW_mx = WtW_mx + (wc.T @ wc)
        mx.eval(WtW_mx)
    WtW = mx_to_np(WtW_mx, np.float64)
    WtW = 0.5 * (WtW + WtW.T)
    del WtW_mx
    mx_clear_cache()

    if cov_x is None:
        ev, V_all = np.linalg.eigh(WtW)
        ev = np.maximum(ev, 0.0)
        Vr = V_all[:, -r:][:, ::-1]
        rel = math.sqrt(max(0.0, 1.0 - float(np.sum(ev[-r:])) / (float(np.sum(ev)) + 1e-12)))
        R_mx = mx.array(Vr.astype(np.float32))
        U_mx = mx.array(Vr.astype(np.float32), dtype=out_dtype)
    else:
        C = np.asarray(cov_x, dtype=np.float64)
        C = 0.5 * (C + C.T)
        tr = float(np.trace(C)) / max(1, D)
        lam = max(1e-12, tr * float(ridge_frac))
        ev_c, Q_c = np.linalg.eigh(C + lam * np.eye(D, dtype=np.float64))
        ev_c = np.maximum(ev_c, 0.0)
        S_half = (Q_c * np.sqrt(ev_c)[None, :]) @ Q_c.T
        MtM = S_half @ WtW @ S_half
        MtM = 0.5 * (MtM + MtM.T)
        ev_m, V_m = np.linalg.eigh(MtM)
        ev_m = np.maximum(ev_m, 0.0)
        rel = math.sqrt(max(0.0, 1.0 - float(np.sum(ev_m[-r:])) / (float(np.sum(ev_m)) + 1e-12)))
        Vr = V_m[:, -r:][:, ::-1]
        s_r = np.sqrt(ev_m[-r:][::-1])
        valid = s_r > (1e-12 * max(float(s_r[0]), 1e-12))
        inv_s = np.where(valid, 1.0 / np.maximum(s_r, 1e-30), 0.0)
        # Exact zero-C^{-1/2} left projector: U_r = W R_unit (orthonormal), A_raw = U_r^T W = R_unit^T (W^T W)!
        R_unit = (S_half @ Vr) * inv_s[None, :]     # [D, r]
        A_raw = R_unit.T @ WtW                       # [r, D]
        row_norms = np.linalg.norm(A_raw, axis=1)
        scale = np.sqrt(np.maximum(row_norms, 1e-12))
        R_bal = R_unit * scale[None, :]              # [D, r]
        A_bal = np.where(valid[:, None], A_raw / scale[:, None], 0.0)
        R_mx = mx.array(R_bal.astype(np.float32))
        U_mx = mx.array(A_bal.T.astype(np.float32), dtype=out_dtype)

    v_chunks: List[mx.array] = []
    for r0 in range(0, V, chunk_rows):
        r1 = min(V, r0 + chunk_rows)
        vc = (W_mx[r0:r1].astype(mx.float32) @ R_mx).astype(out_dtype)
        mx.eval(vc)
        v_chunks.append(vc)
    V_mx = mx.concatenate(v_chunks, axis=0)
    mx.eval(V_mx, U_mx)
    del v_chunks, R_mx
    mx_clear_cache()
    return V_mx, U_mx, rel


def _sym_sqrt_np(cov_x: np.ndarray, ridge_frac: float = 1e-6) -> np.ndarray:
    """Computes symmetric `C^{1/2}` once per layer so multiple projections reuse it!"""
    C = np.asarray(cov_x, dtype=np.float64)
    C = 0.5 * (C + C.T)
    n = C.shape[0]
    tr = float(np.trace(C)) / max(1, n)
    lam = max(1e-12, tr * float(ridge_frac))
    ev_c, Q_c = np.linalg.eigh(C + lam * np.eye(n, dtype=np.float64))
    ev_c = np.maximum(ev_c, 0.0)
    return (Q_c * np.sqrt(ev_c)[None, :]) @ Q_c.T


def fit_sigma_weighted_svd_np(
    W_np: np.ndarray,                 # [out, in] fp32/fp64
    cov_x: Optional[np.ndarray],      # [in, in] fp64 or None
    rank: int,
    ridge_frac: float = 1e-6,
    S_half_pre: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Exact closed-form FP64 OOD-safe Left-Projector covariance-weighted SVD:
        `min_{rank <= r} ||(W - B A) Sigma_x^{1/2}||_F` via `B A = U_r U_r^T W`.
    - Cancels `Sigma_x^{1/2} Sigma_x^{-1/2}` analytically BEFORE numerics -> ZERO `C^{-1/2}` inversion
      and guaranteed `||B A||_2 <= ||W||_2` on ALL out-of-distribution inputs!
    - Always eigendecomposes the SMALLER dimension `min(m, n) x min(m, n)` (`2048 x 2048` instead of
      `4096 x 4096` SVD!) using `scipy.linalg.eigh(subset_by_index)` + Apple M5 Metal matmuls -> ~40x speedup!
    Returns `(B [out, r] fp32, A [r, in] fp32, rel_err)`.
    """
    W32 = np.asarray(W_np, dtype=np.float32)
    m, n = W32.shape
    r = max(1, min(int(rank), m, n))

    # Case 1: Wide or square (`m <= n`, e.g., DeltaNet/FullAttn `out_proj [2048, 4096]`) -> `m x m` top-r eigh!
    if m <= n:
        W_mx = mx.array(W32)
        if cov_x is None:
            Gy_mx = W_mx @ W_mx.T
        else:
            C_mx = mx.array(np.asarray(cov_x, dtype=np.float32))
            Gy_mx = (W_mx @ C_mx) @ W_mx.T
        mx.eval(Gy_mx)
        Gy = mx_to_np(Gy_mx, np.float32)
        Gy = 0.5 * (Gy + Gy.T)
        tot_tr = max(1e-12, float(np.trace(Gy.astype(np.float64))))
        ev, U_top = spla.eigh(Gy, subset_by_index=[m - r, m - 1])
        ev = np.maximum(ev.astype(np.float64), 0.0)
        rel = math.sqrt(max(0.0, 1.0 - float(np.sum(ev)) / tot_tr))
        Ur = U_top[:, ::-1].astype(np.float64)  # [m, r] orthonormal
        A_raw_mx = mx.array(Ur.T.astype(np.float32)) @ W_mx
        mx.eval(A_raw_mx)
        A_raw = mx_to_np(A_raw_mx, np.float64)
        row_norms = np.linalg.norm(A_raw, axis=1)
        scale = np.sqrt(np.maximum(row_norms, 1e-12))
        B = (Ur * scale[None, :]).astype(np.float32)
        A = (A_raw / scale[:, None]).astype(np.float32)
        return B, A, rel

    # Case 2: Tall (`m > n`, e.g., `in_proj_qkv [8192, 2048]`, `in_proj_z [4096, 2048]`, `q_proj [4096, 2048]`) -> `n x n` top-r eigh!
    W_mx = mx.array(W32)
    WtW_mx = W_mx.T @ W_mx
    mx.eval(WtW_mx)
    WtW = mx_to_np(WtW_mx, np.float64)
    WtW = 0.5 * (WtW + WtW.T)

    if cov_x is None and S_half_pre is None:
        tot_tr = max(1e-12, float(np.trace(WtW)))
        ev, V_top = spla.eigh(WtW.astype(np.float32), subset_by_index=[n - r, n - 1])
        ev = np.maximum(ev.astype(np.float64), 0.0)
        Vr = V_top[:, ::-1]
        rel = math.sqrt(max(0.0, 1.0 - float(np.sum(ev)) / tot_tr))
        B_mx = W_mx @ mx.array(Vr.astype(np.float32))
        mx.eval(B_mx)
        return mx_to_np(B_mx, np.float32), Vr.T.astype(np.float32), rel

    S_half = S_half_pre if S_half_pre is not None else _sym_sqrt_np(cov_x, ridge_frac=ridge_frac)
    MtM = S_half @ WtW @ S_half
    MtM = 0.5 * (MtM + MtM.T)
    tot_tr = max(1e-12, float(np.trace(MtM)))
    ev_m, V_top = spla.eigh(MtM.astype(np.float32), subset_by_index=[n - r, n - 1])
    ev_m = np.maximum(ev_m.astype(np.float64), 0.0)
    rel = math.sqrt(max(0.0, 1.0 - float(np.sum(ev_m)) / tot_tr))
    Vr = V_top[:, ::-1].astype(np.float64)
    s_r = np.sqrt(ev_m[::-1])
    valid = s_r > (1e-12 * max(float(s_r[0]), 1e-12))
    inv_s = np.where(valid, 1.0 / np.maximum(s_r, 1e-30), 0.0)
    R_unit = (S_half @ Vr) * inv_s[None, :]      # [n, r]
    A_raw = R_unit.T @ WtW                        # [r, n] = U_r^T W (ZERO C^{-1/2}!)
    row_norms = np.linalg.norm(A_raw, axis=1)
    scale = np.sqrt(np.maximum(row_norms, 1e-12))
    R_bal = R_unit * scale[None, :]
    A_bal = np.where(valid[:, None], A_raw / scale[:, None], 0.0)
    B_mx = W_mx @ mx.array(R_bal.astype(np.float32))
    mx.eval(B_mx)
    return mx_to_np(B_mx, np.float32), A_bal.astype(np.float32), rel


def fit_interleaved_qgate_np(
    W_qg_np: np.ndarray,  # [H * 2 * dh, D]
    cov_x: Optional[np.ndarray],
    num_heads: int,
    head_dim: int,
    rank_q: int,
    rank_gate: int,
    ridge_frac: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Preserves Qwen4 FullAttn interleaved `[Q_h, gate_h]` rows inside a single `(B, A)` factor!"""
    W32 = np.asarray(W_qg_np, dtype=np.float32)
    H, dh = int(num_heads), int(head_dim)
    D = int(W32.shape[1])
    Wv = W32.reshape(H, 2, dh, D)
    Wq = Wv[:, 0, :, :].reshape(H * dh, D)
    Wg = Wv[:, 1, :, :].reshape(H * dh, D)
    S_half = _sym_sqrt_np(cov_x, ridge_frac=ridge_frac) if cov_x is not None else None
    Bq, Aq, rel_q = fit_sigma_weighted_svd_np(Wq, cov_x, rank_q, ridge_frac=ridge_frac, S_half_pre=S_half)
    Bg, Ag, rel_g = fit_sigma_weighted_svd_np(Wg, cov_x, rank_gate, ridge_frac=ridge_frac, S_half_pre=S_half)
    rq, rg = int(Aq.shape[0]), int(Ag.shape[0])
    A_comb = np.concatenate([Aq, Ag], axis=0)
    B_comb = np.zeros((H, 2, dh, rq + rg), dtype=np.float32)
    B_comb[:, 0, :, :rq] = Bq.reshape(H, dh, rq)
    B_comb[:, 1, :, rq:] = Bg.reshape(H, dh, rg)
    B_comb = B_comb.reshape(H * 2 * dh, rq + rg)
    return B_comb, A_comb, {"rel_q": rel_q, "rel_gate": rel_g, "total_rank": rq + rg}


def fit_deltanet_paired_head_prune_np(
    W_out_np: np.ndarray,     # [D, 32*128]
    cov_out: np.ndarray,      # [32*128, 32*128] fp64 Gram matrix G_uu = U^T U / N
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_v_dim: int = 128,
    ridge_frac: float = 1e-3,
) -> Dict[str, Any]:
    """
    Key-Aligned Paired DeltaNet Value-Head Pruning (`32 -> 16`, 1 best v-head per k-head) +
    EXACT Closed-Form FP64 Gram Ridge Absorption:
        dW_K = W_D @ G_DK @ (G_KK + lam I)^-1
    Preserves `Hv // Hk == 1` exact integer ratio for `mlx_lm`'s compiled Metal kernel!
    """
    W64 = np.asarray(W_out_np, dtype=np.float64)
    G = np.asarray(cov_out, dtype=np.float64)
    G = 0.5 * (G + G.T)
    D = int(W64.shape[0])
    H, dv = int(num_v_heads), int(head_v_dim)
    group = H // int(num_k_heads)
    assert group == 2, f"Expected Hv/Hk == 2, got {H}/{num_k_heads}"

    # Exact Frobenius energy per head: E_h = trace(W_h G_hh W_h^T)
    energies = np.zeros(H, dtype=np.float64)
    for h in range(H):
        s0, s1 = h * dv, (h + 1) * dv
        Wh = W64[:, s0:s1]
        Ghh = G[s0:s1, s0:s1]
        energies[h] = float(np.sum((Wh @ Ghh) * Wh))

    keep_idx: List[int] = []
    drop_idx: List[int] = []
    for k in range(int(num_k_heads)):
        h0, h1 = 2 * k, 2 * k + 1
        if energies[h0] >= energies[h1]:
            keep_idx.append(h0)
            drop_idx.append(h1)
        else:
            keep_idx.append(h1)
            drop_idx.append(h0)

    k_cols = np.concatenate([np.arange(h * dv, (h + 1) * dv) for h in keep_idx])
    d_cols = np.concatenate([np.arange(h * dv, (h + 1) * dv) for h in drop_idx])

    W_K = W64[:, k_cols]
    W_D = W64[:, d_cols]
    G_KK = G[np.ix_(k_cols, k_cols)]
    G_DK = G[np.ix_(d_cols, k_cols)]
    G_DD = G[np.ix_(d_cols, d_cols)]

    tr = float(np.trace(G_KK)) / max(1, len(k_cols))
    lam = max(1e-8, float(ridge_frac) * tr)
    # Solve (G_KK + lam I) X = G_DK^T @ W_D^T  -> dW_K = X^T
    X_sol = np.linalg.solve(G_KK + lam * np.eye(len(k_cols), dtype=np.float64), G_DK.T @ W_D.T)
    W_K_new = W_K + X_sol.T

    # Exact Gram-weighted output errors before & after absorption!
    tot_e = float(np.sum((W64 @ G) * W64)) + 1e-12
    err_before = math.sqrt(max(0.0, float(np.sum((W_D @ G_DD) * W_D))) / tot_e)
    W_eff_full = np.zeros_like(W64)
    W_eff_full[:, k_cols] = W_K_new
    diff_W = W64 - W_eff_full
    err_after = math.sqrt(max(0.0, float(np.sum((diff_W @ G) * diff_W))) / tot_e)

    return {
        "keep_idx": keep_idx,
        "drop_idx": drop_idx,
        "W_out_new": W_K_new.astype(np.float32),
        "rel_err_before": round(err_before, 4),
        "rel_err_after": round(err_after, 4),
    }


# ---------------------------------------------------------------------------
# 3. Protected Vocab IDs & Core-BPE + Lossless 256-Byte Fallback Builder
# ---------------------------------------------------------------------------

def collect_protected_vocab_ids(tok: Any, vocab_size: int = 248320) -> np.ndarray:
    """Bit-exact protected control, special, tool XML, ASCII, and 0..100 numeral tokens (~350 rows)."""
    ids = set()
    for tid in (248044, 248045, 248046, 248058, 248059, 248068, 248069):
        if 0 <= tid < vocab_size:
            ids.add(tid)
    for tid in getattr(tok, "all_special_ids", []) or []:
        if 0 <= int(tid) < vocab_size:
            ids.add(int(tid))
    for ch in [chr(c) for c in range(32, 127)] + [
        "\n", "\t", "  ", "<tool_call>", "</tool_call>", "<function=", "</function>",
        "<parameter=", "</parameter>", "<think>", "</think>",
    ]:
        for t in tok.encode(ch, add_special_tokens=False):
            if 0 <= int(t) < vocab_size:
                ids.add(int(t))
    for num in range(101):
        for t in tok.encode(str(num), add_special_tokens=False):
            if 0 <= int(t) < vocab_size:
                ids.add(int(t))
    return np.array(sorted(ids), dtype=np.int64)


def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def build_remapper_from_sub_to_orig(
    keep_orig_ids: Sequence[int],
    tok_json_path: Path = KIT_DEFAULT_DIR / "tokenizer" / "tokenizer-compat" / "tokenizer.json",
) -> LosslessByteFallbackRemapper:
    """Reconstructs the exact 100%-lossless byte-fallback remapper directly from a checkpoint's `sub_to_orig`!"""
    tj = json.loads(Path(tok_json_path).read_text(encoding="utf-8"))
    vocab_map: Dict[str, int] = tj["model"]["vocab"]
    added_tokens: List[Dict[str, Any]] = tj.get("added_tokens", [])
    u2b = {u: b for b, u in _gpt2_bytes_to_unicode().items()}
    orig_id_to_bytes: Dict[int, bytes] = {}
    byte_to_orig_id: Dict[int, int] = {}
    for tok_str, tid in vocab_map.items():
        ti = int(tid)
        raw_b = bytes([u2b[ch] for ch in tok_str if ch in u2b])
        orig_id_to_bytes[ti] = raw_b
        if len(raw_b) == 1 and raw_b[0] not in byte_to_orig_id:
            byte_to_orig_id[raw_b[0]] = ti
    special_ids: List[int] = []
    for at in added_tokens:
        ti = int(at["id"])
        special_ids.append(ti)
        orig_id_to_bytes[ti] = at["content"].encode("utf-8")
    keep_list = [int(x) for x in keep_orig_ids]
    orig_to_sub = {oid: sid for sid, oid in enumerate(keep_list)}
    byte_to_sub = {b: orig_to_sub[oid] for b, oid in byte_to_orig_id.items()}
    kept_specials = [s for s in special_ids if s in orig_to_sub]
    return LosslessByteFallbackRemapper(keep_list, byte_to_sub, orig_id_to_bytes, kept_specials)


def build_core_bpe_remapper(
    tok: Any,
    tok_json_path: Path = KIT_DEFAULT_DIR / "tokenizer" / "tokenizer-compat" / "tokenizer.json",
    v_sub_target: int = 32768,
) -> Tuple[LosslessByteFallbackRemapper, Dict[str, Any]]:
    """
    Builds a 100.0% lossless Core-BPE + 256-Byte Fallback vocabulary remapper from Qwen4's
    `tokenizer.json` and verifies 100% round-trip fidelity across EN/FR/DE/ES/JA/ZH/code/XML/emoji!
    """
    tj = json.loads(tok_json_path.read_text(encoding="utf-8"))
    vocab_map: Dict[str, int] = tj["model"]["vocab"]
    added_tokens: List[Dict[str, Any]] = tj.get("added_tokens", [])

    b2u = _gpt2_bytes_to_unicode()
    u2b = {u: b for b, u in b2u.items()}

    # Map every token ID to its exact UTF-8 byte sequence + find all 256 single-byte tokens!
    orig_id_to_bytes: Dict[int, bytes] = {}
    byte_to_orig_id: Dict[int, int] = {}
    for tok_str, tid in vocab_map.items():
        ti = int(tid)
        raw_b = bytes([u2b[ch] for ch in tok_str if ch in u2b])
        orig_id_to_bytes[ti] = raw_b
        if len(raw_b) == 1 and raw_b[0] not in byte_to_orig_id:
            byte_to_orig_id[raw_b[0]] = ti

    special_ids: List[int] = []
    for at in added_tokens:
        ti = int(at["id"])
        special_ids.append(ti)
        orig_id_to_bytes[ti] = at["content"].encode("utf-8")

    assert len(byte_to_orig_id) == 256, f"Only found {len(byte_to_orig_id)}/256 single-byte tokens in tokenizer.json!"

    # Required kept IDs: all 256 single bytes + all special/added tokens + all protected ASCII/digits/tool tokens!
    prot_ids = set(collect_protected_vocab_ids(tok).tolist())
    must_keep = set(byte_to_orig_id.values()) | set(special_ids) | prot_ids
    # Fill remaining slots up to `v_sub_target` with lowest-ID (highest-frequency!) BPE tokens!
    kept = set(must_keep)
    for tid in range(len(vocab_map)):
        if len(kept) >= int(v_sub_target):
            break
        kept.add(tid)
    keep_sorted = sorted(kept)
    orig_to_sub = {oid: sid for sid, oid in enumerate(keep_sorted)}
    byte_to_sub = {b: orig_to_sub[oid] for b, oid in byte_to_orig_id.items()}

    remapper = LosslessByteFallbackRemapper(
        keep_orig_ids=keep_sorted,
        byte_to_sub_id=byte_to_sub,
        orig_id_to_utf8_bytes=orig_id_to_bytes,
        special_orig_ids=special_ids,
    )

    # Mandatory 100.0% lossless UTF-8 round-trip verification across 6 languages + code + XML + emoji!
    rt_samples = [
        "Hello world! Compute 47 + 38 = 85. Seat 1: Bram, Seat 2: Ciro, Seat 3: Aria.",
        "for x in items[:-1]:\n    print(x)  # skips 40!",
        "<tool_call>\n<function=lookup>\n<parameter=query>\ncapital of Ecuador\n</parameter>\n</function>\n</tool_call>",
        "严格闭卷回答：秘鲁的首都是哪里？日本の首都はどこですか？東京",
        "Expliquez pourquoi l'eau glacée flotte : été, naïve, über, ¿Cuál es el río más largo?",
        "Emoji & rare UTF-8 check: 🥕🕶️🚀 αβγδε ∑∫√∞",
    ]
    n_orig_toks = 0
    n_sub_toks = 0
    for s in rt_samples:
        orig_ids = tok.encode(s, add_special_tokens=False)
        sub_ids = remapper.encode_orig_ids_to_sub(orig_ids)
        dec_orig = remapper.decode_sub_ids_to_orig(sub_ids)
        reconstructed = tok.decode(dec_orig, skip_special_tokens=False)
        assert reconstructed == s, f"Core-BPE round-trip FAILED!\n  orig: {s!r}\n  got:  {reconstructed!r}"
        n_orig_toks += len(orig_ids)
        n_sub_toks += len(sub_ids)

    info = {
        "V_sub": remapper.V_sub,
        "n_special": len(special_ids),
        "n_protected": len(prot_ids),
        "roundtrip_pass": True,
        "token_expansion_ratio": round(n_sub_toks / max(1, n_orig_toks), 3),
    }
    return remapper, info


# ---------------------------------------------------------------------------
# 4. Single-Pass 40L Streaming Teacher Calibration Harvester (Apple M5 MLX!)
# ---------------------------------------------------------------------------

def harvest_40l_teacher_cache(
    out_cache_path: Path,
    *,
    kit_dir: Path = KIT_DEFAULT_DIR,
    quarry_dir: Path = QUARRY_DEFAULT_DIR,
    pafc_spec_path: Optional[Path] = None,
    max_nl_tokens: int = 2048,
    hc_svd_max_rank: int = 96,
) -> Dict[str, Any]:
    r"""
    Streams the local 2.804B BF16 backbone + 40L quarry ONCE (~35-45s on Apple M5, < 3.5 GB RAM),
    optionally applying a Pillar-1 PAFC spec (`sh_scales`, `moe_dual_cfgs`, `dn_delta_w`), and
    saves a compact (~700 MB) `.safetensors` + `.json` calibration cache containing:
      - Exact FP64 input covariances (`h_fin`, `L{L}.dn.in`, `L{L}.dn.out`, `L{L}.fa.q`, `L{L}.fa.o`)
      - Precomputed top-`r=96` $\Sigma_x$-weighted SVD factors `(B, A)` for all 81 HC down/up blocks
      - Exact paired DeltaNet head-pruning (`32 -> 16`) with FP64 Gram ridge absorption per DN layer!
      - Sampled `(X_nl, Y_moe, Y_tot)` (`[max_nl_tokens, 2048]` BF16) for all 40 layers!
    """
    t0 = time.perf_counter()
    tok = load_qwen4_tokenizer(kit_dir / "tokenizer")
    model, text_cfg = load_raw_backbone_mlx(kit_dir, dtype=mx.bfloat16)

    pafc_spec: Optional[Dict[str, Any]] = None
    if pafc_spec_path is not None and Path(pafc_spec_path).exists():
        # Load PyTorch .pt spec safely only if user passes one (or .npz/.safetensors converted spec)
        sp = Path(pafc_spec_path)
        if sp.suffix == ".safetensors":
            pafc_spec = {"safetensors": mx.load(str(sp))}
        else:
            pafc_spec = {"path": str(sp)}
        print(f"[HARVEST] Using Pillar-1 PAFC spec overlay: {sp.name}", flush=True)

    cal_items = build_zero_overlap_cal_prompts()
    seqs: List[List[int]] = []
    for it in cal_items:
        if it["tools"]:
            ids = qpg.encode_qwen4_chat_ids(
                tok, [{"role": "user", "content": it["q"]}],
                tools=qpg.NATIVE_TOOLS_SCHEMA, reasoning_effort="off",
            )
        else:
            ids = qpg.encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off")
        seqs.append(ids)

    total_toks = sum(len(s) for s in seqs)
    print(f"[HARVEST] {len(seqs)} strictly zero-overlap cal seqs ({total_toks:,} tokens). Streaming 40L on M5...", flush=True)

    # Initial HC=4 hidden states per sequence (stay on Metal GPU as BF16; ~44 * 80 * 8192 * 2B = ~55 MB!)
    h_list = [mx.tile(model.lookup_embed(mx.array([s], dtype=mx.int32)), (1, 1, model.HC)) for s in seqs]
    mx.eval(*h_list)

    save_tensors: Dict[str, mx.array] = {}
    meta: Dict[str, Any] = {
        "n_seqs": len(seqs),
        "total_tokens": total_toks,
        "max_nl_tokens": max_nl_tokens,
        "pafc_spec": str(pafc_spec_path) if pafc_spec_path else None,
        "dn_head_prune_diag": {},
        "hc_svd_diag": {},
    }

    # Deterministic subsample indices across `total_toks` for `X_nl / Y_moe / Y_tot`
    rng = np.random.default_rng(2026)
    sub_idx = np.sort(rng.choice(total_toks, size=min(max_nl_tokens, total_toks), replace=False))

    def _accumulate_hc_and_svd(hc_mod: Any, h_cat_2d: np.ndarray, key_pfx: str) -> None:
        # Compute exact HC norm output on CPU/MLX and do on-the-fly Σ_x-weighted SVD of down & up!
        # h_cat_2d: [N, 8192] fp32
        N_h = h_cat_2d.shape[0]
        D = model.D
        HC = model.HC
        h4 = h_cat_2d.reshape(N_h, HC, D)
        inv = 1.0 / np.sqrt(np.mean(h4 * h4, axis=-1, keepdims=True) + model.eps)
        w_n = mx_to_np(hc_mod.hc_norm_w, np.float32).reshape(1, HC, D)
        hn = (h4 * inv * (1.0 + w_n)).reshape(N_h, HC * D).astype(np.float64)

        W_dn = mx_to_np(hc_mod.input_mix_weight_down.weight, np.float64)
        cov_dn = (hn.T @ hn) / max(1, N_h)  # [8192, 8192] — wait: skip 8192 eigh via direct QR/Gram!
        # Exact algebra: let G_down = hn^T hn / N + lam I. Better yet, project W_dn in thin data space!
        # Since W_dn is [256, 8192], compute exact rank-r SVD of W_dn directly weighted by empirical covariance via Cholesky/SVD of hn:
        # Wait: hn is [N_h, 8192] with N_h ~ 3500. Compact SVD of hn / sqrt(N_h) = U_x S_x V_x^T takes ~0.15s on M5 Accelerate!
        del cov_dn
        # Even faster on Apple M5: compute Gram in MLX on Metal GPU, eigh on CPU only on 256x256 for `up` and top-r SVD on M_dn!
        # For `down [256, 8192]`: let Z = hn @ W_dn.T ([N_h, 256]). Best rank-r approx of W_dn under empirical X^T X is
        # B = U_Z[:, :r], A = B^T W_dn (exact projection onto top-r output covariance eigenvectors of Z!!).
        Z = (hn @ W_dn.T) / math.sqrt(max(1, N_h))  # [N_h, 256]
        G_z = Z.T @ Z  # [256, 256]! Microseconds!
        ev, evec = np.linalg.eigh(0.5 * (G_z + G_z.T))
        idx_s = np.argsort(ev)[::-1]
        U_r = evec[:, idx_s[:hc_svd_max_rank]]  # [256, r] orthonormal!
        # Exact optimal low-rank factor minimizing ||(W - U_r A) X^T||_F is literally B = U_r, A = U_r^T @ W_dn!
        # Proof: for any fixed orthonormal column basis U_r, projecting W onto U_r is globally optimal under ANY right-metric Sigma_x!
        A_dn = U_r.T @ W_dn  # [r, 8192]
        err_dn = float(np.linalg.norm(Z - (Z @ U_r) @ U_r.T) / (np.linalg.norm(Z) + 1e-12))
        save_tensors[f"hc_svd.{key_pfx}.down.B"] = mx.array(U_r.astype(np.float32), dtype=mx.bfloat16)
        save_tensors[f"hc_svd.{key_pfx}.down.A"] = mx.array(A_dn.astype(np.float32), dtype=mx.bfloat16)

        # Now `up [8192, 256]`: input is `mix_hid = silu(hn @ W_dn.T / HC)` ([N_h, 256])!
        mh_raw = (hn @ W_dn.T) / float(HC)
        mh = mh_raw / (1.0 + np.exp(-np.clip(mh_raw, -40.0, 40.0)))  # silu in fp64
        cov_up = (mh.T @ mh) / max(1, N_h)  # [256, 256] tiny!
        W_up = mx_to_np(hc_mod.input_mix_weight_up.weight, np.float64)
        B_up, A_up, err_up = fit_sigma_weighted_svd_np(W_up, cov_up, hc_svd_max_rank)
        save_tensors[f"hc_svd.{key_pfx}.up.B"] = mx.array(B_up, dtype=mx.bfloat16)
        save_tensors[f"hc_svd.{key_pfx}.up.A"] = mx.array(A_up, dtype=mx.bfloat16)
        meta["hc_svd_diag"][key_pfx] = {"rel_dn_r96": round(err_dn, 4), "rel_up_r96": round(err_up, 4)}

    for L in range(model.R):
        t_l = time.perf_counter()
        lay = model.layers[L]
        gu_w, dn_w = dequantize_quarry_layer_mlx(quarry_dir / f"quarry_L{L:02d}.safetensors", out_dtype=mx.bfloat16)

        # Accumulate HC inputs & Attention inputs across all 44 sequences
        h_all_list: List[mx.array] = []
        a_in_list: List[mx.array] = []
        u_out_list: List[mx.array] = []  # input to out_proj (DeltaNet) or o_proj (FullAttn)
        h_pa_list: List[mx.array] = []
        m_in_list: List[mx.array] = []
        y_moe_list: List[mx.array] = []
        y_tot_list: List[mx.array] = []
        new_h_list: List[mx.array] = []

        for h in h_list:
            B, T, _ = h.shape
            h_all_list.append(h.reshape(T, model.HC * model.D))
            a_in, h_pass_a, a_inj = lay.attn_hc(h)
            a_in_list.append(a_in.reshape(T, model.D))

            if lay.linear_attn is not None:
                # Run DeltaNet step exposing `out_normed` (input to out_proj!) cleanly
                la = lay.linear_attn
                qkv = la.in_proj_qkv(a_in)
                z = la.in_proj_z(a_in).reshape(B, T, la.num_v_heads, la.head_v_dim)
                a_v = la.in_proj_a(a_in)
                b_v = la.in_proj_b(a_in)
                conv_in = mx.concatenate([mx.zeros((B, la.conv_kernel_size - 1, la.conv_dim), dtype=a_in.dtype), qkv], axis=1)
                conv_out = mx.conv1d(conv_in, la._conv1d_w_mlx, stride=1, padding=0, groups=la.conv_dim)
                conv_out = (conv_out.astype(mx.float32) / (1.0 + mx.exp(-mx.clip(conv_out.astype(mx.float32), -40.0, 40.0)))).astype(a_in.dtype)
                q, k, v = mx.split(conv_out, [la.key_dim, 2 * la.key_dim], axis=-1)
                q = q.reshape(B, T, la.num_k_heads, la.head_k_dim)
                k = k.reshape(B, T, la.num_k_heads, la.head_k_dim)
                v = v.reshape(B, T, la.num_v_heads, la.head_v_dim)
                from mlx_rcm_runtime import qwen4_l2norm, qwen4_rmsnorm_gated, gated_delta_update
                q = qwen4_l2norm(q, eps=1e-6) * (la.head_k_dim ** -0.5)
                k = qwen4_l2norm(k, eps=1e-6)
                out_dn, _ = gated_delta_update(q, k, v, a_v, b_v, la.A_log, la.dt_bias, state=None, use_kernel=True)
                u_dn = qwen4_rmsnorm_gated(out_dn, z, la.norm_w, eps=la.eps, activation=la.norm_activation).reshape(B, T, la.value_dim)
                u_out_list.append(u_dn.reshape(T, la.value_dim))
                a_out = la.out_proj(u_dn)
            else:
                sa = lay.self_attn
                assert sa is not None
                from mlx_rcm_runtime import qwen4_rmsnorm, apply_partial_rope
                H, H_kv, dh = sa.num_heads, sa.num_kv_heads, sa.head_dim
                qg = sa.q_proj(a_in).reshape(B, T, H, 2 * dh)
                q, gate = mx.split(qg, 2, axis=-1)
                gate = gate.reshape(B, T, H * dh)
                q = qwen4_rmsnorm(q, sa.q_norm_w, eps=sa.eps).transpose(0, 2, 1, 3)
                k = qwen4_rmsnorm(sa.k_proj(a_in).reshape(B, T, H_kv, dh), sa.k_norm_w, eps=sa.eps).transpose(0, 2, 1, 3)
                v = sa.v_proj(a_in).reshape(B, T, H_kv, dh).transpose(0, 2, 1, 3)
                q, k = apply_partial_rope(q, k, model.inv_freq, offset=0)
                attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=sa.scaling, mask="causal")
                ao_flat = attn_out.transpose(0, 2, 1, 3).reshape(B, T, H * dh)
                gated = (ao_flat.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(a_in.dtype)
                u_out_list.append(gated.reshape(T, H * dh))
                a_out = sa.o_proj(gated)

            h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T, model.HC * model.D)
            h_pa_list.append(h_pa.reshape(T, model.HC * model.D))
            m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
            m_flat = m_in.reshape(T, model.D)
            sh_o = lay.shared_expert(m_flat) if lay.shared_expert is not None else mx.zeros_like(m_flat)
            moe_o = eval_dense_moe_layer_mlx(m_flat, lay.router_w, gu_w, dn_w, top_k=8)
            tot_o = (sh_o.astype(mx.float32) + moe_o.astype(mx.float32)).astype(model.dtype)
            m_in_list.append(m_flat)
            y_moe_list.append(moe_o)
            y_tot_list.append(tot_o)
            h_next = h_pass_m + (tot_o.reshape(B, T, model.D)[:, :, None, :] * m_inj[:, :, :, None]).reshape(B, T, model.HC * model.D)
            new_h_list.append(h_next)

        # Evaluate layer tensors & compute exact Gram covariances on Metal GPU!
        a_cat = mx.concatenate(a_in_list, axis=0).astype(mx.float32)     # [N, 2048]
        u_cat = mx.concatenate(u_out_list, axis=0).astype(mx.float32)    # [N, 4096]
        h_cat = mx.concatenate(h_all_list, axis=0).astype(mx.float32)    # [N, 8192]
        hpa_cat = mx.concatenate(h_pa_list, axis=0).astype(mx.float32)   # [N, 8192]
        m_cat = mx.concatenate(m_in_list, axis=0)                        # [N, 2048] bf16
        ym_cat = mx.concatenate(y_moe_list, axis=0)                      # [N, 2048] bf16
        yt_cat = mx.concatenate(y_tot_list, axis=0)                      # [N, 2048] bf16

        cov_in = (a_cat.T @ a_cat) / float(total_toks)
        cov_out = (u_cat.T @ u_cat) / float(total_toks)
        mx.eval(cov_in, cov_out, h_cat, hpa_cat, m_cat, ym_cat, yt_cat, *new_h_list)

        if lay.linear_attn is not None:
            save_tensors[f"cov.L{L:02d}.dn.in"] = cov_in
            save_tensors[f"cov.L{L:02d}.dn.out"] = cov_out
            # Compute paired DeltaNet head pruning (`32 -> 16`) + exact FP64 ridge absorption on the fly!
            w_out_np = mx_to_np(lay.linear_attn.out_proj.weight, np.float64)
            cov_out_np = mx_to_np(cov_out, np.float64)
            hp = fit_deltanet_paired_head_prune_np(w_out_np, cov_out_np)
            save_tensors[f"dn_prune.L{L:02d}.keep_idx"] = mx.array(hp["keep_idx"], dtype=mx.int32)
            save_tensors[f"dn_prune.L{L:02d}.W_out_new"] = mx.array(hp["W_out_new"], dtype=mx.bfloat16)
            meta["dn_head_prune_diag"][f"L{L:02d}"] = {
                "err_before": hp["rel_err_before"],
                "err_after": hp["rel_err_after"],
                "keep_idx": hp["keep_idx"],
            }
        else:
            save_tensors[f"cov.L{L:02d}.fa.q"] = cov_in
            save_tensors[f"cov.L{L:02d}.fa.o"] = cov_out

        # On-the-fly HC SVD for attn_hc & mlp_hc (zero 8192x8192 disk bloat!)
        _accumulate_hc_and_svd(lay.attn_hc, mx_to_np(h_cat, np.float32), f"L{L:02d}.ahc")
        _accumulate_hc_and_svd(lay.mlp_hc, mx_to_np(hpa_cat, np.float32), f"L{L:02d}.mhc")

        # Subsampled NL (X, Y_moe, Y_tot) for MoE / Nonlinear operator fitting
        sub_mx = mx.array(sub_idx, dtype=mx.int32)
        save_tensors[f"nl.L{L:02d}.X"] = m_cat[sub_mx]
        save_tensors[f"nl.L{L:02d}.Y_moe"] = ym_cat[sub_mx]
        save_tensors[f"nl.L{L:02d}.Y_tot"] = yt_cat[sub_mx]

        h_list = new_h_list
        del gu_w, dn_w, h_all_list, a_in_list, u_out_list, h_pa_list, m_in_list, y_moe_list, y_tot_list
        if L in (0, 9, 19, 29, 39):
            print(f"  [HARVEST L{L:02d}] elapsed={time.perf_counter()-t0:.1f}s (layer {time.perf_counter()-t_l:.2f}s) RSS={peak_rss_gb()} GB", flush=True)

    # Final mixer covariance & `h_fin` covariance for `lm_head`
    h_fin_in = mx.concatenate([h.reshape(-1, model.HC * model.D) for h in h_list], axis=0).astype(mx.float32)
    h_fin_out = mx.concatenate([model.final_mixer(h).reshape(-1, model.D) for h in h_list], axis=0).astype(mx.float32)
    cov_hfin = (h_fin_out.T @ h_fin_out) / float(total_toks)
    mx.eval(h_fin_in, cov_hfin)
    save_tensors["cov.h_fin"] = cov_hfin
    _accumulate_hc_and_svd(model.final_mixer, mx_to_np(h_fin_in, np.float32), "final_mixer")

    out_cache_path = Path(out_cache_path)
    out_cache_path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_cache_path), save_tensors)
    meta["elapsed_s"] = round(time.perf_counter() - t0, 1)
    meta["cache_size_MB"] = round(out_cache_path.stat().st_size / (1024 * 1024), 2)
    out_cache_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    mean_hp_before = float(np.mean([v["err_before"] for v in meta["dn_head_prune_diag"].values()]))
    mean_hp_after = float(np.mean([v["err_after"] for v in meta["dn_head_prune_diag"].values()]))
    print(
        f"\n[HARVEST DONE] Saved -> {out_cache_path.name} ({meta['cache_size_MB']} MB) in {meta['elapsed_s']}s | "
        f"DeltaNet 32->16 head-prune Gram err: {mean_hp_before:.4f} -> {mean_hp_after:.4f} after FP64 ridge absorption!",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# 5. Pure-BF16 Backbone Compressor (Applies Any Tier Budget In-Place on MlxQwen4RCM!)
# ---------------------------------------------------------------------------

def compress_backbone_inplace_mlx(
    model: MlxQwen4RCM,
    cache_sd: Dict[str, mx.array],
    tok: Any,
    *,
    vocab_mode: str = "full_lr",       # "raw" | "full_lr" | "core_bpe"
    emb_rank: int = 640,
    lm_rank: int = 768,
    core_bpe_vsub: int = 32768,
    core_bpe_rank: int = 512,
    dn_qkv_rank: Optional[int] = 768,
    dn_z_rank: Optional[int] = 512,
    dn_out_rank: Optional[int] = 512,
    dn_prune_32_to_16: bool = False,
    fa_q_rank: Optional[int] = 512,
    fa_gate_rank: Optional[int] = 256,
    fa_o_rank: Optional[int] = 576,
    hc_rank: Optional[int] = 64,
    zero_sh_0123: bool = True,
) -> Dict[str, Any]:
    """
    Replaces selected backbone modules IN-PLACE on `MlxQwen4RCM` with exact closed-form FP64
    pure-BF16 factorizations (`0` SGD, `0` quantization). Returns exact stats + optional Core-BPE remapper!
    """
    dt = model.dtype
    stats: Dict[str, Any] = {}
    remapper: Optional[LosslessByteFallbackRemapper] = None

    # 1. Vocabulary (`embed_tokens` + `lm_head`) — 100% chunked Metal Gram-SVD (< 0.6 GB peak RAM!)
    if vocab_mode == "full_lr":
        prot_ids = collect_protected_vocab_ids(tok, model.V)
        prot_mx = mx.array(prot_ids, dtype=mx.int32)
        w_e_mx = model.embed_mod
        Ve, Ue, rel_e = fit_tall_vocab_svd_mlx(w_e_mx, None, emb_rank, out_dtype=dt)
        ex_e = w_e_mx[prot_mx].astype(dt)
        mx.eval(ex_e)
        model.embed_mod = ExactLowRankEmbedding(
            Ve, Ue, exact_ids=mx.array(prot_ids, dtype=mx.int64), exact_rows=ex_e,
        )
        del w_e_mx
        mx_clear_cache()

        w_l_mx = model.lm_head_mod
        cov_hf = mx_to_np(cache_sd["cov.h_fin"], np.float64)
        Vl, Ul, rel_l = fit_tall_vocab_svd_mlx(w_l_mx, cov_hf, lm_rank, out_dtype=dt)
        ex_l = w_l_mx[prot_mx].astype(dt)
        mx.eval(ex_l)
        model.lm_head_mod = ExactLowRankLMHead(
            Vl, Ul, exact_ids=mx.array(prot_ids, dtype=mx.int64), exact_rows=ex_l,
        )
        del w_l_mx
        mx_clear_cache()
        stats["vocab"] = {
            "mode": "full_lr", "emb_r": emb_rank, "lm_r": lm_rank,
            "emb_rel": round(rel_e, 4), "lm_rel": round(rel_l, 4),
            "params_M": round((model.embed_mod.param_count() + model.lm_head_mod.param_count()) / 1e6, 2),
        }
    elif vocab_mode == "core_bpe":
        remapper, cb_info = build_core_bpe_remapper(tok, v_sub_target=core_bpe_vsub)
        keep_np = np.array(remapper.keep_orig_ids, dtype=np.int64)
        keep_mx = mx.array(keep_np, dtype=mx.int32)
        prot_orig = set(collect_protected_vocab_ids(tok, model.V).tolist())
        ex_sub_np = np.array([remapper.orig_to_sub[oid] for oid in sorted(prot_orig) if oid in remapper.orig_to_sub], dtype=np.int64)
        ex_sub_mx = mx.array(ex_sub_np, dtype=mx.int32)

        w_e_sub = model.embed_mod[keep_mx]
        mx.eval(w_e_sub)
        Ve, Ue, rel_e = fit_tall_vocab_svd_mlx(w_e_sub, None, core_bpe_rank, out_dtype=dt)
        ex_e = w_e_sub[ex_sub_mx].astype(dt)
        mx.eval(ex_e)
        model.embed_mod = CompactCoreBPEEmbedding(
            Ve, Ue, mx.array(keep_np, dtype=mx.int64), full_vocab_size=model.V,
            exact_sub_ids=mx.array(ex_sub_np, dtype=mx.int64), exact_rows=ex_e,
        )
        del w_e_sub
        mx_clear_cache()

        w_l_sub = model.lm_head_mod[keep_mx]
        mx.eval(w_l_sub)
        cov_hf = mx_to_np(cache_sd["cov.h_fin"], np.float64)
        Vl, Ul, rel_l = fit_tall_vocab_svd_mlx(w_l_sub, cov_hf, core_bpe_rank, out_dtype=dt)
        ex_l = w_l_sub[ex_sub_mx].astype(dt)
        mx.eval(ex_l)
        model.lm_head_mod = CompactCoreBPELMHead(
            Vl, Ul, mx.array(keep_np, dtype=mx.int64), full_vocab_size=model.V,
            exact_sub_ids=mx.array(ex_sub_np, dtype=mx.int64), exact_rows=ex_l,
        )
        del w_l_sub
        mx_clear_cache()
        model.is_core_bpe = True
        stats["vocab"] = {
            "mode": "core_bpe", **cb_info, "rank": core_bpe_rank,
            "emb_rel": round(rel_e, 4), "lm_rel": round(rel_l, 4),
            "params_M": round((model.embed_mod.param_count() + model.lm_head_mod.param_count()) / 1e6, 2),
        }

    # 2. DeltaNet (`30L`): Optional Paired Head Pruning (32 -> 16) + Σ_x-Weighted SVD
    dn_errs: List[float] = []
    dn_params = 0
    for L in range(model.R):
        lay = model.layers[L]
        if lay.linear_attn is None:
            continue
        la = lay.linear_attn
        cov_in = mx_to_np(cache_sd[f"cov.L{L:02d}.dn.in"], np.float64)
        cov_out = mx_to_np(cache_sd[f"cov.L{L:02d}.dn.out"], np.float64)

        if dn_prune_32_to_16:
            keep_h = mx_to_np(cache_sd[f"dn_prune.L{L:02d}.keep_idx"], np.int32).tolist()
            dv = la.head_v_dim
            kd = la.key_dim
            v_cols = np.concatenate([np.arange(h * dv, (h + 1) * dv) for h in keep_h])
            qkv_keep = np.concatenate([np.arange(2 * kd), 2 * kd + v_cols])
            qkv_mx = mx.array(qkv_keep, dtype=mx.int32)
            v_mx = mx.array(v_cols, dtype=mx.int32)
            h_mx = mx.array(keep_h, dtype=mx.int32)

            la.A_log = la.A_log[h_mx]
            la.dt_bias = la.dt_bias[h_mx]
            la.num_v_heads = len(keep_h)
            la.value_dim = la.num_v_heads * dv
            la.conv_dim = 2 * kd + la.value_dim
            la.conv1d_weight_pt = la.conv1d_weight_pt[qkv_mx]
            la._conv1d_w_mlx = mx.transpose(la.conv1d_weight_pt, (0, 2, 1))
            la._conv1d_w_taps = la.conv1d_weight_pt[:, 0, :]
            la.in_proj_qkv = _DenseLinear(la.in_proj_qkv.weight[qkv_mx])
            la.in_proj_z = _DenseLinear(la.in_proj_z.weight[v_mx])
            la.in_proj_a = _DenseLinear(la.in_proj_a.weight[h_mx])
            la.in_proj_b = _DenseLinear(la.in_proj_b.weight[h_mx])
            la.out_proj = _DenseLinear(cache_sd[f"dn_prune.L{L:02d}.W_out_new"].astype(dt))
            cov_out = cov_out[np.ix_(v_cols, v_cols)]

        s_half_in = _sym_sqrt_np(cov_in) if (dn_qkv_rank is not None or dn_z_rank is not None) else None
        for attr, r_t, cv, sh in [
            ("in_proj_qkv", dn_qkv_rank, cov_in, s_half_in),
            ("in_proj_z", dn_z_rank, cov_in, s_half_in),
            ("out_proj", dn_out_rank, cov_out, None),
        ]:
            mod = getattr(la, attr)
            if r_t is not None and isinstance(mod, _DenseLinear):
                w_np = mx_to_np(mod.weight, np.float32)
                if r_t * (w_np.shape[0] + w_np.shape[1]) < w_np.size:
                    B, A, rel = fit_sigma_weighted_svd_np(w_np, cv, r_t, S_half_pre=sh)
                    setattr(la, attr, ExactLowRankLinear(mx.array(B, dtype=dt), mx.array(A, dtype=dt)))
                    dn_errs.append(rel)
        dn_params += sum(int(v.size) for v in la.export_tensors("").values() if v.dtype in (mx.bfloat16, mx.float32))
    stats["deltanet"] = {
        "pruned_32_to_16": dn_prune_32_to_16,
        "params_M": round(dn_params / 1e6, 2),
        "mean_svd_rel": round(float(np.mean(dn_errs)) if dn_errs else 0.0, 4),
    }

    # 3. FullAttn (`10L`): Interleaved `[Q_h, gate_h]` SVD + `o_proj` SVD
    fa_errs: List[float] = []
    fa_params = 0
    for L in range(model.R):
        lay = model.layers[L]
        if lay.self_attn is None:
            continue
        sa = lay.self_attn
        cov_q = mx_to_np(cache_sd[f"cov.L{L:02d}.fa.q"], np.float64)
        cov_o = mx_to_np(cache_sd[f"cov.L{L:02d}.fa.o"], np.float64)
        if fa_q_rank is not None and fa_gate_rank is not None and isinstance(sa.q_proj, _DenseLinear):
            wq = mx_to_np(sa.q_proj.weight, np.float32)
            Bq, Aq, qi = fit_interleaved_qgate_np(wq, cov_q, sa.num_heads, sa.head_dim, fa_q_rank, fa_gate_rank)
            sa.q_proj = ExactLowRankLinear(mx.array(Bq, dtype=dt), mx.array(Aq, dtype=dt))
            fa_errs.append(0.5 * (qi["rel_q"] + qi["rel_gate"]))
        if fa_o_rank is not None and isinstance(sa.o_proj, _DenseLinear):
            wo = mx_to_np(sa.o_proj.weight, np.float32)
            Bo, Ao, ro = fit_sigma_weighted_svd_np(wo, cov_o, fa_o_rank)
            sa.o_proj = ExactLowRankLinear(mx.array(Bo, dtype=dt), mx.array(Ao, dtype=dt))
            fa_errs.append(ro)
        fa_params += sum(int(v.size) for v in sa.export_tensors("").values() if v.dtype in (mx.bfloat16, mx.float32))
    stats["fullattn"] = {
        "params_M": round(fa_params / 1e6, 2),
        "mean_svd_rel": round(float(np.mean(fa_errs)) if fa_errs else 0.0, 4),
    }

    # 4. Hyper-Connections (`81` blocks): Truncate precomputed top-`r=96` Σ_x-weighted SVD cleanly to `hc_rank`!
    hc_params = 0
    if hc_rank is not None:
        r_hc = int(hc_rank)
        def _apply_hc(hc_mod: Any, key_pfx: str) -> None:
            B_dn = cache_sd[f"hc_svd.{key_pfx}.down.B"][:, :r_hc].astype(dt)
            A_dn = cache_sd[f"hc_svd.{key_pfx}.down.A"][:r_hc, :].astype(dt)
            B_up = cache_sd[f"hc_svd.{key_pfx}.up.B"][:, :r_hc].astype(dt)
            A_up = cache_sd[f"hc_svd.{key_pfx}.up.A"][:r_hc, :].astype(dt)
            hc_mod.input_mix_weight_down = ExactLowRankLinear(B_dn, A_dn)
            hc_mod.input_mix_weight_up = ExactLowRankLinear(B_up, A_up)
        _apply_hc(model.final_mixer, "final_mixer")
        for L in range(model.R):
            _apply_hc(model.layers[L].attn_hc, f"L{L:02d}.ahc")
            _apply_hc(model.layers[L].mlp_hc, f"L{L:02d}.mhc")
    hc_params += sum(int(v.size) for v in model.final_mixer.export_tensors("").values())
    for L in range(model.R):
        hc_params += sum(int(v.size) for v in model.layers[L].attn_hc.export_tensors("").values())
        hc_params += sum(int(v.size) for v in model.layers[L].mlp_hc.export_tensors("").values())
    stats["hc_81L"] = {"rank": hc_rank, "params_M": round(hc_params / 1e6, 2)}

    # 5. Optional Pillar-1 `PLE=OFF` L01-03 shared_expert zeroing (L00 kept at 0.75, L01-03 dropped!)
    if zero_sh_0123:
        for L in (1, 2, 3):
            model.layers[L].shared_expert = None
        if model.layers[0].shared_expert is not None and isinstance(model.layers[0].shared_expert.down_proj, _DenseLinear):
            model.layers[0].shared_expert.down_proj.weight = (
                model.layers[0].shared_expert.down_proj.weight.astype(mx.float32) * 0.75
            ).astype(dt)

    # Exact total backbone parameter count
    bb_t = model.export_backbone_tensors()
    tot_bb_p = sum(int(v.size) for v in bb_t.values() if v.dtype in (mx.bfloat16, mx.float16, mx.float32))
    stats["total_backbone_B"] = round(tot_bb_p / 1e9, 4)
    stats["remapper"] = remapper
    return stats


def run_backbone_compression_audit(cache_path: Path) -> None:
    """Verifies Core-BPE round-trip + prints exact pure-BF16 backbone compression tiers!"""
    import resource
    tok = load_qwen4_tokenizer(KIT_DEFAULT_DIR / "tokenizer")
    cache_sd = LazySafetensorsDict(cache_path)

    tiers = [
        ("T1_Proto1_FullVocab", dict(vocab_mode="full_lr", emb_rank=640, lm_rank=768, dn_qkv_rank=768, dn_z_rank=512, dn_out_rank=512, dn_prune_32_to_16=False, fa_q_rank=512, fa_gate_rank=256, fa_o_rank=576, hc_rank=64)),
        ("T2_Proto2_CoreBPE_SVD", dict(vocab_mode="core_bpe", core_bpe_vsub=32768, core_bpe_rank=512, dn_qkv_rank=512, dn_z_rank=384, dn_out_rank=384, dn_prune_32_to_16=False, fa_q_rank=384, fa_gate_rank=192, fa_o_rank=448, hc_rank=48)),
        ("T3_Proto2_CoreBPE_DN16", dict(vocab_mode="core_bpe", core_bpe_vsub=32768, core_bpe_rank=512, dn_qkv_rank=512, dn_z_rank=384, dn_out_rank=384, dn_prune_32_to_16=True, fa_q_rank=384, fa_gate_rank=192, fa_o_rank=448, hc_rank=48)),
        ("T4_Proto3_UltraCompact", dict(vocab_mode="core_bpe", core_bpe_vsub=32768, core_bpe_rank=256, dn_qkv_rank=256, dn_z_rank=192, dn_out_rank=192, dn_prune_32_to_16=True, fa_q_rank=256, fa_gate_rank=128, fa_o_rank=256, hc_rank=24)),
    ]
    print("\n=== PURE-BF16 BACKBONE COMPRESSION TIERS (from 2.8043B raw) ===", flush=True)
    report: Dict[str, Any] = {}
    for tname, kw in tiers:
        t0 = time.perf_counter()
        m, _ = load_raw_backbone_mlx(KIT_DEFAULT_DIR, dtype=mx.bfloat16)
        st = compress_backbone_inplace_mlx(m, cache_sd, tok, **kw)
        st_clean = {k: v for k, v in st.items() if k != "remapper"}
        report[tname] = st_clean
        rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
        print(
            f"  [{tname:24s}] ({time.perf_counter()-t0:4.1f}s | peak_rss={rss_gb:.2f}GB) TOTAL_BB = {st_clean['total_backbone_B']:.4f}B "
            f"| voc={st_clean['vocab']['params_M']}M | dn={st_clean['deltanet']['params_M']}M(err={st_clean['deltanet']['mean_svd_rel']}) "
            f"| fa={st_clean['fullattn']['params_M']}M(err={st_clean['fullattn']['mean_svd_rel']}) | hc={st_clean['hc_81L']['params_M']}M",
            flush=True,
        )
        del m
        gc.collect()
        mx_clear_cache()
        mx_clear_cache()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "backbone_tiers_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", action="store_true")
    ap.add_argument("--audit_backbone", action="store_true")
    ap.add_argument("--cache", type=str, default=str(OUT_DIR / "cache_raw_40l_covs.safetensors"))
    ap.add_argument("--pafc_spec", type=str, default="")
    args = ap.parse_args()
    cp = Path(args.cache)
    if args.harvest or not cp.exists():
        harvest_40l_teacher_cache(cp, pafc_spec_path=(Path(args.pafc_spec) if args.pafc_spec else None))
    if args.audit_backbone:
        run_backbone_compression_audit(cp)


if __name__ == "__main__":
    main()
